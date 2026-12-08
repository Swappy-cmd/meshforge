"""Reconstruction-pipeline regression tests.

Covers the photo-set import (metadata must survive), the reference-dimension
diagnostic, and the COLMAP pipeline's stage reporting. The COLMAP end-to-end
run is marked slow and skipped unless pycolmap is present.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import trimesh

from validation.reference import compare, JBL_CLIP_5, ReferenceSpec


# --- reference diagnostic --------------------------------------------------

def test_exact_reference_box_passes():
    m = trimesh.creation.box(extents=JBL_CLIP_5.dimensions_mm)
    c = compare(m, JBL_CLIP_5)
    assert c.verdict == "PASS"
    assert max(abs(e) for e in c.ratio_error_pct) < 0.01


def test_uniform_scale_does_not_affect_the_verdict():
    """Proportions are scale-invariant: a correctly shaped model at the wrong
    size must still PASS, because scale is calibrated separately."""
    m = trimesh.creation.box(extents=JBL_CLIP_5.dimensions_mm)
    m.apply_scale(0.37)
    assert compare(m, JBL_CLIP_5).verdict == "PASS"


def test_distorted_proportions_fail():
    d = list(JBL_CLIP_5.dimensions_mm)
    d[0] *= 1.45                                   # one axis 45% too wide
    c = compare(trimesh.creation.box(extents=d), JBL_CLIP_5)
    assert c.verdict == "FAIL"
    assert any("cannot be fixed by rescaling" in n for n in c.notes)


def test_reference_never_modifies_the_mesh():
    m = trimesh.creation.box(extents=[10, 20, 30])
    before = m.vertices.copy()
    compare(m, JBL_CLIP_5)
    assert np.array_equal(m.vertices, before)


def test_real_scans_both_fail_the_reference():
    """Both KIRI captures disagree with JBL's published proportions. Pinned so
    a future change to the diagnostic cannot quietly start passing them."""
    root = Path(__file__).resolve().parents[1]
    for proj, mid, thin in [("jbl-clip-5-test", 33.2, -10.7),
                            ("jbl-clip-5-good-capture", -18.8, -30.2)]:
        npz = root / f"projects/{proj}/revisions/v001.npz"
        if not npz.exists():
            pytest.skip(f"{proj} not present")
        d = np.load(npz)
        m = trimesh.Trimesh(d["vertices"], d["faces"], process=False)
        c = compare(m, JBL_CLIP_5)
        assert c.verdict == "FAIL"
        assert c.ratio_error_pct[1] == pytest.approx(mid, abs=0.5)
        assert c.ratio_error_pct[2] == pytest.approx(thin, abs=0.5)


def test_custom_reference_spec():
    spec = ReferenceSpec("cube", (50.0, 50.0, 50.0), "test")
    assert compare(trimesh.creation.box(extents=[50, 50, 50]), spec).verdict == "PASS"


# --- photo set -------------------------------------------------------------

def _jpg(path, size=(64, 48), exif=True):
    from PIL import Image
    im = Image.new("RGB", size, (120, 130, 140))
    if exif:
        ex = Image.Exif()
        ex[271] = "Apple"; ex[272] = "iPhone 13 Pro"
        im.save(path, "JPEG", exif=ex)
    else:
        im.save(path, "JPEG")
    return path


def test_originals_are_copied_not_moved(tmp_path):
    from reconstruction.photoset import import_photos
    src = tmp_path / "in"; src.mkdir()
    for i in range(3):
        _jpg(src / f"IMG_{i}.jpg")
    root = tmp_path / "proj"
    recs = import_photos(sorted(src.iterdir()), root)
    assert len(recs) == 3
    assert all((src / f"IMG_{i}.jpg").exists() for i in range(3)), "must not move"
    assert (root / "source" / "photos" / "IMG_0.jpg").exists()
    assert (root / "photos" / "IMG_0.jpg").exists()


def test_exif_is_read_and_preserved(tmp_path):
    from reconstruction.photoset import import_photos, read_exif
    src = tmp_path / "in"; src.mkdir()
    _jpg(src / "a.jpg")
    recs = import_photos([src / "a.jpg"], tmp_path / "p")
    assert recs[0].camera_model == "iPhone 13 Pro"
    assert recs[0].camera_make == "Apple"
    kept = tmp_path / "p" / "source" / "photos" / "a.jpg"
    assert read_exif(kept).get("camera_model") == "iPhone 13 Pro"


def test_sha256_recorded_for_every_original(tmp_path):
    from reconstruction.photoset import import_photos
    src = tmp_path / "in"; src.mkdir()
    _jpg(src / "a.jpg")
    r = import_photos([src / "a.jpg"], tmp_path / "p")[0]
    assert len(r.sha256) == 64 and r.bytes > 0


def test_manifest_written(tmp_path):
    from reconstruction.photoset import import_photos, write_manifest
    src = tmp_path / "in"; src.mkdir()
    for i in range(2):
        _jpg(src / f"{i}.jpg")
    root = tmp_path / "p"
    man = write_manifest(import_photos(sorted(src.iterdir()), root), root)
    d = json.loads(man.read_text())
    assert d["summary"]["count"] == 2 and len(d["photos"]) == 2


def test_summary_warns_about_too_few_photos(tmp_path):
    from reconstruction.photoset import import_photos, summarise
    src = tmp_path / "in"; src.mkdir()
    for i in range(3):
        _jpg(src / f"{i}.jpg")
    s = summarise(import_photos(sorted(src.iterdir()), tmp_path / "p"))
    assert not s["usable"]
    assert any("only 3 photos" in n for n in s["notes"])


def test_summary_flags_mixed_resolution(tmp_path):
    from reconstruction.photoset import import_photos, summarise
    src = tmp_path / "in"; src.mkdir()
    _jpg(src / "a.jpg", size=(64, 48))
    _jpg(src / "b.jpg", size=(80, 60))
    s = summarise(import_photos(sorted(src.iterdir()), tmp_path / "p"))
    assert any("mixed resolutions" in n for n in s["notes"])


def test_missing_exif_is_flagged_not_fatal(tmp_path):
    from reconstruction.photoset import import_photos, summarise
    src = tmp_path / "in"; src.mkdir()
    for i in range(3):
        _jpg(src / f"{i}.jpg", exif=False)
    s = summarise(import_photos(sorted(src.iterdir()), tmp_path / "p"))
    assert any("no focal length" in n for n in s["notes"])


# --- COLMAP stage reporting -------------------------------------------------

pycolmap = pytest.importorskip("pycolmap")


def test_dense_reports_unavailable_without_cuda(tmp_path):
    """The honesty requirement: a stage that cannot run says so, and never
    leaves a mesh behind that was not computed."""
    from reconstruction.colmap_backend import (
        run_dense, ColmapResult, Status, cuda_available)
    if cuda_available():
        pytest.skip("this build has CUDA; the unavailable path cannot be tested")
    res = run_dense(tmp_path, tmp_path, ColmapResult())
    st = [s for s in res.stages if s.name == "dense_reconstruction"][0]
    assert st.status is Status.UNAVAILABLE
    assert "CUDA" in st.detail
    assert res.mesh_path is None and res.dense_points == 0


def test_no_images_fails_cleanly(tmp_path):
    from reconstruction.colmap_backend import run_sparse, Status
    empty = tmp_path / "none"; empty.mkdir()
    res = run_sparse(empty, tmp_path / "ws")
    assert res.stages[0].status is Status.FAILED
    assert "no readable images" in res.stages[0].detail
    assert not res.sparse_ok


def test_meshing_refuses_a_sparse_cloud(tmp_path):
    """A sparse SfM cloud is not a surface; meshing it would be a lie."""
    from reconstruction.colmap_backend import mesh_from_points, Status
    p = tmp_path / "few.ply"
    pts = np.random.default_rng(0).random((200, 3)) * 50
    with p.open("w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "end_header\n")
        for q in pts:
            f.write(f"{q[0]} {q[1]} {q[2]}\n")
    mp, st = mesh_from_points(p, tmp_path / "out.ply")
    assert mp is None and st.status is Status.FAILED
    assert "too sparse" in st.detail


def test_result_serialises_with_stage_status(tmp_path):
    from reconstruction.colmap_backend import ColmapResult, Stage, Status
    r = ColmapResult()
    r.stages.append(Stage("x", Status.OK, 1.0, "d"))
    d = r.to_dict()
    assert d["stages"][0]["status"] == "OK"
    assert "sparse_ok" in d and "registration_rate" in d


# --- the two error figures must not be confused ------------------------------
# Session 6 reported "the shortest axis is under-reconstructed by ~15.6% in
# both captures" from axis_error_pct, while ratio_error_pct said -10.7% and
# -30.1%. Both numbers were right; the claim was wrong. axis_error_pct comes
# from a geometric-mean best-fit scale, so its three values sum to zero in log
# space and the third is fixed by the other two. These tests pin that.

def test_best_fit_errors_sum_to_zero_in_log_space():
    """Method B's three figures are constrained, hence not independent."""
    m = trimesh.creation.box(extents=[150.0, 100.0, 40.0])
    c = compare(m, JBL_CLIP_5)
    logs = [np.log(1 + e / 100) for e in c.axis_error_pct]
    assert sum(logs) == pytest.approx(0.0, abs=2e-3)   # rounding of 0.1%


def test_third_best_fit_error_is_determined_by_the_other_two():
    m = trimesh.creation.box(extents=[150.0, 100.0, 40.0])
    c = compare(m, JBL_CLIP_5)
    e0, e1, e2 = (x / 100 for x in c.axis_error_pct)
    assert 1 / ((1 + e0) * (1 + e1)) - 1 == pytest.approx(e2, abs=2e-3)


def test_matching_best_fit_shortest_does_not_imply_matching_ratio():
    """Two scans engineered so method B agrees on the shortest axis while
    method A does not - exactly the JBL situation. A report must not read
    method-B agreement as evidence about that axis."""
    ref = np.array(JBL_CLIP_5.dimensions_mm)
    ref = np.sort(ref)[::-1]
    # scan 1: longest -5%, middle +25%  -> product 1.1875
    # scan 2: longest +21%, middle -2%  -> product 1.1858
    s1 = ref * np.array([0.95, 1.25, 1.0])
    s2 = ref * np.array([1.21, 0.98, 1.0])
    c1 = compare(trimesh.creation.box(extents=s1), JBL_CLIP_5)
    c2 = compare(trimesh.creation.box(extents=s2), JBL_CLIP_5)
    # method B: shortest agrees to within a fraction of a percent
    assert abs(c1.axis_error_pct[2] - c2.axis_error_pct[2]) < 0.5
    # method A: shortest disagrees substantially
    assert abs(c1.ratio_error_pct[2] - c2.ratio_error_pct[2]) > 10


def test_ratio_error_longest_is_zero_by_definition():
    m = trimesh.creation.box(extents=[150.0, 100.0, 40.0])
    assert compare(m, JBL_CLIP_5).ratio_error_pct[0] == 0.0


def test_report_labels_both_methods_and_the_constraint():
    from validation.reference import render_text
    txt = render_text(compare(trimesh.creation.box(extents=[150, 100, 40]),
                              JBL_CLIP_5))
    assert "B: best-fit" in txt and "A: to-longest" in txt
    assert "NOT independent" in txt


def test_real_scans_shortest_axis_disagree_under_method_a():
    """The corrected reading of the two JBL captures: under the independent
    per-axis method they do NOT share a shortest-axis error."""
    root = Path(__file__).resolve().parents[1]
    vals = []
    for proj in ("jbl-clip-5-test", "jbl-clip-5-good-capture"):
        npz = root / f"projects/{proj}/revisions/v001.npz"
        if not npz.exists():
            pytest.skip(f"{proj} not present")
        d = np.load(npz)
        m = trimesh.Trimesh(d["vertices"], d["faces"], process=False)
        vals.append(compare(m, JBL_CLIP_5).ratio_error_pct[2])
    assert abs(vals[0] - vals[1]) > 15, vals      # -10.7 vs -30.1
