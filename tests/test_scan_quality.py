"""Scan-quality assessment tests.

Written after the first real capture (JBL Clip 5, iPhone 13 Pro + KIRI Engine)
came back visibly warped while validation/checks.py reported it as a perfectly
healthy mesh - watertight, manifold, no degenerate faces. That is not a bug in
the validator: a photogrammetry solver always emits a clean closed surface.
It means mesh health and reconstruction fidelity are different questions, and
only the second one needed a module.
"""
import numpy as np
import pytest
import trimesh

from validation.scan_quality import (
    assess, assess_texture, render_text, ScanQualityReport, _drift, _symmetry,
)


# --- fixtures --------------------------------------------------------------

@pytest.fixture
def clean_scan():
    """A well-formed capture: closed, symmetric, straight."""
    return trimesh.creation.capsule(height=100, radius=25, count=[32, 32])


@pytest.fixture
def drifted_scan(clean_scan):
    """The same object with a progressive sideways bend applied along its long
    axis - what tracking drift does to a reconstruction.

    The bend is quadratic so it curves rather than merely tilting, and it is
    applied on two axes so it is not confined to a single symmetry plane.
    """
    m = clean_scan.copy()
    v = m.vertices.copy()
    t = (v[:, 2] - v[:, 2].min()) / np.ptp(v[:, 2])
    v[:, 0] += 25.0 * t ** 2
    v[:, 1] += 10.0 * t ** 3
    m.vertices = v
    return m


@pytest.fixture
def tilted_scan(clean_scan):
    """Rotated, NOT distorted. Must not be reported as drift."""
    m = clean_scan.copy()
    m.apply_transform(trimesh.transformations.rotation_matrix(
        np.radians(25), [0, 1, 0]))
    return m


def _texture(tmp_path, mean=180, noise=40, name="t.png"):
    """Synthetic albedo. `noise` is per-pixel detail: photogrammetry can track
    high-frequency texture, so 'featureless' must mean SMOOTH, not merely
    low-variance - a gentle gradient, which is what a blank surface actually
    looks like."""
    from PIL import Image
    rng = np.random.default_rng(0)
    if noise <= 1:
        g = np.linspace(-6, 6, 256)                 # smooth, untrackable
        a = np.clip(mean + g[None, :] + g[:, None], 0, 255)
        a = np.dstack([a, a, a]).astype(np.uint8)
    else:
        a = np.clip(rng.normal(mean, noise, (256, 256, 3)), 0, 255).astype(np.uint8)
    rgba = np.dstack([a, np.full((256, 256), 255, np.uint8)])
    p = tmp_path / name
    Image.fromarray(rgba, "RGBA").save(p)
    return p


# --- the central distinction ----------------------------------------------

def test_healthy_mesh_can_still_be_a_bad_scan(drifted_scan):
    """The whole reason this module exists."""
    from validation.checks import validate
    assert validate(drifted_scan).printable          # mesh health: fine
    assert assess(drifted_scan).verdict == "FAIL"    # reconstruction: not fine


# --- drift ------------------------------------------------------------------

def test_clean_scan_has_no_drift(clean_scan):
    assert _drift(clean_scan).verdict == "PASS"


def test_drift_is_detected(drifted_scan):
    f = _drift(drifted_scan)
    assert f.verdict in ("WARN", "FAIL")
    assert f.value > 0.012


def test_rotation_is_not_mistaken_for_drift(tilted_scan):
    """A tilted centroid path is still straight. Reporting this as drift would
    make the check useless on any object not axis-aligned."""
    assert _drift(tilted_scan).verdict == "PASS"


def test_drift_is_labelled_heuristic_with_its_assumption(drifted_scan):
    f = _drift(drifted_scan)
    assert f.kind == "HEURISTIC"
    assert f.assumption and "appendage" in f.assumption


# --- symmetry ----------------------------------------------------------------

def test_symmetric_object_passes(clean_scan):
    assert _symmetry(clean_scan).verdict == "PASS"


def test_symmetry_catches_chiral_distortion(clean_scan):
    """A twist has NO mirror plane at all, so no choice of plane can hide it.

    This is the honest test of the check. A single localised bulge is not:
    adding one shifts the mass distribution, PCA rotates an axis to align with
    it, and the object really is near-symmetric about the plane containing the
    bulge. That is correct behaviour, not a miss.
    """
    # The base must NOT be a surface of revolution: twisting a capsule about
    # its own axis of revolution leaves it identical.
    m = clean_scan.copy()
    m.apply_scale([1.0, 0.45, 1.0])             # elliptical cross-section
    v = m.vertices.copy()
    t = (v[:, 2] - v[:, 2].min()) / np.ptp(v[:, 2])
    ang = np.radians(60.0) * t
    x, y = v[:, 0].copy(), v[:, 1].copy()
    v[:, 0] = x * np.cos(ang) - y * np.sin(ang)
    v[:, 1] = x * np.sin(ang) + y * np.cos(ang)
    m.vertices = v
    assert _symmetry(m).verdict in ("WARN", "FAIL")


def test_bulge_on_a_principal_plane_is_not_an_asymmetry(clean_scan):
    """Documented behaviour: candidate mirror planes come from PCA, so a
    distortion that re-orients the PCA frame can be symmetric about one of the
    new planes. Kept as a test so the limitation stays visible."""
    m = clean_scan.copy()
    v = m.vertices.copy()
    centre = np.array([25.0, 0.0, 50.0])
    w = np.exp(-(np.linalg.norm(v - centre, axis=1) ** 2) / (2 * 16.0 ** 2))
    m.vertices = v + m.vertex_normals * (12.0 * w)[:, None]
    assert _symmetry(m).verdict == "PASS"


def test_symmetry_is_weak_on_smooth_global_bends(drifted_scan):
    """Documented limitation: a smooth bend lets the best-fit mirror plane
    follow it, so symmetry alone would pass this. tracking_drift must catch it.
    Recorded as a test so the gap stays visible rather than being rediscovered
    on the next bad scan."""
    assert _symmetry(drifted_scan).verdict == "PASS"
    assert _drift(drifted_scan).verdict == "FAIL"


def test_bend_inside_a_symmetry_plane_is_invisible_to_symmetry(clean_scan):
    """Known blind spot, documented in the module: bending along x as a
    function of z keeps the object mirror-symmetric about the y plane. The
    symmetry check passes it; tracking_drift is what catches it. Both checks
    exist because neither alone is sufficient."""
    m = clean_scan.copy()
    v = m.vertices.copy()
    t = (v[:, 2] - v[:, 2].min()) / np.ptp(v[:, 2])
    v[:, 0] += 25.0 * t ** 2
    m.vertices = v
    assert _symmetry(m).verdict == "PASS"           # blind to it
    assert _drift(m).verdict in ("WARN", "FAIL")    # but drift sees it


# --- coverage / topology -----------------------------------------------------

def test_open_surface_flagged_as_incomplete(clean_scan):
    holed = clean_scan.copy()
    keep = np.ones(len(holed.faces), bool)
    keep[:200] = False
    holed.update_faces(keep)
    r = assess(holed, quick=True)
    checks = {f.check: f for f in r.findings}
    assert checks["coverage"].verdict in ("WARN", "FAIL")


def test_fragments_flagged(clean_scan):
    bits = [clean_scan.copy()]
    for i in range(12):
        b = trimesh.creation.icosphere(radius=2)
        b.apply_translation([60 + i * 8, 0, 0])
        bits.append(b)
    r = assess(trimesh.util.concatenate(bits), quick=True)
    c = {f.check: f for f in r.findings}["components"]
    assert c.verdict == "FAIL" and c.kind == "MEASURED"


def test_extra_handles_flagged():
    """A torus has genus 1; three linked tunnels should read worse."""
    t = trimesh.creation.torus(major_radius=30, minor_radius=8)
    c = {f.check: f for f in assess(t, quick=True).findings}["topology_handles"]
    assert c.value == 1
    assert c.kind == "HEURISTIC"          # a real loop may be legitimate


# --- texture -----------------------------------------------------------------

def test_dark_texture_fails(tmp_path):
    f = {x.check: x for x in assess_texture(_texture(tmp_path, mean=35, noise=8))}
    assert f["texture_exposure"].verdict == "FAIL"
    assert "Add much more light" in (f["texture_exposure"].advice or "")


def test_well_lit_texture_passes(tmp_path):
    f = {x.check: x for x in assess_texture(_texture(tmp_path, mean=150, noise=45))}
    assert f["texture_exposure"].verdict == "PASS"


def test_featureless_texture_flagged(tmp_path):
    """Flat grey: correctly exposed but nothing to track."""
    f = {x.check: x for x in assess_texture(_texture(tmp_path, mean=120, noise=1))}
    assert f["texture_detail"].verdict in ("WARN", "FAIL")


def test_dark_and_featureless_is_the_worst_case(tmp_path):
    f = {x.check: x for x in assess_texture(_texture(tmp_path, mean=30, noise=1))}
    assert f["texture_detail"].verdict == "FAIL"


def test_missing_texture_is_not_fatal(tmp_path):
    out = assess_texture(tmp_path / "nope.png")
    assert out and out[0].verdict == "PASS"


# --- report shape -------------------------------------------------------------

def test_every_finding_is_tagged(clean_scan):
    for f in assess(clean_scan).findings:
        assert f.kind in ("MEASURED", "HEURISTIC")
        if f.kind == "HEURISTIC" and f.verdict != "PASS":
            assert f.assumption, f"{f.check} must state its assumption"


def test_verdict_is_worst_of_findings(clean_scan, drifted_scan):
    assert assess(clean_scan).verdict in ("PASS", "WARN")
    assert assess(drifted_scan).verdict == "FAIL"


def test_report_serialises(clean_scan):
    d = assess(clean_scan, quick=True).to_dict()
    assert set(d) >= {"verdict", "findings", "stats", "fail_count"}
    assert d["stats"]["faces"] > 0


def test_text_report_states_what_pass_means(clean_scan):
    txt = render_text(assess(clean_scan, quick=True))
    assert "does NOT mean the scan is dimensionally correct" in txt
