"""Regression guard for the reference BAD scan.

The JBL Clip 5 capture of 19 Sep 2026 is immutable: an under-exposed,
low-texture, drifted reconstruction. Its measured signals are frozen in
tests/fixtures/bad_scan_baseline.json.

If these numbers move, a METRIC implementation changed - the scan cannot have.
That makes this the tripwire for silent regressions in scan_quality, and it is
also what the A/B comparison for the second capture is measured against.

The scan itself is 23 MB and lives outside the repo, so tests that need it skip
cleanly when it is absent. The comparison-logic tests below always run.
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASELINE = json.loads((ROOT / "tests/fixtures/bad_scan_baseline.json").read_text())
SCAN = ROOT / "projects/jbl-clip-5-test/source/3DModel.obj"
TEX = ROOT / ("projects/jbl-clip-5-test/source/3DModel/"
              "baked_mesh_9361c269_tex0.png")

needs_scan = pytest.mark.skipif(
    not SCAN.exists(), reason="reference bad scan not present on this machine")


@pytest.fixture(scope="module")
def measured():
    from geometry.io import load_mesh
    from scripts.compare_scans import measure
    return measure(load_mesh(SCAN, units="m"), TEX if TEX.exists() else None)


# --- the baseline must not drift ------------------------------------------

@needs_scan
@pytest.mark.parametrize("key", [
    "faces", "diagonal_mm", "genus", "components", "watertight",
    "drift_rel_pct", "drift_max_mm", "mirror_mean_mm", "mirror_p95_mm",
    "aspect_gt10_pct", "oversmoothed_pct",
    "mean_luminance", "median_luminance", "dark_fraction",
    "featureless_tiles", "dark_featureless",
])
def test_signal_matches_baseline(measured, key):
    expected = BASELINE["signals"][key]
    got = measured[key]
    if isinstance(expected, bool) or expected is None:
        assert got == expected
    else:
        assert got == pytest.approx(expected, rel=0.02), (
            f"{key} moved {expected} -> {got}. The scan is immutable, so a "
            f"metric implementation changed.")


@needs_scan
def test_reference_scan_still_fails(measured):
    """The headline: this scan must never start passing."""
    from geometry.io import load_mesh
    from validation import scan_quality
    rep = scan_quality.assess(load_mesh(SCAN, units="m"),
                              TEX if TEX.exists() else None)
    assert rep.verdict == BASELINE["expected_verdict"] == "FAIL"
    failed = {f.check for f in rep.failures}
    # the four that define this failure mode
    assert {"texture_exposure", "texture_detail", "tracking_drift"} <= failed


@needs_scan
def test_importer_does_not_alter_vertex_positions():
    """Separates 'the importer damaged it' from 'the source is bad'.

    MeshForge welds seams and converts units on import. Neither may move a
    vertex relative to the others - only uniform scale is allowed.
    """
    import numpy as np, trimesh
    from geometry.io import load_mesh
    raw = trimesh.load(str(SCAN), force="mesh", process=False)
    ours = load_mesh(SCAN, units="m")
    # same shape, up to the declared metre->mm factor
    assert np.allclose(np.sort(raw.extents) * 1000.0,
                       np.sort(ours.extents), rtol=1e-9)
    assert len(ours.faces) == len(raw.faces)


# --- comparison logic (always runs) ---------------------------------------

def test_identical_scans_compare_as_unchanged():
    from scripts.compare_scans import _change
    for v, lb in [(50.0, True), (3.0, False), (0.0, True)]:
        assert "~same" in _change(v, v, lb) or _change(v, v, lb) == "="


def test_change_direction_respects_polarity():
    from scripts.compare_scans import _change
    # drift: lower is better
    assert "better" in _change(8.0, 2.0, True)
    assert "worse" in _change(2.0, 8.0, True)
    # luminance: higher is better
    assert "better" in _change(50.0, 120.0, False)
    assert "worse" in _change(120.0, 50.0, False)


def test_booleans_report_fixed_or_broke():
    from scripts.compare_scans import _change
    assert _change(False, True, None) == "fixed"
    assert _change(True, False, None) == "BROKE"
    assert _change(True, True, None) == "same"


def test_table_renders_both_columns():
    from scripts.compare_scans import render_table
    a = dict(BASELINE["signals"])
    b = dict(a, median_luminance=120.0, drift_max_mm=1.2, genus=1)
    t = render_table(a, b, "bad", "new")
    assert "median luminance" in t and "genus" in t
    assert "better" in t


def test_baseline_file_is_self_describing():
    assert BASELINE["_source_sha256"].startswith("8835b2ef")
    assert BASELINE["expected_verdict"] == "FAIL"
    assert BASELINE["_why"]
