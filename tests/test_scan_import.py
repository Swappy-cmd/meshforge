"""Regression tests for importing real photogrammetry scans.

Driven by the first real capture: a JBL Clip 5 scanned with an iPhone 13 Pro
in KIRI Engine, exported as a textured OBJ. That scan is watertight, but every
face carries its own texture coordinates, and a loader that preserves UV seams
reports 182 disconnected non-watertight shells instead of one solid.
"""
import trimesh

from geometry.io import load_mesh
from validation.checks import validate


def test_uv_seams_do_not_shatter_the_mesh(uv_seam_mesh):
    """The whole point: a closed scan must import as ONE watertight body."""
    raw = trimesh.load(str(uv_seam_mesh), force="mesh", process=False)
    assert raw.body_count > 1, "fixture should start fragmented by UV seams"
    assert not raw.is_watertight

    m = load_mesh(uv_seam_mesh)
    assert m.body_count == 1
    assert m.is_watertight
    assert len(m.faces) == len(raw.faces), "face count must be preserved"


def test_welding_preserves_face_order(uv_seam_mesh):
    """Face-index selections are stored across revisions, so face ORDER may
    never change during import."""
    import numpy as np
    raw = trimesh.load(str(uv_seam_mesh), force="mesh", process=False)
    m = load_mesh(uv_seam_mesh)
    assert np.allclose(np.sort(raw.triangles_center, axis=0),
                       np.sort(m.triangles_center, axis=0))
    assert np.allclose(raw.triangles_center, m.triangles_center)


def test_welded_scan_validates_as_printable(uv_seam_mesh):
    r = validate(load_mesh(uv_seam_mesh))
    assert r.printable, [f.message for f in r.errors]
    assert "components" not in {f.check for f in r.warnings}


def test_merge_metadata_is_recorded(uv_seam_mesh):
    m = load_mesh(uv_seam_mesh)
    assert "->" in m.metadata.get("merged_vertices", "")


# --- unit handling -------------------------------------------------------
# The KIRI scan is in metres. Imported as mm it became a 0.197 mm object and
# validation produced nonsense ("fits a 256 mm bed (0.1 x 0.0 x 0.1)").

import pytest

from geometry.io import guess_units, UNIT_TO_MM, MeshLoadError


@pytest.mark.parametrize("diag_mm,expected", [
    (0.1973, "m"),      # the real JBL scan, read as mm
    (0.0086, "m"),      # an ARKit metres export of a small object
    (19.73, None),      # ~20 mm is a perfectly plausible part - do not meddle
    (150.0, None),
    (86.0, None),
])
def test_guess_units(diag_mm, expected):
    assert guess_units(diag_mm)[0] == expected


def test_ambiguous_small_value_still_suggests_something_sane():
    """2.0 could be 2 cm or 2 in; either is a defensible guess, but it must
    not be left unflagged and must land in a plausible size."""
    from geometry.io import UNIT_TO_MM, PLAUSIBLE_MM
    unit, why = guess_units(2.0)
    assert unit is not None and why
    assert PLAUSIBLE_MM[0] <= 2.0 * UNIT_TO_MM[unit] <= PLAUSIBLE_MM[1]


def test_oversized_model_is_flagged_without_a_guess():
    unit, why = guess_units(5000.0)
    assert unit is None and "larger than" in why


def test_guess_units_explains_itself():
    unit, why = guess_units(0.1973)
    assert unit == "m" and "197" in why


def test_import_converts_declared_units(project, plate_stl):
    """plate.stl is 120x80x3 mm; declared as cm it must become 1200x800x30."""
    rev = project.import_mesh(plate_stl, units="cm")
    m = project.load_head()
    assert m.extents[0] == pytest.approx(1200.0)
    assert any("cm -> mm" in n for n in rev.notes)


def test_import_warns_but_does_not_rescale(project, tmp_path, plate):
    """A metre-scale file imported as mm must be flagged, NOT silently fixed."""
    tiny = plate.copy()
    tiny.apply_scale(0.001)            # now 0.12 x 0.08 x 0.003 "mm"
    p = tmp_path / "tiny.stl"
    tiny.export(str(p))
    rev = project.import_mesh(p)       # default mm
    assert rev.metrics["suggested_units"] == "m"
    assert any("SCALE LOOKS WRONG" in n for n in rev.notes)
    # unchanged: the geometry must be exactly what the file said
    assert project.load_head().extents[0] == pytest.approx(0.12, rel=1e-6)


def test_plausible_import_is_not_warned(project, plate_stl):
    rev = project.import_mesh(plate_stl)
    assert rev.metrics["suggested_units"] is None
    assert not any("SCALE" in n for n in rev.notes)


def test_unknown_unit_rejected(plate_stl):
    from geometry.io import load_mesh
    with pytest.raises(MeshLoadError):
        load_mesh(plate_stl, units="furlong")


def test_every_unit_converts(plate_stl):
    from geometry.io import load_mesh
    for u, f in UNIT_TO_MM.items():
        assert load_mesh(plate_stl, units=u).extents[0] == pytest.approx(120.0 * f)
