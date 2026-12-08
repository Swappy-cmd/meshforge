import pytest
import trimesh

from exports.exporter import export_mesh, ExportError
from validation.checks import validate


def test_clean_plate_is_printable(plate):
    r = validate(plate)
    assert r.printable and not r.errors


def test_open_mesh_flagged_not_watertight(plate):
    broken = trimesh.Trimesh(vertices=plate.vertices, faces=plate.faces[:-8],
                             process=False)
    r = validate(broken)
    assert not r.printable
    checks = {f.check for f in r.errors}
    assert "watertight" in checks or "open_edges" in checks
    assert any(f.repair_hint == "repair_mesh" for f in r.errors)


def test_thin_wall_warned():
    thin = trimesh.creation.box(extents=[50, 50, 0.3])
    r = validate(thin, min_wall_mm=0.8)
    w = [f for f in r.findings if f.check == "wall_thickness"]
    assert w and w[0].severity == "warning"
    assert w[0].value == pytest.approx(0.3, abs=0.05)


def test_thick_wall_passes():
    thick = trimesh.creation.box(extents=[50, 50, 4.0])
    w = [f for f in validate(thick).findings if f.check == "wall_thickness"]
    assert w and w[0].severity == "ok"


def test_oversize_part_warned(plate):
    big = plate.copy()
    big.apply_scale(10)
    warns = {f.check for f in validate(big, bed_mm=256).warnings}
    assert "bed_size" in warns


def test_multiple_bodies_warned(plate):
    a, b = plate.copy(), plate.copy()
    b.apply_translation([500, 0, 0])
    r = validate(trimesh.util.concatenate([a, b]))
    assert "components" in {f.check for f in r.warnings}


@pytest.mark.parametrize("fmt", ["stl", "3mf", "obj", "ply", "glb"])
def test_export_formats(plate, tmp_path, fmt):
    path, report, notes = export_mesh(plate, tmp_path / f"o.{fmt}", fmt)
    assert path.exists() and path.stat().st_size > 0
    assert report.printable


def test_export_rejects_unknown_format(plate, tmp_path):
    with pytest.raises(ExportError):
        export_mesh(plate, tmp_path / "o.xyzzy", "xyzzy")


def test_export_blocked_on_errors(plate, tmp_path):
    broken = trimesh.Trimesh(vertices=plate.vertices, faces=plate.faces[:-8],
                             process=False)
    with pytest.raises(ExportError, match="validation errors"):
        export_mesh(broken, tmp_path / "b.stl", "stl")


def test_export_forced_with_allow_errors(plate, tmp_path):
    broken = trimesh.Trimesh(vertices=plate.vertices, faces=plate.faces[:-8],
                             process=False)
    path, _, _ = export_mesh(broken, tmp_path / "b.stl", "stl",
                             allow_errors=True)
    assert path.exists()
