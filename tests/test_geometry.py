import trimesh
import numpy as np
import pytest

from geometry.ops import REGISTRY
from geometry.schema import Operation, Params


def run(op, mesh, faces, **kw):
    return REGISTRY[op](mesh, faces, Params(**kw))


def test_scale_region_changes_only_selection(plate, vent_faces):
    r = run(Operation.SCALE_REGION, plate, np.array(vent_faces), scale=1.2)
    assert r.metrics["area_change_pct"] == pytest.approx(44.0, abs=0.5)
    assert len(r.mesh.faces) == len(plate.faces)


def test_inplane_scale_preserves_thickness(plate, vent_faces):
    r = run(Operation.SCALE_REGION, plate, np.array(vent_faces),
            scale=[1.2, 1.2, 1.0])
    assert r.mesh.extents[2] == pytest.approx(plate.extents[2])
    assert r.metrics["area_change_pct"] == pytest.approx(20.0, abs=0.5)


def test_move_region_offsets_exactly(plate, vent_faces):
    faces = np.array(vent_faces)
    before = plate.vertices[np.unique(plate.faces[faces])].copy()
    r = run(Operation.MOVE_REGION, plate, faces, offset_mm=[-0.5, 0, 0])
    after = r.mesh.vertices[np.unique(r.mesh.faces[faces])]
    assert np.allclose(after - before, [-0.5, 0, 0])


def test_uniform_scale(plate):
    r = run(Operation.UNIFORM_SCALE, plate, None, factor=2.0)
    assert np.allclose(r.mesh.extents, plate.extents * 2)


@pytest.mark.parametrize("axis,idx", [("x", 0), ("y", 1), ("z", 2)])
def test_set_dimension_calibrates(plate, axis, idx):
    r = run(Operation.SET_DIMENSION, plate, None, axis=axis, target_mm=142.5)
    assert r.mesh.extents[idx] == pytest.approx(142.5, rel=1e-9)


def test_set_dimension_diagonal(plate):
    r = run(Operation.SET_DIMENSION, plate, None, axis="diagonal", target_mm=200.0)
    assert float(np.linalg.norm(r.mesh.extents)) == pytest.approx(200.0, rel=1e-9)


def test_center_model(plate):
    r = run(Operation.CENTER_MODEL, plate, None)
    assert np.allclose(r.mesh.bounds.mean(axis=0), 0, atol=1e-9)


def test_delete_region_removes_faces(plate, vent_faces):
    r = run(Operation.DELETE_REGION, plate, np.array(vent_faces), fill_holes=False)
    assert len(r.mesh.faces) == len(plate.faces) - len(vent_faces)


def test_offset_region_moves_along_normals(plate, vent_faces):
    r = run(Operation.OFFSET_REGION, plate, np.array(vent_faces), distance_mm=-0.4)
    assert r.metrics["distance_mm"] == -0.4
    assert len(r.mesh.faces) == len(plate.faces)


def test_smooth_region_keeps_topology(plate, vent_faces):
    r = run(Operation.SMOOTH_REGION, plate, np.array(vent_faces), iterations=3)
    assert len(r.mesh.faces) == len(plate.faces)
    assert len(r.mesh.vertices) == len(plate.vertices)


def test_thicken_shell_adds_geometry(plate):
    r = run(Operation.THICKEN_SHELL, plate, None, thickness_mm=1.0)
    assert len(r.mesh.faces) > len(plate.faces)


def test_mirror_region_appends(plate, vent_faces):
    r = run(Operation.MIRROR_REGION, plate, np.array(vent_faces), plane="yz")
    assert len(r.mesh.faces) == len(plate.faces) + len(vent_faces)


def test_repair_reports_before_and_after(plate):
    r = run(Operation.REPAIR_MESH, plate, None)
    assert r.metrics["watertight_after"] is True


def test_selection_required(plate):
    with pytest.raises(ValueError):
        run(Operation.SCALE_REGION, plate, None, scale=1.2)


def test_ops_do_not_mutate_input(plate, vent_faces):
    before = plate.vertices.copy()
    run(Operation.SCALE_REGION, plate, np.array(vent_faces), scale=1.5)
    assert np.allclose(plate.vertices, before)


# --- rotate_model ---------------------------------------------------------
# Added after the first real scan: KIRI/ARKit exports are Y-up, MeshForge and
# print beds are Z-up, so the object imports lying on its side.

def test_rotate_swaps_axes(plate):
    """90 deg about x maps the y extent onto z and vice versa."""
    r = run(Operation.ROTATE_MODEL, plate, None, axis="x", degrees=90)
    assert r.mesh.extents[0] == pytest.approx(plate.extents[0])
    assert r.mesh.extents[1] == pytest.approx(plate.extents[2], abs=1e-6)
    assert r.mesh.extents[2] == pytest.approx(plate.extents[1], abs=1e-6)


def test_rotate_preserves_volume_and_topology(plate):
    r = run(Operation.ROTATE_MODEL, plate, None, axis="z", degrees=37.5)
    assert r.mesh.volume == pytest.approx(plate.volume, rel=1e-9)
    assert len(r.mesh.faces) == len(plate.faces)
    assert r.mesh.is_watertight


def test_rotate_360_is_identity(plate):
    import numpy as np
    r = run(Operation.ROTATE_MODEL, plate, None, axis="y", degrees=360)
    assert np.allclose(r.mesh.vertices, plate.vertices, atol=1e-9)


def test_rotate_is_about_centre_not_origin(plate):
    """Rotating about the origin would fling an off-centre model away."""
    import numpy as np
    off = plate.copy()
    off.apply_translation([500, 0, 0])
    r = run(Operation.ROTATE_MODEL, off, None, axis="z", degrees=90)
    assert np.allclose(r.mesh.bounds.mean(axis=0), off.bounds.mean(axis=0),
                       atol=1e-9)


def test_rotate_rejects_bad_axis(plate):
    with pytest.raises(ValueError):
        run(Operation.ROTATE_MODEL, plate, None, axis="diagonal", degrees=90)


# --- remove_fragments ------------------------------------------------------
# Hunyuan3D output (seed 1) carried 72-, 8-, 1- and 1-face crumbs beside the
# 569 760-face body; scans shed similar debris.

def test_remove_fragments_drops_crumbs(plate):
    """Crumb must be genuinely tiny relative to the body (real ones are
    ~0.01%); an 80-face sphere beside a 148-face plate is not debris."""
    body = plate.subdivide().subdivide()            # 2368 faces
    crumb = trimesh.creation.icosphere(subdivisions=0, radius=0.5)   # 20 faces
    crumb.apply_translation([300, 0, 0])
    m = trimesh.util.concatenate([body, crumb])
    assert m.body_count == 2
    r = run(Operation.REMOVE_FRAGMENTS, m, None)     # default 1%
    assert r.mesh.body_count == 1
    assert len(r.mesh.faces) == len(body.faces)
    assert r.metrics["removed"] == 1


def test_remove_fragments_keeps_legitimate_second_body(plate):
    """A second body of comparable size is a multi-part print, not debris."""
    b = plate.copy(); b.apply_translation([300, 0, 0])
    r = run(Operation.REMOVE_FRAGMENTS, trimesh.util.concatenate([plate, b]), None)
    assert r.mesh.body_count == 2 and r.metrics["removed"] == 0


def test_remove_fragments_never_removes_the_largest(plate):
    r = run(Operation.REMOVE_FRAGMENTS, plate, None, min_fraction=0.99)
    assert len(r.mesh.faces) == len(plate.faces)


def test_set_dimension_non_uniform_scales_one_axis_only():
    import numpy as np, trimesh
    from geometry.ops import set_dimension
    from geometry.schema import Params
    m = trimesh.creation.box(extents=[134.5, 86.3, 53.0])
    r = set_dimension(m, None, Params(axis="shortest", target_mm=46.0, uniform=False))
    assert np.allclose(r.mesh.extents, [134.5, 86.3, 46.0], atol=1e-6)
    assert r.metrics["uniform"] is False and r.metrics["axis"] == "z"
    r2 = set_dimension(m, None, Params(axis="shortest", target_mm=46.0))
    assert np.allclose(r2.mesh.extents, np.array([134.5, 86.3, 53.0]) * 46 / 53, atol=1e-6)


def test_remove_fragments_scales_to_many_bodies():
    """TRELLIS.2 output had 992 bodies in 2.2 M faces; mesh.split() on that
    was OOM-killed at 58 GB. The op must handle ~1000 bodies cheaply."""
    import time
    body = trimesh.creation.box(extents=[100, 100, 100])
    for _ in range(4):
        body = body.subdivide()                      # 3072 faces; 1% = 30 > 20
    bits = [body]
    for i in range(1000):
        b = trimesh.creation.icosphere(subdivisions=0, radius=0.5)   # 20 faces
        b.apply_translation([300 + (i % 40) * 3, (i // 40) * 3, 0])
        bits.append(b)
    m = trimesh.util.concatenate(bits)
    assert m.body_count == 1001
    t = time.time()
    r = run(Operation.REMOVE_FRAGMENTS, m, None)
    assert time.time() - t < 10
    assert r.mesh.body_count == 1 and r.metrics["removed"] == 1000
