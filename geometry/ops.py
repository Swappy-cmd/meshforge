"""Deterministic geometry operation library.

Every function here is plain, inspectable geometry code. No model output ever
reaches these functions except as validated numbers from geometry.schema.

Convention: each op takes (mesh, faces, params) and returns an OpResult. `faces`
is an int array of selected face indices, or None for whole-model ops. Ops never
mutate their input mesh; they return a copy.

Units are millimetres throughout.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Callable

import numpy as np
import trimesh

from .schema import Operation, Params


@dataclass
class OpResult:
    mesh: trimesh.Trimesh
    metrics: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _verts_of(mesh: trimesh.Trimesh, faces: np.ndarray) -> np.ndarray:
    """Unique vertex indices referenced by the given faces."""
    return np.unique(mesh.faces[faces].ravel())


def _require_faces(faces: Optional[np.ndarray], op: str) -> np.ndarray:
    if faces is None or len(faces) == 0:
        raise ValueError(f"'{op}' needs a non-empty face selection")
    return np.asarray(faces, dtype=np.int64)


def _pivot(mesh: trimesh.Trimesh, vids: np.ndarray, about: str) -> np.ndarray:
    if about == "origin":
        return np.zeros(3)
    pts = mesh.vertices[vids]
    if about == "bbox_center":
        return (pts.min(axis=0) + pts.max(axis=0)) / 2.0
    return pts.mean(axis=0)


def _selection_area(mesh: trimesh.Trimesh, faces: np.ndarray) -> float:
    return float(mesh.area_faces[faces].sum())


def _bbox_metrics(before: trimesh.Trimesh, after: trimesh.Trimesh) -> dict:
    return {
        "bbox_before_mm": [round(v, 3) for v in before.extents.tolist()],
        "bbox_after_mm": [round(v, 3) for v in after.extents.tolist()],
        "vertices": int(len(after.vertices)),
        "faces": int(len(after.faces)),
        "watertight": bool(after.is_watertight),
    }


def _neighbors(mesh: trimesh.Trimesh) -> list:
    return mesh.vertex_neighbors


def _laplacian_subset(
    mesh: trimesh.Trimesh, vids: np.ndarray, iterations: int, strength: float
) -> np.ndarray:
    """Laplacian smoothing restricted to `vids`. Vertices outside the set act as
    fixed anchors, so the selection blends into surrounding geometry."""
    verts = mesh.vertices.copy()
    nbrs = _neighbors(mesh)
    vset = set(int(v) for v in vids)
    strength = float(np.clip(strength, 0.0, 1.0))
    for _ in range(max(1, int(iterations))):
        new = verts.copy()
        for v in vids:
            n = nbrs[v]
            if len(n) == 0:
                continue
            new[v] = verts[v] + strength * (verts[n].mean(axis=0) - verts[v])
        verts = new
    return verts


def _boundary_vertices(mesh: trimesh.Trimesh, faces: np.ndarray) -> np.ndarray:
    """Vertices on the rim of the selection: referenced by both selected and
    unselected faces."""
    mask = np.zeros(len(mesh.faces), dtype=bool)
    mask[faces] = True
    inside = set(np.unique(mesh.faces[mask].ravel()).tolist())
    outside = set(np.unique(mesh.faces[~mask].ravel()).tolist())
    return np.array(sorted(inside & outside), dtype=np.int64)


# ---------------------------------------------------------------------------
# selection-scoped operations
# ---------------------------------------------------------------------------

def scale_region(mesh, faces, p: Params) -> OpResult:
    faces = _require_faces(faces, "scale_region")
    out = mesh.copy()
    vids = _verts_of(out, faces)
    s = p.scale
    svec = np.array([s, s, s], float) if np.isscalar(s) or isinstance(s, float) \
        else np.asarray(s, float)
    if svec.size == 1:
        svec = np.repeat(svec, 3)
    pivot = _pivot(out, vids, p.about)
    area_before = _selection_area(out, faces)
    out.vertices[vids] = (out.vertices[vids] - pivot) * svec + pivot
    area_after = _selection_area(out, faces)
    m = _bbox_metrics(mesh, out)
    m.update({
        "scale": svec.round(4).tolist(),
        "pivot_mm": [round(v, 3) for v in pivot.tolist()],
        "selection_area_before_mm2": round(area_before, 3),
        "selection_area_after_mm2": round(area_after, 3),
        "area_change_pct": round((area_after / area_before - 1) * 100, 2)
        if area_before > 0 else 0.0,
    })
    return OpResult(out, m, [
        f"Scaled {len(vids)} vertices by {svec.round(3).tolist()} about {p.about}."
    ])


def move_region(mesh, faces, p: Params) -> OpResult:
    faces = _require_faces(faces, "move_region")
    out = mesh.copy()
    vids = _verts_of(out, faces)
    off = np.asarray(p.offset_mm, float)
    if off.size != 3:
        raise ValueError("offset_mm must have 3 components")
    out.vertices[vids] += off
    m = _bbox_metrics(mesh, out)
    m["offset_mm"] = off.round(4).tolist()
    m["moved_vertices"] = int(len(vids))
    return OpResult(out, m, [
        f"Translated {len(vids)} vertices by {off.round(3).tolist()} mm."
    ])


def delete_region(mesh, faces, p: Params) -> OpResult:
    faces = _require_faces(faces, "delete_region")
    out = mesh.copy()
    keep = np.ones(len(out.faces), dtype=bool)
    keep[faces] = False
    out.update_faces(keep)
    out.remove_unreferenced_vertices()
    filled = False
    if p.fill_holes:
        try:
            filled = bool(trimesh.repair.fill_holes(out))
        except Exception:
            filled = False
    m = _bbox_metrics(mesh, out)
    m.update({"faces_removed": int(len(faces)), "holes_filled": filled})
    note = f"Removed {len(faces)} faces."
    note += " Resulting hole filled." if filled else " Hole left open."
    return OpResult(out, m, [note])


def smooth_region(mesh, faces, p: Params) -> OpResult:
    faces = _require_faces(faces, "smooth_region")
    out = mesh.copy()
    vids = _verts_of(out, faces)
    out.vertices = _laplacian_subset(out, vids, p.iterations, p.strength)
    m = _bbox_metrics(mesh, out)
    m.update({"smoothed_vertices": int(len(vids)), "iterations": p.iterations,
              "strength": p.strength})
    return OpResult(out, m, [
        f"Laplacian-smoothed {len(vids)} vertices, "
        f"{p.iterations} iterations at strength {p.strength}."
    ])


def offset_region(mesh, faces, p: Params) -> OpResult:
    """Push selected faces along their vertex normals. Positive = outward.

    This is the clearance operation: to open up a connector cutout by 0.4 mm,
    select the cutout wall and offset by -0.4 (inward wall = wider hole)."""
    faces = _require_faces(faces, "offset_region")
    out = mesh.copy()
    vids = _verts_of(out, faces)
    normals = out.vertex_normals[vids]
    d = float(p.distance_mm)
    out.vertices[vids] = out.vertices[vids] + normals * d
    m = _bbox_metrics(mesh, out)
    m.update({"distance_mm": d, "offset_vertices": int(len(vids))})
    return OpResult(out, m, [
        f"Offset {len(vids)} vertices {d:+.3f} mm along their normals."
    ])


def fillet_region(mesh, faces, p: Params) -> OpResult:
    """Approximate fillet: constrained smoothing of the selection rim.

    A true constant-radius fillet needs a B-rep; this is a mesh approximation
    and is reported as such. Iteration count scales with requested radius."""
    faces = _require_faces(faces, "fillet_region")
    out = mesh.copy()
    rim = _boundary_vertices(out, faces)
    if len(rim) == 0:
        rim = _verts_of(out, faces)
    r = float(p.radius_mm)
    scale = float(np.linalg.norm(out.extents))
    iters = int(np.clip(round(r / max(scale, 1e-6) * 400), 2, 40))
    out.vertices = _laplacian_subset(out, rim, iters, 0.5)
    m = _bbox_metrics(mesh, out)
    m.update({"radius_mm_requested": r, "rim_vertices": int(len(rim)),
              "iterations": iters, "exact": False})
    return OpResult(out, m, [
        f"Approximated a {r} mm fillet by smoothing {len(rim)} rim vertices "
        f"over {iters} iterations.",
        "NOTE: mesh approximation, not a constant-radius B-rep fillet.",
    ])


def mirror_region(mesh, faces, p: Params) -> OpResult:
    faces = _require_faces(faces, "mirror_region")
    out = mesh.copy()
    axis = {"yz": 0, "xz": 1, "xy": 2}[p.plane]
    piece = out.submesh([faces], append=True)
    centre = out.bounds.mean(axis=0)
    v = piece.vertices.copy()
    v[:, axis] = 2 * centre[axis] - v[:, axis]
    mirrored = trimesh.Trimesh(vertices=v, faces=piece.faces[:, ::-1], process=False)
    combined = trimesh.util.concatenate([out, mirrored])
    m = _bbox_metrics(mesh, combined)
    m.update({"plane": p.plane, "mirrored_faces": int(len(piece.faces))})
    return OpResult(combined, m, [
        f"Mirrored {len(piece.faces)} faces across the {p.plane} plane "
        f"through the model centre."
    ])


# ---------------------------------------------------------------------------
# whole-model operations
# ---------------------------------------------------------------------------

def thicken_shell(mesh, faces, p: Params) -> OpResult:
    """Give an open surface a wall thickness by building an inner offset shell.

    For a watertight solid this instead hollows it to the requested wall."""
    out = mesh.copy()
    t = float(p.thickness_mm)
    inner = out.copy()
    inner.vertices = inner.vertices - inner.vertex_normals * t
    inner.invert()
    solid = trimesh.util.concatenate([out, inner])
    solid.merge_vertices()
    try:
        trimesh.repair.fix_normals(solid)
    except Exception:
        pass
    m = _bbox_metrics(mesh, solid)
    m.update({"thickness_mm": t})
    return OpResult(solid, m, [
        f"Built a {t} mm shell ({len(out.faces)} outer + {len(inner.faces)} inner faces).",
        "NOTE: normal-offset shell; self-intersects on high-curvature concavities.",
    ])


def uniform_scale(mesh, faces, p: Params) -> OpResult:
    out = mesh.copy()
    f = float(p.factor)
    out.apply_scale(f)
    m = _bbox_metrics(mesh, out)
    m["factor"] = f
    return OpResult(out, m, [f"Scaled whole model by {f}."])


def set_dimension(mesh, faces, p: Params) -> OpResult:
    """Calibration: scale so a chosen axis measures target_mm."""
    out = mesh.copy()
    ext = out.extents
    axis = p.axis
    if axis == "longest":
        axis = "xyz"[int(np.argmax(ext))]
    elif axis == "shortest":
        axis = "xyz"[int(np.argmin(ext))]
    if axis == "diagonal":
        current = float(np.linalg.norm(ext))
    else:
        current = float(ext[{"x": 0, "y": 1, "z": 2}[axis]])
    if current <= 1e-9:
        raise ValueError(f"model has zero extent along {p.axis}; cannot calibrate")
    factor = float(p.target_mm) / current
    uniform = p.uniform is not False or axis == "diagonal"
    if uniform:
        out.apply_scale(factor)
    else:
        # non-uniform: only the chosen axis changes. Image-to-3D models get
        # width/height right but depth systematically wrong (JBL Clip 5:
        # +14 % thick with front+back views); this corrects that axis alone.
        vec = [1.0, 1.0, 1.0]
        vec[{"x": 0, "y": 1, "z": 2}[axis]] = factor
        out.apply_scale(vec)
    m = _bbox_metrics(mesh, out)
    m.update({"axis": axis, "axis_requested": p.axis,
              "measured_mm": round(current, 4), "uniform": uniform,
              "target_mm": p.target_mm, "factor": round(factor, 6)})
    label = f"{p.axis} ({axis})" if axis != p.axis else axis
    return OpResult(out, m, [
        f"{label} measured {current:.3f} mm, target {p.target_mm} mm "
        f"-> scaled {'model' if uniform else 'that axis only'} by {factor:.6f}."
    ])


def center_model(mesh, faces, p: Params) -> OpResult:
    out = mesh.copy()
    out.apply_translation(-out.bounds.mean(axis=0))
    m = _bbox_metrics(mesh, out)
    return OpResult(out, m, ["Centred bounding box on the origin."])


def rotate_model(mesh, faces, p: Params) -> OpResult:
    """Rotate the whole model about its own centre.

    Scans routinely arrive Y-up (ARKit/USD) while MeshForge and print beds are
    Z-up, so the object shows up lying on its side. This is the explicit,
    undoable fix - orientation is never changed silently on import.
    """
    out = mesh.copy()
    axis_vec = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}.get(p.axis)
    if axis_vec is None:
        raise ValueError(f"rotate_model needs axis x, y or z (got {p.axis!r})")
    deg = float(p.degrees)
    centre = out.bounds.mean(axis=0)
    T = trimesh.transformations.rotation_matrix(
        np.radians(deg), axis_vec, point=centre)
    out.apply_transform(T)
    m = _bbox_metrics(mesh, out)
    m.update({"axis": p.axis, "degrees": deg,
              "centre_mm": [round(float(v), 3) for v in centre]})
    return OpResult(out, m, [
        f"Rotated the model {deg:g}deg about {p.axis} through its centre "
        f"{np.round(centre, 2).tolist()}.",
        f"Bounding box {np.round(mesh.extents, 2).tolist()} -> "
        f"{np.round(out.extents, 2).tolist()} mm.",
    ])


def remove_fragments(mesh, faces, p: Params) -> OpResult:
    """Drop disconnected bodies below `min_fraction` of the largest body's
    face count. Marching-cubes output (generative backends) and scans both
    shed tiny floating crumbs that would otherwise print as loose specks or
    fail slicing. The largest body is always kept.

    Implemented with connected-component labels and a face mask, NOT
    `mesh.split()`: on a TRELLIS.2 output (2.2 M faces, 992 bodies) split()
    exhausted 58 GB of RAM and was OOM-killed. Labelling is O(faces)."""
    labels = trimesh.graph.connected_component_labels(
        mesh.face_adjacency, node_count=len(mesh.faces))
    counts = np.bincount(labels)
    if len(counts) <= 1:
        return OpResult(mesh.copy(), _bbox_metrics(mesh, mesh) | {"removed": 0},
                        ["Single body; nothing to remove."])
    biggest = int(counts.max())
    thresh = max(1, int(biggest * float(p.min_fraction)))
    keep_labels = np.where(counts >= thresh)[0]
    keep_faces = np.isin(labels, keep_labels)
    dropped = sorted((int(c) for c in counts[counts < thresh]), reverse=True)
    out = mesh.copy()
    out.update_faces(keep_faces)
    out.remove_unreferenced_vertices()
    m = _bbox_metrics(mesh, out)
    m.update({"bodies_before": int(len(counts)), "bodies_after": int(len(keep_labels)),
              "removed": len(dropped), "removed_face_counts": dropped[:10],
              "threshold_faces": thresh})
    return OpResult(out, m, [
        f"Removed {len(dropped)} fragment(s) with fewer than {thresh} faces "
        f"({sum(dropped)} faces total); {len(keep_labels)} body/bodies kept."
    ])


def repair_mesh(mesh, faces, p: Params) -> OpResult:
    out = mesh.copy()
    before = {"faces": len(out.faces), "watertight": bool(out.is_watertight)}
    notes = []
    try:
        out.update_faces(out.nondegenerate_faces())
        out.update_faces(out.unique_faces())
    except Exception as e:
        notes.append(f"face cleanup partial: {e}")
    out.remove_unreferenced_vertices()
    out.merge_vertices()
    try:
        trimesh.repair.fix_normals(out)
        trimesh.repair.fix_inversion(out)
        trimesh.repair.fix_winding(out)
    except Exception as e:
        notes.append(f"normal repair partial: {e}")
    filled = False
    try:
        filled = bool(trimesh.repair.fill_holes(out))
    except Exception:
        pass
    m = _bbox_metrics(mesh, out)
    m.update({"faces_before": before["faces"], "faces_after": int(len(out.faces)),
              "watertight_before": before["watertight"],
              "watertight_after": bool(out.is_watertight),
              "holes_filled": filled})
    notes.insert(0, (
        f"Repair: {before['faces']} -> {len(out.faces)} faces, "
        f"watertight {before['watertight']} -> {out.is_watertight}."
    ))
    return OpResult(out, m, notes)


REGISTRY: dict[Operation, Callable] = {
    Operation.SCALE_REGION: scale_region,
    Operation.MOVE_REGION: move_region,
    Operation.DELETE_REGION: delete_region,
    Operation.SMOOTH_REGION: smooth_region,
    Operation.OFFSET_REGION: offset_region,
    Operation.FILLET_REGION: fillet_region,
    Operation.MIRROR_REGION: mirror_region,
    Operation.THICKEN_SHELL: thicken_shell,
    Operation.UNIFORM_SCALE: uniform_scale,
    Operation.SET_DIMENSION: set_dimension,
    Operation.CENTER_MODEL: center_model,
    Operation.ROTATE_MODEL: rotate_model,
    Operation.REMOVE_FRAGMENTS: remove_fragments,
    Operation.REPAIR_MESH: repair_mesh,
}
