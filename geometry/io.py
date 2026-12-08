"""Mesh loading/saving. Handles scenes (GLB/GLTF/OBJ) by flattening to one mesh."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import trimesh

SUPPORTED_IMPORT = {".stl", ".obj", ".ply", ".glb", ".gltf", ".off", ".3mf"}

# MeshForge works in millimetres everywhere.
UNIT_TO_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, "inch": 25.4}

# A hand-held scan or a printable part lives roughly in this range. Outside it,
# the declared unit is almost certainly wrong.
PLAUSIBLE_MM = (5.0, 2000.0)

# Roughly the size of a thing you scan by hand or put on a print bed. Used only
# to rank unit guesses, never to change geometry.
TYPICAL_MM = 100.0


class MeshLoadError(RuntimeError):
    pass


def guess_units(diagonal_mm: float) -> tuple[str | None, str]:
    """Given a bounding-box diagonal interpreted as mm, suggest the unit the
    file was probably written in.

    Returns (suggested_unit, human explanation). suggested_unit is None when
    the size is already plausible. This NEVER rescales anything - it only
    reports, so the caller can tell the user and let them decide.

    Candidates are scored by how close they land to a typical hand-held /
    printable object rather than taken first-match: a 2 mm diagonal read as
    metres would be 2 m (just inside the plausible range) but read as cm is
    20 mm, which is far more likely to be what was meant.
    """
    lo, hi = PLAUSIBLE_MM
    if lo <= diagonal_mm <= hi:
        return None, ""
    if diagonal_mm <= 0:
        return None, "the model has zero size"

    best, best_score = None, None
    for unit, factor in (("cm", 10.0), ("m", 1000.0), ("in", 25.4)):
        size = diagonal_mm * factor
        if not (lo <= size <= hi):
            continue
        score = abs(math.log10(size) - math.log10(TYPICAL_MM))
        if best_score is None or score < best_score:
            best, best_score = (unit, size), score

    if best:
        unit, size = best
        return unit, (
            f"the model is {diagonal_mm:.4f} mm across, which is not a "
            f"plausible physical size; read as {unit} it would be "
            f"{size:.1f} mm")
    if diagonal_mm > hi:
        return None, (f"the model is {diagonal_mm:.0f} mm across - larger than "
                      "any common print bed; check the source units")
    return None, (f"the model is {diagonal_mm:.4f} mm across, which looks "
                  "implausible; check the source units")


def load_mesh(path: str | Path, units: str = "mm") -> trimesh.Trimesh:
    """Load a mesh and convert it to millimetres.

    `units` declares what the FILE is in. It defaults to "mm" so existing
    behaviour is unchanged; nothing is ever rescaled without being asked.
    """
    if units not in UNIT_TO_MM:
        raise MeshLoadError(f"unknown unit '{units}'; "
                            f"expected one of {sorted(UNIT_TO_MM)}")
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_IMPORT:
        raise MeshLoadError(
            f"unsupported extension '{path.suffix}'; "
            f"expected {sorted(SUPPORTED_IMPORT)}")
    try:
        obj = trimesh.load(str(path), force="mesh", process=False)
    except Exception as e:
        raise MeshLoadError(f"could not parse {path.name}: {e}") from e

    if isinstance(obj, trimesh.Scene):
        geoms = [g for g in obj.geometry.values()
                 if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            raise MeshLoadError(f"{path.name} contains no triangle geometry")
        obj = trimesh.util.concatenate(geoms)
    if not isinstance(obj, trimesh.Trimesh):
        raise MeshLoadError(f"{path.name} did not yield a triangle mesh")
    if len(obj.faces) == 0:
        raise MeshLoadError(f"{path.name} has no faces")
    # Weld coincident vertices.
    #
    # Two separate formats need this for different reasons:
    #
    #  * STL stores every triangle with its own copy of each vertex, so an
    #    unmerged STL shares no edges and reads as non-watertight.
    #  * A TEXTURED scan (OBJ/GLB from KIRI Engine, Polycam, Object Capture,
    #    ...) splits vertices along UV and normal seams. trimesh's default
    #    merge preserves those seams, so a perfectly closed scan imports as
    #    hundreds of disconnected, non-watertight shells. Measured on a real
    #    KIRI Engine capture: 182 bodies / not watertight, versus 1 body /
    #    watertight once the seams are welded.
    #
    # MeshForge edits and exports geometry (STL/3MF carry no UVs), so welding
    # across texture seams costs nothing we use and is what makes validation,
    # component counting and hole filling meaningful. Merging remaps indices
    # only: face count and face ORDER are preserved, which face-index
    # selections depend on.
    n_before = len(obj.vertices)
    obj.merge_vertices(merge_tex=True, merge_norm=True)
    if len(obj.vertices) != n_before:
        obj.metadata["merged_vertices"] = f"{n_before} -> {len(obj.vertices)}"

    factor = UNIT_TO_MM[units]
    if factor != 1.0:
        obj.apply_scale(factor)
        obj.metadata["unit_conversion"] = f"{units} -> mm (x{factor:g})"
    obj.metadata["source_units"] = units
    return obj


def save_revision_mesh(mesh: trimesh.Trimesh, path: str | Path) -> Path:
    """Canonical revision storage: exact float64 vertices + int64 faces.

    STL is avoided here because it discards topology (every triangle gets its
    own vertices), which would break face-index selections across revisions.
    """
    path = Path(path).with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        vertices=np.asarray(mesh.vertices, dtype=np.float64),
        faces=np.asarray(mesh.faces, dtype=np.int64),
    )
    return path


def load_revision_mesh(path: str | Path) -> trimesh.Trimesh:
    d = np.load(str(Path(path).with_suffix(".npz")))
    return trimesh.Trimesh(vertices=d["vertices"], faces=d["faces"], process=False)


def mesh_to_viewer_payload(mesh: trimesh.Trimesh) -> dict:
    """Flat arrays for three.js. Non-indexed positions keep face picking trivial:
    viewport face i maps directly to mesh.faces[i]."""
    tri = mesh.triangles.astype(np.float32)          # (F, 3, 3)
    normals = np.repeat(mesh.face_normals.astype(np.float32), 3, axis=0)
    return {
        "positions": tri.reshape(-1).tolist(),
        "normals": normals.reshape(-1).tolist(),
        "face_count": int(len(mesh.faces)),
        "vertex_count": int(len(mesh.vertices)),
        "bounds": mesh.bounds.tolist(),
        "extents": [round(float(v), 4) for v in mesh.extents],
        "centroid": [round(float(v), 4) for v in mesh.bounds.mean(axis=0)],
        "is_watertight": bool(mesh.is_watertight),
        "volume_mm3": round(float(mesh.volume), 3) if mesh.is_volume else None,
        "area_mm2": round(float(mesh.area), 3),
    }
