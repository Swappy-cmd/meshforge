"""Printability / mesh-health validation.

Policy: report, do not silently repair. Each check returns a Finding with a
severity so the UI can show errors vs warnings, and `repair_hint` naming the
operation that would address it.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Literal, Optional

import numpy as np
import trimesh

Severity = Literal["ok", "info", "warning", "error"]


@dataclass
class Finding:
    check: str
    severity: Severity
    message: str
    value: Optional[float] = None
    repair_hint: Optional[str] = None


@dataclass
class ValidationReport:
    findings: list[Finding] = field(default_factory=list)
    dimensions_mm: list[float] = field(default_factory=list)
    volume_mm3: float = 0.0
    area_mm2: float = 0.0
    faces: int = 0
    vertices: int = 0

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "warning"]

    @property
    def printable(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {
            "printable": self.printable,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "dimensions_mm": [round(v, 3) for v in self.dimensions_mm],
            "volume_mm3": round(self.volume_mm3, 3),
            "area_mm2": round(self.area_mm2, 3),
            "faces": self.faces,
            "vertices": self.vertices,
            "findings": [asdict(f) for f in self.findings],
        }


# Below this the part is probably not printable on an FDM machine.
MIN_FEATURE_MM = 0.8
MAX_BED_MM = 256.0  # informational only; typical mid-size FDM bed


def validate(mesh: trimesh.Trimesh, *, bed_mm: float = MAX_BED_MM,
             min_wall_mm: float = MIN_FEATURE_MM) -> ValidationReport:
    r = ValidationReport(
        dimensions_mm=mesh.extents.tolist(),
        volume_mm3=float(mesh.volume) if mesh.is_volume else 0.0,
        area_mm2=float(mesh.area),
        faces=int(len(mesh.faces)),
        vertices=int(len(mesh.vertices)),
    )
    add = r.findings.append

    # --- watertightness ------------------------------------------------
    if mesh.is_watertight:
        add(Finding("watertight", "ok", "Mesh is watertight."))
    else:
        add(Finding("watertight", "error",
                    "Mesh is not watertight; slicers cannot reliably fill it.",
                    repair_hint="repair_mesh"))

    # --- non-manifold edges --------------------------------------------
    try:
        edges = mesh.edges_sorted
        _, counts = np.unique(edges, axis=0, return_counts=True)
        bad = int((counts > 2).sum())
        open_edges = int((counts == 1).sum())
        if bad:
            add(Finding("non_manifold_edges", "error",
                        f"{bad} edges shared by more than 2 faces.",
                        value=bad, repair_hint="repair_mesh"))
        else:
            add(Finding("non_manifold_edges", "ok", "No non-manifold edges."))
        if open_edges:
            add(Finding("open_edges", "error",
                        f"{open_edges} boundary (open) edges - the surface has holes.",
                        value=open_edges, repair_hint="repair_mesh"))
    except Exception as e:
        add(Finding("non_manifold_edges", "info", f"Check skipped: {e}"))

    # --- duplicate / degenerate faces ----------------------------------
    try:
        dup = int(len(mesh.faces) - mesh.unique_faces().sum())
        if dup:
            add(Finding("duplicate_faces", "warning", f"{dup} duplicate faces.",
                        value=dup, repair_hint="repair_mesh"))
        else:
            add(Finding("duplicate_faces", "ok", "No duplicate faces."))
    except Exception as e:
        add(Finding("duplicate_faces", "info", f"Check skipped: {e}"))

    try:
        degen = int((~mesh.nondegenerate_faces()).sum())
        if degen:
            add(Finding("degenerate_faces", "warning",
                        f"{degen} zero-area (degenerate) faces.",
                        value=degen, repair_hint="repair_mesh"))
        else:
            add(Finding("degenerate_faces", "ok", "No degenerate faces."))
    except Exception as e:
        add(Finding("degenerate_faces", "info", f"Check skipped: {e}"))

    # --- normals --------------------------------------------------------
    try:
        if mesh.is_watertight and mesh.is_winding_consistent:
            if mesh.volume < 0:
                add(Finding("normals", "error",
                            "Normals point inward (negative volume).",
                            repair_hint="repair_mesh"))
            else:
                add(Finding("normals", "ok", "Normals consistent and outward."))
        elif not mesh.is_winding_consistent:
            add(Finding("normals", "error", "Inconsistent face winding.",
                        repair_hint="repair_mesh"))
        else:
            add(Finding("normals", "warning",
                        "Normal direction undetermined on an open mesh."))
    except Exception as e:
        add(Finding("normals", "info", f"Check skipped: {e}"))

    # --- disconnected components ---------------------------------------
    try:
        n = int(mesh.body_count)
        if n > 1:
            add(Finding("components", "warning",
                        f"{n} disconnected bodies. Intentional for multi-part "
                        "prints, otherwise usually scan debris.", value=n))
        else:
            add(Finding("components", "ok", "Single connected body."))
    except Exception as e:
        add(Finding("components", "info", f"Check skipped: {e}"))

    # --- self intersections ---------------------------------------------
    try:
        broken = trimesh.repair.broken_faces(mesh)
        n = int(len(broken))
        if n:
            add(Finding("self_intersection", "warning",
                        f"{n} faces adjacent to boundary/self-intersection "
                        "candidates.", value=n))
        else:
            add(Finding("self_intersection", "ok",
                        "No obvious self-intersections detected."))
    except Exception as e:
        add(Finding("self_intersection", "info", f"Check skipped: {e}"))

    # --- thin features (wall-thickness proxy) ---------------------------
    r.findings.append(_thin_feature_check(mesh, min_wall_mm))

    # --- build volume ----------------------------------------------------
    ext = mesh.extents
    if float(ext.max()) > bed_mm:
        add(Finding("bed_size", "warning",
                    f"Largest dimension {ext.max():.1f} mm exceeds the "
                    f"{bed_mm:.0f} mm reference bed; will need splitting.",
                    value=float(ext.max())))
    else:
        add(Finding("bed_size", "ok",
                    f"Fits a {bed_mm:.0f} mm bed "
                    f"({ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm)."))

    if float(ext.min()) <= 1e-9:
        add(Finding("flat", "error", "Model is flat in one axis (zero extent).",
                    repair_hint="thicken_shell"))

    return r


def _thin_feature_check(mesh: trimesh.Trimesh, min_wall_mm: float) -> Finding:
    """Wall-thickness proxy via inward ray casting.

    Samples face centres, fires a ray along the inverted normal, and measures
    the distance to the opposite wall. This is a sampled estimate, not an exact
    medial-axis thickness - it is reported as an estimate.
    """
    try:
        if len(mesh.faces) == 0:
            return Finding("wall_thickness", "info", "Empty mesh.")
        nf = len(mesh.faces)
        # trimesh's ray caster pairs every ray with every candidate triangle
        # (rays span the whole mesh); 2000 rays x 1.2 M faces allocated 36 GB
        # (20 Sep 2026). Fewer samples on huge meshes and bounded chunks keep
        # it under ~1 GB; the result is a sampled estimate either way.
        n = min(2000, nf, max(200, int(4e8 // max(nf, 1))))
        idx = np.random.default_rng(0).choice(nf, n, replace=False)
        origins = mesh.triangles_center[idx]
        normals = mesh.face_normals[idx]
        # step just inside the surface so we don't hit the origin face
        eps = max(float(mesh.scale) * 1e-5, 1e-6)
        origins = origins - normals * eps
        chunk = max(1, int(5e7 // max(nf, 1)))
        locs_l, idx_l = [], []
        for i in range(0, n, chunk):
            l_, r_, _ = mesh.ray.intersects_location(
                ray_origins=origins[i:i + chunk], ray_directions=-normals[i:i + chunk], multiple_hits=False)
            locs_l.append(l_); idx_l.append(r_ + i)
        locs = np.concatenate(locs_l) if locs_l else np.zeros((0, 3))
        ray_idx = np.concatenate(idx_l) if idx_l else np.zeros(0, int)
        if len(ray_idx) == 0:
            return Finding("wall_thickness", "info",
                           "Thickness estimate unavailable (no ray hits).")
        d = np.linalg.norm(locs - origins[ray_idx], axis=1)
        d = d[d > eps * 2]
        if len(d) == 0:
            return Finding("wall_thickness", "info",
                           "Thickness estimate unavailable.")
        tmin = float(d.min())
        frac = float((d < min_wall_mm).mean())
        if tmin < min_wall_mm:
            return Finding(
                "wall_thickness", "warning",
                f"Estimated minimum wall {tmin:.2f} mm is below the "
                f"{min_wall_mm} mm target ({frac*100:.1f}% of samples). "
                "Sampled estimate - verify in your slicer.",
                value=round(tmin, 3), repair_hint="thicken_shell")
        return Finding("wall_thickness", "ok",
                       f"Estimated minimum wall {tmin:.2f} mm "
                       f"(>= {min_wall_mm} mm target).", value=round(tmin, 3))
    except Exception as e:
        return Finding("wall_thickness", "info", f"Check skipped: {e}")
