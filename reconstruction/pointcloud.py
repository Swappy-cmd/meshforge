"""Point cloud -> mesh. This is the iPhone 13 Pro LiDAR path.

Most iOS scanning apps export a dense point cloud (PLY/PTS/XYZ) or an already
meshed OBJ/USDZ. When we get points, we surface them here with Poisson
reconstruction; when we get a mesh, it goes straight through geometry.io.

Scale: ARKit reports metres and is typically 1-3% off over a 30 cm object, so
`scale_trustworthy` is False and the UI insists on caliper calibration.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

from .base import ReconstructionBackend, BackendInfo, BackendKind, ReconResult

POINT_FORMATS = {".ply", ".pts", ".xyz", ".pcd"}


def _open3d():
    try:
        import open3d as o3d
        return o3d
    except Exception:
        return None


class PoissonPointCloudBackend(ReconstructionBackend):
    name = "pointcloud_poisson"

    def info(self) -> BackendInfo:
        o3d = _open3d()
        return BackendInfo(
            name=self.name, kind=BackendKind.RECONSTRUCTION,
            available=o3d is not None,
            detail=("Open3D screened-Poisson surface reconstruction"
                    if o3d else "Open3D not installed"),
            scale_trustworthy=False,
            accepts=sorted(POINT_FORMATS),
            install_hint="uv pip install open3d",
        )

    def reconstruct(self, inputs: list[Path], *, depth: int = 9,
                    density_percentile: float = 2.0,
                    assume_units: str = "m", **kw) -> ReconResult:
        o3d = _open3d()
        if o3d is None:
            raise RuntimeError("Open3D is required for point-cloud reconstruction")
        if not inputs:
            raise ValueError("no input files")
        src = Path(inputs[0])
        if src.suffix.lower() not in POINT_FORMATS:
            raise ValueError(f"{src.suffix} is not a point-cloud format "
                             f"({sorted(POINT_FORMATS)})")

        pcd = o3d.io.read_point_cloud(str(src))
        n_in = len(pcd.points)
        if n_in == 0:
            raise ValueError(f"{src.name} contains no points")
        notes = [f"Loaded {n_in} points from {src.name}."]

        pcd = pcd.remove_duplicated_points()
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        notes.append(f"Outlier removal: {n_in} -> {len(pcd.points)} points.")

        if not pcd.has_normals():
            pcd.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(
                    radius=float(np.linalg.norm(
                        pcd.get_max_bound() - pcd.get_min_bound())) * 0.01,
                    max_nn=30))
            pcd.orient_normals_consistent_tangent_plane(30)
            notes.append("Estimated and oriented point normals.")

        mesh_o3d, densities = \
            o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                pcd, depth=depth)
        notes.append(f"Poisson reconstruction at depth {depth}: "
                     f"{len(mesh_o3d.triangles)} triangles.")

        d = np.asarray(densities)
        keep = d > np.quantile(d, density_percentile / 100.0)
        mesh_o3d.remove_vertices_by_mask(~keep)
        notes.append(f"Trimmed the lowest {density_percentile}% density "
                     f"vertices (Poisson balloon artefacts).")

        mesh = trimesh.Trimesh(
            vertices=np.asarray(mesh_o3d.vertices),
            faces=np.asarray(mesh_o3d.triangles), process=False)

        factor = {"m": 1000.0, "cm": 10.0, "mm": 1.0}.get(assume_units, 1000.0)
        if factor != 1.0:
            mesh.apply_scale(factor)
            notes.append(f"Converted {assume_units} -> mm (x{factor:g}).")
        notes.append("SCALE IS NOT TRUSTWORTHY: calibrate against a caliper "
                     "measurement before printing.")

        return ReconResult(
            mesh=mesh, notes=notes, scale_trustworthy=False,
            metrics={"input_points": n_in, "faces": int(len(mesh.faces)),
                     "extents_mm": [round(float(v), 2) for v in mesh.extents]},
        )
