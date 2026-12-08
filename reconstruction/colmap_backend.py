"""COLMAP reconstruction pipeline (pycolmap, in MeshForge's own venv).

    photos -> feature extraction -> matching -> sparse reconstruction (poses)
           -> [dense: undistort -> patch-match stereo -> fusion] -> mesh

Every stage records status, timing and its failure reason. A stage that cannot
run is reported as UNAVAILABLE - this module never invents a mesh it did not
compute.

KNOWN LIMITATION ON THIS MACHINE
--------------------------------
COLMAP's dense stage (`patch_match_stereo`) is CUDA-only. The PyPI `pycolmap`
wheel is built without CUDA (`pycolmap.has_cuda is False`) and `colmap` is not
packaged for Fedora 44, so dense MVS is UNAVAILABLE without building COLMAP
from source against CUDA. Sparse reconstruction - camera poses plus a sparse
point cloud - runs fine on CPU and is what tells us whether the photographs are
solvable at all.
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, asdict, field
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np


class Status(str, Enum):
    OK = "OK"
    FAILED = "FAILED"
    UNAVAILABLE = "UNAVAILABLE"
    SKIPPED = "SKIPPED"


@dataclass
class Stage:
    name: str
    status: Status
    seconds: float = 0.0
    detail: str = ""
    metrics: dict = field(default_factory=dict)


@dataclass
class ColmapResult:
    stages: list[Stage] = field(default_factory=list)
    sparse_points: int = 0
    registered_images: int = 0
    total_images: int = 0
    mean_reprojection_error: Optional[float] = None
    mean_track_length: Optional[float] = None
    dense_points: int = 0
    mesh_path: Optional[str] = None
    point_cloud_path: Optional[str] = None
    workspace: Optional[str] = None

    @property
    def sparse_ok(self) -> bool:
        return any(s.name == "sparse_reconstruction" and s.status is Status.OK
                   for s in self.stages)

    @property
    def registration_rate(self) -> float:
        return (self.registered_images / self.total_images
                if self.total_images else 0.0)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["stages"] = [{**asdict(s), "status": s.status.value} for s in self.stages]
        d["sparse_ok"] = self.sparse_ok
        d["registration_rate"] = round(self.registration_rate, 4)
        return d


def cuda_available() -> bool:
    try:
        import pycolmap
        return bool(getattr(pycolmap, "has_cuda", False))
    except Exception:
        return False


def run_sparse(image_dir: Path, workspace: Path, *,
               matcher: str = "exhaustive",
               camera_model: str = "SIMPLE_RADIAL",
               use_gpu: bool = True,
               max_image_size: int = 2400) -> ColmapResult:
    """Feature extraction -> matching -> incremental SfM.

    `matcher`: 'exhaustive' is the right default for an object orbit of <200
    photos; 'sequential' is faster when the photos are in capture order.
    """
    import pycolmap

    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    db_path = workspace / "database.db"
    sparse_dir = workspace / "sparse"
    sparse_dir.mkdir(exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    res = ColmapResult(workspace=str(workspace))
    images = sorted([p for p in Path(image_dir).iterdir()
                     if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif"}])
    res.total_images = len(images)
    if not images:
        res.stages.append(Stage("feature_extraction", Status.FAILED, 0,
                                f"no readable images in {image_dir}"))
        return res

    gpu = use_gpu and cuda_available()

    # --- 1. features ------------------------------------------------------
    # pycolmap 4.x: camera model lives in ImageReaderOptions, image size and
    # GPU use in FeatureExtractionOptions, and the device is its own argument.
    t = time.time()
    try:
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = camera_model
        feat = pycolmap.FeatureExtractionOptions()
        feat.max_image_size = max_image_size
        feat.use_gpu = gpu
        pycolmap.extract_features(
            database_path=str(db_path), image_path=str(image_dir),
            camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=reader, extraction_options=feat,
            device=pycolmap.Device.cuda if gpu else pycolmap.Device.cpu)
        n_feat = _count_features(db_path)
        res.stages.append(Stage(
            "feature_extraction", Status.OK, time.time() - t,
            f"SIFT on {len(images)} images ({'GPU' if gpu else 'CPU'}), "
            f"max side {max_image_size}px",
            {"images": len(images), "total_features": n_feat,
             "mean_features_per_image": round(n_feat / max(len(images), 1), 1),
             "gpu": gpu}))
    except Exception as e:
        res.stages.append(Stage("feature_extraction", Status.FAILED,
                                time.time() - t, f"{type(e).__name__}: {e}"))
        return res

    # --- 2. matching ------------------------------------------------------
    t = time.time()
    try:
        if matcher == "sequential":
            pycolmap.match_sequential(database_path=str(db_path))
        else:
            pycolmap.match_exhaustive(database_path=str(db_path))
        n_pairs = _count_matched_pairs(db_path)
        res.stages.append(Stage(
            "feature_matching", Status.OK, time.time() - t,
            f"{matcher} matching",
            {"matched_pairs": n_pairs}))
    except Exception as e:
        res.stages.append(Stage("feature_matching", Status.FAILED,
                                time.time() - t, f"{type(e).__name__}: {e}"))
        return res

    # --- 3. sparse reconstruction ----------------------------------------
    t = time.time()
    try:
        recs = pycolmap.incremental_mapping(
            database_path=str(db_path), image_path=str(image_dir),
            output_path=str(sparse_dir))
        if not recs:
            res.stages.append(Stage(
                "sparse_reconstruction", Status.FAILED, time.time() - t,
                "COLMAP registered no consistent model. The photographs could "
                "not be solved - too few overlapping features, too little "
                "parallax, or a textureless subject."))
            return res
        best = max(recs.values(), key=lambda r: r.num_reg_images())
        res.registered_images = best.num_reg_images()
        res.sparse_points = best.num_points3D()
        errs = [p.error for p in best.points3D.values() if p.error >= 0]
        res.mean_reprojection_error = float(np.mean(errs)) if errs else None
        tl = [p.track.length() for p in best.points3D.values()]
        res.mean_track_length = float(np.mean(tl)) if tl else None
        best.write(str(sparse_dir))
        res.stages.append(Stage(
            "sparse_reconstruction", Status.OK, time.time() - t,
            f"{res.registered_images}/{res.total_images} images registered",
            {"points3D": res.sparse_points,
             "registered": res.registered_images,
             "registration_rate": round(res.registration_rate, 3),
             "mean_reprojection_error_px": (
                 round(res.mean_reprojection_error, 3)
                 if res.mean_reprojection_error else None),
             "mean_track_length": (round(res.mean_track_length, 2)
                                   if res.mean_track_length else None)}))
        _export_sparse_ply(best, workspace / "sparse_points.ply")
        res.point_cloud_path = str(workspace / "sparse_points.ply")
    except Exception as e:
        res.stages.append(Stage("sparse_reconstruction", Status.FAILED,
                                time.time() - t, f"{type(e).__name__}: {e}"))
    return res


def run_dense(workspace: Path, image_dir: Path,
              res: ColmapResult) -> ColmapResult:
    """Dense MVS. Requires a CUDA-enabled COLMAP; reports UNAVAILABLE otherwise."""
    import pycolmap
    if not cuda_available():
        res.stages.append(Stage(
            "dense_reconstruction", Status.UNAVAILABLE, 0.0,
            "COLMAP's patch-match stereo is CUDA-only and this pycolmap wheel "
            "is built without CUDA (pycolmap.has_cuda is False). 'colmap' is "
            "also not packaged for Fedora 44. Dense MVS needs COLMAP built "
            "from source against CUDA. Sparse poses above are still valid."))
        return res

    workspace = Path(workspace)
    dense_dir = workspace / "dense"
    dense_dir.mkdir(exist_ok=True)
    t = time.time()
    try:
        pycolmap.undistort_images(str(dense_dir), str(workspace / "sparse"),
                                  str(image_dir))
        pycolmap.patch_match_stereo(str(dense_dir))
        pycolmap.stereo_fusion(str(dense_dir / "fused.ply"), str(dense_dir))
        import trimesh
        pc = trimesh.load(str(dense_dir / "fused.ply"))
        res.dense_points = int(len(pc.vertices))
        res.point_cloud_path = str(dense_dir / "fused.ply")
        res.stages.append(Stage("dense_reconstruction", Status.OK,
                                time.time() - t, "patch-match stereo + fusion",
                                {"points": res.dense_points}))
    except Exception as e:
        res.stages.append(Stage("dense_reconstruction", Status.FAILED,
                                time.time() - t, f"{type(e).__name__}: {e}"))
    return res


def mesh_from_points(ply_path: Path, out_path: Path, *, depth: int = 9,
                     density_percentile: float = 4.0) -> tuple[Optional[Path], Stage]:
    """Poisson-mesh a dense point cloud (Open3D), same path the LiDAR backend uses."""
    t = time.time()
    try:
        import open3d as o3d
        import trimesh
        pcd = o3d.io.read_point_cloud(str(ply_path))
        if len(pcd.points) < 1000:
            return None, Stage("meshing", Status.FAILED, time.time() - t,
                               f"only {len(pcd.points)} points - far too sparse "
                               "to mesh. A sparse SfM cloud is not a surface.")
        pcd, _ = pcd.remove_statistical_outlier(20, 2.0)
        if not pcd.has_normals():
            pcd.estimate_normals()
            pcd.orient_normals_consistent_tangent_plane(30)
        m, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=depth)
        d = np.asarray(dens)
        m.remove_vertices_by_mask(d < np.quantile(d, density_percentile / 100))
        tm = trimesh.Trimesh(np.asarray(m.vertices), np.asarray(m.triangles),
                             process=False)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tm.export(str(out_path))
        return out_path, Stage("meshing", Status.OK, time.time() - t,
                               f"Poisson depth {depth}",
                               {"faces": int(len(tm.faces)),
                                "vertices": int(len(tm.vertices))})
    except Exception as e:
        return None, Stage("meshing", Status.FAILED, time.time() - t,
                           f"{type(e).__name__}: {e}")


# --- helpers ---------------------------------------------------------------

def _count_features(db_path: Path) -> int:
    import sqlite3
    try:
        con = sqlite3.connect(str(db_path))
        n = con.execute("SELECT SUM(rows) FROM keypoints").fetchone()[0] or 0
        con.close()
        return int(n)
    except Exception:
        return 0


def _count_matched_pairs(db_path: Path) -> int:
    import sqlite3
    try:
        con = sqlite3.connect(str(db_path))
        n = con.execute(
            "SELECT COUNT(*) FROM two_view_geometries WHERE rows > 0"
        ).fetchone()[0] or 0
        con.close()
        return int(n)
    except Exception:
        return 0


def _export_sparse_ply(rec, out: Path) -> None:
    pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64)
    cols = np.array([p.color for p in rec.points3D.values()], dtype=np.uint8)
    if len(pts) == 0:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(pts, cols):
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {c[0]} {c[1]} {c[2]}\n")


def render_text(res: ColmapResult) -> str:
    bar = "=" * 68
    L = [bar, " COLMAP reconstruction", bar]
    for s in res.stages:
        L.append(f" [{s.status.value:<11}] {s.name}  ({s.seconds:.1f}s)")
        if s.detail:
            for line in _wrap(s.detail, 62):
                L.append(f"        {line}")
        for k, v in s.metrics.items():
            L.append(f"          {k}: {v}")
    L.append(bar)
    if res.sparse_ok:
        L.append(f" registered {res.registered_images}/{res.total_images} images "
                 f"({100*res.registration_rate:.0f}%), "
                 f"{res.sparse_points} sparse 3D points")
        if res.mean_reprojection_error:
            L.append(f" mean reprojection error {res.mean_reprojection_error:.3f} px")
    L.append(bar)
    return "\n".join(L)


def _wrap(text: str, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur); cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines
