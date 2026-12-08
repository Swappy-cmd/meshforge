"""Render a mesh from many viewpoints through a TRUE PINHOLE camera.

Validating the COLMAP pipeline needs images that a pinhole model can actually
explain. matplotlib's mplot3d uses a quasi-orthographic projection that no
COLMAP camera model fits, so triangulation fails on it however many features
are present - the projection is done explicitly here instead, and the exact
intrinsics and poses are written out as ground truth.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def look_at(eye, target, up=(0, 0, 1)):
    """World->camera rotation/translation, OpenCV convention (+Z forward)."""
    eye = np.asarray(eye, float); target = np.asarray(target, float)
    f = target - eye; f /= np.linalg.norm(f)
    up = np.asarray(up, float)
    if abs(f @ (up / np.linalg.norm(up))) > 0.999:
        up = np.array([0.0, 1.0, 0.0])
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    R = np.stack([r, -u, f])            # rows: x_cam, y_cam, z_cam
    t = -R @ eye
    return R, t


def render_orbit(mesh, out_dir, n=36, size=1200, fov_deg=55.0,
                 radius_mult=2.2, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    base = rng.random((len(mesh.faces), 3))
    ctr = mesh.bounds.mean(axis=0)
    radius = float(np.max(mesh.extents)) * radius_mult
    f_px = (size / 2) / np.tan(np.radians(fov_deg) / 2)
    cx = cy = size / 2
    tris = mesh.triangles

    gt = {"intrinsics": {"model": "PINHOLE", "fx": f_px, "fy": f_px,
                         "cx": cx, "cy": cy, "width": size, "height": size},
          "object_extents_mm": mesh.extents.tolist(), "views": []}

    for i in range(n):
        az = 2 * np.pi * i / n
        el = np.radians(15.0 + 30.0 * (i % 3))       # three orbital heights
        eye = ctr + radius * np.array([np.cos(az) * np.cos(el),
                                       np.sin(az) * np.cos(el), np.sin(el)])
        R, t = look_at(eye, ctr)
        cam = tris.reshape(-1, 3) @ R.T + t           # (F*3, 3) camera space
        z = cam[:, 2]
        uv = np.empty((len(cam), 2))
        ok = z > 1e-6
        uv[ok, 0] = f_px * cam[ok, 0] / z[ok] + cx
        uv[ok, 1] = f_px * cam[ok, 1] / z[ok] + cy
        uv[~ok] = np.nan
        poly = uv.reshape(-1, 3, 2)
        zf = z.reshape(-1, 3).mean(axis=1)

        vis = np.isfinite(poly).all(axis=(1, 2)) & (zf > 0)
        # backface cull via signed area in image space
        a = poly[:, 1] - poly[:, 0]; b = poly[:, 2] - poly[:, 0]
        vis &= (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 0
        order = np.argsort(-zf[vis])                   # painter's algorithm
        sel = np.where(vis)[0][order]

        nrm = mesh.face_normals[sel] @ R.T
        shade = 0.45 + 0.55 * np.clip(-nrm[:, 2], 0, 1)
        cols = np.clip(base[sel] * shade[:, None], 0, 1)

        fig = plt.figure(figsize=(size / 100, size / 100), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1]); ax.set_facecolor("white")
        ax.add_collection(PolyCollection(poly[sel], facecolors=cols,
                                         edgecolors="none"))
        ax.set_xlim(0, size); ax.set_ylim(size, 0); ax.set_axis_off()
        p = out_dir / f"view_{i:03d}.jpg"
        fig.savefig(p, dpi=100, facecolor="white", pad_inches=0)
        plt.close(fig)

        gt["views"].append({"file": p.name, "eye": eye.tolist(),
                            "R": R.tolist(), "t": t.tolist()})

    (out_dir / "ground_truth.json").write_text(json.dumps(gt, indent=2))
    return gt


if __name__ == "__main__":
    m = trimesh.creation.box(extents=[86.3, 134.5, 46.0])
    for _ in range(4):
        m = m.subdivide()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "synth")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 36
    gt = render_orbit(m, out, n=n)
    print(f"{len(gt['views'])} pinhole views -> {out}  "
          f"(fx={gt['intrinsics']['fx']:.1f}px)")
