"""Offscreen multi-angle render of a mesh, as a PNG contact sheet.

The browser viewport is the real viewer; this exists so a headless session (or
a terminal-only check) can actually look at the geometry. Flat-shaded, no
textures - we are inspecting SHAPE, not appearance.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VIEWS = [
    ("front",      (0, -1, 0)),
    ("back",       (0, 1, 0)),
    ("left",       (-1, 0, 0)),
    ("right",      (1, 0, 0)),
    ("top",        (0, 0, 1)),
    ("iso",        (1, -1, 0.8)),
]


def _shade(mesh, light_dir, selected=None) -> np.ndarray:
    n = mesh.face_normals
    l = np.asarray(light_dir, float)
    l /= np.linalg.norm(l)
    lam = np.clip(n @ l, 0, 1)
    base = np.tile(np.array([0.62, 0.69, 0.78]), (len(n), 1))
    if selected is not None and len(selected):
        base[np.asarray(selected, dtype=np.int64)] = (1.0, 0.62, 0.25)
    return np.clip(base * (0.30 + 0.70 * lam)[:, None], 0, 1)


def decimate(mesh, target_faces: int):
    """Quadric edge-collapse via Open3D. Used for rendering only."""
    try:
        import open3d as o3d
        import trimesh
        o = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(mesh.vertices)),
            o3d.utility.Vector3iVector(np.asarray(mesh.faces)))
        o = o.simplify_quadric_decimation(int(target_faces))
        return trimesh.Trimesh(np.asarray(o.vertices), np.asarray(o.triangles),
                               process=False)
    except Exception:
        idx = np.random.default_rng(0).choice(len(mesh.faces), target_faces, False)
        return mesh.submesh([idx], append=True)


def render(mesh, out_path, title="", max_faces=60000, dpi=110,
           selected=None):
    """selected: face indices to highlight, for checking what a brush picked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    m = mesh
    sel = selected
    if len(m.faces) > max_faces:                      # keep plotting tractable
        if sel is None:
            # quadric decimation keeps the surface continuous; a random face
            # subsample renders as speckle on dense generative meshes
            m = decimate(m, max_faces)
        else:
            idx = np.random.default_rng(0).choice(len(m.faces), max_faces, False)
            m = m.submesh([idx], append=True)         # keep face ids for highlight
            keep = {int(f): i for i, f in enumerate(idx)}
            sel = [keep[f] for f in map(int, sel) if f in keep]

    tris = m.triangles
    ext = mesh.extents
    ctr = mesh.bounds.mean(axis=0)
    r = float(np.max(ext)) * 0.62

    fig = plt.figure(figsize=(13.5, 9), facecolor="#14161a")
    for i, (name, eye) in enumerate(VIEWS, 1):
        ax = fig.add_subplot(2, 3, i, projection="3d", facecolor="#14161a")
        colors = _shade(m, np.array(eye, float) + np.array([0.3, 0.2, 0.9]), sel)
        pc = Poly3DCollection(tris, facecolors=colors, edgecolors="none",
                              linewidths=0)
        ax.add_collection3d(pc)
        e = np.asarray(eye, float)
        ax.view_init(elev=np.degrees(np.arcsin(e[2] / np.linalg.norm(e))),
                     azim=np.degrees(np.arctan2(e[1], e[0])))
        for lim, c in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)):
            lim(ctr[c] - r, ctr[c] + r)
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
        ax.set_title(name, color="#9aa3b2", fontsize=11, pad=0)

    dims = f"{ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm"
    seltxt = (f"  ·  {len(selected):,} faces selected"
              if selected is not None and len(selected) else "")
    fig.suptitle(f"{title}\n{dims}  ·  {len(mesh.faces):,} faces  ·  "
                 f"watertight={mesh.is_watertight}  ·  "
                 f"bodies={mesh.body_count}{seltxt}",
                 color="#e6e9ef", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="#14161a")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    from geometry.io import load_mesh
    src = Path(sys.argv[1])
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "views.png")
    print(render(load_mesh(src), out, src.name))
