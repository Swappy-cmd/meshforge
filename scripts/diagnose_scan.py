"""Visual scan diagnostic: colour the surface by how far it deviates from its
own mirror image.

Tracking drift bends a reconstruction, and a bend shows up as one side not
matching the other. Mapping that deviation onto the surface shows WHERE the
scan went wrong, which a single summary number cannot.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VIEWS = [("front", (0, -1, 0)), ("back", (0, 1, 0)), ("left", (-1, 0, 0)),
         ("right", (1, 0, 0)), ("top", (0, 0, 1)), ("iso", (1, -1, 0.8))]


def symmetry_deviation(mesh, sample=None):
    """Per-vertex distance from the mirrored surface, using the best of the
    three principal planes."""
    centre = mesh.bounds.mean(axis=0)
    v = mesh.vertices - centre
    cov = np.cov((v - v.mean(axis=0)).T)
    _, V = np.linalg.eigh(cov)
    P = trimesh.proximity.ProximityQuery(mesh)
    best, best_mean = None, None
    for k in range(3):
        n = V[:, k] / np.linalg.norm(V[:, k])
        refl = v - 2 * np.outer(v @ n, n) + centre
        d = np.abs(P.signed_distance(refl))
        if best_mean is None or d.mean() < best_mean:
            best, best_mean = d, d.mean()
    return best


def render_deviation(mesh, dev, out_path, title="", dpi=110, vmax=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    face_dev = dev[mesh.faces].mean(axis=1)
    vmax = vmax or float(np.percentile(face_dev, 98))
    norm = np.clip(face_dev / max(vmax, 1e-9), 0, 1)
    cmap = cm.get_cmap("inferno") if hasattr(cm, "get_cmap") else cm.inferno
    colors = cmap(norm)[:, :3]
    # keep a little shading so shape stays readable under the heat colours
    shade = 0.55 + 0.45 * np.clip(mesh.face_normals @ np.array([0.4, -0.6, 0.7]), 0, 1)
    colors = np.clip(colors * shade[:, None], 0, 1)

    ext, ctr = mesh.extents, mesh.bounds.mean(axis=0)
    r = float(np.max(ext)) * 0.62
    fig = plt.figure(figsize=(13.5, 9), facecolor="#14161a")
    for i, (name, eye) in enumerate(VIEWS, 1):
        ax = fig.add_subplot(2, 3, i, projection="3d", facecolor="#14161a")
        ax.add_collection3d(Poly3DCollection(mesh.triangles, facecolors=colors,
                                             edgecolors="none", linewidths=0))
        e = np.asarray(eye, float)
        ax.view_init(elev=np.degrees(np.arcsin(e[2] / np.linalg.norm(e))),
                     azim=np.degrees(np.arctan2(e[1], e[0])))
        for lim, c in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)):
            lim(ctr[c] - r, ctr[c] + r)
        ax.set_box_aspect((1, 1, 1)); ax.set_axis_off()
        ax.set_title(name, color="#9aa3b2", fontsize=11, pad=0)

    sm = plt.cm.ScalarMappable(cmap="inferno",
                               norm=plt.Normalize(vmin=0, vmax=vmax))
    cb = fig.colorbar(sm, ax=fig.axes, fraction=0.02, pad=0.02)
    cb.set_label("deviation from mirror image (mm)", color="#e6e9ef")
    cb.ax.yaxis.set_tick_params(color="#9aa3b2")
    plt.setp(plt.getp(cb.ax.axes, "yticklabels"), color="#9aa3b2")

    fig.suptitle(f"{title}\nsymmetry deviation — bright = this side does not "
                 f"match the other (mean {dev.mean():.2f} mm, "
                 f"max {dev.max():.2f} mm)",
                 color="#e6e9ef", fontsize=13)
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="#14161a")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    from geometry.io import load_mesh
    src = Path(sys.argv[1])
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "diagnose.png")
    units = sys.argv[3] if len(sys.argv) > 3 else "mm"
    m = load_mesh(src, units=units)
    d = symmetry_deviation(m)
    print(render_deviation(m, d, out, src.name))
