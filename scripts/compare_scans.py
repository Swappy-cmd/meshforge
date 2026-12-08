"""A/B comparison of two reconstructions of the same object.

Built for the JBL Clip 5 controlled experiment: same object, same app, same
export, same capture path - lighting, exposure and capture speed changed. Every
signal is the same one `validation.scan_quality` uses, so the comparison and
the verdict cannot drift apart.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from validation import scan_quality as sq   # noqa: E402


# (key, label, unit, lower_is_better | None for informational)
SIGNALS = [
    ("median_luminance",     "median luminance",        "/255", False),
    ("mean_luminance",       "mean luminance",          "/255", False),
    ("dark_fraction",        "surface below lum 64",    "%",    True),
    ("featureless_tiles",    "featureless texture",     "%",    True),
    ("dark_featureless",     "dark AND featureless",    "%",    True),
    ("drift_max_mm",         "centroid drift (max)",    "mm",   True),
    ("drift_rel_pct",        "centroid drift",          "% diag", True),
    ("mirror_mean_mm",       "mirror deviation (mean)", "mm",   True),
    ("mirror_p95_mm",        "mirror deviation (p95)",  "mm",   True),
    ("genus",                "genus (tunnels)",         "",     True),
    ("watertight",           "watertight",              "",     None),
    ("components",           "disconnected components", "",     True),
    ("aspect_gt10_pct",      "triangles aspect >10",    "%",    True),
    ("oversmoothed_pct",     "locally flat surface",    "%",    True),
    ("faces",                "faces",                   "",     None),
    ("diagonal_mm",          "bounding diagonal",       "mm",   None),
]


def measure(mesh: trimesh.Trimesh, texture: Optional[Path]) -> dict:
    """All A/B signals for one scan, reusing the scan_quality implementations."""
    out: dict = {}
    scale = float(np.linalg.norm(mesh.extents))
    out["faces"] = int(len(mesh.faces))
    out["diagonal_mm"] = round(scale, 2)
    out["watertight"] = bool(mesh.is_watertight)
    out["components"] = int(mesh.body_count)
    out["genus"] = ((2 - int(mesh.euler_number)) // 2
                    if mesh.is_watertight else None)

    d = sq._drift(mesh)
    out["drift_rel_pct"] = round(100 * d.value, 2) if d.value is not None else None
    out["drift_max_mm"] = (round(d.value * scale, 2)
                           if d.value is not None else None)

    s = sq._symmetry(mesh)
    # pull the reported millimetre figures back out of the finding
    try:
        msg = s.message
        out["mirror_mean_mm"] = float(msg.split("mean ")[1].split(" mm")[0])
        out["mirror_p95_mm"] = float(msg.split("p95 ")[1].split(" mm")[0])
    except Exception:
        out["mirror_mean_mm"] = out["mirror_p95_mm"] = None

    a = [f for f in sq._triangle_quality(mesh) if f.check == "triangle_aspect"]
    out["aspect_gt10_pct"] = round(100 * a[0].value, 3) if a else None
    sm = sq._smoothness(mesh)
    out["oversmoothed_pct"] = (round(100 * sm.value, 1)
                               if sm.value is not None else None)

    if texture and Path(texture).exists():
        out.update(_texture_stats(Path(texture)))
    return out


def _texture_stats(path: Path, tile: int = 32) -> dict:
    from PIL import Image
    a = np.asarray(Image.open(path).convert("RGBA"))
    rgb = a[..., :3].astype(np.float32)
    used = a[..., 3] > 0
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    lu = lum[used]
    g = lum.copy()
    g[~used] = np.nan
    H, W = g.shape
    flat = dark = both = total = 0
    for y in range(0, H - tile, tile):
        for x in range(0, W - tile, tile):
            t = g[y:y + tile, x:x + tile]
            if np.isnan(t).mean() > 0.2:
                continue
            t = np.nan_to_num(t, nan=float(np.nanmean(t)))
            lap = (t[1:-1, 1:-1] * 4 - t[:-2, 1:-1] - t[2:, 1:-1]
                   - t[1:-1, :-2] - t[1:-1, 2:])
            f, dk = lap.var() < 10, t.mean() < 60
            flat += f; dark += dk; both += f and dk; total += 1
    return {
        "mean_luminance": round(float(lu.mean()), 1),
        "median_luminance": round(float(np.median(lu)), 1),
        "dark_fraction": round(100 * float((lu < 64).mean()), 1),
        "featureless_tiles": round(100 * flat / max(total, 1), 1),
        "dark_featureless": round(100 * both / max(total, 1), 1),
    }


def _fmt(v):
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "NO"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _change(a, b, lower_better):
    if a is None or b is None:
        return ""
    # booleans first: watertight going False->True is meaningful even though
    # "lower is better" is undefined for it
    if isinstance(a, bool) or isinstance(b, bool):
        return "same" if a == b else ("fixed" if b else "BROKE")
    if lower_better is None:
        return ""
    if a == 0:
        return "=" if b == 0 else ("worse" if (b > 0) == lower_better else "better")
    pct = (b - a) / abs(a) * 100
    better = (pct < 0) if lower_better else (pct > 0)
    arrow = "better" if better else "worse"
    if abs(pct) < 2:
        arrow = "~same"
    return f"{pct:+.0f}%  {arrow}"


def render_table(a: dict, b: dict, name_a="bad scan", name_b="new scan") -> str:
    w = max(len(name_a), len(name_b), 9)
    L = [f"| {'Signal':<26} | {name_a:>{w}} | {name_b:>{w}} | {'Change':>16} |",
         f"|{'-'*28}|{'-'*(w+2)}:|{'-'*(w+2)}:|{'-'*17}:|"]
    for key, label, unit, lb in SIGNALS:
        va, vb = a.get(key), b.get(key)
        if va is None and vb is None:
            continue
        lab = f"{label} {unit}".strip()
        L.append(f"| {lab:<26} | {_fmt(va):>{w}} | {_fmt(vb):>{w}} | "
                 f"{_change(va, vb, lb):>16} |")
    return "\n".join(L)


def verdicts(mesh_a, tex_a, mesh_b, tex_b) -> str:
    ra = sq.assess(mesh_a, tex_a)
    rb = sq.assess(mesh_b, tex_b)
    L = [f"  bad scan : {ra.verdict}  ({len(ra.failures)} fail, {len(ra.warnings)} warn)",
         f"  new scan : {rb.verdict}  ({len(rb.failures)} fail, {len(rb.warnings)} warn)",
         ""]
    fa = {f.check: f.verdict for f in ra.findings}
    fb = {f.check: f.verdict for f in rb.findings}
    for check in fb:
        if fa.get(check) != fb[check]:
            L.append(f"  {check}: {fa.get(check, '-')} -> {fb[check]}")
    return "\n".join(L)
