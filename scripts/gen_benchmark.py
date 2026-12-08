"""Collect every generative result under results/<model>/<views>/ and evaluate
each one with the SAME MeshForge pipeline. Writes comparisons/benchmark.md and
benchmark.json. Never modifies a result mesh.

Metrics are split the way the brief asks: geometry (reference error), mesh
quality (topology), generation cost (time/VRAM/RAM), and a note field for
visual artefacts that has to be filled in by a human looking at the render.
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

from geometry.io import load_mesh                       # noqa: E402
from validation.checks import validate                  # noqa: E402
from validation.reference import compare, JBL_CLIP_5    # noqa: E402
from validation import scan_quality                     # noqa: E402


def evaluate(result_dir: Path) -> dict:
    rec = json.loads((result_dir / "record.json").read_text())
    mesh = load_mesh(result_dir / "mesh.ply")           # model units, unscaled
    ref = compare(mesh, JBL_CLIP_5)
    val = validate(mesh)
    sq = scan_quality.assess(mesh, quick=True)
    e = mesh.edges_sorted
    _, c = np.unique(e, axis=0, return_counts=True)
    tri = mesh.triangles
    el = np.stack([np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1),
                   np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1),
                   np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)], 1)
    area = mesh.area_faces
    s = el.sum(1) / 2
    inr = np.where(area > 1e-15, area / np.maximum(s, 1e-15), 0)
    ar = np.where(inr > 1e-15, el.max(1) / (2 * inr), np.inf)
    genus = (2 - int(mesh.euler_number)) // 2 if mesh.is_watertight else None
    return {
        "result": str(result_dir.resolve().relative_to(ROOT)),
        "model": rec.get("tag") or rec.get("variant"), "checkpoint": rec.get("model"),
        "input": ("photo" if "real-photos" in str(result_dir) else "render"),
        "bg": (rec.get("params") or {}).get("bg"),
        "views": rec.get("views"), "n_views": len(rec.get("views", [])),
        "dtype": rec.get("dtype"), "dit_parameters_M": round(rec.get("dit_parameters", 0) / 1e6),
        "params": rec.get("params"),
        # generation cost
        "load_s": rec.get("load_s"), "generate_s": rec.get("generate_s"),
        "vram_peak_mb": rec.get("vram_peak_generate_mb"),
        "vram_after_load_mb": rec.get("vram_after_load_mb"),
        "ram_peak_mb": rec.get("ram_peak_mb"),
        # mesh
        "vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces)),
        "glb_mb": round(rec.get("outputs", {}).get("glb_bytes", 0) / 1e6, 1),
        "watertight": bool(mesh.is_watertight), "bodies": int(mesh.body_count),
        "genus": genus, "open_edges": int((c == 1).sum()),
        "non_manifold_edges": int((c > 2).sum()),
        "aspect_gt10_pct": round(100 * float((ar > 10).mean()), 2),
        "printable": val.printable, "val_errors": len(val.errors),
        "val_warnings": len(val.warnings),
        # geometry vs reference (scale-invariant)
        "ref_verdict": ref.verdict, "ref_worst_pct": ref.max_abs_error_pct,
        "ratio_err_A": ref.ratio_error_pct, "axis_err_B": ref.axis_error_pct,
        "scan_ratios": ref.scan_ratios,
        "scanqc_verdict": sq.verdict,
        "scanqc_fails": [f.check for f in sq.failures],
        "scanqc_warns": [f.check for f in sq.warnings],
    }


def render_md(rows: list[dict]) -> str:
    L = ["# Generative benchmark — same object, same metrics", "",
         "All results measured in native model units; **nothing rescaled**. "
         "Reference comparison is scale-invariant (JBL published 86.3 × 134.5 × 46.0 mm).", ""]
    L += ["## Geometry (reference proportions)", "",
          "| result | views | ref verdict | worst axis | A: mid / thin | B: long / mid / thin |",
          "|---|---:|---|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r.get('input','')} · {r['model']}/{r['n_views']}v · {r.get('bg','')} | {r['n_views']} | **{r['ref_verdict']}** | "
                 f"{r['ref_worst_pct']:+.1f}% | {r['ratio_err_A'][1]:+.1f} / {r['ratio_err_A'][2]:+.1f} | "
                 f"{r['axis_err_B'][0]:+.1f} / {r['axis_err_B'][1]:+.1f} / {r['axis_err_B'][2]:+.1f} |")
    L += ["", "## Mesh quality", "",
          "| result | faces | watertight | bodies | genus | non-manifold | aspect>10 | printable | scanqc |",
          "|---|---:|---|---:|---:|---:|---:|---|---|"]
    for r in rows:
        L.append(f"| {r['model']}/{r['n_views']}view | {r['faces']:,} | "
                 f"{'yes' if r['watertight'] else '**NO**'} | {r['bodies']} | "
                 f"{r['genus'] if r['genus'] is not None else 'n/a'} | {r['non_manifold_edges']} | "
                 f"{r['aspect_gt10_pct']}% | {'yes' if r['printable'] else '**NO**'} | "
                 f"{r['scanqc_verdict']} {r['scanqc_fails'] or ''} |")
    L += ["", "## Generation cost", "",
          "| result | DiT params | dtype | load s | generate s | VRAM peak MB | RAM peak MB |",
          "|---|---:|---|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['model']}/{r['n_views']}view | {r['dit_parameters_M']}M | {r['dtype']} | "
                 f"{r['load_s']} | {r['generate_s']} | {r['vram_peak_mb']} | {r['ram_peak_mb']} |")
    L += ["", "Load time on the first run of a checkpoint includes its download.", ""]
    return "\n".join(L)


def main(project: Path) -> None:
    # results/<model>/<views>/ from the harness, plus generated/<ts>/ from
    # `./mf generate` - both carry record.json + mesh.ply
    results = sorted(p for p in list((project / "results").glob("*/*"))
                     + list((project / "generated").glob("*"))
                     if (p / "record.json").exists() and (p / "mesh.ply").exists())
    rows = [evaluate(p) for p in results]
    out = project / "comparisons"
    out.mkdir(exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(rows, indent=2))
    (out / "benchmark.md").write_text(render_md(rows))
    print(render_md(rows))
    print(f"\nwrote {out/'benchmark.md'} and benchmark.json")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "projects/jbl-clip-5-generative")
