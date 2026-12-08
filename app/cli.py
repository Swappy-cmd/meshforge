"""MeshForge command line. `mf <command>`"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def cmd_serve(a):
    import uvicorn
    from backend.core.config import CONFIG
    host = a.host or CONFIG["server"]["host"]
    port = a.port or CONFIG["server"]["port"]
    print(f"MeshForge -> http://{host}:{port}")
    print(f"Workspace : {CONFIG.workspace}")
    uvicorn.run("backend.main:app", host=host, port=port, reload=a.reload)


def cmd_doctor(a):
    from backend.core import diagnostics
    d = diagnostics.collect()
    if a.json:
        print(json.dumps(d, indent=2))
    else:
        print(diagnostics.render_text(d))


def cmd_new(a):
    from app.project import Project
    from backend.core.config import CONFIG
    p = Project.create(CONFIG.workspace / a.name, a.name)
    print(f"Created {p.root}")


def cmd_list(a):
    from app.project import Project
    from backend.core.config import CONFIG
    ws = CONFIG.workspace
    ws.mkdir(parents=True, exist_ok=True)
    found = False
    for d in sorted(ws.iterdir()):
        if (d / "metadata.json").exists():
            p = Project.open(d)
            print(f"{p.name:<24} head={p.head or '-':<6} "
                  f"revisions={len(p.revisions)}")
            found = True
    if not found:
        print(f"No projects in {ws}")


def _open(name):
    from app.project import Project
    from backend.core.config import CONFIG
    return Project.open(CONFIG.workspace / name)


def cmd_import(a):
    p = _open(a.project)
    rev = p.import_mesh(a.file, units=a.units)
    for n in rev.notes:
        print(f"  {n}")
    print(f"-> {rev.id}")


def cmd_info(a):
    p = _open(a.project)
    s = p.summary()
    print(f"{s['name']}  ({s['root']})")
    print(f"  units {s['units']}  head {s['head']}  "
          f"calibrated {s['calibrated']}")
    for r in s["revisions"]:
        mark = "*" if r["is_head"] else " "
        print(f"  {mark} {r['id']}  {r['created']}  {r['label']}")


def cmd_validate(a):
    from validation.checks import validate
    from backend.core.config import CONFIG
    p = _open(a.project)
    g = CONFIG["geometry"]
    r = validate(p.load_head(), bed_mm=g["bed_mm"], min_wall_mm=g["min_wall_mm"])
    print(f"{'PRINTABLE' if r.printable else 'NOT PRINTABLE'} - "
          f"{len(r.errors)} errors, {len(r.warnings)} warnings")
    print(f"dimensions: {[round(v,2) for v in r.dimensions_mm]} mm")
    for f in r.findings:
        print(f"  [{f.severity:<7}] {f.check:<18} {f.message}")
    return 0 if r.printable else 1


def cmd_export(a):
    from exports.exporter import export_mesh
    p = _open(a.project)
    rid = a.revision or p.head
    out = p.root / "exports" / f"{p.name}_{rid}.{a.format}"
    path, rep, notes = export_mesh(p.load_revision(rid), out, a.format,
                                   repair=a.repair, allow_errors=a.force)
    for n in notes:
        print(n)
    print(f"-> {path}")


def _read_faces(inline, path):
    """Face selections on a real mesh run to tens of thousands of indices,
    which exceeds the shell's argument limit - hence the file form."""
    if path:
        txt = Path(path).read_text()
        return [int(x) for x in txt.replace("\n", ",").split(",") if x.strip()]
    if inline:
        return [int(x) for x in inline.split(",") if x.strip()]
    return []


def cmd_edit(a):
    """Plan and (unless --dry-run) apply an instruction from the terminal."""
    from geometry.engine import apply_plan, explain
    from geometry.selection import SelectionContext
    from models.planner import make_plan
    from models.registry import get_planner
    p = _open(a.project)
    mesh = p.load_head()
    faces = _read_faces(a.faces, getattr(a, "faces_file", None))
    sel = SelectionContext(face_indices=faces, label=a.label)
    plan = make_plan(a.prompt, sel, mesh, get_planner(),
                     "rules" if a.rules else "model")
    res = apply_plan(p, plan, sel, dry_run=a.dry_run, base_mesh=mesh)
    for line in explain(plan, res, sel):
        print(line)
    if a.dry_run:
        print("\n(dry run - nothing committed)")
    else:
        print(f"\nCommitted {res.revision.id}")


def _scan_assets(project_or_file, units, revision=None, texture=None):
    """Resolve (mesh, texture) from either a project name or a loose file."""
    from geometry.io import load_mesh
    if project_or_file and Path(project_or_file).exists() and \
            Path(project_or_file).is_file():
        return load_mesh(project_or_file, units=units), texture
    p = _open(project_or_file)
    mesh = p.load_revision(revision) if revision else p.load_head()
    if texture is None:
        c = sorted(p.root.glob("source/**/*tex*.png")) or \
            sorted(p.root.glob("source/**/*albedo*.png"))
        texture = str(c[0]) if c else None
    return mesh, texture


def cmd_generate(a):
    """GENERATIVE: 1-4 views -> Hunyuan3D-2mv -> new revision."""
    from reconstruction.registry import get_backend
    from reconstruction.generative import GenerationParams
    from validation.checks import validate
    import time as _t
    p = _open(a.project)
    b = get_backend("hunyuan3d_2mv")
    if not b.available():
        print("unavailable:", b.info().detail); return 2
    views = {v: Path(getattr(a, v)) for v in ("front", "back", "left", "right")
             if getattr(a, v)}
    out = p.root / "generated" / _t.strftime("%Y%m%d-%H%M%S")
    from reconstruction.generative import params_for
    params = params_for(a.preset, guidance_scale=a.guidance, seed=a.seed,
                        background=a.bg, keep_largest=not a.keep_fragments)
    if a.steps: params.steps = a.steps
    if a.octree: params.octree_resolution = a.octree
    res = b.generate(views, params, out_dir=out)
    rev = p.commit(res.mesh, label=f"generate hunyuan3d_2mv ({len(views)} views)",
                   operation="generate", metrics=res.metrics, notes=res.notes,
                   validation=validate(res.mesh).to_dict())
    for n in res.notes:
        print(f"  {n}")
    print(f"-> {rev.id}   ({out})")
    return 0


def cmd_release(a):
    """Free the warm generator's VRAM now."""
    from reconstruction.registry import get_backend
    b = get_backend("hunyuan3d_2mv")
    st = b.server_status()
    if st is None:
        print("worker not running; nothing held"); return 0
    print(f"worker holds: {st['loaded']} ({st['vram_mb']} MB), idle {st['idle_s']}s")
    print("released" if b.release() else "release failed")
    return 0


def cmd_photoset(a):
    """Import an iPhone photo set, preserving originals and EXIF."""
    from reconstruction.photoset import import_photos, summarise, write_manifest
    root = Path(a.project) if Path(a.project).is_dir() and \
        (Path(a.project) / "metadata").exists() else _open(a.project).root
    srcs = []
    for s_ in a.paths:
        sp = Path(s_)
        srcs.extend(sorted(sp.iterdir()) if sp.is_dir() else [sp])
    recs = import_photos(srcs, root, convert_heic=not a.no_convert)
    man = write_manifest(recs, root)
    summ = summarise(recs)
    print(f"imported {summ['count']} photos -> {root/'photos'}")
    print(f"  originals kept in {root/'source'/'photos'}")
    for k in ("resolutions", "camera_models", "focal_length_mm",
              "capture_span_seconds", "converted"):
        if summ.get(k):
            print(f"  {k}: {summ[k]}")
    for n in summ.get("notes", []):
        print(f"  NOTE: {n}")
    print(f"  manifest: {man}")
    return 0


def cmd_colmap(a):
    """Run the COLMAP pipeline on a project's photo set."""
    from reconstruction.colmap_backend import (
        run_sparse, run_dense, mesh_from_points, render_text)
    import json as _j
    root = _open(a.project).root if not Path(a.project).is_dir() \
        else Path(a.project)
    images = Path(a.images) if a.images else root / "photos"
    ws = Path(a.workspace) if a.workspace else root / "colmap"
    res = run_sparse(images, ws, matcher=a.matcher,
                     max_image_size=a.max_image_size)
    if res.sparse_ok and not a.sparse_only:
        res = run_dense(ws, images, res)
        if res.dense_points:
            mp, st = mesh_from_points(Path(res.point_cloud_path),
                                      root / "meshes" / "colmap_dense.ply")
            res.stages.append(st)
            res.mesh_path = str(mp) if mp else None
    print(render_text(res))
    out = root / "metadata" / "colmap_result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_j.dumps(res.to_dict(), indent=2))
    print(f" report: {out}")
    return 0 if res.sparse_ok else 2


def cmd_reference(a):
    """Compare a revision's proportions against known reference dimensions."""
    from validation.reference import compare, render_text, JBL_CLIP_5
    from geometry.io import load_mesh
    if a.file:
        mesh = load_mesh(a.file, units=a.units)
        label = Path(a.file).name
    else:
        p = _open(a.project)
        mesh = p.load_revision(a.revision) if a.revision else p.load_head()
        label = f"{p.name} {a.revision or p.head}"
    print(render_text(compare(mesh, JBL_CLIP_5), label))
    return 0


def cmd_compare(a):
    """A/B two scans of the same object."""
    from scripts.compare_scans import measure, render_table, verdicts
    ma, ta = _scan_assets(a.baseline, a.units, a.revision_a, a.texture_a)
    mb, tb = _scan_assets(a.candidate, a.units, a.revision_b, a.texture_b)
    sa, sb = measure(ma, ta), measure(mb, tb)
    print(f"\nA/B comparison: {a.baseline}  vs  {a.candidate}\n")
    print(render_table(sa, sb, a.name_a, a.name_b))
    print("\nscan-quality verdicts:")
    print(verdicts(ma, ta, mb, tb))
    if a.json:
        import json as _j
        Path(a.json).write_text(_j.dumps({"a": sa, "b": sb}, indent=2))
        print(f"  wrote {a.json}")
    return 0


def cmd_scanqc(a):
    """Scan-quality assessment: is this reconstruction worth editing?"""
    from validation import scan_quality
    from geometry.io import load_mesh
    if a.file:
        mesh = load_mesh(a.file, units=a.units)
        tex = a.texture
    else:
        p = _open(a.project)
        mesh = p.load_revision(a.revision) if a.revision else p.load_head()
        tex = a.texture
        if tex is None:                       # look for a baked albedo
            cands = sorted(p.root.glob("source/**/*tex*.png")) or \
                    sorted(p.root.glob("source/**/*albedo*.png"))
            tex = str(cands[0]) if cands else None
    rep = scan_quality.assess(mesh, tex, quick=a.quick)
    if a.json:
        import json as _j
        print(_j.dumps(rep.to_dict(), indent=2))
    else:
        print(scan_quality.render_text(rep))
    return 0 if rep.verdict != "FAIL" else 2


def cmd_render(a):
    """Offscreen contact sheet of a revision - for headless inspection."""
    from scripts.render_views import render
    p = _open(a.project)
    rid = a.revision or p.head
    out = a.out or (p.root / "exports" / f"{p.name}_{rid}_views.png")
    sel = _read_faces(a.faces, getattr(a, "faces_file", None)) or None
    path = render(p.load_revision(rid), out, f"{p.name} · {rid}", selected=sel)
    print(f"-> {path}")


def cmd_test(a):
    import subprocess
    return subprocess.call([sys.executable, "-m", "pytest",
                            str(ROOT / "tests"), "-q", *a.pytest_args])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mf", description="MeshForge")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the local web UI")
    s.add_argument("--host"); s.add_argument("--port", type=int)
    s.add_argument("--reload", action="store_true")
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("doctor", help="system and dependency diagnostics")
    s.add_argument("--json", action="store_true"); s.set_defaults(fn=cmd_doctor)

    s = sub.add_parser("new", help="create a project")
    s.add_argument("name"); s.set_defaults(fn=cmd_new)

    s = sub.add_parser("list", help="list projects"); s.set_defaults(fn=cmd_list)

    s = sub.add_parser("import", help="import a mesh into a project")
    s.add_argument("project"); s.add_argument("file")
    s.add_argument("--units", default="mm",
                   choices=["mm", "cm", "m", "in"],
                   help="what the FILE is in (default mm). ARKit/photogrammetry "
                        "exports are usually metres.")
    s.set_defaults(fn=cmd_import)

    s = sub.add_parser("info", help="show revisions")
    s.add_argument("project"); s.set_defaults(fn=cmd_info)

    s = sub.add_parser("validate", help="validate the head revision")
    s.add_argument("project"); s.set_defaults(fn=cmd_validate)

    s = sub.add_parser("export", help="export a revision")
    s.add_argument("project")
    s.add_argument("--format", default="stl",
                   choices=["stl", "3mf", "obj", "ply", "glb"])
    s.add_argument("--revision"); s.add_argument("--repair", action="store_true")
    s.add_argument("--force", action="store_true",
                   help="export even if validation fails")
    s.set_defaults(fn=cmd_export)

    s = sub.add_parser("edit", help="plan/apply an instruction")
    s.add_argument("project"); s.add_argument("prompt")
    s.add_argument("--faces", help="comma-separated face indices")
    s.add_argument("--faces-file", help="file of face indices (for large selections)")
    s.add_argument("--label"); s.add_argument("--rules", action="store_true",
                                              help="skip the model")
    s.add_argument("--dry-run", action="store_true"); s.set_defaults(fn=cmd_edit)

    s = sub.add_parser("generate", help="GENERATIVE: 1-4 views -> Hunyuan3D-2mv")
    s.add_argument("project")
    for v in ("front", "back", "left", "right"):
        s.add_argument(f"--{v}")
    s.add_argument("--preset", default="quality", choices=["fast", "balanced", "quality", "high"],
                   help="quality ~21s (default, use for photos) | balanced ~12s | "
                        "fast (turbo) ~5s: renders only | high: Hunyuan3D-2.1 3.3B, single image, 8 GB, ~29s")
    s.add_argument("--steps", type=int); s.add_argument("--octree", type=int)
    s.add_argument("--guidance", type=float, default=5.0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--bg", default="rembg", choices=["rembg", "threshold", "none"])
    s.add_argument("--keep-fragments", action="store_true",
                   help="keep marching-cubes crumbs (default drops them)")
    s.set_defaults(fn=cmd_generate)

    s = sub.add_parser("release", help="free the warm generator's VRAM")
    s.set_defaults(fn=cmd_release)

    s = sub.add_parser("photoset", help="import photos with EXIF preserved")
    s.add_argument("project"); s.add_argument("paths", nargs="+")
    s.add_argument("--no-convert", action="store_true")
    s.set_defaults(fn=cmd_photoset)

    s = sub.add_parser("colmap", help="run the COLMAP reconstruction pipeline")
    s.add_argument("project")
    s.add_argument("--images"); s.add_argument("--workspace")
    s.add_argument("--matcher", default="exhaustive",
                   choices=["exhaustive", "sequential"])
    s.add_argument("--max-image-size", type=int, default=2400)
    s.add_argument("--sparse-only", action="store_true")
    s.set_defaults(fn=cmd_colmap)

    s = sub.add_parser("reference", help="compare proportions to a known spec")
    s.add_argument("project", nargs="?"); s.add_argument("--file")
    s.add_argument("--revision")
    s.add_argument("--units", default="mm", choices=["mm","cm","m","in"])
    s.set_defaults(fn=cmd_reference)

    s = sub.add_parser("compare", help="A/B two scans of the same object")
    s.add_argument("baseline"); s.add_argument("candidate")
    s.add_argument("--units", default="mm", choices=["mm", "cm", "m", "in"])
    s.add_argument("--revision-a"); s.add_argument("--revision-b")
    s.add_argument("--texture-a"); s.add_argument("--texture-b")
    s.add_argument("--name-a", default="bad scan")
    s.add_argument("--name-b", default="new scan")
    s.add_argument("--json", help="also write the raw numbers here")
    s.set_defaults(fn=cmd_compare)

    s = sub.add_parser("scanqc", help="assess reconstruction quality")
    s.add_argument("project", nargs="?")
    s.add_argument("--file", help="assess a file directly instead of a project")
    s.add_argument("--units", default="mm", choices=["mm", "cm", "m", "in"])
    s.add_argument("--texture", help="baked albedo PNG")
    s.add_argument("--revision"); s.add_argument("--quick", action="store_true")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_scanqc)

    s = sub.add_parser("render", help="offscreen multi-angle PNG of a revision")
    s.add_argument("project"); s.add_argument("--revision"); s.add_argument("--out")
    s.add_argument("--faces", help="comma-separated face indices to highlight")
    s.add_argument("--faces-file")
    s.set_defaults(fn=cmd_render)

    s = sub.add_parser("test", help="run the test suite")
    s.add_argument("pytest_args", nargs="*",
                   help="extra pytest args, e.g. -- -k integration")
    s.set_defaults(fn=cmd_test)

    a = ap.parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
