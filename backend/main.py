"""MeshForge HTTP API. Local-only by default."""
from __future__ import annotations

import shutil
import time
import traceback
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Body
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.project import Project, ProjectError
from backend.core.config import CONFIG
from backend.core import diagnostics
from exports.exporter import export_mesh, ExportError
from geometry.engine import apply_plan, explain, GeometryError
from geometry.io import mesh_to_viewer_payload, SUPPORTED_IMPORT, load_mesh
from geometry.schema import EditPlan, operation_catalog
from geometry.selection import SelectionContext
from models.planner import make_plan
from models.registry import get_planner, get_vision, provider_status
from reconstruction.registry import get_backend, backend_status
from validation.checks import validate

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"

app = FastAPI(title="MeshForge", version="0.1.0")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def workspace() -> Path:
    ws = CONFIG.workspace
    ws.mkdir(parents=True, exist_ok=True)
    return ws


def _safe_name(name: str) -> str:
    clean = "".join(c for c in name if c.isalnum() or c in "-_ ").strip()
    if not clean:
        raise HTTPException(400, "invalid project name")
    return clean


def get_project(name: str) -> Project:
    try:
        return Project.open(workspace() / _safe_name(name))
    except ProjectError as e:
        raise HTTPException(404, str(e))


def _selection(face_indices: Optional[list[int]], label: Optional[str],
               revision: Optional[str] = None) -> SelectionContext:
    return SelectionContext(face_indices=face_indices or [], label=label,
                            revision=revision)


def _err(e: Exception, code: int = 400):
    return HTTPException(code, f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# system
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    return {"ok": True, "version": app.version,
            "workspace": str(workspace())}


@app.get("/api/diagnostics")
def diag():
    return diagnostics.collect()


@app.get("/api/diagnostics/text", response_class=PlainTextResponse)
def diag_text():
    return diagnostics.render_text(diagnostics.collect())


@app.get("/api/providers")
def providers():
    return {"ai": provider_status(), "reconstruction": backend_status()}


@app.get("/api/operations")
def operations():
    return {"operations": operation_catalog()}


# ---------------------------------------------------------------------------
# projects
# ---------------------------------------------------------------------------

class CreateProject(BaseModel):
    name: str


@app.get("/api/projects")
def list_projects():
    out = []
    for d in sorted(workspace().iterdir()):
        if (d / "metadata.json").exists():
            try:
                p = Project.open(d)
                out.append({"name": p.name, "head": p.head,
                            "revisions": len(p.revisions)})
            except Exception:
                pass
    return {"projects": out, "workspace": str(workspace())}


@app.post("/api/projects")
def create_project(body: CreateProject):
    name = _safe_name(body.name)
    try:
        p = Project.create(workspace() / name, name)
    except ProjectError as e:
        raise _err(e, 409)
    return p.summary()


@app.get("/api/projects/{name}")
def project_summary(name: str):
    return get_project(name).summary()


@app.post("/api/projects/{name}/import")
async def import_mesh(name: str, file: UploadFile = File(...),
                      units: str = Form("mm")):
    p = get_project(name)
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_IMPORT:
        raise HTTPException(
            400, f"unsupported format '{suffix}'; expected "
                 f"{sorted(SUPPORTED_IMPORT)}")
    tmp = p.root / "source" / (file.filename or "upload" + suffix)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)
    try:
        rev = p.import_mesh(tmp, label=f"imported {tmp.name}", units=units)
    except Exception as e:
        raise _err(e)
    return {"revision": rev.id, "notes": rev.notes,
            "suggested_units": rev.metrics.get("suggested_units"),
            "summary": p.summary()}


@app.post("/api/projects/{name}/photos")
async def upload_photo(name: str, file: UploadFile = File(...),
                       role: str = Form("reference")):
    p = get_project(name)
    tmp = p.root / "photos" / (file.filename or "photo.jpg")
    with tmp.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)
    fn = p.add_photo(tmp, role)
    return {"file": fn, "summary": p.summary()}


@app.post("/api/projects/{name}/scan")
async def upload_scan(name: str, file: UploadFile = File(...),
                      kind: str = Form("scan")):
    p = get_project(name)
    tmp = p.root / "source" / (file.filename or "scan.ply")
    with tmp.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)
    fn = p.add_scan_asset(tmp, kind)
    return {"file": fn, "summary": p.summary()}


@app.get("/api/projects/{name}/photos/{filename}")
def get_photo(name: str, filename: str):
    p = get_project(name)
    f = p.root / "photos" / Path(filename).name
    if not f.exists():
        raise HTTPException(404, "no such photo")
    return FileResponse(f)


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

@app.get("/api/projects/{name}/mesh")
def get_mesh(name: str, revision: Optional[str] = None):
    p = get_project(name)
    if not p.head:
        raise HTTPException(409, "project has no geometry yet - import a mesh")
    try:
        mesh = p.load_revision(revision) if revision else p.load_head()
    except Exception as e:
        raise _err(e, 404)
    payload = mesh_to_viewer_payload(mesh)
    payload["revision"] = revision or p.head
    payload["units"] = p.units
    return payload


@app.get("/api/projects/{name}/scan-quality")
def scan_quality_report(name: str, revision: Optional[str] = None,
                        quick: bool = False):
    """Reconstruction-quality assessment. Distinct from /validate, which only
    reports mesh health - a warped scan can be perfectly watertight."""
    from validation import scan_quality
    p = get_project(name)
    if not p.head:
        raise HTTPException(409, "project has no geometry yet")
    mesh = p.load_revision(revision) if revision else p.load_head()
    tex = None
    cands = sorted(p.root.glob("source/**/*tex*.png")) or \
            sorted(p.root.glob("source/**/*albedo*.png"))
    if cands:
        tex = str(cands[0])
    return scan_quality.assess(mesh, tex, quick=quick).to_dict()


@app.get("/api/projects/{name}/validate")
def validate_rev(name: str, revision: Optional[str] = None):
    p = get_project(name)
    if not p.head:
        raise HTTPException(409, "project has no geometry yet")
    mesh = p.load_revision(revision) if revision else p.load_head()
    g = CONFIG["geometry"]
    return validate(mesh, bed_mm=g["bed_mm"],
                    min_wall_mm=g["min_wall_mm"]).to_dict()


class PlanRequest(BaseModel):
    prompt: str
    face_indices: list[int] = Field(default_factory=list)
    label: Optional[str] = None
    prefer: str = "model"          # "model" | "rules"
    preview: bool = True


@app.post("/api/projects/{name}/plan")
def plan_edit(name: str, body: PlanRequest):
    """Plan (and optionally dry-run) an edit. Nothing is committed here."""
    p = get_project(name)
    if not p.head:
        raise HTTPException(409, "project has no geometry yet")
    mesh = p.load_head()
    sel = _selection(body.face_indices, body.label, p.head)
    try:
        plan = make_plan(body.prompt, sel, mesh, get_planner(), body.prefer)
    except Exception as e:
        raise _err(e)

    out = {"plan": plan.model_dump(mode="json"),
           "selection": sel.model_dump(mode="json")}
    if body.preview:
        try:
            res = apply_plan(p, plan, sel, dry_run=True, base_mesh=mesh)
        except GeometryError as e:
            raise _err(e)
        out["preview"] = mesh_to_viewer_payload(res.mesh)
        out["steps"] = res.steps
        out["validation"] = res.validation
        out["explain"] = explain(plan, res, sel)
    return out


class ApplyRequest(BaseModel):
    plan: dict
    face_indices: list[int] = Field(default_factory=list)
    label: Optional[str] = None


@app.post("/api/projects/{name}/apply")
def apply_edit(name: str, body: ApplyRequest):
    """Commit a previously planned edit as a new revision."""
    p = get_project(name)
    try:
        plan = EditPlan(**body.plan)
    except Exception as e:
        raise _err(e)
    sel = _selection(body.face_indices, body.label, p.head)
    try:
        res = apply_plan(p, plan, sel, dry_run=False)
    except GeometryError as e:
        raise _err(e)
    return {"revision": res.revision.id, "steps": res.steps,
            "validation": res.validation,
            "explain": explain(plan, res, sel),
            "mesh": mesh_to_viewer_payload(res.mesh),
            "summary": p.summary()}


# ---------------------------------------------------------------------------
# history
# ---------------------------------------------------------------------------

@app.post("/api/projects/{name}/undo")
def undo(name: str):
    p = get_project(name)
    try:
        head = p.undo()
    except ProjectError as e:
        raise _err(e, 409)
    return {"head": head, "summary": p.summary(),
            "mesh": mesh_to_viewer_payload(p.load_head())}


@app.post("/api/projects/{name}/redo")
def redo(name: str):
    p = get_project(name)
    try:
        head = p.redo()
    except ProjectError as e:
        raise _err(e, 409)
    return {"head": head, "summary": p.summary(),
            "mesh": mesh_to_viewer_payload(p.load_head())}


@app.post("/api/projects/{name}/restore/{rid}")
def restore(name: str, rid: str):
    p = get_project(name)
    try:
        rev = p.restore(rid)
    except ProjectError as e:
        raise _err(e, 404)
    return {"revision": rev.id, "summary": p.summary(),
            "mesh": mesh_to_viewer_payload(p.load_head())}


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------

class CalibrateRequest(BaseModel):
    point_a: list[float]
    point_b: list[float]
    real_distance: float
    unit: str = "mm"
    name: str = "caliper reference"


UNIT_TO_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, "inch": 25.4}


@app.post("/api/projects/{name}/calibrate")
def calibrate(name: str, body: CalibrateRequest):
    """Two picked points + their true distance -> uniform rescale."""
    p = get_project(name)
    if not p.head:
        raise HTTPException(409, "project has no geometry yet")
    if body.unit not in UNIT_TO_MM:
        raise HTTPException(400, f"unknown unit '{body.unit}'; "
                                 f"expected {sorted(UNIT_TO_MM)}")
    a, b = np.asarray(body.point_a, float), np.asarray(body.point_b, float)
    measured = float(np.linalg.norm(b - a))
    if measured <= 1e-9:
        raise HTTPException(400, "the two points are coincident")
    target_mm = body.real_distance * UNIT_TO_MM[body.unit]
    factor = target_mm / measured

    mesh = p.load_head()
    before = mesh.extents.round(3).tolist()
    mesh = mesh.copy()
    mesh.apply_scale(factor)
    rev = p.commit(
        mesh, label=f"calibrate: {measured:.3f} -> {target_mm:.3f} mm",
        operation="calibrate",
        metrics={"measured_model_units": round(measured, 6),
                 "target_mm": target_mm, "factor": round(factor, 8),
                 "extents_before_mm": before,
                 "extents_after_mm": mesh.extents.round(3).tolist()},
        notes=[f"Picked distance measured {measured:.4f} model units; user "
               f"states it is {body.real_distance} {body.unit} "
               f"({target_mm:.3f} mm). Scaled model by {factor:.6f}."],
        validation=validate(mesh).to_dict(),
    )
    p.add_measurement(body.name, target_mm, method="two-point pick")
    p.mark_calibrated()
    return {"revision": rev.id, "factor": factor, "measured": measured,
            "target_mm": target_mm, "notes": rev.notes,
            "mesh": mesh_to_viewer_payload(mesh), "summary": p.summary()}


class MeasurementRequest(BaseModel):
    name: str
    value_mm: float
    method: str = "caliper"


@app.post("/api/projects/{name}/measurements")
def add_measurement(name: str, body: MeasurementRequest):
    p = get_project(name)
    return p.add_measurement(body.name, body.value_mm, body.method)


# ---------------------------------------------------------------------------
# reconstruction
# ---------------------------------------------------------------------------

class ReconRequest(BaseModel):
    backend: Optional[str] = None
    file: str
    assume_units: str = "m"
    depth: int = 9


@app.post("/api/projects/{name}/reconstruct")
def reconstruct(name: str, body: ReconRequest):
    p = get_project(name)
    src = p.root / "source" / Path(body.file).name
    if not src.exists():
        raise HTTPException(404, f"no such scan asset: {body.file}")
    try:
        backend = get_backend(body.backend)
    except KeyError as e:
        raise _err(e, 404)
    if not backend.available():
        raise HTTPException(
            501, f"backend '{backend.info().name}' is not installed: "
                 f"{backend.info().detail}. {backend.info().install_hint or ''}")
    try:
        res = backend.reconstruct([src], assume_units=body.assume_units,
                                  depth=body.depth)
    except Exception as e:
        raise _err(e)
    rev = p.commit(res.mesh, label=f"reconstruct ({backend.info().name})",
                   operation="reconstruct", metrics=res.metrics,
                   notes=res.notes, validation=validate(res.mesh).to_dict())
    return {"revision": rev.id, "notes": res.notes, "metrics": res.metrics,
            "scale_trustworthy": res.scale_trustworthy,
            "mesh": mesh_to_viewer_payload(res.mesh), "summary": p.summary()}


# ---------------------------------------------------------------------------
# generation (GENERATIVE - kept distinct from reconstruction)
# ---------------------------------------------------------------------------

@app.post("/api/projects/{name}/generate")
async def generate(name: str,
                   front: Optional[UploadFile] = File(None),
                   back: Optional[UploadFile] = File(None),
                   left: Optional[UploadFile] = File(None),
                   right: Optional[UploadFile] = File(None),
                   steps: int = Form(50), octree: int = Form(384),
                   guidance: float = Form(5.0), seed: int = Form(0),
                   background: str = Form("rembg"),
                   keep_largest: bool = Form(True),
                   preset: str = Form("quality")):
    """Hunyuan3D-2mv: 1-4 named views -> a plausible mesh. GENERATIVE.

    The result is committed as a revision whose notes carry the generative
    warnings verbatim, so they travel with the geometry into the history.
    """
    from reconstruction.generative import GenerationParams
    p = get_project(name)
    backend = get_backend("hunyuan3d_2mv")
    if not backend.available():
        raise HTTPException(501, backend.info().detail)
    views = {}
    gen_dir = p.root / "generated" / time.strftime("%Y%m%d-%H%M%S")
    (gen_dir / "inputs").mkdir(parents=True, exist_ok=True)
    for vname, up in (("front", front), ("back", back), ("left", left), ("right", right)):
        if up is None:
            continue
        dest = gen_dir / "inputs" / f"{vname}{Path(up.filename or '.png').suffix or '.png'}"
        with dest.open("wb") as fh:
            shutil.copyfileobj(up.file, fh)
        views[vname] = dest
        p.add_photo(dest, role=f"generation_{vname}")
    if not views:
        raise HTTPException(400, "supply at least one of front/back/left/right")
    from reconstruction.generative import params_for, PRESETS
    base = PRESETS.get(preset, PRESETS["quality"])
    params = GenerationParams(**{**base,
                                 **({"steps": steps} if steps != 50 else {}),
                                 **({"octree_resolution": octree} if octree != 384 else {}),
                                 "guidance_scale": guidance, "seed": seed,
                                 "background": background, "keep_largest": keep_largest})
    try:
        res = backend.generate(views, params, out_dir=gen_dir)
    except Exception as e:
        raise _err(e, 500)
    rev = p.commit(res.mesh, label=f"generate hunyuan3d_2mv ({len(views)} views)",
                   operation="generate", metrics=res.metrics, notes=res.notes,
                   validation=validate(res.mesh).to_dict())
    return {"revision": rev.id, "kind": "generative",
            "warnings": res.notes[-4:], "notes": res.notes, "metrics": res.metrics,
            "scale_trustworthy": False,
            "mesh": mesh_to_viewer_payload(res.mesh), "summary": p.summary()}


@app.get("/api/generate/engines")
def generate_engines():
    """Per-engine capabilities, so the UI can say exactly what each accepts."""
    from reconstruction.generative import ENGINE_INFO, PRESETS
    return {"engines": ENGINE_INFO,
            "presets": {k: {**v, **ENGINE_INFO[v["variant"]]} for k, v in PRESETS.items()}}


@app.get("/api/generate/status")
def generate_status():
    """Warm-worker state: which variant is resident and how much VRAM it holds."""
    b = get_backend("hunyuan3d_2mv")
    st = b.server_status() if hasattr(b, "server_status") else None
    return {"worker": st, "available": b.available()}


@app.post("/api/generate/release")
def generate_release():
    """Drop the resident model now (frees ~5 GB VRAM). The worker also does
    this by itself after its idle timeout."""
    b = get_backend("hunyuan3d_2mv")
    ok = b.release() if hasattr(b, "release") else False
    return {"released": ok}


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------

class ExportRequest(BaseModel):
    format: str = "stl"
    revision: Optional[str] = None
    repair: bool = False
    allow_errors: bool = False


@app.post("/api/projects/{name}/export")
def do_export(name: str, body: ExportRequest):
    p = get_project(name)
    if not p.head:
        raise HTTPException(409, "project has no geometry yet")
    rid = body.revision or p.head
    mesh = p.load_revision(rid)
    out = p.root / "exports" / f"{p.name}_{rid}.{body.format}"
    try:
        path, report, notes = export_mesh(mesh, out, body.format,
                                          repair=body.repair,
                                          allow_errors=body.allow_errors)
    except ExportError as e:
        raise _err(e, 422)
    return {"file": path.name, "path": str(path),
            "bytes": path.stat().st_size, "notes": notes,
            "validation": report.to_dict(),
            "download": f"/api/projects/{name}/exports/{path.name}"}


@app.get("/api/projects/{name}/exports/{filename}")
def download_export(name: str, filename: str):
    p = get_project(name)
    f = p.root / "exports" / Path(filename).name
    if not f.exists():
        raise HTTPException(404, "no such export")
    return FileResponse(f, filename=f.name,
                        media_type="application/octet-stream")


# ---------------------------------------------------------------------------
# static UI (mounted last so /api wins)
# ---------------------------------------------------------------------------
if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND), html=True), name="ui")
