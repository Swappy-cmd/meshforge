"""Generative image-to-3D backends.

GENERATION is a different problem from RECONSTRUCTION and is kept separate:

  RECONSTRUCTION  real observations -> geometry that matches them
  GENERATION      1-4 views -> the object that most plausibly explains them

A generative model INVENTS the unseen surfaces. Its output can look excellent
and still be wrong in ways no validation check can see, and it has no metric
scale. Every result from this module is labelled accordingly and must be
calibrated and validated before printing.

Hunyuan3D-2mv runs in its OWN environment (~/AI/photo-to-mesh, torch cu128),
never in MeshForge's venv, which deliberately has no torch. The backend shells
out to that venv's Python and reads back the mesh plus an instrumentation
record. Nothing about Nova or MeshForge's environment is touched.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time

import httpx
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import trimesh

from .base import ReconstructionBackend, BackendInfo, BackendKind, ReconResult

GENERATIVE_WARNINGS = [
    "GENERATIVE: geometry is inferred, not measured.",
    "Unseen surfaces are invented to be plausible; they may be wrong.",
    "Scale is not metric - calibrate against a real measurement before use.",
    "Validate printability before export; run repair if needed.",
]

VIEW_NAMES = ("front", "back", "left", "right")


@dataclass
class GenerationParams:
    steps: int = 50
    octree_resolution: int = 384
    guidance_scale: float = 5.0
    seed: int = 0
    background: str = "rembg"        # rembg | threshold | none
    keep_largest: bool = True        # marching cubes sheds crumbs; drop them
    variant: str = "base"            # base | turbo  (see PRESETS)


# Measured 20 Sep 2026 on the RTX 5090, same 2-view input, seed 0.
# Surface extraction (octree) dominates wall time, not the diffusion steps:
# 50->5 steps saved 8 s, octree 384->256 saved 9-23 s. Proportions are
# unaffected by octree; turbo costs ~2 points on the worst reference axis.
# Ladder measured on the REAL front photo, same seed (session 10):
#   2mv 1.1B, 1 view  FAIL +23.7%     6.0 GB  19 s
#   2mv 1.1B, 2 views WARN +10.2%     6.0 GB  23 s
#   2.1 3.3B, 1 view  WARN  +5.7%     8.2 GB  29 s   <- larger model from ONE
#                                                       photo beat the small
#                                                       model from two
PRESETS = {
    "fast":     dict(variant="turbo", steps=5,  octree_resolution=256),  # ~5 s; renders only
    "balanced": dict(variant="base",  steps=50, octree_resolution=256),  # ~12 s
    "quality":  dict(variant="base",  steps=50, octree_resolution=384),  # ~21 s, multi-view
    "high":     dict(variant="hy21",  steps=50, octree_resolution=384),  # ~29 s, 8 GB, SINGLE image, 3.3B
}
SINGLE_IMAGE_VARIANTS = {"hy21"}

# Explicit, per-engine. Surfaced in the UI and API so nobody mistakes a
# single-image engine for a multi-view one.
ENGINE_INFO = {
    "base":  {"label": "Hunyuan3D-2mv — multi-view (1-4 views)", "params_b": 1.1, "views": "1-4"},
    "turbo": {"label": "Hunyuan3D-2mv turbo — multi-view (1-4 views), distilled", "params_b": 1.1, "views": "1-4"},
    "hy21":  {"label": "Hunyuan3D-2.1 — SINGLE image", "params_b": 3.3, "views": "front only"},
}


def params_for(preset: str, **overrides) -> GenerationParams:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset '{preset}'; have {sorted(PRESETS)}")
    return GenerationParams(**{**PRESETS[preset], **overrides})


class Hunyuan3D2MVBackend(ReconstructionBackend):
    """Hunyuan3D-2mv, shape only, 1-4 named views, via the photo-to-mesh venv."""
    name = "hunyuan3d_2mv"

    def __init__(self, python: Optional[str] = None, script: Optional[str] = None,
                 weights_dir: Optional[str] = None):
        base = Path(os.environ.get("PHOTO_TO_MESH_ROOT", "~/AI/photo-to-mesh")).expanduser()
        self.python = Path(python or base / ".venv/bin/python").expanduser()
        self.script = Path(script or base / "routeC_feedforward/gen_mv.py").expanduser()
        self.weights = Path(weights_dir or
                            "~/.cache/hy3dgen/tencent/Hunyuan3D-2mv/hunyuan3d-dit-v2-mv"
                            ).expanduser()

    def _missing(self) -> list[str]:
        m = []
        if not self.python.exists():
            m.append(f"venv python not found: {self.python}")
        if not self.script.exists():
            m.append(f"generator script not found: {self.script}")
        if not (self.weights / "model.fp16.safetensors").exists():
            m.append(f"weights not found: {self.weights}/model.fp16.safetensors")
        return m

    def _variant_weights(self, variant: str) -> Path:
        if variant == "hy21":
            return (self.weights.parent.parent / "Hunyuan3D-2.1" / "hunyuan3d-dit-v2-1"
                    / "model.fp16.ckpt")
        sub = {"base": "hunyuan3d-dit-v2-mv", "turbo": "hunyuan3d-dit-v2-mv-turbo",
               "fast": "hunyuan3d-dit-v2-mv-fast"}[variant]
        return self.weights.parent / sub / "model.fp16.safetensors"

    def info(self) -> BackendInfo:
        missing = self._missing()
        return BackendInfo(
            name=self.name, kind=BackendKind.GENERATIVE,
            available=not missing,
            detail=("GENERATIVE — Hunyuan3D 2MV · shape only · 1-4 views "
                    "(front/back/left/right) · image-only, no text prompt"
                    if not missing else "; ".join(missing)),
            scale_trustworthy=False,
            accepts=[".png", ".jpg", ".jpeg", ".webp"],
            vram_gb=8.2, download_gb=17.0,
            install_hint=("~/AI/photo-to-mesh: uv venv (py3.11, torch cu128), "
                          "weights tencent/Hunyuan3D-2mv hunyuan3d-dit-v2-mv "
                          "(4.6 GB fp16 safetensors). See docs/MODELS.md."),
        )

    # ReconstructionBackend contract: a list of input paths. For a generative
    # backend the list is ordered [front, back, left, right] with None allowed;
    # generate() below is the explicit form.
    def reconstruct(self, inputs: list[Path], **kw) -> ReconResult:
        views = {n: p for n, p in zip(VIEW_NAMES, inputs) if p}
        return self.generate(views, GenerationParams(**{
            k: v for k, v in kw.items() if k in GenerationParams.__dataclass_fields__}),
            out_dir=kw.get("out_dir"))

    # Peak measured at 6.0 GB; ask for a little more so fragmentation does not
    # tip a borderline case into OOM. With the worker already holding the
    # model (5.2 GB), generation only needs the ~0.9 GB working set on top.
    VRAM_REQUIRED_MB = 6500          # 2mv peak 6.0 GB
    VRAM_REQUIRED_HY21_MB = 9000     # 2.1 peak 8.2 GB
    VRAM_REQUIRED_WARM_MB = 1500

    SERVER = os.environ.get("MESHFORGE_MV_SERVER", "http://127.0.0.1:8790")

    def server_status(self) -> Optional[dict]:
        try:
            r = httpx.get(f"{self.SERVER}/status", timeout=1.5)
            return r.json() if r.status_code == 200 else None
        except Exception:
            return None

    def ensure_server(self, idle_s: int = 600, wait_s: float = 20.0) -> Optional[dict]:
        """Start the warm worker if it is not running. It unloads its model
        after `idle_s` and exits, so it never holds VRAM indefinitely."""
        st = self.server_status()
        if st is not None:
            return st
        script = self.script.parent / "mv_server.py"
        if not script.exists():
            return None
        port = self.SERVER.rsplit(":", 1)[-1]
        subprocess.Popen([str(self.python), str(script), "--port", port,
                          "--idle", str(idle_s), "--exit-when-idle"],
                         cwd=str(self.script.parent.parent),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
        t = time.time()
        while time.time() - t < wait_s:
            time.sleep(0.5)
            st = self.server_status()
            if st is not None:
                return st
        return None

    def release(self) -> bool:
        """Ask the worker to drop the model. The worker exits to return its
        RAM (a lingering process kept ~15 GB of heap); it respawns on the
        next generate()."""
        try:
            return httpx.post(f"{self.SERVER}/unload", timeout=10).status_code == 200
        except Exception:
            return False

    def generate(self, views: dict[str, Path], params: GenerationParams,
                 out_dir: Optional[Path] = None, vram_guard: bool = True,
                 restore_models: bool = True, use_server: bool = True) -> ReconResult:
        missing = self._missing()
        if missing:
            raise RuntimeError("Hunyuan3D-2mv not available: " + "; ".join(missing))
        # the generator runs with a different cwd, so paths must be absolute
        views = {k: Path(v).expanduser().resolve()
                 for k, v in views.items() if k in VIEW_NAMES and v}
        for k, v in views.items():
            if not v.exists():
                raise FileNotFoundError(f"{k} view not found: {v}")
        if params.variant in SINGLE_IMAGE_VARIANTS:
            if "front" not in views:
                raise ValueError(f"'{ENGINE_INFO[params.variant]['label']}' needs a front view")
            extra = sorted(set(views) - {"front"})
            if extra:
                raise ValueError(
                    f"'{ENGINE_INFO[params.variant]['label']}' accepts only a front "
                    f"image; remove {extra} or choose a multi-view engine (quality/balanced).")
        if not self._variant_weights(params.variant).exists():
            raise RuntimeError(
                f"variant '{params.variant}' weights not downloaded: "
                f"{self._variant_weights(params.variant)}")
        if not views:
            raise ValueError("at least one of front/back/left/right is required")
        out_dir = Path(out_dir or Path.cwd() / "generated" / time.strftime("%Y%m%d-%H%M%S"))
        out_dir = out_dir.expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = [str(self.python), str(self.script), "--out", str(out_dir),
               "--steps", str(params.steps), "--octree", str(params.octree_resolution),
               "--guidance", str(params.guidance_scale), "--seed", str(params.seed),
               "--bg", params.background, "--tag", f"hunyuan-2mv-{params.variant}",
               "--variant", params.variant]
        for k, p in views.items():
            cmd += [f"--{k}", str(p)]
        if params.keep_largest:
            cmd.append("--keep-largest")

        st = self.ensure_server() if use_server else None
        warm = bool(st and st.get("loaded") == params.variant)

        plan = None
        if vram_guard:
            from . import vram
            need = (self.VRAM_REQUIRED_WARM_MB if warm else
                    self.VRAM_REQUIRED_HY21_MB if params.variant == "hy21"
                    else self.VRAM_REQUIRED_MB)
            plan = vram.make_room(need)

        t = time.time()
        served_by = "subprocess"
        try:
            if st is not None:
                try:
                    r = httpx.post(f"{self.SERVER}/generate", json={
                        "views": {k: str(v) for k, v in views.items()},
                        "params": {"variant": params.variant, "steps": params.steps,
                                   "octree": params.octree_resolution,
                                   "guidance": params.guidance_scale, "seed": params.seed,
                                   "bg": params.background,
                                   "keep_largest": params.keep_largest},
                        "out": str(out_dir)}, timeout=600)
                    if r.status_code != 200:
                        raise RuntimeError(r.json().get("error", r.text))
                    served_by = "mv_server"
                except Exception as e:
                    # worker failed: fall through to the one-shot process
                    served_by = f"subprocess (worker error: {type(e).__name__})"
                    st = None
            if st is None:
                proc = subprocess.run(cmd, capture_output=True, text=True,
                                      cwd=str(self.script.parent.parent))
                if proc.returncode != 0:
                    tail = "\n".join(proc.stderr.strip().splitlines()[-12:])
                    raise RuntimeError(f"generation failed (exit {proc.returncode}):\n{tail}")
        finally:
            if plan is not None and plan.evicted and restore_models:
                from . import vram
                vram.restore(plan)
        wall = time.time() - t

        rec = json.loads((out_dir / "record.json").read_text())
        rec["served_by"] = served_by
        mesh = trimesh.load(str(out_dir / "mesh.ply"), force="mesh", process=False)
        mesh.merge_vertices()
        notes = [
            f"{rec.get('model', 'Hunyuan3D').split('/')[-1]} ({params.variant}), "
            f"views {sorted(views)}: {len(mesh.faces)} faces, "
            f"{len(mesh.vertices)} vertices in {rec.get('generate_s')} s "
            f"(load {rec.get('load_s')} s, wall {wall:.1f} s, via {served_by}"
            f"{', warm' if rec.get('warm') else ''}).",
            f"Peak VRAM {rec.get('vram_peak_generate_mb')} MB.",
            f"Output is in normalised model units (bbox "
            f"{[round(float(x), 3) for x in mesh.extents]}), NOT millimetres.",
        ] + GENERATIVE_WARNINGS
        if plan is not None:
            notes = plan.notes + notes
        metrics = {
            "backend": self.name, "kind": "generative",
            "checkpoint": rec.get("model"), "subfolder": rec.get("subfolder"),
            "variant": params.variant,
            "views": sorted(views), "params": rec.get("params"),
            "load_s": rec.get("load_s"), "generate_s": rec.get("generate_s"),
            "vram_after_load_mb": rec.get("vram_after_load_mb"),
            "vram_peak_mb": rec.get("vram_peak_generate_mb"),
            "ram_peak_mb": rec.get("ram_peak_mb"),
            "dit_parameters": rec.get("dit_parameters"),
            "faces": int(len(mesh.faces)), "vertices": int(len(mesh.vertices)),
            "watertight": bool(mesh.is_watertight), "bodies": int(mesh.body_count),
            "result_dir": str(out_dir), "prompt_supported": False,
            "served_by": served_by, "warm": bool(rec.get("warm", False)),
            "vram_plan": ({"free_before_mb": plan.free_before_mb,
                           "free_after_mb": plan.free_after_mb,
                           "evicted": plan.evicted, "restored": plan.restored}
                          if plan is not None else None),
        }
        return ReconResult(mesh=mesh, notes=notes, metrics=metrics,
                           scale_trustworthy=False)


class Trellis2Backend(ReconstructionBackend):
    """Declared, not installed. Kept so the option is visible and honest."""
    name = "trellis2"

    def info(self) -> BackendInfo:
        present = importlib.util.find_spec("trellis") is not None
        return BackendInfo(
            name=self.name, kind=BackendKind.GENERATIVE, available=present,
            detail=("TRELLIS.2 4B O-Voxel" if present else
                    "not installed - output is intentionally non-manifold; "
                    "hostile to slicing. Not planned."),
            scale_trustworthy=False, accepts=[".png", ".jpg"],
            vram_gb=16.0, download_gb=16.0)

    def reconstruct(self, inputs: list[Path], **kw) -> ReconResult:
        raise RuntimeError("TRELLIS.2 is not installed.")


# Backwards-compatible name used by the registry and earlier docs.
Hunyuan3DBackend = Hunyuan3D2MVBackend
