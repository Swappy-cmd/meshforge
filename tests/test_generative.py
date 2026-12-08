"""Generative backend + VRAM lifecycle tests.

The real Hunyuan run is expensive and needs the isolated venv, so it is gated:
it runs only when the backend reports available AND MESHFORGE_RUN_GENERATIVE=1.
Everything else here is fast and always runs.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import trimesh

from reconstruction.generative import (
    Hunyuan3D2MVBackend, GenerationParams, GENERATIVE_WARNINGS, VIEW_NAMES)
from reconstruction.base import BackendKind
from reconstruction import vram


# --- labelling: the honesty requirements ------------------------------------

def test_backend_is_labelled_generative():
    info = Hunyuan3D2MVBackend().info()
    assert info.kind is BackendKind.GENERATIVE
    assert info.scale_trustworthy is False
    assert "GENERATIVE" in info.detail or not info.available


def test_generative_warnings_cover_the_four_required_points():
    txt = " ".join(GENERATIVE_WARNINGS).lower()
    for phrase in ("inferred", "invented", "not metric", "validate"):
        assert phrase in txt, phrase


def test_unavailable_backend_says_exactly_what_is_missing(tmp_path):
    b = Hunyuan3D2MVBackend(python=tmp_path / "nope/python",
                            script=tmp_path / "nope/gen.py",
                            weights_dir=tmp_path / "nope")
    info = b.info()
    assert not info.available
    assert "venv python not found" in info.detail
    assert "weights not found" in info.detail


def test_no_prompt_support_is_declared():
    """Hunyuan3D-2mv is image-only. Faking a prompt field would be a lie."""
    import inspect
    sig = inspect.signature(Hunyuan3D2MVBackend.generate)
    assert "prompt" not in sig.parameters
    assert "prompt" not in GenerationParams.__dataclass_fields__


def test_generate_requires_a_view(tmp_path):
    b = Hunyuan3D2MVBackend()
    if not b.available():
        pytest.skip("Hunyuan venv not present")
    with pytest.raises(ValueError):
        b.generate({}, GenerationParams(), out_dir=tmp_path)


def test_missing_view_file_is_reported(tmp_path):
    b = Hunyuan3D2MVBackend()
    if not b.available():
        pytest.skip("Hunyuan venv not present")
    with pytest.raises(FileNotFoundError):
        b.generate({"front": tmp_path / "missing.png"}, GenerationParams(),
                   out_dir=tmp_path)


def test_registry_keeps_generation_and_reconstruction_distinct():
    from reconstruction.registry import backend_status
    kinds = {b["name"]: b["kind"] for b in backend_status()}
    assert kinds["pointcloud_poisson"] == "reconstruction"
    assert kinds["hunyuan3d_2mv"] == "generative"


# --- VRAM lifecycle ---------------------------------------------------------

def test_make_room_noop_when_enough_free(monkeypatch):
    monkeypatch.setattr(vram, "free_vram_mb", lambda: 20000)
    called = []
    monkeypatch.setattr(vram, "_evict", lambda h, n: called.append(n) or True)
    plan = vram.make_room(6500)
    assert plan.sufficient and not plan.evicted and not called


def test_make_room_evicts_smallest_first(monkeypatch):
    """Keep the expensive chat model resident when a cheap eviction suffices."""
    state = {"free": 5000}
    sizes = {"gpt-oss:20b": 12000, "qwen3.5:9b": 6600, "qwen3.5:4b": 4200}
    monkeypatch.setattr(vram, "free_vram_mb", lambda: state["free"])
    monkeypatch.setattr(vram, "ollama_loaded", lambda h: [
        {"name": n, "size_mb": s} for n, s in sizes.items()])
    def evict(h, n):
        state["free"] += sizes[n]; return True
    monkeypatch.setattr(vram, "_evict", evict)
    monkeypatch.setattr(vram.time, "sleep", lambda s: None)
    plan = vram.make_room(6500)
    assert [m["name"] for m in plan.evicted] == ["qwen3.5:4b"]
    assert plan.sufficient
    assert "nothing was reconfigured" in " ".join(plan.notes)


def test_make_room_keeps_evicting_until_enough(monkeypatch):
    state = {"free": 1000}
    sizes = {"a": 2000, "b": 3000, "c": 9000}
    monkeypatch.setattr(vram, "free_vram_mb", lambda: state["free"])
    monkeypatch.setattr(vram, "ollama_loaded", lambda h: [
        {"name": n, "size_mb": s} for n, s in sizes.items()])
    def evict(h, n):
        state["free"] += sizes[n]; return True
    monkeypatch.setattr(vram, "_evict", evict)
    monkeypatch.setattr(vram.time, "sleep", lambda s: None)
    plan = vram.make_room(6500)
    assert [m["name"] for m in plan.evicted] == ["a", "b", "c"]


def test_make_room_reports_when_it_cannot_help(monkeypatch):
    monkeypatch.setattr(vram, "free_vram_mb", lambda: 1000)
    monkeypatch.setattr(vram, "ollama_loaded", lambda h: [])
    plan = vram.make_room(6500)
    assert not plan.sufficient
    assert "may OOM" in " ".join(plan.notes)


def test_restore_reloads_what_was_evicted(monkeypatch):
    plan = vram.VramPlan(required_mb=1, free_before_mb=1,
                         evicted=[{"name": "x", "size_mb": 1}])
    monkeypatch.setattr(vram, "_load", lambda h, n: True)
    vram.restore(plan)
    assert plan.restored == ["x"]


# --- real generation (gated) -----------------------------------------------

@pytest.mark.skipif(os.environ.get("MESHFORGE_RUN_GENERATIVE") != "1",
                    reason="set MESHFORGE_RUN_GENERATIVE=1 to run the real model")
def test_real_generation_end_to_end(tmp_path):
    b = Hunyuan3D2MVBackend()
    if not b.available():
        pytest.skip(b.info().detail)
    root = Path(__file__).resolve().parents[1]
    front = root / "projects/jbl-clip-5-generative/source/reference_images/front.jpg"
    back = root / "projects/jbl-clip-5-generative/source/reference_images/back.jpg"
    if not front.exists():
        pytest.skip("reference inputs not present")
    res = b.generate({"front": front, "back": back},
                     GenerationParams(steps=20, octree_resolution=256),
                     out_dir=tmp_path)
    assert res.scale_trustworthy is False
    assert len(res.mesh.faces) > 10000
    assert res.metrics["prompt_supported"] is False
    assert any("GENERATIVE" in n for n in res.notes)
    assert (tmp_path / "record.json").exists()


# --- presets (measured 20 Sep) ------------------------------------------------

def test_presets_exist_and_are_distinct():
    from reconstruction.generative import PRESETS, params_for
    assert set(PRESETS) == {"quality", "balanced", "fast", "high"}
    q, f = params_for("quality"), params_for("fast")
    assert q.variant == "base" and f.variant == "turbo"
    assert f.steps < q.steps and f.octree_resolution < q.octree_resolution


def test_preset_overrides_apply():
    from reconstruction.generative import params_for
    p = params_for("fast", seed=7)
    assert p.seed == 7 and p.variant == "turbo"


def test_unknown_preset_rejected():
    from reconstruction.generative import params_for
    with pytest.raises(ValueError):
        params_for("ultra")


def test_missing_variant_weights_reported(tmp_path):
    """A preset whose weights are not downloaded must say so, not crash in
    the subprocess."""
    b = Hunyuan3D2MVBackend()
    if not b.available():
        pytest.skip("Hunyuan venv not present")
    p = GenerationParams(variant="fast")            # -fast weights not fetched
    if b._variant_weights("fast").exists():
        pytest.skip("fast weights present")
    img = tmp_path / "x.png"
    from PIL import Image
    Image.new("RGB", (8, 8)).save(img)
    with pytest.raises(RuntimeError, match="not downloaded"):
        b.generate({"front": img}, p, out_dir=tmp_path)


# --- warm worker integration (mocked; the real one is exercised manually) ---

def test_generate_uses_server_when_up(tmp_path, monkeypatch):
    """When the worker answers /status, generation goes through it and the
    record says so; the subprocess must not be spawned."""
    import reconstruction.generative as g
    # weights_dir must be the base-variant folder: sibling variants resolve
    # from its parent
    wd = tmp_path / "hunyuan3d-dit-v2-mv"
    b = Hunyuan3D2MVBackend(python=tmp_path / "py", script=tmp_path / "gen.py",
                            weights_dir=wd)
    (tmp_path / "py").touch(); (tmp_path / "gen.py").touch()
    wd.mkdir(); (wd / "model.fp16.safetensors").touch()
    img = tmp_path / "f.png"
    from PIL import Image
    Image.new("RGB", (8, 8)).save(img)
    out = tmp_path / "out"

    monkeypatch.setattr(b, "ensure_server", lambda **k: {"loaded": "base"})
    monkeypatch.setattr(g.vram, "make_room", lambda mb: g.vram.VramPlan(mb, 99999, [], 99999)) \
        if hasattr(g, "vram") else None

    class R:
        status_code = 200
        def json(self): return {}
    def fake_post(url, json=None, timeout=None):
        # write what the real worker would write
        m = trimesh.creation.box(extents=[1, 2, 0.5])
        out.mkdir(parents=True, exist_ok=True)
        m.export(str(out / "mesh.ply"))
        (out / "record.json").write_text(json_mod.dumps({
            "model": "x", "subfolder": "y", "load_s": 0.0, "warm": True,
            "generate_s": 1.0, "vram_peak_generate_mb": 1, "ram_peak_mb": 1,
            "dit_parameters": 1, "params": {}, "outputs": {"glb_bytes": 0}}))
        return R()
    import json as json_mod
    monkeypatch.setattr(g.httpx, "post", fake_post)
    spawned = []
    monkeypatch.setattr(g.subprocess, "run",
                        lambda *a, **k: spawned.append(a) or (_ for _ in ()).throw(AssertionError("subprocess used")))
    res = b.generate({"front": img}, GenerationParams(), out_dir=out, vram_guard=False)
    assert res.metrics["served_by"] == "mv_server"
    assert res.metrics["warm"] is True
    assert not spawned


def test_generate_falls_back_when_server_missing(tmp_path, monkeypatch):
    import reconstruction.generative as g
    # weights_dir must be the base-variant folder: sibling variants resolve
    # from its parent
    wd = tmp_path / "hunyuan3d-dit-v2-mv"
    b = Hunyuan3D2MVBackend(python=tmp_path / "py", script=tmp_path / "gen.py",
                            weights_dir=wd)
    (tmp_path / "py").touch(); (tmp_path / "gen.py").touch()
    wd.mkdir(); (wd / "model.fp16.safetensors").touch()
    img = tmp_path / "f.png"
    from PIL import Image
    Image.new("RGB", (8, 8)).save(img)
    out = tmp_path / "out"
    monkeypatch.setattr(b, "ensure_server", lambda **k: None)
    import json as json_mod
    class P:
        returncode = 0; stderr = ""
    def fake_run(cmd, **k):
        m = trimesh.creation.box(extents=[1, 2, 0.5])
        out.mkdir(parents=True, exist_ok=True)
        m.export(str(out / "mesh.ply"))
        (out / "record.json").write_text(json_mod.dumps({
            "model": "x", "subfolder": "y", "load_s": 17.0, "generate_s": 5.0,
            "vram_peak_generate_mb": 1, "ram_peak_mb": 1, "dit_parameters": 1,
            "params": {}, "outputs": {"glb_bytes": 0}}))
        return P()
    monkeypatch.setattr(g.subprocess, "run", fake_run)
    res = b.generate({"front": img}, GenerationParams(), out_dir=out, vram_guard=False)
    assert res.metrics["served_by"] == "subprocess"
    assert res.metrics["warm"] is False


def test_warm_worker_needs_less_vram_headroom():
    assert Hunyuan3D2MVBackend.VRAM_REQUIRED_WARM_MB < Hunyuan3D2MVBackend.VRAM_REQUIRED_MB


def test_single_image_engine_rejects_extra_views(tmp_path):
    """Extra views must be refused with a clear message, never silently dropped."""
    from reconstruction.generative import ENGINE_INFO
    # mirror the real cache layout: <root>/tencent/<repo>/<subfolder>/
    wd = tmp_path / "tencent" / "Hunyuan3D-2mv" / "hunyuan3d-dit-v2-mv"; wd.mkdir(parents=True)
    (wd / "model.fp16.safetensors").touch()
    hy = tmp_path / "tencent" / "Hunyuan3D-2.1" / "hunyuan3d-dit-v2-1"; hy.mkdir(parents=True)
    (hy / "model.fp16.ckpt").touch()
    (tmp_path / "py").touch(); (tmp_path / "gen.py").touch()
    b = Hunyuan3D2MVBackend(python=tmp_path / "py", script=tmp_path / "gen.py", weights_dir=wd)
    from PIL import Image
    f = tmp_path / "f.png"; Image.new("RGB", (8, 8)).save(f)
    with pytest.raises(ValueError, match="only a front"):
        b.generate({"front": f, "back": f}, GenerationParams(variant="hy21"),
                   out_dir=tmp_path / "o", vram_guard=False)
    assert "SINGLE" in ENGINE_INFO["hy21"]["label"]
    assert "multi-view" in ENGINE_INFO["base"]["label"]
