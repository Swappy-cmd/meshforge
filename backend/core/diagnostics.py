"""System / dependency diagnostics. Used by `mf doctor` and the UI panel."""
from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return out.stdout.strip() or None
    except Exception:
        return None


def _os_info() -> dict:
    pretty = None
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                pretty = line.split("=", 1)[1].strip().strip('"')
    except Exception:
        pass
    return {"os": pretty or platform.system(), "kernel": platform.release(),
            "arch": platform.machine()}


def _cpu() -> dict:
    model, cores = None, os.cpu_count()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    return {"model": model, "logical_cores": cores}


def _memory() -> dict:
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            info[k] = v.strip()
        total = int(info["MemTotal"].split()[0]) / 1024 / 1024
        avail = int(info["MemAvailable"].split()[0]) / 1024 / 1024
        return {"total_gb": round(total, 1), "available_gb": round(avail, 1)}
    except Exception:
        return {}


def _gpu() -> dict:
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,"
                "driver_version,temperature.gpu", "--format=csv,noheader,nounits"])
    if not out:
        return {"present": False, "detail": "nvidia-smi not available"}
    name, total, used, driver, temp = [s.strip() for s in out.split(",")]
    import re
    cuda_ver = None
    smi = _run(["nvidia-smi"])
    if smi:
        m = re.search(r"CUDA(?:\s+UMD)?\s+Version:?\s*([\d.]+)", smi)
        cuda_ver = m.group(1) if m else None
    nvcc = _run(["nvcc", "--version"])
    nvcc_ver = None
    if nvcc:
        m = re.search(r"release\s+([\d.]+)", nvcc)
        nvcc_ver = m.group(1) if m else None
    cc = _run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"])
    return {
        "present": True, "name": name, "driver": driver,
        "vram_total_mb": int(total), "vram_used_mb": int(used),
        "vram_free_mb": int(total) - int(used),
        "temperature_c": int(temp), "cuda_driver_version": cuda_ver,
        "cuda_toolkit_version": nvcc_ver,
        "compute_capability": cc,
    }


def _disk() -> dict:
    try:
        u = shutil.disk_usage(str(Path.home()))
        return {"total_gb": round(u.total / 1e9, 1),
                "free_gb": round(u.free / 1e9, 1),
                "used_pct": round(u.used / u.total * 100, 1)}
    except Exception:
        return {}


GEOMETRY_PACKAGES = ["trimesh", "manifold3d", "numpy", "scipy", "shapely",
                     "networkx", "rtree", "lxml", "pymeshlab", "open3d",
                     "cadquery"]
CLI_TOOLS = ["openscad", "FreeCAD", "blender", "colmap",
             "orca-slicer", "prusa-slicer", "OrcaSlicer", "PrusaSlicer"]


def _python_packages() -> list[dict]:
    out = []
    for name in GEOMETRY_PACKAGES:
        try:
            mod = importlib.import_module(name)
            out.append({"name": name, "installed": True,
                        "version": getattr(mod, "__version__", "unknown")})
        except Exception:
            out.append({"name": name, "installed": False, "version": None})
    return out


def _cli_tools() -> list[dict]:
    return [{"name": t, "path": shutil.which(t)} for t in CLI_TOOLS]


def _ollama() -> dict:
    import httpx
    from backend.core.config import CONFIG
    host = CONFIG["planner"].get("host", "http://127.0.0.1:11434")
    try:
        r = httpx.get(f"{host}/api/tags", timeout=3.0)
        r.raise_for_status()
        models = [{"name": m["name"],
                   "size_gb": round(m.get("size", 0) / 1e9, 1)}
                  for m in r.json().get("models", [])]
        return {"reachable": True, "host": host, "models": models}
    except Exception as e:
        return {"reachable": False, "host": host,
                "detail": f"{type(e).__name__}", "models": []}


def collect() -> dict:
    from models.registry import provider_status
    from reconstruction.registry import backend_status
    return {
        "system": _os_info(),
        "cpu": _cpu(),
        "memory": _memory(),
        "gpu": _gpu(),
        "disk": _disk(),
        "python": {"version": sys.version.split()[0],
                   "executable": sys.executable,
                   "venv": sys.prefix != sys.base_prefix},
        "geometry_packages": _python_packages(),
        "cli_tools": _cli_tools(),
        "ollama": _ollama(),
        "ai_providers": provider_status(),
        "reconstruction_backends": backend_status(),
    }


def render_text(d: dict) -> str:
    L = []
    a = L.append
    a("=" * 62)
    a(" MeshForge diagnostics")
    a("=" * 62)
    s, c, m = d["system"], d["cpu"], d["memory"]
    a(f"OS          : {s['os']}  (kernel {s['kernel']}, {s['arch']})")
    a(f"CPU         : {c.get('model') or '?'} ({c.get('logical_cores')} threads)")
    a(f"RAM         : {m.get('total_gb')} GB total, {m.get('available_gb')} GB available")
    g = d["gpu"]
    if g.get("present"):
        a(f"GPU         : {g['name']}")
        a(f"VRAM        : {g['vram_free_mb']} MB free / {g['vram_total_mb']} MB "
          f"({g['vram_used_mb']} MB in use)")
        a(f"Driver      : {g['driver']}")
        a(f"CUDA        : driver {g.get('cuda_driver_version') or '?'}, "
          f"toolkit {g.get('cuda_toolkit_version') or 'no nvcc (not needed)'}")
        cc = (g.get('compute_capability') or '').strip()
        a(f"Compute cap : {cc or '?'}"
          f"{'  (Blackwell sm_120)' if cc == '12.0' else ''}")
        a(f"GPU temp    : {g['temperature_c']} C")
    else:
        a(f"GPU         : none detected ({g.get('detail')})")
    dk = d["disk"]
    a(f"Disk (home) : {dk.get('free_gb')} GB free / {dk.get('total_gb')} GB "
      f"({dk.get('used_pct')}% used)")
    p = d["python"]
    a(f"Python      : {p['version']} {'(venv)' if p['venv'] else '(SYSTEM - unexpected)'}")
    a("")
    a("Geometry packages:")
    for pkg in d["geometry_packages"]:
        mark = "OK " if pkg["installed"] else "-- "
        a(f"  {mark} {pkg['name']:<12} {pkg['version'] or 'not installed'}")
    a("")
    a("External tools:")
    for t in d["cli_tools"]:
        a(f"  {'OK ' if t['path'] else '-- '} {t['name']:<12} {t['path'] or 'not found'}")
    a("")
    o = d["ollama"]
    a(f"Ollama      : {'reachable' if o['reachable'] else 'NOT reachable'} at {o['host']}")
    for mm in o.get("models", []):
        a(f"    {mm['name']:<38} {mm['size_gb']} GB")
    a("")
    a("AI providers:")
    for pr in d["ai_providers"]:
        a(f"  {'OK ' if pr['available'] else '-- '} {pr['kind']:<8} "
          f"{pr['name']}:{pr['model']}  {pr['detail']}")
    a("")
    a("Reconstruction backends:")
    for b in d["reconstruction_backends"]:
        a(f"  {'OK ' if b['available'] else '-- '} {b['name']:<22} {b['detail']}")
    a("=" * 62)
    return "\n".join(L)
