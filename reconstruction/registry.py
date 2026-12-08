from __future__ import annotations

from typing import Optional

from backend.core.config import CONFIG
from .base import ReconstructionBackend
from .pointcloud import PoissonPointCloudBackend
from .generative import Hunyuan3D2MVBackend, Trellis2Backend

_BACKENDS: dict[str, ReconstructionBackend] = {
    # RECONSTRUCTION - faithful to observations
    "pointcloud_poisson": PoissonPointCloudBackend(),
    # GENERATION - plausible inference, not measurement
    "hunyuan3d_2mv": Hunyuan3D2MVBackend(),
    "trellis2": Trellis2Backend(),
}


def get_backend(name: Optional[str] = None) -> ReconstructionBackend:
    name = name or CONFIG["reconstruction"]["default_backend"]
    if name not in _BACKENDS:
        raise KeyError(f"unknown reconstruction backend '{name}'; "
                       f"have {sorted(_BACKENDS)}")
    return _BACKENDS[name]


def backend_status() -> list[dict]:
    out = []
    for n, b in _BACKENDS.items():
        try:
            i = b.info()
            out.append({
                "name": n, "kind": i.kind.value, "available": i.available,
                "detail": i.detail, "scale_trustworthy": i.scale_trustworthy,
                "accepts": i.accepts, "vram_gb": i.vram_gb,
                "download_gb": i.download_gb, "install_hint": i.install_hint,
            })
        except Exception as e:
            out.append({"name": n, "available": False, "detail": str(e)})
    return out
