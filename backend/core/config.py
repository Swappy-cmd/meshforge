"""Configuration loading. configs/default.json, overridable by configs/local.json
and MESHFORGE_* environment variables."""
from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"
_LOCALHOST = ("127.0.0.1", "localhost", "::1", "0.0.0.0")


def _deep_merge(base: dict, over: dict) -> dict:
    out = deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class Config:
    def __init__(self, data: dict):
        self._d = data

    def __getitem__(self, k: str) -> Any:
        return self._d[k]

    def get(self, k: str, default=None):
        return self._d.get(k, default)

    @property
    def raw(self) -> dict:
        return self._d

    @property
    def workspace(self) -> Path:
        return Path(os.environ.get("MESHFORGE_WORKSPACE",
                                   self._d.get("workspace", "~/MeshForge"))
                    ).expanduser()

    def external_allowed(self, url: str) -> bool:
        """Guard: refuse non-local endpoints unless explicitly permitted."""
        if self._d.get("privacy", {}).get("allow_external_apis", False):
            return True
        return any(h in url for h in _LOCALHOST)


def load_config() -> Config:
    data = json.loads((CONFIG_DIR / "default.json").read_text())
    local = CONFIG_DIR / "local.json"
    if local.exists():
        data = _deep_merge(data, json.loads(local.read_text()))
    if (m := os.environ.get("MESHFORGE_PLANNER_MODEL")):
        data["planner"]["model"] = m
    if (m := os.environ.get("MESHFORGE_VISION_MODEL")):
        data["vision"]["model"] = m
    if (p := os.environ.get("MESHFORGE_PORT")):
        data["server"]["port"] = int(p)
    return Config(data)


CONFIG = load_config()
