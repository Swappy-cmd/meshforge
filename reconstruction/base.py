"""Pluggable reconstruction backends.

Three genuinely different problems, kept separate on purpose:

  RECONSTRUCTION  real captured object -> geometry resembling it
                  (iPhone LiDAR point cloud, photogrammetry)
  GENERATIVE      reference image -> a plausible new object
                  (TRELLIS.2, Hunyuan3D). Never dimensionally trustworthy.
  CAD             measurements/features -> exact parametric geometry

A backend declares which it is, so the UI can warn about scale honestly.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

import trimesh


class BackendKind(str, Enum):
    RECONSTRUCTION = "reconstruction"
    GENERATIVE = "generative"
    CAD = "cad"


@dataclass
class BackendInfo:
    name: str
    kind: BackendKind
    available: bool
    detail: str = ""
    scale_trustworthy: bool = False
    accepts: list[str] = field(default_factory=list)
    vram_gb: Optional[float] = None
    download_gb: Optional[float] = None
    install_hint: Optional[str] = None


@dataclass
class ReconResult:
    mesh: trimesh.Trimesh
    notes: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    scale_trustworthy: bool = False


class ReconstructionBackend(abc.ABC):
    @abc.abstractmethod
    def info(self) -> BackendInfo: ...

    @abc.abstractmethod
    def reconstruct(self, inputs: list[Path], **kwargs) -> ReconResult: ...

    def available(self) -> bool:
        return self.info().available
