"""SelectionContext - everything the AI/geometry layer knows about *what* the
user pointed at.

The MVP populates `face_indices` directly from viewport picking. The 2D image
path (`image_mask`, `camera`) is defined now so a real segmentation /
correspondence model can fill it later without changing any caller.
"""
from __future__ import annotations

import uuid
from typing import Optional, List

import numpy as np
from pydantic import BaseModel, Field


class CameraParams(BaseModel):
    """Viewport or photograph camera. Used for 2D->3D correspondence."""
    position: Optional[List[float]] = None
    target: Optional[List[float]] = None
    up: Optional[List[float]] = None
    fov_deg: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None


class SelectionContext(BaseModel):
    """Passed whole into the planner and the geometry engine."""
    id: str = Field(default_factory=lambda: f"sel_{uuid.uuid4().hex[:8]}")
    revision: Optional[str] = None

    # --- 3D selection (MVP path) ---------------------------------------
    face_indices: List[int] = Field(default_factory=list)

    # --- 2D selection (future path, carried but not yet resolved) ------
    source_image: Optional[str] = None
    image_mask_rle: Optional[str] = None
    camera: Optional[CameraParams] = None

    # --- provenance ----------------------------------------------------
    label: Optional[str] = None
    method: str = "viewport_brush"
    prompt: Optional[str] = None

    @property
    def is_empty(self) -> bool:
        return not self.face_indices

    def as_array(self) -> np.ndarray:
        return np.asarray(self.face_indices, dtype=np.int64)

    def describe(self, mesh=None) -> str:
        """Human sentence for the explainability panel."""
        if self.is_empty:
            return "whole model (no selection)"
        n = len(self.face_indices)
        base = f"{n} face{'s' if n != 1 else ''}"
        if self.label:
            base = f"'{self.label}' ({base})"
        if mesh is not None:
            try:
                area = float(mesh.area_faces[self.as_array()].sum())
                base += f", {area:.1f} mm²"
            except Exception:
                pass
        return base
