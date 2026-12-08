"""Structured edit-plan schema.

The AI layer never touches geometry directly. It emits an *EditPlan*: a list of
validated operations drawn from a fixed vocabulary. Anything outside this
vocabulary is rejected before it reaches the geometry engine.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal, Optional, Union, List

from pydantic import BaseModel, Field, field_validator


class Operation(str, Enum):
    # --- selection-scoped mesh ops -------------------------------------
    SCALE_REGION = "scale_region"
    MOVE_REGION = "move_region"
    DELETE_REGION = "delete_region"
    SMOOTH_REGION = "smooth_region"
    OFFSET_REGION = "offset_region"      # clearance / inflate along normals
    FILLET_REGION = "fillet_region"
    MIRROR_REGION = "mirror_region"
    # --- whole-model ops -----------------------------------------------
    THICKEN_SHELL = "thicken_shell"
    UNIFORM_SCALE = "uniform_scale"
    SET_DIMENSION = "set_dimension"      # calibration
    CENTER_MODEL = "center_model"
    ROTATE_MODEL = "rotate_model"
    REMOVE_FRAGMENTS = "remove_fragments"
    REPAIR_MESH = "repair_mesh"


class TargetKind(str, Enum):
    SELECTION = "selection"
    WHOLE_MODEL = "whole_model"
    NAMED_FEATURE = "named_feature"


class Target(BaseModel):
    kind: TargetKind = TargetKind.SELECTION
    selection_id: Optional[str] = None
    name: Optional[str] = Field(
        None, description="Human label, e.g. 'vent' or 'usb_c_cutout'. Advisory only."
    )


Axis = Literal["x", "y", "z", "diagonal", "longest", "shortest"]
Plane = Literal["yz", "xz", "xy"]


class Params(BaseModel):
    """Union of every parameter any operation may take.

    Kept flat and permissive on purpose: the per-operation validator below
    enforces which fields are actually required. This keeps the JSON a small
    local model has to emit as simple as possible.
    """
    model_config = {"extra": "forbid"}

    scale: Optional[Union[float, List[float]]] = None
    about: Literal["centroid", "origin", "bbox_center"] = "centroid"
    offset_mm: Optional[List[float]] = None
    distance_mm: Optional[float] = None
    thickness_mm: Optional[float] = None
    radius_mm: Optional[float] = None
    factor: Optional[float] = None
    axis: Optional[Axis] = None
    target_mm: Optional[float] = None
    uniform: Optional[bool] = None       # set_dimension: False = scale only that axis
    plane: Optional[Plane] = None
    degrees: Optional[float] = None
    min_fraction: float = 0.01      # remove_fragments: keep bodies >= this * largest
    iterations: int = 5
    strength: float = 0.5
    fill_holes: bool = True

    @field_validator("scale")
    @classmethod
    def _check_scale(cls, v):
        if v is None:
            return v
        vals = v if isinstance(v, list) else [v]
        if len(vals) not in (1, 3):
            raise ValueError("scale must be a number or a list of 3 numbers")
        for s in vals:
            if not (0.001 <= float(s) <= 1000):
                raise ValueError(f"scale {s} outside sane range 0.001..1000")
        return v


# Which params each operation requires. Enforced in EditOperation.
REQUIRED: dict[Operation, tuple[str, ...]] = {
    Operation.SCALE_REGION: ("scale",),
    Operation.MOVE_REGION: ("offset_mm",),
    Operation.DELETE_REGION: (),
    Operation.SMOOTH_REGION: (),
    Operation.OFFSET_REGION: ("distance_mm",),
    Operation.FILLET_REGION: ("radius_mm",),
    Operation.MIRROR_REGION: ("plane",),
    Operation.THICKEN_SHELL: ("thickness_mm",),
    Operation.UNIFORM_SCALE: ("factor",),
    Operation.SET_DIMENSION: ("axis", "target_mm"),
    Operation.CENTER_MODEL: (),
    Operation.ROTATE_MODEL: ("axis", "degrees"),
    Operation.REMOVE_FRAGMENTS: (),
    Operation.REPAIR_MESH: (),
}

# Parameters each operation actually reads. Anything else a model volunteers is
# dropped before the plan is shown or executed, so the displayed plan is exactly
# what will run - no decorative parameters implying an effect they do not have.
RELEVANT: dict[Operation, frozenset[str]] = {
    Operation.SCALE_REGION: frozenset({"scale", "about"}),
    Operation.MOVE_REGION: frozenset({"offset_mm"}),
    Operation.DELETE_REGION: frozenset({"fill_holes"}),
    Operation.SMOOTH_REGION: frozenset({"iterations", "strength"}),
    Operation.OFFSET_REGION: frozenset({"distance_mm"}),
    Operation.FILLET_REGION: frozenset({"radius_mm", "iterations"}),
    Operation.MIRROR_REGION: frozenset({"plane"}),
    Operation.THICKEN_SHELL: frozenset({"thickness_mm"}),
    Operation.UNIFORM_SCALE: frozenset({"factor"}),
    Operation.SET_DIMENSION: frozenset({"axis", "target_mm"}),
    Operation.CENTER_MODEL: frozenset(),
    Operation.ROTATE_MODEL: frozenset({"axis", "degrees"}),
    Operation.REMOVE_FRAGMENTS: frozenset({"min_fraction"}),
    Operation.REPAIR_MESH: frozenset(),
}


# Operations that are meaningless without a face selection.
NEEDS_SELECTION = {
    Operation.SCALE_REGION,
    Operation.MOVE_REGION,
    Operation.DELETE_REGION,
    Operation.SMOOTH_REGION,
    Operation.OFFSET_REGION,
    Operation.FILLET_REGION,
    Operation.MIRROR_REGION,
}


class EditOperation(BaseModel):
    operation: Operation
    target: Target = Field(default_factory=Target)
    parameters: Params = Field(default_factory=Params)
    # Free-text, shown in the explainability panel. Never executed.
    note: Optional[str] = None

    def model_post_init(self, _ctx) -> None:
        missing = [
            p for p in REQUIRED[self.operation]
            if getattr(self.parameters, p, None) is None
        ]
        if missing:
            raise ValueError(
                f"operation '{self.operation.value}' requires parameter(s): "
                f"{', '.join(missing)}"
            )
        if self.operation in NEEDS_SELECTION:
            if self.target.kind == TargetKind.WHOLE_MODEL:
                raise ValueError(
                    f"operation '{self.operation.value}' needs a selection, "
                    "not whole_model"
                )


class EditPlan(BaseModel):
    """What the AI layer returns. Validated before any geometry runs."""
    prompt: str
    operations: List[EditOperation]
    # Explainability fields surfaced verbatim in the UI.
    interpretation: str = ""
    planner: str = "unknown"
    confidence: float = 0.0
    warnings: List[str] = Field(default_factory=list)

    @field_validator("operations")
    @classmethod
    def _non_empty(cls, v):
        if not v:
            raise ValueError("plan contains no operations")
        if len(v) > 8:
            raise ValueError("plan contains too many operations (max 8)")
        return v


def operation_catalog() -> list[dict]:
    """Machine-readable catalog, fed to the model as its vocabulary and
    served to the UI for the operation palette."""
    docs = {
        Operation.SCALE_REGION: "Scale the selected faces about their centroid. Use for 'make this X% larger/smaller'.",
        Operation.MOVE_REGION: "Translate the selected faces by an offset in mm.",
        Operation.DELETE_REGION: "Remove the selected faces, optionally filling the resulting hole.",
        Operation.SMOOTH_REGION: "Laplacian-smooth the selected faces.",
        Operation.OFFSET_REGION: "Push selected faces along their normals by distance_mm. Negative shrinks. Use for clearance around an opening.",
        Operation.FILLET_REGION: "Round the boundary of the selection by radius_mm (approximated by constrained smoothing).",
        Operation.MIRROR_REGION: "Mirror the selected faces across a plane through the model centre.",
        Operation.THICKEN_SHELL: "Give the whole model a wall thickness in mm (solidify).",
        Operation.UNIFORM_SCALE: "Scale the whole model by a factor.",
        Operation.SET_DIMENSION: "Scale the whole model so a given axis measures target_mm. Calibration. axis may be x/y/z, 'longest', 'shortest' or 'diagonal'; use 'longest' when the user says length/height without naming an axis.",
        Operation.CENTER_MODEL: "Move the model so its bounding box is centred on the origin.",
        Operation.ROTATE_MODEL: "Rotate the whole model by `degrees` about the x, y or z axis through its centre. Use to fix a Y-up scan for a Z-up print orientation ('stand it upright', 'lay it flat', 'rotate 90 degrees about x').",
        Operation.REMOVE_FRAGMENTS: "Delete disconnected bodies smaller than min_fraction of the largest body. Use for scan debris and generative marching-cubes crumbs. Never removes the main body.",
        Operation.REPAIR_MESH: "Fix normals, remove degenerate/duplicate faces, fill holes.",
    }
    return [
        {
            "operation": op.value,
            "required": list(REQUIRED[op]),
            "needs_selection": op in NEEDS_SELECTION,
            "description": docs[op],
        }
        for op in Operation
    ]
