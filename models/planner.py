"""Turns a natural-language instruction into a validated EditPlan.

Order of attack:
  1. the configured local model, constrained by a JSON schema
  2. schema validation against geometry.schema (rejects anything invented)
  3. one repair round-trip if validation failed, showing the model its error
  4. the deterministic rule planner as fallback

Whichever path produced the plan is recorded in `plan.planner` and shown in the
UI, so a rules-only result is never presented as a model result.
"""
from __future__ import annotations

import json
from typing import Optional

import trimesh
from pydantic import ValidationError

from geometry.schema import (
    EditPlan, EditOperation, Operation, Params, Target, TargetKind,
    operation_catalog, NEEDS_SELECTION, RELEVANT, REQUIRED,
)
from geometry.selection import SelectionContext
from models import rule_planner
from models.base import PlannerProvider

_PARAM_FIELDS = ("scale", "offset_mm", "distance_mm", "thickness_mm",
                 "radius_mm", "factor", "axis", "target_mm", "plane",
                 "degrees", "min_fraction", "iterations", "strength",
                 "fill_holes", "about")

WHOLE_MODEL_OPS = {
    Operation.THICKEN_SHELL, Operation.UNIFORM_SCALE, Operation.SET_DIMENSION,
    Operation.CENTER_MODEL, Operation.REPAIR_MESH, Operation.ROTATE_MODEL,
    Operation.REMOVE_FRAGMENTS,
}


def output_schema() -> dict:
    """Flat schema the local model fills in. Deliberately simpler than the
    internal EditPlan: small models handle a flat object far more reliably."""
    return {
        "type": "object",
        "properties": {
            "interpretation": {
                "type": "string",
                "description": "One sentence restating what you will do, in mm.",
            },
            "operations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "operation": {
                            "type": "string",
                            "enum": [o.value for o in Operation],
                        },
                        "scale": {
                            "type": "number",
                            "description": "Uniform scale factor.",
                        },
                        "scale_xyz": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 3, "maxItems": 3,
                            "description": "Per-axis scale [sx,sy,sz]. Use this "
                                           "instead of `scale` for an opening "
                                           "in a thin wall, with 1.0 on the "
                                           "thickness axis.",
                        },
                        "offset_mm": {"type": "array",
                                      "items": {"type": "number"}},
                        "distance_mm": {"type": "number"},
                        "thickness_mm": {"type": "number"},
                        "radius_mm": {"type": "number"},
                        "factor": {"type": "number"},
                        "axis": {"type": "string",
                                 "enum": ["x", "y", "z", "diagonal"]},
                        "target_mm": {"type": "number"},
                        "degrees": {"type": "number"},
                        "min_fraction": {"type": "number"},
                        "plane": {"type": "string",
                                  "enum": ["yz", "xz", "xy"]},
                        "iterations": {"type": "integer"},
                        "note": {"type": "string"},
                    },
                    "required": ["operation"],
                },
            },
        },
        "required": ["interpretation", "operations"],
    }


def system_prompt() -> str:
    cat = operation_catalog()
    lines = [
        "You are the planning layer of MeshForge, a 3D-print preparation tool.",
        "You translate the user's instruction into geometry operations.",
        "You never invent geometry and never describe how to do it by hand.",
        "",
        "RULES:",
        "- All lengths are MILLIMETRES. Convert inches (x25.4) and cm (x10).",
        "- 'N percent larger' -> scale = 1 + N/100. 'N percent smaller' -> 1 - N/100.",
        "- Axes: +x right, +y forward/back, +z up.",
        "- Use exactly one operation unless the instruction clearly has two parts.",
        "- OPENINGS (vent, slot, hole, cutout) in a thin wall: scale only in the",
        "  plane of the wall. Give `scale` as [sx, sy, sz] with 1.0 on the wall-",
        "  thickness axis, otherwise you also thicken the part.",
        "- Only emit the parameters an operation needs.",
        "- If the user's instruction is vague about amount, pick a sensible",
        "  engineering default and say so in `interpretation`.",
        "",
        "AVAILABLE OPERATIONS:",
    ]
    for c in cat:
        sel = " [needs a selection]" if c["needs_selection"] else " [whole model]"
        params = sorted(RELEVANT[Operation(c["operation"])])
        pj = ", ".join(f"`{x}`" for x in params) if params else "no parameters"
        lines.append(f"- {c['operation']}{sel}: {c['description']}")
        lines.append(f"    parameters: {pj}"
                     + (f"  (required: {', '.join(c['required'])})"
                        if c["required"] else ""))
    lines += [
        "",
        "Put every number in the named parameter fields. A value written only "
        "in `note` is ignored and your answer will be rejected.",
        "To scale an opening in a thin wall use `scale_xyz`, e.g. "
        "[1.2, 1.2, 1.0].",
    ]
    return "\n".join(lines)


def user_prompt(prompt: str, selection: SelectionContext,
                mesh: Optional[trimesh.Trimesh]) -> str:
    parts = [f"INSTRUCTION: {prompt}", ""]
    if mesh is not None:
        e = mesh.extents
        parts += [
            "MODEL:",
            f"- bounding box: {e[0]:.2f} x {e[1]:.2f} x {e[2]:.2f} mm",
            f"- {len(mesh.faces)} faces, watertight={mesh.is_watertight}",
        ]
    if selection.is_empty:
        parts += ["", "SELECTION: none. Only whole-model operations are valid."]
    else:
        parts += ["", f"SELECTION: {selection.describe(mesh)}"]
        if selection.label:
            parts.append(f"- the user calls this region '{selection.label}'")
        if mesh is not None:
            try:
                sub = mesh.faces[selection.as_array()]
                pts = mesh.vertices[sub.ravel()]
                ext = pts.max(axis=0) - pts.min(axis=0)
                parts.append(
                    f"- selected region bounding box: "
                    f"{ext[0]:.2f} x {ext[1]:.2f} x {ext[2]:.2f} mm")
                thin = int(ext.argmin())
                if ext[thin] < 0.34 * float(ext.max()):
                    axis = "xyz"[thin]
                    vec = ["1.0", "1.0", "1.0"]
                    parts.append(
                        f"- this selection is thin along {axis} "
                        f"({ext[thin]:.2f} mm): it is a wall or an opening "
                        f"through one. If scaling it, keep {axis} at 1.0, "
                        f"e.g. scale=[{', '.join(v if i != thin else '1.0' for i, v in enumerate(['S','S','S']))}]"
                        .replace("S", "1.2"))
            except Exception:
                pass
    parts += ["", "Return the operations as JSON."]
    return "\n".join(parts)


def _to_edit_plan(raw: dict, prompt: str, selection: SelectionContext,
                  planner_name: str) -> EditPlan:
    ops: list[EditOperation] = []
    for item in raw.get("operations", []):
        op = Operation(item["operation"])
        fields = {k: v for k, v in item.items()
                  if k in _PARAM_FIELDS and v is not None}
        if item.get("scale_xyz"):
            fields["scale"] = list(item["scale_xyz"])
        # drop parameters this operation does not read, so the plan shown to
        # the user is exactly what executes
        fields = {k: v for k, v in fields.items() if k in RELEVANT[op]}
        params = Params(**fields)
        if op in WHOLE_MODEL_OPS:
            tgt = Target(kind=TargetKind.WHOLE_MODEL)
        else:
            tgt = Target(kind=TargetKind.SELECTION,
                         selection_id=selection.id if not selection.is_empty else None,
                         name=selection.label)
        ops.append(EditOperation(operation=op, target=tgt, parameters=params,
                                 note=item.get("note")))
    ops, dropped = _dedupe(ops)
    plan = EditPlan(prompt=prompt, operations=ops,
                    interpretation=raw.get("interpretation", ""),
                    planner=planner_name, confidence=0.75)
    if dropped:
        plan.warnings.append(
            f"Dropped {dropped} duplicate operation(s): the model emitted the "
            "same edit more than once, which would have applied it twice.")
    return plan


def _dedupe(ops: list[EditOperation]) -> tuple[list[EditOperation], int]:
    """Small models sometimes repeat an operation verbatim. Applying it twice
    silently squares the effect (a 1.2 scale becomes 1.44), so identical
    operations are collapsed and the user is told.

    Only exact duplicates are removed. Two *different* operations of the same
    type are legitimate ('move it left, then up') and are kept.
    """
    seen: set[str] = set()
    out: list[EditOperation] = []
    dropped = 0
    for op in ops:
        key = op.model_dump_json(exclude={"note"})
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        out.append(op)
    return out, dropped


# Example values used to build a concrete template per parameter.
_EXAMPLE = {
    "scale": 1.2, "scale_xyz": [1.2, 1.2, 1.0], "offset_mm": [0.5, 0.0, 0.0],
    "distance_mm": -0.4, "thickness_mm": 1.5, "radius_mm": 1.0, "factor": 1.2,
    "axis": "x", "target_mm": 142.5, "plane": "yz", "degrees": 90,
    "iterations": 8,
}


def _repair_hint(raw: dict | None, err: Exception) -> str:
    """Turn a schema rejection into a concrete corrected template.

    A 4B model regularly reasons correctly and then puts the number in the
    wrong field - e.g. answering 'scale this 10% larger' with
    `target_mm`/`plane` and a note saying "scale x and y by 1.10". Handing it
    back the exact JSON shape for the operation it already chose recovers far
    more of those than echoing a pydantic traceback.
    """
    lines = [f"Your previous answer was rejected: {err}", ""]
    ops = (raw or {}).get("operations") or []
    named = [o.get("operation") for o in ops
             if isinstance(o, dict) and o.get("operation") in
             {x.value for x in Operation}]
    for name in dict.fromkeys(named):
        op = Operation(name)
        fields = {k: _EXAMPLE.get(k, 0) for k in REQUIRED[op]}
        if op is Operation.SCALE_REGION:
            fields = {"scale_xyz": _EXAMPLE["scale_xyz"]}
        tmpl = {"operation": name, **fields}
        lines.append(
            f"'{name}' takes EXACTLY these parameters: "
            f"{sorted(RELEVANT[op]) or 'none'}. "
            f"Put the number in those fields, not in a note. Example:")
        lines.append(json.dumps(tmpl))
    lines.append("")
    lines.append("Return corrected JSON now.")
    return "\n".join(lines)


def _guard_inplane(plan: EditPlan, selection: SelectionContext,
                   mesh) -> EditPlan:
    """Geometry-aware correction the model cannot be trusted to get right.

    Scaling an opening in a thin wall by a uniform factor also scales the wall
    thickness, silently changing a dimension the user did not ask about. When
    we can measure that the selection is thin, we pin the thin axis to 1.0 and
    say so in the plan warnings - the correction is always visible, never
    silent.
    """
    if mesh is None or selection.is_empty:
        return plan
    try:
        import numpy as np
        pts = mesh.vertices[mesh.faces[selection.as_array()].ravel()]
        ext = pts.max(axis=0) - pts.min(axis=0)
        thin = int(ext.argmin())
        if ext[thin] >= 0.34 * float(ext.max()):
            return plan
    except Exception:
        return plan

    for op in plan.operations:
        if op.operation is not Operation.SCALE_REGION:
            continue
        sc = op.parameters.scale
        if sc is None or isinstance(sc, list):
            continue
        corrected = [float(sc)] * 3
        corrected[thin] = 1.0
        op.parameters.scale = corrected
        plan.warnings.append(
            f"Adjusted uniform scale {sc} to {corrected}: the selection is "
            f"only {ext[thin]:.2f} mm thick along {'xyz'[thin]}, so a uniform "
            f"scale would also have changed the wall thickness.")
    return plan


def make_plan(prompt: str, selection: Optional[SelectionContext] = None,
              mesh: Optional[trimesh.Trimesh] = None,
              provider: Optional[PlannerProvider] = None,
              prefer: str = "model") -> EditPlan:
    """prefer: 'model' (LLM first, rules fallback) or 'rules' (rules only)."""
    selection = selection or SelectionContext()
    warnings: list[str] = []

    if prefer == "rules" or provider is None or not provider.available():
        if provider is not None and prefer != "rules" and not provider.available():
            warnings.append(
                f"Model unavailable ({provider.info().detail}); used "
                "deterministic rules instead.")
        plan = rule_planner.plan(prompt, selection, mesh)
        plan.warnings = warnings
        return plan

    schema = output_schema()
    sysp, usrp = system_prompt(), user_prompt(prompt, selection, mesh)
    last_err = None
    raw_last: dict | None = None
    for attempt in range(2):
        try:
            raw = provider.complete_json(sysp, usrp, schema)
            raw_last = raw
            plan = _to_edit_plan(raw, prompt, selection,
                                 f"{provider.info().name}:{provider.info().model}")
            plan.warnings = warnings
            return _guard_inplane(plan, selection, mesh)
        except (ValidationError, ValueError, KeyError) as e:
            last_err = e
            usrp = f"{usrp}\n\n{_repair_hint(raw_last, e)}"
        except Exception as e:           # transport / timeout
            last_err = e
            break

    warnings.append(f"Model plan rejected ({type(last_err).__name__}: "
                    f"{str(last_err)[:160]}); fell back to deterministic rules.")
    try:
        plan = rule_planner.plan(prompt, selection, mesh)
        plan.warnings = warnings
        return plan
    except rule_planner.RulePlanError as e:
        raise ValueError(
            f"Could not plan '{prompt}'. Model failed ({last_err}); "
            f"no rule matched either ({e})."
        ) from e
