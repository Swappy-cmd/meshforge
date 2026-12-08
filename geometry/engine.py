"""Applies a validated EditPlan to a project, committing one revision per plan."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import trimesh

from app.project import Project, Revision
from geometry.ops import REGISTRY, OpResult
from geometry.schema import EditPlan, TargetKind
from geometry.selection import SelectionContext
from validation.checks import validate


@dataclass
class ApplyResult:
    revision: Optional[Revision]
    mesh: trimesh.Trimesh
    steps: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    validation: Optional[dict] = None
    committed: bool = False


class GeometryError(RuntimeError):
    pass


def apply_plan(project: Project, plan: EditPlan,
               selection: Optional[SelectionContext] = None,
               *, dry_run: bool = False,
               base_mesh: Optional[trimesh.Trimesh] = None) -> ApplyResult:
    """Run every operation in `plan` in order.

    dry_run=True computes the result and validation without writing a revision,
    which is what the preview / accept-reject flow uses.
    """
    mesh = base_mesh if base_mesh is not None else project.load_head()
    original = mesh
    selection = selection or SelectionContext()
    steps: list[dict] = []
    notes: list[str] = []

    for i, op in enumerate(plan.operations):
        fn = REGISTRY.get(op.operation)
        if fn is None:
            raise GeometryError(f"no implementation for '{op.operation.value}'")

        if op.target.kind == TargetKind.WHOLE_MODEL:
            faces = None
        else:
            faces = selection.as_array() if not selection.is_empty else None
            if faces is None:
                raise GeometryError(
                    f"'{op.operation.value}' targets a selection but none was "
                    "supplied")
            bad = faces[(faces < 0) | (faces >= len(mesh.faces))]
            if len(bad):
                raise GeometryError(
                    f"selection references {len(bad)} face indices outside this "
                    f"mesh (0..{len(mesh.faces)-1}). The selection was probably "
                    "made on a different revision.")

        before = {"faces": int(len(mesh.faces)),
                  "extents_mm": [round(float(v), 4) for v in mesh.extents]}
        try:
            res: OpResult = fn(mesh, faces, op.parameters)
        except Exception as e:
            raise GeometryError(
                f"step {i+1} ({op.operation.value}) failed: {e}") from e
        mesh = res.mesh
        steps.append({
            "index": i + 1,
            "operation": op.operation.value,
            "target": op.target.kind.value,
            "parameters": op.parameters.model_dump(exclude_none=True,
                                                   exclude_defaults=True),
            "before": before,
            "after": {"faces": int(len(mesh.faces)),
                      "extents_mm": [round(float(v), 4) for v in mesh.extents]},
            "metrics": res.metrics,
            "notes": res.notes,
        })
        notes.extend(res.notes)

    report = validate(mesh).to_dict()
    result = ApplyResult(revision=None, mesh=mesh, steps=steps, notes=notes,
                         validation=report)

    if not dry_run:
        label = plan.interpretation or plan.operations[0].operation.value
        rev = project.commit(
            mesh,
            label=label[:120],
            operation="+".join(o.operation.value for o in plan.operations),
            prompt=plan.prompt,
            plan=plan.model_dump(mode="json"),
            metrics={"steps": steps,
                     "faces_before": int(len(original.faces)),
                     "faces_after": int(len(mesh.faces))},
            notes=notes,
            validation=report,
            selection=selection.model_dump(mode="json") if not selection.is_empty else None,
        )
        result.revision = rev
        result.committed = True
    return result


def explain(plan: EditPlan, result: ApplyResult,
            selection: Optional[SelectionContext] = None) -> list[str]:
    """The explainability panel, as ordered plain-language lines."""
    sel = selection or SelectionContext()
    lines = [
        f"Selected: {sel.describe()}",
        f"Requested: {plan.prompt}",
        f"Planner: {plan.planner}",
    ]
    if plan.interpretation:
        lines.append(f"Interpreted as: {plan.interpretation}")
    for s in result.steps:
        p = ", ".join(f"{k}={v}" for k, v in s["parameters"].items()) or "no parameters"
        lines.append(f"Planned operation {s['index']}: {s['operation']} ({p})")
        for n in s["notes"]:
            lines.append(f"  Result: {n}")
        m = s["metrics"]
        if "area_change_pct" in m:
            lines.append(f"  Result: selection area {m['area_change_pct']:+.2f}%")
        if s["before"]["extents_mm"] != s["after"]["extents_mm"]:
            lines.append(f"  Bounding box: {s['before']['extents_mm']} mm"
                         f" -> {s['after']['extents_mm']} mm")
    if result.validation:
        v = result.validation
        lines.append(
            f"Validation: {'PASS' if v['printable'] else 'FAIL'} "
            f"({v['error_count']} errors, {v['warning_count']} warnings)")
    for w in plan.warnings:
        lines.append(f"Warning: {w}")
    return lines
