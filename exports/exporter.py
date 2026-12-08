"""Export pipeline: mesh -> validation -> optional repair -> STL/3MF/OBJ/GLB."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import trimesh

from geometry.ops import repair_mesh
from geometry.schema import Params
from validation.checks import validate, ValidationReport

FORMATS = {
    "stl": "stl",
    "3mf": "3mf",
    "obj": "obj",
    "ply": "ply",
    "glb": "glb",
}


class ExportError(RuntimeError):
    pass


def export_mesh(
    mesh: trimesh.Trimesh,
    out_path: str | Path,
    fmt: str = "stl",
    *,
    repair: bool = False,
    allow_errors: bool = False,
) -> tuple[Path, ValidationReport, list[str]]:
    """Returns (path, report_of_exported_mesh, notes)."""
    fmt = fmt.lower().lstrip(".")
    if fmt not in FORMATS:
        raise ExportError(f"unsupported format '{fmt}'; "
                          f"expected one of {sorted(FORMATS)}")
    notes: list[str] = []
    work = mesh

    report = validate(work)
    if report.errors and repair:
        res = repair_mesh(work, None, Params())
        work = res.mesh
        notes.extend(res.notes)
        report = validate(work)
        notes.append("Re-validated after repair.")

    if report.errors and not allow_errors:
        raise ExportError(
            "export blocked by validation errors: "
            + "; ".join(f.message for f in report.errors)
            + ". Re-run with repair=true or allow_errors=true."
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = trimesh.exchange.export.export_mesh(work, str(out_path), file_type=FORMATS[fmt])
    if not out_path.exists():
        raise ExportError(f"exporter produced no file at {out_path}")
    notes.append(f"Wrote {out_path.name} ({out_path.stat().st_size} bytes, {fmt.upper()}).")
    return out_path, report, notes
