"""MeshForge project format + revision history.

On-disk layout (deliberately human-readable; every revision is a real file you
can open with any tool after `mf export`):

    <project>/
        metadata.json          project manifest, revision graph, head pointer
        source/                raw imported scan assets, untouched
        photos/                reference photographs
        mesh/                  the originally imported mesh
        revisions/             v001.npz, v001.json, v002.npz, ...
        measurements/          calibration records
        selections/            saved selections
        exports/               STL / 3MF output
"""
from __future__ import annotations

import json
import shutil
import time
import uuid
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional

import trimesh

import numpy as np

from geometry.io import (
    load_mesh, save_revision_mesh, load_revision_mesh, SUPPORTED_IMPORT,
    guess_units, UNIT_TO_MM,
)

SUBDIRS = ("source", "photos", "mesh", "revisions", "measurements",
           "selections", "exports")


@dataclass
class Revision:
    id: str
    parent: Optional[str]
    label: str
    created: float
    prompt: Optional[str] = None
    operation: Optional[str] = None
    plan: Optional[dict] = None
    metrics: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    validation: Optional[dict] = None
    selection: Optional[dict] = None

    @property
    def created_iso(self) -> str:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.created))


class ProjectError(RuntimeError):
    pass


class Project:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.meta_path = self.root / "metadata.json"
        self._meta: dict = {}
        if self.meta_path.exists():
            self._load()

    # -- lifecycle -------------------------------------------------------
    @classmethod
    def create(cls, root: str | Path, name: Optional[str] = None) -> "Project":
        p = cls(root)
        if p.meta_path.exists():
            raise ProjectError(f"project already exists at {p.root}")
        p.root.mkdir(parents=True, exist_ok=True)
        for d in SUBDIRS:
            (p.root / d).mkdir(exist_ok=True)
        p._meta = {
            "format": "meshforge/1",
            "id": uuid.uuid4().hex[:12],
            "name": name or p.root.name,
            "created": time.time(),
            "units": "mm",
            "revisions": [],
            "head": None,
            "redo_stack": [],
            "source_mesh": None,
            "photos": [],
            "scans": [],
            "measurements": [],
            "calibrated": False,
            "reconstruction": None,
        }
        p._save()
        return p

    @classmethod
    def open(cls, root: str | Path) -> "Project":
        p = cls(root)
        if not p.meta_path.exists():
            raise ProjectError(f"no MeshForge project at {root}")
        return p

    def _load(self) -> None:
        self._meta = json.loads(self.meta_path.read_text())

    def _save(self) -> None:
        tmp = self.meta_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._meta, indent=2))
        tmp.replace(self.meta_path)

    # -- properties ------------------------------------------------------
    @property
    def name(self) -> str:
        return self._meta["name"]

    @property
    def units(self) -> str:
        return self._meta.get("units", "mm")

    @property
    def head(self) -> Optional[str]:
        return self._meta["head"]

    @property
    def revisions(self) -> list[Revision]:
        return [Revision(**r) for r in self._meta["revisions"]]

    def revision(self, rid: str) -> Revision:
        for r in self._meta["revisions"]:
            if r["id"] == rid:
                return Revision(**r)
        raise ProjectError(f"no such revision: {rid}")

    @property
    def can_undo(self) -> bool:
        if not self.head:
            return False
        return self.revision(self.head).parent is not None

    @property
    def can_redo(self) -> bool:
        return bool(self._meta.get("redo_stack"))

    # -- import ----------------------------------------------------------
    def import_mesh(self, src: str | Path, label: str = "imported",
                    units: str = "mm") -> Revision:
        src = Path(src)
        if src.suffix.lower() not in SUPPORTED_IMPORT:
            raise ProjectError(f"unsupported mesh format: {src.suffix}")
        mesh = load_mesh(src, units=units)
        dest = self.root / "mesh" / src.name
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
        self._meta["source_mesh"] = dest.name
        notes = [f"Imported {src.name}: {len(mesh.faces)} faces, "
                 f"{len(mesh.vertices)} vertices, "
                 f"bbox {mesh.extents.round(3).tolist()} mm "
                 f"(source declared as {units})."]
        if (mv := mesh.metadata.get("merged_vertices")):
            notes.append(f"Welded coincident vertices across texture/normal "
                         f"seams: {mv}.")
        if (uc := mesh.metadata.get("unit_conversion")):
            notes.append(f"Unit conversion applied: {uc}.")

        diag = float(np.linalg.norm(mesh.extents))
        suggested, why = guess_units(diag)
        if suggested:
            notes.append(
                f"SCALE LOOKS WRONG: {why}. Nothing was rescaled. Re-import "
                f"with units='{suggested}', or calibrate against a measured "
                f"distance.")
        elif why:
            notes.append(f"SCALE WARNING: {why}. Nothing was rescaled.")

        rev = self.commit(
            mesh, label=label, operation="import", notes=notes,
            metrics={"source_file": src.name,
                     "faces": int(len(mesh.faces)),
                     "source_units": units,
                     "suggested_units": suggested,
                     "extents_mm": mesh.extents.round(4).tolist()},
        )
        return rev

    def add_photo(self, src: str | Path, role: str = "reference") -> str:
        src = Path(src)
        dest = self.root / "photos" / src.name
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
        entry = {"file": dest.name, "role": role, "added": time.time()}
        self._meta["photos"] = [p for p in self._meta["photos"]
                                if p["file"] != dest.name] + [entry]
        self._save()
        return dest.name

    def add_scan_asset(self, src: str | Path, kind: str = "scan") -> str:
        src = Path(src)
        dest = self.root / "source" / src.name
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
        entry = {"file": dest.name, "kind": kind, "added": time.time(),
                 "size_bytes": dest.stat().st_size}
        self._meta["scans"] = [s for s in self._meta["scans"]
                               if s["file"] != dest.name] + [entry]
        self._save()
        return dest.name

    # -- revisions -------------------------------------------------------
    def _next_id(self) -> str:
        return f"v{len(self._meta['revisions']) + 1:03d}"

    def commit(self, mesh: trimesh.Trimesh, *, label: str,
               operation: Optional[str] = None, prompt: Optional[str] = None,
               plan: Optional[dict] = None, metrics: Optional[dict] = None,
               notes: Optional[list[str]] = None,
               validation: Optional[dict] = None,
               selection: Optional[dict] = None) -> Revision:
        rid = self._next_id()
        save_revision_mesh(mesh, self.root / "revisions" / rid)
        rev = Revision(
            id=rid, parent=self.head, label=label, created=time.time(),
            prompt=prompt, operation=operation, plan=plan,
            metrics=metrics or {}, notes=notes or [], validation=validation,
            selection=selection,
        )
        (self.root / "revisions" / f"{rid}.json").write_text(
            json.dumps(asdict(rev), indent=2))
        self._meta["revisions"].append(asdict(rev))
        self._meta["head"] = rid
        # a new edit invalidates the redo branch
        self._meta["redo_stack"] = []
        self._save()
        return rev

    def load_head(self) -> trimesh.Trimesh:
        if not self.head:
            raise ProjectError("project has no geometry yet; import a mesh first")
        return self.load_revision(self.head)

    def load_revision(self, rid: str) -> trimesh.Trimesh:
        return load_revision_mesh(self.root / "revisions" / rid)

    def undo(self) -> str:
        if not self.can_undo:
            raise ProjectError("nothing to undo")
        cur = self.revision(self.head)
        self._meta["redo_stack"].append(cur.id)
        self._meta["head"] = cur.parent
        self._save()
        return self._meta["head"]

    def redo(self) -> str:
        if not self.can_redo:
            raise ProjectError("nothing to redo")
        rid = self._meta["redo_stack"].pop()
        self._meta["head"] = rid
        self._save()
        return rid

    def restore(self, rid: str) -> Revision:
        """Restore an old revision by committing its geometry as a new one, so
        history stays append-only and nothing is ever lost."""
        old = self.revision(rid)
        mesh = self.load_revision(rid)
        return self.commit(mesh, label=f"restore of {rid} ({old.label})",
                           operation="restore",
                           metrics={"restored_from": rid},
                           notes=[f"Restored geometry from {rid}."])

    # -- measurements ----------------------------------------------------
    def add_measurement(self, name: str, value_mm: float,
                        method: str = "caliper") -> dict:
        entry = {"name": name, "value_mm": float(value_mm),
                 "method": method, "added": time.time()}
        self._meta["measurements"].append(entry)
        self._save()
        (self.root / "measurements" / "measurements.json").write_text(
            json.dumps(self._meta["measurements"], indent=2))
        return entry

    def save_selection(self, selection: dict) -> str:
        sid = selection.get("id") or f"sel_{uuid.uuid4().hex[:8]}"
        selection["id"] = sid
        (self.root / "selections" / f"{sid}.json").write_text(
            json.dumps(selection, indent=2))
        return sid

    def load_selection(self, sid: str) -> dict:
        p = self.root / "selections" / f"{sid}.json"
        if not p.exists():
            raise ProjectError(f"no such selection: {sid}")
        return json.loads(p.read_text())

    # -- summary ---------------------------------------------------------
    def summary(self) -> dict:
        return {
            "name": self.name,
            "root": str(self.root),
            "units": self.units,
            "head": self.head,
            "can_undo": self.can_undo,
            "can_redo": self.can_redo,
            "calibrated": self._meta.get("calibrated", False),
            "source_mesh": self._meta.get("source_mesh"),
            "photos": self._meta.get("photos", []),
            "scans": self._meta.get("scans", []),
            "measurements": self._meta.get("measurements", []),
            "revisions": [
                {"id": r.id, "parent": r.parent, "label": r.label,
                 "operation": r.operation, "prompt": r.prompt,
                 "created": r.created_iso, "is_head": r.id == self.head}
                for r in self.revisions
            ],
        }

    def mark_calibrated(self) -> None:
        self._meta["calibrated"] = True
        self._save()
