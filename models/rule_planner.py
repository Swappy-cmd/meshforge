"""Deterministic rule-based planner.

This is NOT an AI model and is never labelled as one: plans it produces are
tagged `planner="rules"` in the UI. It exists so the whole application is
usable with no model running, and as the fallback when a model returns
something that fails schema validation.

It handles the phrasings that actually come up in print-prep work. Anything it
does not recognise raises, and the caller decides what to do.
"""
from __future__ import annotations

import re
from typing import Optional

from geometry.schema import EditPlan, EditOperation, Operation, Params, Target, TargetKind
from geometry.selection import SelectionContext

NUM = r"([-+]?\d*\.?\d+)"

# left/right = -/+X, back/forward = -/+Y, down/up = -/+Z (Z-up, print convention)
DIRECTIONS = {
    "left": (-1, 0, 0), "right": (1, 0, 0),
    "back": (0, -1, 0), "backward": (0, -1, 0), "backwards": (0, -1, 0),
    "forward": (0, 1, 0), "forwards": (0, 1, 0), "front": (0, 1, 0),
    "down": (0, 0, -1), "up": (0, 0, 1),
    "inward": (0, 0, -1), "outward": (0, 0, 1),
}


class RulePlanError(ValueError):
    pass


def _to_mm(value: float, unit: Optional[str]) -> float:
    u = (unit or "mm").lower().strip()
    if u in ("mm", "millimetre", "millimeter", "millimetres", "millimeters"):
        return value
    if u in ("cm", "centimetre", "centimeter", "centimetres", "centimeters"):
        return value * 10.0
    if u in ("m", "metre", "meter"):
        return value * 1000.0
    if u in ("in", "inch", "inches", '"'):
        return value * 25.4
    if u in ("thou", "mil", "mils"):
        return value * 0.0254
    return value


UNIT = r"(mm|millimet(?:er|re)s?|cm|centimet(?:er|re)s?|m|inch(?:es)?|in|thou|mils?)"


def _inplane_scale(factor: float, mesh, selection) -> object:
    """For a thin selection (a wall or an opening through one) scale only in
    the plane of the wall, so the part does not get thicker as a side effect."""
    if mesh is None or selection is None or selection.is_empty:
        return round(factor, 6)
    try:
        import numpy as np
        pts = mesh.vertices[mesh.faces[selection.as_array()].ravel()]
        ext = pts.max(axis=0) - pts.min(axis=0)
        thin = int(ext.argmin())
        if ext[thin] < 0.34 * float(ext.max()):
            s = [round(factor, 6)] * 3
            s[thin] = 1.0
            return s
    except Exception:
        pass
    return round(factor, 6)


def plan(prompt: str, selection: Optional[SelectionContext] = None,
         mesh=None) -> EditPlan:
    p = prompt.lower().strip()
    sel = selection or SelectionContext()
    has_sel = not sel.is_empty
    tgt = Target(kind=TargetKind.SELECTION if has_sel else TargetKind.WHOLE_MODEL,
                 selection_id=sel.id if has_sel else None,
                 name=sel.label)
    whole = Target(kind=TargetKind.WHOLE_MODEL)

    def mk(op, params, interp, note=None):
        t = whole if op in (Operation.THICKEN_SHELL, Operation.UNIFORM_SCALE,
                            Operation.SET_DIMENSION, Operation.CENTER_MODEL,
                            Operation.REPAIR_MESH,
                            Operation.ROTATE_MODEL,
                            Operation.REMOVE_FRAGMENTS) else tgt
        return EditPlan(prompt=prompt, planner="rules", confidence=0.9,
                        interpretation=interp,
                        operations=[EditOperation(operation=op, target=t,
                                                  parameters=params, note=note)])

    # --- 'N mm thicker / thinner' on a selection = offset along normals ---
    m = re.search(rf"{NUM}\s*{UNIT}?\s*(thicker|thinner|fatter|slimmer)\b", p)
    if m and has_sel:
        d = _to_mm(float(m.group(1)), m.group(2))
        if m.group(3) in ("thinner", "slimmer"):
            d = -abs(d)
        return mk(Operation.OFFSET_REGION, Params(distance_mm=d),
                  f"Offset the selected region {d:+} mm along its normals "
                  f"({'thicker' if d > 0 else 'thinner'}).")

    # --- wall thickness -------------------------------------------------
    m = re.search(rf"(?:wall\s*)?thick(?:ness)?\s*(?:to|of|=|:)?\s*{NUM}\s*{UNIT}?", p)
    if m and ("thick" in p or "wall" in p):
        t = _to_mm(float(m.group(1)), m.group(2))
        return mk(Operation.THICKEN_SHELL, Params(thickness_mm=t),
                  f"Set wall thickness to {t} mm (whole model).")

    # --- clearance ------------------------------------------------------
    m = re.search(rf"clearance\s*(?:of)?\s*{NUM}\s*{UNIT}?", p) or \
        re.search(rf"{NUM}\s*{UNIT}?\s*clearance", p)
    if m:
        d = _to_mm(float(m.group(1)), m.group(2))
        if not has_sel:
            raise RulePlanError("clearance needs a selected region")
        # clearance around an opening = push its walls outward from the hole,
        # i.e. inward along surface normals
        return mk(Operation.OFFSET_REGION, Params(distance_mm=-abs(d)),
                  f"Add {abs(d)} mm clearance by offsetting the selected walls "
                  f"{-abs(d)} mm along their normals.")

    # --- percentage scaling ---------------------------------------------
    m = re.search(rf"{NUM}\s*(?:%|percent|per cent)", p)
    if m:
        pct = float(m.group(1))
        shrink = any(w in p for w in ("smaller", "shrink", "reduce", "decrease",
                                      "tighten", "narrower", "less"))
        factor = 1 - pct / 100 if shrink else 1 + pct / 100
        if has_sel:
            sc = _inplane_scale(factor, mesh, sel)
            extra = ("" if not isinstance(sc, list) else
                     " (in the plane of the wall only, so thickness is kept)")
            return mk(Operation.SCALE_REGION, Params(scale=sc),
                      f"Scale the selected region by {factor:.3f} "
                      f"({'-' if shrink else '+'}{pct}%){extra}.")
        return mk(Operation.UNIFORM_SCALE, Params(factor=round(factor, 6)),
                  f"Scale the whole model by {factor:.3f}.")

    # --- calibration: make X <n> mm ------------------------------------
    m = re.search(rf"\b(width|wide|height|tall|depth|deep|shortest|long|length|longest|diagonal)\b"
                  rf"[^0-9]{{0,20}}{NUM}\s*{UNIT}?", p)
    if m is None:
        # "make it 2 inches wide" - number precedes the axis word
        m2 = re.search(rf"{NUM}\s*{UNIT}?\s*"
                       rf"\b(wide|width|tall|height|deep|depth|long|length|diagonal)\b", p)
        if m2:
            class _M:  # normalise group order to (axis_word, value, unit)
                def __init__(s_, a, b, c): s_._g = (None, a, b, c)
                def group(s_, i): return s_._g[i]
            m = _M(m2.group(3), m2.group(1), m2.group(2))
    if m and any(w in p for w in ("make", "set", "scale", "calibrate", "should be", "is")):
        axis_word = m.group(1)
        # 'length' means the object's longest dimension, not a fixed axis:
        # generated and scanned meshes arrive in arbitrary orientations.
        axis = {"width": "x", "wide": "x",
                "long": "longest", "length": "longest", "longest": "longest",
                "depth": "y", "deep": "y",
                "height": "z", "tall": "z",
                "diagonal": "diagonal"}.get(axis_word, "longest")
        val = _to_mm(float(m.group(2)), m.group(3))
        axis = "shortest" if axis_word == "shortest" else axis
        # "only" / "without changing the others" / "squeeze" -> non-uniform
        only = bool(re.search(r"\b(only|alone|just that|without (changing|scaling|touching)|squeeze|squash|flatten|non[- ]?uniform)\b", p))
        return mk(Operation.SET_DIMENSION, Params(axis=axis, target_mm=val, uniform=not only),
                  f"Calibrate: scale {'only the ' + axis + ' axis' if only else 'the model'} so its {axis} axis measures {val} mm.")

    # --- fragments / debris ----------------------------------------------
    if re.search(r"\b(fragments?|debris|crumbs?|floating|specks?|loose (pieces|bits)|stray)\b", p):
        return mk(Operation.REMOVE_FRAGMENTS, Params(),
                  "Remove disconnected fragments smaller than 1% of the main body.")

    # --- remove / delete (before 'move': "remove" contains "move") -------
    if re.search(r"\b(remove|delete|cut away|get rid of|erase)\b", p):
        if not has_sel:
            raise RulePlanError("remove needs a selected region")
        fill = not any(w in p for w in ("leave open", "open hole", "don't fill",
                                        "do not fill"))
        return mk(Operation.DELETE_REGION, Params(fill_holes=fill),
                  f"Delete the selected faces"
                  f"{' and fill the hole' if fill else ', leaving the hole open'}.")

    # --- move by distance + direction -----------------------------------
    if re.search(r"\b(move|shift|nudge|translate|offset)\b", p):
        m = re.search(rf"{NUM}\s*{UNIT}?", p)
        d = _to_mm(float(m.group(1)), m.group(2)) if m else None
        direction = next((v for k, v in DIRECTIONS.items()
                          if re.search(rf"\b{k}\b", p)), None)
        if d is not None and direction is not None:
            off = [round(c * d, 6) for c in direction]
            if not has_sel:
                raise RulePlanError("move needs a selected region")
            return mk(Operation.MOVE_REGION, Params(offset_mm=off),
                      f"Translate the selected region by {off} mm.")
        raise RulePlanError(
            "understood 'move' but not both a distance and a direction "
            "(try: 'move this 0.5 mm left')")

    # --- smooth / flatten -------------------------------------------------
    if any(w in p for w in ("smooth", "flatten", "flatter", "even out", "denoise")):
        if not has_sel:
            raise RulePlanError("smoothing needs a selected region")
        strong = any(w in p for w in ("very", "a lot", "heavily", "much"))
        return mk(Operation.SMOOTH_REGION,
                  Params(iterations=20 if strong else 8, strength=0.6),
                  "Laplacian-smooth the selected region.")

    # --- fillet / round ---------------------------------------------------
    if any(w in p for w in ("fillet", "round", "chamfer", "soften the edge")):
        m = re.search(rf"{NUM}\s*{UNIT}?", p)
        r = _to_mm(float(m.group(1)), m.group(2)) if m else 1.0
        if not has_sel:
            raise RulePlanError("fillet needs a selected region")
        return mk(Operation.FILLET_REGION, Params(radius_mm=r),
                  f"Approximate a {r} mm fillet on the selection boundary.",
                  note="Mesh approximation, not an exact B-rep fillet.")

    # --- mirror -------------------------------------------------------------
    if "mirror" in p or "symmetr" in p:
        plane = "yz"
        for k, v in (("xz", "xz"), ("xy", "xy"), ("yz", "yz")):
            if k in p:
                plane = v
        if not has_sel:
            raise RulePlanError("mirror needs a selected region")
        return mk(Operation.MIRROR_REGION, Params(plane=plane),
                  f"Mirror the selected region across the {plane} plane.")

    # --- plain distance offset along normals --------------------------------
    m = re.search(rf"(?:grow|expand|inflate|enlarge|widen|shrink|contract)"
                  rf"[^0-9]{{0,20}}{NUM}\s*{UNIT}?", p)
    if m:
        d = _to_mm(float(m.group(1)), m.group(2))
        if any(w in p for w in ("shrink", "contract")):
            d = -abs(d)
        if not has_sel:
            raise RulePlanError("offset needs a selected region")
        return mk(Operation.OFFSET_REGION, Params(distance_mm=d),
                  f"Offset the selected region {d:+} mm along its normals.")

    # --- rotate / orientation -------------------------------------------
    if re.search(r"\b(rotate|turn|stand.*(up|upright)|lay.*flat|upright|"
                 r"on its side|z.?up|y.?up)\b", p):
        m = re.search(rf"{NUM}\s*(?:deg|degrees|°)", p)
        deg = float(m.group(1)) if m else 90.0
        axis = "x"
        for a in ("x", "y", "z"):
            if re.search(rf"\b(?:about|around|on)\s+(?:the\s+)?{a}\b", p):
                axis = a
        if re.search(r"\b(stand|upright|z.?up)\b", p) and not m:
            # Y-up -> Z-up is +90 about x
            axis, deg = "x", 90.0
        return mk(Operation.ROTATE_MODEL, Params(axis=axis, degrees=deg),
                  f"Rotate the whole model {deg:g}deg about {axis}.")

    # --- housekeeping ---------------------------------------------------------
    if any(w in p for w in ("repair", "fix the mesh", "make watertight", "heal")):
        return mk(Operation.REPAIR_MESH, Params(), "Repair mesh.")
    if "cent" in p and any(w in p for w in ("centre", "center", "origin")):
        return mk(Operation.CENTER_MODEL, Params(), "Centre the model on the origin.")

    raise RulePlanError(f"no deterministic rule matched: {prompt!r}")
