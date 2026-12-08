"""Compare a reconstruction against known reference dimensions.

This is an accuracy DIAGNOSTIC. It never modifies geometry - it measures how
far a scan's proportions are from a manufacturer specification and says where
the error lives.

Why proportions and not absolute size: our scans have no verified scale (no
caliper measurements yet), so absolute millimetres prove nothing. Axis RATIOS
are scale-invariant, so a proportion mismatch is real evidence of distortion
regardless of how the scan was scaled.

TWO ERROR FIGURES ARE REPORTED, AND THEY ANSWER DIFFERENT QUESTIONS
--------------------------------------------------------------------
  ratio_error_pct   METHOD A: normalise to the LONGEST axis.
                    err_i = (scan_i/scan_0) / (ref_i/ref_0) - 1
                    Independent per axis (given the longest as reference).
                    err_0 is 0 by definition.

  axis_error_pct    METHOD B: best-fit UNIFORM scale k, the geometric mean of
                    the three per-axis factors:
                    k = exp(mean(log(ref) - log(scan)))
                    err_i = scan_i*k / ref_i - 1
                    By construction sum(log(1+err_i)) = 0, so the three
                    figures are NOT independent: any one is determined by
                    the other two, err_2 = 1/((1+err_0)(1+err_1)) - 1.

  Consequence: two scans with DIFFERENT raw shortest-axis ratios can show
  IDENTICAL method-B shortest-axis errors if the products of their other two
  errors happen to match. That happened with the two JBL captures
  (-15.8% / -15.6% under B, but -10.7% / -30.1% under A) and was initially
  mis-reported as a consistent depth collapse. It is not evidence of one.
  Method B says how far the scan is from the reference as a whole; only
  method A supports a per-axis claim.

Caveats that must travel with any result here:
  * published dimensions are usually the product's bounding box including
    protrusions, rounded to 0.1 mm, and the measurement convention is not
    stated;
  * matching scan axes to spec axes is done by sorting both longest-first,
    which is right for a bounding box but assumes the scan is not so distorted
    that the axis ORDER changed;
  * agreement here is necessary, not sufficient - a scan can have correct
    proportions and still be locally wrong.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Optional

import numpy as np
import trimesh


@dataclass
class ReferenceSpec:
    name: str
    dimensions_mm: tuple[float, float, float]
    source: str
    includes: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def sorted_mm(self) -> np.ndarray:
        return np.sort(np.asarray(self.dimensions_mm, float))[::-1]

    @property
    def ratios(self) -> np.ndarray:
        s = self.sorted_mm
        return s / s[0]


# Published by JBL. Treated as reference, not as verified ground truth:
# the measurement convention is not stated and it has not been checked with
# calipers against Ab's actual unit.
JBL_CLIP_5 = ReferenceSpec(
    name="JBL Clip 5",
    dimensions_mm=(86.3, 134.5, 46.0),
    source="JBL published specification (W x H x D)",
    includes="believed to include the integrated carabiner",
    notes=[
        "not verified against the physical unit with calipers",
        "carabiner position may change the bounding box if it pivots",
    ],
)


@dataclass
class ReferenceComparison:
    reference: str
    scan_mm: list[float]
    reference_mm: list[float]
    scan_ratios: list[float]
    reference_ratios: list[float]
    ratio_error_pct: list[float]
    best_fit_scale: float
    scaled_scan_mm: list[float]
    axis_error_mm: list[float]
    axis_error_pct: list[float]
    worst_axis: str
    max_abs_error_pct: float
    verdict: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def compare(mesh: trimesh.Trimesh, ref: ReferenceSpec = JBL_CLIP_5,
            label: str = "scan") -> ReferenceComparison:
    scan = np.sort(np.asarray(mesh.extents, float))[::-1]
    r = ref.sorted_mm

    scan_ratios = scan / scan[0]
    ratio_err = (scan_ratios / ref.ratios - 1.0) * 100.0

    # Best-fit uniform scale in log space: treats over- and under-estimates
    # symmetrically instead of letting the longest axis dominate.
    best = float(np.exp(np.mean(np.log(r) - np.log(scan))))
    scaled = scan * best
    err_mm = scaled - r
    err_pct = (scaled / r - 1.0) * 100.0

    worst = int(np.argmax(np.abs(err_pct)))
    axis_names = ["longest", "middle", "shortest"]
    mx = float(np.max(np.abs(err_pct)))
    verdict = "PASS" if mx < 5 else ("WARN" if mx < 12 else "FAIL")

    notes = list(ref.notes)
    notes.append(
        "Proportions are scale-invariant, so this result does not depend on "
        "the scan's (unverified) absolute scale.")
    notes.append(
        "axis_error_pct (best-fit) figures sum to zero in log space and are "
        "not independent; for a per-axis claim use ratio_error_pct.")
    if abs(ratio_err[1]) > 15 or abs(ratio_err[2]) > 15:
        notes.append(
            "A ratio error this large cannot be fixed by rescaling - the shape "
            "itself differs from the reference.")

    return ReferenceComparison(
        reference=ref.name,
        scan_mm=[round(float(x), 2) for x in scan],
        reference_mm=[round(float(x), 2) for x in r],
        scan_ratios=[round(float(x), 4) for x in scan_ratios],
        reference_ratios=[round(float(x), 4) for x in ref.ratios],
        ratio_error_pct=[round(float(x), 1) for x in ratio_err],
        best_fit_scale=round(best, 5),
        scaled_scan_mm=[round(float(x), 2) for x in scaled],
        axis_error_mm=[round(float(x), 2) for x in err_mm],
        axis_error_pct=[round(float(x), 1) for x in err_pct],
        worst_axis=axis_names[worst],
        max_abs_error_pct=round(mx, 1),
        verdict=verdict,
        notes=notes,
    )


def render_text(c: ReferenceComparison, label: str = "scan") -> str:
    bar = "=" * 68
    L = [bar, f" {label} vs {c.reference}: {c.verdict}"
              f"   (worst axis {c.worst_axis}, {c.max_abs_error_pct:+.1f}%)", bar]
    L.append(f" {'axis':<10}{'reference':>12}{'scan (raw)':>14}"
             f"{'scan scaled':>14}{'B: best-fit':>13}{'A: to-longest':>15}")
    names = ["longest", "middle", "shortest"]
    for i, n in enumerate(names):
        L.append(f" {n:<10}{c.reference_mm[i]:>12.1f}{c.scan_mm[i]:>14.1f}"
                 f"{c.scaled_scan_mm[i]:>14.1f}"
                 f"{c.axis_error_pct[i]:>+12.1f}%"
                 f"{c.ratio_error_pct[i]:>+14.1f}%")
    L.append("")
    L.append(f" B: best-fit uniform scale x{c.best_fit_scale} (geometric mean);")
    L.append(f"    its three errors sum to zero in log space - NOT independent.")
    L.append(f" A: normalised to the longest axis; per-axis, independent.")
    L.append(f" shape ratios  reference {c.reference_ratios}")
    L.append(f"               scan      {c.scan_ratios}")
    L.append("")
    for n in c.notes:
        L.append(f" - {n}")
    L.append(bar)
    return "\n".join(L)
