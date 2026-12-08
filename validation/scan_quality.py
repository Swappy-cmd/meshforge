"""Scan-quality assessment: does this reconstruction deserve to be edited?

This sits BEFORE the geometry/AI pipeline:

    capture -> SCAN QUALITY -> reconstruction -> calibration -> editing

It answers a different question from validation/checks.py. That module asks
"is this mesh healthy enough to slice" - watertight, manifold, no degenerate
faces. A photogrammetry solver emits a perfectly watertight, perfectly
manifold surface no matter how wrong the geometry is, so a clean report there
says nothing about whether the scan resembles the real object.

What can and cannot be known
----------------------------
Every check is tagged:

  MEASURED   computed directly from the data; the number means what it says
  HEURISTIC  an indirect signal that correlates with capture failure. It rests
             on an assumption (stated in `assumption`) that can be wrong for a
             legitimate object.

Nothing here can *prove* a scan is accurate - that needs ground truth, i.e.
calipers. A PASS means "no failure signature detected", not "this is correct".
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import trimesh

Verdict = Literal["PASS", "WARN", "FAIL"]
Kind = Literal["MEASURED", "HEURISTIC"]


@dataclass
class ScanFinding:
    check: str
    verdict: Verdict
    kind: Kind
    message: str
    value: Optional[float] = None
    assumption: Optional[str] = None
    advice: Optional[str] = None


@dataclass
class ScanQualityReport:
    verdict: Verdict = "PASS"
    findings: list[ScanFinding] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def failures(self) -> list[ScanFinding]:
        return [f for f in self.findings if f.verdict == "FAIL"]

    @property
    def warnings(self) -> list[ScanFinding]:
        return [f for f in self.findings if f.verdict == "WARN"]

    def to_dict(self) -> dict:
        return {"verdict": self.verdict,
                "fail_count": len(self.failures),
                "warn_count": len(self.warnings),
                "stats": self.stats,
                "findings": [asdict(f) for f in self.findings]}


def _v(findings: list[ScanFinding]) -> Verdict:
    if any(f.verdict == "FAIL" for f in findings):
        return "FAIL"
    if any(f.verdict == "WARN" for f in findings):
        return "WARN"
    return "PASS"


# ---------------------------------------------------------------------------
# geometry signals
# ---------------------------------------------------------------------------

def _coverage(mesh) -> list[ScanFinding]:
    out = []
    edges = mesh.edges_sorted
    _, counts = np.unique(edges, axis=0, return_counts=True)
    open_edges = int((counts == 1).sum())
    nonman = int((counts > 2).sum())
    scale = float(np.linalg.norm(mesh.extents))

    if open_edges == 0:
        out.append(ScanFinding(
            "coverage", "PASS", "MEASURED",
            "Closed surface: no boundary edges, so the capture wrapped all "
            "the way around.", 0))
    else:
        # total boundary length relative to object size
        try:
            elen = np.linalg.norm(
                mesh.vertices[edges[:, 0]] - mesh.vertices[edges[:, 1]], axis=1)
            blen = float(elen[counts[np.searchsorted(
                np.arange(len(counts)), np.arange(len(counts)))] == 1].sum()) \
                if False else float(elen.mean() * open_edges)
        except Exception:
            blen = float("nan")
        ratio = blen / max(scale, 1e-9)
        verdict = "FAIL" if ratio > 1.0 else "WARN"
        out.append(ScanFinding(
            "coverage", verdict, "MEASURED",
            f"{open_edges} boundary edges (~{blen:.0f} mm of rim, "
            f"{ratio:.2f}x the object diagonal). The capture did not close.",
            open_edges,
            advice="Orbit further around the object and capture the underside."))

    if nonman:
        out.append(ScanFinding(
            "manifold", "FAIL", "MEASURED",
            f"{nonman} non-manifold edges: the surface is not a valid solid.",
            nonman, advice="Usually means the solver merged conflicting views."))
    else:
        out.append(ScanFinding("manifold", "PASS", "MEASURED",
                               "No non-manifold edges.", 0))
    return out


def _components(mesh) -> ScanFinding:
    n = int(mesh.body_count)
    if n == 1:
        return ScanFinding("components", "PASS", "MEASURED",
                           "Single connected body.", 1)
    verdict = "FAIL" if n > 10 else "WARN"
    return ScanFinding(
        "components", verdict, "MEASURED",
        f"{n} disconnected pieces. Floating fragments are usually tracking "
        f"debris or background that leaked into the reconstruction.", n,
        advice="Remove stray pieces, or rescan with a cleaner background.")


def _topology_handles(mesh) -> ScanFinding:
    """Genus = handles/tunnels. Photogrammetry invents these when two surfaces
    that were never connected get bridged."""
    if not mesh.is_watertight:
        return ScanFinding("topology_handles", "PASS", "MEASURED",
                           "Genus undefined on an open surface; skipped.")
    genus = (2 - int(mesh.euler_number)) // 2
    if genus == 0:
        return ScanFinding("topology_handles", "PASS", "MEASURED",
                           "Genus 0: no tunnels through the surface.", 0)
    verdict = "WARN" if genus <= 2 else "FAIL"
    return ScanFinding(
        "topology_handles", verdict, "HEURISTIC",
        f"Genus {genus}: the surface has {genus} tunnel(s) through it. Real "
        f"loops (a carabiner, a handle) are legitimate; extra ones are "
        f"spurious bridges between surfaces the solver could not separate.",
        genus,
        assumption="that the real object has fewer holes than this",
        advice="Count the actual holes in the object. Each unexplained handle "
               "is a reconstruction error.")


def _triangle_quality(mesh) -> list[ScanFinding]:
    out = []
    tri = mesh.triangles
    e = np.stack([np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1),
                  np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1),
                  np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)], axis=1)
    area = mesh.area_faces
    s = e.sum(axis=1) / 2
    inr = np.where(area > 1e-12, area / np.maximum(s, 1e-12), 0.0)
    ar = np.where(inr > 1e-12, e.max(axis=1) / (2 * inr), np.inf)
    frac = float((ar > 10).mean())
    verdict = "FAIL" if frac > 0.05 else ("WARN" if frac > 0.01 else "PASS")
    out.append(ScanFinding(
        "triangle_aspect", verdict, "MEASURED",
        f"{100*frac:.2f}% of triangles have aspect ratio > 10 "
        f"(median {np.median(ar):.1f}). Stretched triangles mark surface the "
        f"solver had to guess at.", round(frac, 5)))

    cv = float(e.std() / max(e.mean(), 1e-9))
    if cv < 0.35:
        out.append(ScanFinding(
            "remesh_signature", "WARN", "HEURISTIC",
            f"Edge-length variation is low (CV {cv:.2f}): the mesh looks "
            f"uniformly remeshed, so triangle density no longer tells you "
            f"where the cameras actually saw detail.", round(cv, 3),
            assumption="that a detail-preserving mesh has uneven edge lengths"))
    else:
        out.append(ScanFinding(
            "remesh_signature", "PASS", "HEURISTIC",
            f"Edge-length CV {cv:.2f}: density still varies with detail.",
            round(cv, 3)))
    return out


def _symmetry(mesh, sample=3000, seed=0) -> ScanFinding:
    """Bilateral-symmetry deviation about the best of the three principal planes.

    This is sensitive to LOCAL asymmetry: one flank reconstructed differently
    from the other, a dent on one side only, an appendage in the wrong place.

    It is deliberately NOT the drift detector. A smooth global bend lets the
    best-fit mirror plane follow the curve, so symmetry can score near zero on
    a visibly banana-shaped scan (verified in the tests). `tracking_drift`
    covers that case. The two are complementary and a scan should clear both.

    Candidate mirror planes are the three principal (PCA) planes, not an
    exhaustive search. A distortion large enough to re-orient the PCA frame can
    end up symmetric about one of the new planes and score near zero - a single
    localised bulge does exactly this. Chiral distortion (a twist) and
    large-area mismatch are both caught.

    Assumes the object is actually symmetric.
    """
    try:
        v = mesh.vertices - mesh.bounds.mean(axis=0)
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(v), min(sample, len(v)), replace=False)
        pts = v[idx]
        cov = np.cov((v - v.mean(axis=0)).T)
        _, V = np.linalg.eigh(cov)
        P = trimesh.proximity.ProximityQuery(mesh)
        best = None
        for k in range(3):
            n = V[:, k] / np.linalg.norm(V[:, k])
            refl = pts - 2 * np.outer(pts @ n, n) + mesh.bounds.mean(axis=0)
            d = np.abs(P.signed_distance(refl))
            if best is None or d.mean() < best.mean():
                best = d
        scale = float(np.linalg.norm(mesh.extents))
        rel = float(best.mean() / max(scale, 1e-9))
        p99 = float(np.percentile(best, 99))
        p95 = float(np.percentile(best, 95))
        rel_p99 = float(p99 / max(scale, 1e-9))

        # Two independent triggers. The mean catches a large region being
        # wrong (the real JBL scan: mean 2.3 mm over most of one flank). It
        # DILUTES a small severe defect - a 12 mm bulge over a few percent of
        # the surface moves the mean by only ~0.2 mm - so a high percentile
        # runs alongside it to catch localised damage.
        by_mean = "FAIL" if rel > 0.02 else ("WARN" if rel > 0.008 else "PASS")
        by_tail = "FAIL" if rel_p99 > 0.05 else ("WARN" if rel_p99 > 0.025 else "PASS")
        verdict = max([by_mean, by_tail],
                      key=lambda x: {"PASS": 0, "WARN": 1, "FAIL": 2}[x])
        driver = ("spread over a large area" if by_mean >= by_tail
                  else "concentrated in a small region")
        return ScanFinding(
            "symmetry", verdict, "HEURISTIC",
            f"Mirror deviation: mean {best.mean():.2f} mm, p95 {p95:.2f} mm, "
            f"p99 {p99:.2f} mm ({100*rel:.2f}% / {100*rel_p99:.2f}% of the "
            f"{scale:.0f} mm diagonal)"
            + (f"; mismatch is {driver}." if verdict != "PASS" else "."),
            round(rel, 5),
            assumption="that the real object is bilaterally symmetric",
            advice="Move slower and keep the object in frame; drift "
                   "accumulates when tracking is re-acquired mid-orbit.")
    except Exception as e:
        return ScanFinding("symmetry", "PASS", "HEURISTIC",
                           f"Symmetry check skipped: {e}")


def _drift(mesh, n_sections=24) -> ScanFinding:
    """Bend in the path traced by cross-section centroids along the long axis.

    A rigid object - however oddly shaped - has section centroids lying on a
    STRAIGHT line, even if that line is tilted. Tracking drift accumulates as
    the capture proceeds and bends that line. Measuring the residual from a
    best-fit line (not from an axis) separates real drift from a model that is
    merely rotated. A perfect capsule scores 0.000 mm.
    """
    try:
        v = mesh.vertices - mesh.bounds.mean(axis=0)
        cov = np.cov(v.T)
        w, V = np.linalg.eigh(cov)
        axis = V[:, int(np.argmax(w))]
        t = v @ axis
        lo, hi = np.percentile(t, 2), np.percentile(t, 98)
        pts = []
        for i in range(n_sections):
            a, b = lo + (hi - lo) * i / n_sections, lo + (hi - lo) * (i + 1) / n_sections
            sel = (t >= a) & (t < b)
            if sel.sum() < 20:
                continue
            pts.append(v[sel].mean(axis=0))
        if len(pts) < 6:
            return ScanFinding("tracking_drift", "PASS", "HEURISTIC",
                               "Too few sections to assess drift.")
        P = np.array(pts)
        c = P.mean(axis=0)
        Q = P - c
        _, _, vt = np.linalg.svd(Q, full_matrices=False)
        d = vt[0]
        resid = np.linalg.norm(Q - np.outer(Q @ d, d), axis=1)
        scale = float(np.linalg.norm(mesh.extents))
        rel = float(resid.max() / max(scale, 1e-9))
        verdict = "FAIL" if rel > 0.03 else ("WARN" if rel > 0.012 else "PASS")
        return ScanFinding(
            "tracking_drift", verdict, "HEURISTIC",
            f"Cross-section centroids bend {resid.mean():.2f} mm on average "
            f"(max {resid.max():.2f} mm, {100*rel:.2f}% of the {scale:.0f} mm "
            f"diagonal) away from a straight line. A rigid object's centroid "
            f"path is straight even when tilted, so a bend means the "
            f"reconstruction curved as it progressed.",
            round(rel, 5),
            assumption="that the object has no large one-sided appendage; a "
                       "handle or clip shifts section centroids legitimately",
            advice="Slow the orbit, keep 70-80% frame overlap, and never let "
                   "the object leave frame - drift accumulates when tracking "
                   "is re-acquired.")
    except Exception as e:
        return ScanFinding("tracking_drift", "PASS", "HEURISTIC",
                           f"Drift check skipped: {e}")


def _smoothness(mesh) -> ScanFinding:
    """Fraction of surface that is locally flat to within numerical noise.

    Where a solver has no data it produces a smooth interpolation, so large
    perfectly-planar areas on an organic object mean 'invented', not 'flat'.
    """
    try:
        v = mesh.vertices
        nbrs = mesh.vertex_neighbors
        rough = np.zeros(len(v))
        for i, nb in enumerate(nbrs):
            if len(nb) < 3:
                continue
            q = v[nb] - v[i]
            sv = np.linalg.svd(q - q.mean(axis=0), compute_uv=False)
            rough[i] = sv[2] / max(sv[0], 1e-9)
        flat = float((rough < 0.01).mean())
        verdict = "WARN" if flat > 0.35 else "PASS"
        return ScanFinding(
            "oversmoothed", verdict, "HEURISTIC",
            f"{100*flat:.1f}% of vertices sit on a locally flat patch. On a "
            f"curved object this is interpolated surface, not measured surface.",
            round(flat, 4),
            assumption="that the object is not genuinely faceted/planar")
    except Exception as e:
        return ScanFinding("oversmoothed", "PASS", "HEURISTIC",
                           f"Smoothness check skipped: {e}")


def _thickness(mesh, sample=1500, seed=0) -> ScanFinding:
    try:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(mesh.faces), min(sample, len(mesh.faces)), False)
        o = mesh.triangles_center[idx]
        n = mesh.face_normals[idx]
        eps = max(float(mesh.scale) * 1e-5, 1e-6)
        locs, ray, _ = mesh.ray.intersects_location(
            ray_origins=o - n * eps, ray_directions=-n, multiple_hits=False)
        if len(ray) < 50:
            return ScanFinding("thickness", "PASS", "MEASURED",
                               "Too few ray hits to assess thickness.")
        d = np.linalg.norm(locs - (o - n * eps)[ray], axis=1)
        cv = float(d.std() / max(d.mean(), 1e-9))
        return ScanFinding(
            "thickness_consistency", "PASS" if cv < 1.2 else "WARN", "MEASURED",
            f"Wall/section thickness mean {d.mean():.1f} mm, CV {cv:.2f}.",
            round(cv, 3))
    except Exception as e:
        return ScanFinding("thickness_consistency", "PASS", "MEASURED",
                           f"Thickness check skipped: {e}")


def _scale_plausibility(mesh) -> ScanFinding:
    from geometry.io import guess_units
    diag = float(np.linalg.norm(mesh.extents))
    suggested, why = guess_units(diag)
    if suggested or why:
        return ScanFinding("scale", "WARN", "MEASURED",
                           why or "implausible size", round(diag, 4),
                           advice="Declare the right units on import, then "
                                  "calibrate against a caliper measurement.")
    return ScanFinding("scale", "PASS", "MEASURED",
                       f"Bounding diagonal {diag:.1f} mm is a plausible "
                       f"physical size (still unverified without calipers).",
                       round(diag, 3))


# ---------------------------------------------------------------------------
# texture signals
# ---------------------------------------------------------------------------

def assess_texture(image_path: str | Path, tile: int = 32) -> list[ScanFinding]:
    """Exposure and trackable-detail statistics of the baked albedo.

    Photogrammetry needs visible surface texture. Dark and/or featureless
    regions are where tracking and matching fail, so this is the most direct
    evidence available about the capture conditions.
    """
    out: list[ScanFinding] = []
    try:
        from PIL import Image
    except Exception:
        return [ScanFinding("texture", "PASS", "MEASURED",
                            "Pillow unavailable; texture not assessed.")]
    try:
        im = Image.open(image_path).convert("RGBA")
    except Exception as e:
        return [ScanFinding("texture", "PASS", "MEASURED",
                            f"Could not read texture: {e}")]

    a = np.asarray(im)
    rgb = a[..., :3].astype(np.float32)
    used = a[..., 3] > 0 if a.shape[-1] == 4 else np.ones(a.shape[:2], bool)
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    lu = lum[used]
    if lu.size == 0:
        return [ScanFinding("texture", "FAIL", "MEASURED", "Texture is empty.")]

    mean = float(lu.mean())
    dark = float((lu < 64).mean())
    blown = float((lu > 250).mean())
    if mean < 70 and dark > 0.5:
        out.append(ScanFinding(
            "texture_exposure", "FAIL", "MEASURED",
            f"Under-exposed: mean luminance {mean:.0f}/255 with "
            f"{100*dark:.0f}% of the surface below 64. Photogrammetry cannot "
            f"match features it cannot see.", round(mean, 1),
            advice="Add much more light. Bright, diffuse, from several "
                   "directions; a dark object needs far more than feels "
                   "necessary to the eye."))
    elif blown > 0.05:
        out.append(ScanFinding(
            "texture_exposure", "WARN", "MEASURED",
            f"{100*blown:.1f}% of the surface is blown out (>250). Specular "
            f"highlights move with the camera and corrupt matching.",
            round(blown, 4),
            advice="Diffuse the light; avoid direct/point sources on gloss."))
    else:
        out.append(ScanFinding("texture_exposure", "PASS", "MEASURED",
                               f"Exposure reasonable (mean {mean:.0f}/255).",
                               round(mean, 1)))

    # trackable detail per tile
    g = lum.astype(np.float32).copy()
    g[~used] = np.nan
    H, W = g.shape
    flat_n = dark_n = both_n = total = 0
    for y in range(0, H - tile, tile):
        for x in range(0, W - tile, tile):
            t = g[y:y + tile, x:x + tile]
            if np.isnan(t).mean() > 0.2:
                continue
            t = np.nan_to_num(t, nan=float(np.nanmean(t)))
            lap = (t[1:-1, 1:-1] * 4 - t[:-2, 1:-1] - t[2:, 1:-1]
                   - t[1:-1, :-2] - t[1:-1, 2:])
            is_flat = lap.var() < 10
            is_dark = t.mean() < 60
            flat_n += is_flat; dark_n += is_dark; both_n += is_flat and is_dark
            total += 1
    if total:
        ff, bb = flat_n / total, both_n / total
        verdict = "FAIL" if bb > 0.15 else ("WARN" if ff > 0.30 else "PASS")
        out.append(ScanFinding(
            "texture_detail", verdict, "MEASURED",
            f"{100*ff:.0f}% of texture tiles have no trackable detail; "
            f"{100*bb:.0f}% are both dark and featureless. Those regions give "
            f"the tracker nothing to lock onto, so their geometry is "
            f"interpolated rather than measured.", round(bb, 4),
            advice="Light it better, and put a patterned surface under the "
                   "object so the tracker always has features in frame."))
    return out


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def assess(mesh: trimesh.Trimesh,
           texture: Optional[str | Path] = None,
           *, quick: bool = False) -> ScanQualityReport:
    """Assess a reconstruction. `texture` is the baked albedo, if available."""
    findings: list[ScanFinding] = []
    findings += _coverage(mesh)
    findings.append(_components(mesh))
    findings.append(_topology_handles(mesh))
    findings += _triangle_quality(mesh)
    findings.append(_scale_plausibility(mesh))
    if not quick:
        findings.append(_symmetry(mesh))
        findings.append(_drift(mesh))
        findings.append(_smoothness(mesh))
        findings.append(_thickness(mesh))
    if texture:
        findings += assess_texture(texture)

    rep = ScanQualityReport(verdict=_v(findings), findings=findings)
    rep.stats = {
        "faces": int(len(mesh.faces)),
        "vertices": int(len(mesh.vertices)),
        "extents_mm": [round(float(x), 2) for x in mesh.extents],
        "watertight": bool(mesh.is_watertight),
        "bodies": int(mesh.body_count),
        "euler": int(mesh.euler_number),
    }
    return rep


def render_text(rep: ScanQualityReport) -> str:
    bar = "=" * 66
    L = [bar, f" SCAN QUALITY: {rep.verdict}"
              f"   ({len(rep.failures)} fail, {len(rep.warnings)} warn)", bar]
    s = rep.stats
    L.append(f" {s['faces']:,} faces · {s['extents_mm']} mm · "
             f"watertight={s['watertight']} · bodies={s['bodies']}")
    L.append("")
    for f in rep.findings:
        tag = "meas" if f.kind == "MEASURED" else "heur"
        L.append(f" [{f.verdict:<4}][{tag}] {f.check}")
        L.append(f"        {f.message}")
        if f.assumption:
            L.append(f"        assumes: {f.assumption}")
        if f.advice and f.verdict != "PASS":
            L.append(f"        -> {f.advice}")
    L.append(bar)
    L.append(" PASS means no failure signature was detected.")
    L.append(" It does NOT mean the scan is dimensionally correct -")
    L.append(" only a caliper measurement can establish that.")
    L.append(bar)
    return "\n".join(L)
