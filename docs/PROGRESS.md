# Progress log

## Session 1 — 19 Sep 2026 (autonomous build)

Built MeshForge from nothing to a working MVP. Everything in the brief's
*Definition of Done* works and is covered by tests.

### Machine as found

```
Fedora Linux 44, kernel 7.2.5-200.fc44
i7-1255U (12 threads), 62.5 GB RAM, 2228 GB free
RTX 5090 32607 MB, driver 615.71.09, CUDA driver 13.4, compute cap 12.0 (sm_120)
Python 3.14.7 (system), Node 22.23, uv present
Ollama: 8 models incl. qwen3.5:4b, qwen3.5:9b, qwen3:30b-a3b, gpt-oss:20b
No geometry tooling installed at all. No openscad/freecad/blender/colmap/slicer.
```

### Decisions taken, and why

| decision | reason |
|---|---|
| **Python 3.12 venv via uv** | system Python is 3.14; Open3D and others have no 3.14 wheels. 3.12.14 was already cached, so free. |
| **FastAPI + vanilla JS, no build step** | no npm toolchain to rot. `./mf serve` is the whole thing. |
| **three.js vendored locally (2.3 MB)** | a CDN would break the "fully local" requirement. `npm pack` once, committed. |
| **trimesh + manifold3d as the core** | manifold booleans verified working; trimesh has STL/3MF/OBJ/PLY/GLB exporters. |
| **Open3D for point clouds** | real Poisson reconstruction, CPU, no CUDA build, no weights. |
| **No PyTorch at all** | nothing in the MVP needs it, and installing torch is how you break a working CUDA machine. |
| **`qwen3.5:4b` as default planner** | benchmarked: 0.2 s warm vs 87 s cold load for the 30B; 3.4 GB coexists with Nova in 32 GB VRAM. |
| **`think: false`** | 69 s → 0.2 s on the same prompt, no accuracy loss on this task. |
| **Revisions stored as `.npz`** | STL discards topology (every triangle gets its own vertices), which would break face-index selections across revisions. float64 exact. |
| **Rule planner is first-class, not a stub** | the app must work with no model running, and it is the fallback when a model fails validation. Labelled `rules` in the UI so it is never mistaken for AI. |
| **Generative backends ship disabled** | see the sm_120 analysis in MODELS.md. Real interfaces, honest `available: False`, documented install route. |

### Built

- **Trust boundary** — `geometry/schema.py`: 12 operations, typed params,
  range-checked, `extra="forbid"`, selection-requirement enforcement.
- **12 deterministic operations** — scale/move/delete/smooth/offset/fillet/
  mirror on a selection; thicken/uniform-scale/set-dimension/center/repair on
  the whole model.
- **Planner** — Ollama structured output → schema validation → one repair
  round-trip → rule fallback, with the source always surfaced.
- **Project format** — human-readable directories, append-only revisions,
  undo/redo/restore, measurements, selections.
- **Validation** — 11 checks including a ray-cast wall-thickness estimate.
- **Export** — STL/3MF/OBJ/PLY/GLB, gated on validation.
- **Reconstruction** — Open3D Poisson, verified end-to-end.
- **Frontend** — orbit/pan/zoom, wireframe, brush + rect selection, two-point
  measurement → calibration, ghost before/after preview, revision list,
  validation panel, explainability panel, drag & drop.
- **CLI** — `serve doctor new list import info edit validate export test`.
- **101 tests**, 1.7 s, no model required.

### Bugs found and fixed during the build

1. **STL import reported every mesh as non-watertight.** `process=False` left
   STL's duplicated vertices unmerged, so no edges were shared. Every import
   would have failed validation. Fixed by merging vertices on load (444 → 64
   on the sample plate); face count and order are preserved, which
   face-index selections depend on.
2. **`"move" in "remove"`** — "Remove this boss" was parsed as a move. Fixed
   with word-boundary matching and by ordering delete before move.
3. **"make it 2 inches wide"** didn't parse — the calibration regex assumed the
   number followed the axis word. Added the reversed form. (2 in → 50.8 mm.)
4. **Scaling a vent also thickened the plate** (3.0 → 3.6 mm, +44 % area
   instead of +20 %). Two causes: the JSON schema declared `scale` as a scalar
   so the model *could not* express a per-axis scale; and nothing checked. Added
   `scale_xyz` to the schema, plus `_guard_inplane`, which measures the
   selection and pins the thin axis — and appends a visible warning. Now gives
   exactly +20.0 % with thickness preserved, on both the model and rules paths.
5. **Diagnostics showed `CUDA ?`** — this driver prints `CUDA UMD Version:`,
   not `CUDA Version:`. Now reports driver 13.4 and compute cap 12.0.
6. **`pkill -f` killed its own shell** (exit 144) — the known trap. Now stop the
   server by port via `ss`.
7. **GLB import would have crashed the UI.** `GLTFLoader.js` imports
   `SkeletonUtils.js`, which was not vendored — the module graph would have
   failed to load in the browser. Found by auditing every relative import in
   the vendored addons; now checked as part of the final verification.
8. **The model sometimes emitted the same operation twice.** Two identical
   `scale_region` ops would have applied 1.2 twice — a 1.44× scale, silently.
   Intermittent, so the first runs missed it. `_dedupe` now collapses exact
   duplicates and says so; genuinely different ops of the same type (move left,
   then up) are preserved. Verified stable over 5 consecutive runs.
9. **Models volunteer parameters an operation ignores** (`axis`, `target_mm` on
   a `scale_region`). Harmless to execute, but they appeared in the plan the
   user is asked to approve, implying an effect they do not have. `RELEVANT`
   now filters them, and the UI renders the engine's own executed parameters
   rather than the raw schema object — so the plan on screen is exactly what
   ran.

### Final verification (clean workspace)

All four import formats produce identical geometry (148 faces, 64 vertices),
confirming the vertex-merge fix holds across STL/OBJ/PLY/GLB. The README
walkthrough was executed verbatim against a wiped `~/MeshForge`.

### Verified end-to-end

```
import sample_plate.stl   148 faces, 120×80×3 mm, watertight
select vent (8 faces)  →  plan  →  scale_region [1.2, 1.2, 1.0]
                                   area +20.0%, thickness preserved
apply v002  →  move USB-C 0.5 mm left  →  v003
undo → v002 → undo → v001 → redo → v002
validate: PRINTABLE, 0 errors, 0 warnings
export: demo2_v003.stl 7484 B, demo2_v003.3mf 2316 B
```

Poisson reconstruction on a synthetic 60k-point ARKit-style capture of a
300×220×20 mm object returned 301.79 × 221.65 × 21.66 mm — +0.6 % / +0.75 % /
**+8.3 %**. That thin-axis error is the concrete argument for mandatory caliper
calibration, and it is now documented in IMPORT_CAPTURE.md.

### Not done

- 2D image selection → 3D correspondence (fields carried, nothing resolves them)
- Generative image-to-3D (evaluated, documented, disabled)
- CAD/parametric path (designed in TODO.md, not built)
- COLMAP photogrammetry (needs sudo, you weren't present)
- Background job queue; reconstruction blocks the request
- Nothing was integrated into Nova, per the brief

### Nova safety

Not one file outside `~/AI/meshforge` and `~/MeshForge` was created or
modified. No global package installed, no CUDA/PyTorch touched, nothing
imported from `~/AI/companion` or `~/AI/local-ai`. Ollama is used as an
ordinary HTTP client; no model was pulled, loaded or unloaded on its behalf.


---

## Session 2 — 19 Sep 2026 — first REAL scan integration test

Input: JBL Clip 5, captured on an iPhone 13 Pro with **KIRI Engine**, exported
as `~/Downloads/3DModel.zip` (23.2 MB, sha256 `8835b2ef…`). The original ZIP
was never modified; everything works from copies in the project's `source/`.

### What was in the archive

```
Models/OBJ/3DModel.obj        2.3 MB   12496 v · 14954 vt · 25000 f · single group
Models/OBJ/3DModel.mtl        350 B    PBR: map_Kd, map_ao, map_tangentSpaceNormal
Models/OBJ/3DModel/*.png      13.3 MB  albedo 8.5 MB, normal 4.3 MB, AO 0.46 MB
Models/USDZ/3DModel.usdz      8.8 MB   usdc + the same three textures
```

One mesh, no point cloud, no multiple scans. USD stage declares `upAxis = Y`
and `defaultPrim = ObjectCap`. `metersPerUnit` is present but its **value**
lives in the compressed crate section and was not readable without adding
`usd-core`; units were established from coordinate magnitude instead
(0.125 → 125 mm ⇒ metres) and flagged for caliper confirmation.

### Three real bugs the synthetic fixtures never hit

1. **Textured scans imported shattered.** `merge_vertices()` preserves UV and
   normal seams, so this watertight capture imported as **182 disconnected,
   non-watertight shells** — and would have for any Polycam / KIRI / Object
   Capture export. `load_mesh` now welds with `merge_tex=True, merge_norm=True`:
   **1 body, watertight, 0 open edges, 0 non-manifold**, face order preserved.
   MeshForge edits and exports geometry (STL/3MF carry no UVs), so the welded
   seams cost nothing we use.

2. **Metre-scale files imported as a 0.2 mm object.** Import assumed mm with no
   way to say otherwise, so validation produced nonsense ("fits a 256 mm bed
   (0.1 × 0.0 × 0.1)", "min wall 0.00 mm"). Added an explicit `units`
   parameter (CLI `--units`, API form field) **and** `guess_units`, which warns
   when the declared unit yields an implausible size and names the likely one —
   without ever rescaling silently. Candidates are ranked by proximity to a
   typical object size, not first-match, after `2.0 mm` was initially
   mis-suggested as metres because 2 m sat exactly on the range boundary.

3. **No rotate operation existed.** The scan is Y-up (ground plane at y = 0);
   MeshForge and print beds are Z-up. Added `rotate_model` (axis + degrees,
   about the model's own centre) — the vocabulary is now **13 operations**.

### A planner failure the real data exposed

Asked to "scale this selected feature by 10%", `qwen3.5:4b` returned:

```json
{"operation": "scale_region", "target_mm": 47.45, "plane": "xy",
 "note": "Scale x and y by 1.10, keep z at 1.0"}
```

Correct reasoning, wrong fields — and the schema rejected it, so it fell back
to rules. Echoing a pydantic traceback on the retry did not recover it.
`_repair_hint` now hands back the exact JSON template for the operation the
model already chose, and the system prompt lists each operation's parameter
names with "a value written only in `note` is ignored".

Measured on this prompt against the real scan: **0/1 → 6/6** valid model plans.

### Verified on the real scan

```
import (units=m)   25000 faces, 12496 verts, welded 14954→12496
                   124.88 × 44.60 × 146.08 mm, watertight, 1 body
validation         PRINTABLE — 0 errors, 0 warnings, min wall 4.57 mm
rotate  Y-up→Z-up  v002, ground now at z-min, 44.6 mm tall on the bed
brush selection    753 faces on the carabiner strap (25 mm radius) — clean
AI edit +10%       v003, scale=[1.1, 1.1, 1.0] (in-plane guard fired)
containment        398 vertices moved, ALL inside the selection, 0 outside
                   topology unchanged, still watertight, 309.91→310.09 cm³
```

An **offscreen renderer** was added (`./mf render`, matplotlib, ~1.9 s) so a
headless session can actually look at geometry, with `--faces` to highlight a
selection. That is how the selection above was verified.

### A judgement error worth recording

I called the Y-up→Z-up rotation "wrong" because the render looked flat, undid
it, then checked the data and found the rotation was correct — the speaker was
lying on its back when scanned, so flat on the bed is faithful. Renders show
orientation relative to the *viewer*; only `bounds` tells you where the ground
plane went. Check the numbers before trusting the picture.

### Still open

- **Scale is unconfirmed.** No absolute metadata; caliper values needed. See
  `projects/jbl-clip-5-test/measurements/CALIBRATION_TODO.md`. Three
  measurements are requested, not one, so non-uniform distortion can be ruled
  out — the depth axis looks plausible while the in-plane axes do not obviously
  match the published body proportions.
- `rotate_model` rotates about the bbox centre, so the model is no longer
  seated on z = 0. A "drop to bed" operation is the obvious next small fix.
- 25 000 faces is fine; a 200 k-face scan would make ray-cast validation and
  the browser struggle. Decimation is still unbuilt.

Test suite: **132 tests**, all passing. No generative model was installed —
the scan exposed no problem that needed one.


---

## Session 3 — 19 Sep 2026 — bad-scan diagnostic

Ab reported that the JBL Clip 5 capture was visibly warped during scanning
(described as going "almost heart"-shaped) and asked for it to be treated as a
failure case, not as evidence the pipeline works.

### Correction to session 2

I called that scan "a very good scan". That was wrong, and the way it was wrong
matters: I read a clean `validation/checks.py` report — watertight, manifold,
no degenerate faces, consistent normals — as evidence of a good *reconstruction*.
It is not. A Poisson solver emits a closed manifold surface regardless of how
wrong the geometry is, so those checks were never capable of detecting warping.
MeshForge had no check that could have caught this.

### Diagnosis (source file, MeshForge code bypassed)

| signal | value | kind |
|---|---|---|
| texture mean luminance | 54/255, 67% below 64, 0% blown out | measured |
| featureless texture tiles | 38%; dark **and** featureless 20% | measured |
| centroid-path bend | mean 5.3 mm, max 8.8 mm (4.4% of diagonal); control capsule 0.000 mm | heuristic |
| mirror deviation | mean 2.3 mm, p95 5.8 mm (1.2%) | heuristic |
| genus | 3 — three tunnels where the object has one carabiner | heuristic |
| triangle aspect > 10 | 0.03% | measured |
| face count | exactly 25 000 — a decimation target | measured |

Cross-sections showed the mid-section solidity at 0.838 and the section
centroids tracing a curve, not a line.

**Importer vs source:** the distortion is entirely in the source export. It
reproduces when the OBJ is loaded with raw `trimesh` and no MeshForge code. The
session-2 UV-seam bug was real but orthogonal — it changed reported topology
(182 shells vs 1), never vertex positions.

### Added: `validation/scan_quality.py`

A stage before the geometry/AI pipeline, answering a different question from
`validation/checks.py`:

    capture -> SCAN QUALITY -> reconstruction -> calibration -> editing

12 checks returning PASS/WARN/FAIL, each tagged **MEASURED** or **HEURISTIC**,
and every non-passing heuristic must state its assumption (enforced by a test).
Exposed as `./mf scanqc`, `GET /api/projects/{name}/scan-quality`, plus
`scripts/diagnose_scan.py` for a symmetry-deviation heatmap render.

On the JBL scan: **FAIL — 4 fail, 1 warn**.

### Four implementation faults the tests exposed

1. **Symmetry diluted localised defects.** A 12 mm bulge moved the mean by
   0.2 mm. Now triggers on mean *or* a high percentile, and says which.
2. **Symmetry cannot see smooth global bends** — the best-fit plane follows the
   curve. That is why `tracking_drift` is a separate check; both are kept and
   the gap is pinned by a test.
3. **Drift had to be separated from rotation.** A tilted object has a straight
   centroid path; measuring residual from a best-fit *line* (not an axis)
   distinguishes them. Verified: perfect capsule 0.000 mm.
4. **Candidate mirror planes come from PCA**, so a distortion big enough to
   re-orient the PCA frame can hide in a new plane. Documented and tested
   rather than papered over.

Several test fixtures were wrong before the code was: a bump centred on a
principal plane *is* symmetric, and twisting a capsule about its axis of
revolution does nothing. Each was corrected to test what the check actually
claims.

### Verdict on this scan

Unusable for dimensions or for any CAD/AI operation. Usable as a fixture: it is
now our reference bad scan, and the next capture will be compared against it.

Test suite: **154 tests**. No model installed; none was needed.


---

## Session 4 — 19 Sep 2026 — A/B harness for the controlled recapture

No new scan yet; this session prepared the experiment.

### The bad scan is now a frozen fixture

`tests/fixtures/bad_scan_baseline.json` pins all 16 measured signals of the
19 Sep capture, with the source ZIP's sha256. The scan is immutable, so if any
number moves, a *metric implementation* changed — that is the point.
`tests/test_scan_regression.py` enforces it and skips cleanly on a machine
without the 23 MB scan.

Two guards worth naming:

* `test_reference_scan_still_fails` — this capture must never start passing,
  and must keep failing on `texture_exposure`, `texture_detail` and
  `tracking_drift` specifically.
* `test_importer_does_not_alter_vertex_positions` — keeps the
  "importer damaged it" vs "source is bad" distinction verifiable rather than
  asserted. MeshForge may weld seams and apply a uniform unit scale; it may not
  move a vertex relative to its neighbours.

### Added: `./mf compare A B`

`scripts/compare_scans.py` reuses the *same* functions `scan_quality` uses, so
the table and the verdict cannot disagree. 16 signals, each with a polarity, so
the Change column says better/worse rather than leaving it to be eyeballed.
Verified by comparing the bad scan against itself: every row reads `~same`.

One bug found by its own test: booleans hit the `lower_better is None`
early-return, so `watertight` rendered a blank Change cell instead of
`fixed` / `BROKE`.

### `IMPORT_CAPTURE.md`

Added a controlled-recapture checklist for the Clip 5: what to hold constant
(object, app, export, capture path) versus what to change (lighting, exposure,
speed), plus concrete phone/object placement guidance — object at 40–60% of
frame height, 30–50 cm away, 1–2 m of static textured background, room corner
if possible. That balance is the actual tension: too little background and the
tracker has no reference, too much and it gets reconstructed into the model.

Target for the next capture: median luminance **110–130** (was 50).

Test suite: **177 tests**. Nothing installed; Nova untouched.


---

## Session 5 — 19 Sep 2026 — capture 2, and the conclusion that KIRI is the bottleneck

Second JBL Clip 5 capture (`3DModel (2).zip`, sha256 `33d0286d…`, 27.8 MB),
same object, same app, substantially better lighting.

### The capture fix worked. The geometry did not.

| signal | capture 1 | capture 2 | change |
|---|---:|---:|---:|
| median luminance | 50.1 | 89.4 | **+78%** |
| surface below lum 64 | 67.3% | 27.9% | **−59%** |
| featureless texture tiles | 38.2% | 24.5% | −36% |
| **dark AND featureless** | 20.4% | **1.4%** | **−93%** |
| genus (tunnels) | 3 | **1** | correct now |
| centroid drift (full) | 4.44% | 4.81% | +8% worse |
| centroid drift (**body only**) | 9.29% | **6.35%** | −32% better |
| mirror deviation (mean) | 2.34 mm | 2.20 mm | −6% |
| scan-quality verdict | FAIL (4 fail) | **FAIL (1 fail)** | texture checks now PASS |

Both texture checks flipped FAIL → PASS. The lighting problem is solved. Drift
remains a FAIL.

### The decisive measurement: reconstruction is not repeatable

The two scans are of one rigid object, so they must be identical up to a rigid
transform and scale. Aligned by ICP **with uniform scale free**:

```
residual  mean 3.76 mm   median 3.28   p95 8.45   max 16.12
          1.91% of the 197 mm diagonal
          55.2% of the surface >3 mm apart, 6.6% >8 mm
control   scan aligned to itself: 0.0000 mm (method floor)
```

Axis ratios disagree by **39%** on the middle axis and 22% on the thin axis:

```
capture 1   146.1 x 124.9 x 44.6 mm   ratios 1.00 : 0.855 : 0.305
capture 2   170.7 x  88.9 x 40.8 mm   ratios 1.00 : 0.521 : 0.239
```

A rigid object cannot change. **Both cannot be right, and the disagreement is
far too large to be capture technique.**

### Distortion type, measured

| mode | capture 2 | evidence |
|---|---|---|
| wrong proportions | **YES** | 39% ratio disagreement between captures |
| global bending | **YES** | body-only centroid drift 6.35% (carabiner excluded) |
| local surface warping | **widespread** | 55% of surface >3 mm between captures |
| carabiner failure | **fixed** | genus 3 → 1 |
| object/background fusion | no | 1 connected body, no stray geometry |
| missing surfaces | no | 0 open edges |
| duplicated surfaces | no | 0 duplicate faces, 0 non-manifold edges |

Body-only drift is *higher* than whole-object drift (6.35% vs 4.81%), which
rules out the carabiner appendage as the cause — the speaker body itself bends.

### Capture-variable attribution

* **Exposure/lighting** — was a real problem, now **fixed** (−93% on the metric
  that matters). Not the remaining cause.
* **Tracking** — improved (genus 3 → 1, body drift −32%), still contributing.
* **Object/material** — contributing. Smooth, near-textureless rubber housing;
  24.5% of the surface still has no trackable detail *even when well lit*.
  That is the object, not the lighting.
* **Reconstruction algorithm** — **the dominant remaining factor.** A solver
  given adequate imagery of a rigid object should converge to the same geometry
  twice. This one differs by 3.76 mm mean / 16 mm max.

### What the export throws away

Checked directly: the ZIP contains a baked mesh and baked textures only.
**Zero camera poses, zero depth maps, zero source photographs, no intrinsics**
(`Camera` appears 0 times in the usdc; the PNG exif carries no capture data).
Face count is exactly 25 000 in both exports — a fixed decimation target.

So the KIRI output cannot be re-solved, re-meshed at higher density, or audited.
We are handed a finished opinion with no working.

### Conclusion

**KIRI's reconstruction is the current limiting factor**, with the object's
material as a strong secondary factor. Continuing to vary capture conditions
has hit diminishing returns: we fixed the measurable capture problem almost
completely and the geometry error barely moved.

### Recommended next experiment (minimum cost, real comparison)

Take **one set of ordinary iPhone photos** we keep, then reconstruct it twice:

1. upload that exact set to **KIRI Photo Scan** (photogrammetry, not LiDAR)
2. run the same set through **COLMAP locally**

`pycolmap==4.2.0` resolves as a **pip wheel into MeshForge's venv** — no sudo,
no system package, not an AI model, ~nothing to destabilise. That is the whole
cost of getting a second, auditable opinion with real camera poses.

This is the only way to separate "KIRI is wrong" from "this object is
unreconstructable by photogrammetry": same input, two solvers.

Deliberately **not** installed: Hunyuan3D, TRELLIS. They generate plausible
objects; they do not measure this one.

No MeshForge code was changed this session beyond adding the capture-2 project.
Test suite: **177 tests**, all passing.


---

## Session 6 — 20 Sep 2026 — reference diagnostic + COLMAP pipeline

### Ground truth arrived

Ab supplied JBL's published dimensions, **86.3 x 134.5 x 46.0 mm**. Added
`validation/reference.py` (`./mf reference`), which compares a scan's
proportions to a spec. It compares RATIOS, which are scale-invariant, so the
result does not depend on our unverified absolute scale. It never modifies
geometry.

Both KIRI captures FAIL:

| | longest | middle | shortest | worst |
|---|---:|---:|---:|---:|
| reference | 134.5 | 86.3 | 46.0 | |
| capture 1, best-fit scaled | 126.9 | 108.5 | 38.8 | **+25.7%** middle |
| capture 2, best-fit scaled | 162.5 | 84.7 | 38.8 | **+20.8%** longest |
| capture 1 ratio error | 0 | **+33.2%** | -10.7% | |
| capture 2 ratio error | 0 | **-18.8%** | **-30.2%** | |

They fail in *opposite directions* on the middle axis, which rules out a shared
systematic cause there.

**RETRACTED (session 7):** this entry originally went on to claim that "the
shortest axis is under-reconstructed by -15.7% and -15.6%" in both captures
and called it the strongest evidence for a solver problem. That figure came
from the best-fit (geometric-mean) method, whose three errors sum to zero in
log space - the shortest-axis value is fixed by the other two. The products of
the other two errors happened to be 1.187 and 1.185, so the thirds matched.
Under the independent per-axis method the shortest-axis errors are **-10.7%
and -30.1%** - they do not agree. The "consistent depth collapse" was an
artefact of the normalisation, not a finding. See session 7.

Caveats recorded in the module: the spec is unverified against Ab's actual
unit, its measurement convention is unstated, and a pivoting carabiner changes
the bounding box.

### COLMAP pipeline

`pycolmap==4.2.0` installed into MeshForge's venv - a pip wheel, no sudo, no
system package. Also `pillow-heif` so iPhone HEIC can be read.

**Dense MVS is UNAVAILABLE and is reported as such.** COLMAP's
`patch_match_stereo` is CUDA-only, the PyPI wheel is built without CUDA
(`has_cuda is False`), and `colmap` is not packaged for Fedora 44 ("No matches
found"). Getting dense needs COLMAP built from source against CUDA - on sm_120,
which is its own risk. Sparse SfM runs fine on CPU.

`reconstruction/colmap_backend.py` implements extraction -> matching -> sparse
-> [dense] -> meshing, with every stage reporting OK / FAILED / UNAVAILABLE,
timing and metrics. `mesh_from_points` refuses to mesh a sparse cloud rather
than producing a plausible-looking surface from 200 points.

`reconstruction/photoset.py` imports photos with originals copied
byte-for-byte, sha256 recorded, EXIF read (camera, lens, focal length, ISO,
exposure, timestamps, orientation) and HEIC converted to a JPEG working copy.
The summary flags mixed resolutions, varying focal length, too few photos and
missing EXIF.

### Pipeline validated against ground truth

Two fixture bugs had to be fixed first, and the second was the real lesson:

1. pycolmap 4.x moved the API - camera model into `ImageReaderOptions`,
   image size and GPU into `FeatureExtractionOptions`, device its own argument.
2. **matplotlib's mplot3d is not a pinhole camera.** Its quasi-orthographic
   projection fits no COLMAP camera model, so triangulation failed however many
   features were present - 2/36 images registered. Rewriting `synth_views.py`
   to project through an explicit pinhole model with known intrinsics fixed it
   outright.

Result on 36 synthetic views of a known 86.3 x 134.5 x 46.0 box:

```
feature extraction   36 images, 2092 features/image
matching             381 pairs
sparse               36/36 registered (100%), 3903 points
                     mean reprojection error 0.624 px
proportions          middle ratio error  +1.25%   (KIRI: +33.2% / -18.8%)
                     thin   ratio error +12.97%   (KIRI: -10.7% / -30.2%)
```

The thin-axis figure reflects sparse-cloud undersampling, and this is an ideal
synthetic case - perfect texture, exact pinhole, no noise. It validates the
**pipeline**, not that COLMAP will beat KIRI on a dark speaker. That comparison
needs the real photographs.

### Ready and waiting

`projects/jbl-clip-5-photogrammetry-test/` created with
`source/photos kiri colmap meshes comparisons metadata`. New commands:
`./mf photoset`, `./mf colmap`, `./mf reference`.

**Blocked on input:** the experiment needs one set of ordinary iPhone
photographs that we keep. No photos were present in `~/Downloads`.

Test suite: **194 tests**. Both previous scans untouched. Nova untouched. No
generative model installed.


---

## Session 7 — 20 Sep 2026 — correcting a reporting error

Ab noticed the session-6 report gave two different shortest-axis figures:
"~-15.7% in both captures" and, in the same table, -10.7% / -30.2%.

### Trace

Both numbers are computed correctly. They come from two methods that answer
different questions, and I conflated them:

| | formula | shortest-axis, c1 / c2 |
|---|---|---:|
| **A** `ratio_error_pct` | normalise to the longest axis: `(s_i/s_0)/(r_i/r_0) - 1` | **-10.7% / -30.1%** |
| **B** `axis_error_pct` | best-fit uniform scale `k = exp(mean(log r - log s))`, then `s_i*k/r_i - 1` | -15.8% / -15.6% |

Method B's three errors are constrained: `sum(log(1+e_i)) = 0` by
construction (verified numerically: 1e-16). So `e_shortest =
1/((1+e_longest)(1+e_middle)) - 1` - it is **determined by the other two**.
The two captures' products `(1+e_0)(1+e_1)` are 1.187 and 1.185, so their
thirds coincide. That coincidence lives in the *other* two axes.

**Not a calculation bug. A reporting error:** a normalisation-dependent
coincidence was presented as an independent physical finding, and then
over-weighted as "the strongest single argument". Retracted in session 6's
entry above.

### What still stands without it

The conclusion that the solver is the limiting factor does not rest on that
claim. It rests on: 3.76 mm mean / 16.12 mm max disagreement between two
captures of a rigid object after scale-free ICP; 39% ratio disagreement
between them; both failing the reference in *opposite* directions on the
middle axis; and the texture metrics having been fixed with no corresponding
improvement in drift.

### Fixes

* `validation/reference.py`: both formulas documented at the top, with the
  sum-to-zero constraint and the JBL example. Output now prints both columns
  labelled `B: best-fit` and `A: to-longest` with the constraint stated inline.
  Result notes say which method supports a per-axis claim.
* Six regression tests: the constraint holds; the third figure is determined
  by the other two; a synthetic pair engineered to agree under B disagrees
  under A; the report labels both methods; the two real scans disagree on the
  shortest axis under A.

Underlying scans untouched. Test suite: **200 tests**.

### Standing instructions for the next experiment (from Ab)

same original photos -> KIRI Photo Scan -> local COLMAP sparse -> compare
camera / feature / reprojection quality -> dense **only** via a CUDA route.
No CPU-faked dense. No Hunyuan3D / TRELLIS. Originals and EXIF preserved.
COLMAP pipeline left as-is until the photo set arrives.


---

## Session 8 — 20 Sep 2026 — GENERATION works: Hunyuan3D 2MV on the 5090

Autonomous session (Ab asleep). Priority queue from the brief, worked in order.

### Priority queue

| # | task | status |
|---|---|---|
| 1 | reliable Hunyuan 2MV generation | **DONE** — 2/3/4-view all run |
| 2 | MeshForge integration | **DONE** — backend, `POST /generate`, `./mf generate`, UI panel |
| 3 | 2-view vs 4-view benchmark | **DONE** + 3-view control |
| 4 | metric calibration | **DONE** — and a real bug fixed |
| 5 | mesh cleanup after generation | **DONE** — `remove_fragments` op, repair verified |
| 6 | revision/history | works as-is; generation is a revision with warnings in its notes |
| 7 | VRAM lifecycle | **DONE** — measured OOM with Nova's stack, built + verified eviction/restore |
| 8 | before/after | existing ghost overlay applies |
| 9 | image-selection architecture | not started (later phase per brief) |
| 10 | COLMAP photo A/B | queued, blocked on photos |
| opt | larger / quantized variants | investigated — see below |

### Setup (what actually happened)

* `~/AI/photo-to-mesh` cloned; venv built **by hand**, not with `setup.sh core`
  (which pulls VGGT + SAM3 that shape-only does not need): `uv venv --python
  3.11`, torch cu128, `uv pip install -e .`, Hunyuan reqs filtered as their
  script does, **no texture build**.
* **Blackwell verified before anything else**: `torch 2.11.0+cu128` lists
  `sm_120`, capability (12,0), an fp16 kernel ran. No CUDA extension compiled.
* Weights: `tencent/Hunyuan3D-2mv/hunyuan3d-dit-v2-mv`, **only the 2mv
  checkpoint** (the 8 GB single-image model is not needed for this). Ended at
  a single 4.6 GB safetensors after removing a redundant `.ckpt` twice — the
  HF pre-download was wasted because `hy3dshape` uses its own cache dir.
* Two rootless fixes for rembg (patchelf exec-stack; onnxruntime 1.30 for
  NumPy 2). No sudo used anywhere. Ab's password, shared in chat, was not used
  or stored.

### The first generation

Input: front + back **reference renders** of the Clip 5 (no photographs of
Ab's unit exist on this machine — provenance recorded in the project).

```
load 147 s (cold, incl. download) / 17 s warm     generate 35.6 s
VRAM peak 6.0 GB      561 872 faces, 1 body, watertight, genus 1
./mf reference        PASS  worst axis +2.5%   (A: mid -1.0%, thin -4.2%)
./mf validate         PRINTABLE
scanqc                symmetry PASS, drift PASS  (no warping)
```

JBL logo, the −/▷/+ buttons, grille texture and a single clean carabiner are
all present in the render. Two KIRI *scans* of the real object were off by
20–33%; a generative guess from two renders is within 2.5%.

### 2-view vs 3-view vs 4-view

| views | ref | worst | A: mid / thin | watertight | note |
|---|---|---:|---:|---|---|
| 2 (front+back) | PASS | +2.5% | −1.0 / −4.2 | yes | best mesh health |
| 3 (+ real side) | **PASS** | **+1.6%** | −1.9 / +1.1 | no (2 NM edges, repairable) | **best proportions** |
| 4 (+ mirrored side) | WARN | +9.2% | −2.6 / +12.5 | no | seam band; thin axis wrong |

Only one true profile render existed; "right" was its mirror. The 4-view
regression was **the fabricated view, not the view count** — a real third view
improved proportions. Side-view inputs produce a couple of non-manifold edges
that `repair_mesh` removes (verified: watertight, genus 1 after).

### Pipeline end-to-end, executed

renders → `./mf generate` → v005 → repair → calibrate (longest axis → 134.5
mm, reference-based, **not caliper-verified**) → **83.9 × 134.5 × 47.1 mm** vs
official 86.3 × 134.5 × 46.0 → select carabiner (48 104 faces) → "make this
0.5 mm thicker" → `offset_region` +0.5 → remove fragments → validate PRINTABLE
0/0 → **STL + 3MF exported**.

### Bugs found by running it for real

1. **"length" calibrated the wrong axis.** Rule planner mapped it to `x`;
   the generated mesh's longest axis was `y` → 134.5 × 215.7 × 75.5 mm.
   Added `axis: longest|shortest`, resolved at runtime. Meshes arrive in
   arbitrary orientations; "length" must mean the longest dimension.
2. **"0.5 mm thicker"** (number before the word) did not parse; the edit
   silently did nothing. Now `offset_region ±N` on a selection.
3. **48 k face indices exceeded the shell argument limit.** `--faces-file`.
4. **"remove fragments" was parsed as delete_region** (needs a selection).
   Rule ordering fixed; four phrasings tested.
5. Generative output sheds marching-cubes crumbs (72-, 8-, 1-face bodies).
   New `remove_fragments` op (14 ops now); generation defaults to keeping
   the largest body.
6. Renderer random-subsampled dense meshes into speckle; now quadric
   decimation via Open3D (an old TODO item).

### VRAM — measured, then fixed

Nova's three Ollama models resident = 27.2 GB → generation **OOMs** (31.6 GB
peak). `reconstruction/vram.py`: evict smallest resident model via
`keep_alive: 0`, generate, warm it back. Live test: evicted qwen3.5:4b only,
generated at 6.0 GB, restored; nothing reconfigured. Recorded in revision
notes. Test models loaded for the measurement were released afterwards.

### Larger / quantized variants — investigated, one adopted

**Correction:** an earlier draft of this entry said no 2mv variants existed.
Checking Hugging Face directly showed otherwise: `tencent/Hunyuan3D-2mv` ships
`-fast` and `-turbo` subfolders alongside the base DiT. Not larger (same
1.1 B parameters, same 4.9 GB) and not quantized — **distilled for fewer
steps**. Turbo adds `guidance_embed: true` (CFG folded into the model, so one
forward pass per step) and a consistency scheduler. No quantized 2mv exists,
and at 6 GB peak on a 32 GB card quantization would solve nothing we have.
`Hunyuan3D-Omni` and `-Part` are newer and different models; not installed.

Downloaded turbo (4.9 GB, safetensors only, straight into the loader's cache
dir). Same 2-view input, seed 0, every row through the same pipeline:

| config | generate | faces | ref worst | A: mid / thin | watertight |
|---|---:|---:|---:|---:|---|
| base, 50 steps, octree 384 | 21 s (35.6 cold) | 562 k | **+2.5%** | −1.0 / −4.2 | yes |
| base, 50 steps, octree 256 | 12.3 s | 249 k | **+2.5%** | −0.8 / −4.1 | no (2 NM) |
| turbo, 10 steps, octree 384 | 13.8 s | 567 k | +4.6% | +0.5 / −6.7 | no (8 NM) |
| turbo, 5 steps, octree 384 | 13.4 s | 566 k | +4.8% | +0.5 / −6.9 | no (2 NM) |
| **turbo, 5 steps, octree 256** | **4.6 s** | 251 k | +4.8% | +0.6 / −6.8 | yes |

Two findings that were not obvious beforehand:

1. **Surface extraction dominates wall time, not diffusion.** 50 → 5 steps
   saved ~8 s; octree 384 → 256 saved 9–23 s. 5 vs 10 turbo steps are
   within 0.3 s of each other.
2. **Octree resolution does not change proportions at all** (+2.5% either
   way); it only changes face count and surface detail. Turbo costs about
   2 points on the worst axis, consistently on the thin axis.

Watertightness of the raw marching-cubes output is inconsistent run to run
(a couple of non-manifold edges); `repair_mesh` fixes every case seen.

Exposed as presets — `quality` (base/50/384), `balanced` (base/50/256),
`fast` (turbo/5/256) — in the CLI (`--preset`), API (`preset=`) and UI. Base
remains the default. The `-fast` variant weights were not downloaded; turbo
already covers the speed end.

### Warm worker (`mv_server.py`) — model load eliminated

The fast preset was 4.6 s of generation behind 17-20 s of model load.
`routeC_feedforward/mv_server.py` keeps the pipeline resident in the
photo-to-mesh venv (localhost:8790) and MeshForge's backend uses it when up,
auto-starts it when not, and falls back to the one-shot subprocess if it
fails. Measured:

| path | fast preset wall |
|---|---:|
| subprocess (cold every time) | ~29 s |
| worker, first request | 22.8 s (16 s load) |
| **worker, warm** | **6.0 s** |

Of the 6 s, 4.2 s is generation; MeshForge's own import + validation on a
260 k-face mesh is most of the rest.

The worker holds ~5.2 GB while warm, so it must not squat on VRAM Nova
wants: it releases the model after an idle timeout (600 s, Nova's own
idle-unload is 1200 s), honours `POST /unload` (`./mf release`,
`POST /api/generate/release`), and exits when idle. The VRAM guard asks for
only 1.5 GB of headroom when the worker is already warm, 6.5 GB when cold.

One real bug: `pipe = None` did **not** free the GPU — 5.7 GB stayed resident
because something in the pipeline keeps the CUDA modules referenced. Moving
`model`/`vae`/`conditioner` to CPU before dropping frees it regardless:
5520 MiB → 498 MiB (CUDA context). Variant switching (turbo ↔ base) on a
live worker verified.

### Tests

**232 passing**, 1 gated (real generation runs with
`MESHFORGE_RUN_GENERATIVE=1`). New: generative labelling, no-prompt
declaration, VRAM guard (smallest-first, keeps evicting, reports when it
cannot help, restores), calibration axis, thicker/thinner parsing, fragment
removal, rule ordering.

### Launch

```
# generation (needs the photo-to-mesh venv + weights, both present)
MESHFORGE_WORKSPACE=~/AI/meshforge/projects ./mf serve      # Generate panel in the UI
./mf generate <project> --front f.jpg --back b.jpg [--left l.jpg --right r.jpg]
./mf reference <project>            # proportions vs JBL spec, scale-invariant
.venv/bin/python scripts/gen_benchmark.py projects/jbl-clip-5-generative
```


---

## Session 9 — 20 Sep 2026 — THE REAL TEST: two phone photos of Ab's actual speaker

Ab took two hand-held iPhone 13 Pro photos of the real Clip 5 (front: logo +
buttons; back: drain slots). Busy background — hand, leg, floor, chair. Good
light. No side view. Originals kept byte-for-byte with EXIF
(`projects/jbl-clip-5-real-photos/source/photos`, sha256 `9989e4d6…` /
`bbd93426…`).

### Preprocessing inspected before generating

`rembg` removed the hand and background cleanly, **but the carabiner hole was
filled with skin** — the palm behind the loop is enclosed by the silhouette.
A corrected mask (skin-tone cut restricted to the carabiner band, so the
orange logo outline survives) opened it. Both were run, same seed.

One bug on the way: `remove_bg(..., "none")` converted to RGB before RGBA and
would have stripped a supplied alpha. Fixed.

### Result — the question we have been chasing

| input | preset | ref | worst axis | A: mid / thin | watertight | genus |
|---|---|---|---:|---:|---|---:|
| **2 phone photos**, raw rembg | quality | **WARN** | +10.0% | −2.3 / **+14.0** | yes | 1 |
| **2 phone photos**, corrected mask | quality | **WARN** | +10.2% | −2.3 / +14.3 | yes | 1 |
| 2 phone photos, corrected mask | **fast** | **FAIL** | **+36.1%** | −0.9 / +58.1 | yes | 1 |
| 2 renders (for comparison) | quality | PASS | +2.5% | −1.0 / −4.2 | yes | 1 |
| 3 renders | quality | PASS | +1.6% | −1.9 / +1.1 | no | — |

Calibrated on the longest axis (JBL published 134.5 mm; not caliper-verified):
**134.5 × 84.3 × 52.6 mm** vs 134.5 × 86.3 × 46.0. Width within 2 mm;
**thickness +6.6 mm (+14%)**. PRINTABLE, 0 errors, STL + 3MF exported.

### What this says

* **Yes**: two ordinary phone photos of the real object produce a
  recognisable, topologically correct (one carabiner loop), watertight,
  printable Clip 5 in ~23 s at 6 GB VRAM. Logo, buttons and drain groove are
  present. Width is right to 2%.
* **But**: thickness is over by 14%. The render input was *under* by 4%, so
  this is not a fixed model bias — it is the photos. Hand-held shots are not
  face-on; the silhouette includes some of the side, and the model infers a
  thicker object from a wider silhouette. A true side photo (the 3-render
  result went from −4.2% to +1.1% on the thin axis) is the obvious fix and
  the next thing to try.
* **The corrected mask barely mattered for the bounding box** (+10.0 vs
  +10.2) — and the model inferred the loop correctly even from the
  skin-filled mask (genus 1 both). Preprocessing hygiene still matters for
  surface detail; it did not drive the dimensions.
* **The fast/turbo preset is not safe on real photos.** +4.8% on renders,
  **+36%** on photos, same masks, same seed. The distilled model is far more
  sensitive to imperfect input. Fast is for clean inputs; quality is the
  default for photographs, now stated in the UI and CLI help.

### Still not caliper-verified

Every millimetre figure above is against JBL's published spec. The three
caliper measurements of Ab's unit remain the only way to turn "+14%" into a
statement about the real object.

### Next

1. **Add one true side photo** and rerun (3-view). Prediction from the render
   experiment: thin-axis error drops substantially.
2. Caliper measurements → replace the published-spec calibration.
3. Then the first real edit on the real speaker.


---

## Session 10 — 20 Sep 2026 — the quality ladder, measured on the real photo

Ab's direction: 6 GB is a footprint, not a target; use the 5090. Step 1 (real
3-view test) is blocked on a side photo, so step 2 (model exploration) ran.

### The Hunyuan3D family, verified on Hugging Face

| repo | DiT size | input | multi-view | note |
|---|---:|---|---|---|
| 2mini | 3.8 GB | single | no | smaller |
| 2mv | 4.9 GB (1.1 B) | 1–4 named views | **yes** | the only multi-view checkpoint |
| **2.1** | **7.4 GB (3.3 B)** | single | no | larger shape DiT; photo-to-mesh supports it |
| Omni | 12.2 GB (3.3 B) | single + point-cloud/voxel/bbox/pose controls | no | 10 GB VRAM; control-signal conditioning |
| Part | 6.6 GB | — | — | part segmentation, different task |

No quantized Hunyuan checkpoints exist. **No larger multi-view Hunyuan
exists**: multi-view lives only in the 1.1 B model.

### Hunyuan3D-2.1 installed and benchmarked (the HIGH rung)

7.4 GB DiT + 0.66 GB VAE, downloaded straight into the loader's cache. Loads
via the same pipeline class with `use_safetensors=False` and the mmap patch
photo-to-mesh uses for the big checkpoint. Wired as engine `hy21` in
`gen_mv.py` / `mv_server.py`; single-image only, enforced.

**Like-for-like on the REAL front photo, same corrected mask, same seed:**

| model | params | views | ref | worst | A: mid / thin | VRAM peak | gen |
|---|---:|---:|---|---:|---:|---:|---:|
| 2mv | 1.1 B | 1 | **FAIL** | +23.7% | −1.1 / +36.8 | 6.0 GB | 19 s |
| 2mv | 1.1 B | 2 | WARN | +10.2% | −2.3 / +14.3 | 6.0 GB | 23 s |
| **2.1** | **3.3 B** | 1 | WARN | **+5.7%** | −7.1 / −8.9 | 8.2 GB | 29 s |

**The larger model from one photo beats the smaller model from two.** Ab's
hypothesis holds. The error profiles differ: 2.1 slightly *under*-sizes both
minor axes; 2mv *over*-sizes thickness badly from one view and moderately
from two. Render: visibly slimmer, closer to the real profile, clean loop and
logo. Raw output had 2 bodies / 6 non-manifold edges — the usual repairable
marching-cubes state.

Exposed as preset **`high`** (CLI/API/UI). Extra views are ignored and the
notes say so. VRAM guard asks for 9 GB for this variant.

### TRELLIS.2 — the MAX candidate, evaluated from its own README, not installed

| | |
|---|---|
| params / VRAM | 4 B; **"at least 24 GB"** — the only model here that uses the 5090 seriously |
| input | **single image** (the "up to 10 views" I had cited came from a third-party blog; the official README and model card say single image — correction) |
| pins | Python ≥ 3.8, **torch 2.6.0 + CUDA 12.4** |
| CUDA extensions to compile | **six**: flash-attn, nvdiffrast, nvdiffrec, cumesh, o-voxel, flexgemm |
| Blackwell | **no statement**; verified on A100/H100 only |
| output | GLB; O-Voxel explicitly supports open surfaces, non-manifold geometry, internal structure; no watertight guarantee |
| licence | **MIT — code AND weights.** No territory, no MAU clause. |

The licence is a real advantage over Hunyuan for a distributable product.
The install is a real risk: six extensions against sm_120 on pins that
predate Blackwell, in a fresh venv. Isolated, so it cannot hurt Nova — but it
is a dedicated multi-hour attempt with a real chance of failure, and the
payoff is single-image only. **Go/no-go left to Ab.**

### The ladder as it stands

| preset | model | VRAM | time | multi-view | measured on real photo |
|---|---|---:|---:|---|---:|
| fast | 2mv turbo | 5.5 GB | ~5 s | yes | +36% — renders only |
| balanced | 2mv | 6 GB | ~12 s | yes | — |
| quality | 2mv | 6 GB | ~21 s | **yes** | +10.2% (2 views) |
| **high** | **2.1** | 8.2 GB | ~29 s | no | **+5.7%** (1 view) |
| max (candidate) | TRELLIS.2 | 24+ GB | 3–60 s | no | not installed |

Nothing between 8 and 24 GB exists in this space to fill BALANCED/QUALITY at
12–20 GB; that gap is real, not a search failure.

### Standard benchmark asset set (Ab's request)

Started: `projects/jbl-clip-5-real-photos` (real photos) and
`projects/jbl-clip-5-generative` (reference renders). Still needed: a
mechanical object, a figurine, a hard object. Each new model runs on all four.

Tests: **232 passing**. Weights on disk: 17 GB in `~/.cache/hy3dgen`.


---

## Session 11 — 20 Sep 2026 — TRELLIS.2 attempt: built for Blackwell, blocked on a gated encoder

Ab said go. Rules: separate venv, no system changes, stop at the first
extension that fails for upstream-code reasons.

### Result in one line

**All five required CUDA extensions compiled for sm_120 and import.** The
model cannot run yet because its image encoder, `facebook/dinov3-vitl16`, is
`gated=manual` on Hugging Face and no token exists on this machine.

### What it took (all rootless, under `~/AI/trellis2`)

| step | finding |
|---|---|
| torch | 2.11.0+cu128 (deviation from upstream's cu124 pin: Blackwell requires cu128) |
| nvcc | **the pip `nvidia-cuda-nvcc-cu12` wheel ships only `ptxas`, no `nvcc`.** Real toolkit via **micromamba** from conda-forge into `./cuda` (1.5 GB + 1 GB of dev headers) |
| host compiler | system gcc is 16.2; torch's check requires < 14 for CUDA 12.8 → conda gcc 13.4 |
| headers | `cuda.h` needs `cuda-driver-dev`; torch's ATen headers need cusparse/cublas/cusolver/curand/cufft/nvtx dev packages; o-voxel needs Eigen |
| linking | `-lcuda` needs the driver stub `lib/stubs/`; the conda cross-linker ignores `LIBRARY_PATH`, so `LDFLAGS` |
| sanity | a raw sm_120 kernel compiled and ran on the 5090 before any extension was attempted |

| extension | status | build |
|---|---|---:|
| flex_gemm | **built** | 76 s |
| cumesh | **built** | 75 s |
| o_voxel (their core) | **built** | 64 s |
| nvdiffrast 0.4.0 | **built** | 75 s |
| nvdiffrec_render | **built** | 3 s |
| flash-attn | **skipped** — PyPI ships sdist only (30+ min, RAM-heavy); `ATTN_BACKEND=sdpa` is a supported backend and PyTorch's SDPA uses flash kernels on this GPU anyway | — |

### The OOM

Building nvdiffrast with `MAX_JOBS=8` — eight parallel `nvcc` processes on
heavy templates — plus the Hunyuan worker still resident at ~15 GB RSS
exceeded 64 GB. The kernel OOM killer took out the terminal scope: MeshForge's
server, the worker, and the build (`ptyxis-spawn … oom-kill`, 17:34). Ab's
own apps were untouched. All four extensions built before the kill survived.

Two fixes: `MAX_JOBS=3` (peak build RAM afterwards: 5 GB), and a watchdog
that aborts any build below 8 GB free. And the worker: dropping the model
leaves ~15 GB of unreturned heap in a lingering process, so it now **exits**
on idle or `/unload` and MeshForge respawns it on demand — the reload costs
the same 17 s either way.

### The blocker

`pipeline.json` conditions on `facebook/dinov3-vitl16-pretrain-lvd1689m`
(`gated=manual`, licence "other"). The 4 B weights were trained on DINOv3
features; DINOv2 is not a drop-in. I did not use an ungated mirror — that
would sidestep a licence Ab has to accept personally. `briaai/RMBG-2.0`
(`gated=auto`) is bypassed by supplying our own masks.

Ready and waiting: shape-only weights downloading (~7.7 GB of the 16.2 GB —
texture DiTs and enc/dec skipped), and `run_shape_only.py`, which drives the
public stage methods so the texture stage never runs. **Untested until the
encoder is reachable.**

### Also this session

Engine labels made explicit (`Hunyuan3D-2mv — multi-view`, `Hunyuan3D-2.1 —
SINGLE image`) in UI/API; a single-image engine now **refuses** extra views
with a message instead of dropping them.

Tests: **233 passing**.


---

## Session 12 — 21 Sep 2026 — TRELLIS.2 ran. Verdict: Hunyuan3D-2.1 stays HIGH.

Overnight: SSD disconnect, OS crash. On reboot: filesystem clean, 236 tests
pass, all 22 project manifests parse, no torn revisions, every weight file
full-size and readable, both venvs and all five TRELLIS extensions intact.
Nothing lost. (The previous boot's journal shows another session driving
`mf generate studio-*` from `~/AI/studio` before the crash — not this work.)

### Getting TRELLIS.2 to actually run (after DINOv3 access was granted)

| obstacle | fix |
|---|---|
| second gated repo, `briaai/RMBG-2.0`, constructed eagerly | stubbed; RGBA input takes the no-rembg path anyway |
| `DINOv3ViTModel has no attribute 'layer'` | transformers **5.17** installed; TRELLIS.2 targets 4.x → pinned 4.57 |
| my driver's argument order for the stage methods | read the real signatures; `ss_res` is 32/64 by mode; cascade returns a tuple |
| sparse transformer accepts only xformers/flash_attn, not sdpa | a real **xformers 0.0.35 wheel exists on the cu128 index** and its kernel runs on sm_120; no build |
| flat-slab garbage output, 1967 bodies | I had skipped `preprocess_image`, whose key step is RGB×alpha onto black — the model saw the hand and floor. Called the real preprocess (RGBA path, no rembg) |
| direct 1024 **OOM at 30.8 GB** | that was the wrong-input run densifying the background; with correct input it fits |
| `trimesh.split()` on 2.2 M faces / 992 bodies **OOM-killed at 58 GB** | real MeshForge bug: `remove_fragments` now uses component labels + a face mask, O(faces); test with 1001 bodies |
| raw decoded mesh is not TRELLIS's output | replicated the geometry half of `o_voxel.postprocess.to_glb` (fill holes → BVH → dual-contouring remesh → simplify → clean → unify) so it is judged on its intended output |

### Result — same real front photo, same mask, seed 0, TRELLIS's own post-process

| model | params | res | ref | worst | A: mid / thin | watertight | VRAM peak | gen |
|---|---:|---|---|---:|---:|---|---:|---:|
| Hunyuan3D-2.1 | 3.3 B | — | WARN | **+5.7%** | −7.1 / −8.9 | no (repairable) | 8.2 GB | 29 s |
| Hunyuan3D-2mv, 2 views | 1.1 B | — | WARN | +10.2% | −2.3 / +14.3 | yes | 6.0 GB | 23 s |
| Hunyuan3D-2mv, 1 view | 1.1 B | — | FAIL | +23.7% | −1.1 / +36.8 | no | 6.0 GB | 19 s |
| **TRELLIS.2** | 4 B | 512 | FAIL | +25.1% | −0.4 / **+39.6** | **no, 24 406 open edges** | 2.8 GB | 24 s |
| **TRELLIS.2** | 4 B | 1024 cascade | FAIL | +25.1% | −0.4 / +39.6 | no, 7 774 open edges | 5.5 GB | 33 s |
| **TRELLIS.2** | 4 B | 1024 direct | FAIL | +26.0% | +0.2 / +41.5 | no, 694 open edges | 6.9 GB | 21 s |

Load 57 s every time (no warm worker for it). RAM 20–22 GB.

### Reading it

* **TRELLIS.2 is not better on this input.** It over-inflates thickness by
  ~40% at every resolution — the same failure as the small 2mv from one view,
  worse than 2.1 by 20 points. Resolution changes surface detail, not
  proportions, exactly as octree did for Hunyuan.
* **It does not use the hardware for shape.** Shape-only peaks at 2.8–6.9 GB.
  The README's "24 GB" is the full pipeline with PBR texture at 1024–1536,
  which is not what we measure geometry with. The 28 GB I saw was the model
  densifying a hand and a floor.
* **It is not watertight by design**, and its own post-process leaves
  hundreds to tens of thousands of open edges. For printing that is the wrong
  representation, as flagged in session 1.
* Fairness caveats: single hand-held phone photo; TRELLIS's strengths
  (PBR materials, fine surface detail at 1536³) were not exercised; one
  object. On a clean render it might score differently — but the question was
  "better geometry from a real photo", and the answer is no.

### Decision

**Hunyuan3D-2.1 remains HIGH. TRELLIS.2 is not added as a preset.** The
environment stays at `~/AI/trellis2` (isolated, 15 GB weights + 1.2 GB
DINOv3, MIT + Meta licences) in case its texture stage matters later.
Model search is **closed**, per Ab's instruction; the ladder is decided by
measurement.

### Also fixed
* `remove_fragments` OOM on thousands of bodies (above).
* Worker/OOM hygiene from session 11 held up: build peak 5 GB, no kills.

Tests: **236 passing**.
