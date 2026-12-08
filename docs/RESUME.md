# Resume here

Last session: 20 Sep 2026. Everything below is on disk; nothing is in flight.

## Update 21 Sep (session 12) — TRELLIS.2 verdict

Ran at 512 / 1024-cascade / 1024-direct on the real front photo: **FAIL
+25–26%**, thickness +40%, not watertight. **Hunyuan3D-2.1 stays HIGH;
model search closed.** Overnight OS crash (SSD) lost nothing — verified.
Still pending: the JBL **side photo** for the 3-view Hunyuan test.

## Update 20 Sep (session 11) — TRELLIS.2

All five CUDA extensions **built for sm_120** in `~/AI/trellis2` (rootless
toolchain via micromamba). **Blocked** on `facebook/dinov3-vitl16` being
`gated=manual` — Ab must request access on HF, then `huggingface-cli login`.
Shape-only weights (~7.7 GB) downloading; `run_shape_only.py` ready.
An OOM during the build (MAX_JOBS=8 + resident worker) is fixed: MAX_JOBS=3,
RAM watchdog, worker exits on idle.

## Update 20 Sep (session 10) — quality ladder

Hunyuan3D-2.1 (3.3 B, 8 GB) installed as preset `high`: on the real front
photo, **+5.7%** vs 2mv's +23.7% (1 view) / +10.2% (2 views). Larger wins.
TRELLIS.2 (4 B, 24 GB, MIT, single-image, 6 CUDA extensions, no Blackwell
statement) documented as MAX candidate — **awaiting go/no-go**. Still waiting
on the side photo for the 3-view test.

## Update 20 Sep (session 9) — REAL PHOTOS

Two hand-held phone photos of Ab's actual Clip 5 → recognisable, watertight,
genus-1, printable mesh in 23 s. Width within 2%, **thickness +14%** (photos
not face-on; a real side photo is the next step). Fast/turbo preset is
**unreliable on photos** (+36%) — quality preset for photographs. Caliper
measurements still needed. Details: PROGRESS session 9.

## Update 20 Sep (session 8)

**GENERATION WORKS.** Hunyuan3D 2MV runs on the 5090 in its own venv;
`./mf generate` and the UI panel produce a mesh in **6 s** (fast preset, warm
worker) to 21 s (quality) at 6 GB VRAM; `./mf release` frees it. 2
reference renders of the Clip 5 → proportions within 2.5% of JBL's spec.
Full pipeline executed: generate → repair → calibrate → AI edit → STL/3MF.
VRAM contention with Nova measured and handled. 232 tests. See PROGRESS
session 8 and MODELS.md §3 (including the Tencent licence terms).

## One-line status

MeshForge works. The **reconstruction input** is the open problem: two KIRI
captures of the same JBL Clip 5 disagree with each other and with JBL's
published proportions. The COLMAP A/B is built and validated but **blocked
waiting on photographs**.

## THE NEXT ACTION (blocked on you)

Take **one set of ordinary Camera-app photos you keep** of the JBL Clip 5:

- 40–80 photos, **zoom locked at 1x**, exposure + focus locked (tap & hold)
- 70–80% overlap, three orbital heights, background in frame and static
- same good lighting as capture 2 (that part worked)

Then:

```bash
cd ~/AI/meshforge
export MESHFORGE_WORKSPACE=~/AI/meshforge/projects
./mf photoset jbl-clip-5-photogrammetry-test ~/Downloads/<photo-folder>/
./mf colmap   jbl-clip-5-photogrammetry-test
```

…and upload **the same folder** to **KIRI Photo Scan** (not LiDAR / Object
Capture), export it, and drop it in `projects/jbl-clip-5-photogrammetry-test/kiri/`.

Dense reconstruction runs **only if a CUDA-enabled COLMAP is available** —
never faked on CPU. The pipeline reports it `UNAVAILABLE` otherwise.

Then the comparison is:

```bash
./mf import    jbl-clip-5-photogrammetry-test kiri/<export>.obj --units m
./mf reference jbl-clip-5-photogrammetry-test
./mf compare   jbl-clip-5-test jbl-clip-5-photogrammetry-test
```

Also still outstanding: **three caliper measurements** of the speaker *body*
(not the carabiner) — depth, long in-plane axis, other in-plane axis. Three,
not one, so uniform scale error can be told apart from distortion. Nothing gets
rescaled until those exist.

## Where things stand

| | |
|---|---|
| App | works: import → view → select → prompt → edit → undo → validate → export |
| Tests | **200 passing** (`./mf test`, ~25 s) |
| Launch | `MESHFORGE_WORKSPACE=~/AI/meshforge/projects ./mf serve` → :8765 |
| Planner | `qwen3.5:4b` via Ollama, `think:false` |
| Isolation | own venv, no torch, no CUDA loaded, Nova untouched |

### Projects

- `jbl-clip-5-test` — **frozen bad-scan fixture**. Dark, drifted. Do not edit.
- `jbl-clip-5-good-capture` — capture 2. Better lighting, still distorted.
- `jbl-clip-5-photogrammetry-test` — scaffolded, empty, waiting for photos.

Both source ZIPs in `~/Downloads` are untouched and hash-pinned in
`tests/fixtures/bad_scan_baseline.json`.

## What we established (do not re-litigate)

1. **Lighting was a real problem and is fixed.** dark+featureless 20.4% → 1.4%.
2. **The reconstruction is still wrong.** Two scans of one rigid object differ
   by 3.76 mm mean / 16.12 mm max after scale-free ICP; 55% of the surface is
   >3 mm apart. Self-alignment floor is 0.0000 mm.
3. **Both fail JBL's published proportions**, in opposite directions on the
   middle axis (+33.2% / −18.8%). *(An earlier claim of a shared ~15.6%
   shortest-axis error was a normalisation artefact and is retracted; under
   the independent per-axis method they are −10.7% / −30.1%. See PROGRESS
   session 7.)*
4. **KIRI's export discards everything needed to audit it** — no poses, no
   depth, no intrinsics, no source photos. Fixed 25 000-face decimation.
5. **Mesh health ≠ reconstruction fidelity.** Both scans are watertight and
   manifold. That is why `scan_quality` exists alongside `checks`.

## Known limitation to remember

**Dense MVS is unavailable.** COLMAP's `patch_match_stereo` is CUDA-only, the
PyPI `pycolmap` wheel is CPU-only (`has_cuda is False`), and `colmap` is not in
Fedora 44's repos. Sparse SfM works on CPU. Getting dense means building COLMAP
from source against CUDA on sm_120 — not attempted, and not obviously worth it
before we see whether sparse even solves these photos.

## Deliberately not done

Hunyuan3D / TRELLIS (generative — they don't measure a real object), COLMAP
from source, 2D→3D selection correspondence, the CAD/parametric path,
mesh decimation, binary mesh transport (8.7 MB JSON per 25k-face mesh).
See `docs/TODO.md`.

## Full history

`docs/PROGRESS.md` — every session, decision, bug and measurement.
