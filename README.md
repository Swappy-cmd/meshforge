# MeshForge

Local-AI-assisted 3D reconstruction, editing and 3D-print preparation.

![Photo of a real object → reconstructed, watertight, printable mesh](docs/photo-to-mesh.png)


Capture → reconstruct → understand → **edit by instruction** → validate → print.

Everything runs on this machine. Nothing is uploaded anywhere.

---

## The design principle

**The AI does not own the geometry. It operates the geometry.**

```
user selection + prompt
  → local model produces a STRUCTURED EDIT PLAN (validated against a fixed schema)
  → deterministic geometry engine executes it
  → validation
  → new revision
```

*not*

```
prompt → hallucinated replacement mesh
```

The model can only choose from 14 named operations with typed parameters.
Anything it invents is rejected before a single vertex moves. Your original
geometry, dimensions, topology and edit history survive every edit.

---

## Quick start

```bash
cd ~/AI/meshforge
./scripts/setup.sh      # once: builds the isolated venv
./mf doctor             # check GPU, models, geometry stack
./mf serve              # http://127.0.0.1:8765
```

## The worked example

The sample part (`tests/fixtures/sample_plate.stl`) is a 120 × 80 × 3 mm plate
with six vent slots and a USB-C cutout — a stand-in for a laptop bottom cover.

1. **Launch** `./mf serve`, open <http://127.0.0.1:8765>.
2. **New** → name it `laptop-cover`.
3. **Import mesh** → `tests/fixtures/sample_plate.stl`
   (or just drag it onto the viewport).
   The HUD shows `120.00 × 80.00 × 3.00` mm, 148 faces, watertight **yes**.
4. **Calibrate** — press `M` for Measure mode, click two points across the
   plate, type the real caliper distance, **Apply calibration**.
   *Skip this only if you know the mesh is already in true millimetres.*
5. **Select the vent** — press `B` for Brush, drag over one vent slot.
   Selection count appears in the HUD. Name it `vent` on the right.
6. **Instruct** — type `Make this vent opening 20% larger`, press **Plan edit**
   (or Ctrl+Enter).
7. **Read the plan.** The right panel shows the structured operation:
   ```json
   [{"operation":"scale_region","target":"selection",
     "parameters":{"scale":[1.2,1.2,1.0]}}]
   ```
   The blue ghost overlay in the viewport is the proposed result.
   The Explanation panel spells out what was selected, what was requested, what
   was planned, and what changed — including that the thickness axis was pinned
   to 1.0 so the plate did not get thicker.
8. **Accept** → committed as `v002`. **Reject** → nothing changes.
9. **Second edit** — select the USB-C cutout, `Move this 0.5 mm left`.
10. **Undo/redo** with Ctrl+Z / Ctrl+Shift+Z, or click any revision to restore it.
11. **Validate** — bottom-left panel. `PRINTABLE — 0 errors, 0 warnings`.
12. **Export** → `stl` or `3mf`, downloads from the same panel.

Every step is on disk in a plain directory you can open with anything else:

```
~/MeshForge/laptop-cover/
  metadata.json      manifest, revision graph, head pointer
  source/            exactly what you imported, untouched
  photos/            reference photographs
  mesh/              the originally imported mesh
  revisions/         v001.npz + v001.json (geometry + what happened and why)
  measurements/      caliper references
  exports/           STL / 3MF
```

---

## Same thing from the terminal

```bash
./mf new laptop-cover
./mf import laptop-cover tests/fixtures/sample_plate.stl
./mf edit laptop-cover "increase wall thickness to 1.5 mm" --dry-run
./mf validate laptop-cover
./mf export laptop-cover --format 3mf
./mf info laptop-cover        # revision history
```

---

## What works today

| | |
|---|---|
| Import | STL, OBJ, PLY, GLB, GLTF, OFF, 3MF (drag & drop), with explicit `--units` and an implausible-scale warning |
| Viewport | orbit/pan/zoom, camera reset, wireframe, shaded, grid, hide, before/after ghost |
| Selection | brush (variable radius), rectangle, all/invert/clear, shift to erase |
| Measurement | two-point pick → calibrate to mm/cm/in |
| Instructions | 14 deterministic operations, planned by a local model or by rules |
| Preview | ghost overlay + full validation *before* committing |
| History | every edit is a revision; undo, redo, restore, all append-only |
| **Generate** | `./mf generate --preset quality\|balanced\|fast` / UI panel — Hunyuan3D 2MV, 1–4 views, shape only. Warm worker: **6 s** (fast) to 21 s (quality), 6 GB VRAM. GENERATIVE. `./mf release` frees the VRAM. |
| Photo sets | `./mf photoset` — originals kept byte-for-byte, EXIF preserved, HEIC converted |
| COLMAP | `./mf colmap` — features → matching → sparse SfM (dense needs CUDA; reported honestly) |
| Reference check | `./mf reference` — proportions vs known dimensions, scale-invariant |
| Scan A/B | `./mf compare A B` — 16 signals side by side with better/worse polarity |
| Scan quality | `./mf scanqc` — 12 PASS/WARN/FAIL checks for *reconstruction fidelity*: tracking drift, symmetry, spurious topology, texture exposure and trackable detail. Each tagged MEASURED or HEURISTIC |
| Validation | watertight, non-manifold, open edges, duplicate/degenerate faces, normals, components, self-intersection, **sampled wall thickness**, bed size |
| Export | STL, 3MF, OBJ, PLY, GLB — blocked on validation errors unless forced |
| Reconstruction | point cloud (iPhone LiDAR) → Poisson mesh via Open3D |
| Diagnostics | `./mf doctor` — GPU, VRAM, CUDA, compute capability, models, tools |
| Headless render | `./mf render <project> [--faces ...]` — 6-view PNG contact sheet |
| Real scans | verified on an iPhone 13 Pro + KIRI Engine capture; UV seams welded so textured scans import watertight |

**232 tests**, including a full plan→apply→undo→redo→validate→export integration run:
```bash
./mf test
```

## Three modes, kept deliberately separate

| mode | question | backend | scale |
|---|---|---|---|
| **RECONSTRUCT** | what geometry do these observations support? | Poisson (LiDAR), COLMAP sparse | approximate → calibrate |
| **GENERATE** | what object plausibly explains these 1–4 views? | **Hunyuan3D 2MV** (shape only) | none → calibrate |
| **EDIT** | apply this instruction to this region | local planner + deterministic ops | preserved |

Generation *invents* the unseen sides. It is labelled GENERATIVE everywhere
it appears and its four warnings travel with the geometry into the revision
history. Measured on the JBL Clip 5: 2 reference renders → mesh within 2.5%
of JBL's published proportions in 21 s at 6 GB VRAM.

## Two different questions

`./mf validate` asks **is this mesh healthy enough to slice** — watertight,
manifold, no degenerate faces.

`./mf scanqc` asks **does this reconstruction resemble the real object** —
drift, symmetry, spurious tunnels, whether the capture had enough light and
texture to be trackable at all.

A photogrammetry solver always emits a closed manifold surface, however wrong
the geometry is. Our first real scan passed every validation check while being
visibly warped. **A clean validation report is not evidence of a good scan**,
and neither tool can confirm dimensions — only calipers do that.

## What is deliberately *not* done yet

- 2D image selection → 3D correspondence (the `SelectionContext` carries the
  fields; nothing resolves them yet)
- Generative image-to-3D (TRELLIS.2 / Hunyuan3D) — evaluated, documented,
  behind a flag. See [docs/MODELS.md](docs/MODELS.md) for why.
- Parametric CAD path (CadQuery) — see [docs/TODO.md](docs/TODO.md)

---

## Documentation

| | |
|---|---|
| [docs/RESUME.md](docs/RESUME.md) | **start here after a break** — status, next action, what's settled |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | how the layers fit together, and why |
| [docs/SETUP.md](docs/SETUP.md) | installation, isolation from Nova, configuration |
| [docs/MODELS.md](docs/MODELS.md) | model evaluation: sizes, VRAM, sm_120 compatibility |
| [docs/IMPORT_CAPTURE.md](docs/IMPORT_CAPTURE.md) | **iPhone 13 Pro capture procedure** |
| [docs/PRINT_WORKFLOW.md](docs/PRINT_WORKFLOW.md) | validation → repair → slicer |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | when something breaks |
| [docs/TODO.md](docs/TODO.md) | what comes next, in order |
| [docs/PROGRESS.md](docs/PROGRESS.md) | build log and decisions taken |

## Isolation

MeshForge has its own `.venv` (Python 3.12) and touches **nothing** belonging to
Nova, `~/AI/local-ai`, or the system CUDA/PyTorch install. It talks to Ollama
over HTTP like any other client. Uninstalling is `rm -rf ~/AI/meshforge`.
