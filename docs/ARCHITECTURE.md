# Architecture

## Layers

```
frontend/           three.js viewport, selection, prompt box   (no build step)
   │ HTTP/JSON
backend/            FastAPI, 24 routes, local-only by default
   │
models/             ModelProvider abstraction + planner orchestration
   │                  └─ produces an EditPlan (validated), never geometry
geometry/           schema · selection · ops · engine · io
   │                  └─ the ONLY code that moves a vertex
validation/         checks.py      mesh health (is it sliceable?)
                    scan_quality.py reconstruction fidelity (is it real?)
exports/            validation-gated export pipeline
app/                project format, revision history, CLI
reconstruction/     pluggable capture→mesh backends
```

Dependencies point **downward only**. `geometry/` never imports `models/`;
the geometry engine cannot be influenced by a model except through a validated
`EditPlan`.

## The trust boundary

This is the whole point of the project, so it is worth being precise:

```
        UNTRUSTED                      │            TRUSTED
  ──────────────────────────────────── │ ────────────────────────────────
  natural language                     │
  local model output (JSON)            │
                  │                    │
                  ▼                    │
        geometry/schema.py  ═══════════╪══>  EditPlan (typed, range-checked)
        pydantic validation            │           │
        - operation must be 1 of 12    │           ▼
        - required params present      │    geometry/ops.py
        - scale within 0.001..1000     │    plain numpy/trimesh code
        - no unknown fields (forbid)   │           │
        - selection ops need a         │           ▼
          selection                    │    validation/checks.py
                                       │           │
                                       │           ▼
                                       │    app/project.py commit
```

A model that returns `{"operation": "delete_everything"}` or `{"scale": 1e9}`
produces a validation error, one retry showing the model its mistake, then a
fall back to the deterministic rule planner. It never reaches geometry.

## Why an EditPlan and not generated code

Generated Python/OpenSCAD would be more expressive and strictly more dangerous:
it would have to be executed to know what it does. A fixed operation vocabulary
means the plan can be **shown to the user before it runs**, diffed, stored in
the revision record, and replayed. That is what makes accept/reject and a
meaningful edit history possible.

## The three model roles

| role | default | why |
|---|---|---|
| planner | `qwen3.5:4b` via Ollama | 3.4 GB, ~0.2 s warm; coexists with Nova's VRAM |
| vision | `qwen3.5:9b` via Ollama | already pulled; used by the image panel |
| reconstruction | Open3D Poisson | deterministic, no weights, no CUDA build |

Swappable via `configs/local.json`. `models/registry.py` is the only place
that knows which concrete provider exists.

## Planner fallback chain

```
1. local model, constrained by a JSON schema (Ollama `format`)
2. validate against geometry/schema.py
3. one repair round-trip, showing the model its own error
4. deterministic rule planner (models/rule_planner.py)
```

The result carries `plan.planner`, surfaced in the UI as a coloured pill.
A rules-only result is **never** displayed as a model result — that is the
"do not fake AI functionality" rule, enforced in the UI.

## The geometry-aware guard

Models reliably get one thing wrong: scaling an opening in a thin wall by a
uniform factor, which silently also scales the wall thickness.
`models/planner._guard_inplane` measures the selection, and if it is thin
(min extent < 34 % of max) pins the thin axis to 1.0 — and **appends a warning
saying it did so**. Corrections are always visible.

Measured on the sample plate: uniform 1.2 gives +44 % area and 3.0 → 3.6 mm
thickness; the guarded plan gives exactly +20 % area and 3.0 mm preserved.

## Selection

`SelectionContext` (geometry/selection.py) is the single object passed to both
the planner and the engine.

- **Today**: `face_indices`, filled by viewport raycasting. Viewport face *i*
  maps directly to `mesh.faces[i]` because the viewer payload is non-indexed.
- **Designed for later**: `source_image`, `image_mask_rle`, `camera`
  (`CameraParams`). A segmentation/correspondence model fills these and
  resolves them to `face_indices`; no caller changes.

Selections are validated against the current mesh — a selection made on a
different revision is rejected with an explanatory error rather than silently
corrupting geometry.

## Revisions

Append-only. `undo`/`redo` move a `head` pointer; `restore` commits the old
geometry as a *new* revision. Nothing is ever destroyed.

Canonical storage is `.npz` (float64 vertices + int64 faces) because STL
discards topology — every triangle gets its own vertices, which would break
face-index selections across revisions. Each revision also gets a sibling
`.json` recording the prompt, plan, metrics, notes and validation result.

## VRAM lifecycle (`reconstruction/vram.py`)

Nova fills the card. Before a generation, `make_room()` checks free VRAM and,
if short, asks Ollama to release the **smallest** resident model
(`keep_alive: 0`) — never Nova's configuration, just the same transient
unload Nova does on idle. After generation `restore()` warms it back. Every
eviction is recorded in the revision notes. Measured: 27.2 GB resident →
OOM without it; with it, one 4.2 GB eviction suffices.

## Generation runs out-of-process, warm when possible

`mv_server.py` in the photo-to-mesh venv holds the model between requests
(auto-started by the backend, idle-unload 600 s, `POST /unload`). The backend
tries it first and falls back to the one-shot `gen_mv.py` subprocess.

## Generation runs out-of-process

MeshForge's venv has no torch by design. `Hunyuan3D2MVBackend` shells out to
`~/AI/photo-to-mesh/.venv/bin/python routeC_feedforward/gen_mv.py`, which
writes `mesh.ply` and an instrumented `record.json` (load/generate time,
VRAM, RAM, parameter count, params, inputs). The backend reads both back.
A crash in the model process cannot take MeshForge down.

## Reconstruction, generation and CAD are different problems

| | input | output scale | backend |
|---|---|---|---|
| reconstruction | real captured object | approximate, calibrate it | Poisson (works now) |
| generative | 1–4 views | none — normalised units | **Hunyuan3D 2MV (working)**; TRELLIS.2 declared, not installed |
| CAD | measurements + features | exact | not built yet (docs/TODO.md) |

Each backend declares `scale_trustworthy`. Nothing in MeshForge ever assumes a
reconstructed or generated mesh has real-world dimensions.
