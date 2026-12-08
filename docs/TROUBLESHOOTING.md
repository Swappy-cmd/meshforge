# Troubleshooting

Always start with:

```bash
./mf doctor
```

---

### The UI loads but the viewport is empty

The project has no geometry yet. Import a mesh, or reconstruct a scan.
The Explanation panel says which.

### "Backend unreachable"

The server is not running, or something else holds the port.

```bash
ss -lptn 'sport = :8765'
./mf serve --port 8899          # or pick another port
```

### "Planner model unavailable"

Ollama is not running, or the configured model is not pulled.

```bash
ollama list
ollama serve
```

**This is not fatal.** Switch the dropdown to *Rules only* — the deterministic
planner handles percentages, distances, directions, units, clearance, wall
thickness, remove, smooth, fillet, mirror and calibration without any model.

### The plan says `rules` when I asked for the model

That pill is deliberate: the model either was unavailable or returned something
that failed schema validation, and MeshForge fell back. The reason is in the
plan's `warnings`, shown in the Explanation panel. It will never present a
rules result as a model result.

### The model returns nonsense JSON / plan rejected

Check which model is configured. **`gpt-oss:20b` does not honour Ollama's
structured-output `format` field** and will fail every time. Use `qwen3.5:4b`
or `qwen3:30b-a3b-instruct-2507-q4_K_M`.

### First model call takes 90 seconds

Cold load. `qwen3:30b-a3b` is 18.6 GB and takes ~87 s to load, then ~0.1 s per
call. `qwen3.5:4b` loads in under a second. If Nova is using the GPU, Ollama
may be swapping models in and out of VRAM — check `nvidia-smi`.

### "selection references N face indices outside this mesh"

The selection was made on a different revision than the one being edited
(usually after an undo, or an edit that changed the face count). Re-select on
the current geometry. This is a guard, not a bug — applying it would have
corrupted the mesh.

### An imported STL reports "not watertight" when I know it is closed

This was a real bug and is fixed. STL stores every triangle with its own copy
of each vertex, so an unmerged STL shares no edges and reads as open.
`geometry/io.load_mesh` now merges vertices on import (the sample plate goes
444 → 64 vertices). If you still see it, the mesh genuinely has holes — run
`repair the mesh` and re-validate.

### Scaling a vent also made the part thicker

Fixed, and guarded. A uniform scale on an opening in a thin wall scales the
thickness too. MeshForge detects a thin selection and pins the thin axis to 1.0,
and **says so in the warnings**. If you actually wanted uniform scaling, select
a region that is not thin, or use `uniform_scale`.

### Export refused

Validation found errors. Either fix them (`repair the mesh`), tick *repair
before export*, or tick *export despite errors* if you know better.

### Reconstruction produces a blobby lump

Poisson over-smooths sparse or noisy clouds. Try:

- a denser capture (see docs/IMPORT_CAPTURE.md — slower orbits, more overlap)
- a higher `depth` (9–10; costs memory, sharper result)
- if the cloud has no normals and the object is thin, Poisson struggles by
  design — a photogrammetry mesh import may be better

### Dimensions are wrong after reconstruction

Expected. ARKit exports **metres** — make sure the units dropdown says `m`.
Then calibrate against a caliper measurement. A reconstructed mesh is never
assumed to have true scale.

### Two axes calibrate correctly but the third is off

Your scan is non-uniformly distorted; a single uniform scale cannot fix it.
Rescan with slower motion and more overlap. Do not compensate by stretching one
axis — you will bake a distortion into everything downstream.

### Did MeshForge break Nova?

It cannot touch Nova's files or environment. It has its own `.venv`, imports
nothing from `~/AI/companion`, and loads no CUDA. The only shared resource is
Ollama's GPU memory. To decouple entirely, set `"provider": "none"` under
`planner` in `configs/local.json` and use rules-only mode.

### Tests fail after I changed something

```bash
./mf test                    # 132 tests, ~1.5 s
./mf test -- -k integration  # just the end-to-end run
```

The integration tests force `prefer: "rules"`, so they pass with no model
running. If only model-dependent behaviour broke, the deterministic suite still
tells you the geometry layer is sound.
