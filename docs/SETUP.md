# Setup

## Requirements

- Fedora 44 (developed and tested here), Python 3.12, `uv`
- NVIDIA GPU optional for the MVP — **all deterministic geometry runs on CPU**
- Ollama running locally for the natural-language planner (optional: the rule
  planner covers the common instructions without any model)

## Install

```bash
cd ~/AI/meshforge
./scripts/setup.sh
./mf doctor
./mf serve
```

`setup.sh` creates `.venv` with **Python 3.12** and installs the stack. Nothing
is installed globally, and no system package is touched.

### Why Python 3.12

The system Python here is 3.14.7. Several geometry packages (Open3D in
particular) have no 3.14 wheels, and building them from source is exactly the
kind of thing that breaks a working machine. `uv` already had 3.12.14 cached,
so the venv costs nothing extra.

## Isolation from Nova — what was actually verified

MeshForge:

- lives entirely in `~/AI/meshforge` with its own `.venv`
- **never imports** anything from `~/AI/companion` or `~/AI/local-ai`
- does not set `LD_LIBRARY_PATH` and does not load CUDA itself
  (no torch — Open3D's CPU Poisson path is used)
- talks to Ollama as an ordinary HTTP client on `127.0.0.1:11434`, the same way
  any other program would. It pulls no models and unloads none.
- writes only to `~/AI/meshforge` and the workspace (default `~/MeshForge`)

The one **shared resource** is the GPU, via Ollama: if MeshForge asks Ollama for
`qwen3.5:4b` while Nova is using a different model, Ollama may swap models in
VRAM. This is why the default planner is the 3.4 GB model rather than the 18 GB
one — both fit alongside Nova's stack in 32 GB. If you want zero interaction,
set `"provider": "none"` in the planner config and use rules-only mode.

To remove MeshForge completely: `rm -rf ~/AI/meshforge ~/MeshForge`.

## Configuration

`configs/default.json` is the shipped config. **Do not edit it** — create
`configs/local.json` with only the keys you want to override; it is deep-merged
over the default and is gitignored.

```json
{
  "planner": { "model": "qwen3:30b-a3b-instruct-2507-q4_K_M" },
  "geometry": { "min_wall_mm": 1.2, "bed_mm": 220.0 },
  "workspace": "~/Projects/3d"
}
```

Environment overrides: `MESHFORGE_WORKSPACE`, `MESHFORGE_PLANNER_MODEL`,
`MESHFORGE_VISION_MODEL`, `MESHFORGE_PORT`.

### Privacy

`privacy.allow_external_apis` is `false`. While false, `Config.external_allowed`
refuses any provider URL that is not localhost, so a misconfiguration cannot
send your scans off the machine. Set it to `true` only if you deliberately want
a remote endpoint.

## Optional extras

```bash
# advanced mesh filters (remeshing, decimation)
uv pip install --python .venv/bin/python pymeshlab

# parametric CAD path (see docs/TODO.md)
uv pip install --python .venv/bin/python cadquery

# slicer validation (Fedora)
sudo dnf install prusa-slicer
```

None of these are required. `./mf doctor` shows what is present.
