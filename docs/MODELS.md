# Models

Evaluated 19 Sep 2026 on this machine. Re-check before installing: this field
moves fast and the numbers below have a short shelf life.

## Verified local hardware

```
GPU          NVIDIA GeForce RTX 5090, 32607 MB VRAM (OCuLink eGPU)
Driver       615.71.09, CUDA driver 13.4
Compute cap  12.0  -> Blackwell, sm_120
CPU/RAM      i7-1255U, 12 threads, 62.5 GB
Disk free    2228 GB
```

The eGPU link is irrelevant for these workloads: PCIe bandwidth only matters
while weights are loading, not during inference.

---

## 1. Planner (natural language → EditPlan)

Benchmarked here via Ollama with `think: false` and a JSON schema:

| model | size | cold | warm | structured output | verdict |
|---|---|---|---|---|---|
| **qwen3.5:4b** | 3.4 GB | 0.3 s | **0.2 s** | correct | **default** |
| qwen3:30b-a3b-instruct | 18.6 GB | 86.9 s | 0.1 s | correct | best quality, heavy |
| gpt-oss:20b | 13.8 GB | — | — | **fails** — returns non-JSON | do not use |

**Default: `qwen3.5:4b`.** It answered every test prompt correctly, is small
enough to coexist with Nova's models in 32 GB, and avoids the 87 s cold load of
the 30B. Switch to the 30B in `configs/local.json` if you hit prompts the 4B
misreads — warm latency is actually *lower*, you just pay the load once.

**Disable thinking.** With thinking on, the 4B took 69 s for a task it does in
0.2 s with `think: false`, at no measured accuracy gain. This is set by default.

**gpt-oss:20b is unusable here** — it does not honour Ollama's `format` field
and returns prose, which fails JSON parsing. Do not configure it as the planner.

## 2. Vision

`qwen3.5:9b` (6.6 GB), already pulled, capped at 8 k context. Currently wired
through `OllamaVision` and used by the image panel. It does **not** yet drive
selection — see the 2D→3D correspondence item in TODO.md.

---

## 3. Generative image-to-3D — Hunyuan3D 2MV, INSTALLED and working

Installed 20 Sep 2026. Everything measured on this machine.

### What it is, and is not

| | |
|---|---|
| kind | **GENERATIVE.** Given 1–4 views, produces the object that most plausibly explains them. Unseen surfaces are invented. |
| checkpoint | `tencent/Hunyuan3D-2mv`, subfolder `hunyuan3d-dit-v2-mv`, `model.fp16.safetensors` (4.6 GB) |
| architecture | 1.11 B-parameter flow-matching DiT + VAE, `DinoImageEncoderMV` with 4 view embeddings |
| views | 1–4 named: front / back / left / right |
| text prompt | **none.** The pipeline `__call__` takes images only. The `prompt` field in photo-to-mesh's GUI feeds SAM3 *masking*, not the generator. MeshForge exposes no prompt field for this backend and will not until a conditioning path exists. |
| scale | **not metric.** Output is a unit-normalised bounding box (~2 units). Calibrate before anything else. |
| texture stage | **not installed** (experimental; needs `custom_rasterizer` compiled for sm_120). Shape only. |

### Where it lives — isolation

```
~/AI/photo-to-mesh/            MIT-licensed wrapper (Hasasasaki/photo-to-mesh)
  .venv/                       uv, Python 3.11, torch 2.11.0+cu128
  routeC_feedforward/
    Hunyuan3D-2.1/             pinned 82920d6 (engine code; hy3dshape package)
    hy3dgen_compat.py          aliases the 2mv config's old package name
    gen_mv.py                  MeshForge's headless, instrumented generator
~/.cache/hy3dgen/tencent/Hunyuan3D-2mv/hunyuan3d-dit-v2-mv/   weights
```

MeshForge's venv has **no torch**; its `Hunyuan3D2MVBackend` shells out to
the photo-to-mesh venv and reads back `mesh.ply` + `record.json`. Nova's
environment is untouched.

**Not run:** `setup.sh core` (would pull VGGT + SAM3) and the texture build.
The venv was built by hand: `uv venv --python 3.11`, torch from the cu128
index, `uv pip install -e .`, then Hunyuan's requirements with
torch/numpy/bpy and the CN mirror pins filtered out — exactly what
`setup.sh routeC` does minus the texture stage.

### Blackwell / sm_120 — verified

```
torch 2.11.0+cu128     arch list includes sm_120
GPU RTX 5090           capability (12, 0)
fp16 matmul kernel     executes
Hunyuan3D-2mv          loads and generates
```

No CUDA extension was compiled. Nothing system-wide was touched.

### Two rootless fixes that were needed

1. **onnxruntime "cannot enable executable stack"** — Fedora refuses the
   `.so`'s exec-stack flag. Fixed inside the venv with
   `patchelf --clear-execstack` (patchelf from a pip wheel, no sudo).
2. **onnxruntime 1.16 vs NumPy 2** — `_ARRAY_API not found`. Upgraded to
   onnxruntime 1.30, re-applied the patchelf fix.

Both affect only `rembg` (background removal). The threshold masker in
`gen_mv.py` needs neither.

### Measured performance (RTX 5090, fp16, 50 steps, octree 384)

| | cold (includes 4.7 GB download) | warm |
|---|---:|---:|
| load | 147 s | **17–18 s** |
| generate, 2 views | 35.6 s | **21 s** |
| generate, 3 views | | 24.6 s |
| generate, 4 views | | 29.7 s |
| generate, 2 views, 25 steps | | 16.9 s |
| VRAM after load | 5.16 GB | |
| **VRAM peak during generation** | **6.0 GB** | |
| RAM peak (process) | ~15.8 GB | |
| output | ~560–590 k faces, ~280–297 k vertices, 1 body | |

The README's "~12 GB floor" is for shape+texture; shape-only peaks at 6 GB.

### VRAM coexistence with Nova — measured, and a lifecycle built

With Nova's three Ollama models resident (gpt-oss:20b 12 GB + qwen3.5:9b
6.6 GB + qwen3.5:4b 4.2 GB = **27.2 GB**), generation **dies with CUDA OOM**
at 31.6 GB system peak. Nova is sized to fill the card.

`reconstruction/vram.py` fixes this without touching Nova's configuration:
before generating it checks free VRAM and, if short, asks Ollama to release
the **smallest** resident model (`keep_alive: 0`) — the router 4b was enough —
generates, then warms it back. Verified live: evicted qwen3.5:4b, generated at
6.0 GB peak, restored it; all three models resident afterwards. The eviction
is recorded in the revision notes.

### Warm worker

`~/AI/photo-to-mesh/routeC_feedforward/mv_server.py` (auto-started by
MeshForge, port 8790) keeps the model loaded: warm generation is **6 s
wall** for the fast preset vs ~29 s cold. It drops the model after 600 s idle
and on `./mf release`. Check with `GET /api/generate/status`.

### The one big gotcha: the loader ignores the HF cache

`hy3dshape` downloads into `~/.cache/hy3dgen/`, not `~/.cache/huggingface/`.
A `huggingface-cli download` pre-fetch is therefore **wasted** — the first run
downloaded the 4.7 GB again, and the naive `--include "hunyuan3d-dit-v2-mv/*"`
also pulled a redundant `.ckpt`. Cleaned up to a single 4.6 GB safetensors.
Do not pre-download with the HF CLI; just run once.

### Hunyuan3D-2.1 (`high` preset) — the larger single-image model

3.3 B DiT, 7.4 GB fp16 ckpt + 0.66 GB VAE, **8.2 GB VRAM peak**, ~29 s.
Single image only — extra views are ignored and the revision notes say so.
On the real front photo it scored **+5.7%** worst axis where 2mv scored
+23.7% from the same photo and +10.2% from two. Same Tencent licence.

### TRELLIS.2-4B — installed, benchmarked, **not adopted**

Built for sm_120 in `~/AI/trellis2` (rootless toolchain; 5 CUDA extensions;
xformers wheel from the cu128 index; transformers pinned 4.57). Needs gated
`facebook/dinov3-vitl16` (Meta manual approval) — granted for Ab's account.

On the real JBL front photo, shape-only: **FAIL +25–26%** at 512, 1024
cascade and 1024 direct — thickness +40% — versus Hunyuan3D-2.1's +5.7%. Not
watertight after its own post-process (open-surface O-Voxel by design).
Shape-only VRAM is only 2.8–6.9 GB; the "24 GB" is the textured pipeline.
Load 57 s. Details: PROGRESS session 12. Kept on disk; not a preset.

### Variants and presets (measured, same input, seed 0)

| preset | variant | steps | octree | generate | ref worst axis |
|---|---|---:|---:|---:|---:|
| **quality** (default) | 2mv base | 50 | 384 | ~21 s | +2.5% render / +10.2% photo (2v) |
| high | **2.1** | 50 | 384 | ~29 s | **+5.7% photo (1v)** |
| balanced | 2mv base | 50 | 256 | ~12 s | +2.5% render |
| fast | 2mv turbo | 5 | 256 | ~4.6 s | +4.8% render / **+36% photo** |

Surface extraction (octree) dominates time; octree does not affect
proportions. Turbo (`hunyuan3d-dit-v2-mv-turbo`, guidance-distilled +
consistency scheduler, same 1.1 B params) costs ~2 points on the thin axis.
Both checkpoints live in `~/.cache/hy3dgen/tencent/Hunyuan3D-2mv/`, 4.9 GB
each. Model load is ~17–20 s regardless and now dominates the fast preset.

### Benchmark on the JBL Clip 5 (reference renders as input)

See `projects/jbl-clip-5-generative/comparisons/benchmark.md`. Headline:
**2-view PASSes the JBL reference at +2.5% worst axis**; 3-view (one real
side) is best at +1.6%; 4-view with a *mirrored* side regressed to +9.2% —
the fabricated view hurt, not the view count.

### LICENSE — read before distributing anything

| component | license | terms that matter |
|---|---|---|
| photo-to-mesh (wrapper code) | MIT | permissive |
| Hunyuan3D-2.1 engine code + **2mv weights** | **Tencent Hunyuan 3D 2.1 Community License** | see below |
| SAM3 (not installed) | Meta, gated | — |
| VGGT (not installed) | unspecified | — |

The Tencent licence, quoted from the file in the repo:

* **"DOES NOT APPLY IN THE EUROPEAN UNION, UNITED KINGDOM AND SOUTH KOREA."**
  Use, and use of *outputs*, outside the Territory is "unlicensed and
  unauthorized" (§5c). India is inside the Territory.
* **>1 million monthly active users** on the release date requires a separate
  licence from Tencent (§4).
* Acceptable Use Policy prohibits, among others, military use (#19).
* No trademark rights.

**For Ab's personal local use in India: permitted.** For a distributed
product: the territorial exclusion and the MAU clause are real constraints
and outputs are covered too. Get this reviewed before shipping anything
built on it.

## 4. Reconstruction — installed and working

**Open3D 0.20.0 screened-Poisson** (`pointcloud_poisson`). No weights, no CUDA
build, deterministic.

Verified end-to-end on a synthetic ARKit-style capture: 60 000 points in metres
of a 300 × 220 × 20 mm object →

```
outlier removal 60000 -> 58320 points
normals estimated and oriented
Poisson depth 8 -> 194534 triangles
lowest 2% density trimmed (balloon artefacts)
m -> mm conversion
result: 301.79 x 221.65 x 21.66 mm
```

That is **+0.6 % / +0.75 % / +8.3 %** error against truth — which is exactly
why `scale_trustworthy` is `False` and the UI insists on caliper calibration.
The thin axis is always the worst, which matters because thin axes are usually
the ones you need to fit something.

## 5. Photogrammetry — COLMAP sparse installed (see session 6 in PROGRESS.md)

COLMAP is not present. For *replicating a real object accurately*, a proper
photogrammetry run beats any generative model, and it beats LiDAR on fine
detail. This is the highest-value reconstruction addition; see TODO.md.

```bash
sudo dnf install colmap     # not done - needs you present for sudo
```
