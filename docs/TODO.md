# TODO

Ordered by value per unit of risk. The MVP is complete; this is what to build
next and why.

---

## Next up

### 1. 2D image selection → 3D correspondence
The single biggest product unlock, and the architecture already anticipates it.

`SelectionContext` already carries `source_image`, `image_mask_rle` and
`camera` (`CameraParams`); nothing resolves them yet. Plan:

1. render the current mesh from the viewport camera, keeping a face-ID buffer
2. let the user paint on **that render** (the image panel already does brush,
   rect and lasso on a canvas)
3. look up painted pixels in the face-ID buffer → `face_indices`

That alone makes "paint on the picture, edit the model" work with no model at
all, and it is exact rather than approximate. Only *after* that is working does
a segmentation model (SAM-class) add value: paint one vent, have it find the
other five.

### 2. Photogrammetry backend (COLMAP)
For replicating a real object accurately this beats both LiDAR and any
generative model on fine detail. `sudo dnf install colmap`, then a backend that
runs feature extraction → matching → sparse → dense → meshing. Needs you
present for sudo.

### 3. Mesh decimation
Reconstructions come out at 100k–500k triangles. Everything downstream (ray
casting, validation, slicing, the browser) suffers. A `decimate` operation with
a target triangle count — quadric edge collapse via Open3D — is small and
high-value.

### 4. Slicer CLI validation
`prusa-slicer --info` as an independent second opinion on manifoldness, wired
into the export pipeline as an optional stage. **Must stay optional.**

---

## The CAD path — the real answer for functional parts

For brackets, mounts, adapters and anything with a press fit, mesh editing is
the wrong representation. The right one:

```
caliper measurements + feature detection
  → CadQuery script (parameters are named dimensions)
  → edit a PARAMETER, regenerate exactly
  → STEP export
```

This is where "make the hole 0.2 mm bigger" becomes exact rather than
approximate, and where STEP export becomes possible. It is a genuinely
different subsystem, not an extension of the mesh ops.

Suggested first slice: a `CadPart` revision type holding a CadQuery script plus
its parameter dictionary, with the LLM editing *parameters* only — never the
script body. That keeps the existing trust boundary intact. Let it write the
script body only behind an explicit confirmation, since executing generated
code is a different risk class than validating a fixed operation schema.

## Generative 3D (TRELLIS.2 / Hunyuan3D)

Interfaces exist; weights are not installed. See docs/MODELS.md for the
sm_120 analysis and the install route. Hunyuan3D 2.1 first — closed meshes.

Do this in its own venv, and only when you have an evening to lose to CUDA.

---

## Smaller, worth doing

- **Per-feature selection growth** — flood-fill by normal similarity, so one
  click selects a whole planar face or a whole vent. Big usability win, ~50
  lines of `mesh.face_adjacency` traversal.
- **Save/restore named selections** — the API and the `selections/` directory
  exist; the UI does not use them yet.
- **True fillet.** `fillet_region` is an honest approximation (constrained
  smoothing) and says so. A real constant-radius fillet needs a B-rep — it
  belongs in the CAD path, not the mesh path.
- **`thicken_shell` self-intersects** on high-curvature concavities. A proper
  implementation needs a voxel or SDF offset (`manifold3d` can do this).
- **Revision diffs** — per-vertex displacement heat map between two revisions.
- **Background jobs.** Reconstruction blocks the request today. Fine at current
  sizes, wrong for photogrammetry. A job queue + progress over WebSocket.
- **Mesh caching.** `load_head()` re-reads the `.npz` every request. Trivially
  cacheable by revision id, which is immutable.
- **Multi-part selection sets**, so "make these two holes symmetrical" can
  address two distinct regions instead of one.

## Explicitly out of scope for now

- Cloud anything.
- A custom iOS app — existing scanning apps export fine (docs/IMPORT_CAPTURE.md).
- Blender as a dependency. Optional backend later, never required.
- Integration into Nova. The brief says not yet, and MeshForge should earn it
  by being boringly reliable first.
