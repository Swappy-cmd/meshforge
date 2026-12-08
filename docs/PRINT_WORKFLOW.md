# Print workflow

```
capture → reconstruct → CALIBRATE → edit → validate → repair → export → slice
```

## Validation

`./mf validate <project>`, or the bottom-left panel. Findings are `ok`,
`info`, `warning`, or `error`. **Errors block export**; warnings do not.

| check | severity | what it means |
|---|---|---|
| `watertight` | error | slicers cannot decide what is inside. Fix before printing. |
| `open_edges` | error | boundary edges — the surface has holes |
| `non_manifold_edges` | error | an edge shared by >2 faces; undefined solid |
| `normals` | error | inconsistent winding, or inward normals (negative volume) |
| `degenerate_faces` | warning | zero-area triangles; usually harmless, can confuse repair |
| `duplicate_faces` | warning | coincident geometry |
| `components` | warning | several disconnected bodies — intentional for multi-part prints, otherwise scan debris |
| `self_intersection` | warning | faces near self-intersections; most slicers cope |
| `wall_thickness` | warning | **sampled estimate**, see below |
| `bed_size` | warning | largest dimension exceeds the configured bed |
| `flat` | error | zero extent on an axis — nothing to print |

### The wall-thickness check is an estimate

It samples up to 2000 face centres, fires a ray along the inverted normal, and
measures the distance to the opposite wall. That is a sampled proxy, **not** an
exact medial-axis thickness. It will find a thin plate or an over-thinned
region; it can miss a small thin spot between samples.

It is reported as an estimate, and the message says so. Verify in your slicer
before committing to a long print.

Configure the target in `configs/local.json`:

```json
{ "geometry": { "min_wall_mm": 1.2, "bed_mm": 220.0 } }
```

0.8 mm is the default — roughly two perimeters of a 0.4 mm nozzle.

## Repair

MeshForge **reports rather than silently fixing**, because a silent repair on a
dimensioned part can quietly move a surface you cared about.

When you do want it, `repair_mesh` does: drop degenerate and duplicate faces,
drop unreferenced vertices, merge vertices, fix normals/winding/inversion, fill
holes. It runs as a normal operation, so it becomes its own revision with
before/after metrics and can be undone.

From the UI: type `repair the mesh` and Plan. From the CLI:

```bash
./mf edit myproject "repair the mesh"
```

Or at export time, `--repair` (repair, then re-validate, then export).

## Export

```bash
./mf export myproject --format 3mf
./mf export myproject --format stl --repair
./mf export myproject --format stl --force    # export despite errors
```

**Prefer 3MF over STL.** 3MF carries units explicitly, is far more compact
(2316 vs 7484 bytes on the sample plate), and does not suffer STL's
vertex-duplication. Use STL only when a tool demands it.

Export is blocked on validation errors by default. `--force` / *export despite
errors* exists because sometimes you know better — but you have to say so.

## Slicing

No slicer is installed and none is required. Recommended next step:

```bash
sudo dnf install prusa-slicer
prusa-slicer --export-gcode --info ~/MeshForge/myproject/exports/myproject_v003.3mf
```

`--info` prints the slicer's own opinion of manifoldness, which is a useful
independent second check on MeshForge's validator.

Integrating slicer CLI validation into the export pipeline is on the roadmap
and deliberately optional — it will never become a hard dependency.

## Print settings for scanned/edited parts

- Scanned surfaces are noisy: a 0.2 mm layer height hides more than 0.12 mm.
- Reconstructed meshes often have hundreds of thousands of triangles. Slicing
  is slow but correct. Decimation is on the roadmap.
- If you edited a mating surface, **print a 20 × 20 mm test patch of just that
  feature first.** Far cheaper than discovering a 0.4 mm error after six hours.
- After calibration, verify one dimension on the *printed* part with your
  caliper and fold the error back in as a second calibration if needed.
