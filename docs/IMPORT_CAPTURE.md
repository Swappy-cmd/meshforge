# Capture guide — iPhone 13 Pro

How to scan a real object so MeshForge can produce something printable.

## The one thing to understand first

**LiDAR gives you shape. It does not give you engineering dimensions.**

The iPhone 13 Pro's LiDAR is a ~576-zone time-of-flight sensor with roughly
±1 % ranging error, fused with ARKit's visual-inertial tracking, which drifts.
On a 300 mm object expect **1–3 mm of error**, and worse on thin axes — our
measured reconstruction test was +0.6 % on the long axis but **+8.3 % on the
20 mm thickness**.

Thin axes are usually exactly what has to fit. So:

> Every scan gets calibrated against at least one caliper measurement.
> MeshForge will not assume otherwise, and neither should you.

---

## What to capture

### 1. The object

- **Clean it.** Dust and fingerprints become geometry.
- **Matte it.** Glossy, black, or transparent surfaces defeat both the LiDAR
  and photogrammetry. A dusting of cornflour, dry shampoo, or chalk spray on a
  shiny laptop cover genuinely fixes this. Wipe it off afterwards.
- **Lift it.** Put the part on a box, not flat on a table — you need to get the
  camera around the edges. A featureless white table also gives ARKit nothing
  to track.
- **Give it texture nearby.** A patterned cloth or a sheet of newspaper under
  the object dramatically improves tracking. A blank desk is the worst case.

### 2. Lighting

- Bright, **diffuse**, even. Overcast daylight or two soft lamps at 45°.
- **No hard shadows and no specular highlights** — both bake into the texture
  and confuse the depth fusion.
- Do not change the lighting mid-scan.

### 3. Motion

- **Slow.** Roughly 10–15 seconds per full orbit. Fast motion is the single
  biggest cause of a warped scan.
- **Three orbits at three heights**: low (~15° above the surface), mid (~45°),
  high (~80°, looking down).
- Keep **0.3–0.6 m** from the object. Closer than ~0.25 m and the LiDAR
  degrades badly.
- **70–80 % overlap** between consecutive viewpoints.
- Never let the object leave the frame. If tracking is lost, start over —
  a re-localised scan usually has a seam in it.

### 4. Detail passes

For the features you actually intend to edit — vents, ports, screw bosses —
do a slow separate close pass. Those are the regions where 1 mm matters.

### 5. Reference photographs

Take 6–10 sharp still photos, separately from the scan:

- one straight-on orthographic-ish shot of each important face
- close-ups of every feature you plan to edit
- **include a ruler or caliper in at least one shot**

These land in `photos/` and are the input for the coming image-based selection
work.

### 6. Caliper measurements — the important part

Measure and write down, before you leave the object:

| measurement | why |
|---|---|
| overall width | primary calibration reference — pick the **longest** axis |
| overall depth | cross-check |
| **thickness / wall** | the axis LiDAR gets worst |
| screw hole spacing | centre-to-centre, the best rigid reference |
| hole diameters | what you will actually be adjusting |
| port opening size | e.g. USB-C ≈ 9.0 × 3.2 mm at the shell |

Use the **longest available** distance as the calibration reference — error in
the pick is divided by the length.

---

---

## Photo set for the reconstruction A/B (keep the photos!)

This capture is different: you are taking **ordinary photographs you keep**,
then feeding the same set to two different reconstruction engines. The KIRI
Object Capture export contained no poses, no depth, no intrinsics and no source
images, so nothing about it could be re-run or audited. That ends here.

### Shooting

- **Camera app, photo mode.** Not a scanning app. HEIC is fine - MeshForge
  converts a working copy and keeps your original untouched.
- **40-80 photos** for a full object. Below ~20 the solver usually fails.
- **Lock the zoom at 1x.** Changing focal length mid-set means the images no
  longer share intrinsics, which materially hurts the solve. Never pinch-zoom.
- **Lock exposure and focus** (tap and hold) so brightness does not jump
  between frames.
- **70-80% overlap.** Step around the object, shoot, step, shoot. Think
  "stop-and-shoot", not video.
- **Three orbital heights**: low, mid, and looking down.
- **Keep the background in frame and static.** The solver uses it.
- Shoot the same lighting setup that worked: bright, diffuse, 2-3 sources.

### The object still matters

The Clip 5 is a hard subject: dark fabric, smooth rubber, near-repeating grille
pattern. Even well lit, 24.5% of its surface had no trackable texture. Matting
the shiny parts and lighting it well is still worth doing.

### Import

    ./mf photoset jbl-clip-5-photogrammetry-test ~/Downloads/jbl-photos/
    ./mf colmap   jbl-clip-5-photogrammetry-test

Originals land in `source/photos/` byte-for-byte with EXIF intact; working
copies go in `photos/`; per-image metadata in `metadata/photos.json`.

**Upload the same folder to KIRI Photo Scan** (not LiDAR/Object Capture) so
both engines see identical input.

---

## JBL Clip 5 — controlled recapture checklist

This is the A/B experiment against the reference bad scan. **Change lighting,
exposure and capture speed. Change nothing else.**

### Keep constant
- same JBL Clip 5
- KIRI Engine, same mode, same export (OBJ + textures)
- roughly the same capture path (3 orbits, same distance band)

### Before you start
- [ ] **Carabiner closed**, and taped flat against the body if it will not stay.
      A dangling loop is hard to reconstruct and produced 3 spurious tunnels
      last time.
- [ ] Wipe the speaker; dust becomes geometry.
- [ ] **Matte the shiny parts** — a light dusting of cornflour or chalk spray on
      the rubber and the logo. Wipe off afterwards.
- [ ] Put it on a **matte, visually textured surface**: newspaper, a patterned
      tea towel, a sheet of printed text. Never a plain desk.
- [ ] Raise it on a **small box, roughly 10–15 cm tall**, so you can orbit the
      lower edge without the table filling the frame.

### Lighting — the thing that actually failed last time
- [ ] **2–3 separate sources**, from different directions. One lamp is not enough.
- [ ] **Diffuse every one of them** — bounce off a white wall or ceiling, or put
      paper/cloth in front. Bare bulbs create moving specular highlights, which
      corrupt matching as badly as darkness.
- [ ] Aim for **no visible shadow edges** on the speaker and no bright hotspot.
- [ ] Target: the speaker should look *flat and evenly lit*, almost boring.
      Last scan measured median luminance **50/255**; we want **110–130**.
- [ ] **Manually raise exposure** in the camera/app if it offers it. A dark
      object fools auto-exposure into under-exposing further.
- [ ] Do not change the lighting mid-scan.

### Where to put the phone and the object

The tracker uses the **whole scene**, not just the subject. Too little
background and it has nothing to hold onto; too much and the background gets
reconstructed into your model. The balance:

- **Object fills roughly 40–60% of the frame height.** Below ~30% you are
  mostly scanning the room; above ~70% the tracker loses its reference and
  drifts — which is what happened last time.
- **Phone 30–50 cm from the object.** Closer than ~25 cm and the LiDAR degrades.
- **Keep 1–2 m of textured, static background behind the object.** A bookshelf
  or a patterned wall is ideal. Avoid a blank white wall (no features) and
  avoid anything that moves — people, screens, curtains, pets.
- **Put the table in a room corner if you can**, so two walls stay in view as
  you orbit. Corners give the tracker strong, stable geometry.
- **Do not scan near a table edge** where half the frame becomes floor.
- Keep the background *further away* than the object. Distant features
  stabilise tracking without being captured as part of the subject.

### Motion
- [ ] **Slow.** 15–20 s per full orbit. Most drift is simply moving faster than
      the tracker can keep up.
- [ ] **3 orbital heights**: low (~15° above the surface), mid (~45°),
      high (~80°, looking down).
- [ ] **70–80% overlap** between consecutive viewpoints.
- [ ] **Keep the object fully in frame at all times.** If tracking is lost and
      re-acquires, the two halves get stitched with an offset — that is exactly
      the 8.8 mm bend we measured.
- [ ] **Do not change distance or speed abruptly.** Smooth, constant orbit.
- [ ] If it goes wrong, start over rather than patching with extra passes.

### Afterwards
Export as before, drop the ZIP in `~/Downloads`, and the A/B runs with:

    ./mf compare jbl-clip-5-test jbl-clip-5-good-capture \
        --revision-a v001 --revision-b v001

Then take **three caliper measurements** of the speaker body (not the
carabiner) so scale can finally be established:
depth, long in-plane axis, other in-plane axis.

---

## What a failed capture looks like — the JBL Clip 5 case

Our first real capture (KIRI Engine, iPhone 13 Pro) came back visibly warped.
`./mf scanqc` diagnosed it, and the numbers say exactly what to change:

| signal | measured | meaning |
|---|---|---|
| texture mean luminance | **54 / 255**, 67% below 64 | badly under-exposed |
| blown-out pixels | 0.0% | the light was not harsh — just far too little of it |
| featureless texture tiles | **38%** | nothing for the tracker to match |
| dark **and** featureless | **20%** | worst case: a fifth of the surface was unreconstructable |
| centroid-path bend | **8.8 mm** (4.4% of diagonal) | the model curved as the capture progressed |
| mirror deviation | mean 2.3 mm, p95 5.8 mm | one flank does not match the other |

Read together these tell one story: **a dark, low-texture object photographed
in too little light**. The tracker had no features over a fifth of the surface,
drifted, and the solver filled the gaps with a smooth interpolation that bent
the object.

The JBL Clip 5 is close to the worst case for photogrammetry — dark grey
fabric grille, smooth rubber housing, and a glossy logo. The mesh came out
watertight and manifold anyway, because Poisson reconstruction always does.
**A clean validation report is not evidence of a good scan.**

### What to do differently

1. **Far more light than feels necessary.** Not one lamp — two or three, from
   different directions, bounced off a wall or through diffusion. Aim for the
   object looking flat and evenly lit with no visible shadow edges. On the
   measured histogram we want the median near 110–130, not 50.
2. **Raise exposure on the phone** if the app allows it. A dark object fools
   auto-exposure into under-exposing further.
3. **Matte the shiny parts.** A dusting of cornflour or chalk spray on the
   rubber and the logo. Wipe off after.
4. **Give the tracker features.** Put the object on newspaper or a patterned
   cloth, never a plain desk. Scatter a few small objects around it. The
   tracker uses the *scene*, not just the subject.
5. **Slow down.** 15–20 s per orbit, three orbits at three heights, 70–80%
   overlap. Most drift is caused by moving faster than the tracker can keep up.
6. **Never let it leave frame.** If tracking is lost and re-acquires, the two
   halves are stitched with an offset — which is exactly the bend we measured.
7. **Scan the carabiner closed and taped** if you scan this speaker again. A
   thin dangling loop is both hard to reconstruct and a source of spurious
   topology (we measured genus 3 — three tunnels — where the object has one).

### Check before you edit

    ./mf scanqc <project>

`PASS` means no failure signature was found. It does **not** mean the scan is
dimensionally correct — only calipers establish that.

---

## Recommended iOS apps

MeshForge needs no custom iOS app. Any of these export something importable:

| app | export | notes |
|---|---|---|
| **Polycam** | OBJ / PLY / GLB / point cloud | easiest; use *LiDAR* mode, and *Raw* if you want the point cloud |
| **Scaniverse** | OBJ / PLY / FBX | free, good mesh quality, exports in metres |
| **3d Scanner App** | OBJ / PLY / USDZ / point cloud | most control, can export raw depth |
| **RealityScan** | OBJ | photogrammetry, not LiDAR — better fine detail, no scale |

**Export preference:** a **point cloud (PLY)** if the app offers one — that
feeds MeshForge's Poisson backend, which you control. Otherwise an **OBJ/PLY
mesh**, which imports directly.

Untextured is fine. MeshForge edits geometry, not texture.

---

## Getting it onto the Fedora box

Any of: AirDrop → another machine, a USB-C cable (GNOME Files mounts the
iPhone), Nextcloud/Syncthing, or KDE Connect. The files are typically
5–200 MB.

---

## Importing

1. `./mf serve`, create a project.
2. Drag the export onto the viewport.
   - a **mesh** (OBJ/PLY/GLB) imports straight away as `v001`
   - a **point cloud** lands in `source/`; pick it in the *Scan / LiDAR* panel,
     set units (**ARKit exports metres**), press **Reconstruct**
3. **Calibrate immediately.** Press `M`, click the two ends of your longest
   caliper reference, type the real value, **Apply calibration**.
   The project summary flips `calibrated` to `yes`.
4. Record your other measurements as references (they are stored in
   `measurements/` and shown in the project panel).
5. Check the HUD dimensions against your caliper notes on a *second* axis. If
   that one is also close, the scan is uniformly scaled and trustworthy. If it
   is off, your scan is **non-uniformly distorted** — rescan, don't compensate.

---

## Sanity limits

| you want | realistic from an iPhone 13 Pro scan |
|---|---|
| overall shape, ±1 mm after calibration | yes |
| a replacement cosmetic cover | yes |
| a cutout aligned to an existing port | borderline — measure the port directly |
| a press-fit or threaded interface | **no** — model it parametrically from caliper numbers |
| anything needing ±0.1 mm | **no** |

For the last two rows the honest answer is to measure with calipers and build
the part in CAD. That path is on the roadmap (docs/TODO.md) and is the right
tool for functional parts.
