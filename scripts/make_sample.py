"""Generate the sample part used by the README walkthrough and the tests:
a 120 x 80 x 3 mm plate with a row of vent slots and one USB-C-sized cutout."""
import sys
from pathlib import Path

import numpy as np
import trimesh


def vented_plate(w=120.0, d=80.0, t=3.0) -> trimesh.Trimesh:
    plate = trimesh.creation.box(extents=[w, d, t])
    cutters = []
    # a row of 6 vent slots
    for i in range(6):
        slot = trimesh.creation.box(extents=[6.0, 34.0, t * 3])
        slot.apply_translation([-35 + i * 14, 10.0, 0])
        cutters.append(slot)
    # a USB-C shaped cutout on the front edge
    usb = trimesh.creation.box(extents=[9.4, 3.6, t * 3])
    usb.apply_translation([30.0, -d / 2 + 1.8, 0])
    cutters.append(usb)
    out = trimesh.boolean.difference([plate] + cutters, engine="manifold")
    out.merge_vertices()
    trimesh.repair.fix_normals(out)
    return out


if __name__ == "__main__":
    dest = Path(sys.argv[1] if len(sys.argv) > 1 else "sample_plate.stl")
    m = vented_plate()
    m.export(str(dest))
    print(f"{dest}: {len(m.faces)} faces, {m.extents.round(2).tolist()} mm, "
          f"watertight={m.is_watertight}, volume={m.volume:.1f} mm^3")


def uv_seam_obj(dest) -> "Path":
    """Write a CLOSED cube as a textured OBJ whose faces each use their own
    texture coordinates.

    This reproduces what photogrammetry apps (KIRI Engine, Polycam, Apple
    Object Capture) actually export: the geometry is watertight, but every
    face carries distinct UVs, so a loader that preserves texture seams sees
    a pile of disconnected triangles instead of one solid.

    Regression fixture for the UV-seam welding fix in geometry/io.load_mesh.
    """
    from pathlib import Path
    dest = Path(dest)
    box = trimesh.creation.box(extents=[20.0, 30.0, 10.0])
    lines = ["# synthetic UV-seam fixture", "mtllib seam.mtl", "g submesh"]
    for v in box.vertices:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    # three unique texcoords per face -> every face splits its own vertices
    for i in range(len(box.faces)):
        for uv in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)):
            lines.append(f"vt {uv[0] + i * 1e-6:.8f} {uv[1]:.8f}")
    lines.append("usemtl mat0")
    for i, f in enumerate(box.faces):
        a, b, c = (i * 3 + 1, i * 3 + 2, i * 3 + 3)
        lines.append(f"f {f[0]+1}/{a} {f[1]+1}/{b} {f[2]+1}/{c}")
    dest.write_text("\n".join(lines) + "\n")
    return dest
