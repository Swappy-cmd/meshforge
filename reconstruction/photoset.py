"""Photo-set import with metadata preservation.

The KIRI export threw away the camera poses, depth, intrinsics and the source
photographs, which is why its reconstruction cannot be audited or re-run. The
whole point of this module is that we never do that to ourselves: the original
files are copied byte-for-byte and their EXIF is read, never stripped.

iPhones shoot HEIC by default and COLMAP cannot read it, so a JPEG working copy
is made alongside - the original is kept untouched.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path
from typing import Optional

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIC_OK = True
except Exception:
    HEIC_OK = False

from PIL import Image, ExifTags

RAW_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".heic", ".heif", ".dng"}
NEEDS_CONVERSION = {".heic", ".heif", ".dng"}

_TAGS = {v: k for k, v in ExifTags.TAGS.items()}


@dataclass
class PhotoRecord:
    filename: str
    original: str
    sha256: str
    bytes: int
    width: int
    height: int
    converted_from: Optional[str] = None
    camera_make: Optional[str] = None
    camera_model: Optional[str] = None
    lens: Optional[str] = None
    focal_length_mm: Optional[float] = None
    focal_35mm: Optional[float] = None
    f_number: Optional[float] = None
    exposure_time: Optional[str] = None
    iso: Optional[int] = None
    datetime_original: Optional[str] = None
    orientation: Optional[int] = None
    gps: Optional[dict] = None
    warnings: list[str] = field(default_factory=list)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rat(v):
    try:
        return float(v)
    except Exception:
        return None


def read_exif(path: Path) -> dict:
    """Everything useful for reconstruction. Missing EXIF is normal, not fatal:
    COLMAP can solve intrinsics, it just converges better with a prior."""
    out: dict = {}
    try:
        with Image.open(path) as im:
            out["width"], out["height"] = im.size
            exif = im.getexif()
            if not exif:
                return out
            def g(name):
                tid = _TAGS.get(name)
                return exif.get(tid) if tid else None
            out["camera_make"] = str(g("Make") or "").strip() or None
            out["camera_model"] = str(g("Model") or "").strip() or None
            out["orientation"] = g("Orientation")
            dt = g("DateTimeOriginal") or g("DateTime")
            out["datetime_original"] = str(dt) if dt else None
            ifd = exif.get_ifd(ExifTags.IFD.Exif) if hasattr(ExifTags, "IFD") else {}
            def e(name):
                tid = _TAGS.get(name)
                return ifd.get(tid) if tid else None
            out["focal_length_mm"] = _rat(e("FocalLength"))
            out["focal_35mm"] = _rat(e("FocalLengthIn35mmFilm"))
            out["f_number"] = _rat(e("FNumber"))
            et = e("ExposureTime")
            out["exposure_time"] = str(et) if et is not None else None
            out["iso"] = e("ISOSpeedRatings")
            out["lens"] = str(e("LensModel") or "").strip() or None
            if not out.get("datetime_original"):
                d2 = e("DateTimeOriginal")
                out["datetime_original"] = str(d2) if d2 else None
    except Exception:
        pass
    return {k: v for k, v in out.items() if v is not None}


def import_photos(sources: list[Path], dest_root: Path,
                  *, convert_heic: bool = True) -> list[PhotoRecord]:
    """Copy photos into <dest_root>/source, make COLMAP-readable working copies
    in <dest_root>/photos, and record metadata. Originals are never modified."""
    src_dir = dest_root / "source" / "photos"
    work_dir = dest_root / "photos"
    src_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    records: list[PhotoRecord] = []
    for s in sorted(sources):
        s = Path(s)
        if s.suffix.lower() not in RAW_EXT:
            continue
        kept = src_dir / s.name
        if s.resolve() != kept.resolve():
            shutil.copy2(s, kept)            # copy2 preserves mtime + bytes

        meta = read_exif(kept)
        warnings: list[str] = []
        working = work_dir / s.name
        converted_from = None

        if s.suffix.lower() in NEEDS_CONVERSION and convert_heic:
            if not HEIC_OK and s.suffix.lower() in (".heic", ".heif"):
                warnings.append("pillow-heif unavailable; HEIC not converted")
                working = None
            else:
                working = work_dir / (s.stem + ".jpg")
                try:
                    with Image.open(kept) as im:
                        rgb = im.convert("RGB")
                        # carry EXIF across so COLMAP still sees focal length
                        ex = im.info.get("exif")
                        rgb.save(working, "JPEG", quality=95,
                                 **({"exif": ex} if ex else {}))
                    converted_from = s.name
                except Exception as exc:
                    warnings.append(f"conversion failed: {exc}")
                    working = None
        elif working is not None:
            if s.resolve() != working.resolve():
                shutil.copy2(kept, working)

        if working is None:
            continue
        records.append(PhotoRecord(
            filename=working.name, original=s.name, sha256=_sha256(kept),
            bytes=kept.stat().st_size,
            width=meta.get("width", 0), height=meta.get("height", 0),
            converted_from=converted_from,
            camera_make=meta.get("camera_make"),
            camera_model=meta.get("camera_model"),
            lens=meta.get("lens"),
            focal_length_mm=meta.get("focal_length_mm"),
            focal_35mm=meta.get("focal_35mm"),
            f_number=meta.get("f_number"),
            exposure_time=meta.get("exposure_time"),
            iso=meta.get("iso"),
            datetime_original=meta.get("datetime_original"),
            orientation=meta.get("orientation"),
            warnings=warnings))
    return records


def summarise(records: list[PhotoRecord]) -> dict:
    """Capture-set summary, including whether the set looks usable at all."""
    if not records:
        return {"count": 0, "usable": False,
                "notes": ["no photographs imported"]}
    res = {(r.width, r.height) for r in records}
    models = {r.camera_model for r in records if r.camera_model}
    focals = [r.focal_length_mm for r in records if r.focal_length_mm]
    times = sorted(r.datetime_original for r in records if r.datetime_original)
    notes: list[str] = []

    if len(res) > 1:
        notes.append(f"mixed resolutions {sorted(res)} - COLMAP will treat these "
                     "as different cameras unless told otherwise")
    if len(models) > 1:
        notes.append(f"multiple camera models {sorted(models)}")
    if focals and (max(focals) - min(focals)) > 0.01:
        notes.append(f"focal length varies {min(focals)}-{max(focals)} mm "
                     "(zoom used); intrinsics cannot be shared across images")
    if len(records) < 20:
        notes.append(f"only {len(records)} photos - sparse reconstruction "
                     "usually needs 20+, and 40-80 for a full orbit")
    if not focals:
        notes.append("no focal length in EXIF; COLMAP must solve intrinsics "
                     "from scratch, which converges less reliably")

    span = None
    if len(times) >= 2:
        try:
            fmt = "%Y:%m:%d %H:%M:%S"
            span = (datetime.strptime(times[-1][:19], fmt)
                    - datetime.strptime(times[0][:19], fmt)).total_seconds()
        except Exception:
            span = None

    return {
        "count": len(records),
        "resolutions": sorted(res),
        "megapixels": round(max(w * h for w, h in res) / 1e6, 1) if res else 0,
        "camera_models": sorted(models),
        "focal_length_mm": sorted(set(focals)) or None,
        "capture_span_seconds": span,
        "first_capture": times[0] if times else None,
        "last_capture": times[-1] if times else None,
        "converted": sum(1 for r in records if r.converted_from),
        "usable": len(records) >= 8,
        "notes": notes,
    }


def write_manifest(records: list[PhotoRecord], dest_root: Path) -> Path:
    meta_dir = dest_root / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    path = meta_dir / "photos.json"
    path.write_text(json.dumps({
        "summary": summarise(records),
        "photos": [asdict(r) for r in records],
    }, indent=2))
    return path
