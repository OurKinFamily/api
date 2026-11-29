"""Restoring a photograph, with a look before you leap.

Wraps Stephen's restoration pipeline (scratch and dust removal, no face
enhancement). Two steps on purpose: the first writes a PREVIEW beside the
archive and touches nothing, the second replaces the original only once
somebody has looked at the result and said yes.

That split is the whole point. A restoration is a machine's opinion about what
a photograph used to look like, and it is right most of the time — "most" being
exactly why it should not be applied unseen.

The pipeline emits PNG and changes the dimensions slightly (615x943 comes back
608x944), so applying is not a file copy: the result is re-encoded to the
original's format, the EXIF is carried across, and every face box is scaled to
the new size.

The pre-restoration photograph is kept under originals/, mirroring the
archive's own shape. Cropping deliberately keeps nothing; restoration is a
different kind of change — a model has repainted the picture, and the scan is
the record of the print.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

# Overridable, because the script lives outside the repo and will not be on a
# deployed host at all.
RESTORE_SCRIPT = Path(
    os.environ.get("RESTORE_SCRIPT", "/home/stephen/Desktop/restore/restore.sh")
)

# Previews live under the photos root so the existing media route can serve
# them, in their own tree so they are never mistaken for archive files.
PREVIEW_DIR = "__restore"

TIMEOUT_SECONDS = 600

# Where the pre-restoration photograph goes, mirroring the archive's own shape
# minus the "archive/" prefix: archive/1951/04/x.jpg -> originals/1951/04/x.jpg.
ORIGINALS_DIR = "originals"


def preview_path(photos_root: Path, rel_path: str) -> Path:
    return photos_root / PREVIEW_DIR / f"{rel_path}.png"


def make_preview(photos_root: Path, rel_path: str) -> dict:
    """Run the pipeline against a copy and leave the result beside the archive.

    The original is not touched, read or written — the script is handed a copy,
    so a crash halfway through cannot leave a half-restored photograph where
    the real one was.
    """
    if not RESTORE_SCRIPT.is_file():
        raise FileNotFoundError(f"restore script not found at {RESTORE_SCRIPT}")

    src = (photos_root / rel_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(rel_path)

    out = preview_path(photos_root, rel_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    work = out.with_suffix(".input" + src.suffix)
    work.write_bytes(src.read_bytes())
    produced = work.with_name(f"{work.stem}.restored.png")

    try:
        subprocess.run(
            [str(RESTORE_SCRIPT), str(work)],
            check=True, capture_output=True, timeout=TIMEOUT_SECONDS,
        )
        if not produced.is_file():
            raise RuntimeError("the pipeline produced no output")
        produced.replace(out)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            (e.stderr or b"").decode()[-400:] or "restoration failed"
        ) from e
    finally:
        work.unlink(missing_ok=True)
        produced.unlink(missing_ok=True)

    from PIL import Image
    with Image.open(out) as im:
        width, height = im.size

    return {
        "preview": f"{PREVIEW_DIR}/{rel_path}.png",
        "width": width, "height": height,
        "bytes": out.stat().st_size,
    }


def discard_preview(photos_root: Path, rel_path: str) -> bool:
    out = preview_path(photos_root, rel_path)
    existed = out.is_file()
    out.unlink(missing_ok=True)
    return existed


def apply_preview(photos_root: Path, rel_path: str, *, thumbs_root=None, cache_roots=None) -> dict:
    """Replace the photograph with its restored preview.

    Re-encoded rather than copied: the pipeline writes PNG, and the archive
    identifies a photograph by its path — changing the extension would orphan
    the Media node, the sidecars and every face crop that points at it.
    """
    from PIL import Image, ImageOps

    from app.services.rotate import JPEG_SUFFIXES, clear_derived_caches

    src = (photos_root / rel_path).resolve()
    preview = preview_path(photos_root, rel_path)
    if not preview.is_file():
        raise FileNotFoundError("no preview to apply")

    kept = preserve_original(photos_root, rel_path)

    with Image.open(src) as original:
        exif = original.info.get("exif")
        icc = original.info.get("icc_profile")
        old_w, old_h = ImageOps.exif_transpose(original).size

    with Image.open(preview) as restored:
        result = restored.convert("RGB")
        new_w, new_h = result.size
        params = {}
        if src.suffix.lower() in JPEG_SUFFIXES:
            # 97: this is the copy the archive keeps, and it has already been
            # through one lossy generation getting here.
            params.update(quality=97, optimize=True)
        if exif:
            # The pipeline keeps none of it, and the date, the place and the
            # camera are most of what makes a photograph findable.
            from app.services.rotate import _clear_orientation
            params["exif"] = _clear_orientation(exif)
        if icc:
            params["icc_profile"] = icc
        result.save(src, **params)

    scale_x, scale_y = new_w / old_w, new_h / old_h
    faces = _rescale_faces(src, scale_x, scale_y)
    _update_sidecar(src, new_w, new_h)
    clear_derived_caches(rel_path, thumbs_root, cache_roots)
    preview.unlink(missing_ok=True)

    try:
        version = int(src.stat().st_mtime)
    except OSError:
        version = 0

    return {
        "width": new_w, "height": new_h, "version": version,
        "faces_moved": faces, "scaled": scale_x != 1 or scale_y != 1,
        "original": kept,
    }


def preserve_original(photos_root: Path, rel_path: str) -> str:
    """Keep the photograph as it was before the machine had an opinion.

    Cropping does not do this — trimming a border is a decision about framing,
    and the archive cannot carry a second copy of everything anybody tidies.
    Restoration is different in kind: a model has repainted grain, edges and
    faces, and however good the result, the scan is the record of the print.
    Only the handful actually restored are kept, so the cost is nil.

    Never overwrites: restore a photograph twice and the copy kept is the one
    that came off the scanner, not the first restoration.

    Since 2026-11-29 crop and tone keep one too (Stephen: "we don't need to
    back up every change, just the original"), and the face boxes are kept
    beside it — a crop moves and drops faces, a restoration rescales them, and
    back_to_original needs the boxes that matched these pixels.
    """
    src = photos_root / rel_path
    dst = original_path(photos_root, rel_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(src, dst)
        faces = Path(str(src) + ".faces.json")
        if faces.exists():
            shutil.copy2(faces, Path(str(dst) + ".faces.json"))
    return str(dst.relative_to(photos_root))


def kept_tags_path(photos_root: Path, rel_path: str) -> Path:
    """Tags a crop took off (the face went out of frame), kept beside the
    original so going back can put them on again."""
    return Path(str(original_path(photos_root, rel_path)) + ".tags.json")


def keep_tags(photos_root: Path, rel_path: str, tags: list[dict]) -> None:
    """Add TAGS to the kept list (a later crop may take off more)."""
    import json
    if not tags:
        return
    path = kept_tags_path(photos_root, rel_path)
    have = json.loads(path.read_text()) if path.exists() else []
    seen = {(t["person_id"], t["props"].get("face_index")) for t in have}
    have += [t for t in tags if (t["person_id"], t["props"].get("face_index")) not in seen]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(have, indent=2, default=str))


def take_kept_tags(photos_root: Path, rel_path: str) -> list[dict]:
    import json
    path = kept_tags_path(photos_root, rel_path)
    return json.loads(path.read_text()) if path.exists() else []


def original_path(photos_root: Path, rel_path: str) -> Path:
    """Where a photograph's original is kept: originals/ mirroring the archive."""
    return photos_root / ORIGINALS_DIR / rel_path.removeprefix("archive/")


def back_to_original(photos_root: Path, rel_path: str, *, thumbs_root=None, cache_roots=None) -> dict:
    """Put the kept original back — undoing every crop, tone and restoration.

    The pixels, the face boxes that match them, the face thumbnails, and the
    dimensions in the sidecar go back. Nothing else in the sidecar is touched,
    so a place or caption set since survives.

    Then the kept copy is removed — once the restored file is confirmed
    identical to it. The photograph IS the original again, so keeping a copy
    would only leave the viewer saying "this has been edited" when it hasn't;
    the next edit keeps a fresh one.

    Face boxes come from the copy kept beside the original. Originals kept
    before that copy existed (restorations and tone changes before
    2026-11-29) never moved faces except by scaling, so the current boxes are
    scaled back instead.
    """
    from PIL import Image, ImageOps

    from app.services.rotate import clear_derived_caches

    src = photos_root / rel_path
    orig = original_path(photos_root, rel_path)
    if not orig.is_file():
        raise FileNotFoundError("no original kept for this photograph")
    with Image.open(src) as im:
        cur_w, cur_h = ImageOps.exif_transpose(im).size
    with Image.open(orig) as im:
        w, h = ImageOps.exif_transpose(im).size

    # copy2 brings back the original's own modification time too — for a
    # photograph with no EXIF date, the file's date is the only one it has.
    shutil.copy2(orig, src)
    kept_faces = Path(str(orig) + ".faces.json")
    if kept_faces.exists():
        shutil.copy2(kept_faces, Path(str(src) + ".faces.json"))
    else:
        _rescale_faces(src, w / cur_w, h / cur_h)
    _update_sidecar(src, w, h)
    recut = _recut_face_thumbs(photos_root, src)
    clear_derived_caches(rel_path, thumbs_root, cache_roots)
    try:
        version = int(src.stat().st_mtime)
    except OSError:
        version = 0
    removed = _forget_original(orig, src)
    return {"width": w, "height": h, "version": version,
            "faces_recut": recut, "original_removed": removed}


def _recut_face_thumbs(photos_root: Path, src: Path) -> int:
    """Cut every face thumbnail again from the restored picture.

    A rotation turns the thumbnails along with the photo; putting the
    original back didn't turn them back. Re-cutting from the restored pixels
    makes them match whatever happened in between. Thumbnails are the face
    box exactly (no margin), as the face pipeline cuts them.
    """
    import json

    from PIL import Image, ImageOps

    faces_file = Path(str(src) + ".faces.json")
    if not faces_file.exists():
        return 0
    try:
        faces = json.loads(faces_file.read_text()).get("faces", [])
    except (json.JSONDecodeError, OSError):
        return 0
    root = photos_root.resolve()
    done = 0
    with Image.open(src) as im:
        upright = ImageOps.exif_transpose(im).convert("RGB")
        for face in faces:
            box, cp = face.get("bbox"), face.get("crop_path")
            if not box or len(box) < 4 or not cp:
                continue
            out = (Path(cp) if Path(cp).is_absolute() else photos_root / cp).resolve()
            if not out.is_relative_to(root):
                continue                     # never write outside the archive
            x1, y1, x2, y2 = (int(round(v)) for v in box[:4])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(upright.width, x2), min(upright.height, y2)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            upright.crop((x1, y1, x2, y2)).save(out, "JPEG", quality=92)
            done += 1
    return done


def _forget_original(orig: Path, src: Path) -> bool:
    """Remove the kept original (and its face boxes) once SRC is byte-for-byte
    the same file. If they differ, something went wrong — keep everything."""
    import filecmp
    if not filecmp.cmp(orig, src, shallow=False):
        return False
    orig.unlink()
    Path(str(orig) + ".faces.json").unlink(missing_ok=True)
    return True


def _rescale_faces(src: Path, scale_x: float, scale_y: float) -> int:
    """The restoration nudges the dimensions, so every box moves with them."""
    import json

    faces_file = Path(str(src) + ".faces.json")
    if not faces_file.exists() or (scale_x == 1 and scale_y == 1):
        return 0
    try:
        data = json.loads(faces_file.read_text())
        moved = 0
        for face in data.get("faces", []):
            box = face.get("bbox")
            if not box or len(box) < 4:
                continue
            face["bbox"] = [
                box[0] * scale_x, box[1] * scale_y,
                box[2] * scale_x, box[3] * scale_y,
            ]
            moved += 1
        faces_file.write_text(json.dumps(data, indent=2))
        return moved
    except (json.JSONDecodeError, OSError):
        return 0


def _update_sidecar(src: Path, width: int, height: int) -> None:
    import json

    sidecar = Path(str(src) + ".json")
    if not sidecar.exists():
        return
    try:
        data = json.loads(sidecar.read_text())
        results = data.get("results") or []
        meta = results[0].get("metadata") if results else data.get("metadata")
        if meta:
            dims = (meta.setdefault("media", {})).setdefault("dimensions", {})
            dims["width"], dims["height"] = width, height
            sidecar.write_text(json.dumps(data, indent=2))
    except (json.JSONDecodeError, OSError):
        pass
