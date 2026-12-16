"""Repairing, sharpening and colorizing a photograph, with a look before you leap.

Runs the workshop's visual-enhancement service: a detector marks
likely scratches, somebody corrects the marks by hand, and an AI then replaces
only the marked spots and/or adds color. Both keep the photograph's own detail:
repairs are confined to the marks, and color is laid over the original's light
and dark, so a face is never redrawn unless someone marked it as damage.

Sharpening is different: the AI redraws the picture, so some of the detail is
its guess. Faces are found first and put back untouched (only their contrast
changes, with the rest), and somebody can add to what is protected.

Filling a missing piece is a guess too: the AI draws what somebody says belongs
in a hole they marked. Never over a face, whatever was marked.

Several versions are made as PREVIEWS beside the archive, touching nothing. The
photograph is replaced only once somebody has picked one. That split is the
whole point: a machine's opinion about what a photograph used to look like is
right most of the time, "most" being exactly why it isn't applied unseen.

Applying is not a file copy: the previews are PNG, so the result is re-encoded
to the original's format, the EXIF is carried across, and face boxes are scaled
if the size differs.

The photograph as it was is kept under originals/, mirroring the archive's own
shape.
"""
from __future__ import annotations

import base64
import binascii
import json
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

# The workshop repo, checked out beside this one. Overridable, and not on a
# deployed host at all.
PHOTO_AI_ROOT = Path(os.environ.get("PHOTO_AI_ROOT") or
                     Path(__file__).resolve().parents[3] / "workshop/services/visual-enhancement")
JOB_SCRIPT = "photo_job.py"

# Previews live under the photos root so the existing media route can serve
# them, in their own tree so they are never mistaken for archive files.
PREVIEW_DIR = "__restore"

DETECT_TIMEOUT_SECONDS = 120
VERSIONS = 3
CHOICE = re.compile(r"repaired|sharpened|(color|filled)\d{1,3}")
STEPS = ("repair", "sharpen", "color")   # always done in this order
FILL = "fill"                            # or this, on its own

# Where the pre-restoration photograph goes, mirroring the archive's own shape
# minus the "archive/" prefix: archive/1951/04/x.jpg -> originals/1951/04/x.jpg.
ORIGINALS_DIR = "originals"


class Busy(RuntimeError):
    """This photograph is already being worked on."""


def job_dir(photos_root: Path, rel_path: str) -> Path:
    """The folder holding one photograph's previews. Refuses to leave the
    preview tree, because this folder is deleted whole."""
    root = (photos_root / PREVIEW_DIR).resolve()
    folder = (root / f"{rel_path}.versions").resolve()
    if folder.parent == root.parent or not folder.is_relative_to(root):
        raise ValueError("not a photograph's path")
    return folder


def _command(*args) -> list[str]:
    python = PHOTO_AI_ROOT / "venv/bin/python"
    script = PHOTO_AI_ROOT / JOB_SCRIPT
    if not python.is_file() or not script.is_file():
        raise RuntimeError(f"The photo AI isn't installed at {PHOTO_AI_ROOT}.")
    return [str(python), str(script), *map(str, args)]


def _source(photos_root: Path, rel_path: str) -> Path:
    src = (photos_root / rel_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(rel_path)
    return src


def detect_marks(photos_root: Path, rel_path: str, *, damage=True, faces=False, tight=False) -> dict:
    """Mark likely damage in red and/or faces in green. Returns {damage, faces}:
    the paths of see-through PNGs, or None. tight: no margin around the faces,
    for filling a hole beside one. Doesn't use the graphics card."""
    src = _source(photos_root, rel_path)
    if job_status(photos_root, rel_path)["state"] == "running":
        raise Busy("This photo is already being worked on.")
    folder = job_dir(photos_root, rel_path)
    folder.mkdir(parents=True, exist_ok=True)
    command = _command("detect", src)
    if damage:
        command.append(str(folder / "marks.png"))
    if faces:
        command += ["--faces", str(folder / "faces.png")]
        if tight:
            command.append("--tight")
    try:
        subprocess.run(command, check=True, capture_output=True, timeout=DETECT_TIMEOUT_SECONDS)
    except subprocess.CalledProcessError as e:
        raise RuntimeError((e.stderr or b"").decode()[-400:] or "couldn't look at the photo") from e
    root = photos_root.resolve()
    return {"damage": str((folder / "marks.png").relative_to(root)) if damage else None,
            "faces": str((folder / "faces.png").relative_to(root)) if faces else None}


def _png(data_url: str) -> bytes:
    try:
        picture = base64.b64decode(data_url.removeprefix("data:image/png;base64,"), validate=True)
    except binascii.Error as e:
        raise ValueError("the marks aren't a picture") from e
    if not picture.startswith(b"\x89PNG"):
        raise ValueError("the marks aren't a PNG")
    return picture


def start_job(photos_root: Path, rel_path: str, *, steps: list[str], colors: str = "",
              marks: str | None = None, protect: str | None = None, text: str = "", more: bool = False) -> None:
    """Start making versions in the background; job_status() says how far it is.

    marks: the corrected damage, or the hole to fill, as a PNG data URL.
    protect: the same, for what sharpening must leave alone. text: what belongs
    in the hole. more: add color or filled versions to the ones already there
    instead of starting over.
    """
    fill = steps == [FILL]
    if not steps or not (fill or set(steps) <= set(STEPS)):
        raise ValueError("Choose what to do with the photo.")
    if fill and not more and not (marks and text.strip()):
        raise ValueError("Mark the missing piece, and say what belongs there.")
    if "sharpen" in steps and not more and not protect:
        raise ValueError("The faces have to be checked before sharpening.")
    src = _source(photos_root, rel_path)
    folder = job_dir(photos_root, rel_path)
    if job_status(photos_root, rel_path)["state"] == "running":
        raise Busy("This photo is already being worked on.")

    hole = folder / "marks.png", folder / "text.txt"
    if fill and more and not all(file.is_file() for file in hole):
        raise ValueError("The marks aren't there any more. Start again.")
    pictures = {name: _png(data) for name, data in (("marks", marks), ("protect", protect)) if data and not more}

    command = _command("run", src, folder, "--count", VERSIONS,
                       "--steps", *(steps if fill else ["color"] if more else [s for s in STEPS if s in steps]))
    if colors.strip():
        command.append(f"--colors={colors.strip()}")
    if not more:
        shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    for name, picture in pictures.items():
        (folder / f"{name}.png").write_bytes(picture)
        command += [f"--{name}", str(folder / f"{name}.png")]
    if fill:
        if more:
            command += ["--marks", str(hole[0])]
        else:
            hole[1].write_text(text.strip())   # for making more of the same
        command.append(f"--text={hole[1].read_text()}")

    # Written before the script gets going, so a look in between says
    # "running". The script replaces it with its own, pid included.
    (folder / "status.json").write_text(json.dumps(
        {"state": "running", "stage": "Getting ready", "error": None, "pid": None}))
    with open(folder / "job.log", "wb") as job_log:
        # Its own session, so it can be stopped whole, and an api reload
        # (uvicorn --reload) doesn't take it down halfway.
        subprocess.Popen(command, stdout=job_log, stderr=job_log, stdin=subprocess.DEVNULL,
                         start_new_session=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})


def _is_our_job(pid) -> bool:
    """Whether PID is (still) one of our jobs, and not a number since reused."""
    try:
        return JOB_SCRIPT in Path(f"/proc/{int(pid)}/cmdline").read_text()
    except (OSError, TypeError, ValueError):
        return False


def job_status(photos_root: Path, rel_path: str) -> dict:
    """{state: none|running|done|failed, stage, error, versions: [name, ...]}"""
    folder = job_dir(photos_root, rel_path)
    file = folder / "status.json"
    try:
        status = json.loads(file.read_text())
        age = time.time() - file.stat().st_mtime
    except (OSError, json.JSONDecodeError):
        return {"state": "none", "stage": "", "error": None, "versions": []}
    if status["state"] == "running":
        # The first seconds have no pid yet; after that, no process means it died.
        alive = _is_our_job(status["pid"]) if status["pid"] else age < 15
        if not alive:
            status.update(state="failed", error="It stopped unexpectedly. You can try again.")
    numbered = [p for kind in ("filled", "color")
                for p in sorted(folder.glob(f"{kind}*.png"), key=lambda p: int(p.stem.removeprefix(kind)))]
    names = [p.stem for p in (folder / "repaired.png", folder / "sharpened.png", *numbered) if p.is_file()]
    return {"state": status["state"], "stage": status["stage"], "error": status["error"], "versions": names}


def discard_versions(photos_root: Path, rel_path: str) -> None:
    """Stop any job and delete its previews. The photograph was never touched."""
    folder = job_dir(photos_root, rel_path)
    try:
        pid = json.loads((folder / "status.json").read_text())["pid"]
    except (OSError, json.JSONDecodeError, KeyError):
        pid = None
    if pid and _is_our_job(pid):
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        for _ in range(50):   # up to 5s, so it can't write into a deleted folder
            if not _is_our_job(pid):
                break
            time.sleep(0.1)
    shutil.rmtree(folder, ignore_errors=True)


def version_path(photos_root: Path, rel_path: str, choice: str) -> Path:
    if not CHOICE.fullmatch(choice):
        raise ValueError("no such version")
    return job_dir(photos_root, rel_path) / f"{choice}.png"


def tones(photos_root: Path, rel_path: str) -> dict | None:
    """What each contrast setting does to a sharpened picture, and the color
    made from it: {"0": [256 new values], ... "100": [...]}."""
    try:
        return json.loads((job_dir(photos_root, rel_path) / "tones.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None


def apply_version(photos_root: Path, rel_path: str, choice: str, *, was_repaired=False, contrast=50,
                  thumbs_root=None, cache_roots=None) -> dict:
    """Make the chosen version the photograph, and delete the other previews.

    Kept beside the original, so the viewer can switch between them: the chosen
    version, and the repaired and sharpened ones it was made from.

    contrast: for sharpened pictures and the color made from them: 0, 25, 50 (as previewed), 75 or 100.

    was_repaired: the photograph as it stands is a repair made before versions
    were kept; coloring it would otherwise lose that repair.
    """
    preview = version_path(photos_root, rel_path, choice)
    if not preview.is_file():
        raise FileNotFoundError("That version isn't there any more.")
    src = _source(photos_root, rel_path)
    original = preserve_original(photos_root, rel_path)
    old_size = _size(src)
    new_size = _size(preview)
    name = choice.rstrip("0123456789")

    curve = None
    if contrast != 50 and version_path(photos_root, rel_path, "sharpened").is_file():
        curve = (tones(photos_root, rel_path) or {}).get(str(contrast))
        if curve is None:
            raise ValueError("That contrast isn't available.")

    if (choice.startswith("color") and was_repaired and _is_gray(src)
            and not any(kept_path(photos_root, rel_path, n).is_file() for n in KEPT)
            and not version_path(photos_root, rel_path, "repaired").is_file()):
        _copy_with_faces(src, kept_path(photos_root, rel_path, "repaired"))
    for earlier in ("repaired", "sharpened")[:max(0, KEPT.index(name) - 1)]:
        made_from = version_path(photos_root, rel_path, earlier)
        if made_from.is_file():
            _keep_version(photos_root, rel_path, earlier, made_from, curve if earlier == "sharpened" else None)
    _keep_version(photos_root, rel_path, name, preview, None if name == "repaired" else curve)
    if name != "filled":   # which may have been made from any of them, so they all stay
        for later in KEPT[KEPT.index(name) + 1:]:
            forget_version(photos_root, rel_path, later)   # made from an earlier one of these

    _replace_pixels(kept_path(photos_root, rel_path, name), src)
    faces = _rescale_faces(src, new_size[0] / old_size[0], new_size[1] / old_size[1])
    _update_sidecar(src, *new_size)
    clear_caches(rel_path, thumbs_root, cache_roots)
    discard_versions(photos_root, rel_path)
    return {
        "width": new_size[0], "height": new_size[1], "version": int(src.stat().st_mtime),
        "faces_moved": faces, "original": original, "showing": name,
    }


# ── the kept versions ────────────────────────────────────────────────────────
# /photos/versions/{filled,repaired,sharpened,color}/<the photograph's whole path>, in the
# photograph's own format, each with the face boxes that match its pixels. The
# original is the third, under originals/ where every edit has always kept it.

VERSIONS_DIR = "versions"
KEPT = ("filled", "repaired", "sharpened", "color")   # in the order they are usually made


def kept_path(photos_root: Path, rel_path: str, name: str) -> Path:
    if name == "original":
        return original_path(photos_root, rel_path)
    if name not in KEPT:
        raise ValueError("no such version")
    return photos_root / VERSIONS_DIR / name / rel_path


def forget_version(photos_root: Path, rel_path: str, name: str) -> None:
    path = kept_path(photos_root, rel_path, name)
    path.unlink(missing_ok=True)
    _faces_file(path).unlink(missing_ok=True)


def kept_versions(photos_root: Path, rel_path: str) -> dict | None:
    """{showing, paths: {name: path}} when any of KEPT is kept.

    showing: which of them the photograph is now, found by comparing the files
    (a note of it could end up wrong); "edited" if it has been changed since.
    """
    src = photos_root / rel_path
    paths = {n: p for n in KEPT if (p := kept_path(photos_root, rel_path, n)).is_file()}
    if not paths:
        return None
    original = original_path(photos_root, rel_path)
    if original.is_file():
        paths = {"original": original, **paths}
    showing = next((n for n, p in paths.items() if _same(p, src)), None)
    if showing is None:
        # Going "back to original" removes the kept copy: the photograph is it.
        showing = "edited" if "original" in paths else "original"
        paths = {showing: src, **paths}
    return {"showing": showing, "paths": paths}


def show_version(photos_root: Path, rel_path: str, name: str, *,
                 thumbs_root=None, cache_roots=None) -> dict:
    """Make a kept version the photograph. All of them stay kept.

    Anything done to the photograph since (a crop, the light) is undone by
    this, as it is by going back to the original.
    """
    src = _source(photos_root, rel_path)
    target = kept_path(photos_root, rel_path, name)
    kept = kept_versions(photos_root, rel_path)
    if not kept or not target.is_file():
        raise FileNotFoundError("That version isn't kept for this photo.")
    preserve_original(photos_root, rel_path)

    # Versions of the same framing share the photograph's current boxes, which
    # may have been added to since. A sharpened one can be twice the size, so
    # they are scaled. Otherwise the ones kept with it are right.
    current = kept["paths"].get(kept["showing"])
    old_size, new_size = _size(src), _size(target)
    scale = new_size[0] / old_size[0], new_size[1] / old_size[1]
    same_shape = (kept["showing"] != "edited" and abs(scale[0] / scale[1] - 1) < 0.01
                  and (current == src or _same_boxes(_boxes(current), _boxes(target), scale)))
    _replace_pixels(target, src, keep_date=name == "original")
    size = new_size
    if same_shape or not _faces_file(target).is_file():
        _rescale_faces(src, *scale)
    else:
        shutil.copy2(_faces_file(target), _faces_file(src))
    if not same_shape:
        _recut_face_thumbs(photos_root, src)
    _update_sidecar(src, *size)
    clear_caches(rel_path, thumbs_root, cache_roots)
    return {"width": size[0], "height": size[1], "version": int(src.stat().st_mtime),
            "showing": name, "faces_replaced": not same_shape}


def _keep_version(photos_root: Path, rel_path: str, name: str, preview: Path, curve=None) -> None:
    """Keep a preview in the photograph's own format.

    Re-encoded rather than copied: the previews are PNG, and the archive
    identifies a photograph by its path — changing the extension would orphan
    the Media node, the sidecars and every face crop that points at it.

    curve: new values for the 256 tones, the same for red, green and blue.
    """
    from PIL import Image

    from app.services.rotate import JPEG_SUFFIXES, _clear_orientation

    src = photos_root / rel_path
    with Image.open(src) as im:
        exif, icc = im.info.get("exif"), im.info.get("icc_profile")
    params = {}
    if src.suffix.lower() in JPEG_SUFFIXES:
        # 97: this is the copy the archive keeps, and it has already been
        # through one lossy generation getting here.
        params.update(quality=97, optimize=True)
    if exif:
        # The previews have none of it, and the date, the place and the camera
        # are most of what makes a photograph findable.
        params["exif"] = _clear_orientation(exif)
    if icc:
        params["icc_profile"] = icc
    out = kept_path(photos_root, rel_path, name)
    out.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(preview) as im:
        picture = im.convert("RGB")
        (picture.point(curve * 3) if curve else picture).save(out, **params)
    _faces_file(out).unlink(missing_ok=True)
    if _faces_file(src).is_file():
        shutil.copy2(_faces_file(src), _faces_file(out))
        new, old = _size(out), _size(src)
        _rescale_faces(out, new[0] / old[0], new[1] / old[1])


def _copy_with_faces(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    if _faces_file(src).is_file():
        shutil.copy2(_faces_file(src), _faces_file(dst))


def _replace_pixels(new: Path, src: Path, *, keep_date=False) -> None:
    """Put NEW in SRC's place in one step, so a crash can't leave half a file.

    The original brings its own date back. Anything else gets the present one,
    which is what tells browsers the picture has changed.
    """
    draft = src.with_name(f".{src.name}.new")
    (shutil.copy2 if keep_date else shutil.copyfile)(new, draft)
    shutil.copymode(src, draft)
    os.replace(draft, src)


def _faces_file(path: Path) -> Path:
    return Path(str(path) + ".faces.json")


def _boxes(path: Path) -> list | None:
    try:
        faces = json.loads(_faces_file(path).read_text()).get("faces", [])
    except (OSError, json.JSONDecodeError):
        return None
    return [face.get("bbox") for face in faces]


def _same_boxes(a: list | None, b: list | None, scale) -> bool:
    """Whether A's boxes, scaled, are B's, give or take a rounding."""
    if not a or not b:
        return not a and not b
    factors = (*scale, *scale)
    return len(a) == len(b) and all(
        x == y or (x and y and all(abs(v * k - w) < 1 for v, k, w in zip(x, factors, y)))
        for x, y in zip(a, b))


def _size(path: Path) -> tuple[int, int]:
    """Width and height as seen, with the camera's rotation flag applied."""
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).size


def _is_gray(path: Path) -> bool:
    """Black and white or sepia: the same test the photo scripts use."""
    from PIL import Image, ImageStat
    with Image.open(path) as im:
        small = im.convert("RGB")
        small.thumbnail((600, 600))
        return max(ImageStat.Stat(small.convert("YCbCr")).stddev[1:]) < 6


def _same(a: Path, b: Path) -> bool:
    import filecmp
    return filecmp.cmp(a, b, shallow=False)


def clear_caches(rel_path: str, thumbs_root, cache_roots) -> None:
    from app.services.rotate import clear_derived_caches
    clear_derived_caches(rel_path, thumbs_root, cache_roots)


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
