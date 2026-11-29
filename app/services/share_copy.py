"""A copy of a photo or video safe to hand to anyone.

What "Download to share" gives, and what the lightbox shows to someone
without CAN_DOWNLOAD_ORIGINALS (so right-click "Save image as…" gives no more
than the share button would).

  * Pictures: turned upright (the EXIF orientation is baked into the pixels,
    so it doesn't arrive sideways once the EXIF is gone) and re-saved with no
    hidden details — no camera, no GPS, no XMP — except the date it was
    taken. The colour profile stays: it's how the colours are meant to look.
  * Videos: the container's metadata removed (QuickTime keeps GPS there),
    streams copied untouched — no re-encode, so it's quick — and the
    creation date written back.

The date is the ARCHIVE's (the graph timestamp, corrections included), not
whatever the camera wrote; Stephen: "date should stay". A fuzzy date is
written as its stand-in (a year-only date as Jan 1), the archive's rule.

Made once per file version and kept under SHARE_ROOT, keyed by the file's
mtime, so an edited photo gets a fresh copy.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

SHARE_ROOT = Path("/tmp/share")
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi"}
PASS_THROUGH = {".gif"}          # nothing personal in a GIF worth re-encoding for


def share_copy(src: Path, rel: str, taken: str | None = None) -> Path:
    """The share copy of SRC (its archive path REL) carrying TAKEN (an ISO
    timestamp) as its date, made if not yet made. A corrected date makes a
    new copy: the date is part of the name it's kept under."""
    import hashlib
    st = src.stat()
    stamp = hashlib.sha1((taken or "").encode()).hexdigest()[:8]
    out = SHARE_ROOT / f"{rel}.{int(st.st_mtime)}-{st.st_size}-{stamp}{src.suffix.lower()}"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    suffix = src.suffix.lower()
    try:
        when = _parse(taken)
        if suffix in VIDEO_EXTS:
            _strip_video(src, tmp, when)
        elif suffix in PASS_THROUGH:
            shutil.copyfile(src, tmp)
        else:
            _strip_picture(src, tmp, suffix, when)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def _parse(taken: str | None):
    from datetime import datetime
    if not taken:
        return None
    try:
        return datetime.fromisoformat(taken.replace("Z", "+00:00"))
    except ValueError:
        return None


def _date_only_exif(when):
    """A brand-new EXIF block holding nothing but the date taken."""
    from PIL import Image
    exif = Image.Exif()
    if when is None:
        return exif
    stamp = when.strftime("%Y:%m:%d %H:%M:%S")
    exif[0x0132] = stamp                                   # DateTime
    sub = exif.get_ifd(0x8769)
    sub[0x9003] = stamp                                    # DateTimeOriginal
    sub[0x9004] = stamp                                    # DateTimeDigitized
    # The archive writes most times with a "Z" although they are local times
    # (one time zone for the whole archive), so a zero offset says nothing
    # true — writing "+00:00" would make apps shift the hour. Real offsets go in.
    if when.utcoffset():
        mins = int(when.utcoffset().total_seconds() // 60)
        sub[0x9011] = f"{'+' if mins >= 0 else '-'}{abs(mins) // 60:02d}:{abs(mins) % 60:02d}"
    return exif


def _strip_picture(src: Path, out: Path, suffix: str, when=None) -> None:
    from PIL import Image, ImageOps

    with Image.open(src) as im:
        icc = im.info.get("icc_profile")
        upright = ImageOps.exif_transpose(im)
        fmt = {".png": "PNG", ".webp": "WEBP"}.get(suffix, "JPEG")
        params = {"icc_profile": icc} if icc else {}
        if fmt == "JPEG":
            upright = upright.convert("RGB")
            params.update(quality=92, optimize=True)
        if fmt in ("JPEG", "WEBP", "PNG") and when is not None:
            params["exif"] = _date_only_exif(when).tobytes()
        upright.save(out, fmt, **params)


def _strip_video(src: Path, out: Path, when=None) -> None:
    from datetime import timezone
    # Video creation_time is UTC by definition; a real offset converts, a
    # naive or "Z" time is taken as written.
    if when is not None and when.utcoffset():
        when = when.astimezone(timezone.utc)
    date = ["-metadata", "creation_time=" + when.strftime("%Y-%m-%dT%H:%M:%S.000000Z")] if when else []
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(src),
         "-map", "0", "-c", "copy",
         "-map_metadata", "-1", "-map_metadata:s:v", "-1", "-map_metadata:s:a", "-1",
         "-map_chapters", "-1", "-fflags", "+bitexact", *date,
         "-f", {".mov": "mov", ".m4v": "mp4", ".avi": "avi"}.get(src.suffix.lower(), "mp4"),
         str(out)],
        check=True, capture_output=True, timeout=300,
    )
