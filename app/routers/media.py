import re
import subprocess
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response

from app.config import settings
from app.deps import can, require
from app.services import activity
from app.auth.scope import can_see

# Trees under photos_root that are NOT the photo archive: scrapbook pages,
# face crops, person avatars, place images, voice recordings. Each will answer
# to its own flag; everything else (archive/, originals/, and thumb/medium
# paths, which arrive with "archive/" stripped) is a photo. Listing the
# exceptions rather than the photo trees means a new tree is locked by default.
NOT_PHOTOS = frozenset({"heritage", "__faces", "__people", "__places", "voices"})


def _guard_photo(path: str, request: Request) -> None:
    """403 if PATH is an archive photo and the asker may not see photos."""
    if path.split("/", 1)[0] not in NOT_PHOTOS and not can(request, "CAN_VIEW_PHOTOS"):
        raise HTTPException(status_code=403, detail="Not allowed")


async def _guard_scope(path: str, request: Request) -> None:
    """404 if PATH is an archive photo outside their scope — for them it
    doesn't exist (app.auth.scope). Scrapbook pages, face crops and the like
    aren't photos in this sense."""
    if path.split("/", 1)[0] in NOT_PHOTOS or path.startswith(("__", "trash/")):
        return
    if not await can_see(request, path):
        raise HTTPException(status_code=404, detail="Not found")


def _guard_video(path: str, request: Request) -> None:
    """403 if PATH is a playable video and the asker may not play videos.

    Wherever the clip lives — archive or a biography's heritage film. Its
    poster is a .jpg, so the still stays visible under CAN_VIEW_PHOTOS.
    """
    if Path(path).suffix.lower() in VIDEO_EXTS and not can(request, "CAN_PLAY_VIDEOS"):
        raise HTTPException(status_code=403, detail="Not allowed")


def _guard_audio(path: str, request: Request) -> None:
    """403 if PATH is a sound recording and the asker may not play audio.

    Interviews, tapes, and the narration recorded over a scrapbook page. Its
    own flag (CAN_PLAY_AUDIO), not CAN_PLAY_VIDEOS: an interview is often more
    personal than any home movie, and who may hear one is a separate question.
    """
    if Path(path).suffix.lower() in AUDIO_EXTS and not can(request, "CAN_PLAY_AUDIO"):
        raise HTTPException(status_code=403, detail="Not allowed")

router = APIRouter(prefix="/media", tags=["media"])

# `immutable` was a promise these bytes never change, and it was false: a photo
# can be rotated, cropped or tone-adjusted in place and keeps its path. The API
# now puts each file's mtime in the URLs it hands out (see config.with_v), which
# covers every URL the API generates -- but the frontend also builds URLs itself
# for deep links, where it cannot know an mtime. So the header has to be honest
# too: cache freely, but check with us first.
#
# A revalidation is a conditional request answered by a 304 with no body, which
# is cheap; FileResponse supplies the ETag and Last-Modified that make it work.
# The week of blind caching was buying very little on a local archive and cost
# us a rotated photograph still showing its old orientation for seven days.
# See app issue #115.
CACHE_HEADERS = {"Cache-Control": "public, max-age=0, must-revalidate"}

def cached_file(path: Path, request: Request, media_type: str | None = None):
    """A FileResponse that answers conditional requests with 304.

    Starlette's FileResponse sets an ETag but never checks `If-None-Match`, so
    `must-revalidate` without this means every revalidation re-sends the whole
    image -- a 500-photo grid re-downloading megabytes on each visit. With it,
    an unchanged file costs an empty 304.

    The tag is the file's mtime and size, which is what changes when a photo is
    rotated, cropped or tone-adjusted in place. See app issue #115.
    """
    try:
        st = path.stat()
    except OSError:
        raise HTTPException(status_code=404, detail="Not found")
    etag = f'"{int(st.st_mtime)}-{st.st_size}"'
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={**CACHE_HEADERS, "ETag": etag})
    return FileResponse(path, media_type=media_type,
                        headers={**CACHE_HEADERS, "ETag": etag})


JPEG_EXTS = {".jpg", ".jpeg"}


def _jpeg_without_gps(path: Path, request: Request) -> Response:
    """The original JPEG with its GPS taken out (app.services.strip_gps).

    A different ETag from the full file, and `private`: the same URL serves
    two different bodies depending on who asks, so a shared cache must not
    hand one person's version to another, and someone who gains the flag
    must not be stuck with the stripped copy their browser kept.

    Thumbnails and medium sizes are re-encoded webp with no EXIF at all, so
    only originals need this. Videos and PNGs can carry a location too —
    not handled yet (AUTH-NOTES.md).
    """
    from app.services.strip_gps import strip_jpeg_gps
    try:
        st = path.stat()
    except OSError:
        raise HTTPException(status_code=404, detail="Not found")
    etag = f'"{int(st.st_mtime)}-{st.st_size}-nogps"'
    headers = {"Cache-Control": "private, max-age=0, must-revalidate", "ETag": etag}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    return Response(strip_jpeg_gps(path.read_bytes()), media_type="image/jpeg", headers=headers)


THUMBS_ROOT = settings.photos_root / "__thumbs"
# /photos is mounted read-only in container, so on-demand caches live in
# writable temp dirs. Lost on container restart — acceptable.
MEDIUM_ROOT = Path("/tmp/medium")
MEDIUM_MAX  = 1600  # longest edge in px
THUMB_FALLBACK_ROOT = Path("/tmp/thumbs")
THUMB_MAX = 600  # longest edge in px — matches workshop gen_thumbs.py, which pre-builds __thumbs
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".heic", ".heif", ".tif", ".tiff", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi"}
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}


@lru_cache(maxsize=8192)
def _probe_codec(path_str: str, mtime: int) -> str:
    try:
        return subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name", "-of", "csv=p=0", path_str],
            capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def _playable_type(path: Path) -> str | None:
    """Serve an H.264 .mov as video/mp4 so a browser will actually play it.

    An H.264/AAC stream in a QuickTime container is an MP4-compatible stream;
    only the label differs, and Chrome refuses video/quicktime outright. About
    two thirds of the 13k proxy-less .mov files in the archive are already
    H.264, so relabelling makes them play with no transcoding at all. HEVC and
    ProRes genuinely need a proxy and are left alone.

    Returning None means "let FileResponse guess", which is today's behaviour.
    """
    if path.suffix.lower() not in {".mov", ".m4v"}:
        return None
    try:
        mtime = int(path.stat().st_mtime)
    except OSError:
        return None
    return "video/mp4" if _probe_codec(str(path), mtime) == "h264" else None


def _srt_to_vtt(srt: str) -> str:
    # WebVTT = SRT with a header and '.' decimal separators in timestamps
    body = re.sub(r"(\d{2}:\d{2}:\d{2}),(\d{3})", r"\1.\2", srt)
    return "WEBVTT\n\n" + body


@router.get("/thumb/{path:path}")
async def serve_thumb(path: str, request: Request):
    _guard_photo(path, request)
    await _guard_scope(path, request)
    # Photo paths in DB are "archive/YYYY/MM/..." but thumbs omit the "archive/" prefix
    thumb_path = path.removeprefix("archive/")
    thumb = (THUMBS_ROOT / (thumb_path + ".webp")).resolve()
    try:
        thumb.relative_to(THUMBS_ROOT.resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="Forbidden")
    if thumb.exists():
        return cached_file(thumb, request, "image/webp")
    # A thumbnail cut on the fly earlier (see fallback 2) — served before
    # looking for the source, which may since have moved (to the trash).
    made = (THUMB_FALLBACK_ROOT / (thumb_path + ".webp")).resolve()
    if made.is_relative_to(THUMB_FALLBACK_ROOT.resolve()) and made.exists():
        return cached_file(made, request, "image/webp")

    # Resolve source under photos_root. Archive paths arrive with the
    # "archive/" prefix stripped (gallery convention); other trees like
    # "heritage/..." are passed through. Probe both.
    candidates = [settings.photos_root / path]
    if not path.startswith("archive/"):
        candidates.append(settings.photos_root / "archive" / path)
    # A deleted photo's file waits in trash/<its path> (Admin → Trash lists
    # it, and needs its thumbnail).
    candidates.append(settings.photos_root / "trash" / ("archive/" + thumb_path))
    src = next((c.resolve() for c in candidates if c.exists()), None)
    if src is not None:
        try:
            src.relative_to(settings.photos_root.resolve())
        except ValueError:
            raise HTTPException(status_code=403, detail="Forbidden")

    # Fallback 1: videos use the sibling "<video>.poster.jpg".
    if src is not None:
        poster = src.parent / (src.name + ".poster.jpg")
        if poster.exists():
            return cached_file(poster, request, "image/jpeg")

    # Fallback 2: image missing a webp thumb — generate on-demand, cache to /tmp.
    if src is not None and src.suffix.lower() in IMAGE_EXTS:
        cached = (THUMB_FALLBACK_ROOT / (thumb_path + ".webp")).resolve()
        try:
            cached.relative_to(THUMB_FALLBACK_ROOT.resolve())
        except ValueError:
            raise HTTPException(status_code=403, detail="Forbidden")
        if cached.exists():
            return cached_file(cached, request, "image/webp")
        from PIL import Image, ImageOps
        try:
            img = Image.open(src)
            img = ImageOps.exif_transpose(img)
            img.thumbnail((THUMB_MAX, THUMB_MAX), Image.LANCZOS)
            cached.parent.mkdir(parents=True, exist_ok=True)
            img.convert("RGB").save(cached, "WEBP", quality=80)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"thumb gen failed: {e}")
        return cached_file(cached, request, "image/webp")

    raise HTTPException(status_code=404, detail="Thumbnail not found")


@router.get("/vtt/{path:path}")
async def serve_vtt(path: str, request: Request):
    _guard_photo(path, request)
    await _guard_scope(path, request)
    _guard_video(path, request)
    _guard_audio(path, request)
    # path is the video (or recording's) path; the .srt sits next to it (video stem + .srt)
    video = (settings.photos_root / path).resolve()
    try:
        video.relative_to(settings.photos_root.resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="Forbidden")
    srt = video.with_suffix(".srt")
    if not srt.exists():
        raise HTTPException(status_code=404, detail="Subtitles not found")
    return Response(content=_srt_to_vtt(srt.read_text(encoding="utf-8")),
                    media_type="text/vtt")


@router.get("/medium/{path:path}")
async def serve_medium(path: str, request: Request):
    """Medium-res webp (longest edge MEDIUM_MAX). Generated on first request, cached on disk."""
    _guard_photo(path, request)
    await _guard_scope(path, request)
    src_rel = path.removeprefix("archive/")
    cached = (MEDIUM_ROOT / (src_rel + ".webp")).resolve()
    try:
        cached.relative_to(MEDIUM_ROOT.resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="Forbidden")
    if cached.exists():
        return cached_file(cached, request, "image/webp")

    src = (settings.photos_root / path).resolve()
    try:
        src.relative_to(settings.photos_root.resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="Forbidden")
    if not src.exists():
        raise HTTPException(status_code=404, detail="File not found")

    # A video has no pixels PIL can read. serve_thumb has always known to reach
    # for the sibling "<video>.poster.jpg"; this never did, so asking for a
    # video at medium size raised "cannot identify image file" and returned
    # 500. That is how an album whose first item is a video got a blank cover —
    # the small thumb worked, the larger one did not, and nothing said why.
    # Resize the poster rather than serving it whole: it is a full-resolution
    # frame, and the point of this endpoint is to not send that down the wire.
    if src.suffix.lower() in VIDEO_EXTS:
        poster = src.parent / (src.name + ".poster.jpg")
        if not poster.exists():
            raise HTTPException(status_code=404, detail="No poster for this video")
        src = poster

    from PIL import Image, ImageOps
    try:
        img = Image.open(src)
        img = ImageOps.exif_transpose(img)
        img.thumbnail((MEDIUM_MAX, MEDIUM_MAX), Image.LANCZOS)
        cached.parent.mkdir(parents=True, exist_ok=True)
        img.convert("RGB").save(cached, "WEBP", quality=85)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"resize failed: {e}")
    return cached_file(cached, request, "image/webp")



async def _archive_file(path: str, request: Request) -> Path:
    """The file at PATH, after the photo/video guards, never outside the archive."""
    _guard_photo(path, request)
    await _guard_scope(path, request)
    _guard_video(path, request)
    _guard_audio(path, request)
    full_path = settings.photos_root / path
    if not full_path.exists() or not full_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    try:
        full_path.resolve().relative_to(settings.photos_root.resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="Forbidden")
    return full_path


async def _taken(rel: str) -> str | None:
    """The archive's date for a photo (corrections included). A kept
    original (originals/…) or version (versions/…) shares its photo's date."""
    from app.db.neo4j import get_session
    path = "archive/" + rel.removeprefix("originals/") if rel.startswith("originals/") else rel
    if path.startswith("versions/"):      # versions/<which>/archive/…
        path = path.split("/", 2)[-1]
    try:
        async with get_session() as s:
            rec = await (await s.run("MATCH (m:Media {path: $p}) RETURN m.timestamp AS t", p=path)).single()
        return rec["t"] if rec else None
    except Exception:   # noqa: BLE001 — no graph, no date: the copy still works
        return None


async def _share_response(src: Path, rel: str, request: Request, attachment: bool) -> Response:
    """A share copy (app.services.share_copy): everything hidden removed.
    Private, with its own ETag — the same URL serves different bodies to
    different people, so no shared cache may hand one person's to another."""
    from fastapi.responses import FileResponse
    from app.services.share_copy import share_copy
    try:
        out = share_copy(src, rel, await _taken(rel))
    except Exception as e:   # noqa: BLE001 — an unreadable file, ffmpeg refusing
        raise HTTPException(status_code=415, detail=f"couldn't make a copy to share: {e}")
    st = out.stat()
    etag = f'"{int(st.st_mtime)}-{st.st_size}-share"'
    headers = {"Cache-Control": "private, max-age=0, must-revalidate", "ETag": etag}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    return FileResponse(out, headers=headers,
                        filename=Path(rel).name if attachment else None,
                        content_disposition_type="attachment" if attachment else "inline")


def _original_response(full_path: Path, rel: str, request: Request, attachment: bool) -> Response:
    """The real file — minus its GPS for someone who may not see exact spots."""
    from fastapi.responses import FileResponse
    if full_path.suffix.lower() in JPEG_EXTS and not can(request, "CAN_VIEW_EXACT_LOCATIONS"):
        r = _jpeg_without_gps(full_path, request)
        if attachment and r.status_code == 200:
            r.headers["Content-Disposition"] = f'attachment; filename="{Path(rel).name}"'
        return r
    if attachment:
        return FileResponse(full_path, filename=Path(rel).name, content_disposition_type="attachment")
    return cached_file(full_path, request)


@router.get("/download/original/{path:path}", dependencies=[require("CAN_DOWNLOAD_ORIGINALS")])
async def download_original(path: str, request: Request):
    """Download the original file, all its details intact (GPS aside, for
    someone without exact locations — privacy beats "original")."""
    r = _original_response(await _archive_file(path, request), path, request, attachment=True)
    if r.status_code == 200:
        await activity.record(request, "download_original", [path])
    return r


@router.get("/download/share/{path:path}", dependencies=[require("CAN_DOWNLOAD")])
async def download_share(path: str, request: Request):
    """Download a copy safe to pass on: upright, every hidden detail removed."""
    r = await _share_response(await _archive_file(path, request), path, request, attachment=True)
    if r.status_code == 200:
        await activity.record(request, "download_share", [path])
    return r


@router.get("/{path:path}")
async def serve_media(path: str, request: Request):
    full_path = await _archive_file(path, request)
    # Prefer a browser-playable H.264 proxy if one exists. HEVC/ProRes originals
    # don't play in most browsers. Proxies live in a parallel /photos/__web tree
    # (mirroring the original's path) so archive scanners / extractors never see
    # them. Generated by workshop/tools/make_web_proxies.py.
    media_type = None
    if full_path.suffix.lower() in VIDEO_EXTS:
        proxy = settings.photos_root / "__web" / Path(path).with_suffix(".web.mp4")
        if proxy.exists():
            full_path = proxy
        else:
            media_type = _playable_type(full_path)
    # Same idea for sound: an interview recorder writes uncompressed WAV, about
    # 600 MB an hour, which is a long wait over the tunnel before the first
    # word. workshop's audio importer leaves an AAC copy beside it in __web.
    elif full_path.suffix.lower() in AUDIO_EXTS:
        proxy = settings.photos_root / "__web" / Path(path).with_suffix(".web.m4a")
        if proxy.exists():
            full_path = proxy
    # Viewing without CAN_DOWNLOAD_ORIGINALS shows a share copy, so saving
    # what's on screen gives no more than "Download to share" would.
    # Text files (transcripts and the like) are passed through as they are.
    if full_path.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS and not can(request, "CAN_DOWNLOAD_ORIGINALS"):
        return await _share_response(full_path, path, request, attachment=False)
    if full_path.suffix.lower() in JPEG_EXTS and not can(request, "CAN_VIEW_EXACT_LOCATIONS"):
        return _jpeg_without_gps(full_path, request)
    return cached_file(full_path, request, media_type)
