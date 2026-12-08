"""The "Seeing photos" entitlements, enforced. CAN_VIEW_PHOTOS first:

A signed-in person without the flag gets 403 from the gallery and from every
archive photo file (thumb, medium, full size, subtitles), and an empty photo
list on a person page — the page still opens, the pictures don't. Scrapbook
pages, face crops and avatars are other trees with their own flags to come,
so they are untouched here. Not signed in (Cloudflare / local dev) behaves as
before, until Access is switched off.

The session lookup is faked: these tests are about the gate, not the database.
"""
import pytest
from httpx import ASGITransport, AsyncClient

import app.middleware.session as session_mod
from app.config import settings
from app.deps import can
from app.main import app


def _as(monkeypatch, entitlements):
    """Every request carries a session for a user holding exactly ENTITLEMENTS."""
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    user = {"id": "u1", "email": "someone@example.com", "is_owner": False,
            "person_id": "p1", "grants": {"everything"}, "entitlements": entitlements}
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: dict(user))


async def _get(path):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        return await c.get(path)


@pytest.fixture
def no_photos(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "photos_root", tmp_path)
    _as(monkeypatch, {"CAN_OPEN_PEOPLE": None, "CAN_VIEW_PEOPLE": "all"})


@pytest.fixture
def photos(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "photos_root", tmp_path)
    _as(monkeypatch, {"CAN_VIEW_PHOTOS": "all"})


class _Req:
    def __init__(self, user):
        self.state = type("S", (), {"user": user})()


def test_can_is_default_deny_for_a_session_and_open_without_one():
    assert can(_Req({"grants": {"everything"}, "entitlements": {"CAN_VIEW_PHOTOS": "all"}}), "CAN_VIEW_PHOTOS")
    assert not can(_Req({"grants": {"everything"}, "entitlements": {}}), "CAN_VIEW_PHOTOS")
    assert not can(_Req({}), "CAN_VIEW_PHOTOS")          # never worked out = nothing
    assert can(_Req(None), "CAN_VIEW_PHOTOS")            # the old, pre-release world


@pytest.mark.parametrize("path", [
    "/gallery", "/gallery/years", "/gallery/detail?path=archive/2020/01/a.jpg",
    "/media/thumb/2020/01/a.jpg", "/media/medium/archive/2020/01/a.jpg",
    "/media/archive/2020/01/a.jpg", "/media/originals/2020/01/a.jpg",
    "/media/vtt/archive/2020/01/clip.mov",
])
async def test_without_the_flag_photos_are_refused(no_photos, path):
    assert (await _get(path)).status_code == 403


@pytest.mark.parametrize("path", [
    "/media/thumb/2020/01/a.jpg", "/media/archive/2020/01/a.jpg",
])
async def test_with_the_flag_the_gate_lets_them_through(photos, path):
    # Nothing on disk, so the handler's own 404 proves the gate opened.
    assert (await _get(path)).status_code == 404


@pytest.mark.parametrize("path", [
    "/media/heritage/young/baby-book/p1.jpg", "/media/__faces/crops/x.jpg",
    "/media/__people/p1.jpg", "/media/voices/transcripts/patty.txt",
])
async def test_other_trees_are_not_photos(no_photos, path):
    assert (await _get(path)).status_code == 404


async def test_a_person_page_opens_with_no_photographs(no_photos):
    r = await _get("/people/p1/photos")
    assert r.status_code == 200 and r.json() == {"total": 0, "paths": []}


# ── CAN_PLAY_VIDEOS ────────────────────────────────────────────────────────
# The clip itself and its subtitles are refused; its poster (a .jpg) is not,
# so the still keeps showing for someone who may see photos.

@pytest.fixture
def photos_no_videos(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "photos_root", tmp_path)
    _as(monkeypatch, {"CAN_VIEW_PHOTOS": "all"})


@pytest.mark.parametrize("path", [
    "/media/archive/2020/01/clip.mov", "/media/archive/2020/01/clip.MP4",
    "/media/heritage/young/reels/reel-3.mp4", "/media/vtt/archive/2020/01/clip.mov",
])
async def test_without_videos_the_clip_is_refused(photos_no_videos, path):
    assert (await _get(path)).status_code == 403


async def test_without_videos_the_poster_still_shows(photos_no_videos):
    assert (await _get("/media/archive/2020/01/clip.mov.poster.jpg")).status_code == 404


async def test_with_videos_the_clip_gets_through(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "photos_root", tmp_path)
    _as(monkeypatch, {"CAN_VIEW_PHOTOS": "all", "CAN_PLAY_VIDEOS": "all"})
    assert (await _get("/media/archive/2020/01/clip.mov")).status_code == 404


# ── CAN_PLAY_AUDIO ─────────────────────────────────────────────────────────
# Interviews and tapes, and their transcripts, answer to their own flag;
# CAN_PLAY_VIDEOS does not open them. The recording's title card (a .jpg)
# stays visible.

@pytest.mark.parametrize("path", [
    "/media/heritage/young/interview/talk.WAV", "/media/heritage/young/interview/talk.m4a",
    "/media/vtt/heritage/young/interview/talk.wav",
])
async def test_without_audio_the_recording_is_refused(monkeypatch, tmp_path, path):
    monkeypatch.setattr(settings, "photos_root", tmp_path)
    _as(monkeypatch, {"CAN_VIEW_PHOTOS": "all", "CAN_PLAY_VIDEOS": "all"})
    assert (await _get(path)).status_code == 403


async def test_without_audio_the_title_card_still_shows(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "photos_root", tmp_path)
    _as(monkeypatch, {"CAN_VIEW_PHOTOS": "all"})
    assert (await _get("/media/heritage/young/interview/talk.wav.poster.jpg")).status_code == 404


async def test_with_audio_the_web_copy_is_served(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "photos_root", tmp_path)
    _as(monkeypatch, {"CAN_PLAY_AUDIO": "all"})
    (tmp_path / "heritage/young/interview").mkdir(parents=True)
    (tmp_path / "heritage/young/interview/talk.wav").write_bytes(b"RIFF" + b"0" * 64)
    (tmp_path / "__web/heritage/young/interview").mkdir(parents=True)
    (tmp_path / "__web/heritage/young/interview/talk.web.m4a").write_bytes(b"small")
    r = await _get("/media/heritage/young/interview/talk.wav")
    assert r.status_code == 200 and r.content == b"small"


# ── CAN_VIEW_PHOTO_INFO ────────────────────────────────────────────────────
# Camera, settings, the file's particulars and processing notes come out of
# the detail payload; width and height stay because face boxes need them.

import app.routers.gallery as gallery_mod

DETAIL = {
    "path": "archive/2020/01/a.jpg", "filename": "a.jpg", "description": "Lake day",
    "sidecar": {"location": {"primary": {"latitude": 1.0}}},
    "camera": {"make": "Apple"}, "settings": {"iso": 50}, "processing": {"processor": "x"},
    "readiness": {"score": 3}, "file": {"size": 10},
    "media": {"width": 4, "height": 3, "format": "jpeg", "megapixels": 12, "dominantColor": "#fff"},
}


@pytest.fixture
def detail(monkeypatch):
    async def fake(path):
        import copy
        return copy.deepcopy(DETAIL)
    monkeypatch.setattr(gallery_mod, "_media_detail", fake)


async def test_without_photo_info_the_detail_is_trimmed(detail, monkeypatch):
    _as(monkeypatch, {"CAN_VIEW_PHOTOS": "all"})
    d = (await _get("/gallery/detail?path=archive/2020/01/a.jpg")).json()
    for k in ("camera", "settings", "processing", "readiness", "file", "filename", "sidecar"):
        assert k not in d, k
    assert d["media"] == {"width": 4, "height": 3}
    assert d["description"] == "Lake day"


async def test_with_photo_info_it_all_comes_back_but_the_raw_sidecar(detail, monkeypatch):
    _as(monkeypatch, {"CAN_VIEW_PHOTOS": "all", "CAN_VIEW_PHOTO_INFO": "all"})
    d = (await _get("/gallery/detail?path=archive/2020/01/a.jpg")).json()
    assert d["camera"] == {"make": "Apple"} and d["media"]["format"] == "jpeg"
    assert "sidecar" not in d      # nothing reads it; it carried GPS for anyone


async def test_without_photo_info_the_camera_list_is_refused(monkeypatch):
    _as(monkeypatch, {"CAN_VIEW_PHOTOS": "all"})
    assert (await _get("/gallery/cameras")).status_code == 403


# ── CAN_VIEW_EXACT_LOCATIONS ───────────────────────────────────────────────
# The town, not the house: coordinates and anything as precise leave the
# detail payload, and map pins are blurred to about a kilometre.

from contextlib import asynccontextmanager

import app.routers.people as people_mod
import app.routers.places as places_mod
from app.deps import coarse

DETAIL["location"] = {
    "latitude": 42.816331, "longitude": -71.064021, "altitude_m": 54, "accuracy": 5,
    "postal_code": "03865", "landmark": "Corliss Hill", "landmarks": [{"name": "Kenoza Lake"}],
    "city": "Plaistow", "state": "NH", "county": "Rockingham", "timezone": "America/New_York",
}


def _graph_returning(monkeypatch, module, rows):
    class Result:
        async def data(self): return rows

    class Session:
        async def run(self, *a, **k): return Result()

    @asynccontextmanager
    async def fake():
        yield Session()
    monkeypatch.setattr(module, "get_session", fake)


ROWS = [{"lat": 42.816331, "lng": -71.064021, "path": "archive/2026/11/a.jpg"}]


def test_coarse_is_about_a_kilometre():
    assert coarse(42.816331) == 42.82 and coarse(-71.064021) == -71.06 and coarse(None) is None


async def test_without_exact_locations_the_detail_keeps_only_the_town(detail, monkeypatch):
    _as(monkeypatch, {"CAN_VIEW_PHOTOS": "all"})
    loc = (await _get("/gallery/detail?path=archive/2020/01/a.jpg")).json()["location"]
    assert loc == {"city": "Plaistow", "state": "NH", "county": "Rockingham",
                   "timezone": "America/New_York"}


async def test_with_exact_locations_the_detail_keeps_the_spot(detail, monkeypatch):
    _as(monkeypatch, {"CAN_VIEW_PHOTOS": "all", "CAN_VIEW_EXACT_LOCATIONS": "all"})
    loc = (await _get("/gallery/detail?path=archive/2020/01/a.jpg")).json()["location"]
    assert loc["latitude"] == 42.816331 and loc["landmarks"] == [{"name": "Kenoza Lake"}]


@pytest.mark.parametrize("module,path", [
    (places_mod, "/places/points"), (people_mod, "/people/p1/travel/points"),
])
async def test_map_pins_are_blurred_without_exact_locations(monkeypatch, module, path):
    _graph_returning(monkeypatch, module, ROWS)
    seeing = {"CAN_VIEW_PHOTOS": "all", "CAN_VIEW_MAP": None, "CAN_VIEW_PEOPLE": "all", "CAN_VIEW_TRAVEL": "all"}
    _as(monkeypatch, seeing)
    assert (await _get(path)).json()["points"] == [[42.82, -71.06, "archive/2026/11/a.jpg"]]
    _as(monkeypatch, {**seeing, "CAN_VIEW_EXACT_LOCATIONS": "all"})
    assert (await _get(path)).json()["points"] == [[42.816331, -71.064021, "archive/2026/11/a.jpg"]]


async def test_the_familys_named_places_need_exact_locations(monkeypatch):
    _as(monkeypatch, {"CAN_VIEW_PHOTOS": "all"})
    assert (await _get("/gallery/place-shortcuts")).status_code == 403


async def test_the_original_jpeg_loses_its_gps_without_exact_locations(monkeypatch, tmp_path):
    import io
    from PIL import Image
    monkeypatch.setattr(settings, "photos_root", tmp_path)
    img, exif, buf = Image.new("RGB", (8, 8)), Image.Exif(), io.BytesIO()
    exif.get_ifd(0x8825).update({1: "N", 2: (42.0, 48.0, 58.0)})
    img.save(buf, "JPEG", exif=exif)
    (tmp_path / "archive").mkdir()
    (tmp_path / "archive" / "a.jpg").write_bytes(buf.getvalue())

    # With originals but not exact locations: the real file, minus its GPS.
    _as(monkeypatch, {"CAN_VIEW_PHOTOS": "all", "CAN_DOWNLOAD_ORIGINALS": None})
    r = await _get("/media/archive/a.jpg")
    assert r.status_code == 200 and r.headers["etag"].endswith('-nogps"')
    assert "private" in r.headers["cache-control"]
    assert not Image.open(io.BytesIO(r.content)).getexif().get_ifd(0x8825)

    _as(monkeypatch, {"CAN_VIEW_PHOTOS": "all", "CAN_VIEW_EXACT_LOCATIONS": "all",
                      "CAN_DOWNLOAD_ORIGINALS": None})
    r = await _get("/media/archive/a.jpg")
    assert r.content == buf.getvalue()


# ── CAN_VIEW_MAP ───────────────────────────────────────────────────────────
# No map at all — the Places page and a person's Travel tab are both maps.

@pytest.mark.parametrize("path", ["/places/points", "/people/p1/travel/points"])
async def test_without_the_map_the_pins_are_refused(monkeypatch, path):
    _as(monkeypatch, {"CAN_VIEW_PHOTOS": "all", "CAN_VIEW_EXACT_LOCATIONS": "all"})
    assert (await _get(path)).status_code == 403


# ── CAN_VIEW_FACES ─────────────────────────────────────────────────────────
# Who is in the photo, and where, comes out of the detail payload.

DETAIL.update(
    people=[{"id": "p9", "name": "Cayce", "bbox": [1, 2, 3, 4]}],
    unidentified=[{"face_index": 2, "bbox": [5, 6, 7, 8], "suggestion": {"name": "Henry"}}],
    dismissed=[{"face_index": 3}], face_count=3,
)


async def test_without_faces_nobody_is_named_or_placed(detail, monkeypatch):
    _as(monkeypatch, {"CAN_VIEW_PHOTOS": "all"})
    d = (await _get("/gallery/detail?path=archive/2020/01/a.jpg")).json()
    assert d["people"] == [] and d["unidentified"] == [] and d["dismissed"] == []
    assert d["face_count"] is None
    assert "Cayce" not in str(d) and "Henry" not in str(d)


async def test_with_faces_they_come_back(detail, monkeypatch):
    _as(monkeypatch, {"CAN_VIEW_PHOTOS": "all", "CAN_VIEW_FACES": "all"})
    d = (await _get("/gallery/detail?path=archive/2020/01/a.jpg")).json()
    assert d["people"][0]["name"] == "Cayce" and d["face_count"] == 3


# ── The old LLM search (removed 2026-12-08) ───────────────────────────────

async def test_the_old_question_endpoint_is_gone(monkeypatch):
    _as(monkeypatch, {"CAN_VIEW_PHOTOS": "all", "CAN_SEARCH": "all"})
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        r = await c.post("/search", json={"q": "Henry at the lake"})
    assert r.status_code in (403, 404, 405)
