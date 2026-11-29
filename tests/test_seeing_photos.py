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
            "person_id": "p1", "entitlements": entitlements}
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: dict(user))


async def _get(path):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        return await c.get(path)


@pytest.fixture
def no_photos(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "photos_root", tmp_path)
    _as(monkeypatch, {"CAN_OPEN_PEOPLE": None})


@pytest.fixture
def photos(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "photos_root", tmp_path)
    _as(monkeypatch, {"CAN_VIEW_PHOTOS": "all"})


class _Req:
    def __init__(self, user):
        self.state = type("S", (), {"user": user})()


def test_can_is_default_deny_for_a_session_and_open_without_one():
    assert can(_Req({"entitlements": {"CAN_VIEW_PHOTOS": "all"}}), "CAN_VIEW_PHOTOS")
    assert not can(_Req({"entitlements": {}}), "CAN_VIEW_PHOTOS")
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
    "/media/__people/p1.jpg", "/media/voices/patty.m4a",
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
