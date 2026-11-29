"""Download original vs download to share — and viewing without originals
shows the share copy, so right-click "Save image as…" gives no more."""
import io

import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

import app.middleware.session as session_mod
import app.services.share_copy as share
from app.config import settings
from app.main import app


@pytest.fixture(autouse=True)
def _no_activity_db(monkeypatch):
    """Downloads note themselves in the users DB; there is none here."""
    from app.services import activity
    monkeypatch.setattr(activity, "_insert", lambda *a: None)


def _as(monkeypatch, ents):
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: {
        "id": "u1", "email": "x@example.com", "is_owner": False, "person_id": "p1",
        "grants": {"everything"}, "entitlements": {"CAN_VIEW_PHOTOS": "all", **ents}})


async def _get(path):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        return await c.get(path)


@pytest.fixture
def photo(tmp_path, monkeypatch):
    """A portrait phone photo stored landscape with orientation 6, carrying
    a camera model and GPS."""
    monkeypatch.setattr(settings, "photos_root", tmp_path / "photos")
    monkeypatch.setattr(share, "SHARE_ROOT", tmp_path / "share")
    img, exif, buf = Image.new("RGB", (40, 20), (200, 50, 50)), Image.Exif(), io.BytesIO()
    exif[0x0112] = 6                       # rotate 90° to display
    exif[0x0110] = "iPhone 13"
    exif.get_ifd(0x8825).update({1: "N", 2: (42.0, 48.0, 58.0)})
    img.save(buf, "JPEG", exif=exif)
    f = tmp_path / "photos" / "archive" / "a.jpg"
    f.parent.mkdir(parents=True)
    f.write_bytes(buf.getvalue())
    return buf.getvalue()


async def test_the_share_copy_is_upright_and_says_nothing(photo, monkeypatch):
    _as(monkeypatch, {"CAN_DOWNLOAD": None})
    r = await _get("/media/download/share/archive/a.jpg")
    assert r.status_code == 200 and 'attachment; filename="a.jpg"' in r.headers["content-disposition"]
    im = Image.open(io.BytesIO(r.content))
    assert im.size == (20, 40)                    # turned upright
    exif = im.getexif()
    assert 0x0110 not in exif and 0x0112 not in exif and not exif.get_ifd(0x8825)  # no camera/orientation/GPS


async def test_the_original_is_the_real_file(photo, monkeypatch):
    _as(monkeypatch, {"CAN_DOWNLOAD_ORIGINALS": None, "CAN_VIEW_EXACT_LOCATIONS": "all"})
    r = await _get("/media/download/original/archive/a.jpg")
    assert r.status_code == 200 and r.content == photo
    assert "attachment" in r.headers["content-disposition"]


async def test_an_original_still_loses_its_gps_without_exact_locations(photo, monkeypatch):
    _as(monkeypatch, {"CAN_DOWNLOAD_ORIGINALS": None})
    r = await _get("/media/download/original/archive/a.jpg")
    exif = Image.open(io.BytesIO(r.content)).getexif()
    assert exif[0x0110] == "iPhone 13" and not exif.get_ifd(0x8825)
    assert "attachment" in r.headers["content-disposition"]


@pytest.mark.parametrize("path,flag", [
    ("/media/download/share/archive/a.jpg", "CAN_DOWNLOAD"),
    ("/media/download/original/archive/a.jpg", "CAN_DOWNLOAD_ORIGINALS"),
])
async def test_each_download_needs_its_flag(photo, monkeypatch, path, flag):
    _as(monkeypatch, {})
    assert (await _get(path)).status_code == 403


async def test_viewing_without_originals_shows_the_share_copy(photo, monkeypatch):
    _as(monkeypatch, {})
    r = await _get("/media/archive/a.jpg")
    assert r.status_code == 200 and r.headers["etag"].endswith('-share"')
    assert not Image.open(io.BytesIO(r.content)).getexif().get_ifd(0x8825)


async def test_viewing_with_originals_shows_the_real_thing(photo, monkeypatch):
    _as(monkeypatch, {"CAN_DOWNLOAD_ORIGINALS": None, "CAN_VIEW_EXACT_LOCATIONS": "all"})
    assert (await _get("/media/archive/a.jpg")).content == photo


async def _zip(kind):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        return await c.post("/gallery/download", json={"paths": ["archive/a.jpg"], "kind": kind})


async def test_a_zip_of_share_copies(photo, monkeypatch):
    import zipfile
    _as(monkeypatch, {"CAN_DOWNLOAD": None})
    r = await _zip("share")
    data = zipfile.ZipFile(io.BytesIO(r.content)).read("a.jpg")
    assert not Image.open(io.BytesIO(data)).getexif().get_ifd(0x8825)


async def test_a_zip_of_originals_loses_gps_without_exact_locations(photo, monkeypatch):
    import zipfile
    _as(monkeypatch, {"CAN_DOWNLOAD_ORIGINALS": None})
    data = zipfile.ZipFile(io.BytesIO((await _zip("original")).content)).read("a.jpg")
    exif = Image.open(io.BytesIO(data)).getexif()
    assert exif[0x0110] == "iPhone 13" and not exif.get_ifd(0x8825)


@pytest.mark.parametrize("kind,flag", [("share", "CAN_DOWNLOAD"), ("original", "CAN_DOWNLOAD_ORIGINALS")])
async def test_each_zip_needs_its_flag(photo, monkeypatch, kind, flag):
    _as(monkeypatch, {})
    assert (await _zip(kind)).status_code == 403



def test_the_share_copy_keeps_the_archives_date_and_nothing_else(tmp_path, monkeypatch):
    """Stephen: "date should stay" — the archive's date (corrections and all),
    written as the date taken; camera and GPS still gone."""
    from pathlib import Path
    monkeypatch.setattr(share, "SHARE_ROOT", tmp_path / "share")
    img, exif = Image.new("RGB", (40, 20)), Image.Exif()
    exif[0x0110] = "iPhone 13"
    exif.get_ifd(0x8769)[0x9003] = "2019:01:01 00:00:00"          # the camera's (wrong) date
    exif.get_ifd(0x8825).update({1: "N", 2: (42.0, 48.0, 58.0)})
    src = tmp_path / "a.jpg"
    img.save(src, "JPEG", exif=exif)
    out = share.share_copy(src, "archive/a.jpg", "1998-06-01T14:30:00-04:00")
    got = Image.open(out).getexif()
    assert got.get_ifd(0x8769)[0x9003] == "1998:06:01 14:30:00"
    assert got.get_ifd(0x8769)[0x9011] == "-04:00"
    assert 0x0110 not in got and not got.get_ifd(0x8825)
    # A corrected date makes a fresh copy rather than serving the old one.
    again = share.share_copy(src, "archive/a.jpg", "2001-01-01T00:00:00")
    assert again != out and Image.open(again).getexif().get_ifd(0x8769)[0x9003] == "2001:01:01 00:00:00"


async def test_downloads_are_noted_in_activity(photo, monkeypatch):
    from app.services import activity
    noted = []
    monkeypatch.setattr(activity, "_insert", lambda *a: noted.append(a))
    _as(monkeypatch, {"CAN_DOWNLOAD": None, "CAN_DOWNLOAD_ORIGINALS": None})
    await _get("/media/download/share/archive/a.jpg")
    await _get("/media/download/original/archive/a.jpg")
    await _zip("share")
    assert [(n[0], n[2], n[3], n[4]) for n in noted] == [
        ("u1", "download_share", ["archive/a.jpg"], None),
        ("u1", "download_original", ["archive/a.jpg"], None),
        ("u1", "download_share", ["archive/a.jpg"], {"zip": True}),
    ]


async def test_a_download_still_works_if_the_note_fails(photo, monkeypatch):
    from app.services import activity

    def boom(*a):
        raise RuntimeError("users db down")
    monkeypatch.setattr(activity, "_insert", boom)
    _as(monkeypatch, {"CAN_DOWNLOAD": None})
    assert (await _get("/media/download/share/archive/a.jpg")).status_code == 200
