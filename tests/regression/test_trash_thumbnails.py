"""regression(2026-11-29): a deleted photo showed no thumbnail in Admin →
Trash. Its pre-made thumbnail had been cleared by an earlier edit, and the
on-the-fly fallback looked for the source only in the archive — but delete
had moved it to trash/. The fallback cache wasn't checked without a source
either."""
import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

import app.routers.media as media
from app.config import settings
from app.main import app


@pytest.fixture
def roots(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "photos_root", tmp_path)
    monkeypatch.setattr(media, "THUMBS_ROOT", tmp_path / "__thumbs")
    monkeypatch.setattr(media, "THUMB_FALLBACK_ROOT", tmp_path / "tmpthumbs")
    return tmp_path


async def _get(path):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
        return await c.get(path)


async def test_a_trashed_photo_still_has_a_thumbnail(roots):
    f = roots / "trash" / "archive" / "2026" / "11" / "a.jpg"
    f.parent.mkdir(parents=True)
    Image.new("RGB", (800, 600)).save(f, "JPEG")
    r = await _get("/media/thumb/2026/11/a.jpg")
    assert r.status_code == 200 and r.headers["content-type"] == "image/webp"


async def test_a_cut_thumbnail_is_served_even_without_its_source(roots):
    made = roots / "tmpthumbs" / "2026" / "11" / "b.jpg.webp"
    made.parent.mkdir(parents=True)
    Image.new("RGB", (60, 40)).save(made, "WEBP")
    assert (await _get("/media/thumb/2026/11/b.jpg")).status_code == 200
