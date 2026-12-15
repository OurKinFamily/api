"""Picture edits for other accounts: each checked by its own flag. The write
gate lets a signed-in user try them; the endpoint itself refuses without
the flag (detail "Not allowed", not the gate's "read-only")."""
import pytest
from httpx import ASGITransport, AsyncClient

import app.middleware.session as session_mod
from app.config import settings
from app.main import app

EDITS = [
    ("POST", "/gallery/media/rotate?path=a.jpg", "CAN_ROTATE"),
    ("POST", "/gallery/media/crop?path=a.jpg&x=0&y=0&w=10&h=10", "CAN_CROP"),
    ("POST", "/gallery/media/tone?path=a.jpg&shadows=10", "CAN_ADJUST_TONE"),
    ("POST", "/gallery/media/restore?path=a.jpg", "CAN_REPAIR_PHOTOS"),
    ("GET", "/gallery/media/restore?path=a.jpg", "CAN_REPAIR_PHOTOS"),
    ("POST", "/gallery/media/restore/detect?path=a.jpg", "CAN_REPAIR_PHOTOS"),
    ("POST", "/gallery/media/restore/apply?path=a.jpg&choice=repaired", "CAN_REPAIR_PHOTOS"),
    ("POST", "/gallery/media/show?path=a.jpg&version=color", "CAN_REPAIR_PHOTOS"),
    ("DELETE", "/gallery/media/restore?path=a.jpg", "CAN_REPAIR_PHOTOS"),
    ("POST", "/gallery/media/original?path=a.jpg", "CAN_RESTORE_ORIGINAL"),
]


def _as(monkeypatch, ents):
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: {
        "id": "u1", "email": "x@example.com", "is_owner": False, "person_id": "p1",
        "grants": {"everything"}, "entitlements": {"CAN_VIEW_PHOTOS": "all", **ents}})


@pytest.mark.parametrize("method,path,flag", EDITS)
async def test_each_picture_edit_needs_its_own_flag(monkeypatch, method, path, flag):
    others = {f for _, _, f in EDITS} - {flag}
    _as(monkeypatch, {f: "all" for f in others})
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        r = await c.request(method, path)
    assert r.status_code == 403 and r.json()["detail"] == "Not allowed"


async def test_uploading_needs_its_flag(monkeypatch):
    _as(monkeypatch, {})
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        r = await c.post("/gallery/upload", files={"files": ("a.jpg", b"x", "image/jpeg")})
        s = await c.get("/gallery/upload/abc")
    assert r.status_code == 403 and r.json()["detail"] == "Not allowed"
    assert s.status_code == 403
