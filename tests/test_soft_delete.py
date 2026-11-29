"""Delete is soft: the node keeps its relationships and swaps its labels for
:Deleted; restore gives them back. (The label juggling was checked against
the real graph on 2026-11-29 with a throwaway node; these pin the rules.)"""
import pytest
from httpx import ASGITransport, AsyncClient

import app.middleware.session as session_mod
from app.config import settings
from app.main import app
from app.routers.gallery import MEDIA_LABELS, _RELABEL


def _as(monkeypatch, ents):
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: {
        "id": "u1", "email": "x@example.com", "is_owner": False, "person_id": "p1",
        "grants": {"everything"}, "entitlements": {"CAN_VIEW_PHOTOS": "all", **ents}})


async def _call(method, path):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        return await c.request(method, path)


@pytest.mark.parametrize("method,path", [
    ("DELETE", "/gallery/media?path=a.jpg"),
    ("GET", "/gallery/trash"),
    ("POST", "/gallery/trash/restore?path=a.jpg"),
])
async def test_delete_trash_and_restore_need_the_flag(monkeypatch, method, path):
    _as(monkeypatch, {})
    r = await _call(method, path)
    assert r.status_code == 403 and r.json()["detail"] == "Not allowed"


def test_restore_can_give_back_every_label_a_photo_can_have():
    for label in MEDIA_LABELS:
        assert f"SET m:{label})" in _RELABEL


async def test_a_deleted_photo_points_to_the_trash_not_back_to_original(monkeypatch):
    import app.routers.changes as router_mod
    from app.services import changes as log_
    row = {"id": 1, "thing_type": "photo", "thing_id": "a.jpg", "field": "image",
           "before": None, "after": {"action": "delete"}, "by_user": "u1", "by_email": None,
           "batch_id": None, "undoes": None, "created_at": "x", "by_person_id": None,
           "undone_by": None}
    monkeypatch.setattr(log_, "one", lambda i: row)
    _as(monkeypatch, {"CAN_UNDO_OWN_CHANGES": None})
    r = await _call("POST", "/changes/1/undo")
    assert r.status_code == 409 and "Trash" in r.json()["detail"]
