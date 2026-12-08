"""People, decided with Stephen 2026-11-29: one flag for seeing, one per kind
of change; an SSN is the owner's alone; private is the owner's alone."""
import pytest
from httpx import ASGITransport, AsyncClient

import app.middleware.session as session_mod
from app.config import settings
from app.main import app
from app.routers.people import _clean


def _as(monkeypatch, ents, owner=False):
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: {
        "id": "u1", "email": "x@example.com", "is_owner": owner, "person_id": "p1",
        "grants": {"everything"}, "entitlements": ents})


async def _call(method, path, body=None):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        return await c.request(method, path, json=body)


@pytest.mark.parametrize("path", ["/people/p9", "/people/", "/people/p9/relatives",
                                  "/people/p9/ancestors", "/people/p9/connections",
                                  "/people/p9/life-stages", "/people/timeline"])
async def test_seeing_people_needs_the_flag(monkeypatch, path):
    _as(monkeypatch, {})
    assert (await _call("GET", path)).status_code == 403


async def test_the_travel_tab_needs_its_own_flag_too(monkeypatch):
    _as(monkeypatch, {"CAN_VIEW_PEOPLE": "all", "CAN_VIEW_MAP": None})
    assert (await _call("GET", "/people/p9/travel/points")).status_code == 403


async def test_the_name_search_is_open_to_taggers(monkeypatch):
    _as(monkeypatch, {})
    assert (await _call("GET", "/people/search?q=ca")).status_code == 403


CHANGES = [
    ("POST", "/people/", {"name": "Bob"}, "CAN_ADD_PEOPLE"),
    ("PATCH", "/people/p9", {"name": "Bob"}, "CAN_EDIT_PEOPLE"),
    ("POST", "/people/p9/relationships", {"target_id": "p8", "rel_type": "spouse"}, "CAN_EDIT_RELATIONSHIPS"),
    ("DELETE", "/people/p9/relationships", {"target_id": "p8", "rel_type": "spouse"}, "CAN_EDIT_RELATIONSHIPS"),
    ("POST", "/people/p9/connections", {"target_id": "p8"}, "CAN_EDIT_CONNECTIONS"),
    ("DELETE", "/people/p9/connections/p8", None, "CAN_EDIT_CONNECTIONS"),
    ("PUT", "/people/p9/avatar", {"crop_path": "x.jpg"}, "CAN_SET_PORTRAIT"),
    ("PUT", "/people/p9/cover", {"photo_path": "x.jpg"}, "CAN_SET_COVER"),
    ("PUT", "/people/p9/signature", {"light": "x.png"}, "CAN_SET_SIGNATURE"),
    ("PUT", "/people/p9/biography", {"biography": "x"}, "CAN_EDIT_BIOGRAPHIES"),
    ("POST", "/people/p9/photos", {"photo_path": "x.jpg"}, "CAN_TAG_FACES"),
]


@pytest.mark.parametrize("method,path,body,flag", CHANGES)
async def test_each_change_is_refused_by_its_own_endpoint_without_the_flag(monkeypatch, method, path, body, flag):
    others = {f for *_, f in CHANGES} - {flag}
    _as(monkeypatch, {f: "all" for f in others} | {"CAN_VIEW_PEOPLE": "all"})
    r = await _call(method, path, body)
    assert r.status_code == 403 and r.json()["detail"] == "Not allowed"   # the endpoint, not the gate


async def test_making_a_biography_private_is_the_owners_alone(monkeypatch):
    _as(monkeypatch, {"CAN_EDIT_BIOGRAPHIES": "all", "CAN_EDIT_PEOPLE": "all"})
    r = await _call("PATCH", "/people/p9/bio-private", {"bio_private": True})
    assert r.status_code == 403


async def test_life_stages_are_owner_only(monkeypatch):
    _as(monkeypatch, {"CAN_VIEW_PEOPLE": "all"})      # owner-only flags never reach anyone else
    assert (await _call("DELETE", "/people/p9/life-stages/y2")).status_code == 403


class _Req:
    def __init__(self, user):
        self.state = type("S", (), {"user": user})()
        self.headers = {}


def test_an_ssn_is_the_owners_alone():
    person = {"name": "Bob", "ssn": "123-45-6789"}
    assert _clean(_Req({"id": "u1", "email": "x@example.com", "is_owner": False}), person)["ssn"] is None
    assert _clean(_Req({"id": "u0", "email": "o@example.com", "is_owner": True}), person)["ssn"] == "123-45-6789"


async def test_a_private_biography_cannot_be_written_over_unseen(monkeypatch):
    from contextlib import asynccontextmanager
    import app.routers.people as people_mod

    class S:
        async def run(self, *a, **k):
            class R:
                async def single(self_): return {"v": True}
            return R()

    @asynccontextmanager
    async def fake():
        yield S()
    monkeypatch.setattr(people_mod, "get_session", fake)
    _as(monkeypatch, {"CAN_EDIT_BIOGRAPHIES": "all"})
    r = await _call("PUT", "/people/p9/biography", {"biography": "new words"})
    assert r.status_code == 403 and "private" in r.json()["detail"]
