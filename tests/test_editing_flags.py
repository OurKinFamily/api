"""The first Editing photos flags: date, place, caption — each its own flag,
bulk needing CAN_EDIT_IN_BULK as well. The write gate lets a signed-in user
try these; the endpoint decides. The location editor's helpers (town search,
named places) open to anyone who may change places.
"""
import pytest
from httpx import ASGITransport, AsyncClient

import app.middleware.session as session_mod
from app.config import settings
from app.main import app

DATE = {"timestamp": "2001-01-01T00:00:00", "precision": "year"}
PLACE = {"latitude": 42.8, "longitude": -71.1}


def _as(monkeypatch, ents):
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: {
        "id": "u1", "email": "x@example.com", "is_owner": False, "person_id": "p1",
        # See photos throughout: the whole gallery router needs it, and these
        # tests are about the edit flags, so a refusal must come from them.
        "grants": {"everything"}, "entitlements": {"CAN_VIEW_PHOTOS": "all", **ents}})


async def _call(method, path, body=None):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        return await c.request(method, path, json=body)


EDITS = [
    ("PATCH", "/gallery/media?path=a.jpg", DATE, {"CAN_EDIT_DATES"}),
    ("PATCH", "/gallery/media/location?path=a.jpg", PLACE, {"CAN_EDIT_LOCATIONS"}),
    ("PATCH", "/gallery/media/description?path=a.jpg", {"description": "x"}, {"CAN_EDIT_DESCRIPTIONS"}),
    ("PATCH", "/gallery/media/bulk", {**DATE, "paths": ["a.jpg"]}, {"CAN_EDIT_DATES", "CAN_EDIT_IN_BULK"}),
    ("PATCH", "/gallery/media/location/bulk", {**PLACE, "paths": ["a.jpg"]},
     {"CAN_EDIT_LOCATIONS", "CAN_EDIT_IN_BULK"}),
]


@pytest.mark.parametrize("method,path,body,needs", EDITS)
async def test_each_edit_is_refused_without_its_flags(monkeypatch, method, path, body, needs):
    for missing in needs:
        _as(monkeypatch, {k: None for k in needs - {missing}})
        r = await _call(method, path, body)
        assert r.status_code == 403, (missing, r.text)
        assert r.json()["detail"] == "Not allowed"       # the endpoint, not the gate


async def test_the_other_edit_flags_do_not_open_this_one(monkeypatch):
    _as(monkeypatch, {"CAN_EDIT_LOCATIONS": None, "CAN_EDIT_DESCRIPTIONS": None})
    assert (await _call("PATCH", "/gallery/media?path=a.jpg", DATE)).status_code == 403


async def test_town_search_is_for_place_editors(monkeypatch):
    _as(monkeypatch, {})
    assert (await _call("GET", "/gallery/geocode?q=Haverhill")).status_code == 403


@pytest.mark.parametrize("ents,status", [
    ({}, 403), ({"CAN_EDIT_LOCATIONS": None}, 200), ({"CAN_VIEW_EXACT_LOCATIONS": "all"}, 200),
])
async def test_named_places_for_editors_or_exact_viewers(monkeypatch, ents, status):
    _as(monkeypatch, ents)
    assert (await _call("GET", "/gallery/place-shortcuts")).status_code == status
