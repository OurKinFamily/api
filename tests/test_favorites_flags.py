"""The Favorites entitlements, enforced — and the first change a signed-in
non-owner is allowed to make at all.

The write gate refuses every change from a non-owner unless the endpoint is
listed in ENTITLED_WRITES, i.e. guards itself with a CAN_* flag. Favoriting
is the first entry: CAN_FAVORITE lets the heart through; without it the
endpoint itself says no. Anything unlisted is still refused by the gate.
"""
from contextlib import asynccontextmanager

import pytest
from httpx import ASGITransport, AsyncClient

import app.middleware.session as session_mod
import app.routers.me as me_mod
from app.config import settings
from app.main import app


def _as(monkeypatch, entitlements):
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: {
        "id": "u1", "email": "someone@example.com", "is_owner": False,
        "person_id": "p-me", "grants": {"everything"}, "entitlements": entitlements})


@pytest.fixture
def graph(monkeypatch):
    asked = []

    class Result:
        async def data(self): return []
        async def single(self): return {"n": 0}

    class Session:
        async def run(self, query, **params):
            asked.append(params)
            return Result()

    @asynccontextmanager
    async def fake():
        yield Session()
    monkeypatch.setattr(me_mod, "get_session", fake)
    return asked


async def _call(method, path):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        return await c.request(method, path)


@pytest.mark.parametrize("method", ["PUT", "DELETE"])
async def test_with_the_flag_the_heart_goes_through(monkeypatch, graph, method):
    _as(monkeypatch, {"CAN_FAVORITE": None})
    r = await _call(method, "/me/favorites?path=archive/2020/01/a.jpg")
    assert r.status_code == 204 and graph[0]["uid"] == "p-me"


@pytest.mark.parametrize("method", ["PUT", "DELETE"])
async def test_without_it_the_endpoint_refuses(monkeypatch, graph, method):
    _as(monkeypatch, {})
    r = await _call(method, "/me/favorites?path=archive/2020/01/a.jpg")
    assert r.status_code == 403 and graph == []


async def test_unlisted_changes_are_still_refused_by_the_gate(monkeypatch):
    _as(monkeypatch, {"CAN_FAVORITE": None, "CAN_EDIT_DATES": "all"})
    r = await _call("POST", "/people/p9/collections")   # owner-only, never listed
    assert r.status_code == 403 and "read-only" in r.json()["detail"]


async def test_someone_elses_favorites_need_the_flag(monkeypatch, graph):
    _as(monkeypatch, {})
    await _call("GET", "/me/favorites/paths?viewer_id=p-cayce")
    assert graph[-1]["uid"] == "p-me"           # quietly their own instead
    _as(monkeypatch, {"CAN_VIEW_OTHERS_FAVORITES": None})
    await _call("GET", "/me/favorites/paths?viewer_id=p-cayce")
    assert graph[-1]["uid"] == "p-cayce"


# ── A person's Favorites tab ───────────────────────────────────────────────
# /gallery?favorites_of=<person>: your own always, anyone else's only with
# CAN_VIEW_OTHERS_FAVORITES.

from fastapi import HTTPException

from app.routers.gallery import _favoriting_person


class _Req:
    def __init__(self, user):
        self.state = type("S", (), {"user": user, "user_email": None})()
        self.headers = {}


def _user(ents):
    return {"id": "u1", "email": "x@example.com", "is_owner": False, "person_id": "p-me",
            "grants": {"everything"}, "entitlements": ents}


async def test_your_own_favorites_tab_needs_no_flag():
    assert await _favoriting_person(_Req(_user({})), False, "p-me") == "p-me"


async def test_someone_elses_needs_the_flag():
    with pytest.raises(HTTPException) as e:
        await _favoriting_person(_Req(_user({})), False, "p-cayce")
    assert e.value.status_code == 403
    assert await _favoriting_person(
        _Req(_user({"CAN_VIEW_OTHERS_FAVORITES": None})), False, "p-cayce") == "p-cayce"


async def test_no_favorites_filter_means_none():
    assert await _favoriting_person(_Req(_user({})), False, None) is None


async def test_others_favorites_list_needs_the_flag(monkeypatch):
    # #138: without CAN_VIEW_OTHERS_FAVORITES the "Favorited by others" list is empty.
    import app.routers.me as me_mod
    monkeypatch.setattr(me_mod, "can", lambda request, key, legacy=True: False)
    class _Req:
        state = type("S", (), {"user": None, "user_email": None})()
        headers = {}
    assert await me_mod.favoriters(_Req()) == []
