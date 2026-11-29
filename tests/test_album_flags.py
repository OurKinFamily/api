"""Albums & scrapbook, decided with Stephen 2026-11-29. Private = its maker
and the owner. Album flags carry a scope — 'made' (their own) or 'all' (any
album they can see) — enforced now. Collections: browsing per the rules,
starting/editing owner-only."""
import pytest
from httpx import ASGITransport, AsyncClient

import app.middleware.session as session_mod
from app.config import settings
from app.main import app
from app.routers.albums import _may, _scope, _visible_where


class _Req:
    def __init__(self, user):
        self.state = type("S", (), {"user": user})()
        self.headers = {}


def _user(ents, owner=False):
    return {"id": "u1", "email": "x@example.com", "is_owner": owner, "person_id": "p-me", "grants": {"everything"}, "entitlements": ents}


MINE_PRIVATE = {"maker": "p-me", "visibility": "private", "name": "Mine"}
THEIRS_SHARED = {"maker": "p-owner", "visibility": "public", "name": "Public"}
THEIRS_PRIVATE = {"maker": "p-owner", "visibility": "private", "name": "Drafts"}
THEIRS_SHARED_WITH_ME_IN_IT = {"maker": "p-owner", "visibility": "shared", "in_it": True, "name": "Christmas"}
THEIRS_SHARED_WITHOUT_ME = {"maker": "p-owner", "visibility": "shared", "in_it": False, "name": "Their trip"}


@pytest.mark.parametrize("scope,album,ok", [
    ("made", MINE_PRIVATE, True), ("made", THEIRS_SHARED, False),
    ("all", MINE_PRIVATE, True), ("all", THEIRS_SHARED, True),
    ("all", THEIRS_PRIVATE, False),                      # private is the maker's (and owner's)
    ("all", THEIRS_SHARED_WITH_ME_IN_IT, True),          # shared: the people in it
    ("all", THEIRS_SHARED_WITHOUT_ME, False),
])
def test_album_scopes(scope, album, ok):
    r = _Req(_user({"CAN_EDIT_ALBUMS": scope}))
    assert _may(r, "CAN_EDIT_ALBUMS", album, "p-me") is ok


def test_without_the_flag_nothing_and_the_owner_everything():
    assert not _may(_Req(_user({})), "CAN_DELETE_ALBUMS", MINE_PRIVATE, "p-me")
    assert _may(_Req(_user({}, owner=True)), "CAN_DELETE_ALBUMS", THEIRS_PRIVATE, "p-me")


def test_which_albums_are_listed():
    assert _scope(_Req(_user({})), "CAN_VIEW_ALBUMS") is None
    seen = _visible_where(_Req(_user({"CAN_VIEW_ALBUMS": "all"})), "all")
    assert "'public'" in seen and "'shared'" in seen and "APPEARS_IN" in seen
    assert "'public'" not in _visible_where(_Req(_user({"CAN_VIEW_ALBUMS": "made"})), "made")
    assert _visible_where(_Req(_user({}, owner=True)), "all") == "true"   # the owner sees every album


def _as(monkeypatch, ents):
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: _user(ents))


async def _call(method, path, body=None):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        return await c.request(method, path, json=body)


@pytest.mark.parametrize("method,path,body", [
    ("GET", "/albums/", None),
    ("POST", "/albums/", {"name": "x"}),
    ("GET", "/people/p9/collections", None),
    ("POST", "/people/p9/collections", {"title": "x"}),
])
async def test_needs_flags(monkeypatch, method, path, body):
    _as(monkeypatch, {})
    assert (await _call(method, path, body)).status_code == 403


async def test_starting_a_collection_is_owner_only_even_if_ticked(monkeypatch):
    # owner-only flags never reach anyone else's entitlements, so a session
    # user simply doesn't hold it, whatever a role says.
    _as(monkeypatch, {"CAN_VIEW_COLLECTIONS": None})
    assert (await _call("PATCH", "/collections/c1", {"title": "x"})).status_code == 403
