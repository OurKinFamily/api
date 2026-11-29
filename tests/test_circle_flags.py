"""Circles, decided with Stephen 2026-11-29: flags with scopes 'all',
'made' (they started it) or 'member' (they're in it), enforced now."""
import pytest
from httpx import ASGITransport, AsyncClient

import app.middleware.session as session_mod
from app.config import settings
from app.main import app
from app.routers.groups import _listed_where, _may


class _Req:
    def __init__(self, user):
        self.state = type("S", (), {"user": user})()
        self.headers = {}


def _user(ents, owner=False):
    return {"id": "u1", "email": "x@example.com", "is_owner": owner, "person_id": "p-me", "grants": {"everything"}, "entitlements": ents}


STARTED_BY_ME = {"started_by": "p-me", "in_it": False, "name": "Mine"}
IM_IN_IT = {"started_by": None, "in_it": True, "name": "Little League"}
NEITHER = {"started_by": None, "in_it": False, "name": "Their club"}


@pytest.mark.parametrize("scope,circle,ok", [
    ("made", STARTED_BY_ME, True), ("made", IM_IN_IT, False),
    ("member", IM_IN_IT, True), ("member", NEITHER, False),
    ("all", NEITHER, True),
])
def test_circle_scopes(scope, circle, ok):
    assert _may(_Req(_user({"CAN_EDIT_CIRCLES": scope})), "CAN_EDIT_CIRCLES", circle, "p-me") is ok


def test_old_circles_count_as_the_owners():
    # No starter recorded: "circles they started" never reaches them.
    assert not _may(_Req(_user({"CAN_DELETE_CIRCLES": "made"})), "CAN_DELETE_CIRCLES", NEITHER, "p-me")
    assert _may(_Req(_user({}, owner=True)), "CAN_DELETE_CIRCLES", NEITHER, "p-me")


def test_which_circles_are_listed():
    assert _listed_where("all") == "true"
    assert "STARTED_GROUP" in _listed_where("made") and "MEMBER_OF" in _listed_where("member")


async def test_seeing_and_starting_circles_need_their_flags(monkeypatch):
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: _user({}))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        assert (await c.get("/groups/")).status_code == 403
        assert (await c.post("/groups/", json={"name": "x", "type": "camp"})).status_code == 403
