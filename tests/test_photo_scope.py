"""Scope, decided with Stephen 2026-11-29: by default everyone sees photos
they're in. The owner, anyone with the 'everything' grant, and requests
from before sessions see everything. Outside your scope a photo doesn't
exist: its detail and files answer 404, and lists leave it out."""
import pytest
from httpx import ASGITransport, AsyncClient

import app.auth.scope as scope
import app.middleware.session as session_mod
from app.config import settings
from app.main import app


class _Req:
    def __init__(self, user):
        self.state = type("S", (), {"user": user})()
        self.headers = {}


def _user(grants=(), owner=False, person="p-susan"):
    return {"id": "u1", "email": "s@example.com", "is_owner": owner, "person_id": person,
            "grants": set(grants), "entitlements": {"CAN_VIEW_PHOTOS": "all"}}


def test_who_is_limited():
    assert scope.scope_people(_Req(None)) is None                       # before sessions
    assert scope.scope_people(_Req(_user(owner=True))) is None
    assert scope.scope_people(_Req(_user(grants={"everything"}))) is None
    assert scope.scope_people(_Req(_user())) == ["p-susan"]             # the default: themselves
    assert scope.scope_people(_Req({**_user(), "scope_people": ["p-susan", "p-mom"]})) == ["p-susan", "p-mom"]
    assert scope.scope_people(_Req(_user(person=None))) == [scope.NOBODY]


def test_the_conditions_name_their_variable():
    cond, params = scope.photo_where(_Req(_user()), "photo")
    assert "APPEARS_IN]->(photo)" in cond and params == {"scope_ids": ["p-susan"]}
    assert scope.people_where(_Req(_user()), "p") == ("p.id IN $scope_ids", {"scope_ids": ["p-susan"]})
    assert scope.photo_where(_Req(_user(owner=True)), "p") == ("", {})


async def test_immediate_family_adds_their_family(monkeypatch):
    async def fam(pid):
        return ["p-mom", "p-brother"]
    monkeypatch.setattr(scope, "family_of", fam)

    async def ext(pid):
        return ["p-mom", "p-cousin", "p-cousins-husband"]
    monkeypatch.setattr(scope, "extended_of", ext)
    assert await scope.resolve_people(_user(grants={"extended_family"})) == [
        "p-cousin", "p-cousins-husband", "p-mom", "p-susan"]
    assert await scope.resolve_people(_user()) == ["p-susan"]
    assert await scope.resolve_people(_user(grants={"immediate_family"})) == ["p-brother", "p-mom", "p-susan"]
    assert await scope.resolve_people(_user(owner=True)) is None
    assert await scope.resolve_people(_user(person=None)) == [scope.NOBODY]


@pytest.mark.parametrize("path,canonical", [
    ("archive/2026/11/a.jpg", "archive/2026/11/a.jpg"),
    ("2026/11/a.jpg", "archive/2026/11/a.jpg"),                    # thumbnail/medium form
    ("originals/2026/11/a.jpg", "archive/2026/11/a.jpg"),          # a kept original
])
def test_file_paths_name_the_photo(path, canonical):
    assert scope._archive_path(path) == canonical


@pytest.fixture
def susan(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    monkeypatch.setattr(settings, "photos_root", tmp_path)
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: _user())

    async def visible(ids):
        return {"archive/2026/11/mine.jpg"}
    monkeypatch.setattr(scope, "visible_paths", visible)

    async def nobody_else(user):
        return ["p-susan"]
    monkeypatch.setattr(scope, "resolve_people", nobody_else)


async def _get(path):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        return await c.get(path)


@pytest.mark.parametrize("path", [
    "/gallery/detail?path=archive/2026/11/theirs.jpg",
    "/media/thumb/2026/11/theirs.jpg",
    "/media/medium/archive/2026/11/theirs.jpg",
    "/media/archive/2026/11/theirs.jpg",
])
async def test_a_photo_outside_their_scope_does_not_exist(susan, path):
    assert (await _get(path)).status_code == 404


async def test_their_own_photo_gets_past_the_scope(susan):
    # Nothing on disk, so the handler's own 404 — but it got as far as looking.
    r = await _get("/media/thumb/2026/11/mine.jpg")
    assert r.status_code == 404 and r.json()["detail"] == "Thumbnail not found"


async def test_a_person_outside_their_scope_does_not_exist(susan):
    r = await _get("/people/p-stranger/relatives")
    assert r.status_code == 404 and r.json()["detail"] == "Person not found"
