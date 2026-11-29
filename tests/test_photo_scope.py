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

    async def visible(ids, me=None):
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


def test_people_outside_their_scope_are_named_but_not_linked():
    rows = [{"id": "p-susan", "name": "Susan"}, {"id": "p-friend", "name": "A friend"}, {"name": "unnamed"}]
    scope.mark_linkable(_Req(_user()), rows)
    assert [r.get("linkable") for r in rows] == [True, False, None]
    owner_rows = [{"id": "p-friend"}]
    assert scope.mark_linkable(_Req(_user(owner=True)), owner_rows)[0]["linkable"] is True


def test_lists_keep_only_people_in_scope_in_their_order():
    from app.routers.people import _in_scope
    rows = [{"id": "p-grandpa"}, {"id": "p-susan"}, {"id": "p-friend"}]
    req = _Req({**_user(), "scope_people": ["p-susan", "p-grandpa"]})
    assert _in_scope(req, rows, key=lambda r: r["id"]) == [{"id": "p-grandpa"}, {"id": "p-susan"}]
    assert _in_scope(_Req(_user(owner=True)), rows, key=lambda r: r["id"]) == rows


@pytest.mark.parametrize("family,expect", [
    ("all", ["p-susan", "p-mom", "p-cousin", "p-inlaw"]),
    ("immediate", ["p-susan", "p-mom"]),
    ("extended", ["p-susan", "p-mom", "p-cousin"]),
    ("marriage", ["p-susan", "p-mom", "p-cousin", "p-inlaw"]),
])
async def test_the_family_page_narrows_to_part_of_their_family(monkeypatch, family, expect):
    import app.routers.people as people

    async def tiers(pid):
        return {"immediate": {"p-susan", "p-mom"}, "extended": {"p-susan", "p-mom", "p-cousin"},
                "marriage1": {"p-susan", "p-mom", "p-cousin"},
                "marriage": {"p-susan", "p-mom", "p-cousin", "p-inlaw"}}
    monkeypatch.setattr(scope, "family_tiers", tiers)

    class _Res:
        async def data(self):
            return [{"id": i} for i in ["p-susan", "p-mom", "p-cousin", "p-inlaw"]]

    class _S:
        async def run(self, *a, **k): return _Res()
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
    monkeypatch.setattr(people, "get_session", lambda: _S())
    req = _Req({**_user(grants={"everything"})})
    rows = await people.people_year_density(req, min_photos=30, family=family)
    assert [r["id"] for r in rows] == expect


async def test_a_scrapbook_whose_owner_is_outside_their_scope_does_not_exist(susan):
    r = await _get("/people/p-stranger/collections")
    assert r.status_code == 404


def test_a_video_poster_names_its_video():
    assert scope._archive_path("archive/1962/07/a.mp4.poster.jpg") == "archive/1962/07/a.mp4"
    assert scope._archive_path("1962/07/a.mp4.poster.jpg") == "archive/1962/07/a.mp4"


async def test_the_map_narrows_to_part_of_their_family(monkeypatch):
    async def tiers(pid):
        return {"immediate": {"p-susan", "p-mom"}, "extended": {"p-susan", "p-mom", "p-cousin"},
                "marriage1": set(), "marriage": set()}
    monkeypatch.setattr(scope, "family_tiers", tiers)
    limited = _Req({**_user(), "scope_people": ["p-susan", "p-cousin"]})
    assert await scope.people_for(limited, "all") == ["p-susan", "p-cousin"]
    assert await scope.people_for(limited, "immediate") == ["p-susan"]          # scope still wins
    owner = _Req(_user(owner=True))
    assert await scope.people_for(owner, "all") is None
    assert await scope.people_for(owner, "extended") == ["p-cousin", "p-mom", "p-susan"]


def test_a_private_scrapbook_is_still_its_owners():
    from app.routers.heritage import _VISIBLE, _me_pid
    assert "coalesce(a.private, false)" in _VISIBLE           # private stays hidden from others…
    assert "BELONGS_TO]->(:Person {id: $me_pid})" in _VISIBLE  # …but not from the one it belongs to
    assert _me_pid(_Req(_user())) == "p-susan"
    assert _me_pid(_Req(None)) == "__nobody__"                 # nobody signed in matches no one


async def test_their_own_private_scrapbook_pages_load(monkeypatch):
    seen = {}

    async def visible(ids, me=None):
        seen["me"] = me
        return {"archive/heritage/journal/p1.jpg"} if me == "p-susan" else set()
    monkeypatch.setattr(scope, "visible_paths", visible)
    assert await scope.can_see(_Req(_user()), "archive/heritage/journal/p1.jpg")
    assert seen["me"] == "p-susan"
