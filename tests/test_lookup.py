"""The header search (GET /lookup): one fragment, matches sorted by kind.

The Cypher itself is checked against the live graph by hand; these pin the
rules around it — the CAN_SEARCH gate, that each kind is left out for someone
who can't open it, and what shows under a person's name.
"""
import re
from contextlib import asynccontextmanager

import pytest
from httpx import ASGITransport, AsyncClient

import app.middleware.session as session_mod
import app.routers.lookup as lookup
from app.config import settings
from app.main import app


def _as(monkeypatch, ents):
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    user = {"id": "u1", "email": "x@example.com", "is_owner": False, "person_id": "p1",
            "grants": {"everything"}, "entitlements": ents}
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: dict(user))


async def _get(path):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        return await c.get(path)


@pytest.fixture
def kinds(monkeypatch):
    """Every kind's query replaced by a stub that records it was asked."""
    asked = []

    def stub(key):
        async def run(*a, **k):
            asked.append(key)
            return {"key": key, "total": 0, "items": []}
        return run

    for key in ("people", "places", "albums", "scrapbooks", "groups"):
        monkeypatch.setattr(lookup, f"_{key}", stub(key))

    @asynccontextmanager
    async def no_db():
        yield None
    monkeypatch.setattr(lookup, "get_session", no_db)

    async def nobody(request):
        return "p1"
    monkeypatch.setattr(lookup, "_current_user_id", nobody)
    return asked


async def test_searching_needs_its_own_flag(monkeypatch, kinds):
    _as(monkeypatch, {"CAN_VIEW_PEOPLE": "all"})
    assert (await _get("/lookup?q=aust")).status_code == 403
    assert kinds == []


async def test_one_letter_asks_nothing(monkeypatch, kinds):
    _as(monkeypatch, {"CAN_SEARCH": None, "CAN_VIEW_PEOPLE": "all"})
    r = await _get("/lookup?q=a")
    assert r.status_code == 200 and r.json()["groups"] == []
    assert kinds == []


async def test_each_kind_only_for_those_who_can_open_it(monkeypatch, kinds):
    _as(monkeypatch, {"CAN_SEARCH": None, "CAN_VIEW_PEOPLE": "all", "CAN_VIEW_ALBUMS": "all"})
    r = await _get("/lookup?q=aust")
    assert r.status_code == 200
    assert kinds == ["people", "albums"]
    assert [g["key"] for g in r.json()["groups"]] == ["people", "albums"]


async def test_everything_in_menu_order(monkeypatch, kinds):
    _as(monkeypatch, {"CAN_SEARCH": None, "CAN_VIEW_PEOPLE": "all", "CAN_VIEW_PHOTOS": None,
                      "CAN_VIEW_ALBUMS": "all", "CAN_VIEW_COLLECTIONS": None,
                      "CAN_VIEW_CIRCLES": "member"})
    await _get("/lookup?q=%20aust%20")
    assert kinds == ["people", "places", "albums", "scrapbooks", "groups"]


def test_the_fragment_is_quoted_not_obeyed():
    rx = lookup.word_prefix("A(b")
    assert r"\Qa(b\E" in rx
    # A typed \E can't end the quoting early and let the rest act as regex.
    assert lookup.word_prefix(r"x\E.*").count(r"\E") == 1


def _rx(q):
    return re.compile(r"(^|[^\w])" + re.escape(q))


@pytest.mark.parametrize("person,q,note", [
    ({"name": "Carole Kulas", "known_as": "Carole Kohanski"}, "kohan", "“Carole Kohanski”"),
    ({"name": "Diane McIntosh", "former_names": ["Diane Chooljian"]}, "chool", "Also Diane Chooljian"),
    ({"name": "Debra Jean Sturtevant", "maiden_name": "Chooljian"}, "chool", "Also Chooljian"),
    ({"name": "Patricia Ann Forrence", "known_as": "Patty"}, "patty", "“Patty”"),
    ({"name": "Francis Kohanski", "known_as": "Bud"}, "kohan", "“Bud”"),
    ({"name": "Austen S C Ward", "known_as": "Austen"}, "aust", None),
])
def test_what_shows_under_a_name(person, q, note):
    assert lookup._person_note(person, _rx(q)) == note


ROWS = [
    {"city": "Austin", "state": "TX", "photos": 14029},
    {"city": "Pflugerville", "state": "TX", "photos": 2356},
    {"city": "Austin", "state": None, "photos": 1},
    {"city": "Salem", "state": "NH", "photos": 1252},
]


def _titles(q):
    return [h["title"] for h in lookup.match_places(ROWS, _rx(q), q)]


def test_a_state_is_found_by_its_name_and_leads_its_towns():
    assert _titles("tex") == ["Texas"]
    assert _titles("tx") == ["Texas", "Austin, TX", "Pflugerville, TX"]


def test_a_state_adds_up_its_towns():
    texas = next(h for h in lookup.match_places(ROWS, _rx("tex"), "tex"))
    assert texas["photos"] == 14029 + 2356 and texas["state"] == "TX" and texas["city"] is None


def test_towns_with_no_state_are_still_towns():
    assert _titles("aust") == ["Austin, TX", "Austin"]
