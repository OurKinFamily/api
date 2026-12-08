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


class _Req:
    def __init__(self, ents):
        self.state = type("S", (), {"user": {"id": "u1", "is_owner": False, "person_id": "p1",
                                              "grants": {"everything"}, "entitlements": ents}})()
        self.headers = {}


class _Session:
    """Answers the samples query with two paths for every row it was given."""
    def __init__(self):
        self.asked = []

    async def run(self, q, **kw):
        self.asked.append((q, kw))
        rows = [{"i": r["i"], "paths": ["a.jpg", "b.jpg"]} for r in kw["rows"]]
        return type("R", (), {"data": lambda self: _done(rows)})()


async def _done(v):
    return v


async def test_rows_get_a_few_photographs():
    s, group = _Session(), {"key": "albums", "items": [{"id": "a1"}, {"id": "a2"}]}
    await lookup.add_samples(s, _Req({"CAN_VIEW_PHOTOS": "all"}), group)
    assert [i["samples"] for i in group["items"]] == [["a.jpg", "b.jpg"]] * 2
    q = s.asked[0][0]
    assert "m.hidden" in q and f"LIMIT {lookup.SAMPLES}" in q


async def test_no_photographs_for_someone_who_cannot_see_them():
    s, group = _Session(), {"key": "people", "items": [{"id": "p1"}]}
    await lookup.add_samples(s, _Req({}), group)
    assert s.asked == [] and "samples" not in group["items"][0]


async def test_scrapbook_pages_need_no_photo_flag():
    s, group = _Session(), {"key": "scrapbooks", "items": [{"id": "c1"}]}
    await lookup.add_samples(s, _Req({}), group)
    assert group["items"][0]["samples"] == ["a.jpg", "b.jpg"]
    assert "m.hidden" not in s.asked[0][0]


async def test_towns_states_and_spots_each_ask_their_own_way():
    s = _Session()
    group = {"key": "places", "items": [
        {"id": "Austin|TX", "city": "Austin", "state": "TX"},
        {"id": "|TX", "city": None, "state": "TX"},
        {"id": "sandown house", "spot": "sandown house", "variants": ["Sandown house", "sandown-house"]},
    ]}
    await lookup.add_samples(s, _Req({"CAN_VIEW_PHOTOS": "all"}), group)
    assert len(s.asked) == 3
    town, state, spot = (q for q, _ in s.asked)
    assert "m.location_city = row.city" in town
    assert "m.location_state = row.state" in state and "location_city" not in state
    assert "m.place_name IN row.variants" in spot
    assert all(i["samples"] for i in group["items"])


def test_spellings_of_one_tag_are_one_spot_and_town_names_are_left_to_towns():
    rows = [{"name": "Sandown house", "photos": 20}, {"name": "sandown-house", "photos": 2},
            {"name": "Haverhill, MA", "photos": 59}, {"name": "Unknown", "photos": 1}]
    hits = lookup.match_spots(rows, _rx("sandown"), {"haverhill ma", "haverhill"})
    assert [(h["title"], h["photos"]) for h in hits] == [("Sandown house", 22)]
    assert lookup.match_spots(rows, _rx("haverhill"), {"haverhill ma"}) == []


def test_a_slug_alone_is_tidied_for_show():
    assert lookup.spot_title(["sandown-nh-house"]) == "Sandown NH House"


def test_a_named_place_is_found_by_any_name_it_goes_by():
    rows = [{"id": "pl1", "name": "Didi's house", "aliases": ["didis", "didi-house"], "photos": 1250},
            {"id": "pl2", "name": "Grammy House", "aliases": ["grammys"], "photos": 1448}]
    assert [h["place_id"] for h in lookup.match_named(rows, _rx("didi"))] == ["pl1"]
    assert [h["place_id"] for h in lookup.match_named(rows, _rx("grammys"))] == ["pl2"]
