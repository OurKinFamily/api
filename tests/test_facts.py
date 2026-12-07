"""Life facts (2026-12-08): one flag per action, living people's facts hidden
without CAN_VIEW_LIVING_DETAILS, and every change recorded with a scope that
undo can put back."""
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

import app.middleware.session as session_mod
import app.routers.facts as facts_mod
from app.config import settings
from app.main import app
from app.services import person_history


def _as(monkeypatch, ents):
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: {
        "id": "u1", "email": "x@example.com", "is_owner": False, "person_id": "p1",
        "grants": {"everything"}, "entitlements": ents})


async def _call(method, path, body=None):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        return await c.request(method, path, json=body)


FACT = {"type": "occupation", "value": "shoemaker", "detail": "Alfred Kimball Shoe Co.",
        "date": "1917-06-05", "date_precision": "day", "place": "Lawrence, Massachusetts"}


@pytest.mark.parametrize("method,path,body,flag", [
    ("GET", "/people/p9/facts", None, "CAN_VIEW_FACTS"),
    ("POST", "/people/p9/facts", FACT, "CAN_ADD_FACTS"),
    ("PATCH", "/people/p9/facts/f1", FACT, "CAN_EDIT_FACTS"),
    ("DELETE", "/people/p9/facts/f1", None, "CAN_DELETE_FACTS"),
])
async def test_each_action_needs_its_own_flag(monkeypatch, method, path, body, flag):
    others = {"CAN_VIEW_PEOPLE": "all", "CAN_VIEW_FACTS": "all", "CAN_ADD_FACTS": "all",
              "CAN_EDIT_FACTS": "all", "CAN_DELETE_FACTS": "all"}
    others.pop(flag)
    _as(monkeypatch, others)
    assert (await _call(method, path, body)).status_code == 403


def _session_returning(*results):
    """A fake neo4j session whose run() hands back RESULTS in order."""
    session = MagicMock()
    queue = list(results)

    async def run(query, **kw):
        res = MagicMock()
        nxt = queue.pop(0) if queue else None
        res.single = AsyncMock(return_value=nxt if not isinstance(nxt, list) else None)
        res.data = AsyncMock(return_value=nxt if isinstance(nxt, list) else [])
        return res
    session.run = run

    @asynccontextmanager
    async def ctx():
        yield session
    return ctx


async def test_living_peoples_facts_are_hidden_without_living_details(monkeypatch):
    _as(monkeypatch, {"CAN_VIEW_PEOPLE": "all", "CAN_VIEW_FACTS": "all"})
    monkeypatch.setattr(facts_mod, "get_session", _session_returning({"living": True}))
    r = await _call("GET", "/people/p9/facts")
    assert r.status_code == 200 and r.json()["hidden"] is True and r.json()["facts"] == []


async def test_facts_of_the_dead_are_listed_with_their_source(monkeypatch):
    _as(monkeypatch, {"CAN_VIEW_PEOPLE": "all", "CAN_VIEW_FACTS": "all"})
    row = {"f": {"id": "f1", **FACT}, "source_title": "WWI draft card", "source_thumb": None}
    monkeypatch.setattr(facts_mod, "get_session", _session_returning({"living": False}, [row]))
    r = await _call("GET", "/people/p9/facts")
    body = r.json()
    assert body["hidden"] is False
    assert body["facts"][0]["value"] == "shoemaker"
    assert body["facts"][0]["source_title"] == "WWI draft card"
    assert "occupation" in body["types"]


async def test_a_blank_value_is_refused(monkeypatch):
    _as(monkeypatch, {"CAN_ADD_FACTS": "all"})
    r = await _call("POST", "/people/p9/facts", {**FACT, "value": "   "})
    assert r.status_code == 422


async def test_an_unknown_type_is_refused(monkeypatch):
    _as(monkeypatch, {"CAN_ADD_FACTS": "all"})
    r = await _call("POST", "/people/p9/facts", {**FACT, "type": "horoscope"})
    assert r.status_code == 422


async def test_adding_records_a_change_undo_can_reverse(monkeypatch):
    _as(monkeypatch, {"CAN_ADD_FACTS": "all"})
    snaps = iter([{"facts": []}, {"facts": [{"id": "new", **FACT}]}])
    monkeypatch.setattr(person_history, "snapshot", AsyncMock(side_effect=lambda s, sc: next(snaps)))
    recorded = AsyncMock()
    monkeypatch.setattr(person_history, "record", recorded)
    monkeypatch.setattr(facts_mod, "get_session", _session_returning({"name": "Bagdasar"}))
    r = await _call("POST", "/people/p9/facts", FACT)
    assert r.status_code == 201
    args = recorded.call_args.args
    assert args[2] == "fact_add"
    assert args[3]["kind"] == "facts" and args[3]["person"] == "p9"
    assert args[4] == {"facts": []}


async def test_editing_a_missing_fact_is_404(monkeypatch):
    _as(monkeypatch, {"CAN_EDIT_FACTS": "all"})
    monkeypatch.setattr(person_history, "snapshot", AsyncMock(return_value={"facts": []}))
    monkeypatch.setattr(facts_mod, "get_session", _session_returning())
    assert (await _call("PATCH", "/people/p9/facts/nope", FACT)).status_code == 404


async def test_deleting_a_missing_fact_is_404(monkeypatch):
    _as(monkeypatch, {"CAN_DELETE_FACTS": "all"})
    monkeypatch.setattr(person_history, "snapshot", AsyncMock(return_value={"facts": []}))
    monkeypatch.setattr(facts_mod, "get_session", _session_returning())
    assert (await _call("DELETE", "/people/p9/facts/nope")).status_code == 404
