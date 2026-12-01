"""The Add family member dialog (app, 2026-11-30) creates a person with the
facts it asked for, and records how a marriage ended."""
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from tests.test_people import PERSON


def _session_capturing(calls, single):
    @asynccontextmanager
    async def _session():
        session = AsyncMock()
        result = AsyncMock()
        result.single.return_value = single
        result.data.return_value = []

        async def run(query, **params):
            calls.append((query, params))
            return result
        session.run.side_effect = run
        yield session
    return _session


async def _post(path, body, single):
    calls = []
    with patch("app.routers.people.get_session", _session_capturing(calls, single)), \
         patch("app.services.changes.record", AsyncMock()), \
         patch("app.routers.people.person_history.snapshot", AsyncMock(return_value={})), \
         patch("app.routers.people.person_history.record", AsyncMock()):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
            res = await c.post(path, json=body)
    return res, calls


class TestCreatingAPerson:
    async def test_stores_sex_living_and_passed_date(self):
        res, calls = await _post("/people/", {
            "name": "Jane Smith", "sex": "female", "is_living": False, "death_date": "2011",
        }, {"p": PERSON})
        assert res.status_code == 201
        params = calls[0][1]
        assert (params["sex"], params["is_living"], params["death_date"]) == ("female", False, "2011")

    async def test_defaults_to_living_with_nothing_else_known(self):
        _, calls = await _post("/people/", {"name": "Jane Smith"}, {"p": PERSON})
        params = calls[0][1]
        assert (params["sex"], params["is_living"], params["death_date"]) == (None, True, None)

    async def test_refuses_a_sex_it_does_not_know(self):
        res, _ = await _post("/people/", {"name": "Jane", "sex": "x"}, {"p": PERSON})
        assert res.status_code == 422


class TestAddingASpouse:
    def _marriage(self, calls):
        return next(p for q, p in calls if "MARRIED_TO" in q and "MERGE" in q)

    async def test_records_a_divorce_on_the_marriage(self):
        res, calls = await _post("/people/p1/relationships", {
            "rel_type": "spouse", "target_id": "p2", "ended": True, "ended_reason": "divorce",
        }, {"n": 2})
        assert res.status_code == 204
        m = self._marriage(calls)
        assert (m["ended"], m["reason"]) == (True, "divorce")

    async def test_leaves_a_current_marriage_alone(self):
        _, calls = await _post("/people/p1/relationships", {"rel_type": "spouse", "target_id": "p2"}, {"n": 2})
        m = self._marriage(calls)
        assert m["ended"] is None and m["reason"] is None

    async def test_drops_the_reason_when_the_marriage_did_not_end(self):
        _, calls = await _post("/people/p1/relationships", {
            "rel_type": "spouse", "target_id": "p2", "ended": False, "ended_reason": "death",
        }, {"n": 2})
        assert self._marriage(calls)["reason"] is None

    async def test_refuses_a_reason_it_does_not_know(self):
        res, _ = await _post("/people/p1/relationships", {
            "rel_type": "spouse", "target_id": "p2", "ended": True, "ended_reason": "boredom",
        }, {"n": 2})
        assert res.status_code == 422
