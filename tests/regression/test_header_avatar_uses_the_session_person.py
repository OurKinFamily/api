"""An invited account had no avatar in the header.

/admin/me found the asker's Person by email. Invited accounts are linked by
users.person_id and their address usually isn't on the node, so `person`
came back null: no avatar or initials top right, no link to their own page.
"""
from contextlib import asynccontextmanager

from httpx import ASGITransport, AsyncClient

import app.middleware.session as session_mod
import app.routers.admin as admin_mod
from app.config import settings
from app.main import app


async def test_a_signed_in_account_is_matched_by_its_linked_person(monkeypatch):
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: {
        "id": "u1", "email": "invited@example.com", "is_owner": False,
        "person_id": "p-linked", "grants": {"everything"}, "entitlements": {}})
    asked = {}

    class Result:
        async def single(self): return {"id": "p-linked", "name": "Steve", "known_as": None,
                                        "avatar": None, "email": None}

    class Session:
        async def run(self, query, **params):
            asked.update(params, query=query)
            return Result()

    @asynccontextmanager
    async def fake():
        yield Session()
    monkeypatch.setattr(admin_mod, "get_session", fake)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        r = await c.get("/admin/me")
    assert r.json()["person"]["id"] == "p-linked"
    assert asked["key"] == "p-linked" and "p.id" in asked["query"]
