"""Favorites 404'd for every invited account.

/me/* found "who is asking" by matching their email to a Person node — the
Cloudflare-era way. A signed-in account is linked to its Person by
users.person_id, and its email usually isn't on that node, so the gallery's
favorites probe answered "No Person matches …" (404) on every load and the
app showed "Couldn't load that — not found (404)".
"""
from contextlib import asynccontextmanager

from httpx import ASGITransport, AsyncClient

import app.middleware.session as session_mod
import app.routers.me as me_mod
from app.config import settings
from app.main import app


async def test_a_signed_in_account_gets_its_own_favorites(monkeypatch):
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: {
        "id": "u1", "email": "invited@example.com", "is_owner": False,
        "person_id": "p-linked", "grants": {"everything"}, "entitlements": {}})
    asked = {}

    class Result:
        async def data(self): return [{"path": "archive/2020/01/a.jpg"}]

    class Session:
        async def run(self, query, **params):
            asked.update(params)
            assert "email" not in params, "looked the person up by email"
            return Result()

    @asynccontextmanager
    async def fake():
        yield Session()
    monkeypatch.setattr(me_mod, "get_session", fake)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        r = await c.get("/me/favorites/paths")
    assert r.status_code == 200 and r.json() == ["archive/2020/01/a.jpg"]
    assert asked["uid"] == "p-linked"
