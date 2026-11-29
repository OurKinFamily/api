"""The front door (Stephen, 2026-11-29: no Cloudflare Access anywhere).

With own auth on — the users DB configured, as on staging and prod — a request
without a session gets nothing but the sign-in endpoints, and the Cloudflare
Access header identifies nobody: once Access is gone, anyone can send it.
"""
import pytest
from httpx import ASGITransport, AsyncClient

import app.middleware.session as session_mod
from app.config import settings
from app.deps import ADMIN_EMAILS
from app.main import app

OWNER = next(iter(ADMIN_EMAILS))


@pytest.fixture
def own_auth(monkeypatch):
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: None)   # no valid session


async def _get(path, **kw):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
        return await c.get(path, **kw)


@pytest.mark.parametrize("path", ["/gallery?limit=1", "/people/", "/places/points", "/collections",
                                  "/media/thumb/2026/11/a.jpg", "/groups/", "/docs"])
async def test_signed_out_gets_nothing(own_auth, path):
    r = await _get(path)
    assert r.status_code == 401 and r.json()["detail"] == "Sign in first."


async def test_the_cloudflare_header_identifies_nobody(own_auth):
    r = await _get("/gallery?limit=1", headers={"cf-access-authenticated-user-email": OWNER})
    assert r.status_code == 401


async def test_dev_user_email_is_ignored_too(own_auth, monkeypatch):
    monkeypatch.setenv("DEV_USER_EMAIL", OWNER)
    assert (await _get("/people/")).status_code == 401


async def test_the_sign_in_endpoints_stay_open(own_auth):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
        r = await c.post("/auth/login", json={})
    assert r.status_code != 401 or r.json().get("detail") != "Sign in first."


async def test_a_session_gets_through(monkeypatch):
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: {
        "id": "u1", "email": "someone@example.com", "is_owner": False, "person_id": "p1",
        "grants": {"everything"}, "entitlements": {"CAN_VIEW_CIRCLES": "all"}})
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        r = await c.get("/groups/types")
    assert r.status_code == 200


def test_a_deployed_stack_without_the_users_db_refuses_to_start(monkeypatch):
    from app.main import check_own_auth
    monkeypatch.setattr(settings, "require_own_auth", True)
    monkeypatch.setattr(settings, "users_db_url", None)
    with pytest.raises(RuntimeError, match="refusing to start open"):
        check_own_auth()
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    check_own_auth()                       # configured: starts
