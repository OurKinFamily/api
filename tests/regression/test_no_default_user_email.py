"""A request with no identity must be nobody — never the owner.

Five files used to fall back to the owner's email when the Cloudflare Access
header was missing and DEV_USER_EMAIL was unset. Behind Cloudflare that never
happened; without it, every visitor would have been the owner, admin and all.
"""
from starlette.requests import Request

from app.deps import current_email, is_admin_email


def _request(headers=None):
    raw = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    return Request({"type": "http", "method": "GET", "path": "/", "headers": raw})


def test_no_header_and_no_dev_email_is_nobody(monkeypatch):
    monkeypatch.delenv("DEV_USER_EMAIL", raising=False)
    monkeypatch.delenv("DEV_ADMIN", raising=False)
    email = current_email(_request())
    assert email is None
    assert not is_admin_email(email)


def test_dev_email_is_used_only_when_set(monkeypatch):
    monkeypatch.setenv("DEV_USER_EMAIL", "dev@example.com")
    assert current_email(_request()) == "dev@example.com"


def test_header_wins_over_dev_email(monkeypatch):
    monkeypatch.setenv("DEV_USER_EMAIL", "dev@example.com")
    req = _request({"cf-access-authenticated-user-email": "someone@example.com"})
    assert current_email(req) == "someone@example.com"
