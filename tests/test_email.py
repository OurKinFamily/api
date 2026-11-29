"""Outbound email (app.services.email): invitations and password resets."""
import httpx
import pytest

from app.config import settings
from app.services import email as mail

LINK = "https://www.ourkin.family/auth/invite/tok123"


class _Resp:
    def __init__(self, status, body=None):
        self.status_code = status
        self._body = body or {}
        self.text = str(self._body)

    def json(self):
        return self._body


@pytest.fixture
def sent(monkeypatch):
    calls = []

    async def post(self, url, json=None, headers=None):
        calls.append({"url": url, "json": json, "headers": headers})
        return _Resp(200, {"id": "em_1"})
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(settings, "resend_api_key", "re_test")
    monkeypatch.setattr(settings, "email_reply_to", "replies@example.com")
    return calls


async def test_without_a_key_nothing_is_sent(monkeypatch):
    monkeypatch.setattr(settings, "resend_api_key", None)

    async def boom(*a, **k):
        raise AssertionError("must not send")
    monkeypatch.setattr(httpx.AsyncClient, "post", boom)
    assert await mail.send("a@example.com", "s", "t", "<p>h</p>", link=LINK, ctx={}) is False


async def test_with_a_key_it_goes_to_resend_from_stephen(sent):
    assert await mail.send("a@example.com", "Hello", "text", "<p>html</p>", link=LINK, ctx={}) is True
    (call,) = sent
    assert call["url"] == mail.RESEND_URL
    assert call["headers"]["Authorization"] == "Bearer re_test"
    body = call["json"]
    assert body["to"] == ["a@example.com"] and body["subject"] == "Hello"
    assert body["from"] == settings.email_from and "stephen@ourkin.family" in body["from"]
    assert body["reply_to"] == "replies@example.com"


async def test_a_refusal_or_a_network_failure_never_raises(monkeypatch):
    monkeypatch.setattr(settings, "resend_api_key", "re_test")

    async def refused(self, url, json=None, headers=None):
        return _Resp(422, {"message": "domain not verified"})
    monkeypatch.setattr(httpx.AsyncClient, "post", refused)
    assert await mail.send("a@example.com", "s", "t", "h", link=LINK, ctx={}) is False

    async def down(self, url, json=None, headers=None):
        raise httpx.ConnectError("no route")
    monkeypatch.setattr(httpx.AsyncClient, "post", down)
    assert await mail.send("a@example.com", "s", "t", "h", link=LINK, ctx={}) is False


def test_the_invite_greets_them_and_carries_the_link():
    subject, text, html_body = mail.invite("Susan", LINK)
    assert "invitation" in subject.lower()
    assert text.startswith("Hi Susan,") and LINK in text and text.rstrip().endswith("Stephen")
    assert LINK in html_body and "Set up my account" in html_body


def test_names_and_links_are_escaped_in_the_html():
    _, _, html_body = mail.invite("<b>Bob</b>", LINK + '"><script>')
    assert "<b>Bob</b>" not in html_body and "&lt;b&gt;Bob" in html_body
    assert "<script>" not in html_body


def test_the_reset_says_how_long_the_link_lasts():
    subject, text, html_body = mail.reset(LINK, 1)
    assert subject == "Choose a new password"
    assert "next 1 hour," in text and LINK in text and "Choose a new password" in html_body
