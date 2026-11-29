"""Outbound email — invitations and password resets, sent through Resend.

Decided with Stephen, 2026-11-29: from "Stephen Young <stephen@ourkin.family>"
(EMAIL_FROM), replies to his own inbox (EMAIL_REPLY_TO, set in the env files
only — this repo is public). Without RESEND_API_KEY (tests, a dev box) nothing
is sent: the line is logged instead, with the link shown only when running
locally, since the link is a sign-in token and tokens never go into shipped
logs (LOGGING.md → secrets).

A failed send never fails the invite: the owner sees the link in the dialog
either way, and `send` says whether the email actually went.
"""
import html

import httpx

from app.config import settings
from app.log import logger

RESEND_URL = "https://api.resend.com/emails"


def _local() -> bool:
    return settings.app_base_url.startswith(("http://localhost", "http://127.0.0.1"))


async def send(to: str, subject: str, text: str, html_body: str, *, link: str, ctx: dict) -> bool:
    """Send one email. True if Resend accepted it."""
    if not settings.resend_api_key:
        shown = f": {link}" if _local() else " (link withheld from shipped logs)"
        logger.bind(event="email.would_send", to=to, **ctx).info(f"EMAIL to {to} — {subject}{shown}")
        return False
    payload = {"from": settings.email_from, "to": [to], "subject": subject, "text": text, "html": html_body}
    if settings.email_reply_to:
        payload["reply_to"] = settings.email_reply_to
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.post(RESEND_URL, json=payload,
                                  headers={"Authorization": f"Bearer {settings.resend_api_key}"})
        if r.status_code < 300:
            logger.bind(event="email.sent", to=to, email_id=r.json().get("id"), **ctx).info(f"emailed {to} — {subject}")
            return True
        logger.bind(event="email.failed", to=to, status=r.status_code, **ctx).warning(
            f"email to {to} refused: {r.status_code} {r.text[:200]}")
    except httpx.HTTPError as e:
        logger.bind(event="email.failed", to=to, **ctx).warning(f"email to {to} failed: {e}")
    return False


# ── The two emails ────────────────────────────────────────────────────────────

def _page(paragraphs: list[str], button: str, link: str, after: list[str]) -> str:
    """A plain, warm email: a few lines, one button, the link spelled out
    for mail apps that hide buttons. No images, no tracking."""
    p = lambda t: f'<p style="margin:0 0 14px;line-height:1.55">{t}</p>'  # noqa: E731
    safe = html.escape(link, quote=True)
    return (
        '<div style="font-family:Georgia,serif;font-size:16px;color:#202124;max-width:520px">'
        + "".join(p(t) for t in paragraphs)
        + f'<p style="margin:22px 0"><a href="{safe}" style="background:#0b57d0;color:#fff;'
          f'text-decoration:none;padding:11px 20px;border-radius:20px;font-family:Arial,sans-serif;'
          f'font-size:15px">{html.escape(button)}</a></p>'
        + p(f'Or paste this into your browser:<br><a href="{safe}" style="color:#0b57d0;word-break:break-all">{safe}</a>')
        + "".join(p(t) for t in after)
        + "</div>"
    )


def invite(first_name: str, link: str) -> tuple[str, str, str]:
    """(subject, text, html) for an invitation."""
    name = html.escape(first_name)
    subject = "An invitation to our family archive"
    lines = [
        f"Hi {first_name},",
        "I've been gathering our family's photographs, stories and history into one place, "
        "and I'd like you to have a look around — and to help me fill in what I've got wrong or left out.",
        "This link is just for you. It sets up your account; you'll choose a password and you're in.",
    ]
    after = ["See you in there,", "Stephen"]
    text = "\n\n".join(lines + [link] + after)
    html_body = _page([f"Hi {name},", lines[1], lines[2]], "Set up my account", link, after)
    return subject, text, html_body


def reset(link: str, hours: int) -> tuple[str, str, str]:
    """(subject, text, html) for choosing a new password."""
    subject = "Choose a new password"
    lines = [
        "Someone (hopefully you) asked to choose a new password for the family archive.",
        f"This link works for the next {hours} hour{'s' if hours != 1 else ''}, once.",
    ]
    after = ["If it wasn't you, you can ignore this — nothing changes until the link is used."]
    text = "\n\n".join(lines + [link] + after)
    return subject, text, _page(lines, "Choose a new password", link, after)
