"""Shared FastAPI dependencies."""
import os
from fastapi import HTTPException, Request

CF_EMAIL_HEADER = "cf-access-authenticated-user-email"
ADMIN_EMAILS = frozenset({"stephenyoung7267@gmail.com"})
# Who may see the full photo Gallery and Places. Broader than admin: the owner,
# Cayce, and Deborah Sturtevant. Everyone else gets the curated family experience
# (People, Biographies, Scrapbook, Family tree) without the firehose gallery.
GALLERY_EMAILS = ADMIN_EMAILS | frozenset({
    "caycewardyoung@gmail.com",
    "d.sturtevant@outlook.com",
})


def current_email(request: Request) -> str | None:
    """Who is asking: the Cloudflare Access header, else DEV_USER_EMAIL, else nobody.

    The only place in the api that answers this — every router and the request
    log ask here. There is deliberately NO built-in default. There used to be
    one (the owner's address), copied into five files, which meant a request
    with no header was treated as the owner, admin and all. Harmless while
    Cloudflare Access sits in front of every deployed request; a wide-open door
    the day it doesn't. DEV_USER_EMAIL is set only in a local dev shell, never
    in a deployed environment, so a header-less request there is anonymous.
    """
    return request.headers.get(CF_EMAIL_HEADER) or os.environ.get("DEV_USER_EMAIL") or None


def is_admin_email(email: str | None) -> bool:
    if os.environ.get("DEV_ADMIN"):
        return True
    return bool(email and email in ADMIN_EMAILS)


def can_see_gallery(email: str | None) -> bool:
    return is_admin_email(email) or bool(email and email in GALLERY_EMAILS)


async def require_admin(request: Request) -> str:
    email = current_email(request)
    if not is_admin_email(email):
        raise HTTPException(403, "Admin required")
    return email or ""


def is_admin_request(request: Request) -> bool:
    """True if the caller is an admin. For read endpoints that show more to the
    owner (e.g. private collections / bios) than to family viewers."""
    return is_admin_email(getattr(request.state, "user_email", None) or current_email(request))
