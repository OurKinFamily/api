"""Shared FastAPI dependencies."""
import os
from fastapi import Depends, HTTPException, Request

CF_EMAIL_HEADER = "cf-access-authenticated-user-email"
ADMIN_EMAILS = frozenset({"stephenyoung7267@gmail.com"})
# Who may see the full photo Gallery and Places. Broader than admin: the owner,
# Cayce, and Deborah Sturtevant. Everyone else gets the curated family experience
# (People, Biographies, Scrapbook, Family tree) without the firehose gallery.
GALLERY_EMAILS = ADMIN_EMAILS | frozenset({
    "caycewardyoung@gmail.com",
    "d.sturtevant@outlook.com",
})


def current_user(request: Request) -> dict | None:
    """The signed-in account from the session cookie (SessionMiddleware), or None."""
    return getattr(request.state, "user", None)


def current_email(request: Request) -> str | None:
    """Who is asking: a signed-in session, else the Cloudflare Access header,
    else DEV_USER_EMAIL, else nobody.

    The only place in the api that answers this — every router and the request
    log ask here. There is deliberately NO built-in default. There used to be
    one (the owner's address), copied into five files, which meant a request
    with no header was treated as the owner, admin and all. Harmless while
    Cloudflare Access sits in front of every deployed request; a wide-open door
    the day it doesn't. DEV_USER_EMAIL is set only in a local dev shell, never
    in a deployed environment, so a header-less request there is anonymous.
    """
    user = current_user(request)
    if user:
        return user["email"]
    # With own auth on, only a session says who you are. The Cloudflare
    # header can be sent by anyone once Access is gone, and DEV_USER_EMAIL is
    # a dev convenience — neither may stand in for signing in.
    if own_auth_on():
        return None
    return request.headers.get(CF_EMAIL_HEADER) or os.environ.get("DEV_USER_EMAIL") or None


def own_auth_on() -> bool:
    """Own sign-in is in charge wherever the users DB is configured (staging,
    prod, a dev box with it set). Then every request needs a session
    (app.middleware.auth) and nothing else identifies anyone."""
    from app.config import settings
    return bool(settings.users_db_url)


def can(request: Request, key: str, legacy: bool = True) -> bool:
    """May whoever is asking do KEY? The one question every check asks.

    Signed in: only if their entitlements hold KEY (default deny — a flag
    nobody ticked is a flag nobody has). Not signed in: the old world —
    Cloudflare Access in front, or a local dev shell — where every read was
    open to whoever got through, and still is until Access is switched off at
    release. Code asks for a flag, never a role.

    LEGACY is what a request without a session gets — True (open) for the
    archive's ordinary reads, but a check that was admin-only before sessions
    existed passes is_admin_request(request) so it doesn't fall open.
    """
    user = current_user(request)
    if user is None:
        return legacy
    return key in (user.get("entitlements") or {})


def coarse(value: float | None) -> float | None:
    """A coordinate blurred to about a kilometre (two decimal places) — enough
    to put a pin in the right town, not on the right house. What someone
    without CAN_VIEW_EXACT_LOCATIONS gets in place of the real thing."""
    return None if value is None else round(value, 2)


def require(key: str):
    """Route guard: 403 unless can(request, key). Use in `dependencies=[...]`."""
    def check(request: Request) -> None:
        if not can(request, key):
            raise HTTPException(403, "Not allowed")
    return Depends(check)


def is_owner_request(request: Request) -> bool:
    """Signed in as the owner — the account above every role and permission."""
    user = current_user(request)
    return bool(user and user.get("is_owner"))


def is_admin_email(email: str | None) -> bool:
    if os.environ.get("DEV_ADMIN"):
        return True
    return bool(email and email in ADMIN_EMAILS)


def can_see_gallery(email: str | None) -> bool:
    return is_admin_email(email) or bool(email and email in GALLERY_EMAILS)


async def require_admin(request: Request) -> str:
    email = current_email(request)
    if not (is_owner_request(request) or is_admin_email(email)):
        raise HTTPException(403, "Admin required")
    return email or ""


def is_admin_request(request: Request) -> bool:
    """True if the caller is an admin. For read endpoints that show more to the
    owner (e.g. private collections / bios) than to family viewers."""
    return is_owner_request(request) or is_admin_email(
        getattr(request.state, "user_email", None) or current_email(request))
