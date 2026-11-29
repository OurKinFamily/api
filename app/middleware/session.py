"""Who is signed in, from the session cookie — resolved once, first thing.

Runs outermost, so the request log and the authorization middleware both see
the result. A valid session sets request.state.user; app.deps.current_email
prefers it over the Cloudflare Access header and DEV_USER_EMAIL.

If the users database is unreachable the request carries on unsigned-in
rather than failing — the archive's reads don't depend on accounts yet, and a
database blip shouldn't take the whole site down.
"""
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from app.auth import sessions
from app.config import settings
from app.log import logger


def _resolve(raw: str):
    from app.db.users import tx
    with tx() as cur:
        return sessions.lookup(cur, raw)


class SessionMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request.state.user = None
        raw = request.cookies.get(sessions.COOKIE)
        if raw and settings.users_db_url:
            try:
                request.state.user = await run_in_threadpool(_resolve, raw)
            except Exception as e:   # noqa: BLE001 — see module docstring
                logger.warning("session lookup failed: {}", e)
        response = await call_next(request)
        user = request.state.user
        if user and user.get("renewed"):
            sessions.set_cookie(response, raw, request)
        return response
