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
    """The session's account, with what it may do worked out in the same trip.

    Entitlements ride along on the user so every check in this request
    (app.deps.can) reads one answer instead of asking the database again —
    a photo grid makes hundreds of thumbnail requests. Worked out fresh on
    every request, so a change on the Roles page applies on the next click.
    """
    from app.auth.permissions import effective_entitlements
    from app.db.users import tx
    with tx() as cur:
        user = sessions.lookup(cur, raw)
        if user:
            user["entitlements"] = effective_entitlements(cur, user)
            # Their scope grants (app.auth.scope), read with the rest.
            cur.execute("SELECT kind FROM user_filters WHERE user_id = %s AND deleted_at IS NULL"
                        " AND effect = 'grant'", (user["id"],))
            user["grants"] = {r["kind"] for r in cur.fetchall()}
        return user


class SessionMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request.state.user = None
        raw = request.cookies.get(sessions.COOKIE)
        if raw and settings.users_db_url:
            try:
                request.state.user = await run_in_threadpool(_resolve, raw)
            except Exception as e:   # noqa: BLE001 — see module docstring
                logger.warning("session lookup failed: {}", e)
        user = request.state.user
        if user:
            # Who exists for them (app.auth.scope) — once, for every check in
            # this request. On a graph blip, just themselves: never more.
            from app.auth.scope import resolve_people
            try:
                user["scope_people"] = await resolve_people(user)
            except Exception as e:   # noqa: BLE001
                logger.warning("scope lookup failed: {}", e)
                user["scope_people"] = [user.get("person_id") or "__nobody__"]
        response = await call_next(request)
        user = request.state.user
        if user and user.get("renewed"):
            sessions.set_cookie(response, raw, request)
        return response
