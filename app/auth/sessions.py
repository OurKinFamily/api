"""Signed-in sessions: one row per device, about a year, renewed on use.

The cookie holds a random token; the table holds its hash. Disabling an
account, resetting a password or "sign out everywhere" revokes rows, which
takes effect on the very next request — nothing waits for a cookie to expire.
"""
from starlette.requests import Request
from starlette.responses import Response

from app.auth.secrets import hash_token, new_token

COOKIE = "ourkin_session"
DAYS = 365
RENEW_AFTER_HOURS = 24   # push expiry forward at most once a day per device


def device_label(request: Request) -> str:
    ua = request.headers.get("user-agent", "")
    os_ = next((n for k, n in [("iPhone", "iPhone"), ("iPad", "iPad"), ("Android", "Android"),
                               ("Mac OS", "Mac"), ("Windows", "Windows"), ("Linux", "Linux")] if k in ua), "")
    br = next((n for k, n in [("Edg/", "Edge"), ("Chrome/", "Chrome"), ("Firefox/", "Firefox"),
                              ("Safari/", "Safari")] if k in ua), "")
    return " · ".join(x for x in (os_, br) if x)[:255] or None


def create(cur, user_id, request: Request) -> str:
    raw, digest = new_token()
    cur.execute(
        "INSERT INTO sessions (id, user_id, device, expires_at, created_by)"
        " VALUES (%s, %s, %s, NOW(6) + INTERVAL %s DAY, %s)",
        (digest, user_id, device_label(request), DAYS, user_id),
    )
    return raw


def lookup(cur, raw: str) -> dict | None:
    """The signed-in user for a cookie token, or None. Renews the session if due."""
    digest = hash_token(raw)
    cur.execute(
        "SELECT u.id, u.email, u.person_id, u.is_owner, u.status,"
        "       s.last_used_at < NOW(6) - INTERVAL %s HOUR AS due"
        "  FROM sessions s JOIN users u ON u.id = s.user_id"
        " WHERE s.id = %s AND s.revoked_at IS NULL AND s.expires_at > NOW(6) AND u.status = 'active'",
        (RENEW_AFTER_HOURS, digest),
    )
    row = cur.fetchone()
    if not row:
        return None
    if row.pop("due"):
        cur.execute("UPDATE sessions SET last_used_at = NOW(6), expires_at = NOW(6) + INTERVAL %s DAY"
                    " WHERE id = %s", (DAYS, digest))
        cur.execute("UPDATE users SET last_seen_at = NOW(6) WHERE id = %s", (row["id"],))
        row["renewed"] = True
    row["is_owner"] = bool(row["is_owner"])
    return row


def revoke(cur, raw: str):
    cur.execute("UPDATE sessions SET revoked_at = NOW(6) WHERE id = %s AND revoked_at IS NULL",
                (hash_token(raw),))


def revoke_all(cur, user_id):
    cur.execute("UPDATE sessions SET revoked_at = NOW(6) WHERE user_id = %s AND revoked_at IS NULL",
                (user_id,))


def set_cookie(response: Response, raw: str, request: Request):
    secure = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    response.set_cookie(COOKIE, raw, max_age=DAYS * 86400, httponly=True, secure=secure,
                        samesite="lax", path="/")


def clear_cookie(response: Response):
    response.delete_cookie(COOKIE, path="/")
