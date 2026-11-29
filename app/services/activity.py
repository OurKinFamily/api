"""Things people do that change nothing but are worth knowing — downloads first.

Kept apart from the change log (nothing here is undone). Recorded best-effort:
a download isn't refused because the note about it couldn't be written — the
failure is logged as an error instead. Shown on a user's Activity tab.
Schema: db/maria/users/015_activity.sql.
"""
import json

from fastapi import Request
from starlette.concurrency import run_in_threadpool

from app.deps import current_email, current_user
from app.log import logger


def _insert(user_id, email, action, things, detail) -> None:
    from app.db.users import tx
    with tx() as cur:
        cur.execute(
            "INSERT INTO activity (user_id, by_email, action, things, detail, created_by)"
            " VALUES (%s, %s, %s, %s, %s, %s)",
            (user_id, email, action, json.dumps(things),
             json.dumps(detail) if detail else None, user_id))


async def record(request: Request, action: str, things: list[str], detail: dict | None = None) -> None:
    user = current_user(request)
    user_id = str(user["id"]) if user else None
    email = user["email"] if user else current_email(request)
    try:
        await run_in_threadpool(_insert, user_id, email, action, things, detail)
    except Exception as e:   # noqa: BLE001 — see module docstring
        logger.bind(event="activity.not_recorded", action=action).error(
            "couldn't record activity: {}", e)


def for_user(cur, user_id: str, limit: int = 50) -> list[dict]:
    cur.execute("SELECT action, things, detail, created_at FROM activity WHERE user_id = %s"
                " ORDER BY id DESC LIMIT %s", (user_id, limit))
    rows = cur.fetchall()
    for r in rows:
        r["things"] = json.loads(r["things"] or "[]")
        r["detail"] = json.loads(r["detail"]) if r["detail"] else None
    return rows
