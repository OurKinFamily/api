"""The Users admin page: who can sign in, who's invited, who's asking.

Owner only for now — becomes CAN_VIEW_USERS once entitlements are enforced.
Accounts come from the users database; names and portraits from the graph
(users.person_id → Person), looked up in one batch so the page costs one
Cypher query however many people there are.
"""
from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from app.db.neo4j import get_session
from app.db.users import tx
from app.deps import is_owner_request

router = APIRouter(prefix="/admin/users", tags=["users"])


def _iso(dt):
    # The users DB runs in UTC and stores naive DATETIMEs; say so, or a browser
    # reads them as local time and "last seen" drifts by the UTC offset.
    return dt.isoformat() + "Z" if dt else None


def _load():
    with tx() as cur:
        cur.execute("""
            SELECT u.id, u.email, u.person_id, u.is_owner, u.status, u.last_seen_at, u.created_at,
                   GROUP_CONCAT(r.name ORDER BY r.name SEPARATOR '\\t') AS roles
              FROM users u
              LEFT JOIN user_roles ur ON ur.user_id = u.id AND ur.deleted_at IS NULL
              LEFT JOIN roles r ON r.id = ur.role_id AND r.deleted_at IS NULL
             GROUP BY u.id
             ORDER BY u.is_owner DESC, u.status, u.created_at""")
        users = cur.fetchall()
        cur.execute("""
            SELECT i.id, i.email, i.person_id, i.status, i.created_at, i.sent_at,
                   inviter.person_id AS inviter_person,
                   GROUP_CONCAT(r.name ORDER BY r.name SEPARATOR '\\t') AS roles
              FROM invites i
              JOIN users inviter ON inviter.id = i.invited_by
              LEFT JOIN invite_roles ir ON ir.invite_id = i.id
              LEFT JOIN roles r ON r.id = ir.role_id
             WHERE i.deleted_at IS NULL AND i.status IN ('awaiting_approval', 'sent')
             GROUP BY i.id
             ORDER BY i.created_at DESC""")
        invites = cur.fetchall()
        cur.execute("""
            SELECT id, name, email, message, created_at
              FROM join_requests
             WHERE deleted_at IS NULL AND status = 'pending'
             ORDER BY created_at DESC""")
        requests = cur.fetchall()
    return users, invites, requests


async def _people(ids: set[str]) -> dict:
    if not ids:
        return {}
    async with get_session() as s:
        rows = await (await s.run(
            "MATCH (p:Person) WHERE p.id IN $ids RETURN p.id AS id, p.name AS name, p.avatar AS avatar",
            ids=list(ids))).data()
    return {r["id"]: r for r in rows}


def _roles(cell):
    return cell.split("\t") if cell else []


@router.get("")
async def list_users(request: Request):
    if not is_owner_request(request):
        raise HTTPException(403, "Only the owner can see users for now.")
    users, invites, requests = await run_in_threadpool(_load)
    people = await _people({u["person_id"] for u in users}
                           | {i["person_id"] for i in invites}
                           | {i["inviter_person"] for i in invites})

    def person(pid):
        p = people.get(pid) or {}
        return {"person_id": pid, "name": p.get("name") or "(not in the tree)",
                "avatar": p.get("avatar")}   # a path; the app builds the URL

    def first(pid):
        return (people.get(pid, {}).get("name") or "someone").split(" ")[0]

    return {
        "members": [{
            "id": str(u["id"]), "email": u["email"], **person(u["person_id"]),
            "owner": bool(u["is_owner"]), "status": u["status"], "roles": _roles(u["roles"]),
            "last_seen": _iso(u["last_seen_at"]), "joined": _iso(u["created_at"]),
        } for u in users],
        "invites": [{
            "id": str(i["id"]), "email": i["email"], **person(i["person_id"]),
            "roles": _roles(i["roles"]), "by": first(i["inviter_person"]),
            "sent": _iso(i["sent_at"] or i["created_at"]),
            "awaiting_approval": i["status"] == "awaiting_approval",
        } for i in invites],
        "requests": [{
            "id": str(r["id"]), "name": r["name"], "email": r["email"],
            "message": r["message"] or "", "asked": _iso(r["created_at"]),
        } for r in requests],
    }


# ── One user ────────────────────────────────────────────────────────────────

def _load_one(user_id: str):
    with tx() as cur:
        cur.execute("""
            SELECT u.id, u.email, u.person_id, u.is_owner, u.status, u.last_seen_at, u.created_at,
                   GROUP_CONCAT(r.name ORDER BY r.name SEPARATOR '\\t') AS roles
              FROM users u
              LEFT JOIN user_roles ur ON ur.user_id = u.id AND ur.deleted_at IS NULL
              LEFT JOIN roles r ON r.id = ur.role_id AND r.deleted_at IS NULL
             WHERE u.id = %s GROUP BY u.id""", (user_id,))
        u = cur.fetchone()
        if not u:
            return None
        cur.execute("SELECT COUNT(*) AS n FROM login_attempts WHERE email = %s AND succeeded = 1"
                    " AND created_at > NOW(6) - INTERVAL 30 DAY", (u["email"],))
        u["logins30"] = cur.fetchone()["n"]
        cur.execute("SELECT device, created_at, last_used_at FROM sessions WHERE user_id = %s"
                    " AND revoked_at IS NULL AND expires_at > NOW(6) ORDER BY last_used_at DESC", (user_id,))
        u["sessions"] = cur.fetchall()
        cur.execute("""
            SELECT a.action, a.created_at, a.after_value, actor.person_id AS actor_person, actor.is_owner AS actor_owner
              FROM audit_log a LEFT JOIN users actor ON actor.id = a.actor_id
             WHERE a.target_user_id = %s OR (a.action = 'invite' AND JSON_VALUE(a.after_value, '$.email') = %s)
             ORDER BY a.id DESC LIMIT 50""", (user_id, u["email"]))
        u["audit"] = cur.fetchall()
        from app.services.activity import for_user
        u["activity"] = for_user(cur, user_id)
        return u


AUDIT_WORDS = {
    "owner_created": "created the owner account", "invite": "sent the invitation",
    "invite_accepted": "accepted the invitation", "password_reset": "changed the password with a reset link",
    "reset_link_sent": "sent a password reset link", "signed_out_everywhere": "signed out every device",
    "disabled": "disabled the account", "enabled": "re-enabled the account",
    "add_role": "added a role", "remove_role": "removed a role",
    "override": "changed a permission", "override_cleared": "put a permission back to the role's",
    "add_filter": "added a visibility rule", "remove_filter": "removed a visibility rule",
    "relink_person": "linked the account to a different person",
}


@router.get("/{user_id}")
async def get_user(user_id: str, request: Request):
    if not is_owner_request(request):
        raise HTTPException(403, "Only the owner can see users for now.")
    u = await run_in_threadpool(_load_one, user_id)
    if not u:
        raise HTTPException(404, "No such user.")
    people = await _people({u["person_id"]} | {a["actor_person"] for a in u["audit"] if a["actor_person"]})
    p = people.get(u["person_id"]) or {}
    return {
        "id": str(u["id"]), "email": u["email"], "person_id": u["person_id"],
        "name": p.get("name") or "(not in the tree)", "avatar": p.get("avatar"),
        "owner": bool(u["is_owner"]), "status": u["status"], "roles": _roles(u["roles"]),
        "last_seen": _iso(u["last_seen_at"]), "joined": _iso(u["created_at"]),
        "logins30": u["logins30"],
        "sessions": [{"device": s["device"] or "Unknown device", "since": _iso(s["created_at"]),
                      "last_used": _iso(s["last_used_at"])} for s in u["sessions"]],
        "audit": [{
            "who": "The owner" if a["actor_owner"] else
                   ((people.get(a["actor_person"]) or {}).get("name", "System").split(" ")[0]
                    if a["actor_person"] else "System"),
            "what": AUDIT_WORDS.get(a["action"], a["action"].replace("_", " ")),
            "when": _iso(a["created_at"]),
        } for a in u["audit"]],
        "activity": [{"action": a["action"], "things": a["things"], "detail": a["detail"],
                      "when": _iso(a["created_at"])} for a in u["activity"]],
    }


def _owner(request: Request) -> dict:
    if not is_owner_request(request):
        raise HTTPException(403, "Only the owner can change users for now.")
    return request.state.user


def _act(request: Request, event: str, msg: str, **kw):
    from app.log import logger
    logger.bind(event=event, by=getattr(request.state, "user_email", None),
                request_id=getattr(request.state, "request_id", None), **kw).info(msg)


@router.post("/{user_id}/password-reset")
async def send_reset(user_id: str, request: Request):
    """Make a one-hour reset link. Email isn't wired, so it comes back to copy."""
    from app.auth.secrets import new_token
    from app.config import settings
    from app.db.users import audit
    me = _owner(request)
    raw, digest = new_token()

    def work():
        with tx() as cur:
            cur.execute("SELECT email, status FROM users WHERE id = %s", (user_id,))
            u = cur.fetchone()
            if not u:
                return None
            cur.execute("INSERT INTO password_resets (token_hash, user_id, expires_at, created_by)"
                        " VALUES (%s, %s, NOW(6) + INTERVAL 1 HOUR, %s)", (digest, user_id, me["id"]))
            audit(cur, "reset_link_sent", actor_id=me["id"], target_user_id=user_id)
            return u
    u = await run_in_threadpool(work)
    if not u:
        raise HTTPException(404, "No such user.")
    _act(request, "user.reset_link_sent", f"reset link made for {u['email']}", user_id=user_id)
    return {"link": f"{settings.app_base_url}/auth/reset-password/{raw}"}


@router.post("/{user_id}/sign-out-everywhere")
async def sign_out_everywhere(user_id: str, request: Request):
    from app.auth import sessions
    from app.db.users import audit
    me = _owner(request)

    def work():
        with tx() as cur:
            sessions.revoke_all(cur, user_id)
            audit(cur, "signed_out_everywhere", actor_id=me["id"], target_user_id=user_id)
    await run_in_threadpool(work)
    _act(request, "user.signed_out_everywhere", "all sessions revoked", user_id=user_id)
    return {"ok": True}


async def _set_status(user_id: str, request: Request, status: str):
    from app.auth import sessions
    from app.db.users import audit
    me = _owner(request)

    def work():
        with tx() as cur:
            cur.execute("SELECT is_owner, status FROM users WHERE id = %s", (user_id,))
            u = cur.fetchone()
            if not u:
                return "missing"
            if u["is_owner"]:
                return "owner"
            cur.execute("UPDATE users SET status = %s, updated_by = %s WHERE id = %s", (status, me["id"], user_id))
            if status == "disabled":
                sessions.revoke_all(cur, user_id)   # out immediately, not at next expiry
            audit(cur, "disabled" if status == "disabled" else "enabled", actor_id=me["id"],
                  target_user_id=user_id, before={"status": u["status"]}, after={"status": status})
            return "ok"
    outcome = await run_in_threadpool(work)
    if outcome == "missing":
        raise HTTPException(404, "No such user.")
    if outcome == "owner":
        raise HTTPException(409, "The owner account can't be disabled.")
    _act(request, f"user.{'disabled' if status == 'disabled' else 'enabled'}", f"account {status}", user_id=user_id)
    return {"ok": True, "status": status}


@router.post("/{user_id}/disable")
async def disable(user_id: str, request: Request):
    return await _set_status(user_id, request, "disabled")


@router.post("/{user_id}/enable")
async def enable(user_id: str, request: Request):
    return await _set_status(user_id, request, "active")
