"""Signing in, invitations, password resets, asking to join.

Design: ourkin/AUTH-NOTES.md. Accounts live in the users database (MariaDB);
who someone IS lives in the graph (users.person_id → Person.id).

Email isn't wired yet: every message that would be sent is written to the log
instead (event "email.would_send"; the link itself only when running locally),
so the whole flow can be tested locally by copying the link out of the api log.

Messages to the person never reveal whether an email has an account: login
fails the same way for a wrong password and an unknown address, and "forgot
password" says the same thing either way.
"""
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.auth import sessions
from app.auth.secrets import check_password, hash_password, hash_token, new_token, password_problem
from app.config import settings
from app.services import email as mail
from app.db.neo4j import get_session
from app.db.users import audit, tx
from app.deps import current_user, is_owner_request
from app.log import logger

router = APIRouter(prefix="/auth", tags=["auth"])

LOCKOUT_TRIES = 10
LOCKOUT_MINUTES = 15
RESET_HOURS = 1
BAD_LOGIN = "That email and password don't match. Check both and try again."


def _ctx(request: Request) -> dict:
    return {"by": getattr(request.state, "user_email", None),
            "request_id": getattr(request.state, "request_id", None)}


def _log(request: Request, event: str, msg: str, **kw):
    logger.bind(event=event, by=getattr(request.state, "user_email", None),
                request_id=getattr(request.state, "request_id", None), **kw).info(msg)


async def _person_name(person_id: str) -> str | None:
    async with get_session() as s:
        rec = await (await s.run("MATCH (p:Person {id: $id}) RETURN p.name AS name", id=person_id)).single()
    return rec["name"] if rec else None


def _first_name(full: str) -> str:
    return (full or "").split()[0] if (full or "").strip() else "there"


def _norm(email: str) -> str:
    return (email or "").strip().lower()


# ── Sign in / out / who am I ────────────────────────────────────────────────

class Login(BaseModel):
    email: str
    password: str


@router.post("/login")
async def login(body: Login, request: Request):
    email = _norm(body.email)
    ip = request.client.host if request.client else None

    def work():
        with tx() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM login_attempts WHERE email = %s AND succeeded = 0"
                        " AND created_at > NOW(6) - INTERVAL %s MINUTE", (email, LOCKOUT_MINUTES))
            if cur.fetchone()["n"] >= LOCKOUT_TRIES:
                return "locked", None
            cur.execute("SELECT id, password_hash, status FROM users WHERE email = %s", (email,))
            u = cur.fetchone()
            ok = bool(u and u["status"] == "active" and check_password(body.password, u["password_hash"]))
            cur.execute("INSERT INTO login_attempts (email, ip, succeeded, created_by) VALUES (%s, %s, %s, %s)",
                        (email, ip, ok, u["id"] if ok else None))
            if not ok:
                return "bad", None
            cur.execute("UPDATE users SET last_seen_at = NOW(6) WHERE id = %s", (u["id"],))
            return "ok", sessions.create(cur, u["id"], request)

    outcome, raw = await run_in_threadpool(work)
    if outcome == "locked":
        raise HTTPException(429, f"Too many tries. Wait {LOCKOUT_MINUTES} minutes, or reset your password.")
    if outcome == "bad":
        _log(request, "auth.login_failed", f"failed sign-in for {email}", email=email)
        raise HTTPException(401, BAD_LOGIN)
    _log(request, "auth.signed_in", f"{email} signed in", email=email)
    resp = JSONResponse({"ok": True})
    sessions.set_cookie(resp, raw, request)
    return resp


@router.post("/logout")
async def logout(request: Request):
    raw = request.cookies.get(sessions.COOKIE)
    if raw and settings.users_db_url:
        def work():
            with tx() as cur:
                sessions.revoke(cur, raw)
        await run_in_threadpool(work)
    resp = JSONResponse({"ok": True})
    sessions.clear_cookie(resp)
    return resp


@router.get("/me")
async def me(request: Request):
    """The signed-in account and what it may do, or 401.

    `entitlements` is { KEY: scope | null } — everything their roles grant plus
    their own exceptions (app.auth.permissions). The app decides which pages
    to show from it; the api will check the same thing on every request.
    """
    user = current_user(request)
    if not user:
        raise HTTPException(401, "Not signed in")
    ents = user.get("entitlements") or {}   # worked out by SessionMiddleware
    return {"id": str(user["id"]), "email": user["email"], "person_id": user["person_id"],
            "person_name": await _person_name(user["person_id"]), "is_owner": user["is_owner"],
            "entitlements": ents}


# ── Invitations ─────────────────────────────────────────────────────────────

INVITE_GRANTS = ("immediate_family", "extended_family", "everything")


class NewInvite(BaseModel):
    email: str
    person_id: str
    role_ids: list[str] = []
    # What they'll see (app.auth.scope) — chosen in the invite dialog so the
    # account arrives ready; applied on accept. Empty = just themselves.
    grants: list[str] = []


@router.post("/invites")
async def create_invite(body: NewInvite, request: Request):
    """Invite someone. Owner only for now (CAN_INVITE + approval comes with entitlements)."""
    if not is_owner_request(request):
        raise HTTPException(403, "Only the owner can invite people for now.")
    email = _norm(body.email)
    if "@" not in email:
        raise HTTPException(422, "That doesn't look like an email address.")
    if any(g not in INVITE_GRANTS for g in body.grants):
        raise HTTPException(422, "Unknown scope.")
    name = await _person_name(body.person_id)
    if not name:
        raise HTTPException(422, "Every account belongs to a person in the tree — pick one.")
    me_ = current_user(request)
    raw, digest = new_token()

    def work():
        with tx() as cur:
            cur.execute("SELECT 1 FROM users WHERE email = %s", (email,))
            if cur.fetchone():
                return None
            cur.execute("SELECT UUID() AS id")
            invite_id = cur.fetchone()["id"]
            cur.execute("INSERT INTO invites (id, token_hash, email, person_id, invited_by, status, sent_at, created_by)"
                        " VALUES (%s, %s, %s, %s, %s, 'sent', NOW(6), %s)",
                        (invite_id, digest, email, body.person_id, me_["id"], me_["id"]))
            for rid in body.role_ids:
                # Everyone needn't be given — every account has it.
                cur.execute("INSERT INTO invite_roles (invite_id, role_id, created_by)"
                            " SELECT %s, id, %s FROM roles WHERE id = %s AND builtin IS NULL AND deleted_at IS NULL",
                            (invite_id, me_["id"], rid))
            for kind in dict.fromkeys(body.grants):
                cur.execute("INSERT INTO invite_grants (invite_id, kind, created_by) VALUES (%s, %s, %s)",
                            (invite_id, kind, me_["id"]))
            audit(cur, "invite", actor_id=me_["id"],
                  after={"email": email, "person_id": body.person_id, "roles": body.role_ids,
                         "grants": list(dict.fromkeys(body.grants))})
            return invite_id

    invite_id = await run_in_threadpool(work)
    if not invite_id:
        raise HTTPException(409, "Someone already has an account with that email.")
    link = f"{settings.app_base_url}/auth/invite/{raw}"
    subject, text, html_body = mail.invite(_first_name(name), link)
    emailed = await mail.send(email, subject, text, html_body, link=link, ctx=_ctx(request))
    _log(request, "user.invited", f"invited {email} as {name}", invite_id=str(invite_id), email=email,
         emailed=emailed)
    # The owner still gets the link, to copy by hand if the email didn't go.
    return {"id": str(invite_id), "link": link, "emailed": emailed}


def _open_invite(cur, raw: str):
    cur.execute("SELECT i.id, i.email, i.person_id, i.invited_by, i.status FROM invites i"
                " WHERE i.token_hash = %s AND i.deleted_at IS NULL", (hash_token(raw),))
    inv = cur.fetchone()
    return inv if inv and inv["status"] == "sent" else None


@router.get("/invite/{token}")
async def read_invite(token: str):
    """What the invite page shows: who it's for, who sent it. 404 if used or cancelled."""
    def work():
        with tx() as cur:
            inv = _open_invite(cur, token)
            if not inv:
                return None
            cur.execute("SELECT person_id FROM users WHERE id = %s", (inv["invited_by"],))
            inv["inviter_person"] = (cur.fetchone() or {}).get("person_id")
            return inv
    inv = await run_in_threadpool(work)
    if not inv:
        raise HTTPException(404, "This invitation isn't active.")
    name = await _person_name(inv["person_id"])
    inviter = await _person_name(inv["inviter_person"]) if inv["inviter_person"] else None
    return {"email": inv["email"], "name": (name or "").split(" ")[0] or None, "full_name": name,
            "invited_by": (inviter or "").split(" ")[0] or None}


class Accept(BaseModel):
    password: str


@router.post("/invite/{token}/accept")
async def accept_invite(token: str, body: Accept, request: Request):
    problem = password_problem(body.password)
    if problem:
        raise HTTPException(422, problem)

    def work():
        with tx() as cur:
            inv = _open_invite(cur, token)
            if not inv:
                return None, None
            cur.execute("SELECT UUID() AS id")
            uid = cur.fetchone()["id"]
            cur.execute("INSERT INTO users (id, email, password_hash, person_id, last_seen_at, created_by)"
                        " VALUES (%s, %s, %s, %s, NOW(6), %s)",
                        (uid, inv["email"], hash_password(body.password), inv["person_id"], inv["invited_by"]))
            cur.execute("INSERT INTO user_roles (user_id, role_id, created_by)"
                        " SELECT %s, role_id, %s FROM invite_roles WHERE invite_id = %s",
                        (uid, inv["invited_by"], inv["id"]))
            # The scope chosen when inviting becomes theirs, recorded as the
            # inviter's doing — same as the roles.
            cur.execute("INSERT INTO user_filters (user_id, kind, created_by)"
                        " SELECT %s, kind, %s FROM invite_grants WHERE invite_id = %s",
                        (uid, inv["invited_by"], inv["id"]))
            cur.execute("UPDATE invites SET status = 'accepted', accepted_at = NOW(6), accepted_user = %s,"
                        " updated_by = %s WHERE id = %s", (uid, uid, inv["id"]))
            audit(cur, "invite_accepted", actor_id=uid, target_user_id=uid, after={"email": inv["email"]})
            return uid, sessions.create(cur, uid, request)

    uid, raw = await run_in_threadpool(work)
    if not uid:
        raise HTTPException(404, "This invitation isn't active.")
    _log(request, "user.joined", "invite accepted", user_id=str(uid))
    resp = JSONResponse({"ok": True})
    sessions.set_cookie(resp, raw, request)
    return resp


# ── Forgot / reset password ─────────────────────────────────────────────────

class Forgot(BaseModel):
    email: str


@router.post("/forgot-password")
async def forgot_password(body: Forgot, request: Request):
    email = _norm(body.email)
    raw, digest = new_token()

    def work():
        with tx() as cur:
            cur.execute("SELECT id FROM users WHERE email = %s AND status = 'active'", (email,))
            u = cur.fetchone()
            if not u:
                return False
            cur.execute("INSERT INTO password_resets (token_hash, user_id, expires_at, created_by)"
                        " VALUES (%s, %s, NOW(6) + INTERVAL %s HOUR, %s)", (digest, u["id"], RESET_HOURS, u["id"]))
            return True

    if await run_in_threadpool(work):
        link = f"{settings.app_base_url}/auth/reset-password/{raw}"
        subject, text, html_body = mail.reset(link, RESET_HOURS)
        await mail.send(email, subject, text, html_body, link=link, ctx=_ctx(request))
    # Same answer either way — never reveal who has an account.
    return {"ok": True}


class Reset(BaseModel):
    password: str


@router.post("/reset-password/{token}")
async def reset_password(token: str, body: Reset, request: Request):
    problem = password_problem(body.password)
    if problem:
        raise HTTPException(422, problem)

    def work():
        with tx() as cur:
            cur.execute("SELECT id, user_id FROM password_resets WHERE token_hash = %s"
                        " AND used_at IS NULL AND expires_at > NOW(6)", (hash_token(token),))
            r = cur.fetchone()
            if not r:
                return None
            cur.execute("UPDATE users SET password_hash = %s, updated_by = %s WHERE id = %s",
                        (hash_password(body.password), r["user_id"], r["user_id"]))
            cur.execute("UPDATE password_resets SET used_at = NOW(6) WHERE id = %s", (r["id"],))
            sessions.revoke_all(cur, r["user_id"])   # signed out everywhere else
            audit(cur, "password_reset", actor_id=r["user_id"], target_user_id=r["user_id"])
            return r["user_id"]

    uid = await run_in_threadpool(work)
    if not uid:
        raise HTTPException(404, "This link has expired.")
    _log(request, "user.password_reset", "password changed via reset link", user_id=str(uid))
    return {"ok": True}


# ── Ask to join ─────────────────────────────────────────────────────────────

class JoinRequest(BaseModel):
    name: str
    email: str
    message: str | None = None
    website: str | None = None   # honeypot: hidden from people, bots fill it in


@router.post("/request-access")
async def request_access(body: JoinRequest, request: Request):
    if body.website:          # a bot — say thanks and drop it
        return {"ok": True}
    name, email = body.name.strip()[:255], _norm(body.email)
    if not name or "@" not in email:
        raise HTTPException(422, "Add your name and an email address.")

    def work():
        with tx() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM join_requests WHERE email = %s"
                        " AND created_at > NOW(6) - INTERVAL 1 DAY", (email,))
            if cur.fetchone()["n"] >= 3:
                return
            cur.execute("INSERT INTO join_requests (name, email, message) VALUES (%s, %s, %s)",
                        (name, email, (body.message or "").strip()[:4000] or None))

    await run_in_threadpool(work)
    _log(request, "user.asked_to_join", f"{name} <{email}> asked to join", email=email)
    return {"ok": True}
