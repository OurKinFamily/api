"""Roles, entitlements and each user's permissions — reading and changing them.

Owner only for now. Every change saves immediately and writes an audit_log
row with the old and new value (Core Rule 2). Nothing is ever hard-deleted:
removing a grant, an override, a role or a filter sets deleted_at, and
granting again brings the same row back.

Two layers, as designed (ourkin/AUTH-NOTES.md):
  - visibility: grants that add up (self, immediate_family, extended_family,
    people, circles, everything), then restrictions that cut down (never, date).
    No grants = sees nothing.
  - entitlements: what a role grants, plus per-person overrides that always
    win. Scoped entitlements carry a scope from the `scopes` table.

These endpoints only STORE permissions. Enforcing them is the next phase.
"""
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.db.users import audit, tx
from app.deps import is_owner_request
from app.log import logger
from app.routers.users_admin import _people

router = APIRouter(prefix="/admin", tags=["permissions"])

GRANT_KINDS = {"self", "immediate_family", "extended_family", "people", "circles", "everything"}
RESTRICT_KINDS = {"never", "date"}
NEEDS_PEOPLE = {"people", "never"}


def _owner(request: Request) -> dict:
    if not is_owner_request(request):
        raise HTTPException(403, "Only the owner can manage permissions for now.")
    return request.state.user


def _log(request: Request, event: str, msg: str, **kw):
    logger.bind(event=event, by=getattr(request.state, "user_email", None),
                request_id=getattr(request.state, "request_id", None), **kw).info(msg)


def _check_scope(cur, key: str, scope: str | None) -> str | None:
    """The scope to store for this entitlement, or 422. Plain on/off flags take none."""
    cur.execute("SELECT acts_on, owner_only FROM entitlements WHERE `key` = %s AND status = 'active'", (key,))
    row = cur.fetchone()
    if not row:
        raise HTTPException(404, f"No such permission: {key}")
    if row["owner_only"]:
        raise HTTPException(409, "That one is owner-only for now.")
    if row["acts_on"] is None:
        return None
    scope = scope or "all"
    cur.execute("SELECT 1 FROM scopes WHERE acts_on = %s AND `key` = %s", (row["acts_on"], scope))
    if not cur.fetchone():
        raise HTTPException(422, f"'{scope}' isn't a choice for {key}")
    return scope


# ── The catalogue ───────────────────────────────────────────────────────────

@router.get("/catalog")
async def catalog(request: Request):
    """Every active entitlement, grouped as the pages show them, plus the scope choices."""
    _owner(request)

    def work():
        with tx() as cur:
            cur.execute("SELECT `key`, label, description, group_name, acts_on, owner_only FROM entitlements"
                        " WHERE status = 'active' ORDER BY sort_order, `key`")
            ents = cur.fetchall()
            cur.execute("SELECT acts_on, `key`, label FROM scopes ORDER BY acts_on, sort_order")
            scopes = cur.fetchall()
        return ents, scopes
    ents, scopes = await run_in_threadpool(work)
    groups: dict[str, list] = {}
    for e in ents:
        groups.setdefault(e["group_name"], []).append(
            {"key": e["key"], "label": e["label"], "description": e["description"], "acts_on": e["acts_on"],
             "owner_only": bool(e["owner_only"])})
    by_kind: dict[str, list] = {}
    for s in scopes:
        by_kind.setdefault(s["acts_on"], []).append({"key": s["key"], "label": s["label"]})
    return {"groups": [{"group": g, "items": items} for g, items in groups.items()], "scopes": by_kind}


# ── Roles ───────────────────────────────────────────────────────────────────

def _role_row(cur, ident: str):
    cur.execute("SELECT id, name, description, builtin FROM roles WHERE deleted_at IS NULL"
                " AND (id = %s OR LOWER(name) = LOWER(%s))", (ident, ident))
    return cur.fetchone()


def _assignable(r) -> None:
    """Everyone is every account's already — it can't be given or taken away."""
    if r and r.get("builtin") == "everyone":
        raise HTTPException(409, "Everyone has this role already — it can't be added or removed.")


@router.get("/roles")
async def list_roles(request: Request):
    _owner(request)

    def work():
        with tx() as cur:
            cur.execute("""
                SELECT r.id, r.name, r.description, r.builtin,
                       (SELECT COUNT(*) FROM role_entitlements re
                         WHERE re.role_id = r.id AND re.deleted_at IS NULL) AS grants
                  FROM roles r WHERE r.deleted_at IS NULL
                 ORDER BY r.builtin IS NULL, r.name""")
            roles = cur.fetchall()
            cur.execute("""
                SELECT ur.role_id, u.id AS user_id, u.person_id FROM user_roles ur
                  JOIN users u ON u.id = ur.user_id
                 WHERE ur.deleted_at IS NULL AND u.status = 'active'""")
            members = cur.fetchall()
            cur.execute("SELECT COUNT(*) AS n FROM entitlements WHERE status = 'active'")
            total = cur.fetchone()["n"]
        return roles, members, total
    roles, members, total = await run_in_threadpool(work)
    people = await _people({m["person_id"] for m in members})
    out = []
    for r in roles:
        mine = [m for m in members if m["role_id"] == r["id"]]
        out.append({"id": str(r["id"]), "name": r["name"], "description": r["description"] or "",
                    "grants": r["grants"], "total": total,
                    # Everyone: every account has it; no member list to manage.
                    "everyone": r["builtin"] == "everyone",
                    "members": [{"user_id": str(m["user_id"]),
                                 "name": (people.get(m["person_id"]) or {}).get("name", "?"),
                                 "avatar": (people.get(m["person_id"]) or {}).get("avatar")} for m in mine]})
    return out


class NewRole(BaseModel):
    name: str
    description: str | None = None


@router.post("/roles")
async def create_role(body: NewRole, request: Request):
    me = _owner(request)
    name = body.name.strip()[:100]
    if not name:
        raise HTTPException(422, "Give the role a name.")

    def work():
        with tx() as cur:
            cur.execute("SELECT 1 FROM roles WHERE LOWER(name) = LOWER(%s) AND deleted_at IS NULL", (name,))
            if cur.fetchone():
                return None
            cur.execute("SELECT UUID() AS id")
            rid = cur.fetchone()["id"]
            cur.execute("INSERT INTO roles (id, name, description, created_by) VALUES (%s, %s, %s, %s)",
                        (rid, name, (body.description or "").strip() or None, me["id"]))
            audit(cur, "role_created", actor_id=me["id"], after={"role": name})
            return rid
    rid = await run_in_threadpool(work)
    if not rid:
        raise HTTPException(409, "There's already a role with that name.")
    _log(request, "role.created", f"role {name} created", role_id=str(rid))
    return {"id": str(rid), "name": name}


@router.get("/roles/{ident}")
async def get_role(ident: str, request: Request):
    _owner(request)

    def work():
        with tx() as cur:
            r = _role_row(cur, ident)
            if not r:
                return None
            cur.execute("SELECT entitlement, scope FROM role_entitlements"
                        " WHERE role_id = %s AND deleted_at IS NULL", (r["id"],))
            r["grants"] = {g["entitlement"]: g["scope"] for g in cur.fetchall()}
            cur.execute("SELECT u.id, u.person_id FROM user_roles ur JOIN users u ON u.id = ur.user_id"
                        " WHERE ur.role_id = %s AND ur.deleted_at IS NULL AND u.status = 'active'", (r["id"],))
            r["members"] = cur.fetchall()
            return r
    r = await run_in_threadpool(work)
    if not r:
        raise HTTPException(404, "No such role.")
    people = await _people({m["person_id"] for m in r["members"]})
    return {"id": str(r["id"]), "name": r["name"], "description": r["description"] or "",
            "grants": r["grants"],
            "members": [{"user_id": str(m["id"]), "name": (people.get(m["person_id"]) or {}).get("name", "?"),
                         "avatar": (people.get(m["person_id"]) or {}).get("avatar")} for m in r["members"]]}


class Grant(BaseModel):
    scope: str | None = None


@router.put("/roles/{ident}/entitlements/{key}")
async def grant_role(ident: str, key: str, body: Grant, request: Request):
    """Give a role an entitlement, or change its scope. Applies to every member at once."""
    me = _owner(request)

    def work():
        with tx() as cur:
            r = _role_row(cur, ident)
            if not r:
                raise HTTPException(404, "No such role.")
            scope = _check_scope(cur, key, body.scope)
            cur.execute("SELECT scope, deleted_at FROM role_entitlements WHERE role_id = %s AND entitlement = %s",
                        (r["id"], key))
            old = cur.fetchone()
            before = {"scope": old["scope"]} if old and old["deleted_at"] is None else None
            cur.execute("INSERT INTO role_entitlements (role_id, entitlement, scope, created_by, updated_by)"
                        " VALUES (%s, %s, %s, %s, %s) ON DUPLICATE KEY UPDATE scope = VALUES(scope),"
                        " deleted_at = NULL, updated_by = VALUES(updated_by)", (r["id"], key, scope, me["id"], me["id"]))
            audit(cur, "role_grant", actor_id=me["id"], before=before,
                  after={"role": r["name"], "entitlement": key, "scope": scope})
            return r["name"], scope
    name, scope = await run_in_threadpool(work)
    _log(request, "role.granted", f"{name} → {key} ({scope or 'on'})", role=name, entitlement=key)
    return {"ok": True, "scope": scope}


@router.delete("/roles/{ident}/entitlements/{key}")
async def revoke_role(ident: str, key: str, request: Request):
    me = _owner(request)

    def work():
        with tx() as cur:
            r = _role_row(cur, ident)
            if not r:
                raise HTTPException(404, "No such role.")
            cur.execute("SELECT scope FROM role_entitlements WHERE role_id = %s AND entitlement = %s"
                        " AND deleted_at IS NULL", (r["id"], key))
            old = cur.fetchone()
            if not old:
                return r["name"]
            cur.execute("UPDATE role_entitlements SET deleted_at = NOW(6), updated_by = %s"
                        " WHERE role_id = %s AND entitlement = %s", (me["id"], r["id"], key))
            audit(cur, "role_revoke", actor_id=me["id"], before={"role": r["name"], "entitlement": key,
                                                                  "scope": old["scope"]})
            return r["name"]
    name = await run_in_threadpool(work)
    _log(request, "role.revoked", f"{name} ✕ {key}", role=name, entitlement=key)
    return {"ok": True}


# ── One user's permissions ──────────────────────────────────────────────────

def _user_exists(cur, user_id: str) -> dict:
    cur.execute("SELECT id, is_owner FROM users WHERE id = %s", (user_id,))
    u = cur.fetchone()
    if not u:
        raise HTTPException(404, "No such user.")
    return u


@router.get("/users/{user_id}/permissions")
async def user_permissions(user_id: str, request: Request):
    _owner(request)

    def work():
        with tx() as cur:
            _user_exists(cur, user_id)
            cur.execute("SELECT r.id, r.name FROM user_roles ur JOIN roles r ON r.id = ur.role_id"
                        " WHERE ur.user_id = %s AND ur.deleted_at IS NULL AND r.deleted_at IS NULL"
                        " ORDER BY r.name", (user_id,))
            roles = cur.fetchall()
            # Everyone's grants count for every account, beside their own roles.
            cur.execute("SELECT id, name FROM roles WHERE builtin = 'everyone' AND deleted_at IS NULL")
            everyone = cur.fetchall()
            cur.execute("SELECT re.role_id, re.entitlement, re.scope FROM role_entitlements re"
                        " JOIN roles r ON r.id = re.role_id AND r.deleted_at IS NULL"
                        " WHERE re.deleted_at IS NULL AND (r.builtin = 'everyone' OR EXISTS ("
                        "   SELECT 1 FROM user_roles ur WHERE ur.role_id = re.role_id"
                        "      AND ur.user_id = %s AND ur.deleted_at IS NULL))", (user_id,))
            role_grants = cur.fetchall()
            cur.execute("SELECT entitlement, mode, scope FROM user_overrides WHERE user_id = %s"
                        " AND deleted_at IS NULL", (user_id,))
            overrides = cur.fetchall()
            cur.execute("SELECT id, kind, date_from, date_to FROM user_filters WHERE user_id = %s"
                        " AND deleted_at IS NULL ORDER BY created_at", (user_id,))
            filters = cur.fetchall()
            ids = [f["id"] for f in filters]
            picks = []
            if ids:
                cur.execute("SELECT filter_id, person_id FROM user_filter_people WHERE filter_id IN ("
                            + ",".join(["%s"] * len(ids)) + ")", ids)
                picks = cur.fetchall()
        return roles, everyone, role_grants, overrides, filters, picks
    roles, everyone, role_grants, overrides, filters, picks = await run_in_threadpool(work)
    people = await _people({p["person_id"] for p in picks})
    names = {str(r["id"]): r["name"] for r in list(roles) + list(everyone)}
    return {
        "roles": [{"id": str(r["id"]), "name": r["name"]} for r in roles],
        # first role (alphabetically) that grants a flag is the one shown as its source
        "role_grants": {g["entitlement"]: {"role": names[str(g["role_id"])], "scope": g["scope"]}
                        for g in sorted(role_grants, key=lambda g: names[str(g["role_id"])], reverse=True)},
        "overrides": {o["entitlement"]: ({"off": True} if o["mode"] == "revoke" else {"scope": o["scope"]})
                      for o in overrides},
        "filters": [{
            "id": str(f["id"]), "kind": f["kind"], "date_from": f["date_from"], "date_to": f["date_to"],
            "people": [{"id": p["person_id"], "name": (people.get(p["person_id"]) or {}).get("name", "?")}
                       for p in picks if p["filter_id"] == f["id"]],
        } for f in filters],
    }


@router.put("/users/{user_id}/roles/{role_id}")
async def add_user_role(user_id: str, role_id: str, request: Request):
    me = _owner(request)

    def work():
        with tx() as cur:
            _user_exists(cur, user_id)
            r = _role_row(cur, role_id)
            if not r:
                raise HTTPException(404, "No such role.")
            _assignable(r)
            cur.execute("INSERT INTO user_roles (user_id, role_id, created_by, updated_by) VALUES (%s, %s, %s, %s)"
                        " ON DUPLICATE KEY UPDATE deleted_at = NULL, updated_by = VALUES(updated_by)",
                        (user_id, r["id"], me["id"], me["id"]))
            audit(cur, "add_role", actor_id=me["id"], target_user_id=user_id, after={"role": r["name"]})
            return r["name"]
    name = await run_in_threadpool(work)
    _log(request, "user.role_added", f"role {name} added", user_id=user_id, role=name)
    return {"ok": True}


@router.delete("/users/{user_id}/roles/{role_id}")
async def remove_user_role(user_id: str, role_id: str, request: Request):
    me = _owner(request)

    def work():
        with tx() as cur:
            r = _role_row(cur, role_id)
            if not r:
                raise HTTPException(404, "No such role.")
            _assignable(r)
            cur.execute("UPDATE user_roles SET deleted_at = NOW(6), updated_by = %s"
                        " WHERE user_id = %s AND role_id = %s AND deleted_at IS NULL", (me["id"], user_id, r["id"]))
            if cur.rowcount:
                audit(cur, "remove_role", actor_id=me["id"], target_user_id=user_id, before={"role": r["name"]})
            return r["name"]
    name = await run_in_threadpool(work)
    _log(request, "user.role_removed", f"role {name} removed", user_id=user_id, role=name)
    return {"ok": True}


class Override(BaseModel):
    mode: str            # 'grant' | 'revoke'
    scope: str | None = None


@router.put("/users/{user_id}/overrides/{key}")
async def set_override(user_id: str, key: str, body: Override, request: Request):
    """An exception for this person that beats their roles: turn on, turn off, or re-scope."""
    me = _owner(request)
    if body.mode not in ("grant", "revoke"):
        raise HTTPException(422, "mode is grant or revoke")

    def work():
        with tx() as cur:
            _user_exists(cur, user_id)
            scope = _check_scope(cur, key, body.scope) if body.mode == "grant" else None
            cur.execute("SELECT mode, scope FROM user_overrides WHERE user_id = %s AND entitlement = %s"
                        " AND deleted_at IS NULL", (user_id, key))
            old = cur.fetchone()
            cur.execute("INSERT INTO user_overrides (user_id, entitlement, mode, scope, created_by, updated_by)"
                        " VALUES (%s, %s, %s, %s, %s, %s) ON DUPLICATE KEY UPDATE mode = VALUES(mode),"
                        " scope = VALUES(scope), deleted_at = NULL, updated_by = VALUES(updated_by)",
                        (user_id, key, body.mode, scope, me["id"], me["id"]))
            audit(cur, "override", actor_id=me["id"], target_user_id=user_id, before=old,
                  after={"entitlement": key, "mode": body.mode, "scope": scope})
            return scope
    scope = await run_in_threadpool(work)
    _log(request, "user.override_set", f"{key} {body.mode} ({scope or '-'})", user_id=user_id, entitlement=key)
    return {"ok": True, "scope": scope}


@router.delete("/users/{user_id}/overrides/{key}")
async def clear_override(user_id: str, key: str, request: Request):
    """Back to whatever their roles say."""
    me = _owner(request)

    def work():
        with tx() as cur:
            cur.execute("SELECT mode, scope FROM user_overrides WHERE user_id = %s AND entitlement = %s"
                        " AND deleted_at IS NULL", (user_id, key))
            old = cur.fetchone()
            if not old:
                return
            cur.execute("UPDATE user_overrides SET deleted_at = NOW(6), updated_by = %s"
                        " WHERE user_id = %s AND entitlement = %s", (me["id"], user_id, key))
            audit(cur, "override_cleared", actor_id=me["id"], target_user_id=user_id,
                  before={"entitlement": key, **old})
    await run_in_threadpool(work)
    _log(request, "user.override_cleared", f"{key} back to role", user_id=user_id, entitlement=key)
    return {"ok": True}


class NewFilter(BaseModel):
    kind: str
    people: list[str] = []
    date_from: int | None = None
    date_to: int | None = None


@router.post("/users/{user_id}/filters")
async def add_filter(user_id: str, body: NewFilter, request: Request):
    """A visibility grant (adds what they can see) or restriction (takes away)."""
    me = _owner(request)
    if body.kind not in GRANT_KINDS | RESTRICT_KINDS:
        raise HTTPException(422, f"Unknown kind: {body.kind}")
    if body.kind in NEEDS_PEOPLE and not body.people:
        raise HTTPException(422, "Pick at least one person.")
    if body.kind == "date" and body.date_from is None and body.date_to is None:
        raise HTTPException(422, "Give a from or to year.")
    if body.people:
        found = await _people(set(body.people))
        if len(found) != len(set(body.people)):
            raise HTTPException(422, "Someone picked isn't in the tree.")

    def work():
        with tx() as cur:
            _user_exists(cur, user_id)
            cur.execute("SELECT UUID() AS id")
            fid = cur.fetchone()["id"]
            cur.execute("INSERT INTO user_filters (id, user_id, kind, date_from, date_to, created_by)"
                        " VALUES (%s, %s, %s, %s, %s, %s)",
                        (fid, user_id, body.kind, body.date_from, body.date_to, me["id"]))
            for pid in dict.fromkeys(body.people):
                cur.execute("INSERT INTO user_filter_people (filter_id, person_id, created_by) VALUES (%s, %s, %s)",
                            (fid, pid, me["id"]))
            audit(cur, "add_filter", actor_id=me["id"], target_user_id=user_id,
                  after={"kind": body.kind, "people": body.people, "from": body.date_from, "to": body.date_to})
            return fid
    fid = await run_in_threadpool(work)
    _log(request, "user.filter_added", f"visibility {body.kind} added", user_id=user_id, kind=body.kind)
    return {"id": str(fid)}


@router.delete("/users/{user_id}/filters/{filter_id}")
async def remove_filter(user_id: str, filter_id: str, request: Request):
    me = _owner(request)

    def work():
        with tx() as cur:
            cur.execute("SELECT kind, date_from, date_to FROM user_filters WHERE id = %s AND user_id = %s"
                        " AND deleted_at IS NULL", (filter_id, user_id))
            old = cur.fetchone()
            if not old:
                return
            cur.execute("UPDATE user_filters SET deleted_at = NOW(6), updated_by = %s WHERE id = %s",
                        (me["id"], filter_id))
            audit(cur, "remove_filter", actor_id=me["id"], target_user_id=user_id, before=old)
    await run_in_threadpool(work)
    _log(request, "user.filter_removed", "visibility filter removed", user_id=user_id)
    return {"ok": True}
