"""What a signed-in person may do: the ONE place that works it out.

    effective = (everything their roles grant  ∪  their own grants)  −  their own revokes

Their own overrides always beat their roles. The owner gets every active
entitlement, unscoped-to-everything, always. Result: { KEY: scope | None },
where None means a plain on/off flag that is on.

When someone holds several roles that grant the same flag with different
scopes, the widest wins ('all' beats anything narrower) — a second role should
only ever add, never quietly shrink what the first allowed.

Owner-only flags (entitlements.owner_only — the Manage, Admin and Design
pages and their work, for now) count for nobody but the owner, whatever a
role or exception says; the grant endpoints refuse them too.

Visibility (which photos and people exist for them) is a separate question,
answered elsewhere; this is only the entitlements layer.
"""


def effective_entitlements(cur, user: dict) -> dict:
    if user.get("is_owner"):
        cur.execute("SELECT `key`, acts_on FROM entitlements WHERE status = 'active'")
        return {r["key"]: ("all" if r["acts_on"] else None) for r in cur.fetchall()}

    # Their roles, plus the built-in Everyone role that every account has
    # (Stephen, 2026-11-29: the basics from day one; db 021).
    cur.execute("""
        SELECT re.entitlement, re.scope
          FROM roles r
          JOIN role_entitlements re ON re.role_id = r.id AND re.deleted_at IS NULL
          JOIN entitlements e ON e.`key` = re.entitlement AND e.status = 'active' AND e.owner_only = 0
         WHERE r.deleted_at IS NULL
           AND (r.builtin = 'everyone'
                OR EXISTS (SELECT 1 FROM user_roles ur
                            WHERE ur.role_id = r.id AND ur.user_id = %s AND ur.deleted_at IS NULL))""",
                (user["id"],))
    out: dict = {}
    for row in cur.fetchall():
        key, scope = row["entitlement"], row["scope"]
        if key not in out or scope == "all":
            out[key] = scope

    cur.execute("""
        SELECT o.entitlement, o.mode, o.scope
          FROM user_overrides o
          JOIN entitlements e ON e.`key` = o.entitlement AND e.status = 'active' AND e.owner_only = 0
         WHERE o.user_id = %s AND o.deleted_at IS NULL""", (user["id"],))
    for o in cur.fetchall():
        if o["mode"] == "revoke":
            out.pop(o["entitlement"], None)
        else:
            out[o["entitlement"]] = o["scope"]
    return out
