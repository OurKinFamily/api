"""effective = (roles ∪ own grants) − own revokes; the owner gets everything."""
from app.auth.permissions import effective_entitlements


class FakeCursor:
    """Answers the three queries effective_entitlements makes, in order."""
    def __init__(self, catalog=(), role_rows=(), override_rows=()):
        self.answers = {"catalog": list(catalog), "roles": list(role_rows), "overrides": list(override_rows)}
        self.last = None

    def execute(self, sql, params=None):
        self.last = "overrides" if "user_overrides" in sql else "roles" if "user_roles" in sql else "catalog"

    def fetchall(self):
        return self.answers[self.last]


def test_owner_gets_every_active_flag():
    cur = FakeCursor(catalog=[{"key": "CAN_SEARCH", "acts_on": None},
                              {"key": "CAN_EDIT_DATES", "acts_on": "photos"}])
    assert effective_entitlements(cur, {"is_owner": True}) == {"CAN_SEARCH": None, "CAN_EDIT_DATES": "all"}


def test_no_roles_and_no_exceptions_means_nothing():
    assert effective_entitlements(FakeCursor(), {"id": "u", "is_owner": False}) == {}


def test_widest_scope_wins_across_roles():
    cur = FakeCursor(role_rows=[{"entitlement": "CAN_EDIT_DATES", "scope": "in"},
                                {"entitlement": "CAN_EDIT_DATES", "scope": "all"},
                                {"entitlement": "CAN_EDIT_DATES", "scope": "immediate_family"}])
    assert effective_entitlements(cur, {"id": "u"}) == {"CAN_EDIT_DATES": "all"}


def test_own_exceptions_beat_roles():
    cur = FakeCursor(
        role_rows=[{"entitlement": "CAN_OPEN_ALBUMS", "scope": None},
                   {"entitlement": "CAN_EDIT_DESCRIPTIONS", "scope": "in"}],
        override_rows=[{"entitlement": "CAN_OPEN_ALBUMS", "mode": "revoke", "scope": None},
                       {"entitlement": "CAN_EDIT_DESCRIPTIONS", "mode": "grant", "scope": "all"},
                       {"entitlement": "CAN_SEARCH", "mode": "grant", "scope": None}])
    assert effective_entitlements(cur, {"id": "u"}) == {"CAN_EDIT_DESCRIPTIONS": "all", "CAN_SEARCH": None}


def test_owner_only_flags_count_for_nobody_else():
    """Both the role query and the exceptions query skip owner-only flags, so
    a stray grant of one (made before it was marked) does nothing."""
    seen = []

    class Spy(FakeCursor):
        def execute(self, sql, params=None):
            seen.append(sql)
            super().execute(sql, params)
    effective_entitlements(Spy(), {"id": "u"})
    assert len(seen) == 2 and all("e.owner_only = 0" in q for q in seen)


def test_granting_an_owner_only_flag_is_refused():
    import pytest
    from fastapi import HTTPException
    from app.routers.permissions_admin import _check_scope

    class Cur:
        def execute(self, sql, params=None): pass
        def fetchone(self): return {"acts_on": None, "owner_only": 1}
    with pytest.raises(HTTPException) as e:
        _check_scope(Cur(), "CAN_RUN_JOBS", None)
    assert e.value.status_code == 409
