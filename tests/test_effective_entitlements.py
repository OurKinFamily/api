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
