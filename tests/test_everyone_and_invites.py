"""The Everyone role and what an invite brings (Stephen, 2026-11-29)."""
import pytest
from fastapi import HTTPException

from app.auth.permissions import effective_entitlements
from app.routers.auth import INVITE_GRANTS, NewInvite
from app.routers.permissions_admin import _assignable


class _Cur:
    """Records the query effective_entitlements runs for a non-owner."""
    def __init__(self):
        self.sql = []
        self._rows = []

    def execute(self, sql, params=None):
        self.sql.append(sql)
        self._rows = [{"entitlement": "CAN_VIEW_PHOTOS", "scope": "all"}] if "role_entitlements" in sql else []

    def fetchall(self):
        return self._rows


def test_every_account_gets_the_everyone_role():
    cur = _Cur()
    out = effective_entitlements(cur, {"id": "u1", "is_owner": False})
    assert "r.builtin = 'everyone'" in cur.sql[0]          # no user_roles row needed
    assert out == {"CAN_VIEW_PHOTOS": "all"}


def test_everyone_cant_be_given_or_taken_away():
    with pytest.raises(HTTPException) as e:
        _assignable({"name": "Everyone", "builtin": "everyone"})
    assert e.value.status_code == 409
    _assignable({"name": "Family", "builtin": None})          # ordinary roles are fine


def test_an_invite_can_carry_scope():
    assert set(INVITE_GRANTS) == {"immediate_family", "extended_family", "everything"}
    inv = NewInvite(email="a@example.com", person_id="p1", role_ids=["r1"], grants=["immediate_family"])
    assert inv.grants == ["immediate_family"]
    assert NewInvite(email="a@example.com", person_id="p1").grants == []   # just themselves
