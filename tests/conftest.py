"""Shared test setup.

Who is asking has no built-in default any more (see app.deps.current_email),
so tests say it out loud: every test runs as an admin unless it changes
DEV_USER_EMAIL itself. Before, they silently ran as the owner because the
fallback was hardcoded — which is exactly the default that was removed.
"""
import pytest

from app.deps import ADMIN_EMAILS


@pytest.fixture(autouse=True)
def _signed_in_as_admin(monkeypatch):
    monkeypatch.setenv("DEV_USER_EMAIL", next(iter(ADMIN_EMAILS)))
