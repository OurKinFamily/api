"""Shared test setup.

Who is asking has no built-in default any more (see app.deps.current_email),
so tests say it out loud: every test runs as an admin unless it changes
DEV_USER_EMAIL itself. Before, they silently ran as the owner because the
fallback was hardcoded — which is exactly the default that was removed.
"""
import os
import tempfile

# Before anything imports app.log: tests make real requests, and the request
# log would otherwise write them into logs/api.jsonl — the file Grafana's
# Edits Feed and Errors dashboards read. A test's fake 404s and "face.assigned"
# events have no business in the family's history.
os.environ.setdefault("OURKIN_LOG_DIR", tempfile.mkdtemp(prefix="ourkin-test-logs-"))

import pytest  # noqa: E402

from app.deps import ADMIN_EMAILS  # noqa: E402


@pytest.fixture(autouse=True)
def _signed_in_as_admin(monkeypatch):
    monkeypatch.setenv("DEV_USER_EMAIL", next(iter(ADMIN_EMAILS)))


@pytest.fixture(autouse=True)
def _own_auth_off_unless_asked(monkeypatch):
    """The local .env configures the users DB, which turns own auth on (every
    request needs a session). Tests start in the pre-sessions world; the ones
    about sessions set settings.users_db_url themselves."""
    from app.config import settings
    monkeypatch.setattr(settings, "users_db_url", None)
