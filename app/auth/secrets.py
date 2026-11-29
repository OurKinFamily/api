"""Passwords and one-time tokens.

Passwords: argon2id, the current recommendation; the hash carries its own
salt and parameters, so they can be raised later and old hashes still verify.

Tokens (session cookies, invite links, reset links): 32 random bytes handed
to the person, only a SHA-256 of it stored. A stolen copy of the database
then holds nothing anyone can sign in with.
"""
import hashlib
import secrets

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

MIN_PASSWORD = 10   # long beats clever; no symbol rules (matches the app's PasswordRules)

_hasher = PasswordHasher()


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def check_password(password: str, stored: str | None) -> bool:
    if not stored:
        return False
    try:
        return _hasher.verify(stored, password)
    except (VerificationError, InvalidHashError):
        return False


def password_problem(password: str) -> str | None:
    """A sentence saying what's wrong with a new password, or None if it's fine."""
    if len(password or "") < MIN_PASSWORD:
        return f"Use at least {MIN_PASSWORD} characters."
    return None


def new_token() -> tuple[str, str]:
    """(token to hand out, hash to store)."""
    raw = secrets.token_urlsafe(32)
    return raw, hash_token(raw)


def hash_token(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()
