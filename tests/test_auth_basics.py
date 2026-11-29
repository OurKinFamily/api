"""The parts of sign-in that don't need a database."""
from app.auth.secrets import (MIN_PASSWORD, check_password, hash_password, hash_token,
                              new_token, password_problem)
from app.middleware.auth import _public_write


def test_password_round_trip():
    h = hash_password("correct horse battery")
    assert h != "correct horse battery"
    assert check_password("correct horse battery", h)
    assert not check_password("wrong horse battery", h)


def test_no_password_never_matches():
    # An invited account has no password until the invite is accepted.
    assert not check_password("anything", None)
    assert not check_password("anything", "not-a-real-hash")


def test_password_rules_are_length_only():
    assert password_problem("x" * (MIN_PASSWORD - 1))
    assert password_problem("x" * MIN_PASSWORD) is None


def test_only_the_hash_of_a_token_is_kept():
    raw, digest = new_token()
    assert raw != digest and hash_token(raw) == digest and len(digest) == 64


def test_signing_in_is_open_but_nothing_else_is():
    for path in ["/auth/login", "/auth/logout", "/auth/forgot-password", "/auth/request-access",
                 "/auth/invite/abc/accept", "/auth/reset-password/abc", "/api/auth/login"]:
        assert _public_write(path), path
    for path in ["/auth/invites", "/gallery/media", "/people/x", "/auth/me-but-not"]:
        assert not _public_write(path), path
