"""Authorization middleware.

Authentication: with own auth on (the users DB configured — staging, prod),
every request needs a session; without one, only /auth/* answers, and the
Cloudflare Access header is ignored (anyone can send it once Access is gone).
Without the users DB (tests, an old dev shell) the pre-sessions world still
applies: the Cloudflare header, or DEV_USER_EMAIL.

This layer is *authorization*. The archive is a read-only experience for family
members and a read-write one for the owner. So: every mutating request
(POST/PUT/PATCH/DELETE) requires an admin email; reads stay open to anyone who
got through Cloudflare. A single fail-closed chokepoint means a new write
endpoint is locked down by default — no per-route dependency to remember.
"""
import re

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from app.deps import can_see_gallery, current_email, current_user, is_admin_email, is_owner_request, own_auth_on

WRITE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}

# POST endpoints that are actually read-only queries (no data is changed), so they
# stay open to any logged-in family member. Matched against the path the app sees
# (the `/api` prefix is stripped before it reaches here). Keep this list tiny and
# obviously-read-only.
READ_ONLY_WRITE_PATHS: set[str] = set()   # was /search (the LLM search, removed 2026-12-08)

# Signing in can't require being signed in. These write endpoints are open to
# anyone; each one does its own checking (a valid token, a password, a rate
# limit). Exact paths, or prefixes ending in "/" for the token-carrying ones.
PUBLIC_WRITE_PATHS = {"/auth/login", "/auth/logout", "/auth/forgot-password", "/auth/request-access"}
PUBLIC_WRITE_PREFIXES = ("/auth/invite/", "/auth/reset-password/")


def _sign_in_path(path: str) -> bool:
    """/auth/* — signing in, invitations, resets, request access, who-am-I.
    Open to the signed-out; each endpoint checks for itself."""
    path = path.removeprefix("/api")
    return path == "/auth" or path.startswith("/auth/")


def _public_write(path: str) -> bool:
    path = path.removeprefix("/api")
    return path in PUBLIC_WRITE_PATHS or path.startswith(PUBLIC_WRITE_PREFIXES)


# Changes a signed-in non-owner may attempt, because the handler itself checks
# a CAN_* flag (app.deps.require). Everything not listed stays refused here —
# adding an entry is a promise that the endpoint guards itself. Method + path.
ENTITLED_WRITES = {
    ("PUT", "/me/favorites"), ("DELETE", "/me/favorites"),        # CAN_FAVORITE
    ("PATCH", "/gallery/media"),                                  # CAN_EDIT_DATES
    ("PATCH", "/gallery/media/location"),                         # CAN_EDIT_LOCATIONS
    ("PATCH", "/gallery/media/description"),                      # CAN_EDIT_DESCRIPTIONS
    ("PATCH", "/gallery/media/bulk"),                             # + CAN_EDIT_IN_BULK
    ("PATCH", "/gallery/media/location/bulk"),                    # + CAN_EDIT_IN_BULK
    ("PATCH", "/gallery/media/hidden"),                           # CAN_HIDE_PHOTOS
    ("DELETE", "/gallery/media"), ("POST", "/gallery/trash/restore"),  # CAN_DELETE_PHOTOS
    ("POST", "/gallery/media/rotate"),                            # CAN_ROTATE
    ("POST", "/gallery/media/crop"),                              # CAN_CROP
    ("POST", "/gallery/media/tone"),                              # CAN_ADJUST_TONE
    ("POST", "/gallery/media/restore"), ("DELETE", "/gallery/media/restore"),
    ("POST", "/gallery/media/restore/detect"),                    # CAN_REPAIR_PHOTOS
    ("POST", "/gallery/media/restore/apply"),                     # CAN_REPAIR_PHOTOS
    ("POST", "/gallery/media/show"),                              # CAN_REPAIR_PHOTOS
    ("POST", "/gallery/media/original"),                          # CAN_RESTORE_ORIGINAL
    ("POST", "/gallery/upload"),                                  # CAN_UPLOAD
    ("POST", "/gallery/download"),        # a read: CAN_DOWNLOAD / CAN_DOWNLOAD_ORIGINALS
    ("POST", "/face-tags/tag"), ("POST", "/face-tags/untag"),     # app/routers/face_tags.py
    ("POST", "/face-tags/dismiss"), ("POST", "/face-tags/undismiss"),
    ("POST", "/face-tags/reject"),
    ("POST", "/people/"), ("POST", "/people"),                      # CAN_ADD_PEOPLE
    ("POST", "/albums/"), ("POST", "/albums"),                      # CAN_CREATE_ALBUMS
    ("POST", "/groups/"), ("POST", "/groups"),                      # CAN_CREATE_CIRCLES
}
# People changes carry the person's id in the path; each endpoint checks its
# own flag (app/routers/people.py).
# Same promise, for paths that carry an id: POST /changes/<id>/undo and
# /changes/batch/<id>/undo check CAN_UNDO_OWN_CHANGES / CAN_UNDO_ANY_CHANGE.
ENTITLED_WRITE_PATTERNS = (
    ("POST", re.compile(r"^/changes/(\d+|batch/[0-9a-f]{12})/undo$")),
    ("PATCH", re.compile(r"^/people/[^/]+$")),                                  # CAN_EDIT_PEOPLE
    ("POST", re.compile(r"^/people/[^/]+/(relationships|connections|photos|faces)$")),
    ("DELETE", re.compile(r"^/people/[^/]+/(relationships|connections/[^/]+)$")),
    ("PUT", re.compile(r"^/people/[^/]+/(avatar|cover|signature|biography)$")),
    # Life facts: CAN_ADD_FACTS / CAN_EDIT_FACTS / CAN_DELETE_FACTS (app/routers/facts.py).
    ("POST", re.compile(r"^/people/[^/]+/facts$")),
    ("PATCH", re.compile(r"^/people/[^/]+/facts/[^/]+$")), ("DELETE", re.compile(r"^/people/[^/]+/facts/[^/]+$")),
    # Albums: each endpoint checks its flag and scope (app/routers/albums.py).
    ("PATCH", re.compile(r"^/albums/[^/]+$")), ("DELETE", re.compile(r"^/albums/[^/]+$")),
    ("POST", re.compile(r"^/albums/[^/]+/media$")), ("DELETE", re.compile(r"^/albums/[^/]+/media$")),
    # Circles: each endpoint checks its flag and scope (app/routers/groups.py).
    ("PATCH", re.compile(r"^/groups/[^/]+$")), ("DELETE", re.compile(r"^/groups/[^/]+$")),
    ("POST", re.compile(r"^/groups/[^/]+/members$")), ("DELETE", re.compile(r"^/groups/[^/]+/members/[^/]+$")),
)


def _entitled_write(request: Request) -> bool:
    if current_user(request) is None:
        return False
    method, path = request.method, request.url.path.removeprefix("/api")
    return ((method, path) in ENTITLED_WRITES
            or any(m == method and rx.match(path) for m, rx in ENTITLED_WRITE_PATTERNS))


# Write endpoints open to anyone in GALLERY_EMAILS, not just the owner —
# uploading photos is a gallery-tier privilege. Prefix-matched (job id follows).
GALLERY_WRITE_PREFIXES = ("/gallery/upload", "/api/gallery/upload")


class AuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        # The front door (Stephen, 2026-11-29: no Cloudflare Access anywhere).
        # With own auth on, a request without a session gets nothing but the
        # sign-in endpoints — which do their own checking.
        if (own_auth_on() and current_user(request) is None
                and request.method != "OPTIONS" and not _sign_in_path(request.url.path)):
            return JSONResponse(status_code=401, content={"detail": "Sign in first."})

        email = current_email(request)
        # Make the resolved email available to handlers/logging.
        request.state.user_email = email

        if (
            request.method in WRITE_METHODS
            and request.url.path not in READ_ONLY_WRITE_PATHS
            and not _public_write(request.url.path)
            and not _entitled_write(request)
            and not (is_owner_request(request) or is_admin_email(email))
        ):
            # Gallery users may upload, even though the rest of the write API is
            # owner-only.
            path = request.url.path
            if any(path.startswith(pfx) for pfx in GALLERY_WRITE_PREFIXES) and can_see_gallery(email):
                return await call_next(request)
            return JSONResponse(
                status_code=403,
                content={"detail": "This archive is read-only for you — only the owner can make changes."},
            )

        return await call_next(request)
