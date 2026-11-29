from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str

    # Root of the photos volume — change this if the drive moves
    photos_root: Path = Path("/photos")

    # Users database (MariaDB) — accounts, sessions, invites, permissions.
    # mysql://user:password@host:port/database. Unset = sign-in disabled.
    users_db_url: str | None = None
    # Deployed stacks set this: without the users DB the api would fall back
    # to the open pre-sessions mode, so it refuses to start instead.
    require_own_auth: bool = False
    # Where links in emails point (invites, password resets).
    app_base_url: str = "http://localhost:5173"
    # Outbound email (app.services.email). No key = log instead of send.
    resend_api_key: str | None = None
    email_from: str = "Stephen Young <stephen@ourkin.family>"
    email_reply_to: str | None = None     # set in env files only (public repo)

    class Config:
        env_file = ".env"


settings = Settings()


# Fallback cache-bust token, used only when a URL's file cannot be found on
# disk. Bump in lockstep with the frontend constant in app/src/lib/media.js
# after regenerating thumbs/medium.
MEDIA_VERSION = 3

# /api/media/<path>, /api/media/thumb/<path-without-archive>, /api/media/vtt/<...>
_MEDIA_PREFIX = "/api/media/"
_DERIVED_SEGMENTS = ("thumb/", "vtt/", "medium/")


def _source_for(url: str) -> Path | None:
    """The file on disk whose mtime should version this URL.

    A thumbnail is versioned by its SOURCE photograph, not by the cached
    thumb: rotating a photo clears the cached thumb, so the thumb's own mtime
    may not exist yet, while the photo's has certainly changed.
    """
    if not url.startswith(_MEDIA_PREFIX):
        return None
    rest = url[len(_MEDIA_PREFIX):].split("?", 1)[0]
    for seg in _DERIVED_SEGMENTS:
        if rest.startswith(seg):
            rest = rest[len(seg):]
            # thumb/vtt paths drop the "archive/" prefix that real paths carry
            if not rest.startswith(("archive/", "heritage/", "collections/")):
                rest = "archive/" + rest
            break
    if ".." in rest:
        return None
    return settings.photos_root / rest


def with_v(url: str | None) -> str | None:
    """Append a per-file cache-bust token to an /api/media/* URL.

    The token is the file's modification time, so editing a photo in place --
    rotate, crop, tone -- changes every URL that points at it, everywhere, for
    everyone. A single global MEDIA_VERSION could not do this: it was the same
    for all 183,000 files and only a human could change it, so a rotated
    photograph kept its URL and browsers went on serving the bytes they had
    for the full `immutable, max-age=604800` week. See app issue #115.

    Falls back to MEDIA_VERSION when the file cannot be stat'ed, which keeps
    behaviour unchanged for URLs that do not name a real file.
    """
    if not url:
        return url
    token = MEDIA_VERSION
    src = _source_for(url)
    if src is not None:
        try:
            token = int(src.stat().st_mtime)
        except OSError:
            pass
    sep = "&" if "?" in url else "?"
    return f"{url}{sep}v={token}"
