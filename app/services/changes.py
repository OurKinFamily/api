"""The change log: every edit keeps its old and new value (Core Rule 2).

Three pieces, used by every edit endpoint that changes the archive:

    before = await read(session, path, "date")
    ... the edit's own write ...
    after  = await read(session, path, "date")
    await record_or_put_back(request, session, "date", path, before, after)

`read` and `apply` know, per field, what "the value" is and every place it
lives (graph only, or graph + sidecar + EXIF for a place). `record` appends a
row to the users database's `changes` table. If that row can't be written,
the edit is put back and refused — no change ever happens without its
history. Undo is `apply(before)` plus a new row pointing at the one it
reverses, and refuses if the value has moved on since (a newer edit is never
silently overwritten).

Stored in MariaDB, not the graph: a promote replaces the whole prod graph,
and the history must outlive that. Schema: db/maria/users/011_changes.sql.
"""
import json
import subprocess
from pathlib import Path

from fastapi import HTTPException, Request
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.deps import current_email, current_user
from app.log import logger

FIELDS = ("date", "place", "caption", "hidden", "heritage")
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi"}

_READ = {
    "date": """MATCH (m:Media {path: $path})
               RETURN {timestamp: m.timestamp, precision: m.timestamp_precision,
                       source: m.timestamp_source, confidence: m.timestamp_confidence} AS v""",
    # The town (location_city/state) and the spot's own name (place_name) are
    # separate since 2026-12-08; older entries hold the town as place_name.
    "place": """MATCH (m:Media {path: $path})
                RETURN {latitude: m.latitude, longitude: m.longitude,
                        place_name: m.place_name, city: m.location_city,
                        state: m.location_state, source: m.location_source} AS v""",
    "caption": "MATCH (m:Media {path: $path}) RETURN {description: m.description} AS v",
    "hidden": """MATCH (m:Media {path: $path})
                 RETURN {hidden: coalesce(m.hidden, false), reason: m.hidden_reason} AS v""",
    # Whether a photo is heritage (a scanned print, an old family picture) is
    # its :Heritage label, not a property — app#129 labels the ones missed.
    "heritage": "MATCH (m:Media {path: $path}) RETURN {heritage: m:Heritage} AS v",
}

_APPLY = {
    "date": """MATCH (m:Media {path: $path})
               SET m.timestamp = $v.timestamp, m.timestamp_precision = $v.precision,
                   m.timestamp_source = $v.source, m.timestamp_confidence = $v.confidence
               RETURN m.path AS path""",
    "place": """MATCH (m:Media {path: $path})
                SET m.latitude = $v.latitude, m.longitude = $v.longitude,
                    m.location_city = $v.city, m.location_state = $v.state,
                    m.place_name = $v.place_name, m.location_source = $v.source
                RETURN m.path AS path""",
    "caption": "MATCH (m:Media {path: $path}) SET m.description = $v.description RETURN m.path AS path",
    "hidden": """MATCH (m:Media {path: $path})
                 SET m.hidden = $v.hidden, m.hidden_reason = $v.reason
                 RETURN m.path AS path""",
    "heritage": """MATCH (m:Media {path: $path})
                   FOREACH (_ IN CASE WHEN $v.heritage THEN [1] ELSE [] END | SET m:Heritage)
                   FOREACH (_ IN CASE WHEN $v.heritage THEN [] ELSE [1] END | REMOVE m:Heritage)
                   RETURN m.path AS path""",
}


async def read(session, path: str, field: str) -> dict | None:
    """The field's current value on the photo, or None if there's no such photo."""
    rec = await (await session.run(_READ[field], path=path)).single()
    return dict(rec["v"]) if rec else None


def _legacy_place(value: dict, now: dict | None) -> dict:
    """A place recorded before town and spot were split: its place_name was
    the town. Read it that way, and leave the state and spot as they are."""
    if "city" in value:
        return value
    now = now or {}
    return {**value, "city": value.get("place_name"), "state": now.get("state"),
            "place_name": now.get("place_name")}


async def apply(session, path: str, field: str, value: dict) -> None:
    """Make VALUE the field's value everywhere that edit writes it."""
    if field == "place" and "city" not in value:
        value = _legacy_place(value, await read(session, path, "place"))
    if not await (await session.run(_APPLY[field], path=path, v=value)).single():
        raise HTTPException(404, "Photo not found")
    if field == "place":
        from app.services.places import relink_photo
        await relink_photo(session, path)
        _place_to_files(path, value)


def _place_to_files(path: str, value: dict) -> None:
    """Sidecar + EXIF follow the graph for a place, as the place editor does.
    Best effort, like the editor: the graph is the source of truth, and the
    deployed app mounts /photos read-only."""
    from app.routers.gallery import _write_exif_gps, _write_sidecar_location
    full = settings.photos_root / path
    lat, lon = value.get("latitude"), value.get("longitude")
    try:
        if lat is not None and lon is not None:
            _write_sidecar_location(Path(str(full) + ".json"), lat, lon, value.get("place_name"),
                                    value.get("city"))
            _write_exif_gps(full, lat, lon)
        else:
            _clear_sidecar_location(Path(str(full) + ".json"))
            _clear_exif_gps(full)
    except Exception as e:   # noqa: BLE001 — best effort, see docstring
        logger.warning("place files not updated for {}: {}", path, e)


def _clear_sidecar_location(sidecar: Path) -> None:
    if not sidecar.exists():
        return
    data = json.loads(sidecar.read_text())
    results = data.get("results")
    container = results[0] if isinstance(results, list) and results and isinstance(results[0], dict) else data
    loc = ((container.get("metadata") or {}).get("location") or {})
    if loc.pop("primary", None) is not None:
        sidecar.write_text(json.dumps(data, indent=2))


def _clear_exif_gps(full: Path) -> None:
    group = "-XMP-exif:GPS*=" if full.suffix.lower() in VIDEO_EXTS else "-GPS:all="
    subprocess.run(["exiftool", "-P", "-overwrite_original", group, str(full)],
                   capture_output=True, text=True, timeout=60)


# ── recording ────────────────────────────────────────────────────────────────

def _who(request: Request) -> tuple[str | None, str | None]:
    user = current_user(request)
    return (str(user["id"]) if user else None), (user["email"] if user else current_email(request))


def _insert(thing_id, field, before, after, by_user, by_email, batch_id, undoes,
            thing_type: str = "photo") -> int:
    from app.db.users import tx
    with tx() as cur:
        cur.execute(
            "INSERT INTO changes (thing_type, thing_id, field, before_value, after_value,"
            " by_user, by_email, batch_id, undoes, created_by)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (thing_type, thing_id, field, json.dumps(before, default=str), json.dumps(after, default=str),
             by_user, by_email, batch_id, undoes, by_user))
        return cur.lastrowid


async def record(request: Request, field: str, path: str, before, after,
                 batch_id: str | None = None, undoes: int | None = None,
                 thing_type: str = "photo") -> int:
    """PATH is the thing's id — a photo's path, or a person's id with
    thing_type='person'."""
    by_user, by_email = _who(request)
    return await run_in_threadpool(_insert, path, field, before, after,
                                   by_user, by_email, batch_id, undoes, thing_type)


async def record_or_put_back(request: Request, session, field: str, path: str,
                             before, after, batch_id: str | None = None) -> bool:
    """Record the change; if that fails, undo the edit and return False.

    A change that didn't change anything isn't recorded. Callers editing one
    photo turn False into a 503; bulk callers mark that item failed.
    """
    if before is None or before == after:
        return True
    try:
        await record(request, field, path, before, after, batch_id)
        return True
    except Exception as e:   # noqa: BLE001 — any failure means no history, so no edit
        logger.bind(event="change.not_recorded", path=path, field=field).error(
            "couldn't record a change, putting it back: {}", e)
        await apply(session, path, field, before)
        return False


NOT_RECORDED = HTTPException(503, "Couldn't keep a history of that change, so it wasn't made.")


# ── image edits: rotate, crop, tone, repair, back to original ────────────────
# Recorded so the history says who changed a picture and when. They aren't
# undone one step at a time — "back to original" undoes them all, from the
# copy kept under originals/ — so there is nothing to put back if the row
# fails; that is logged as an error instead of refusing an edit already made.

IMAGE_STATE = """MATCH (m:Media {path: $path})
                 RETURN {width: m.width, height: m.height, version: m.media_version} AS v"""


async def image_state(session, path: str) -> dict | None:
    rec = await (await session.run(IMAGE_STATE, path=path)).single()
    return dict(rec["v"]) if rec else None


async def record_tag(request: Request, path: str, why: str, tag: dict) -> None:
    """A tag a picture edit took off or put back (crop / back to original).
    Undone with "back to original", like the picture edit that caused it."""
    who = {"person_id": tag["person_id"], "name": tag.get("name"),
           "face_index": (tag.get("props") or {}).get("face_index")}
    before, after = (who, None) if why == "cropped_out" else (None, who)
    try:
        await record(request, "tag", path, before, {**(after or {}), "why": why} if after else {"why": why})
    except Exception as e:   # noqa: BLE001 — as record_image
        logger.bind(event="change.not_recorded", path=path, field="tag").error(
            "couldn't record a tag change: {}", e)


async def record_image(request: Request, path: str, action: str, before: dict | None,
                       result: dict, **detail) -> None:
    after = {"action": action, "width": result.get("width"), "height": result.get("height"),
             "version": result.get("version"), **detail}
    try:
        await record(request, "image", path, before, after)
    except Exception as e:   # noqa: BLE001 — see block comment
        logger.bind(event="change.not_recorded", path=path, field="image").error(
            "couldn't record an image edit: {}", e)


# ── reading the log ──────────────────────────────────────────────────────────

def _iso(dt):
    return dt.isoformat() + "Z" if dt else None


def _rows(where: str, args: tuple, limit: int) -> list[dict]:
    from app.db.users import tx
    with tx() as cur:
        cur.execute(f"""
            SELECT c.id, c.thing_type, c.thing_id, c.field, c.before_value, c.after_value,
                   c.by_user, c.by_email, c.batch_id, c.undoes, c.created_at,
                   u.person_id AS by_person_id,
                   (SELECT r.id FROM changes r WHERE r.undoes = c.id ORDER BY r.id LIMIT 1) AS undone_by
              FROM changes c LEFT JOIN users u ON u.id = c.by_user
             WHERE {where}
             ORDER BY c.id DESC LIMIT %s""", (*args, limit))
        rows = cur.fetchall()
    for r in rows:
        r["before"] = json.loads(r.pop("before_value") or "null")
        r["after"] = json.loads(r.pop("after_value") or "null")
        r["by_user"] = str(r["by_user"]) if r["by_user"] else None
        r["created_at"] = _iso(r["created_at"])
    return rows


def for_thing(thing_id: str, limit: int = 200) -> list[dict]:
    return _rows("c.thing_type = 'photo' AND c.thing_id = %s", (thing_id,), limit)


def by_user(user_id: str, limit: int = 200) -> list[dict]:
    return _rows("c.by_user = %s", (user_id,), limit)


def one(change_id: int) -> dict | None:
    rows = _rows("c.id = %s", (change_id,), 1)
    return rows[0] if rows else None


def batch(batch_id: str) -> list[dict]:
    return _rows("c.batch_id = %s", (batch_id,), 10_000)
