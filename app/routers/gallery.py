"""
Gallery API — paginated media list backed by Neo4j Photo nodes.

Filters: min_confidence (default: all; "high"/"medium"/"low" mean that level
and better), confidence (exactly one level), year_from, year_to, media_type,
person_id
Sort:    actual capture timestamp DESC
"""

import os
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal, Optional

import asyncio

from starlette.background import BackgroundTask
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field, field_validator
from app.config import settings, with_v
from app.deps import can, require
from app.auth.scope import can_see, mark_linkable, photo_where
from app.services import changes as history
from app.db.neo4j import get_session
from app.log import logger
from app.services import upload as upload_svc

router = APIRouter(prefix="/gallery", tags=["gallery"], dependencies=[require("CAN_VIEW_PHOTOS")])

# Local alias so the diff-against-old `log.warning(...)` calls below stay
# minimal; new code should `from app.log import logger` directly and use
# `logger.bind(...).info(...)` for structured events.
log = logger

def crop_from_sidecar(faces_data: dict, face_index) -> str | None:
    """The crop path the face worker actually recorded, relative to the root."""
    for face in (faces_data or {}).get("faces", []):
        if face.get("face_index") != face_index:
            continue
        recorded = (face.get("crop_path") or "").replace("/photos/", "", 1)
        if recorded and (settings.photos_root / recorded).exists():
            return recorded
    return None


VIDEO_EXTS = {'.mp4', '.mov', '.avi', '.mkv', '.m4v', '.mpg', '.mpeg'}

# Exclusive levels: each filter shows ONLY that confidence (not a floor), so
# "Low" surfaces only the low-confidence items to review/re-date. "all" = no filter.
# Best to worst. `min_confidence` is a MINIMUM, so "medium" means medium and
# everything better -- which is what the name has always promised and never
# did. Until 2026-11-22 each level mapped to a set containing only itself, so
# picking "medium" hid the 155,677 high-confidence photographs and showed the
# 3,484 medium ones, and no setting at all showed the whole archive.
CONFIDENCE_ORDER = ["high", "medium", "low"]
CONFIDENCE_SETS = {
    level: CONFIDENCE_ORDER[:i + 1] for i, level in enumerate(CONFIDENCE_ORDER)
}
# Anything outside that dict -- "all", or nothing -- applies no filter at all,
# which also lets through the handful of nodes carrying no confidence value.



async def _spot_names(spot: Optional[str]) -> list[str] | None:
    if not spot:
        return None
    from app.routers.lookup import spot_names
    async with get_session() as session:
        return await spot_names(session, spot)


def build_media_filters(
    *, min_confidence="all", confidence=None, include_hidden=False, only_hidden=False,
    year_from=None, year_to=None, ts_from=None, ts_to=None,
    media_type="all", person_ids=None, undated=False, gps="both",
    camera_model=None, unassigned_faces=False, favorited_by=None, scope=("", {}),
    circle_id=None, city=None, state=None, spot=None, place=None,
    date_from=None, date_to=None,
):
    """The gallery's WHERE clause, shared by every endpoint that lists media.

    Extracted so the counts endpoint cannot drift from the items endpoint. The
    virtualised grid sizes itself from counts and then fetches items for a date
    range; if the two disagree by even one photo, the layout reserves space that
    never fills or drops photos that exist — the "hidden photos" failure again,
    with a subtler cause.
    """
    conditions = []
    params: dict = {}

    # The gallery grid is photos + videos only. Scrapbook / yearbook / journal
    # PAGES are :Document nodes — they belong in Collections (the collection
    # card shows in Scrapbook), not as ~3,400 individual tiles flooding the
    # grid. Face-crop thumbnails (__faces) are internal artifacts, never items.
    conditions.append("NOT p:Document")
    conditions.append("NOT p.path CONTAINS '__faces'")
    # Phone uploads sent to "staging" get a node but stay out of the grid until
    # a future promote step flips the flag.
    conditions.append("(p.staged IS NULL OR p.staged = false)")
    # Deliberately set aside. Distinct from `staged`, which is a waiting room:
    # `hidden` means "this is archive material but not something to scroll
    # past" -- 763 geocache find photos, for instance, which are a logbook
    # rather than a family album. The filter panel can ask for them back.
    if only_hidden:
        conditions.append("p.hidden = true")
    elif not include_hidden:
        conditions.append("(p.hidden IS NULL OR p.hidden = false)")
    if undated:
        # The "0000" / no-date bucket — scanned albums and the like with no
        # timestamp at all. Confidence + year filters don't apply here.
        conditions.append("p.timestamp IS NULL")
    elif confidence in CONFIDENCE_ORDER:
        # Exactly this level and no other. Separate from min_confidence
        # because "show me only the medium ones" is a real question -- it is
        # how you find what still needs a date -- and a minimum cannot ask it.
        conditions.append("p.timestamp_confidence = $conf_exact")
        params["conf_exact"] = confidence
    elif min_confidence in CONFIDENCE_SETS:
        conditions.append("p.timestamp_confidence IN $conf_values")
        params["conf_values"] = CONFIDENCE_SETS[min_confidence]
    # ts_from / ts_to (ISO timestamps) override year_from / year_to when present.
    effective_from = ts_from or (f"{year_from}-01-01" if year_from is not None else None)
    effective_to   = ts_to   or (f"{year_to + 1}-01-01" if year_to is not None else None)
    if effective_from is not None:
        conditions.append("p.timestamp >= $ts_from")
        params["ts_from"] = effective_from
    if effective_to is not None:
        conditions.append("p.timestamp < $ts_to")
        params["ts_to"] = effective_to
    # The gallery's date filter: whole days, both ends included. Kept apart
    # from ts_from / ts_to, which the timeline uses to load one month at a
    # time — the two narrow together. Undated media falls out, having no date.
    if date_from:
        conditions.append("p.timestamp >= $date_from")
        params["date_from"] = date_from
    if date_to:
        conditions.append("p.timestamp < $date_to_next")
        params["date_to_next"] = (date.fromisoformat(date_to) + timedelta(days=1)).isoformat()
    if media_type == "photo":
        conditions.append("p:Photo")
    elif media_type == "video":
        conditions.append("p:Video")
    # GPS presence — latitude/longitude are set together at extraction time.
    if gps == "has":
        conditions.append("p.latitude IS NOT NULL")
    elif gps == "none":
        conditions.append("p.latitude IS NULL")
    # "both" (or anything else) = no GPS condition.
    # A town or a whole state, picked in the header search. The reverse-
    # geocoded location_city / location_state (two-letter), ~159k carry them.
    if city:
        conditions.append("p.location_city = $place_city")
        params["place_city"] = city
    if state:
        conditions.append("p.location_state = $place_state")
        params["place_state"] = state
    # A spot tagged by hand ("Sandown house"), however its name was spelled.
    # A named place (:Place): the photos linked AT it (app.services.places).
    if place:
        conditions.append("EXISTS { (p)-[:AT]->(:Place {id: $place_id}) }")
        params["place_id"] = place
    # `spot` is the list of its spellings (lookup.spot_names).
    if spot:
        conditions.append("p.place_name IN $spot_names")
        params["spot_names"] = spot
    if camera_model:
        conditions.append("p.camera_model = $camera_model")
        params["camera_model"] = camera_model
    # Detected-but-unassigned faces. `face_count` was backfilled from the
    # .faces.json sidecars (num_faces). A face is "handled" once it's either
    # assigned (an APPEARS_IN edge carrying its face_index) or skipped
    # (m.skipped_faces). So unassigned work remains when the detected count
    # exceeds assigned + skipped.
    if unassigned_faces:
        conditions.append(
            "p.face_count > 0 AND p.face_count > "
            "size(coalesce(p.skipped_faces, [])) + "
            "COUNT { (p)<-[r:APPEARS_IN]-(:Person) WHERE r.face_index IS NOT NULL }"
        )
    # Favourites, as a filter rather than a separate endpoint. The Favourites
    # page is the gallery with one more condition — same grid, same counts,
    # same scrubber — and going through the shared builder is what guarantees
    # the item shape and the counts cannot drift from it.
    if favorited_by:
        conditions.append(
            "EXISTS { (:Person {id: $fav_uid})-[:FAVORITED]->(p) }"
        )
        params["fav_uid"] = favorited_by

    ids = [i.strip() for i in person_ids.split(",") if i.strip()] if person_ids else []
    if ids:
        conditions.append("ALL(pid IN $person_ids WHERE EXISTS { (:Person {id: pid})-[:APPEARS_IN]->(p) })")
        params["person_ids"] = ids
        match = "MATCH (p:Media)"
    else:
        match = "MATCH (p:Media)"

    # A circle (Stephen, 2026-11-29): photos with ANY of its members in them.
    if circle_id:
        conditions.append("EXISTS { MATCH (:Group {id: $circle_id})<-[:MEMBER_OF]-(:Person)-[:APPEARS_IN]->(p) }")
        params["circle_id"] = circle_id

    # Their scope — which photos exist for them at all (app.auth.scope).
    if scope[0]:
        conditions.append(scope[0])
        params.update(scope[1])
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    return "MATCH (p:Media)", where, params


async def _circle_ok(request: Request, circle_id: str | None) -> str | None:
    """A circle filter only for a circle they may see (its own scope rules);
    otherwise it doesn't exist for them."""
    if not circle_id:
        return None
    from app.routers.groups import _circle
    await _circle(request, circle_id, "CAN_VIEW_CIRCLES")
    return circle_id


def _legacy_admin(request: Request) -> bool:
    from app.deps import is_admin_request
    return is_admin_request(request)


def _may_see_hidden(request: Request) -> bool:
    """Hidden photos are left out of the gallery (only — hidden is gallery
    clutter, nothing else). Seeing them needs CAN_VIEW_HIDDEN_PHOTOS; before
    sessions, the owner. Without it the ask is ignored, not refused."""
    from app.deps import is_admin_request
    return can(request, "CAN_VIEW_HIDDEN_PHOTOS", legacy=is_admin_request(request))


async def _favoriting_person(request: Request, favorites: bool = True,
                             favorites_of: str | None = None) -> str | None:
    """Whose favorites, if any. `favorites` means the asker's own — the same
    identity the heart endpoints use, so the page and the heart on a tile
    always mean the same person. `favorites_of` names someone else (the
    Favorites tab on a person page): fine for your own Person, otherwise it
    needs CAN_VIEW_OTHERS_FAVORITES (admin-only before sessions)."""
    from app.deps import is_admin_request
    from app.routers.me import _require_user_id
    if favorites_of:
        user = getattr(request.state, "user", None)
        own = bool(user and user.get("person_id") == favorites_of)
        if not own and not can(request, "CAN_VIEW_OTHERS_FAVORITES", legacy=is_admin_request(request)):
            raise HTTPException(403, "Not allowed")
        # Someone outside their scope doesn't exist for them — nor do their favorites.
        from app.auth.scope import can_see_person
        if not can_see_person(request, favorites_of):
            raise HTTPException(404, "Person not found")
        return favorites_of
    return await _require_user_id(request) if favorites else None


@router.get("")
async def list_media(
    limit:          int           = Query(default=48, le=200),
    offset:         int           = Query(default=0, ge=0),
    min_confidence: str           = Query(default="all"),   # this level and better
    confidence:     Optional[str] = Query(default=None),    # exactly this level
    include_hidden: bool          = Query(default=False),   # show media marked hidden
    only_hidden:    bool          = Query(default=False),   # only media marked hidden
    year_from:      Optional[int] = Query(default=None),
    year_to:        Optional[int] = Query(default=None),
    ts_from:        Optional[str] = Query(default=None),       # ISO timestamp, takes precedence over year_from
    ts_to:          Optional[str] = Query(default=None),       # ISO timestamp, takes precedence over year_to
    sort:           str           = Query(default="desc"),     # desc | asc
    media_type:     str           = Query(default="all"),      # photo | video | all
    person_ids:     Optional[str] = Query(default=None),       # comma-separated person IDs
    circle_id:      Optional[str] = Query(default=None),       # photos with any member of this circle
    undated:        bool          = Query(default=False),      # only media with NO timestamp ("0000" bucket)
    gps:            str           = Query(default="both"),     # has | none | both — GPS coordinates present?
    camera_model:   Optional[str] = Query(default=None),       # exact camera_model match
    unassigned_faces: bool        = Query(default=False),      # only media with detected-but-unassigned faces
    favorites:      bool          = Query(default=False),      # only the signed-in person's favourites
    favorites_of:   Optional[str] = Query(default=None),       # only this person's favorites
    city:           Optional[str] = Query(default=None, max_length=120),  # location_city
    state:          Optional[str] = Query(default=None, max_length=8),    # location_state, "TX"
    spot:           Optional[str] = Query(default=None, max_length=200),  # a place_name tag
    place:          Optional[str] = Query(default=None, max_length=64),   # a :Place id
    date_from:      Optional[str] = Query(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    date_to:        Optional[str] = Query(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    request:        Request       = None,
):
    favorited_by = await _favoriting_person(request, favorites, favorites_of)
    if not can(request, "CAN_VIEW_PHOTO_INFO"):
        camera_model = None     # filtering by camera would tell you the camera
    if not _may_see_hidden(request):
        include_hidden = only_hidden = False
    match, where, filter_params = build_media_filters(
        favorited_by=favorited_by,
        min_confidence=min_confidence, confidence=confidence,
        include_hidden=include_hidden, only_hidden=only_hidden, year_from=year_from, year_to=year_to,
        ts_from=ts_from, ts_to=ts_to, media_type=media_type,
        person_ids=person_ids, undated=undated, gps=gps,
        camera_model=camera_model, unassigned_faces=unassigned_faces,
        scope=photo_where(request, "p"), circle_id=await _circle_ok(request, circle_id),
        city=city, state=state, spot=await _spot_names(spot), place=place,
        date_from=date_from, date_to=date_to,
    )
    params: dict = {"offset": offset, "limit": limit, **filter_params}


    order = "ASC" if sort == "asc" else "DESC"
    count_q = f"{match} {where} RETURN count(p) AS total"
    data_q  = f"""
        {match} {where}
        RETURN p
        ORDER BY p.timestamp {order}, p.path {order}
        SKIP $offset LIMIT $limit
    """

    async with get_session() as session:
        count_res  = await session.run(count_q, **params)
        count_rec  = await count_res.single()
        total      = count_rec["total"] if count_rec else 0

        data_res   = await session.run(data_q, **params)
        records    = await data_res.data()

    photos = []
    for r in records:
        p    = r["p"]
        path = p.get("path", "")
        # heritage videos carry a poster jpg; regular media use the webp thumb route
        poster = p.get("poster_path")
        thumbnail_url = with_v(
            f"/api/media/{poster}" if poster
            else f"/api/media/thumb/{path.removeprefix('archive/')}"
        )
        photos.append({
            "path":           path,
            "url":            with_v(f"/api/media/{path}"),
            "thumbnail_url":  thumbnail_url,
            "filename":       p.get("filename") or Path(path).name,
            "timestamp":      p.get("timestamp"),
            "confidence":     p.get("timestamp_confidence"),
            "dominant_color": p.get("dominant_color"),
            "is_video":       p.get("is_video", False),
            # Seconds. Lets a video tile show its length without the client
            # having to fetch the file to find out.
            "duration":       p.get("duration"),
            # Set when the file has been edited in place — rotated, most
            # obviously. The URL of a photograph never changes, so without a
            # token the browser goes on serving the pixels it cached before
            # the edit, and the rotation appears to have been forgotten on
            # the next page load.
            "version":        p.get("media_version"),
            "width":          p.get("width"),
            "height":         p.get("height"),
            "place_name":     p.get("place_name"),
            # The importer and the location PATCH endpoint both write
            # location_city; reading "city" meant the gallery never showed a
            # place, despite 155k photos carrying a reverse-geocoded one.
            "city":           p.get("location_city") or p.get("city"),
            "state":          p.get("location_state"),
        })

    if not can(request, "CAN_VIEW_PHOTO_INFO"):
        for ph in photos:
            ph.pop("filename", None)
    return {
        "media":    photos,
        "total":    total,
        "offset":   offset,
        "has_more": offset + limit < total,
    }



@router.get("/counts")
async def media_counts(
    bucket:         str           = Query(default="month"),   # month | day
    min_confidence: str           = Query(default="all"),   # this level and better
    confidence:     Optional[str] = Query(default=None),    # exactly this level
    include_hidden: bool          = Query(default=False),   # show media marked hidden
    only_hidden:    bool          = Query(default=False),   # only media marked hidden
    media_type:     str           = Query(default="all"),
    person_ids:     Optional[str] = Query(default=None),
    circle_id:      Optional[str] = Query(default=None),
    gps:            str           = Query(default="both"),
    camera_model:   Optional[str] = Query(default=None),
    favorites:      bool          = Query(default=False),
    favorites_of:   Optional[str] = Query(default=None),
    city:           Optional[str] = Query(default=None, max_length=120),
    state:          Optional[str] = Query(default=None, max_length=8),
    spot:           Optional[str] = Query(default=None, max_length=200),
    place:          Optional[str] = Query(default=None, max_length=64),
    date_from:      Optional[str] = Query(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    date_to:        Optional[str] = Query(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    request:        Request       = None,
):
    """How many media items fall in each date bucket, newest first.

    The virtualised grid needs to know how tall the whole timeline is before it
    has any photographs. Fetching 150k rows to find out would defeat the point,
    so this returns one row per month (or day) and the grid estimates the rest:
    photos per bucket, divided by how many fit a row at the current width,
    gives a height it can reserve. Real dimensions replace the estimate as
    ranges load.

    It's also what makes the date scrubber instant — jumping to June 2015 is a
    lookup in this list rather than paging backwards through a decade.

    Filters mirror /gallery exactly (shared builder), because a count that
    disagrees with the items reserves space that never fills.
    """
    if bucket not in ("month", "day"):
        raise HTTPException(400, "bucket must be 'month' or 'day'")
    width = 7 if bucket == "month" else 10

    if not can(request, "CAN_VIEW_PHOTO_INFO"):
        camera_model = None     # mirrors /gallery, so the counts agree
    if not _may_see_hidden(request):
        include_hidden = only_hidden = False
    match, where, params = build_media_filters(
        favorited_by=await _favoriting_person(request, favorites, favorites_of),
        min_confidence=min_confidence, confidence=confidence,
        include_hidden=include_hidden, only_hidden=only_hidden, media_type=media_type,
        person_ids=person_ids, gps=gps, camera_model=camera_model,
        scope=photo_where(request, "p"), circle_id=await _circle_ok(request, circle_id),
        city=city, state=state, spot=await _spot_names(spot), place=place,
        date_from=date_from, date_to=date_to,
    )
    # Undated media has no bucket to live in; the grid shows it in its own
    # section, so exclude it here rather than inventing a date.
    where = (where + " AND " if where else "WHERE ") + "p.timestamp IS NOT NULL"
    params["width"] = width

    q = f"""
    {match} {where}
    WITH substring(toString(p.timestamp), 0, $width) AS bucket, count(p) AS n
    RETURN bucket, n ORDER BY bucket DESC
    """

    async with get_session() as session:
        res = await session.run(q, **params)
        rows = [{"bucket": r["bucket"], "count": r["n"]} async for r in res]

    return {
        "bucket": bucket,
        "buckets": rows,
        "total": sum(r["count"] for r in rows),
    }


@router.post("/upload", status_code=202, dependencies=[require("CAN_UPLOAD")])
async def upload_media(
    request: Request,
    files: list[UploadFile] = File(...),
    destination: str = Form("staging"),
):
    """Accept N phone photos/videos, kick off background mpp processing, return a
    job id to poll. `destination` = "gallery" (into archive/, shows in the grid)
    or "staging" (parked out of the grid for later review). Open to the gallery
    tier — see the auth middleware's gallery-write exception."""
    if destination not in ("gallery", "staging"):
        raise HTTPException(422, "destination must be 'gallery' or 'staging'")
    if not files:
        raise HTTPException(422, "no files uploaded")

    email = getattr(request.state, "user_email", None)
    job = await upload_svc.create_job(files, destination, email)
    asyncio.create_task(upload_svc.process_job(job["id"]))

    logger.bind(
        event="media.upload_started",
        job_id=job["id"],
        count=len(job["files"]),
        destination=destination,
        by=email,
        request_id=getattr(request.state, "request_id", None),
    ).info("media upload started")
    return upload_svc.public_job(job)


@router.get("/upload/{job_id}", dependencies=[require("CAN_UPLOAD")])
async def upload_status(job_id: str):
    """Poll a running/finished upload job for per-file status + readiness."""
    job = upload_svc.load_job(job_id)
    if not job:
        raise HTTPException(404, "upload job not found")
    return upload_svc.public_job(job)


class RedateBody(BaseModel):
    """Manual override of a Media's capture date.

    `timestamp` is a full ISO datetime (we always store the full shape so
    sort works); `precision` tells the UI how much of it to display + how
    much to truth-claim. A year-precision edit of "2000" is stored as
    `2000-01-01T00:00:00-04:00` with `precision='year'` so the UI knows
    not to render "Jan 1, 2000". TZ is always America/New_York per the
    project's single-tz policy.

    Re-ingest tooling (`mpp`) MUST honor `timestamp_source = 'manual'`
    and skip overwriting `m.timestamp` / `m.original_timestamp` — that
    keeps the user override across imports. (Cross-Claude contract.)
    """
    timestamp: str
    precision: Literal['day', 'month', 'year'] = 'day'

    @field_validator('timestamp')
    @classmethod
    def must_be_iso(cls, v: str) -> str:
        try:
            datetime.fromisoformat(v.replace('Z', '+00:00'))
        except ValueError as exc:
            raise ValueError(f"timestamp must be ISO-8601: {exc}") from exc
        return v


@router.patch("/media", dependencies=[require("CAN_EDIT_DATES")])
async def redate_media(request: Request, path: str = Query(...), body: RedateBody = ...):
    """Soft redate: overwrite Media.timestamp with a human-curated value,
    capturing the original on first edit. EXIF + sidecar untouched.
    Recorded in the change log (app.services.changes) — or not made at all."""
    async with get_session() as session:
        before = await history.read(session, path, "date")
        result = await session.run(
            """
            MATCH (m:Media {path: $path})
            SET m.original_timestamp   = coalesce(m.original_timestamp, m.timestamp),
                m.timestamp            = $timestamp,
                m.timestamp_source     = 'manual',
                m.timestamp_confidence = 'high',
                m.timestamp_precision  = $precision
            RETURN m { .path, .timestamp, .original_timestamp,
                       .timestamp_source, .timestamp_confidence,
                       .timestamp_precision } AS media
            """,
            path=path,
            timestamp=body.timestamp,
            precision=body.precision,
        )
        rec = await result.single()
        if not rec:
            raise HTTPException(404, "Media not found")
        after = await history.read(session, path, "date")
        if not await history.record_or_put_back(request, session, "date", path, before, after):
            raise history.NOT_RECORDED
    media = rec["media"]
    logger.bind(
        event="media.redated",
        path=path,
        old_ts=media.get("original_timestamp"),
        new_ts=media["timestamp"],
        precision=body.precision,
        by=getattr(request.state, "user_email", None),
        request_id=getattr(request.state, "request_id", None),
    ).info("media redated")
    return media


class LocationBody(BaseModel):
    """Manually assign GPS coordinates to a media file. Trickles to all three
    stores: the Neo4j node (so the gallery's GPS filter sees it), the .json
    sidecar (so /gallery/detail renders it), and the file's own EXIF/XMP GPS
    tags (so it survives re-extraction + travels with the file).
    """
    latitude:   float
    longitude:  float
    place_name: Optional[str] = None

    @field_validator('latitude')
    @classmethod
    def lat_range(cls, v: float) -> float:
        if not -90 <= v <= 90:
            raise ValueError("latitude must be between -90 and 90")
        return v

    @field_validator('longitude')
    @classmethod
    def lon_range(cls, v: float) -> float:
        if not -180 <= v <= 180:
            raise ValueError("longitude must be between -180 and 180")
        return v


def _write_sidecar_location(sidecar: Path, lat: float, lon: float, place_name: Optional[str],
                            city: Optional[str] = None) -> None:
    """Set location.primary (+ optional geolocation.city) in the .json sidecar,
    matching the shape /gallery/detail reads (results[0].metadata or metadata)."""
    data = json.loads(sidecar.read_text()) if sidecar.exists() else {}

    # Pre-existing keys can be present-but-null (e.g. "location": null), so
    # setdefault won't help — coerce each level to a dict explicitly.
    def _dict_at(parent: dict, key: str) -> dict:
        v = parent.get(key)
        if not isinstance(v, dict):
            v = {}
            parent[key] = v
        return v

    results = data.get("results")
    container = results[0] if isinstance(results, list) and results and isinstance(results[0], dict) else data
    meta = _dict_at(container, "metadata")
    loc = _dict_at(meta, "location")
    loc["primary"] = {
        "latitude": lat,
        "longitude": lon,
        "source": "manual",
        "sourceDetails": "Manually set in app",
    }
    # The town under geolocation.city, the spot's own name beside it.
    if city:
        _dict_at(loc, "geolocation")["city"] = city
    if place_name:
        loc["place_name"] = place_name
    else:
        loc.pop("place_name", None)
    sidecar.write_text(json.dumps(data, indent=2))


def _write_exif_gps(full_path: Path, lat: float, lon: float) -> bool:
    """Write GPS into the file. Images use the standard EXIF GPS block; videos
    use XMP-exif (QuickTime EXIF GPS is unreliable). Refs come from the sign;
    values are absolute."""
    import subprocess
    lat_ref = "N" if lat >= 0 else "S"
    lon_ref = "E" if lon >= 0 else "W"
    prefix = "XMP-exif:" if full_path.suffix.lower() in VIDEO_EXTS else ""
    tags = [
        f"-{prefix}GPSLatitude={abs(lat)}",  f"-{prefix}GPSLatitudeRef={lat_ref}",
        f"-{prefix}GPSLongitude={abs(lon)}", f"-{prefix}GPSLongitudeRef={lon_ref}",
    ]
    try:
        # -P preserves FileModifyDate. Without it exiftool stamps the file as
        # modified now, and for a photograph whose EXIF carries no date at all
        # the filesystem time is the ONLY date it has — so writing a GPS fix
        # silently destroyed the date. That happened once, to a real file, and
        # it was caught by luck.
        r = subprocess.run(["exiftool", "-P", "-overwrite_original", *tags, str(full_path)],
                           capture_output=True, text=True, timeout=60)
        return r.returncode == 0
    except Exception as e:
        log.warning(f"exiftool GPS write failed for {full_path}: {e}")
        return False


# How far to look for a neighbour that already knows its town (~3 km).
_TOWN_REACH = 0.03


async def town_near(session, lat: float, lon: float) -> tuple[str | None, str | None]:
    """The town and state of the nearest photograph that was geocoded (not
    set by hand), within about 3 km — offline, from what the archive knows."""
    rec = await (await session.run(
        """
        MATCH (n:Media)
        WHERE n.latitude > $lat - $r AND n.latitude < $lat + $r
          AND n.longitude > $lon - $r AND n.longitude < $lon + $r
          AND n.location_city IS NOT NULL AND coalesce(n.location_source, '') <> 'manual'
        WITH n ORDER BY (n.latitude - $lat) ^ 2 + (n.longitude - $lon) ^ 2 LIMIT 1
        RETURN n.location_city AS city, n.location_state AS state
        """, lat=lat, lon=lon, r=_TOWN_REACH)).single()
    return (rec.get("city"), rec.get("state")) if rec else (None, None)


async def _apply_location(session, path: str, lat: float, lon: float, place_name: Optional[str],
                          towns: dict | None = None) -> dict:
    """Trickle one file's GPS to graph + sidecar + EXIF. Shared by the single
    and bulk endpoints. Returns a per-item result dict (never raises).

    A place's name ("sandown-nh-house", "Grammy's") is its own field,
    place_name. Until 2026-12-08 it was written over location_city, which
    took the photo out of its town for the header search and the gallery's
    place filter. The town now comes from the nearest geocoded neighbour;
    with none near, the town it had stays. `towns` caches that per spot
    across a bulk edit."""
    full_path = settings.photos_root / path
    if not full_path.exists():
        return {"path": path, "ok": False, "error": "file not found"}
    spot = (round(lat, 4), round(lon, 4))
    if towns is not None and spot in towns:
        city, state = towns[spot]
    else:
        city, state = await town_near(session, lat, lon)
        if towns is not None:
            towns[spot] = (city, state)
    result = await session.run(
        """
        MATCH (m:Media {path: $path})
        SET m.original_latitude  = coalesce(m.original_latitude, m.latitude),
            m.original_longitude = coalesce(m.original_longitude, m.longitude),
            m.latitude        = $lat,
            m.longitude       = $lon,
            m.location_source = 'manual',
            m.place_name      = $place_name,
            m.location_city   = coalesce($city, m.location_city),
            m.location_state  = CASE WHEN $city IS NULL THEN m.location_state ELSE $state END
        RETURN m.path AS path
        """,
        path=path, lat=lat, lon=lon, place_name=place_name, city=city, state=state,
    )
    if not await result.single():
        return {"path": path, "ok": False, "error": "node not found"}
    from app.services.places import relink_photo
    await relink_photo(session, path)   # which named places it is now at

    # Sidecar + EXIF — best-effort. Graph is the filter's source of truth, so a
    # sidecar/EXIF hiccup doesn't fail the item.
    sidecar_ok = False
    try:
        _write_sidecar_location(Path(str(full_path) + ".json"), lat, lon, place_name, city)
        sidecar_ok = True
    except Exception as e:
        log.warning(f"sidecar location write failed for {path}: {e}")
    exif_ok = _write_exif_gps(full_path, lat, lon)
    return {"path": path, "ok": True, "sidecar_written": sidecar_ok, "exif_written": exif_ok}


@router.patch("/media/location", dependencies=[require("CAN_EDIT_LOCATIONS")])
async def set_media_location(request: Request, path: str = Query(...), body: LocationBody = ...):
    """Manually set a media file's GPS. Writes graph + sidecar + EXIF."""
    full_path = settings.photos_root / path
    if not full_path.exists():
        raise HTTPException(404, "Media file not found")
    async with get_session() as session:
        before = await history.read(session, path, "place")
        res = await _apply_location(session, path, body.latitude, body.longitude, body.place_name)
        if not res["ok"]:
            raise HTTPException(404, "Media node not found")
        after = await history.read(session, path, "place")
        if not await history.record_or_put_back(request, session, "place", path, before, after):
            raise history.NOT_RECORDED

    logger.bind(
        event="media.located",
        path=path,
        latitude=body.latitude,
        longitude=body.longitude,
        place_name=body.place_name,
        sidecar_ok=res["sidecar_written"],
        exif_ok=res["exif_written"],
        by=getattr(request.state, "user_email", None),
        request_id=getattr(request.state, "request_id", None),
    ).info("media located")
    return {
        "path": path,
        "latitude": body.latitude,
        "longitude": body.longitude,
        "place_name": body.place_name,
        "source": "manual",
        "sidecar_written": res["sidecar_written"],
        "exif_written": res["exif_written"],
    }


class BulkLocationBody(LocationBody):
    paths: list[str]


class BulkRedateBody(RedateBody):
    paths: list[str]


class HideBody(BaseModel):
    """Set aside, or bring back. Graph-only — the file is untouched."""
    paths: list[str]
    hidden: bool = True
    reason: Optional[str] = None


@router.patch("/media/hidden", dependencies=[require("CAN_HIDE_PHOTOS")])
async def set_media_hidden(request: Request, body: HideBody):
    """Mark media as hidden from the gallery, or unhide it.

    Not a delete and not `staged`. `staged` is a waiting room for uploads that
    have not been promoted; `hidden` is a decision that something belongs in
    the archive but not in the scroll -- geocache logs, screenshots, scans of
    paperwork. The node, the file and every relationship stay exactly as they
    were, and `include_hidden=true` brings them back into any gallery query.
    """
    import uuid
    bulk_id = uuid.uuid4().hex[:12]
    value = {"hidden": body.hidden, "reason": body.reason if body.hidden else None}
    updated = 0
    # One photo at a time, so each keeps its own before/after in the history
    # (and a bulk hide is one batch, undone together).
    async with get_session() as session:
        for p in body.paths:
            before = await history.read(session, p, "hidden")
            if before is None:
                continue
            await history.apply(session, p, "hidden", value)
            if await history.record_or_put_back(request, session, "hidden", p, before, value, bulk_id):
                updated += 1
    logger.bind(
        event="media.hidden" if body.hidden else "media.unhidden",
        bulk_id=bulk_id,
        count=updated,
        requested=len(body.paths),
        reason=body.reason,
        by=getattr(request.state, "user_email", None),
        request_id=getattr(request.state, "request_id", None),
    ).info("media hidden" if body.hidden else "media unhidden")
    return {"updated": updated, "requested": len(body.paths), "hidden": body.hidden,
            "batch_id": bulk_id}


@router.patch("/media/location/bulk", dependencies=[require("CAN_EDIT_LOCATIONS"), require("CAN_EDIT_IN_BULK")])
async def bulk_set_location(request: Request, body: BulkLocationBody):
    """Set the same GPS on many files at once — graph + sidecar + EXIF each,
    exactly like the single endpoint. Returns per-item ok/failed."""
    import uuid
    bulk_id = uuid.uuid4().hex[:12]
    results = []
    towns: dict = {}   # one neighbour lookup per spot, not per photo
    async with get_session() as session:
        for p in body.paths:
            before = await history.read(session, p, "place")
            res = await _apply_location(session, p, body.latitude, body.longitude, body.place_name, towns)
            if res["ok"]:
                after = await history.read(session, p, "place")
                if not await history.record_or_put_back(request, session, "place", p, before, after, bulk_id):
                    res = {"path": p, "ok": False, "error": "history not saved, so not changed"}
            results.append(res)
    ok = [r for r in results if r["ok"]]
    logger.bind(
        event="media.located_bulk",
        bulk_id=bulk_id,
        count=len(ok),
        requested=len(body.paths),
        latitude=body.latitude, longitude=body.longitude, place_name=body.place_name,
        by=getattr(request.state, "user_email", None),
        request_id=getattr(request.state, "request_id", None),
    ).info("media located (bulk)")
    return {"updated": len(ok), "requested": len(body.paths), "results": results, "batch_id": bulk_id}


async def _apply_redate(session, path: str, timestamp: str, precision: str) -> bool:
    """Graph-only soft redate (EXIF + sidecar untouched, matching the single
    redate's design). Returns True if the node was found + updated."""
    result = await session.run(
        """
        MATCH (m:Media {path: $path})
        SET m.original_timestamp   = coalesce(m.original_timestamp, m.timestamp),
            m.timestamp            = $timestamp,
            m.timestamp_source     = 'manual',
            m.timestamp_confidence = 'high',
            m.timestamp_precision  = $precision
        RETURN m.path AS path
        """,
        path=path, timestamp=timestamp, precision=precision,
    )
    return bool(await result.single())


@router.patch("/media/bulk", dependencies=[require("CAN_EDIT_DATES"), require("CAN_EDIT_IN_BULK")])
async def bulk_redate(request: Request, body: BulkRedateBody):
    """Set the same capture date on many files at once (graph-only, like the
    single redate). Returns per-item ok/failed."""
    import uuid
    bulk_id = uuid.uuid4().hex[:12]
    results = []
    async with get_session() as session:
        for p in body.paths:
            before = await history.read(session, p, "date")
            ok = await _apply_redate(session, p, body.timestamp, body.precision)
            if ok:
                after = await history.read(session, p, "date")
                ok = await history.record_or_put_back(request, session, "date", p, before, after, bulk_id)
            results.append({"path": p, "ok": ok})
    ok = [r for r in results if r["ok"]]
    logger.bind(
        event="media.redated_bulk",
        bulk_id=bulk_id,
        count=len(ok),
        requested=len(body.paths),
        timestamp=body.timestamp, precision=body.precision,
        by=getattr(request.state, "user_email", None),
        request_id=getattr(request.state, "request_id", None),
    ).info("media redated (bulk)")
    return {"updated": len(ok), "requested": len(body.paths), "results": results, "batch_id": bulk_id}


def _may_pick_places(request: Request) -> None:
    """The family's named places (homes among them), with exact coordinates,
    are for the location editor — or for anyone who may see exact spots."""
    if not (can(request, "CAN_EDIT_LOCATIONS") or can(request, "CAN_VIEW_EXACT_LOCATIONS")):
        raise HTTPException(403, "Not allowed")


@router.get("/place-shortcuts", dependencies=[Depends(_may_pick_places)])
async def place_shortcuts():
    """Known place → coords from the mmp config (Stephen's quick-picks). Empty
    when the config isn't present (e.g. deployed container)."""
    cfg = Path.home() / ".config" / "mmp" / "config.json"
    out = []
    try:
        locs = json.loads(cfg.read_text()).get("shortcuts", {}).get("locations", {})
        for name, coords in locs.items():
            try:
                lat, lon = (float(x) for x in str(coords).split(","))
                out.append({"name": name, "latitude": lat, "longitude": lon})
            except (ValueError, TypeError):
                continue
    except Exception:
        pass

    # Several shortcuts are the same spot under two names — "didi-house" and
    # "didis", "seacoast" and "seacoast-classical". Both stay valid for anything
    # that already refers to them by name; the picker just shows one, or the
    # same place appears twice and neither is obviously right.
    #
    # The longer name wins: it is the more specific one, and "Seacoast
    # Classical" tells you more than "Seacoast".
    by_coord: dict = {}
    for place in out:
        key = (round(place["latitude"], 5), round(place["longitude"], 5))
        kept = by_coord.get(key)
        if kept is None or len(place["name"]) > len(kept["name"]):
            by_coord[key] = place

    return sorted(by_coord.values(), key=lambda p: p["name"])


# The archive is overwhelmingly a New Hampshire family. Searching "Haverhill"
# should offer the one twenty minutes away before the one in Suffolk, England.
_NEW_ENGLAND = ("New Hampshire", "Massachusetts", "Maine", "Vermont",
                "Rhode Island", "Connecticut")
# Roughly New England, for Nominatim's soft viewbox bias.
_NE_VIEWBOX = "-73.8,47.5,-66.9,40.9"


def _place_rank(display_name: str) -> int:
    """Lower sorts first. Home state, then the region, then anywhere."""
    if "New Hampshire" in display_name:
        return 0
    if any(state in display_name for state in _NEW_ENGLAND):
        return 1
    if "United States" in display_name:
        return 2
    return 3


# The location editor's town search; it calls OpenStreetMap on our behalf.
@router.get("/geocode", dependencies=[require("CAN_EDIT_LOCATIONS")])
async def geocode(
    q: str = Query(..., min_length=2),
    anywhere: bool = Query(default=False, description="Drop the US/New England bias"),
):
    """Free-text place → candidate coordinates via OpenStreetMap Nominatim, so
    the location editor accepts "Haverhill, MA" instead of raw lat/lon.

    Results are biased toward home. Nominatim's own ordering is by prominence,
    which puts the English Haverhill above the one this family actually lives
    near — so the request carries a New England viewbox and the results are then
    re-ranked by state. `anywhere=true` turns that off, for the holiday photos.
    """
    import httpx
    params = {
        "q": q,
        "format": "json",
        # Ask for more than we show: the re-rank below needs candidates to
        # choose between, and Nominatim returns them by prominence.
        "limit": 15,
    }
    if not anywhere:
        params["countrycodes"] = "us"
        params["viewbox"] = _NE_VIEWBOX
        # bounded=0: a hint, not a fence. Austin still needs to be findable.
        params["bounded"] = 0
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(
                "https://nominatim.openstreetmap.org/search",
                params=params,
                headers={"User-Agent": "ourkin-family-archive/1.0 (personal, non-commercial)"},
            )
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        log.warning(f"geocode failed for {q!r}: {e}")
        raise HTTPException(502, "Geocoding service unavailable")

    out = []
    for d in data:
        try:
            out.append({
                "display_name": d.get("display_name"),
                "latitude": float(d["lat"]),
                "longitude": float(d["lon"]),
            })
        except (KeyError, TypeError, ValueError):
            continue

    if not anywhere:
        # Stable sort: within a rank, Nominatim's prominence ordering stands.
        out.sort(key=lambda o: _place_rank(o["display_name"] or ""))
    return out[:8]


@router.post("/media/rotate", dependencies=[require("CAN_ROTATE")])
async def rotate_media_endpoint(
    request: Request,
    path: str = Query(...),
    degrees: int = Query(default=90, description="90, 180 or 270, clockwise"),
):
    """Turn a photograph, and everything that has to turn with it.

    JPEGs go through jpegtran, which rearranges DCT blocks rather than decoding
    and re-encoding — lossless, because an archive should not shed a little
    quality every time somebody straightens a scan.

    Face bounding boxes are transformed and the face crops rotated to match.
    Leave those and every face lands boxed on the wrong side of the picture,
    which is worse than not offering rotation at all.
    """
    from app.services.rotate import rotate_media

    try:
        result = rotate_media(
            settings.photos_root, path, degrees,
            thumbs_root=settings.photos_root / "__thumbs",
            # The on-demand caches the media routes fall back to. Leaving
            # these behind means a rotated photograph keeps its old thumbnail
            # even after a hard refresh, because the stale file is still on
            # disk and gets served in preference to regenerating.
            cache_roots=(Path("/tmp/thumbs"), Path("/tmp/medium")),
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    except FileNotFoundError:
        raise HTTPException(404, "Media not found")
    except Exception as e:
        log.warning(f"rotate failed for {path!r}: {e}")
        raise HTTPException(500, f"could not rotate: {e}")

    # The graph carries display dimensions, which have just swapped.
    async with get_session() as session:
        before = await history.image_state(session, path)
        await session.run(
            "MATCH (m:Media {path: $path}) "
            "SET m.width = $w, m.height = $h, m.media_version = $v",
            path=path, w=result["width"], h=result["height"],
            v=result["version"],
        )
    await history.record_image(request, path, "rotate", before, result, degrees=degrees)

    logger.bind(
        event="media.rotated",
        path=path, degrees=degrees,
        lossless=result["lossless"],
        faces_moved=result["faces"],
        by=getattr(request.state, "user_email", None),
        request_id=getattr(request.state, "request_id", None),
    ).info("media rotated")

    return result


class DescriptionBody(BaseModel):
    description: str | None = None


@router.patch("/media/description", status_code=200, dependencies=[require("CAN_EDIT_DESCRIPTIONS")])
async def set_media_description(
    request: Request,
    path: str = Query(...),
    body: DescriptionBody = ...,
):
    """What somebody wants to say about a photograph, in their own words.

    Stored on the Media node rather than in the file. A description is a
    judgement about a picture — who is in it, what was happening, which house
    that is — not a property of the pixels, and the graph is where the archive
    keeps judgements. It also means writing one never rewrites the file.

    990 heritage scans already carry a description from their import; this is
    the first way to write one, or to correct one of those.
    """
    text = (body.description or "").strip() or None
    async with get_session() as session:
        before = await history.read(session, path, "caption")
        result = await session.run(
            "MATCH (m:Media {path: $path}) SET m.description = $text "
            "RETURN m.path AS path",
            path=path, text=text,
        )
        if not await result.single():
            raise HTTPException(404, "Media not found")
        after = await history.read(session, path, "caption")
        if not await history.record_or_put_back(request, session, "caption", path, before, after):
            raise history.NOT_RECORDED

    logger.bind(
        event="media.described",
        path=path,
        cleared=text is None,
        length=len(text or ""),
        by=getattr(request.state, "user_email", None),
        request_id=getattr(request.state, "request_id", None),
    ).info("media description set")

    return {"path": path, "description": text}


class DownloadBody(BaseModel):
    paths: list[str]
    # "share": copies with every hidden detail removed (CAN_DOWNLOAD).
    # "original": the real files (CAN_DOWNLOAD_ORIGINALS), GPS removed for
    # someone without exact locations.
    kind: Literal["share", "original"] = "share"


# A selection is a handful to a few hundred. Past that it is a job for the
# workshop tools, not a browser download that has to survive a flaky wifi link.
MAX_DOWNLOAD_FILES = 500
MAX_DOWNLOAD_BYTES = 4 * 1024 ** 3


@router.post("/download")
async def download_selection(request: Request, body: DownloadBody):
    """Zip up the selected photographs and hand them back.

    One archive rather than a burst of individual downloads: browsers block
    those after the second or third, so "download 40 photos" quietly becomes
    "download 3".

    Written to a temporary file rather than held in memory — a selection can
    easily be a gigabyte, and the originals are on local disk so building it
    costs little.
    """
    import tempfile
    import zipfile

    from fastapi.responses import FileResponse

    flag = "CAN_DOWNLOAD_ORIGINALS" if body.kind == "original" else "CAN_DOWNLOAD"
    if not can(request, flag):
        raise HTTPException(403, "Not allowed")
    paths = [p for p in dict.fromkeys(body.paths) if p]
    if not paths:
        raise HTTPException(400, "nothing selected")
    if len(paths) > MAX_DOWNLOAD_FILES:
        raise HTTPException(413, f"select at most {MAX_DOWNLOAD_FILES} at a time")

    root = settings.photos_root.resolve()
    files, total = [], 0
    for rel in paths:
        src = (settings.photos_root / rel).resolve()
        # Never let a path climb out of the archive.
        if not str(src).startswith(str(root)) or not src.is_file():
            continue
        total += src.stat().st_size
        if total > MAX_DOWNLOAD_BYTES:
            raise HTTPException(413, "selection is too large to download at once")
        files.append((src, rel))

    if not files:
        raise HTTPException(404, "none of those are here")

    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    tmp.close()
    with zipfile.ZipFile(tmp.name, "w", zipfile.ZIP_STORED) as zf:
        # ZIP_STORED, not DEFLATE: JPEGs and MP4s are already compressed, so
        # deflating them spends minutes to save nothing.
        # Each file is what that person may have: a share copy, or the
        # original (minus GPS without exact locations — it used to zip raw
        # originals for everyone, GPS and all).
        from app.services.share_copy import share_copy
        from app.services.strip_gps import strip_jpeg_gps
        exact = can(request, "CAN_VIEW_EXACT_LOCATIONS")
        taken = {}
        if body.kind == "share":
            try:
                async with get_session() as session:
                    taken = {r["p"]: r["t"] for r in await (await session.run(
                        "MATCH (m:Media) WHERE m.path IN $paths RETURN m.path AS p, m.timestamp AS t",
                        paths=[rel for _, rel in files])).data()}
            except Exception:   # noqa: BLE001 — no graph, no dates: the copies still work
                taken = {}
        for src, rel in files:
            name = Path(rel).name
            if body.kind == "share":
                zf.write(share_copy(src, rel, taken.get(rel)), arcname=name)
            elif not exact and src.suffix.lower() in (".jpg", ".jpeg"):
                zf.writestr(name, strip_jpeg_gps(src.read_bytes()))
            else:
                zf.write(src, arcname=name)

    from app.services import activity
    await activity.record(request, f"download_{body.kind}", [rel for _, rel in files], {"zip": True})
    logger.bind(
        event="media.downloaded",
        count=len(files), bytes=total,
        by=getattr(request.state, "user_email", None),
        request_id=getattr(request.state, "request_id", None),
    ).info("selection downloaded")

    stamp = datetime.now().strftime("%Y-%m-%d")
    return FileResponse(
        tmp.name,
        media_type="application/zip",
        filename=f"ourkin-{stamp}-{len(files)}-photos.zip",
        background=BackgroundTask(os.unlink, tmp.name),
    )


# Repair (scratch and dust removal) is for scanned prints, and only up to a
# size the graphics card can hold. The biggest success so far was 5.8 MP; a
# 24.5 MP phone photo ran it out of memory (2026-11-29). Raise this once a
# bigger scan is proven to work.
REPAIR_MAX_MP = 8.0


async def _repairable(session, path: str) -> dict:
    """{ok, reason}: may this photo be repaired, and if not, why — in words.

    A scan is anything labelled Heritage, or a photo with no camera
    information dated before 2000 (a print that was scanned, not a digital
    photo). Old prints missing the Heritage label are why the second rule
    exists; tagging them properly would make it unnecessary.
    """
    rec = await (await session.run(
        """
        MATCH (m:Media {path: $path})
        RETURN m:Heritage AS heritage, m:Video AS video, m.camera_make AS make,
               m.timestamp AS ts, m.width AS w, m.height AS h
        """, path=path)).single()
    if not rec:
        return {"ok": False, "reason": "Photo not found."}
    if rec["video"]:
        return {"ok": False, "reason": "Videos can't be repaired."}
    scan = rec["heritage"] or (rec["make"] is None and (rec["ts"] or "9999") < "2000")
    if not scan:
        return {"ok": False, "reason": "Repair is for scanned prints, and this looks like a "
                                       "photo taken on a camera or phone."}
    mp = (rec["w"] or 0) * (rec["h"] or 0) / 1e6
    if mp > REPAIR_MAX_MP:
        return {"ok": False, "reason": f"Too large to repair ({mp:.1f} MP — the most it can "
                                       f"take is {REPAIR_MAX_MP:g} MP)."}
    return {"ok": True, "reason": None}


class RestoreBody(BaseModel):
    steps: list[Literal["repair", "sharpen", "color", "fill"]] = Field(min_length=1, max_length=3)
    colors: str = Field("", max_length=500)
    marks: str | None = None      # the damage or the hole, marked by hand: a PNG data URL
    protect: str | None = None    # where sharpening may not change anything, the same way
    text: str = Field("", max_length=500)   # what belongs in the hole
    more: bool = False            # add color or filled versions to the ones already made


# The AI redraws at about 1280 pixels, so a larger scan comes out softer, not
# sharper. About nine in ten of the old scans are smaller than this.
SHARPEN_MAX_SIDE = 2500


async def _check_sharpenable(path: str) -> None:
    async with get_session() as session:
        rec = await (await session.run(
            "MATCH (m:Media {path: $path}) RETURN m.width AS w, m.height AS h", path=path)).single()
    if rec and max(rec["w"] or 0, rec["h"] or 0) > SHARPEN_MAX_SIDE:
        raise HTTPException(400, "This scan is already large, and sharpening would make it softer.")


async def _check_repairable(path: str) -> None:
    # Checked before any work starts — a refusal here costs nothing, a run
    # that won't fit costs minutes and then fails.
    async with get_session() as session:
        check = await _repairable(session, path)
    if not check["ok"]:
        raise HTTPException(400, check["reason"])


def _restore_error(doing: str, path: str, e: Exception) -> HTTPException:
    from app.services.restore import Busy
    code = {Busy: 409, FileNotFoundError: 404, ValueError: 400}.get(type(e), 500)
    if code == 500:
        log.warning(f"{doing} failed for {path!r}: {e}")
    return HTTPException(code, str(e))


@router.post("/media/restore/detect", dependencies=[require("CAN_REPAIR_PHOTOS")])
async def restore_detect(path: str = Query(...), damage: bool = True, faces: bool = False,
                         tight: bool = False):
    """Mark likely scratches and spots, for somebody to correct before a
    repair, and/or the faces the AI will leave alone (tight: without a margin,
    for filling beside them). A few seconds, without the graphics card."""
    from app.services.restore import detect_marks

    await _check_repairable(path)
    try:
        found = await asyncio.to_thread(detect_marks, settings.photos_root, path, damage=damage, faces=faces,
                                        tight=tight)
    except Exception as e:
        raise _restore_error("finding damage", path, e)
    return {f"{name}_url": file and with_v(f"/api/media/{file}") for name, file in found.items()}


@router.post("/media/restore", dependencies=[require("CAN_REPAIR_PHOTOS")])
async def restore_start(request: Request, body: RestoreBody, path: str = Query(...)):
    """Start making repaired, sharpened and/or colorized versions, or filled ones, leaving the photograph
    alone. Takes a minute or two; GET the same path for progress.

    Nothing is written over until `/restore/apply` is called, because a
    restoration is a machine's opinion about what a photograph used to look
    like: usually right, and "usually" is exactly why somebody should see it
    first.
    """
    from app.services.restore import start_job

    await _check_repairable(path)
    if "sharpen" in body.steps and not body.more:
        await _check_sharpenable(path)
    try:
        await asyncio.to_thread(start_job, settings.photos_root, path, steps=body.steps, colors=body.colors,
                                marks=body.marks, protect=body.protect, text=body.text, more=body.more)
    except Exception as e:
        raise _restore_error("starting a repair", path, e)

    logger.bind(
        event="media.restore.started", path=path, steps=body.steps, more=body.more,
        by=getattr(request.state, "user_email", None),
        request_id=getattr(request.state, "request_id", None),
    ).info("restore versions started")
    return await restore_status(path)


@router.get("/media/restore", dependencies=[require("CAN_REPAIR_PHOTOS")])
async def restore_status(path: str = Query(...)):
    """How far it is, and the versions finished so far."""
    from app.services.restore import job_status, tones, version_path

    try:
        status = job_status(settings.photos_root, path)
    except ValueError as e:
        raise HTTPException(400, str(e))
    root = settings.photos_root.resolve()
    return {**status, "tones": tones(settings.photos_root, path), "versions": [
        {"name": name, "url": with_v(
            f"/api/media/{version_path(settings.photos_root, path, name).relative_to(root)}")}
        for name in status["versions"]]}


@router.delete("/media/restore", status_code=204, dependencies=[require("CAN_REPAIR_PHOTOS")])
async def restore_discard(path: str = Query(...)):
    """Stop, and throw the versions away. The photograph was never touched."""
    from app.services.restore import discard_versions

    try:
        await asyncio.to_thread(discard_versions, settings.photos_root, path)
    except ValueError as e:
        raise HTTPException(400, str(e))


_EDIT_NAMES = {"repaired": "repair", "sharpened": "sharpen", "color": "colorize", "filled": "fill"}


@router.post("/media/restore/apply", dependencies=[require("CAN_REPAIR_PHOTOS")])
async def restore_apply(request: Request, path: str = Query(...), choice: str = Query(...),
                        contrast: Literal["0", "25", "50", "75", "100"] = "50"):
    """Keep one version, replacing the photograph and deleting the others —
    except the repaired and sharpened ones it was made from, which are kept too.

    The photograph as it was is copied to originals/ first, mirroring the
    archive's shape, so this is undoable.
    """
    from app.services.restore import apply_version

    await _check_repairable(path)
    async with get_session() as session:
        rec = await (await session.run(
            "MATCH (m:Media {path: $path}) RETURN m.restored AS restored", path=path)).single()
    try:
        result = await asyncio.to_thread(
            apply_version, settings.photos_root, path, choice, was_repaired=bool(rec and rec["restored"]),
            contrast=int(contrast),
            thumbs_root=settings.photos_root / "__thumbs",
            cache_roots=(Path("/tmp/thumbs"), Path("/tmp/medium")),
        )
    except Exception as e:
        raise _restore_error("keeping a version", path, e)

    async with get_session() as session:
        before = await history.image_state(session, path)
        await session.run(
            "MATCH (m:Media {path: $path}) "
            "SET m.width = $w, m.height = $h, m.media_version = $v, m.restored = true",
            path=path, w=result["width"], h=result["height"], v=result["version"],
        )
    await history.record_image(request, path, _EDIT_NAMES[choice.rstrip("0123456789")],
                               before, result)

    logger.bind(
        event="media.restored", path=path, choice=choice, contrast=contrast,
        width=result["width"], height=result["height"],
        faces_moved=result["faces_moved"],
        original=result["original"],
        by=getattr(request.state, "user_email", None),
        request_id=getattr(request.state, "request_id", None),
    ).info("restoration applied")

    return result


@router.post("/media/show", dependencies=[require("CAN_REPAIR_PHOTOS")])
async def show_version_endpoint(request: Request, path: str = Query(...),
                                version: Literal["original", "filled", "repaired", "sharpened", "color"] = Query(...)):
    """Choose which kept version is the photograph, everywhere it's shown.
    The others stay kept, so this can always be changed back."""
    from app.services.restore import show_version

    try:
        result = await asyncio.to_thread(
            show_version, settings.photos_root, path, version,
            thumbs_root=settings.photos_root / "__thumbs",
            cache_roots=(Path("/tmp/thumbs"), Path("/tmp/medium")),
        )
    except Exception as e:
        raise _restore_error("showing a version", path, e)

    async with get_session() as session:
        before = await history.image_state(session, path)
        await session.run(
            "MATCH (m:Media {path: $path}) "
            "SET m.width = $w, m.height = $h, m.media_version = $v, m.restored = $restored",
            path=path, w=result["width"], h=result["height"], v=result["version"],
            restored=version != "original",
        )
        # Boxes from before a crop are back, so the people it took off are too.
        retagged = await _retag_from_original(session, path) if result["faces_replaced"] else []
    await history.record_image(request, path, f"show {version}", before, result)
    for t in retagged:
        await history.record_tag(request, path, "back_with_original", t)
    logger.bind(
        event="media.version_shown", path=path, version=version,
        by=getattr(request.state, "user_email", None),
        request_id=getattr(request.state, "request_id", None),
    ).info("photo version chosen")
    return result


@router.post("/media/tone", dependencies=[require("CAN_ADJUST_TONE")])
async def adjust_tone(
    request: Request,
    path: str = Query(...),
    shadows: int = Query(0, ge=-100, le=100),
    midtones: int = Query(0, ge=-100, le=100),
    highlights: int = Query(0, ge=-100, le=100),
):
    """Lift or lower the dark, middle and bright parts of a photograph.

    Arithmetic, not a model: it does exactly what it is told, which is the
    point. A flat scan can be opened up without anything being invented.

    The photograph as it was is kept under originals/, as a restoration is —
    this re-encodes, so repeated goes compound the loss, and somebody who
    overdoes it should get back to the scan rather than their last attempt.
    """
    from app.services.tone import apply_tone

    try:
        result = apply_tone(
            settings.photos_root, path,
            shadows=shadows, midtones=midtones, highlights=highlights,
            thumbs_root=settings.photos_root / "__thumbs",
            cache_roots=(Path("/tmp/thumbs"), Path("/tmp/medium")),
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    except FileNotFoundError:
        raise HTTPException(404, "Media not found")
    except Exception as e:
        log.warning(f"tone failed for {path!r}: {e}")
        raise HTTPException(500, f"could not adjust: {e}")

    async with get_session() as session:
        before = await history.image_state(session, path)
        await session.run(
            "MATCH (m:Media {path: $path}) SET m.media_version = $v",
            path=path, v=result["version"],
        )
    await history.record_image(request, path, "tone", before, result,
                               shadows=shadows, midtones=midtones, highlights=highlights)

    logger.bind(
        event="media.toned", path=path,
        shadows=shadows, midtones=midtones, highlights=highlights,
        original=result["original"],
        by=getattr(request.state, "user_email", None),
        request_id=getattr(request.state, "request_id", None),
    ).info("tone adjusted")

    return result


@router.post("/media/crop", dependencies=[require("CAN_CROP")])
async def crop_media_endpoint(
    request: Request,
    path: str = Query(...),
    x: int = Query(..., ge=0, description="left edge, in displayed pixels"),
    y: int = Query(..., ge=0, description="top edge, in displayed pixels"),
    w: int = Query(..., gt=0, description="width, in displayed pixels"),
    h: int = Query(..., gt=0, description="height, in displayed pixels"),
    angle: float = Query(
        0.0, ge=-45, le=45,
        description="straighten clockwise by this many degrees before cropping",
    ),
):
    """Crop a photograph, keeping the original.

    Unlike rotation, this destroys pixels and keeps no copy — there is no undo.
    Deleting a photograph moves it to the trash; cropping one does not, because
    at 1.3TB the archive cannot carry a second copy of everything anybody trims.

    The rectangle is in the coordinates of the photograph as DISPLAYED, which
    is what the reader drew it on. Mapping it onto the stored pixels is the
    service's problem — a portrait phone photograph is stored landscape, and
    cropping "the top" without accounting for that takes a strip off the side.

    JPEGs go through jpegtran, which cuts on the MCU grid and so rounds the
    rectangle outward: the result can be a few pixels larger than asked. Face
    boxes are moved by what actually happened rather than what was requested,
    and faces left mostly outside the frame are dropped.

    `angle` straightens first, clockwise, and the rectangle is read against the
    straightened picture — the caller drew it on a preview that was already
    turned. Straightening cannot be lossless: jpegtran works in whole blocks
    and whole quarter-turns, so any other angle costs one re-encode. Worth it
    for a crooked scan, which is the only thing anybody straightens.
    """
    from app.services.crop import crop_media

    try:
        result = crop_media(
            settings.photos_root, path, (x, y, w, h), angle=angle,
            thumbs_root=settings.photos_root / "__thumbs",
            cache_roots=(Path("/tmp/thumbs"), Path("/tmp/medium")),
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    except FileNotFoundError:
        raise HTTPException(404, "Media not found")
    except Exception as e:
        log.warning(f"crop failed for {path!r}: {e}")
        raise HTTPException(500, f"could not crop: {e}")

    async with get_session() as session:
        before = await history.image_state(session, path)
        await session.run(
            "MATCH (m:Media {path: $path}) "
            "SET m.width = $w, m.height = $h, m.media_version = $v",
            path=path, w=result["width"], h=result["height"], v=result["version"],
        )
        removed = await _untag_cropped_out(session, path, result.get("dropped_indexes") or [])
    await history.record_image(request, path, "crop", before, result)
    for t in removed:
        await history.record_tag(request, path, "cropped_out", t)

    logger.bind(
        event="media.cropped",
        path=path, rect=f"{w}x{h}+{x}+{y}",
        lossless=result["lossless"],
        faces_kept=result["faces_kept"], faces_dropped=result["faces_dropped"],
        by=getattr(request.state, "user_email", None),
        request_id=getattr(request.state, "request_id", None),
    ).info("media cropped")

    return result


async def _untag_cropped_out(session, path: str, face_indexes: list[int]) -> list[dict]:
    """A crop that cuts somebody out means they're no longer in the photo.

    Their face-tied tags come off (so person pages, filters and counts stay
    right without each having to know about crops), and are kept beside the
    original so "back to original" puts them on again exactly as they were.
    Tags not tied to a face (some old scans) can't be judged by a crop and
    are left alone.
    """
    from app.services.restore import keep_tags
    if not face_indexes:
        return []
    rows = await (await session.run(
        """
        MATCH (p:Person)-[r:APPEARS_IN]->(m:Media {path: $path})
        WHERE r.face_index IN $idx
        RETURN p.id AS person_id, p.name AS name, properties(r) AS props
        """, path=path, idx=face_indexes)).data()
    if not rows:
        return []
    keep_tags(settings.photos_root, path, rows)          # kept first, then removed
    await session.run(
        """
        MATCH (:Person)-[r:APPEARS_IN]->(m:Media {path: $path})
        WHERE r.face_index IN $idx
        DELETE r
        """, path=path, idx=face_indexes)
    _forget_assigned_faces()
    return rows


async def _retag_from_original(session, path: str) -> list[dict]:
    """Put back the tags crops took off. Then the kept list is cleared — they
    are on the photo again, and a later crop keeps afresh."""
    from app.services.restore import kept_tags_path, take_kept_tags
    tags = take_kept_tags(settings.photos_root, path)
    for t in tags:
        await session.run(
            """
            MATCH (p:Person {id: $pid}), (m:Media {path: $path})
            MERGE (p)-[r:APPEARS_IN {face_index: $props.face_index}]->(m)
            SET r += $props
            """, pid=t["person_id"], path=path, props=t["props"])
    if tags:
        kept_tags_path(settings.photos_root, path).unlink(missing_ok=True)
        _forget_assigned_faces()
    return tags


def _forget_assigned_faces() -> None:
    """The faces pages cache which faces are tagged for a minute; a tag that
    changed here should show there now, not in a minute."""
    try:
        from app.routers import faces
        faces._neo4j_assigned = None
    except Exception:   # noqa: BLE001 — a cache, it heals itself anyway
        pass


@router.post("/media/original", dependencies=[require("CAN_RESTORE_ORIGINAL")])
async def back_to_original_endpoint(request: Request, path: str = Query(...)):
    """Put back the photograph as it was before anybody cropped, toned or
    repaired it — the copy kept under originals/ on the first such edit.
    Pixels, face boxes and dimensions go back; a place or caption set since
    stays. Recorded in the change log as an image edit."""
    from app.services.restore import back_to_original
    try:
        result = back_to_original(
            settings.photos_root, path,
            thumbs_root=settings.photos_root / "__thumbs",
            cache_roots=(Path("/tmp/thumbs"), Path("/tmp/medium")),
        )
    except FileNotFoundError:
        raise HTTPException(404, "No original has been kept for this photo.")
    except Exception as e:
        log.warning(f"back to original failed for {path!r}: {e}")
        raise HTTPException(500, f"could not put the original back: {e}")

    async with get_session() as session:
        before = await history.image_state(session, path)
        await session.run(
            "MATCH (m:Media {path: $path}) "
            "SET m.width = $w, m.height = $h, m.media_version = $v, m.restored = false",
            path=path, w=result["width"], h=result["height"], v=result["version"],
        )
        retagged = await _retag_from_original(session, path)
    await history.record_image(request, path, "original", before, result)
    for t in retagged:
        await history.record_tag(request, path, "back_with_original", t)
    logger.bind(
        event="media.original_restored", path=path,
        width=result["width"], height=result["height"],
        by=getattr(request.state, "user_email", None),
        request_id=getattr(request.state, "request_id", None),
    ).info("original put back")
    return result


# The labels a photo can carry. A deleted photo has them all removed and
# swapped for :Deleted — every query in the api asks for :Media, so it drops
# out everywhere at once — and gets them back on restore.
MEDIA_LABELS = ("Media", "Photo", "Video", "Heritage", "Document", "Audio")
_RELABEL = "\n".join(
    f"FOREACH (_ IN CASE WHEN '{l}' IN m.deleted_labels THEN [1] ELSE [] END | SET m:{l})"
    for l in MEDIA_LABELS)


@router.delete("/media", status_code=204, dependencies=[require("CAN_DELETE_PHOTOS")])
async def delete_media(request: Request, path: str = Query(...)):
    """Delete a photo — softly, so it can be brought back whole.

    The file and its sidecar companions move to `/photos/trash/<path>`, as
    before. The graph node is no longer destroyed (that took its faces,
    albums, favorites and people with it, past any undo): it keeps every
    relationship and swaps its labels for :Deleted, remembering what they
    were. Restore (POST /gallery/trash/restore) moves the files back and
    gives the labels back. Listed on Admin → Trash.
    """
    from pathlib import Path
    src = settings.photos_root / path
    trash_root = settings.photos_root / "trash"

    moved: list[str] = []
    file_existed = src.exists()
    if file_existed:
        dst = trash_root / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            src.rename(dst)
            moved.append(path)
        except OSError as e:
            raise HTTPException(500, f"could not move file to trash: {e}")
        # All known sidecar siblings live next to the main file with the
        # same stem + a known suffix. Move whichever exist.
        SIDECARS = [
            '.json', '.objects.json', '.clip.json', '.scenes.json',
            '.faces.json', '.srt', '.txt', '.poster.jpg', '_plain.txt',
        ]
        for suf in SIDECARS:
            side_src = Path(str(src) + suf)
            if side_src.exists():
                side_dst = Path(str(dst) + suf)
                try:
                    side_src.rename(side_dst)
                    moved.append(str(side_src.relative_to(settings.photos_root)))
                except OSError:
                    pass  # don't fail the whole delete on a stray sidecar

    async with get_session() as session:
        res = await session.run(
            f"""
            MATCH (m:Media {{path: $path}})
            SET m.deleted_labels = [l IN labels(m) WHERE l IN $known],
                m.deleted_at = toString(datetime()), m.deleted_by = $by,
                m.trashed_files = $moved
            REMOVE {", ".join(f"m:{l}" for l in MEDIA_LABELS)}
            SET m:Deleted
            RETURN 1 AS ok
            """,
            path=path, known=list(MEDIA_LABELS), moved=moved,
            by=getattr(request.state, "user_email", None),
        )
        node_existed = bool(await res.single())
    if node_existed:
        await history.record_image(request, path, "delete", None,
                                   {"width": None, "height": None, "version": None})

    if not node_existed and not file_existed:
        raise HTTPException(404, "Media not found in graph or on disk")

    logger.bind(
        event="media.deleted",
        path=path,
        moved_to_trash=moved,
        node_existed=node_existed,
        file_existed=file_existed,
        by=getattr(request.state, "user_email", None),
        request_id=getattr(request.state, "request_id", None),
    ).info("media deleted")


@router.get("/trash", dependencies=[require("CAN_DELETE_PHOTOS")])
async def list_trash(limit: int = 200):
    """Deleted photos, newest first — for Admin → Trash."""
    async with get_session() as session:
        rows = await (await session.run(
            """
            MATCH (m:Deleted)
            OPTIONAL MATCH (p:Person)-[:APPEARS_IN]->(m)
            WITH m, collect(DISTINCT p.name)[..6] AS people
            RETURN m.path AS path, m.deleted_at AS deleted_at, m.deleted_by AS deleted_by,
                   m.timestamp AS timestamp, m.width AS width, m.height AS height,
                   'Video' IN m.deleted_labels AS is_video, people
            ORDER BY m.deleted_at DESC LIMIT $limit
            """, limit=limit)).data()
    for r in rows:
        r["thumbnail_url"] = with_v(f"/api/media/thumb/{r['path'].removeprefix('archive/')}")
    return {"items": rows}


@router.post("/trash/restore", dependencies=[require("CAN_DELETE_PHOTOS")])
async def restore_from_trash(request: Request, path: str = Query(...)):
    """Bring a deleted photo back whole: files out of the trash, labels back,
    and every face, album and favorite still attached because they never
    left."""
    trash_root = settings.photos_root / "trash"
    async with get_session() as session:
        rec = await (await session.run(
            "MATCH (m:Deleted {path: $path}) RETURN m.trashed_files AS files", path=path)).single()
        if not rec:
            raise HTTPException(404, "That photo isn't in the trash.")
        if await (await session.run("MATCH (m:Media {path: $path}) RETURN 1", path=path)).single():
            raise HTTPException(409, "Another photo now sits at that path, so this one can't go back there.")
        for rel in rec["files"] or []:
            src, dst = trash_root / rel, settings.photos_root / rel
            if src.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                src.rename(dst)
        await session.run(
            f"""
            MATCH (m:Deleted {{path: $path}})
            {_RELABEL}
            REMOVE m:Deleted, m.deleted_labels, m.deleted_at, m.deleted_by, m.trashed_files
            """, path=path)
    await history.record_image(request, path, "undelete", None,
                               {"width": None, "height": None, "version": None})
    logger.bind(event="media.undeleted", path=path,
                by=getattr(request.state, "user_email", None),
                request_id=getattr(request.state, "request_id", None)).info("media restored from trash")
    return {"path": path, "restored": True}


@router.get("/years")
async def list_years(request: Request, min_confidence: str = Query(default="all"),
                     confidence: Optional[str] = Query(default=None)):
    """Distinct years that have media, with counts. Used by the date scrubber."""
    # min_confidence not in the set (e.g. "all") = no confidence filter, so
    # undated / NULL-confidence media (scanned albums etc.) become visible too.
    where = "p.timestamp IS NOT NULL"
    qparams: dict = {}
    scope_cond, scope_params = photo_where(request, "p")
    if scope_cond:
        where = scope_cond + " AND " + where
        qparams.update(scope_params)
    if confidence in CONFIDENCE_ORDER:
        where = "p.timestamp_confidence = $conf_exact AND " + where
        qparams["conf_exact"] = confidence
    else:
        conf = CONFIDENCE_SETS.get(min_confidence)
        if conf is not None:
            where = "p.timestamp_confidence IN $conf AND " + where
            qparams["conf"] = conf
    q = f"""
        MATCH (p:Media)
        WHERE {where}
        WITH substring(toString(p.timestamp), 0, 4) AS year
        RETURN year, count(*) AS count
        ORDER BY year DESC
    """
    async with get_session() as session:
        res = await session.run(q, **qparams)
        rows = await res.data()
    return [{"year": int(r["year"]), "count": r["count"]} for r in rows if r["year"].isdigit()]


@router.get("/cameras", dependencies=[require("CAN_VIEW_PHOTO_INFO")])
async def list_cameras():
    """Distinct camera models with counts — populates the gallery filter
    dropdown. Documents / face-crops excluded (consistent with the grid)."""
    q = """
        MATCH (p:Media)
        WHERE p.camera_model IS NOT NULL
          AND NOT p:Document AND NOT p.path CONTAINS '__faces'
        RETURN p.camera_make AS make, p.camera_model AS model, count(*) AS count
        ORDER BY count DESC
    """
    async with get_session() as session:
        res = await session.run(q)
        rows = await res.data()
    return [{"make": r["make"], "model": r["model"], "count": r["count"]} for r in rows]


# What CAN_VIEW_PHOTO_INFO covers in the detail payload: the camera and its
# settings, the file itself, and the processing notes. Width and height stay —
# the face boxes are drawn against them — but format, megapixels and the rest
# of the file's particulars go.
PHOTO_INFO_KEYS = ("camera", "settings", "processing", "readiness", "file", "filename")
# What CAN_VIEW_EXACT_LOCATIONS covers: the coordinates and anything precise
# enough to stand in for them — altitude, accuracy, postcode, and the nearby
# named hills and streams, which pin a spot nearly as well as a coordinate.
# The town, county, state and timezone stay.
EXACT_LOCATION_KEYS = ("latitude", "longitude", "altitude_m", "accuracy", "postal_code",
                       "landmark", "landmark_category", "landmark_distance_m", "landmarks")


def _town_only(out: dict) -> dict:
    if isinstance(out.get("location"), dict):
        out["location"] = {k: v for k, v in out["location"].items() if k not in EXACT_LOCATION_KEYS}
    return out


def _without_guesses(out: dict) -> dict:
    """The recognizer's "Is this …?" only for CAN_SEE_FACE_GUESSES."""
    for f in out.get("unidentified") or []:
        f.pop("suggestion", None)
    return out


def _without_faces(out: dict) -> dict:
    """Who is in the photo and where (CAN_VIEW_FACES): the tagged people, the
    unnamed faces and their guesses, the dismissed ones, and the count. The
    face-crop files themselves stay reachable — they are pieces of a photo
    this person may already see, and person avatars are made of them; it is
    the naming and placing that the flag guards."""
    out.update(people=[], unidentified=[], dismissed=[], face_count=None)
    return out


PHOTO_INFO_MEDIA_KEYS = ("format", "megapixels", "orientation",
                         "dominantColor", "meanColor", "salientColor")


def _without_photo_info(out: dict) -> dict:
    for k in PHOTO_INFO_KEYS:
        out.pop(k, None)
    if isinstance(out.get("media"), dict):
        out["media"] = {k: v for k, v in out["media"].items() if k not in PHOTO_INFO_MEDIA_KEYS}
    return out


@router.get("/detail")
async def media_detail(request: Request, path: str = Query(...)):
    # Outside their scope, the photo doesn't exist for them.
    if not await can_see(request, path):
        raise HTTPException(404, "Media not found")
    out = await _media_detail(path)
    # The raw sidecar used to ride along whole — GPS, camera, everything —
    # and nothing in the app reads it. Gone for everyone.
    out.pop("sidecar", None)
    if not can(request, "CAN_VIEW_EXACT_LOCATIONS"):
        _town_only(out)
    if not can(request, "CAN_VIEW_FACES"):
        _without_faces(out)
    elif not can(request, "CAN_SEE_FACE_GUESSES", legacy=_legacy_admin(request)):
        _without_guesses(out)
    mark_linkable(request, out.get("people"))
    return out if can(request, "CAN_VIEW_PHOTO_INFO") else _without_photo_info(out)


async def _media_detail(path: str) -> dict:
    full_path = settings.photos_root / path
    if not full_path.exists():
        raise HTTPException(status_code=404, detail="Media not found")

    sidecar = Path(str(full_path) + ".json")
    base = {"path": path, "filename": full_path.name}
    # Filled in from the Media node below. Writing about a photograph is half
    # of what an archive is for, so it belongs in the payload whether or not a
    # sidecar exists.
    base["description"] = None
    # A photograph that has been restored keeps what it looked like before,
    # under originals/ mirroring the archive's shape. Offering it here is what
    # lets the viewer show the before — and it is the only record that the
    # picture on screen is partly a machine's work.
    original_rel = f"originals/{path.removeprefix('archive/')}"
    base["original_url"] = (
        with_v(f"/api/media/{original_rel}")
        if (settings.photos_root / original_rel).is_file()
        else None
    )
    # Repaired and color versions kept beside it, and which one this is now.
    from app.services.restore import kept_versions
    kept = await asyncio.to_thread(kept_versions, settings.photos_root, path)
    base["versions"] = kept and {
        "showing": kept["showing"],
        "choices": [{"name": name, "url": with_v(f"/api/media/{file.relative_to(settings.photos_root)}")}
                    for name, file in kept["paths"].items()],
    }

    # Query Neo4j for people (with face_index + crop_path from relationship)
    # and the Media node itself (for heritage fields).
    people = []
    face_count = None
    media_node = {}
    try:
        async with get_session() as session:
            result = await session.run(
                """
                MATCH (person:Person)-[rel:APPEARS_IN]->(p:Media {path: $path})
                RETURN person.id AS id, person.name AS name,
                       person.known_as AS known_as, person.avatar AS avatar,
                       person.birth_date AS birth_date,
                       person.birth_date_precision AS birth_date_precision,
                       rel.face_index AS face_index, rel.crop_path AS crop_path,
                       rel.tagged_by AS tagged_by
                ORDER BY person.name
                """,
                path=path,
            )
            people = await result.data()

            node_res = await session.run(
                "MATCH (p:Media {path: $path}) RETURN p",
                path=path,
            )
            node_rec = await node_res.single()
            if node_rec:
                media_node = dict(node_rec["p"])
            # Whether Repair can run here, and why not — so the button can
            # say so rather than spending minutes finding out.
            base["repair"] = await _repairable(session, path)
            base["hidden"] = bool(media_node.get("hidden"))
    except Exception as e:
        log.warning(f"Neo4j query failed for {path}: {e}")

    # Heritage fields live on the Media node (set when the item was imported
    # via mpp's heritage flags). Surface them so MediaDetail can render the
    # same scrapbook context whether the user got here from the main gallery
    # or from a collection.
    audio_url = None
    if media_node.get("audio_file"):
        audio_rel = f"{Path(path).parent}/{media_node['audio_file']}"
        if (settings.photos_root / audio_rel).exists():
            audio_url = with_v(f"/api/media/{audio_rel}")
    subtitle_url = with_v(f"/api/media/vtt/{path}") if media_node.get("has_subtitles") else None
    heritage = {
        "content_date":             media_node.get("content_date"),
        "content_date_precision":   media_node.get("content_date_precision"),
        "content_date_explanation": media_node.get("content_date_explanation"),
        "context_type":             media_node.get("context_type"),
        "context_subject":          media_node.get("title"),
        "context_notes":            media_node.get("notes"),
        "description":              media_node.get("description"),
        "transcription":            media_node.get("transcription"),
        "place_name":               media_node.get("place_name"),
        "physical_status":          media_node.get("physical_status"),
        "physical_condition":       media_node.get("physical_condition"),
        "page_number":              media_node.get("page_number"),
        "audio_url":                audio_url,
        "audio_description":        media_node.get("audio_description"),
        "subtitle_url":             subtitle_url,
    }
    # Drop empty so the frontend can check `if (detail.heritage)` cleanly.
    if not any(v not in (None, "", []) for v in heritage.values()):
        heritage = None

    # Face extractor uses cv2.imread which (since OpenCV 4.7) applies EXIF
    # orientation automatically — so bboxes in the .faces.json sidecar are
    # already in DISPLAY coordinates. The /media/medium/ endpoint also serves
    # display orientation (via PIL ImageOps.exif_transpose). All we need to do
    # is make sure the media.width/height we report matches that display
    # orientation. mpp's dimension fields are unreliable for this — use PIL
    # directly.
    display_w, display_h = 0, 0
    try:
        from PIL import Image, ImageOps
        with Image.open(full_path) as _im:
            _im = ImageOps.exif_transpose(_im)
            display_w, display_h = _im.size
    except Exception:
        pass

    # Read faces sidecar — face count + bbox lookup by face_index
    unidentified = []
    # Faces dismissed in triage. Kept OUT of `unidentified` so a stranger
    # stays dismissed, but handed back separately so they can be recovered.
    #
    # A skip is written for every face the person did not tick, which on a
    # person-specific sweep means "not David" rather than "nobody". In a
    # family archive most photographs of one relative contain another, so
    # that quietly buried real people: 2018-11-22_16-08-42_001.jpg had
    # Henry's face dismissed while David was being confirmed, and Henry
    # could then never be named from his own photograph.
    dismissed = []
    faces_sidecar = Path(str(full_path) + ".faces.json")
    if faces_sidecar.exists():
        try:
            fd = json.loads(faces_sidecar.read_text())
            face_count = fd.get("num_faces")
            bbox_by_index = {f["face_index"]: f.get("bbox") for f in fd.get("faces", [])}
            for p in people:
                p["bbox"] = bbox_by_index.get(p.get("face_index"))
                # Only hand back a crop URL if the crop is actually on disk.
                # ~0.4% of APPEARS_IN edges carry a crop_path whose file has
                # since gone, and an assigned face used to get a URL regardless
                # — 404ing in the lightbox. Unassigned faces below already
                # checked; this makes the two consistent.
                # Fall back to the sidecar when the edge has no crop path, or
                # has one whose file is gone. Assignment used to guess the
                # location from the archive path, which is wrong for anything
                # mis-dated — the crops are filed by DATE — so those edges
                # carry nothing and the face rendered as a broken image.
                cp = p.get("crop_path")
                if not cp or not (settings.photos_root / cp).exists():
                    cp = crop_from_sidecar(fd, p.get("face_index"))
                p["crop_url"] = with_v(f"/api/media/{cp}") if cp else None

            # Faces not yet assigned to anyone. Use the crop_path the worker
            # recorded in the sidecar — it stores crops by the photo's date,
            # which can differ from the file's archive/YYYY/MM path (e.g.
            # archive/0000/ junk-date photos), and that path may have only 3
            # parts. Reconstructing from the file path crashed / mismatched.
            assigned_indexes = {p.get("face_index") for p in people}
            # Faces dismissed during triage. They are STILL RETURNED here,
            # flagged, rather than hidden.
            #
            # A skip is written by the assign endpoints for every face the
            # person did not tick, which on a person-specific sweep means
            # "not David" — not "nobody". In a family archive most photographs
            # of one relative contain another, so that buried real people:
            # 2018-11-22_16-08-42_001.jpg had Henry's face skipped while David
            # was being confirmed, and Henry then could not be named from his
            # own photograph. Worse, the search endpoints never consulted the
            # list at all, so the skip did not even keep that sweep tidy.
            #
            # The skip still does its job in the triage queue and the gallery
            # counts. It has no business hiding a face from the one screen
            # where somebody can put a name to it.
            skipped_indexes = set()
            for i in media_node.get("skipped_faces") or []:
                try:
                    skipped_indexes.add(int(i))
                except (TypeError, ValueError):
                    pass
            root = str(settings.photos_root)
            for face in fd.get("faces", []):
                fi = face.get("face_index")
                if fi in assigned_indexes:
                    continue
                dismissed_here = fi in skipped_indexes
                cp = face.get("crop_path")
                if not cp:
                    continue
                crop_rel = cp.removeprefix(root + "/").removeprefix("/photos/").lstrip("/")
                if (settings.photos_root / crop_rel).exists():
                    entry = {
                        "face_index": fi,
                        "bbox":       face.get("bbox"),
                        "crop_path":  crop_rel,
                        "crop_url":   with_v(f"/api/media/{crop_rel}"),
                        "confidence": face.get("confidence"),
                    }
                    (dismissed if dismissed_here else unidentified).append(entry)

            # Who each unnamed face probably is. The embeddings are already in
            # the sidecar we just read and the brain is already in memory, so
            # this is one matmul — cheap enough to do per view and always
            # current, which a guess written to disk would not be.
            if unidentified:
                try:
                    from app.routers.faces import _load_brain
                    from app.services.face_guess import guess_people
                    wanted = {f["face_index"] for f in unidentified}
                    guesses = guess_people(
                        _load_brain(), path,
                        [f for f in fd.get("faces", []) if f.get("face_index") in wanted],
                    )
                    for f in unidentified:
                        f["suggestion"] = guesses.get(f["face_index"])
                except Exception as e:
                    log.warning(f"face guess failed for {path}: {e}")
        except Exception as e:
            log.warning(f"Failed to parse faces sidecar for {path}: {e}")

    # Read objects sidecar for detected labels
    objects = []
    objects_sidecar = Path(str(full_path) + ".objects.json")
    if objects_sidecar.exists():
        try:
            od = json.loads(objects_sidecar.read_text())
            counts: dict[str, int] = {}
            for det in od.get("detections", []):
                name = det.get("class_name", "")
                counts[name] = counts.get(name, 0) + 1
            objects = [{"label": k, "count": v} for k, v in sorted(counts.items())]
        except Exception:
            pass

    if not sidecar.exists():
        return {
            **base,
            "people": people, "face_count": face_count,
            "unidentified": unidentified, "dismissed": dismissed, "objects": objects,
            "description": media_node.get("description"),
            "heritage": heritage,
        }

    try:
        data    = json.loads(sidecar.read_text())
        results = data.get("results") or []
        meta    = results[0].get("metadata", {}) if results else data.get("metadata", {})

        file_m      = meta.get("file", {})
        media       = meta.get("media", {})
        dims        = media.get("dimensions", {})
        ts          = meta.get("timestamps", {}).get("primary", {})

        # Soft-redate override: when Neo4j flags the timestamp as user-edited,
        # it wins over the sidecar (sidecar is untouched by redate by design).
        if media_node.get("timestamp_source") == "manual":
            ts = {
                "timestamp":  media_node["timestamp"],
                "source":     "manual",
                "confidence": media_node.get("timestamp_confidence", "high"),
                "precision":  media_node.get("timestamp_precision", "day"),
            }
            meta.setdefault("timestamps", {})["primary"] = ts
        # Otherwise the graph node's timestamp_confidence is still authoritative
        # over the sidecar's: it reflects archive/0000 date-conflict downgrades
        # the sidecar (a naive EXIF read) never saw. Without this the lightbox
        # shows "high" for a file the gallery filtered as "low" — the same file
        # contradicting itself. Surface the graph value so they agree.
        elif media_node.get("timestamp_confidence"):
            ts = {
                "timestamp":  media_node.get("timestamp") or ts.get("timestamp"),
                "source":     media_node.get("timestamp_source") or ts.get("source"),
                "confidence": media_node.get("timestamp_confidence"),
            }
            meta.setdefault("timestamps", {})["primary"] = ts
        loc_block   = meta.get("location", {})
        primary_loc = loc_block.get("primary") or {}
        geoloc      = loc_block.get("geolocation") or {}
        landmarks   = loc_block.get("landmarks") or []
        top_landmark = next(
            (l for l in landmarks if l.get("confidence", 0) >= 0.8),
            None
        )
        camera      = meta.get("camera", {})
        expos       = meta.get("settings", {})
        proc        = meta.get("processing", {})

        return {
            **base,
            "description": media_node.get("description"),
            "people":      people,
            "face_count":  face_count,
            "unidentified": unidentified,
            "dismissed": dismissed,
            "objects":     objects,
            "heritage":    heritage,
            "sidecar":     meta,
            "file": {
                "size":     file_m.get("size"),
                "mimeType": file_m.get("mimeType"),
            },
            "media": {
                "type":          media.get("type"),
                "format":        media.get("format"),
                # Report display dimensions (PIL .size after exif_transpose).
                # Bboxes are already in display coords (cv2.imread applies EXIF
                # orientation since OpenCV 4.7), so the frontend normalizes
                # directly against these values.
                "width":         display_w or dims.get("width"),
                "height":        display_h or dims.get("height"),
                "megapixels":    dims.get("megapixels"),
                "orientation":   dims.get("orientation"),
                "dominantColor": media.get("dominantColor"),
                "meanColor":     media.get("meanColor"),
                "salientColor":  media.get("salientColor"),
                # A Live Photo is a different object from a still — it has motion,
                # and the viewer had no way to know.
                "isLivePhoto":   media.get("isLivePhoto"),
                "liveDuration":  (media.get("livePhotoInfo") or {}).get("duration"),
            },
            "timestamp": {
                "value":      ts.get("timestamp"),
                "source":     ts.get("source"),
                "confidence": ts.get("confidence"),
                # The zone the photograph was taken in, not the one the reader
                # happens to be in. A 1998 holiday shown in the reader's current
                # timezone is quietly wrong.
                "timezone":   geoloc.get("timezone"),
            },
            "location": {
                "latitude":             primary_loc.get("latitude"),
                "longitude":            primary_loc.get("longitude"),
                "source":               primary_loc.get("source"),
                "city":                 geoloc.get("city"),
                "state":                geoloc.get("state_code"),
                "county":               geoloc.get("county_name"),
                "city_confidence":      geoloc.get("confidence"),
                "landmark":             top_landmark["landmark"]["name"] if top_landmark else None,
                "landmark_category":    top_landmark["landmark"]["category"] if top_landmark else None,
                "landmark_distance_m":  top_landmark["distance"] if top_landmark else None,
                # Nearly every photograph has several nearby named features. The
                # single nearest is often a stream nobody has heard of while the
                # third is the lake they were actually at.
                "landmarks": [
                    {
                        "name":       (l.get("landmark") or {}).get("name"),
                        "category":   (l.get("landmark") or {}).get("category"),
                        "distance_m": l.get("distance"),
                        "confidence": l.get("confidence"),
                    }
                    for l in landmarks[:8]
                    if (l.get("landmark") or {}).get("name")
                ],
                "altitude_m":  primary_loc.get("altitude"),
                "accuracy":    primary_loc.get("accuracy"),
                "postal_code": geoloc.get("postal_code"),
                "timezone":    geoloc.get("timezone"),
            } if primary_loc.get("latitude") else None,
            "camera": {
                "make":  camera.get("make"),
                "model": camera.get("model"),
                "lens":  camera.get("lens"),
                # The OS build that wrote the file — sometimes the only clue to
                # when a scan was actually digitised.
                "software": camera.get("software"),
            } if camera else None,
            "settings": {
                "iso":          expos.get("iso"),
                "aperture":     expos.get("aperture"),
                "shutterSpeed": expos.get("shutterSpeed"),
                "focalLength":  expos.get("focalLength"),
                "flash":        expos.get("flash"),
                "focalLength35mm": expos.get("focalLength35mm"),
            } if expos else None,
            "processing": {
                "processor":   proc.get("processor"),
                "extractedAt": proc.get("extractedAt"),
                },
                # mpp's own verdict on whether this file is fully described, with
                # the specific gaps named. A per-photograph to-do list — what turns
                # the archive into something you can improve rather than only
                # browse.
                "readiness": {
                    "score":     (meta.get("archiveReadiness") or {}).get("score"),
                    "mediaType": (meta.get("archiveReadiness") or {}).get("mediaType"),
                    "missing":   (meta.get("archiveReadiness") or {}).get("missing") or [],
                    "checks":    (meta.get("archiveReadiness") or {}).get("checks") or {},
                } if meta.get("archiveReadiness") else None,
        }
    except Exception as e:
        log.warning(f"Failed to parse sidecar for {path}: {e}")
        return {
            **base,
            "people": people, "face_count": face_count,
            "unidentified": unidentified, "dismissed": dismissed, "objects": objects,
            "heritage": heritage,
        }
