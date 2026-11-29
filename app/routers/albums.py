"""Albums — user-curated collections of media.

Visibility model:
- `visibility` (Stephen, 2026-11-29) — who sees an album, besides its maker
  and the owner, who always do:
    private  nobody else
    shared   anyone who appears in at least one of its photos (any tag)
    public   anyone allowed to see albums
  Albums from before this carry only `is_private`: private → 'private',
  otherwise 'public' (VIS below). `is_private` is kept in step for anything
  that still reads it.

Albums are created by the logged-in user (resolved from Cloudflare Access
header). Other family members can still ADD media to a shared album they
didn't create — same shared-archive feel as Groups / Connections.
"""
import uuid
from enum import Enum
from fastapi import APIRouter, HTTPException, Request, Query
from typing import Literal

from pydantic import BaseModel
from app.config import with_v
from app.db.neo4j import get_session
from app.log import logger
from app.deps import can, current_email, current_user, is_admin_request, is_owner_request, require
from app.services import person_history
from app.auth.scope import mark_linkable, photo_where


# ── who may do what (decided with Stephen 2026-11-29) ─────────────────────────
# Private = its maker and the owner. Each album flag has a scope: "made"
# (their own albums only) or "all" (any album they can see). The owner, and
# before sessions the owner's email, may do anything.

# An album's visibility, reading old albums (only is_private) the agreed way.
VIS = "coalesce(a.visibility, CASE WHEN coalesce(a.is_private, false) THEN 'private' ELSE 'public' END)"


def _owner(request: Request) -> bool:
    return is_owner_request(request) or (current_user(request) is None and is_admin_request(request))


def _scope(request: Request, flag: str) -> str | None:
    """'all', 'made', or None (not allowed). Before sessions: 'all', as it was."""
    user = current_user(request)
    if user is None:
        return "all"
    ents = user.get("entitlements") or {}
    return (ents.get(flag) or "all") if flag in ents else None


async def _meta(session, album_id: str, uid: str | None = None) -> dict | None:
    rec = await (await session.run(
        f"""
        MATCH (a:Album {{id: $aid}})
        OPTIONAL MATCH (c:Person)-[:CREATED_ALBUM]->(a)
        RETURN {VIS} AS visibility, c.id AS maker, a.name AS name,
               EXISTS {{ MATCH (:Person {{id: $uid}})-[:APPEARS_IN]->(:Media)<-[:CONTAINS]-(a) }} AS in_it
        """, aid=album_id, uid=uid)).single()
    if not rec:
        return None
    meta = dict(rec)
    meta["private"] = meta["visibility"] == "private"
    return meta


def _seen(meta: dict, mine: bool) -> bool:
    """Whether this album is one its asker can see at all."""
    v = meta["visibility"]
    return mine or v == "public" or (v == "shared" and bool(meta.get("in_it")))


def _may(request: Request, flag: str, meta: dict, me: str | None) -> bool:
    if _owner(request):
        return True
    scope = _scope(request, flag)
    mine = bool(me) and meta["maker"] == me
    if scope == "made":
        return mine
    return scope == "all" and _seen(meta, mine)


def _visible_where(request: Request, scope: str) -> str:
    """Cypher condition on `a` for which albums this asker sees."""
    if _owner(request):
        return "true"
    mine = "EXISTS { MATCH (:Person {id: $uid})-[:CREATED_ALBUM]->(a) }"
    if scope == "made":
        return mine
    in_it = "EXISTS { MATCH (:Person {id: $uid})-[:APPEARS_IN]->(:Media)<-[:CONTAINS]-(a) }"
    return f"({mine} OR {VIS} = 'public' OR ({VIS} = 'shared' AND {in_it}))"


def _ctx(request: Request) -> dict:
    return {
        "by": getattr(request.state, "user_email", None),
        "request_id": getattr(request.state, "request_id", None),
    }

router = APIRouter(prefix="/albums", tags=["albums"])

# Who is asking comes from one place: app.deps.current_email.
_current_email = current_email


async def _current_user_id(request: Request) -> str | None:
    """The asker's Person: a signed-in account names it (users.person_id);
    only a Cloudflare-era visitor is matched by email."""
    user = current_user(request)
    if user and user.get("person_id"):
        return user["person_id"]
    email = _current_email(request)
    if not email: return None
    async with get_session() as session:
        r = await session.run("MATCH (p:Person {email: $email}) RETURN p.id AS id", email=email)
        row = await r.single()
    return row["id"] if row else None


# ── Schemas ──────────────────────────────────────────────────────────────────

# What kind of album this is. A fixed set rather than free text, so the
# gallery can filter reliably and nobody ends up with "Trip", "trips" and
# "Travel" meaning the same thing. Mirrors Collection.type, which has done
# the same job for scanned material since the start.
ALBUM_KINDS = ('manual', 'holiday', 'trip', 'journey', 'birthday', 'big_day',
               'sporting_event')


class AlbumKind(str, Enum):
    manual   = 'manual'      # made by hand — the default
    holiday  = 'holiday'     # Christmas, Thanksgiving, Easter…
    trip     = 'trip'        # somewhere away from home, a few days
    journey  = 'journey'     # a run that moves between places
    birthday = 'birthday'    # one person, one year
    big_day  = 'big_day'     # a lot of photographs in one place on one day
    sporting_event = 'sporting_event'   # a game, meet, match or practice


class AlbumCreate(BaseModel):
    name:        str
    description: str | None = None
    visibility:  Literal["private", "shared", "public"] = "private"   # a draft until shared
    is_private:  bool | None = None      # older callers: True → private, False → public
    kind:        AlbumKind  = AlbumKind.manual


class AlbumUpdate(BaseModel):
    name:        str | None  = None
    description: str | None  = None
    cover_path:  str | None  = None
    is_private:  bool | None = None      # older callers; visibility wins
    visibility:  Literal["private", "shared", "public"] | None = None
    kind:        AlbumKind | None = None


def _vis(body, default: str | None = None) -> str | None:
    """The visibility asked for: `visibility`, or an older caller's is_private."""
    if getattr(body, "visibility", None):
        return body.visibility
    if body.is_private is None:
        return default
    return "private" if body.is_private else "public"


class AlbumAddMedia(BaseModel):
    paths: list[str]


# ── Endpoints ────────────────────────────────────────────────────────────────

@router.get("/")
async def list_albums(request: Request, viewer_id: str | None = None):
    """All albums visible to the current user: public + own private.
    `cover_path` falls back to the most-recently-added media when the album
    has no explicit cover set.

    viewer_id: admin-only override for preview-as-person mode.
    """
    from app.deps import is_admin_email
    scope = _scope(request, "CAN_VIEW_ALBUMS")
    if scope is None:
        raise HTTPException(403, "Not allowed")
    if viewer_id and is_admin_email(_current_email(request)):
        uid = viewer_id
    else:
        uid = await _current_user_id(request)
    async with get_session() as session:
        result = await session.run(
            f"""
            MATCH (a:Album)
            WHERE {_visible_where(request, scope)}
            OPTIONAL MATCH (a)-[c:CONTAINS]->(:Media)
            WITH a, count(c) AS item_count
            OPTIONAL MATCH (a)-[c2:CONTAINS]->(latest:Media)
            WITH a, item_count, latest
            ORDER BY c2.added_at DESC
            WITH a, item_count, collect(latest)[0] AS latest_media
            // When the album happened, as opposed to when somebody made it.
            // 245 albums generated in one minute all share a created_at, so
            // ordering by that is arbitrary; what a reader wants is the date
            // of the photographs.
            OPTIONAL MATCH (a)-[:CONTAINS]->(dated:Media)
            WHERE dated.timestamp IS NOT NULL
            WITH a, item_count, latest_media,
                 min(dated.timestamp) AS first_taken,
                 max(dated.timestamp) AS last_taken
            OPTIONAL MATCH (creator:Person)-[:CREATED_ALBUM]->(a)
            RETURN a.id AS id, a.name AS name, a.description AS description,
                   coalesce(a.cover_path, latest_media.path) AS cover_path,
                   a.cover_path IS NOT NULL AS cover_is_explicit,
                   a.is_private AS is_private,
                   coalesce(a.visibility, CASE WHEN coalesce(a.is_private, false) THEN 'private' ELSE 'public' END) AS visibility,
                   a.created_at AS created_at, item_count,
                   coalesce(a.kind, 'manual') AS kind,
                   toString(first_taken) AS first_taken,
                   toString(last_taken) AS last_taken,
                   creator.id AS created_by_id, creator.name AS created_by_name
            // An empty album has no date of its own, so it falls back to when
            // it was made rather than sorting to the bottom forever.
            ORDER BY coalesce(first_taken, a.created_at) DESC
            """,
            uid=uid,
        )
        rows = await result.data()
    return rows


@router.post("/", status_code=201, dependencies=[require("CAN_CREATE_ALBUMS")])
async def create_album(body: AlbumCreate, request: Request):
    uid = await _current_user_id(request)
    if not uid:
        raise HTTPException(401, "Cannot identify the current user")
    aid = str(uuid.uuid4())
    async with get_session() as session:
        await session.run(
            """
            MATCH (creator:Person {id: $uid})
            CREATE (a:Album {
              id:           $aid,
              name:         $name,
              description:  $description,
              is_private:   $is_private,
              visibility:   $visibility,
              created_at:   datetime()
            })
            MERGE (creator)-[:CREATED_ALBUM]->(a)
            """,
            uid=uid, aid=aid,
            name=body.name, description=body.description,
            visibility=_vis(body, "private"), is_private=_vis(body, "private") == "private",
            kind=body.kind.value,
        )
    logger.bind(
        event="album.created",
        album_id=aid,
        name=body.name,
        visibility=_vis(body, "private"),
        **_ctx(request),
    ).info("album created")
    # Recorded for the owner's eye; making an album isn't undone (delete it).
    from app.services import changes as history
    await history.record(request, "album", aid, None, {"action": "create", "name": body.name},
                         thing_type="album")
    return {"id": aid}


@router.get("/{album_id}")
async def get_album(album_id: str, request: Request, limit: int = 500, offset: int = 0, viewer_id: str | None = None):
    from app.deps import is_admin_email
    scope = _scope(request, "CAN_VIEW_ALBUMS")
    if scope is None:
        raise HTTPException(403, "Not allowed")
    if viewer_id and is_admin_email(_current_email(request)):
        uid = viewer_id
    else:
        uid = await _current_user_id(request)
    async with get_session() as session:
        # Album metadata + visibility check (+ implicit cover from latest media)
        meta_res = await session.run(
            f"""
            MATCH (a:Album {{id: $aid}})
            WHERE {_visible_where(request, scope)}
            OPTIONAL MATCH (a)-[c:CONTAINS]->(latest:Media)
            WITH a, latest
            ORDER BY c.added_at DESC
            WITH a, collect(latest)[0] AS latest_media
            OPTIONAL MATCH (creator:Person)-[:CREATED_ALBUM]->(a)
            RETURN a, latest_media.path AS latest_path,
                   creator.id AS created_by_id, creator.name AS created_by_name
            """,
            aid=album_id, uid=uid,
        )
        meta_row = await meta_res.single()
        if not meta_row:
            raise HTTPException(404, "Album not found")
        a = dict(meta_row["a"])
        if not a.get("cover_path") and meta_row["latest_path"]:
            a["cover_path"]        = meta_row["latest_path"]
            a["cover_is_explicit"] = False
        else:
            a["cover_is_explicit"] = a.get("cover_path") is not None

        # Only the album's photos in the viewer's scope (app.auth.scope); an
        # album they can see may hold photos they can't.
        sc, sp = photo_where(request, "m")
        sw = f"WHERE {sc}" if sc else ""
        tot = await session.run(
            f"MATCH (:Album {{id: $aid}})-[:CONTAINS]->(m:Media) {sw} RETURN count(m) AS n",
            aid=album_id, **sp,
        )
        total = (await tot.single())["n"]

        items_res = await session.run(
            f"""
            MATCH (:Album {{id: $aid}})-[c:CONTAINS]->(m:Media) {sw}
            RETURN m.path AS path, m.timestamp AS timestamp,
                   m.width AS width, m.height AS height,
                   m.dominant_color AS dominant_color,
                   // The :Video sublabel, not a `kind` property. This used to
                   // read one, and no Media node has ever had one -- not one of
                   // the 187,037 in the graph -- which is valid Cypher that
                   // yields null on every row. So `is_video` was false for all
                   // 25,896 videos, the app rendered each as an <img> pointing
                   // at a .mov, and that draws nothing and reports nothing. The
                   // sublabel is the schema's source of truth (api/CLAUDE.md);
                   // the legacy `is_video` property agrees with it today, but
                   // the label is what an import is guaranteed to set.
                   m:Video AS is_video,
                   c.added_at AS added_at
            ORDER BY c.added_at DESC
            SKIP $offset LIMIT $limit
            """,
            aid=album_id, offset=offset, limit=limit, **sp,
        )
        rows = await items_res.data()

        # Everyone in the album, across every photograph in it — not only the
        # page being shown. An album of a holiday is largely a question of who
        # was there, and the answer should not change as you scroll.
        people_res = await session.run(
            f"""
            MATCH (:Album {{id: $aid}})-[:CONTAINS]->(m:Media)<-[:APPEARS_IN]-(p:Person) {sw}
            WITH p, count(DISTINCT m) AS appearances
            RETURN p.id AS id,
                   coalesce(p.known_as, p.name) AS name,
                   p.name AS full_name,
                   p.avatar AS avatar,
                   appearances
            ORDER BY appearances DESC, name
            """,
            aid=album_id, **sp,
        )
        people = await people_res.data()

    items = [
        {
            "path":           r["path"],
            "timestamp":      r["timestamp"],
            "width":          r["width"],
            "height":         r["height"],
            "dominant_color": r["dominant_color"],
            "is_video":       bool(r["is_video"]),
            "added_at":       r["added_at"],
            "thumbnail_url":  with_v(f"/api/media/thumb/{(r['path'] or '').removeprefix('archive/')}"),
        }
        for r in rows
    ]
    return {
        **a,
        "created_by_id":   meta_row["created_by_id"],
        "created_by_name": meta_row["created_by_name"],
        "people":          mark_linkable(request, people),
        "items":           items,
        "total":           total,
        "offset":          offset,
    }


@router.patch("/{album_id}", status_code=204)
async def update_album(album_id: str, body: AlbumUpdate, request: Request):
    """Rename, describe, cover, kind: CAN_EDIT_ALBUMS (its scope). Sharing or
    making private: the album's maker or the owner — no flag, it's theirs.
    Recorded with an undo."""
    uid = await _current_user_id(request)
    async with get_session() as session:
        meta = await _meta(session, album_id, uid)
    if not meta:
        raise HTTPException(404, "Album not found")
    edits = [k for k in ("name", "description", "cover_path", "kind") if getattr(body, k) is not None]
    if edits and not _may(request, "CAN_EDIT_ALBUMS", meta, uid):
        raise HTTPException(403, "Not allowed")
    vis = _vis(body)
    if vis is not None and not (_owner(request) or (uid and meta["maker"] == uid)):
        raise HTTPException(403, "Only whoever made an album can change who sees it.")
    sets   = []
    params = {"aid": album_id, "uid": uid}
    if body.name        is not None: sets.append("a.name = $name");               params["name"]        = body.name
    if body.description is not None: sets.append("a.description = $description"); params["description"] = body.description
    if body.cover_path  is not None: sets.append("a.cover_path = $cover_path");   params["cover_path"]  = body.cover_path
    if vis is not None:
        sets += ["a.visibility = $visibility", "a.is_private = $is_private"]
        params.update(visibility=vis, is_private=vis == "private")
    if body.kind        is not None: sets.append("a.kind = $kind");               params["kind"]        = body.kind.value
    if not sets:
        return
    scope = {"kind": "props", "label": "Album", "node": album_id,
             "keys": edits + (["visibility", "is_private"] if vis is not None else [])}
    async with get_session() as session:
        before = await person_history.snapshot(session, scope)
        res = await session.run(
            f"""
            MATCH (a:Album {{id: $aid}})
            SET {', '.join(sets)}
            RETURN a.id
            """,
            **params,
        )
        if not await res.single():
            raise HTTPException(404, "Album not found")
        after = await person_history.snapshot(session, scope)
    await person_history.record(request, album_id, "edit", scope, before, after,
                                thing_type="album", name=body.name or meta["name"])
    logger.bind(
        event="album.updated",
        album_id=album_id,
        fields=list(params.keys() - {"aid", "uid"}),
        **_ctx(request),
    ).info("album updated")


@router.delete("/{album_id}", status_code=204)
async def delete_album(album_id: str, request: Request):
    """CAN_DELETE_ALBUMS (its scope). Permanent, by Stephen's choice — the
    photos are never touched, only the album and its list go."""
    uid = await _current_user_id(request)
    async with get_session() as session:
        meta = await _meta(session, album_id, uid)
        if not meta:
            raise HTTPException(404, "Album not found")
        if not _may(request, "CAN_DELETE_ALBUMS", meta, uid):
            raise HTTPException(403, "Not allowed")
        await session.run("MATCH (a:Album {id: $aid}) DETACH DELETE a", aid=album_id)
    from app.services import changes as history
    await history.record(request, "album", album_id, None, {"action": "delete", "name": meta["name"]},
                         thing_type="album")
    logger.bind(
        event="album.deleted",
        album_id=album_id,
        **_ctx(request),
    ).info("album deleted")


@router.post("/{album_id}/media", status_code=204)
async def add_media(album_id: str, body: AlbumAddMedia, request: Request):
    """Bulk-add media paths to an album. Shared (non-private) albums accept
    adds from any logged-in user. Private albums accept adds only from
    their creator."""
    uid = await _current_user_id(request)
    scope = {"kind": "album_media", "album": album_id, "paths": sorted(set(body.paths))}
    async with get_session() as session:
        meta = await _meta(session, album_id, uid)
        if not meta:
            raise HTTPException(404, "Album not found")
        if not _may(request, "CAN_ADD_TO_ALBUMS", meta, uid):
            raise HTTPException(403, "Not allowed")
        before = await person_history.snapshot(session, scope)
        await session.run(
            """
            MATCH (a:Album {id: $aid})
            UNWIND $paths AS p
            MATCH (m:Media {path: p})
            MERGE (a)-[r:CONTAINS]->(m)
            ON CREATE SET r.added_at = datetime()
            """,
            aid=album_id, paths=body.paths,
        )
        after = await person_history.snapshot(session, scope)
    await person_history.record(request, album_id, "add_photos", scope, before, after,
                                thing_type="album", name=meta["name"], count=len(scope["paths"]))
    bulk_id = uuid.uuid4().hex[:12]
    logger.bind(
        event="album.media.bulk_added",
        album_id=album_id,
        count=len(body.paths),
        bulk_id=bulk_id,
        **_ctx(request),
    ).info("album media bulk-added")
    for p in body.paths:
        logger.bind(
            event="album.media.added",
            album_id=album_id,
            path=p,
            bulk_id=bulk_id,
            **_ctx(request),
        ).info("album media added")


@router.delete("/{album_id}/media", status_code=204)
async def remove_media(album_id: str, request: Request, path: str = Query(...)):
    uid = await _current_user_id(request)
    scope = {"kind": "album_media", "album": album_id, "paths": [path]}
    async with get_session() as session:
        meta = await _meta(session, album_id, uid)
        if not meta:
            raise HTTPException(404, "Album not found")
        if not _may(request, "CAN_ADD_TO_ALBUMS", meta, uid):
            raise HTTPException(403, "Not allowed")
        before = await person_history.snapshot(session, scope)
        await session.run(
            """
            MATCH (:Album {id: $aid})-[r:CONTAINS]->(:Media {path: $path})
            DELETE r
            """,
            aid=album_id, path=path,
        )
        after = await person_history.snapshot(session, scope)
    await person_history.record(request, album_id, "remove_photos", scope, before, after,
                                thing_type="album", name=meta["name"], count=1)
    logger.bind(
        event="album.media.removed",
        album_id=album_id,
        path=path,
        **_ctx(request),
    ).info("album media removed")
