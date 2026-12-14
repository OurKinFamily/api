import re
import uuid
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel

from app.db.neo4j import get_session
from app.config import settings, with_v
from app.log import logger
from app.deps import is_admin_request, require
from app.routers.media import AUDIO_EXTS


def _ctx(request: Request) -> dict:
    return {
        "by": getattr(request.state, "user_email", None),
        "request_id": getattr(request.state, "request_id", None),
    }


async def _in_scope(request: Request) -> None:
    """Scrapbooks follow their owner (Stephen, 2026-11-29): one whose owner is
    outside the viewer's scope doesn't exist for them (app.auth.scope)."""
    from app.auth.scope import can_see_person, scope_people
    if scope_people(request) is None:
        return
    pid = request.path_params.get("person_id")
    if pid and not can_see_person(request, pid):
        raise HTTPException(status_code=404, detail="Not found")
    cid = request.path_params.get("collection_id")
    if cid:
        async with get_session() as session:
            rec = await (await session.run(
                """
                MATCH (:Collection {id: $id})-[:PART_OF*0..]->(:Collection)-[:BELONGS_TO]->(p:Person)
                RETURN collect(DISTINCT p.id) AS owners
                """, id=cid)).single()
        owners = rec["owners"] if rec else []
        if not any(can_see_person(request, o) for o in owners):
            raise HTTPException(status_code=404, detail="Collection not found")


router = APIRouter(tags=["heritage"], dependencies=[Depends(_in_scope)])

PHOTOS_ROOT = settings.photos_root


# ── Models ─────────────────────────────────────────────────────────────────────

class CollectionCreate(BaseModel):
    name: str
    type: str
    is_series: bool = False
    base_path: str
    cover_path: Optional[str] = None
    description: Optional[str] = None
    parent_id: Optional[str] = None
    story: Optional[str] = None


class CollectionUpdate(BaseModel):
    name: Optional[str] = None
    type: Optional[str] = None
    is_series: Optional[bool] = None
    cover_path: Optional[str] = None
    description: Optional[str] = None
    # `description` is the one-line card subtitle. `story` is the long-form
    # markdown shown at the top of the collection page -- a narrative about the
    # whole collection, the way `biography` works on a Person.
    story: Optional[str] = None
    private: Optional[bool] = None       # owner-only when true
    parent_id: Optional[str] = None      # nest under another collection; "" un-nests


# ── Helpers ────────────────────────────────────────────────────────────────────

_DIGITS = re.compile(r"(\d+)")


def _natural_key(path: str) -> tuple:
    """Sort key that reads the numbers in a filename as numbers.

    Plain string order puts "page-10" before "page-9", which is wrong for any
    scan batch that was not zero-padded. re.split on a capturing group always
    alternates text, number, text, ..., starting with text, so index parity is
    fixed: even positions are always str and odd always int. That is what makes
    comparing two of these keys safe -- the same index in two keys is always
    the same type, so int-vs-str never happens.
    """
    return tuple(
        int(part) if i % 2 else part.lower()
        for i, part in enumerate(_DIGITS.split(path))
    )


def _item_from_node(d: dict) -> dict:
    path = d["path"]

    is_video = bool(d.get("is_video"))
    # A recording -- an interview, a tape. Read off the file rather than a
    # flag, the way the media router guards it, so the two cannot disagree.
    is_audio = Path(path).suffix.lower() in AUDIO_EXTS

    audio_url = None
    if d.get("audio_file"):
        audio_rel = f"{Path(path).parent}/{d['audio_file']}"
        if (PHOTOS_ROOT / audio_rel).exists():
            audio_url = with_v(f"/api/media/{audio_rel}")

    # videos use their poster jpg as the thumbnail; images use the webp thumb route
    # A recording has no picture of its own; the importer draws it a title
    # card, kept as poster_path exactly like a video's.
    if (is_video or is_audio) and d.get("poster_path"):
        thumb_url = with_v(f"/api/media/{d['poster_path']}")
    else:
        thumb_url = with_v(f"/api/media/thumb/{path}")

    subtitle_url = with_v(f"/api/media/vtt/{path}") if d.get("has_subtitles") else None

    return {
        "path": path,
        "url": with_v(f"/api/media/{path}"),
        "thumb_url": thumb_url,
        "is_video": is_video,
        "is_audio": is_audio,
        "duration": d.get("duration"),
        "subtitle_url": subtitle_url,
        "page_number": d.get("page_number"),
        "transcription": d.get("transcription"),
        "content_date": d.get("content_date"),
        "content_date_precision": d.get("content_date_precision"),
        "content_date_explanation": d.get("content_date_explanation"),
        # "low" when the date is a guess (a re-saved screenshot's filename, say):
        # the page keeps it, the tile leaves it off.
        "content_date_confidence": d.get("content_date_confidence"),
        "context_type": d.get("context_type"),
        "context_subject": d.get("title"),
        # Who sings lead on a recorded track (a cassette song), e.g. "Jimmy".
        # The tile shows it as a chip.
        "vocals": d.get("vocals"),
        "context_notes": d.get("notes"),
        "description": d.get("description"),
        "place_name": d.get("place_name"),
        "physical_status": d.get("physical_status"),
        "physical_condition": d.get("physical_condition"),
        "audio_url": audio_url,
        "audio_description": d.get("audio_description"),
    }


def _collection_record(rec: dict) -> dict:
    c = dict(rec["c"])
    c["created_at"] = str(c.get("created_at", ""))
    c["private"] = bool(c.get("private", False))
    if "item_count" in rec:
        c["item_count"] = rec["item_count"]
    # Sub-collections. A parent may hold children, loose items, or both, so
    # both counts are reported and the UI decides what to show.
    if "child_count" in rec:
        c["child_count"] = rec["child_count"]
    if "descendant_item_count" in rec:
        c["descendant_item_count"] = rec["descendant_item_count"]
    if "earliest" in rec:
        c["earliest"] = rec["earliest"]
    # No cover chosen: its first item stands in, rather than a blank book.
    if not c.get("cover_path") and rec.get("first_path"):
        c["cover_path"] = rec["first_path"]
    return c


# Privacy is inherited: a collection is hidden from family viewers if it OR any
# ancestor is private. Without this a child of a private parent would still be
# reachable by its own URL.
#
# Private = its owner's (Stephen, 2026-11-29, AUTH-NOTES "Private — REVISED"):
# the person a scrapbook belongs to always sees it, nested ones included —
# Cayce's own journals are hers to read. Every query using this passes
# $me_pid (the viewer's person, or a value matching no one).
_VISIBLE = (
    "(NOT EXISTS { MATCH (c)-[:PART_OF*0..]->(a:Collection) "
    "WHERE coalesce(a.private, false) } "
    "OR EXISTS { MATCH (c)-[:PART_OF*0..]->(:Collection)-[:BELONGS_TO]->(:Person {id: $me_pid}) })"
)


def _me_pid(request: Request) -> str:
    from app.deps import current_user
    return (current_user(request) or {}).get("person_id") or "__nobody__"


# ── Every scrapbook ────────────────────────────────────────────────────────────

@router.get("/collections", dependencies=[require("CAN_VIEW_COLLECTIONS")])
async def all_collections(request: Request,
                          family: str = Query(default="all",
                                              pattern="^(all|immediate|extended|marriage1|marriage)$")):
    """Every top-level scrapbook the viewer may see, with its owner — the
    /scrapbook page shelves them by person. Same rules as one person's list:
    private ones only for the owner of the archive, and only owners in scope."""
    from app.auth.scope import scope_people
    priv_filter = "" if is_admin_request(request) else f"AND {_VISIBLE}"
    async with get_session() as session:
        rows = await (await session.run(
            f"""
            MATCH (c:Collection)-[:BELONGS_TO]->(p:Person)
            WHERE NOT (c)-[:PART_OF]->(:Collection)
              AND ($ids IS NULL OR p.id IN $ids)
            {priv_filter}
            OPTIONAL MATCH (c)<-[:PART_OF]-(kid:Collection)
            WITH c, p, count(DISTINCT kid) AS child_count
            OPTIONAL MATCH (c)<-[:PART_OF*0..]-(:Collection)-[:CONTAINS]->(dm:Media)
            RETURN c, child_count, count(DISTINCT dm) AS descendant_item_count,
                   min(dm.content_date) AS earliest, max(dm.content_date) AS latest, min(dm.path) AS first_path,
                   p.id AS person_id, p.name AS person_name, p.known_as AS person_known_as,
                   p.avatar AS person_avatar
            ORDER BY earliest, c.name
            """, ids=scope_people(request), me_pid=_me_pid(request))).data()
    out = []
    for r in rows:
        rec = _collection_record(r)
        rec.update(latest=r["latest"], person_id=r["person_id"], person_name=r["person_name"],
                   person_known_as=r["person_known_as"], person_avatar=r["person_avatar"])
        out.append(rec)
    # The page's family chips (same as the Family page): only owners in that
    # part of the viewer's family.
    from app.auth.scope import narrow_to_family
    keep = await narrow_to_family(request, family, [r["person_id"] for r in out])
    return out if keep is None else [r for r in out if r["person_id"] in keep]


# ── Person collections ─────────────────────────────────────────────────────────

@router.get("/people/{person_id}/collections", dependencies=[require("CAN_VIEW_COLLECTIONS")])
async def get_collections(person_id: str, request: Request):
    # Family viewers don't see collections the owner marked private, nor any
    # collection nested under a private one.
    priv_filter = "" if is_admin_request(request) else f"AND {_VISIBLE}"
    async with get_session() as session:
        # A person's scrapbook shows the TOP-LEVEL collections they OWN. A
        # collection nested under another is reached by opening its parent, not
        # listed beside it. Items they merely appear in are surfaced
        # individually via /people/{id}/items, not as grouped collections.
        result = await session.run(
            f"""
            MATCH (c:Collection)-[:BELONGS_TO]->(p:Person {{id: $id}})
            WHERE NOT (c)-[:PART_OF]->(:Collection)
            {priv_filter}
            OPTIONAL MATCH (c)-[:CONTAINS]->(m:Media)
            WITH c, count(m) AS item_count
            OPTIONAL MATCH (c)<-[:PART_OF]-(kid:Collection)
            WITH c, item_count, count(DISTINCT kid) AS child_count
            OPTIONAL MATCH (c)<-[:PART_OF*0..]-(:Collection)-[:CONTAINS]->(dm:Media)
            RETURN c, item_count, child_count,
                   count(DISTINCT dm) AS descendant_item_count,
                   min(dm.content_date) AS earliest, min(dm.path) AS first_path
            // Chronological, by the earliest thing inside. A scrapbook reads as a
            // life in order, so alphabetical ("1st Grade" before "Holy Angels")
            // is actively wrong. Derived rather than a stored sort key so new
            // collections slot in by themselves. Mixed precision sorts fine:
            // "2023" < "2023-11-02" lexicographically. Undated collections have
            // a null earliest and Cypher sorts nulls last, which is what we want.
            ORDER BY earliest, c.name
            """,
            id=person_id, me_pid=_me_pid(request),
        )
        records = await result.data()
        return [_collection_record(r) for r in records]


@router.get("/people/{person_id}/items", dependencies=[require("CAN_VIEW_COLLECTIONS")])
async def get_person_items(person_id: str):
    """Individual heritage items a person appears in, from collections they do
    NOT own (those are shown grouped). Each is its own scrapbook entry."""
    async with get_session() as session:
        result = await session.run(
            """
            MATCH (p:Person {id: $id})-[:APPEARS_IN]->(m:Media)<-[:CONTAINS]-(c:Collection)
            WHERE NOT (c)-[:BELONGS_TO]->(p)
            RETURN DISTINCT m, head(collect(c.name)) AS collection_name
            ORDER BY m.content_date, m.filename
            """,
            id=person_id,
        )
        rows = await result.data()
    items = []
    for r in rows:
        it = _item_from_node(dict(r["m"]))
        it["collection_name"] = r["collection_name"]
        items.append(it)
    return {"items": items, "total": len(items)}


@router.post("/people/{person_id}/collections", status_code=201, dependencies=[require("CAN_CREATE_COLLECTIONS")])
async def create_collection(person_id: str, body: CollectionCreate, request: Request):
    cid = str(uuid.uuid4())
    async with get_session() as session:
        exists = await session.run("MATCH (p:Person {id: $id}) RETURN p", id=person_id)
        if not await exists.single():
            raise HTTPException(status_code=404, detail="Person not found")
        await session.run(
            """
            CREATE (c:Collection {
                id: $id, name: $name, type: $type, is_series: $is_series,
                base_path: $base_path, cover_path: $cover_path,
                description: $description, story: $story,
                item_count: 0, created_at: datetime()
            })
            WITH c
            MATCH (p:Person {id: $person_id})
            CREATE (c)-[:BELONGS_TO]->(p)
            WITH c
            // Children keep their own BELONGS_TO so ownership queries stay flat;
            // PART_OF only controls where they appear.
            OPTIONAL MATCH (parent:Collection {id: $parent_id})
            FOREACH (_ IN CASE WHEN parent IS NULL THEN [] ELSE [1] END |
                MERGE (c)-[:PART_OF]->(parent))
            """,
            id=cid, person_id=person_id,
            name=body.name, type=body.type, is_series=body.is_series,
            base_path=body.base_path, cover_path=body.cover_path,
            description=body.description, story=body.story,
            parent_id=body.parent_id,
        )
    logger.bind(
        event="collection.created",
        collection_id=cid,
        person_id=person_id,
        name=body.name,
        type=body.type,
        **_ctx(request),
    ).info("collection created")
    return {"id": cid}


# ── Single collection ──────────────────────────────────────────────────────────

@router.get("/collections/{collection_id}", dependencies=[require("CAN_VIEW_COLLECTIONS")])
async def get_collection(collection_id: str, request: Request):
    async with get_session() as session:
        result = await session.run(
            """
            MATCH (c:Collection {id: $id})-[:BELONGS_TO]->(p:Person)
            RETURN c, p.id AS person_id, p.name AS person_name, p.known_as AS person_known_as
            """,
            id=collection_id,
        )
        rec = await result.single()
        if not rec:
            raise HTTPException(status_code=404, detail="Collection not found")
        data = _collection_record({"c": rec["c"]})
        data["person_id"] = rec["person_id"]
        data["person_name"] = rec["person_known_as"] or rec["person_name"]

        # Private collections are invisible to family viewers (404, not 403, so
        # their existence isn't even revealed). Inherited: a child of a private
        # parent is hidden too, or it would leak via its own URL.
        if not is_admin_request(request):
            vis = await session.run(
                f"MATCH (c:Collection {{id: $id}}) RETURN {_VISIBLE} AS visible",
                id=collection_id, me_pid=_me_pid(request),
            )
            vrec = await vis.single()
            if not vrec or not vrec["visible"]:
                raise HTTPException(status_code=404, detail="Collection not found")

        # Ancestors, nearest first — the UI reverses this for a breadcrumb and
        # uses ancestors[0] as the target for its back button.
        anc_result = await session.run(
            """
            MATCH (c:Collection {id: $id})-[:PART_OF*1..]->(a:Collection)
            RETURN a.id AS id, a.name AS name
            """,
            id=collection_id,
        )
        data["ancestors"] = [
            {"id": r["id"], "name": r["name"]} for r in await anc_result.data()
        ]

        # Direct children, each with its own counts so the cards can be
        # labelled without a second round trip.
        kid_filter = "" if is_admin_request(request) else f"WHERE {_VISIBLE}"
        kids_result = await session.run(
            f"""
            MATCH (parent:Collection {{id: $id}})<-[:PART_OF]-(c:Collection)
            {kid_filter}
            OPTIONAL MATCH (c)-[:CONTAINS]->(m:Media)
            WITH c, count(m) AS item_count
            OPTIONAL MATCH (c)<-[:PART_OF]-(kid:Collection)
            WITH c, item_count, count(DISTINCT kid) AS child_count
            OPTIONAL MATCH (c)<-[:PART_OF*0..]-(:Collection)-[:CONTAINS]->(dm:Media)
            RETURN c, item_count, child_count,
                   count(DISTINCT dm) AS descendant_item_count,
                   min(dm.content_date) AS earliest, min(dm.path) AS first_path
            // A hand-set sort_order wins (dates alone can't place a "1960s"
            // band after one dated 1963, or keep "not yet named" last);
            // children without one follow, by date.
            ORDER BY c.sort_order IS NULL, c.sort_order, earliest, c.name
            """,
            id=collection_id, me_pid=_me_pid(request),
        )
        data["children"] = [
            _collection_record(r) for r in await kids_result.data()
        ]
        return data


@router.patch("/collections/{collection_id}", dependencies=[require("CAN_EDIT_COLLECTIONS")])
async def update_collection(collection_id: str, body: CollectionUpdate, request: Request):
    async with get_session() as session:
        result = await session.run(
            "MATCH (c:Collection {id: $id}) RETURN c", id=collection_id
        )
        if not await result.single():
            raise HTTPException(status_code=404, detail="Collection not found")
        sets = []
        params = {"id": collection_id}
        for field in ("name", "type", "is_series", "cover_path", "description",
                      "story", "private"):
            val = getattr(body, field)
            if val is not None:
                sets.append(f"c.{field} = ${field}")
                params[field] = val
        if sets:
            await session.run(
                f"MATCH (c:Collection {{id: $id}}) SET {', '.join(sets)}", **params
            )

        # Re-parent. Empty string un-nests, making the collection top-level.
        if body.parent_id is not None:
            if body.parent_id == "":
                await session.run(
                    "MATCH (c:Collection {id: $id})-[r:PART_OF]->(:Collection) DELETE r",
                    id=collection_id,
                )
            else:
                if body.parent_id == collection_id:
                    raise HTTPException(
                        status_code=400, detail="A collection cannot contain itself"
                    )
                # A cycle would make every ancestor/descendant traversal in this
                # module run forever, so refuse a parent that sits below us.
                cyc = await session.run(
                    """
                    MATCH (p:Collection {id: $parent_id})
                    RETURN EXISTS { MATCH (p)-[:PART_OF*1..]->(c:Collection {id: $id}) }
                           AS would_cycle
                    """,
                    parent_id=body.parent_id, id=collection_id,
                )
                crec = await cyc.single()
                if not crec:
                    raise HTTPException(status_code=404, detail="Parent collection not found")
                if crec["would_cycle"]:
                    raise HTTPException(
                        status_code=400,
                        detail="That would nest a collection inside its own descendant",
                    )
                await session.run(
                    """
                    MATCH (c:Collection {id: $id})
                    OPTIONAL MATCH (c)-[old:PART_OF]->(:Collection)
                    DELETE old
                    WITH c
                    MATCH (p:Collection {id: $parent_id})
                    MERGE (c)-[:PART_OF]->(p)
                    """,
                    id=collection_id, parent_id=body.parent_id,
                )
    logger.bind(
        event="collection.updated",
        collection_id=collection_id,
        fields=list(params.keys() - {"id"}),
        **_ctx(request),
    ).info("collection updated")
    return {"ok": True}


@router.get("/collections/{collection_id}/items", dependencies=[require("CAN_VIEW_COLLECTIONS")])
async def get_collection_items(collection_id: str, request: Request):
    async with get_session() as session:
        result = await session.run(
            f"MATCH (c:Collection {{id: $id}}) "
            f"RETURN c.is_series AS is_series, NOT ({_VISIBLE}) AS hidden",
            id=collection_id, me_pid=_me_pid(request),
        )
        rec = await result.single()
        if not rec:
            raise HTTPException(status_code=404, detail="Collection not found")
        if rec["hidden"] and not is_admin_request(request):
            raise HTTPException(status_code=404, detail="Collection not found")
        is_series = rec["is_series"]

        docs_result = await session.run(
            "MATCH (c:Collection {id: $id})-[:CONTAINS]->(d:Media) RETURN d",
            id=collection_id,
        )
        docs = [dict(r["d"]) for r in await docs_result.data()]

    items = [_item_from_node(d) for d in docs]

    if is_series:
        # A series reads in page order. Pages with no number fall back to their
        # filename, which is the only other ordering signal a scan batch
        # reliably carries -- EXIF is not one: the 125 pages of the Timberlane
        # 2004 yearbook share 78 distinct EXIF:ModifyDate values between them,
        # all written in one 2018 scanning session.
        #
        # The fallback is the whole point of this key. Before it, a series whose
        # sidecars never carried `pageNumber` produced the identical sort key
        # (True, 0) for every single item, and Python's stable sort then left the
        # list in Neo4j's traversal order -- arbitrary, and arbitrary differently
        # from one query plan to the next. That is what shuffled the yearbook.
        #
        # Unnumbered pages still sort after numbered ones. That is deliberate and
        # unchanged: a handful of collections have one or two unnumbered inserts,
        # and guessing where they belong is worse than putting them at the end.
        items.sort(key=lambda x: (
            x["page_number"] is None,
            x["page_number"] or 0,
            _natural_key(x["path"]),
        ))
    else:
        items.sort(key=lambda x: _natural_key(x["path"]))

    return {"items": items, "total": len(items), "is_series": is_series}
