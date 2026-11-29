import uuid
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from app.db.neo4j import get_session
from app.deps import require
from app.routers.albums import _current_user_id, _owner, _scope
from app.services import person_history
from app.services import changes as history


# ── who may do what (decided with Stephen 2026-11-29) ─────────────────────────
# Circles are people who belong together, "like extra extended family".
# Each circle flag has a scope: 'all' (every circle), 'made' (circles they
# started) or 'member' (circles they're in). Circles from before this record
# no starter: they count as the owner's. A person's own Circles tab comes
# with CAN_VIEW_PEOPLE (app/routers/people.py), not from here.

async def _meta(session, group_id: str, uid: str | None) -> dict | None:
    rec = await (await session.run(
        """
        MATCH (g:Group {id: $gid})
        OPTIONAL MATCH (s:Person)-[:STARTED_GROUP]->(g)
        RETURN g.name AS name, s.id AS started_by,
               EXISTS { MATCH (:Person {id: $uid})-[:MEMBER_OF]->(g) } AS in_it
        """, gid=group_id, uid=uid)).single()
    return dict(rec) if rec else None


def _may(request: Request, flag: str, meta: dict, me: str | None) -> bool:
    if _owner(request):
        return True
    scope = _scope(request, flag)
    if scope == "made":
        return bool(me) and meta["started_by"] == me
    if scope == "member":
        return bool(meta["in_it"])
    return scope == "all"


def _listed_where(scope: str) -> str:
    return {"made": "EXISTS { MATCH (:Person {id: $uid})-[:STARTED_GROUP]->(g) }",
            "member": "EXISTS { MATCH (:Person {id: $uid})-[:MEMBER_OF]->(g) }"}.get(scope, "true")


async def _circle(request: Request, group_id: str, flag: str):
    """(meta, me) for this circle, or 404 / 403."""
    me = await _current_user_id(request)
    async with get_session() as session:
        meta = await _meta(session, group_id, me)
    if not meta:
        raise HTTPException(404, "Circle not found")
    if not _may(request, flag, meta, me):
        raise HTTPException(403, "Not allowed")
    return meta, me
from app.log import logger


def _ctx(request: Request) -> dict:
    return {
        "by": getattr(request.state, "user_email", None),
        "request_id": getattr(request.state, "request_id", None),
    }


router = APIRouter(prefix="/groups", tags=["groups"])

GROUP_TYPES = [
    "sports_team", "fitness", "hobby_club",
    "school_class", "school", "extracurricular",
    "workplace", "professional_org",
    "neighborhood", "religious", "civic",
    "family_friend", "extended_network",
    "camp",
]


class GroupCreate(BaseModel):
    name: str
    type: str
    year: int | None = None
    season: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    location_name: str | None = None
    notes: str | None = None


class MemberAdd(BaseModel):
    person_id: str
    role: str | None = None
    since: str | None = None
    until: str | None = None


@router.get("/types", dependencies=[require("CAN_VIEW_CIRCLES")])
async def list_types():
    return GROUP_TYPES


@router.get("/")
async def list_groups(request: Request, type: str | None = None, q: str | None = None):
    scope = "all" if _owner(request) else _scope(request, "CAN_VIEW_CIRCLES")
    if scope is None:
        raise HTTPException(403, "Not allowed")
    async with get_session() as session:
        filters = [f"WHERE {_listed_where(scope)}"]
        params: dict = {"uid": await _current_user_id(request)}
        if type:
            filters.append("AND g.type = $type")
            params["type"] = type
        if q:
            filters.append("AND toLower(g.name) CONTAINS toLower($q)")
            params["q"] = q
        where = " ".join(filters)
        result = await session.run(
            f"""
            MATCH (g:Group) {where}
            OPTIONAL MATCH (g)<-[:MEMBER_OF]-(p:Person)
            RETURN g, count(p) AS member_count
            ORDER BY g.name
            """,
            **params,
        )
        records = await result.data()
    return [
        {**dict(r["g"]), "member_count": r["member_count"]}
        for r in records
    ]


@router.post("/", status_code=201, dependencies=[require("CAN_CREATE_CIRCLES")])
async def create_group(data: GroupCreate, request: Request):
    if data.type not in GROUP_TYPES:
        raise HTTPException(400, f"Invalid type. Must be one of: {GROUP_TYPES}")
    async with get_session() as session:
        group_id = str(uuid.uuid4())
        result = await session.run(
            """
            CREATE (g:Group {
              id: $id, name: $name, type: $type,
              year: $year, season: $season,
              latitude: $latitude, longitude: $longitude,
              location_name: $location_name, notes: $notes
            })
            RETURN g
            """,
            id=group_id,
            name=data.name,
            type=data.type,
            year=data.year,
            season=data.season,
            latitude=data.latitude,
            longitude=data.longitude,
            location_name=data.location_name,
            notes=data.notes,
        )
        record = await result.single()
        # Who started it — what "circles they started" means.
        me = await _current_user_id(request)
        if me:
            await session.run("MATCH (p:Person {id: $me}), (g:Group {id: $gid}) MERGE (p)-[:STARTED_GROUP]->(g)",
                              me=me, gid=group_id)
    logger.bind(
        event="group.created",
        group_id=group_id,
        name=data.name,
        type=data.type,
        **_ctx(request),
    ).info("group created")
    await history.record(request, "circle", group_id, None, {"action": "create", "name": data.name},
                         thing_type="circle")
    return dict(record["g"])


@router.get("/{group_id}")
async def get_group(group_id: str, request: Request):
    await _circle(request, group_id, "CAN_VIEW_CIRCLES")
    async with get_session() as session:
        result = await session.run(
            """
            MATCH (g:Group {id: $id})
            OPTIONAL MATCH (g)<-[rel:MEMBER_OF]-(p:Person)
            RETURN g,
                   collect({
                     id: p.id, name: p.name, known_as: p.known_as,
                     avatar: p.avatar, role: rel.role,
                     since: rel.since, until: rel.until
                   }) AS members
            """,
            id=group_id,
        )
        record = await result.single()
        if not record:
            raise HTTPException(404, "Circle not found")
    members = [m for m in record["members"] if m.get("id")]
    async with get_session() as session:
        s = await (await session.run("MATCH (p:Person)-[:STARTED_GROUP]->(:Group {id: $id}) RETURN p.id AS id",
                                     id=group_id)).single()
    # Who started it, so the page can tell "circles they started".
    return {**dict(record["g"]), "members": members, "started_by": s["id"] if s else None}


CIRCLE_KEYS = ["name", "type", "year", "season", "latitude", "longitude", "location_name", "notes"]


@router.patch("/{group_id}")
async def update_group(group_id: str, data: GroupCreate, request: Request):
    if data.type not in GROUP_TYPES:
        raise HTTPException(400, f"Invalid type")
    await _circle(request, group_id, "CAN_EDIT_CIRCLES")
    scope = {"kind": "props", "label": "Group", "node": group_id, "keys": CIRCLE_KEYS}
    async with get_session() as session:
        before = await person_history.snapshot(session, scope)
        result = await session.run(
            """
            MATCH (g:Group {id: $id})
            SET g.name = $name, g.type = $type, g.year = $year,
                g.season = $season, g.latitude = $latitude,
                g.longitude = $longitude, g.location_name = $location_name,
                g.notes = $notes
            RETURN g
            """,
            id=group_id,
            name=data.name,
            type=data.type,
            year=data.year,
            season=data.season,
            latitude=data.latitude,
            longitude=data.longitude,
            location_name=data.location_name,
            notes=data.notes,
        )
        record = await result.single()
        if not record:
            raise HTTPException(404, "Circle not found")
        after = await person_history.snapshot(session, scope)
    await person_history.record(request, group_id, "edit", scope, before, after,
                                thing_type="circle", name=data.name)
    logger.bind(
        event="group.updated",
        group_id=group_id,
        name=data.name,
        **_ctx(request),
    ).info("group updated")
    return dict(record["g"])


@router.delete("/{group_id}", status_code=204)
async def delete_group(group_id: str, request: Request):
    """Undoable (Stephen's call): the circle, everyone in it and who started it
    are kept in the history, so Undo rebuilds it whole. Circles will feed
    who-sees-what, so a deletion shouldn't be a one-way door."""
    meta, _ = await _circle(request, group_id, "CAN_DELETE_CIRCLES")
    scope = {"kind": "circle_whole", "circle": group_id}
    async with get_session() as session:
        before = await person_history.snapshot(session, scope)
        await session.run(
            "MATCH (g:Group {id: $id}) DETACH DELETE g",
            id=group_id,
        )
        after = await person_history.snapshot(session, scope)
    await person_history.record(request, group_id, "delete", scope, before, after,
                                thing_type="circle", name=meta["name"])
    logger.bind(event="group.deleted", group_id=group_id, **_ctx(request)).info("group deleted")


@router.post("/{group_id}/members", status_code=204)
async def add_member(group_id: str, body: MemberAdd, request: Request):
    meta, _ = await _circle(request, group_id, "CAN_EDIT_CIRCLE_MEMBERS")
    scope = {"kind": "circle_members", "circle": group_id, "people": [body.person_id]}
    async with get_session() as session:
        before = await person_history.snapshot(session, scope)
        check = await session.run(
            "MATCH (g:Group {id: $gid}), (p:Person {id: $pid}) RETURN count(*) AS n",
            gid=group_id, pid=body.person_id,
        )
        row = await check.single()
        if not row or row["n"] == 0:
            raise HTTPException(404, "Circle or person not found")
        await session.run(
            """
            MATCH (g:Group {id: $gid}), (p:Person {id: $pid})
            MERGE (p)-[r:MEMBER_OF]->(g)
            SET r.role = $role, r.since = $since, r.until = $until
            """,
            gid=group_id, pid=body.person_id,
            role=body.role, since=body.since, until=body.until,
        )
        after = await person_history.snapshot(session, scope)
        who = await (await session.run("MATCH (p:Person {id: $id}) RETURN p.name AS n", id=body.person_id)).single()
    await person_history.record(request, group_id, "add_member", scope, before, after, thing_type="circle",
                                name=meta["name"], target_name=who and who["n"])
    logger.bind(
        event="group.member.added",
        group_id=group_id,
        person_id=body.person_id,
        role=body.role,
        **_ctx(request),
    ).info("group member added")


@router.delete("/{group_id}/members/{person_id}", status_code=204)
async def remove_member(group_id: str, person_id: str, request: Request):
    meta, _ = await _circle(request, group_id, "CAN_EDIT_CIRCLE_MEMBERS")
    scope = {"kind": "circle_members", "circle": group_id, "people": [person_id]}
    async with get_session() as session:
        before = await person_history.snapshot(session, scope)
        await session.run(
            """
            MATCH (p:Person {id: $pid})-[r:MEMBER_OF]->(g:Group {id: $gid})
            DELETE r
            """,
            gid=group_id, pid=person_id,
        )
        after = await person_history.snapshot(session, scope)
        who = await (await session.run("MATCH (p:Person {id: $id}) RETURN p.name AS n", id=person_id)).single()
    await person_history.record(request, group_id, "remove_member", scope, before, after, thing_type="circle",
                                name=meta["name"], target_name=who and who["n"])
    logger.bind(
        event="group.member.removed",
        group_id=group_id,
        person_id=person_id,
        **_ctx(request),
    ).info("group member removed")


@router.get("/{group_id}/connection/{other_id}", dependencies=[require("CAN_VIEW_PEOPLE")])
async def find_connection(group_id: str, other_id: str):
    """Shortest path between two people through any relationship."""
    async with get_session() as session:
        result = await session.run(
            """
            MATCH (a:Person {id: $a}), (b:Person {id: $b})
            MATCH path = shortestPath((a)-[*..10]-(b))
            RETURN [node in nodes(path) | {
              labels: labels(node),
              id: node.id,
              name: coalesce(node.name, node.name),
              type: node.type
            }] AS nodes,
            [rel in relationships(path) | type(rel)] AS rels
            LIMIT 1
            """,
            a=group_id, b=other_id,
        )
        record = await result.single()
        if not record:
            return {"connected": False}
    return {"connected": True, "nodes": record["nodes"], "rels": record["rels"]}
