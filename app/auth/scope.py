"""Which photos and people exist for someone — the one place that works it out.

Decided with Stephen, 2026-11-29:
  * by default everyone sees **themselves**: the photos they're in, and only
    themselves in the People list;
  * grants add people — `immediate_family` (parents, current spouses,
    children, siblings — anyone sharing a parent); `extended_family`
    (anyone joined by any chain of parent and marriage links); more to come (chosen
    people, circles, people in their photos);
  * `everything` lifts the limit; the owner, and requests from before
    sessions, see everything;
  * restrictions ("never", dates) will cut down after (not yet).

So a scope is a set of PEOPLE, and the photos in scope are the photos any of
them is in. SessionMiddleware works the set out once per request
(`resolve_people`, cached briefly) and leaves it on the user.

    scope_people(request)        → list of person ids, or None (no limit)
    photo_where(request, "p")    → Cypher condition on media variable `p`, or ""
    people_where(request, "p")   → Cypher condition on person variable `p`, or ""
    await can_see(request, path) → for single files (thumbnails etc.)
"""
import time

from fastapi import Request

from app.deps import current_user

NOBODY = "__nobody__"          # an account with no Person sees no one
_TTL = 60.0                    # seconds; a new tag or relative shows within a minute
_PATHS: dict[tuple, tuple[float, set[str]]] = {}
_FAMILY: dict[str, tuple[float, list[str]]] = {}
_EXTENDED: dict[str, tuple[float, list[str]]] = {}


def limited(user: dict | None) -> bool:
    return bool(user) and not user.get("is_owner") and "everything" not in (user.get("grants") or ())


def scope_people(request: Request) -> list[str] | None:
    """The people whose photos (and selves) they may see; None = no limit."""
    user = current_user(request)
    if not limited(user):
        return None
    return user.get("scope_people") or [user.get("person_id") or NOBODY]


def photo_where(request: Request, var: str) -> tuple[str, dict]:
    ids = scope_people(request)
    if ids is None:
        return "", {}
    return (f"EXISTS {{ MATCH (scope_x:Person)-[:APPEARS_IN]->({var}) WHERE scope_x.id IN $scope_ids }}",
            {"scope_ids": ids})


def people_where(request: Request, var: str) -> tuple[str, dict]:
    ids = scope_people(request)
    if ids is None:
        return "", {}
    return f"{var}.id IN $scope_ids", {"scope_ids": ids}


async def family_of(person_id: str) -> list[str]:
    """Immediate family: parents, current spouses, children, siblings."""
    hit = _FAMILY.get(person_id)
    if hit and time.monotonic() - hit[0] < _TTL:
        return hit[1]
    from app.db.neo4j import get_session
    async with get_session() as s:
        rows = await (await s.run(
            """
            MATCH (me:Person {id: $id})
            OPTIONAL MATCH (me)<-[:PARENT_OF]-(parent:Person)
            OPTIONAL MATCH (me)-[:PARENT_OF]->(child:Person)
            OPTIONAL MATCH (me)-[m:MARRIED_TO]-(spouse:Person) WHERE NOT coalesce(m.ended, false)
            OPTIONAL MATCH (me)<-[:PARENT_OF]-(:Person)-[:PARENT_OF]->(sib:Person) WHERE sib <> me
            RETURN collect(DISTINCT parent.id) + collect(DISTINCT child.id)
                 + collect(DISTINCT spouse.id) + collect(DISTINCT sib.id) AS ids
            """, id=person_id)).data()
    ids = sorted({i for i in (rows[0]["ids"] if rows else []) if i})
    _FAMILY[person_id] = (time.monotonic(), ids)
    return ids


async def extended_of(person_id: str) -> list[str]:
    """Extended family (Stephen, 2026-11-29): anyone joined to them by any
    chain of parent and marriage links — the whole connected family tree.
    Friends, colleagues and circle-only people aren't in it (those links
    aren't followed); they only turn up in photos with someone who is."""
    hit = _EXTENDED.get(person_id)
    if hit and time.monotonic() - hit[0] < _TTL:
        return hit[1]
    from app.db.neo4j import get_session
    async with get_session() as s:
        rows = await (await s.run(
            "MATCH (:Person {id: $id})-[:PARENT_OF|MARRIED_TO*1..]-(r:Person) RETURN collect(DISTINCT r.id) AS ids",
            id=person_id)).data()
    ids = sorted({i for i in (rows[0]["ids"] if rows else []) if i})
    _EXTENDED[person_id] = (time.monotonic(), ids)
    return ids


async def resolve_people(user: dict) -> list[str] | None:
    """Work out a signed-in user's scope people (SessionMiddleware calls this)."""
    if not limited(user):
        return None
    me = user.get("person_id")
    if not me:
        return [NOBODY]
    ids = [me]
    grants = user.get("grants") or ()
    if "immediate_family" in grants:
        ids += await family_of(me)
    if "extended_family" in grants:
        ids += await extended_of(me)
    return sorted(set(ids))


def _archive_path(path: str) -> str:
    """Thumbnail and medium URLs drop 'archive/'; kept originals sit under
    'originals/'. Both name the same photo as archive/<rest>."""
    if path.startswith("archive/"):
        return path
    if path.startswith("originals/"):
        return "archive/" + path.removeprefix("originals/")
    return "archive/" + path


async def visible_paths(ids: list[str]) -> set[str]:
    key = tuple(sorted(ids))
    hit = _PATHS.get(key)
    if hit and time.monotonic() - hit[0] < _TTL:
        return hit[1]
    from app.db.neo4j import get_session
    async with get_session() as s:
        rows = await (await s.run(
            "MATCH (x:Person)-[:APPEARS_IN]->(m:Media) WHERE x.id IN $ids RETURN DISTINCT m.path AS p",
            ids=list(key))).data()
    paths = {r["p"] for r in rows if r["p"]}
    _PATHS[key] = (time.monotonic(), paths)
    return paths


async def can_see(request: Request, path: str) -> bool:
    ids = scope_people(request)
    if ids is None:
        return True
    if ids == [NOBODY]:
        return False
    return _archive_path(path) in await visible_paths(ids)


def can_see_person(request: Request, person_id: str) -> bool:
    ids = scope_people(request)
    return ids is None or person_id in ids


def forget() -> None:
    """Drop cached scopes (after tagging, a new relative), so it shows at once."""
    _PATHS.clear()
    _FAMILY.clear()
    _EXTENDED.clear()
