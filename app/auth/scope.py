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
    """Immediate family (Stephen, 2026-11-29): parents, grandparents, current
    spouses, children, grandchildren, siblings — and the current spouses of
    those blood relatives (a son-in-law, a sister's husband), no further."""
    hit = _FAMILY.get(person_id)
    if hit and time.monotonic() - hit[0] < _TTL:
        return hit[1]
    from app.db.neo4j import get_session
    async with get_session() as s:
        rows = await (await s.run(
            """
            MATCH (me:Person {id: $id})
            OPTIONAL MATCH (me)<-[:PARENT_OF*1..2]-(parent:Person)
            OPTIONAL MATCH (me)-[:PARENT_OF*1..2]->(child:Person)
            OPTIONAL MATCH (me)-[m:MARRIED_TO]-(spouse:Person) WHERE NOT coalesce(m.ended, false)
            OPTIONAL MATCH (me)<-[:PARENT_OF]-(:Person)-[:PARENT_OF]->(sib:Person) WHERE sib <> me
            WITH me, collect(DISTINCT parent) + collect(DISTINCT child) + collect(DISTINCT sib) AS blood,
                 collect(DISTINCT spouse.id) AS spouses
            UNWIND (CASE WHEN size(blood) = 0 THEN [null] ELSE blood END) AS b
            OPTIONAL MATCH (b)-[m2:MARRIED_TO]-(inlaw:Person)
              WHERE NOT coalesce(m2.ended, false) AND inlaw <> me
            WITH spouses, collect(DISTINCT b.id) AS blood_ids, collect(DISTINCT inlaw.id) AS inlaws
            RETURN blood_ids + spouses + inlaws AS ids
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


_BLOOD: dict[str, tuple[float, list[str]]] = {}


async def blood_of(person_id: str) -> list[str]:
    """Blood relatives, however far: every ancestor and everyone descended
    from any of them (and from them). No marriages followed."""
    hit = _BLOOD.get(person_id)
    if hit and time.monotonic() - hit[0] < _TTL:
        return hit[1]
    from app.db.neo4j import get_session
    async with get_session() as s:
        rows = await (await s.run(
            """
            MATCH (me:Person {id: $id})<-[:PARENT_OF*0..]-(:Person)-[:PARENT_OF*0..]->(r:Person)
            WHERE r <> me RETURN collect(DISTINCT r.id) AS ids
            """, id=person_id)).data()
    ids = sorted({i for i in (rows[0]["ids"] if rows else []) if i})
    _BLOOD[person_id] = (time.monotonic(), ids)
    return ids


async def _ids(query: str, **params) -> set[str]:
    from app.db.neo4j import get_session
    async with get_session() as s:
        rec = await (await s.run(query, **params)).single()
    return {i for i in (rec["ids"] if rec else []) if i}


async def _blood_of_all(ids: set[str]) -> set[str]:
    return await _ids(
        "MATCH (x:Person) WHERE x.id IN $ids "
        "MATCH (x)<-[:PARENT_OF*0..]-(:Person)-[:PARENT_OF*0..]->(r:Person) RETURN collect(DISTINCT r.id) AS ids",
        ids=list(ids))


async def _spouses_of_all(ids: set[str]) -> set[str]:
    return await _ids(
        "MATCH (x:Person)-[m:MARRIED_TO]-(y:Person) WHERE x.id IN $ids AND NOT coalesce(m.ended, false) "
        "RETURN collect(DISTINCT y.id) AS ids", ids=list(ids))


_TIERS: dict[str, tuple[float, dict]] = {}


async def family_tiers(person_id: str) -> dict[str, set[str]]:
    """The Family page's narrowing chips (Stephen, 2026-11-29), counted in
    marriage steps — their own marriage is free (a spouse's family is theirs):
      immediate  — family_of
      extended   — blood of them and their spouse, plus everyone's spouses
      marriage1  — + the immediate family of each person who married in, then stop
      marriage   — anyone joined by any chain (extended_of; the scope grant)
    Each set includes the person."""
    hit = _TIERS.get(person_id)
    if hit and time.monotonic() - hit[0] < _TTL:
        return hit[1]
    core = await _blood_of_all({person_id} | await _spouses_of_all({person_id}))
    extended = core | await _spouses_of_all(core) | {person_id}
    married_in = extended - core
    one_step = set(extended)
    for pid in married_in:
        one_step |= {pid, *await family_of(pid)}
    tiers = {
        "immediate": {person_id, *await family_of(person_id)},
        "extended": extended,
        "marriage1": one_step,
        "marriage": {person_id, *await extended_of(person_id)},
    }
    _TIERS[person_id] = (time.monotonic(), tiers)
    return tiers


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
    'originals/', and repaired and color versions under 'versions/'. All name the same photo as archive/<rest>."""
    # A video's poster image is part of the video.
    for tail in (".poster.jpg", ".poster.jpeg"):
        path = path.removesuffix(tail)
    if path.startswith("archive/"):
        return path
    if path.startswith("versions/"):      # versions/<which>/archive/…
        return path.split("/", 2)[-1]
    if path.startswith("originals/"):
        return "archive/" + path.removeprefix("originals/")
    return "archive/" + path


async def visible_paths(ids: list[str], me: str | None = None) -> set[str]:
    """Paths of photos any of IDS is in, plus the contents of their (non-
    private) scrapbooks — and of ME's own scrapbooks, private ones included
    (a private scrapbook is still its owner's)."""
    key = (tuple(sorted(ids)), me)
    hit = _PATHS.get(key)
    if hit and time.monotonic() - hit[0] < _TTL:
        return hit[1]
    from app.db.neo4j import get_session
    async with get_session() as s:
        rows = await (await s.run(
            "MATCH (x:Person)-[:APPEARS_IN]->(m:Media) WHERE x.id IN $ids RETURN DISTINCT m.path AS p",
            ids=list(key[0]))).data()
        # A scrapbook's contents follow the scrapbook (Stephen, 2026-11-29):
        # home movies of their family are theirs to watch even when nobody
        # they can see is tagged in them. Not private scrapbooks, or anything
        # inside one.
        rows += await (await s.run(
            """
            MATCH (x:Person)<-[:BELONGS_TO]-(top:Collection)<-[:PART_OF*0..]-(c:Collection)-[:CONTAINS]->(m:Media)
            WHERE x.id IN $ids
              AND NOT EXISTS { MATCH (c)-[:PART_OF*0..]->(a:Collection) WHERE coalesce(a.private, false) }
            RETURN DISTINCT m.path AS p
            """, ids=list(key[0]))).data()
        if me:
            rows += await (await s.run(
                """
                MATCH (:Person {id: $me})<-[:BELONGS_TO]-(:Collection)<-[:PART_OF*0..]-(:Collection)-[:CONTAINS]->(m:Media)
                RETURN DISTINCT m.path AS p
                """, me=me)).data()
    paths = {r["p"] for r in rows if r["p"]}
    _PATHS[key] = (time.monotonic(), paths)
    return paths


async def can_see(request: Request, path: str) -> bool:
    ids = scope_people(request)
    if ids is None:
        return True
    if ids == [NOBODY]:
        return False
    me = (current_user(request) or {}).get("person_id")
    return _archive_path(path) in await visible_paths(ids, me)


def can_see_person(request: Request, person_id: str) -> bool:
    ids = scope_people(request)
    return ids is None or person_id in ids


FAMILY_FILTERS = ("all", "immediate", "extended", "marriage1", "marriage")


async def narrow_to_family(request: Request, family: str, ids: list[str]) -> set[str] | None:
    """For the Family and Scrapbooks pages' chips: of IDS, those in that part
    of the signed-in person's family (family_tiers). None = no narrowing.
    Only ever narrows — scope has already had its say."""
    if family == "all":
        return None
    me = (current_user(request) or {}).get("person_id")
    if not me:
        return set()
    keep = (await family_tiers(me))[family]
    return {i for i in ids if i in keep}


async def people_for(request: Request, family: str = "all") -> list[str] | None:
    """Their scope people, narrowed to a family chip — for queries that ask
    "photos of whom" (the map). None = no limit at all."""
    ids = scope_people(request)
    if family == "all":
        return ids
    me = (current_user(request) or {}).get("person_id")
    if not me:
        return [NOBODY]
    keep = (await family_tiers(me))[family]
    return sorted(keep if ids is None else keep & set(ids)) or [NOBODY]


def mark_linkable(request: Request, rows: list, key: str = "id") -> list:
    """Names on a photo stay for everyone in it (Stephen, 2026-11-29); people
    outside the viewer's scope just aren't links (`linkable: False`)."""
    ids = scope_people(request)
    for r in rows or []:
        if isinstance(r, dict) and r.get(key):
            r["linkable"] = ids is None or r[key] in ids
    return rows


def forget() -> None:
    """Drop cached scopes (after tagging, a new relative), so it shows at once."""
    _PATHS.clear()
    _FAMILY.clear()
    _EXTENDED.clear()
    _BLOOD.clear()
    _TIERS.clear()
