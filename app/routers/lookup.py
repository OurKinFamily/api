"""The header search: one typed fragment, matches sorted by kind.

GET /lookup?q=aust → {"q": "aust", "groups": [{key, total, items}, …]}

Replaced the LLM question search (removed 2026-12-08). This one is plain:
a word that *starts* with what was typed counts, so "war" finds Ward but not
Edward. Each kind follows the same rules as its own page — the people in their
scope, the albums they may see, the scrapbooks that aren't private to someone
else — and a kind they may not open at all is simply left out.
"""
import re

from fastapi import APIRouter, Query, Request

from app.auth.scope import people_where, photo_where, scope_people
from app.db.neo4j import get_session
from app.deps import can, coarse, is_admin_request, require
from app.routers.albums import _current_user_id, _owner, _scope, _visible_where
from app.routers.groups import _listed_where
from app.routers.heritage import _VISIBLE, _me_pid

router = APIRouter(prefix="/lookup", tags=["lookup"])

# Generated albums are named "<Town>, <ST> — <Month Year>" or "<Holiday> —
# <Town>, <ST>"; whichever half looks like a town is a place.
_TOWN = "[^,—]+, [A-Z]{2}"


def word_prefix(q: str) -> str:
    """A Neo4j (Java) regex, run against a lower-cased value: some word in it
    begins with q. \\Q…\\E quotes the fragment, so nothing typed is syntax."""
    frag = q.lower().replace("\\E", "")
    return rf"(?s)(.*[^\p{{L}}\p{{N}}])?\Q{frag}\E.*"


def _first_rank(title_expr: str) -> str:
    # Titles that begin with the fragment come before ones where a later word does.
    return f"CASE WHEN toLower({title_expr}) STARTS WITH $ql THEN 0 ELSE 1 END"


async def _people(session, request, p: dict, per: int, rx_py: re.Pattern) -> dict:
    sc, sp = people_where(request, "p")
    rec = await (await session.run(
        f"""
        MATCH (p:Person)
        WHERE NOT p:Deleted {"AND " + sc if sc else ""}
          AND any(n IN [p.name, p.known_as, p.maiden_name, p.married_name]
                       + coalesce(p.former_names, [])
                  WHERE n IS NOT NULL AND toLower(n) =~ $rx)
        WITH p ORDER BY {_first_rank("p.name")}, p.name
        WITH collect(p {{.id, .name, .known_as, .maiden_name, .married_name,
                        .former_names, .avatar}}) AS hits
        RETURN size(hits) AS total, hits[0..$per] AS rows
        """, **p, per=per, **sp)).single()
    items = []
    for r in rec["rows"]:
        items.append({"id": r["id"], "title": r["name"],
                      "subtitle": _person_note(r, rx_py), "thumb": r["avatar"]})
    return {"key": "people", "total": rec["total"], "items": items}


def _person_note(r: dict, rx: re.Pattern) -> str | None:
    """What to show under a name: the nickname, or — when it was another name
    that matched (a maiden or married name) — that name."""
    name = r["name"] or ""
    known = r.get("known_as")
    if not rx.search(name.lower()):
        if known and rx.search(known.lower()):
            return f"“{known}”"
        others = [r.get("maiden_name"), r.get("married_name"),
                  *(r.get("former_names") or [])]
        for o in others:
            if isinstance(o, str) and rx.search(o.lower()):
                return f"Also {o}"
    if known and known != name.split(" ")[0]:
        return f"“{known}”"
    return None


async def _places(session, request, p: dict, per: int, albums_scope: str | None) -> dict:
    pc, pp = photo_where(request, "m")
    towns = await (await session.run(
        f"""
        MATCH (m:Media) WHERE m.city IS NOT NULL AND NOT m:Deleted {"AND " + pc if pc else ""}
        WITH m, m.city + coalesce(', ' + m.state, '') AS name
        WHERE toLower(name) =~ $rx
        RETURN name, count(m) AS photos, avg(m.latitude) AS lat, avg(m.longitude) AS lng
        """, **p, **pp)).data()
    found = {t["name"]: {**t, "albums": 0} for t in towns}
    if albums_scope:
        rows = await (await session.run(
            f"""
            MATCH (a:Album) WHERE a.name CONTAINS ' — ' AND {_visible_where(request, albums_scope)}
            WITH a, [part IN split(a.name, ' — ') WHERE part =~ $town][0] AS name
            WHERE name IS NOT NULL AND toLower(name) =~ $rx
            OPTIONAL MATCH (a)-[:CONTAINS]->(m:Media) WHERE m.latitude IS NOT NULL
            RETURN name, count(DISTINCT a) AS albums, avg(m.latitude) AS lat, avg(m.longitude) AS lng
            """, **p, town=_TOWN, uid=await _current_user_id(request))).data()
        for r in rows:
            t = found.setdefault(r["name"], {"name": r["name"], "photos": 0, "lat": r["lat"], "lng": r["lng"]})
            t["albums"] = r["albums"]
            if t["lat"] is None:
                t["lat"], t["lng"] = r["lat"], r["lng"]
    ql = p["ql"]
    ordered = sorted(found.values(), key=lambda t: (not t["name"].lower().startswith(ql),
                                                    -(t["photos"] + t["albums"]), t["name"]))
    items = []
    for t in ordered[:per]:
        bits = [f"{t['photos']} photos" if t["photos"] else None,
                f"{t['albums']} albums" if t["albums"] else None]
        items.append({"id": t["name"], "title": t["name"],
                      "subtitle": " · ".join(b for b in bits if b) or None,
                      "lat": coarse(t["lat"]), "lng": coarse(t["lng"])})
    return {"key": "places", "total": len(ordered), "items": items}


async def _albums(session, request, p: dict, per: int, scope: str) -> dict:
    rec = await (await session.run(
        f"""
        MATCH (a:Album) WHERE toLower(a.name) =~ $rx AND {_visible_where(request, scope)}
        OPTIONAL MATCH (a)-[:CONTAINS]->(m:Media)
        WITH a, count(m) AS n, max(m.timestamp) AS last, collect(m.path)[0] AS any_path
        WITH a, n, last, any_path ORDER BY {_first_rank("a.name")}, last DESC
        WITH collect({{id: a.id, title: a.name, n: n,
                      thumb: coalesce(a.cover_path, any_path)}}) AS hits
        RETURN size(hits) AS total, hits[0..$per] AS rows
        """, **p, per=per, uid=await _current_user_id(request))).single()
    items = [{"id": r["id"], "title": r["title"], "subtitle": f"{r['n']} photos",
              "thumb": r["thumb"]} for r in rec["rows"]]
    return {"key": "albums", "total": rec["total"], "items": items}


async def _scrapbooks(session, request, p: dict, per: int) -> dict:
    priv = "" if is_admin_request(request) else f"AND {_VISIBLE}"
    rec = await (await session.run(
        f"""
        MATCH (c:Collection)-[:PART_OF*0..]->(:Collection)-[:BELONGS_TO]->(o:Person)
        WHERE toLower(c.name) =~ $rx AND NOT c:Deleted
          AND ($ids IS NULL OR o.id IN $ids) {priv}
        WITH DISTINCT c, head(collect(o)) AS o
        ORDER BY {_first_rank("c.name")}, c.name
        WITH collect({{id: c.id, title: c.name, owner: o.id,
                      owner_name: o.name, type: c.type,
                      n: c.item_count, thumb: c.cover_path}}) AS hits
        RETURN size(hits) AS total, hits[0..$per] AS rows
        """, **p, per=per, ids=scope_people(request), me_pid=_me_pid(request))).single()
    items = []
    for r in rec["rows"]:
        kind = (r["type"] or "").replace("_", " ").capitalize() or None
        bits = [r["owner_name"], kind, f"{r['n']} pages" if r["n"] else None]
        items.append({"id": r["id"], "owner": r["owner"], "title": r["title"],
                      "subtitle": " · ".join(b for b in bits if b), "thumb": r["thumb"]})
    return {"key": "scrapbooks", "total": rec["total"], "items": items}


async def _groups(session, request, p: dict, per: int, scope: str) -> dict:
    rec = await (await session.run(
        f"""
        MATCH (g:Group) WHERE toLower(g.name) =~ $rx AND {_listed_where(scope)}
        WITH g ORDER BY {_first_rank("g.name")}, g.name
        WITH collect({{id: g.id, title: g.name, type: g.type, at: g.location_name}}) AS hits
        RETURN size(hits) AS total, hits[0..$per] AS rows
        """, **p, per=per, uid=await _current_user_id(request))).single()
    items = []
    for r in rec["rows"]:
        kind = (r["type"] or "").replace("_", " ").capitalize() or None
        items.append({"id": r["id"], "title": r["title"],
                      "subtitle": " · ".join(b for b in (kind, r["at"]) if b) or None})
    return {"key": "groups", "total": rec["total"], "items": items}


@router.get("", dependencies=[require("CAN_SEARCH")])
async def lookup(request: Request, q: str = Query(min_length=1, max_length=80),
                 per: int = Query(default=4, ge=1, le=20)):
    q = q.strip()
    if len(q) < 2:
        return {"q": q, "groups": []}
    p = {"rx": word_prefix(q), "ql": q.lower()}
    rx_py = re.compile(r"(^|[^\w])" + re.escape(q.lower()))
    albums_scope = _scope(request, "CAN_VIEW_ALBUMS")
    circles_scope = "all" if _owner(request) else _scope(request, "CAN_VIEW_CIRCLES")
    groups = []
    async with get_session() as s:
        if can(request, "CAN_VIEW_PEOPLE"):
            groups.append(await _people(s, request, p, per, rx_py))
        if can(request, "CAN_VIEW_MAP"):
            groups.append(await _places(s, request, p, per, albums_scope))
        if albums_scope:
            groups.append(await _albums(s, request, p, per, albums_scope))
        if can(request, "CAN_VIEW_COLLECTIONS"):
            groups.append(await _scrapbooks(s, request, p, per))
        if circles_scope:
            groups.append(await _groups(s, request, p, per, circles_scope))
    return {"q": q, "groups": groups}
