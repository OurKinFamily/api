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
from app.deps import can, is_admin_request, require
from app.routers.albums import _current_user_id, _owner, _scope, _visible_where
from app.routers.groups import _listed_where
from app.routers.heritage import _VISIBLE, _me_pid

router = APIRouter(prefix="/lookup", tags=["lookup"])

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


US_STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "DC": "Washington, D.C.",
    "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
    "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan",
    "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey",
    "NM": "New Mexico", "NY": "New York", "NC": "North Carolina", "ND": "North Dakota",
    "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania", "PR": "Puerto Rico",
    "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee",
    "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}


def _photos(n: int) -> str:
    return f"{n:,} photo{'' if n == 1 else 's'}"


def match_places(rows: list, rx: re.Pattern, ql: str) -> list:
    """Towns and whole states that match, from [{city, state, photos}].

    A state matches on its name or its two letters ("tex", "tx"), so typing a
    state finds it as well as its towns. Biggest first among equals, so the
    state — holding all its towns — leads them."""
    found, states = [], {}
    for r in rows:
        if r["state"]:
            states[r["state"]] = states.get(r["state"], 0) + r["photos"]
        name = r["city"] + (f", {r['state']}" if r["state"] else "")
        if rx.search(name.lower()):
            found.append({"title": name, "city": r["city"], "state": r["state"], "photos": r["photos"]})
    for st, n in states.items():
        name = US_STATES.get(st, st)
        if rx.search(name.lower()) or st.lower() == ql:
            found.append({"title": name, "city": None, "state": st, "photos": n, "is_state": True})
    found.sort(key=lambda t: (not t["title"].lower().startswith(ql), -t["photos"], t["title"]))
    return found


async def _places(session, request, p: dict, per: int, rx_py: re.Pattern) -> dict:
    """Towns photographs were taken in (the reverse-geocoded location_city /
    location_state), and the states they add up to. A pick opens the gallery
    narrowed to it. Fewer than 500 town rows, so they are matched here."""
    pc, pp = photo_where(request, "m")
    rows = await (await session.run(
        f"""
        MATCH (m:Media) WHERE m.location_city IS NOT NULL {"AND " + pc if pc else ""}
        RETURN m.location_city AS city, m.location_state AS state, count(m) AS photos
        """, **pp)).data()
    hits = match_places(rows, rx_py, p["ql"])
    items = [{"id": f"{h['city'] or ''}|{h['state'] or ''}", "title": h["title"],
              "city": h["city"], "state": h["state"],
              "subtitle": ("State · " if h.get("is_state") else "") + _photos(h["photos"])}
             for h in hits[:per]]
    return {"key": "places", "total": len(hits), "items": items}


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
        MATCH (g:Group)
        WHERE (toLower(g.name) =~ $rx OR toLower(coalesce(g.location_name, '')) =~ $rx)
          AND {_listed_where(scope)}
        // Found by its town ("plaistow" → Timberlane Regional) as well as its
        // name; ones whose name matches come first.
        WITH g ORDER BY CASE WHEN toLower(g.name) =~ $rx THEN 0 ELSE 1 END,
                        {_first_rank("g.name")}, g.name
        WITH collect({{id: g.id, title: g.name, type: g.type, at: g.location_name}}) AS hits
        RETURN size(hits) AS total, hits[0..$per] AS rows
        """, **p, per=per, uid=await _current_user_id(request))).single()
    items = []
    for r in rec["rows"]:
        kind = (r["type"] or "").replace("_", " ").capitalize() or None
        items.append({"id": r["id"], "title": r["title"],
                      "subtitle": " · ".join(b for b in (kind, r["at"]) if b) or None})
    return {"key": "groups", "total": rec["total"], "items": items}


# ── A few photographs beside each row ─────────────────────────────────────────
# Only for the rows shown (a handful), each from a bounded pool so a person in
# 10,000 photographs costs no more than one in forty: the first POOL found,
# shuffled, four kept. Random enough to feel alive; cheap enough to ask per keystroke.

SAMPLES = 4
POOL = 300

# Per kind: how to reach a row's photographs from `row` (bound by UNWIND).
_SAMPLE_FROM = {
    "people": "MATCH (:Person {id: row.id})-[:APPEARS_IN]->(m:Photo)",
    "albums": "MATCH (:Album {id: row.id})-[:CONTAINS]->(m:Photo)",
    "groups": "MATCH (:Group {id: row.id})<-[:MEMBER_OF]-(:Person)-[:APPEARS_IN]->(m:Photo)",
    "places": "MATCH (m:Photo) WHERE (row.city IS NULL OR m.location_city = row.city) "
              "AND CASE WHEN row.state IS NULL THEN m.location_state IS NULL "
              "ELSE m.location_state = row.state END WITH m",
    # Scrapbook pages, not photographs: no photo scope, but no clips either.
    "scrapbooks": "MATCH (:Collection {id: row.id})<-[:PART_OF*0..]-(:Collection)-[:CONTAINS]->(m:Media) "
                  "WHERE NOT m:Video AND NOT m:Audio WITH m",
}


async def add_samples(session, request, group: dict) -> None:
    """Give each item in `group` up to SAMPLES photo paths, as `samples`."""
    key, items = group["key"], group["items"]
    if not items or key not in _SAMPLE_FROM:
        return
    is_pages = key == "scrapbooks"
    if not is_pages and not can(request, "CAN_VIEW_PHOTOS"):
        return
    cond, params = ("", {}) if is_pages else photo_where(request, "m")
    where = [] if is_pages else ["coalesce(m.hidden, false) = false"]
    if cond:
        where.append(cond)
    # Every head ends in a MATCH or a `WITH m`, so a WHERE can follow either.
    filt = (" WHERE " + " AND ".join(where)) if where else ""
    q = f"""
        UNWIND $rows AS row
        CALL {{
          WITH row
          {_SAMPLE_FROM[key]}{filt}
          WITH m LIMIT {POOL}
          WITH m ORDER BY rand() LIMIT {SAMPLES}
          RETURN collect(m.path) AS paths
        }}
        RETURN row.i AS i, paths
    """
    rows = [{"i": n, "id": it.get("id"), "city": it.get("city"), "state": it.get("state")}
            for n, it in enumerate(items)]
    for r in await (await session.run(q, rows=rows, **params)).data():
        items[r["i"]]["samples"] = r["paths"]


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
        if can(request, "CAN_VIEW_PHOTOS"):   # a town opens the gallery
            groups.append(await _places(s, request, p, per, rx_py))
        if albums_scope:
            groups.append(await _albums(s, request, p, per, albums_scope))
        if can(request, "CAN_VIEW_COLLECTIONS"):
            groups.append(await _scrapbooks(s, request, p, per))
        if circles_scope:
            groups.append(await _groups(s, request, p, per, circles_scope))
        for g in groups:
            await add_samples(s, request, g)
    return {"q": q, "groups": groups}
