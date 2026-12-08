"""Places: named spots, and which photographs are AT them.

A place (:Place) is a name, the other names it goes by (`aliases` — shortcut
slugs and hand-typed tags), a point and a radius. A photograph is AT a place
when its place_name is one of those names (however spelled: see spot_key) or
it was taken within the radius. The edges are kept here rather than measured
on every search, so the header search and the gallery read (m)-[:AT]->(p).

Two moments change them: a place is made or moved (link_place), and a photo's
location is set or put back (relink_photo).
"""

# Within this many metres of a place counts as at it, unless the place says.
DEFAULT_RADIUS_M = 50


def spot_key(name: str) -> str:
    """One name however it was spelled: "sandown-nh-house", "Didi's House"
    → "sandown nh house", "didis house"."""
    n = name.lower().replace("'", "").replace(",", "").replace("-", " ").replace("_", " ")
    return " ".join(n.split())


_NEAR = ("m.latitude IS NOT NULL AND "
         "point.distance(point({latitude: m.latitude, longitude: m.longitude}), "
         "point({latitude: pl.latitude, longitude: pl.longitude})) <= coalesce(pl.radius_m, $radius)")


async def _names_for(session, aliases: list[str]) -> list[str]:
    """Every place_name in the archive that is a spelling of one of ALIASES."""
    keys = {spot_key(a) for a in aliases}
    rows = await (await session.run(
        "MATCH (m:Media) WHERE m.place_name IS NOT NULL RETURN DISTINCT m.place_name AS n")).data()
    return [r["n"] for r in rows if spot_key(r["n"]) in keys]


async def link_place(session, place_id: str) -> int:
    """(Re)draw the AT edges for one place. Returns how many photos are at it."""
    rec = await (await session.run(
        "MATCH (pl:Place {id: $id}) RETURN pl.aliases AS aliases, pl.name AS name", id=place_id)).single()
    if not rec:
        return 0
    names = await _names_for(session, [rec["name"], *(rec["aliases"] or [])])
    await session.run("MATCH (:Place {id: $id})<-[r:AT]-() DELETE r", id=place_id)
    # A box first (cheap on the indexed-free scan), the exact distance after.
    out = await (await session.run(
        f"""
        MATCH (pl:Place {{id: $id}})
        WITH pl, coalesce(pl.radius_m, $radius) / 111000.0 AS d
        MATCH (m:Media)
        WHERE m.place_name IN $names
           OR (m.latitude > pl.latitude - d AND m.latitude < pl.latitude + d
               AND m.longitude > pl.longitude - 2 * d AND m.longitude < pl.longitude + 2 * d
               AND {_NEAR})
        MERGE (m)-[:AT]->(pl)
        RETURN count(m) AS n
        """, id=place_id, names=names, radius=DEFAULT_RADIUS_M)).single()
    return out["n"] if out else 0


async def relink_photo(session, path: str) -> None:
    """Redraw one photograph's AT edges after its location or name changed."""
    await session.run("MATCH (:Media {path: $path})-[r:AT]->(:Place) DELETE r", path=path)
    await session.run(
        f"""
        MATCH (m:Media {{path: $path}})
        MATCH (pl:Place)
        WHERE (m.place_name IS NOT NULL AND
               any(a IN [pl.name] + coalesce(pl.aliases, []) WHERE
                   replace(replace(replace(replace(toLower(trim(a)), "'", ''), ',', ''), '-', ' '), '_', ' ')
                   = replace(replace(replace(replace(toLower(trim(m.place_name)), "'", ''), ',', ''), '-', ' '), '_', ' ')))
           OR {_NEAR}
        MERGE (m)-[:AT]->(pl)
        """, path=path, radius=DEFAULT_RADIUS_M)
