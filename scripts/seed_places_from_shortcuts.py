"""Make :Place nodes from the mmp location shortcuts, then link their photos.

    PYTHONPATH=. ./venv/bin/python scripts/seed_places_from_shortcuts.py            # dry run
    PYTHONPATH=. ./venv/bin/python scripts/seed_places_from_shortcuts.py --execute

Shortcuts sharing a point become one place, every slug an alias ("didis",
"didi-house"). Shortcuts that only name a town ("austin", "boston",
"hampton-center") are left out: a town is already a place in the search, and a
50 m circle round its centre would catch strangers. Hand-typed tags spelled
like an alias join it. Coordinates are read from the config at run time and
never written here — this repo is public.

Idempotent: a place's id comes from its point, so a second run updates rather
than duplicates (aliases and name are rewritten; radius is kept if changed).
"""
import asyncio
import json
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")

from app.db import neo4j as db                                # noqa: E402
from app.routers.lookup import US_STATES, spot_title          # noqa: E402
from app.services.places import DEFAULT_RADIUS_M, link_place, spot_key  # noqa: E402

CONFIG = Path.home() / ".config" / "mmp" / "config.json"
NS = uuid.UUID("6f1c2a52-6a8e-4c1e-9a43-0d6b1c0f7a11")

# Decided with Stephen, 2026-12-08.
NAMES = {
    "didi-house": ("Didi's house", ["Didi's house", "Diane's house", "Haverhill house (Didi's)"]),
    "haverhill-house": ("258 Water St. Haverhill House", ["Haverhill house"]),   # his own childhood home, not Didi's
    "sandown-house": ("156 North Road - Sandown House", ["Sandown house"]),
    "timberlane": ("Timberlane Regional High School", ["Timberlane Regional High School"]),
    "capital-one-hq": ("Capital One HQ", []),
    "mr-mikes": ("Mr Mike's", ["Mr Mikes"]),
}
# Shortcuts this close together are one place under two names.
SAME_PLACE_M = 40
TOWN_WORDS = {"center", "downtown", "centre"}


def is_town(slug: str, towns: set[str]) -> bool:
    """A slug that only names a town: "austin", "austin-tx", "hampton-center"."""
    words = spot_key(slug).split()
    while words and (words[-1] in TOWN_WORDS or words[-1].upper() in US_STATES):
        words = words[:-1]
    return " ".join(words) in towns


def metres(a, b) -> float:
    from math import cos, radians, hypot
    return hypot((a[0] - b[0]) * 111_000, (a[1] - b[1]) * 111_000 * cos(radians(a[0])))


def best_name(own: list[str], spelled: list[str]) -> str:
    """A house is called a house ("Plaistow house" over "44 Newton Road")."""
    houses = [x for x in own if x.endswith("-house")]
    return spot_title(spelled + (houses or own)) if not houses else spot_title(
        [t for t in spelled if t.lower().endswith("house")] or houses)


async def main(execute: bool) -> None:
    raw = json.loads(CONFIG.read_text())["shortcuts"]["locations"]
    groups: dict = {}
    for slug, coords in raw.items():
        try:
            lat, lon = (float(x) for x in str(coords).split(","))
        except ValueError:
            continue
        point = (round(lat, 5), round(lon, 5))
        near = next((g for g in groups if metres(g, point) <= SAME_PLACE_M), point)
        groups.setdefault(near, []).append(slug)

    await db.init_driver()
    async with db.get_session() as s:
        towns = {spot_key(r["c"]) for r in await (await s.run(
            "MATCH (m:Media) WHERE m.location_city IS NOT NULL RETURN DISTINCT m.location_city AS c")).data()}
        towns |= {spot_key(n) for n in US_STATES.values()}
        tags = [r["n"] for r in await (await s.run(
            "MATCH (m:Media) WHERE m.place_name IS NOT NULL RETURN DISTINCT m.place_name AS n")).data()]

        plan = []
        for (lat, lon), slugs in sorted(groups.items(), key=lambda g: sorted(g[1])[0]):
            own = [x for x in slugs if not is_town(x, towns)]
            if not own:
                continue
            keys = {spot_key(x) for x in own}
            spelled = [t for t in tags if spot_key(t) in keys]
            name, extra = next((NAMES[x] for x in own if x in NAMES), (None, []))
            name = name or best_name(own, spelled)
            aliases = sorted({*own, *spelled, *extra} - {name})
            plan.append({"id": str(uuid.uuid5(NS, f"{lat},{lon}")), "name": name,
                         "aliases": aliases, "lat": lat, "lon": lon})

        for p in plan:
            print(f"  {p['name']:<40} aka {', '.join(p['aliases'])}")
        print(f"{len(plan)} places from {len(raw)} shortcuts")
        if not execute:
            print("dry run — pass --execute to write")
            return

        for p in plan:
            await s.run(
                """
                MERGE (pl:Place {id: $id})
                ON CREATE SET pl.created_at = datetime(), pl.source = 'shortcut',
                              pl.radius_m = $radius
                SET pl.name = $name, pl.aliases = $aliases,
                    pl.latitude = $lat, pl.longitude = $lon
                """, id=p["id"], name=p["name"], aliases=p["aliases"], lat=p["lat"],
                lon=p["lon"], radius=DEFAULT_RADIUS_M)
            n = await link_place(s, p["id"])
            print(f"  {n:>6}  {p['name']}")


if __name__ == "__main__":
    asyncio.run(main("--execute" in sys.argv))
