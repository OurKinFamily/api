"""Copy GPS a sidecar has into graph media that has none.

    PYTHONPATH=. ./venv/bin/python scripts/backfill_sidecar_gps.py            # dry run
    PYTHONPATH=. ./venv/bin/python scripts/backfill_sidecar_gps.py --execute

Found 2026-12-08: 1,098 heritage items (scrapbook pages, drawings, scans)
carried EXIF GPS in their .json sidecar — results[0].metadata.location — that
the import never put on the node. The viewer showed "Haverhill, MA" (it reads
the sidecar) while every filter, the map and the places missed them (they read
the graph).

Only nodes with no latitude are touched; files are not. Each one written gets
location_source = 'sidecar' and location_backfilled = '2026-12-08', so the
pass can be found and undone exactly:

    MATCH (m:Media {location_backfilled: '2026-12-08'})
    REMOVE m.latitude, m.longitude, m.location_city, m.location_state,
           m.location_source, m.location_backfilled

Afterwards re-run seed_places_from_shortcuts.py --execute to link them AT places.
"""
import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")

from app.db import neo4j as db  # noqa: E402

ROOT = Path(os.environ.get("PHOTOS_ROOT", "/photos"))
STAMP = "2026-12-08"


def sidecar_location(path: str):
    sc = ROOT / f"{path}.json"
    try:
        d = json.loads(sc.read_text())
    except (OSError, ValueError):
        return None
    for r in d.get("results", []):
        loc = (r.get("metadata") or {}).get("location") or {}
        p = loc.get("primary") or {}
        lat, lon = p.get("latitude"), p.get("longitude")
        if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
            g = loc.get("geolocation") or {}
            return {"path": path, "lat": float(lat), "lon": float(lon),
                    "city": g.get("city") or None, "state": g.get("state_code") or None}
    return None


async def main(execute: bool) -> None:
    await db.init_driver()
    async with db.get_session() as s:
        paths = [r["p"] for r in await (await s.run(
            "MATCH (m:Media) WHERE m.latitude IS NULL RETURN m.path AS p")).data()]
        rows = [x for x in (sidecar_location(p) for p in paths) if x]
        print(f"{len(paths)} without GPS in the graph; {len(rows)} have it in their sidecar")
        for r in rows[:5]:
            print(f"  {r['path']}  {r['lat']:.5f},{r['lon']:.5f}  {r['city']}, {r['state']}")
        if not execute:
            print("dry run — pass --execute to write")
            return
        done = 0
        for i in range(0, len(rows), 500):
            out = await (await s.run(
                """
                UNWIND $rows AS row
                MATCH (m:Media {path: row.path}) WHERE m.latitude IS NULL
                SET m.latitude = row.lat, m.longitude = row.lon,
                    m.location_city = coalesce(m.location_city, row.city),
                    m.location_state = coalesce(m.location_state, row.state),
                    m.location_source = 'sidecar', m.location_backfilled = $stamp
                RETURN count(m) AS n
                """, rows=rows[i:i + 500], stamp=STAMP)).single()
            done += out["n"]
        print(f"wrote {done}")


if __name__ == "__main__":
    asyncio.run(main("--execute" in sys.argv))
