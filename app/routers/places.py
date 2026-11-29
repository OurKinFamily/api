from fastapi import APIRouter, Request

from app.deps import can, coarse, require
from app.db.neo4j import get_session

router = APIRouter(prefix="/places", tags=["places"])


@router.get("/points", dependencies=[require("CAN_VIEW_MAP")])
async def get_points(request: Request):
    """Return all photos with GPS as compact [lat, lng, path] tuples."""
    async with get_session() as session:
        result = await session.run(
            """
            MATCH (p:Media)
            WHERE p.latitude IS NOT NULL AND p.longitude IS NOT NULL
            RETURN p.latitude AS lat, p.longitude AS lng, p.path AS path
            """
        )
        records = await result.data()

    if can(request, "CAN_VIEW_EXACT_LOCATIONS"):
        points = [[r["lat"], r["lng"], r["path"]] for r in records]
    else:   # the right town, not the right house
        points = [[coarse(r["lat"]), coarse(r["lng"]), r["path"]] for r in records]
    return {"points": points}
