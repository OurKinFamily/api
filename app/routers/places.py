from fastapi import APIRouter, Query, Request

from app.deps import can, coarse, require
from app.auth.scope import people_for
from app.db.neo4j import get_session

router = APIRouter(prefix="/places", tags=["places"])


@router.get("/points", dependencies=[require("CAN_VIEW_MAP")])
async def get_points(request: Request,
                     family: str = Query(default="all",
                                         pattern="^(all|immediate|extended|marriage1|marriage)$")):
    """Return all photos with GPS as compact [lat, lng, path] tuples — within
    their scope, and narrowed by the page's family chip."""
    async with get_session() as session:
        result = await session.run(
            """
            MATCH (p:Media)
            WHERE p.latitude IS NOT NULL AND p.longitude IS NOT NULL
              AND ($scope_ids IS NULL OR EXISTS { MATCH (x:Person)-[:APPEARS_IN]->(p) WHERE x.id IN $scope_ids })
            RETURN p.latitude AS lat, p.longitude AS lng, p.path AS path
            """, scope_ids=await people_for(request, family)
        )
        records = await result.data()

    if can(request, "CAN_VIEW_EXACT_LOCATIONS"):
        points = [[r["lat"], r["lng"], r["path"]] for r in records]
    else:   # the right town, not the right house
        points = [[coarse(r["lat"]), coarse(r["lng"]), r["path"]] for r in records]
    return {"points": points}


@router.get("/named/{place_id}", dependencies=[require("CAN_VIEW_PHOTOS")])
async def named_place(place_id: str):
    """A named place's name, for the gallery's chip. Not its coordinates: a
    place is often a home, and the chip only needs to say which."""
    from fastapi import HTTPException
    async with get_session() as session:
        rec = await (await session.run(
            "MATCH (pl:Place {id: $id}) RETURN pl.id AS id, pl.name AS name", id=place_id)).single()
    if not rec:
        raise HTTPException(404, "Place not found")
    return dict(rec)
