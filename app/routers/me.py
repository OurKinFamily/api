"""Current-user-scoped endpoints.

Identity is read from the Cloudflare Access `cf-access-authenticated-user-email`
header (DEV_USER_EMAIL in local dev only — see app.deps.current_email). All endpoints here
operate on the logged-in user's data — favorites, preferences, etc.
"""
from fastapi import APIRouter, HTTPException, Request, Query
from app.config import with_v
from app.db.neo4j import get_session
from app.log import logger
from app.deps import can, current_email, current_user, is_admin_request, require
from app.auth.scope import photo_where

router = APIRouter(prefix="/me", tags=["me"])

# Who is asking comes from one place: app.deps.current_email.
_current_email = current_email


async def _require_user_id(request: Request) -> str:
    # A signed-in account names its Person outright (users.person_id, which
    # every account must have). Matching on email is the Cloudflare-era way and
    # only works for the few people whose address sits on their Person node —
    # an invited account usually isn't one, so every gallery load 404'd here.
    user = current_user(request)
    if user and user.get("person_id"):
        return user["person_id"]
    email = _current_email(request)
    if not email:
        raise HTTPException(401, "Not authenticated")
    async with get_session() as session:
        r = await session.run(
            "MATCH (p:Person {email: $email}) RETURN p.id AS id",
            email=email,
        )
        row = await r.single()
    if not row:
        raise HTTPException(404, f"No Person matches {email}")
    return row["id"]


# ── Favorites ────────────────────────────────────────────────────────────────


@router.get("/favoriters")
async def favoriters(request: Request):
    """Who else has favorites you may browse (issue #138: "Favorited by
    others"): people in your scope with at least one favorite you can see,
    most first. Needs CAN_VIEW_OTHERS_FAVORITES; without it, nobody."""
    from app.auth.scope import people_where, photo_where
    if not can(request, "CAN_VIEW_OTHERS_FAVORITES", legacy=is_admin_request(request)):
        return []
    me_ = (current_user(request) or {}).get("person_id")
    pc, pp = people_where(request, "p")
    mc, mp = photo_where(request, "m")
    where = " AND ".join(x for x in ("($me IS NULL OR p.id <> $me)", pc, mc) if x)
    async with get_session() as session:
        rows = await (await session.run(
            f"""
            MATCH (p:Person)-[:FAVORITED]->(m:Media) WHERE {where}
            RETURN p.id AS id, p.name AS name, p.known_as AS known_as, p.avatar AS avatar, count(m) AS count
            ORDER BY count DESC, name
            """, me=me_, **pp, **mp)).data()
    return rows


@router.get("/favorites/paths")
async def favorites_paths(request: Request, viewer_id: str | None = None) -> list[str]:
    """Lightweight: just the set of favorited Media paths. Used to hydrate UI
    on initial load so the heart icons render in their correct state.

    viewer_id: admin-only override for preview-as-person mode.
    """
    if viewer_id and can(request, "CAN_VIEW_OTHERS_FAVORITES", legacy=is_admin_request(request)):
        user_id = viewer_id
    else:
        user_id = await _require_user_id(request)
    async with get_session() as session:
        r = await session.run(
            """
            MATCH (p:Person {id: $uid})-[:FAVORITED]->(m:Media)
            RETURN m.path AS path
            """,
            uid=user_id,
        )
        rows = await r.data()
    return [row["path"] for row in rows]


@router.get("/favorites")
async def favorites(request: Request, limit: int = 100, offset: int = 0, viewer_id: str | None = None):
    """Full list of favorited media, most-recently-favorited first."""
    if viewer_id and can(request, "CAN_VIEW_OTHERS_FAVORITES", legacy=is_admin_request(request)):
        user_id = viewer_id
    else:
        user_id = await _require_user_id(request)
    async with get_session() as session:
        # Only favorites still in their scope (app.auth.scope).
        sc, sp = photo_where(request, "m")
        sw = f"WHERE {sc}" if sc else ""
        tot_res = await session.run(
            f"MATCH (p:Person {{id: $uid}})-[:FAVORITED]->(m:Media) {sw} RETURN count(*) AS n",
            uid=user_id, **sp,
        )
        total = (await tot_res.single())["n"]

        res = await session.run(
            f"""
            MATCH (p:Person {{id: $uid}})-[r:FAVORITED]->(m:Media) {sw}
            RETURN m.path AS path, m.timestamp AS timestamp,
                   m.width AS width, m.height AS height,
                   m.dominant_color AS dominant_color,
                   // The :Video sublabel, not a `kind` property. This used to
                   // read one, and no Media node has ever had one -- not one of
                   // the 187,037 in the graph -- which is valid Cypher that
                   // yields null on every row. So `is_video` was false for all
                   // 25,896 videos, the app rendered each as an <img> pointing
                   // at a .mov, and that draws nothing and reports nothing. The
                   // sublabel is the schema's source of truth (api/CLAUDE.md);
                   // the legacy `is_video` property agrees with it today, but
                   // the label is what an import is guaranteed to set.
                   m:Video AS is_video,
                   r.at AS favorited_at
            ORDER BY r.at DESC
            SKIP $offset LIMIT $limit
            """,
            uid=user_id, offset=offset, limit=limit, **sp,
        )
        rows = await res.data()
    items = [
        {
            "path":           row["path"],
            "timestamp":      row["timestamp"],
            "width":          row["width"],
            "height":         row["height"],
            "dominant_color": row["dominant_color"],
            "is_video":       bool(row["is_video"]),
            "favorited_at":   row["favorited_at"],
            "thumbnail_url":  with_v(f"/api/media/thumb/{(row['path'] or '').removeprefix('archive/')}"),
        }
        for row in rows
    ]
    return {"items": items, "total": total, "offset": offset}


@router.put("/favorites", status_code=204, dependencies=[require("CAN_FAVORITE")])
async def favorite_add(request: Request, path: str = Query(...)):
    """Favorite a media path. Idempotent — repeated calls just refresh `at`."""
    user_id = await _require_user_id(request)
    async with get_session() as session:
        await session.run(
            """
            MATCH (p:Person {id: $uid})
            MATCH (m:Media   {path: $path})
            MERGE (p)-[r:FAVORITED]->(m)
            SET r.at = datetime()
            """,
            uid=user_id, path=path,
        )
    logger.bind(
        event="favorite.added",
        path=path,
        user_id=user_id,
        by=getattr(request.state, "user_email", None),
        request_id=getattr(request.state, "request_id", None),
    ).info("favorite added")


@router.delete("/favorites", status_code=204, dependencies=[require("CAN_FAVORITE")])
async def favorite_remove(request: Request, path: str = Query(...)):
    user_id = await _require_user_id(request)
    async with get_session() as session:
        await session.run(
            """
            MATCH (p:Person {id: $uid})-[r:FAVORITED]->(m:Media {path: $path})
            DELETE r
            """,
            uid=user_id, path=path,
        )
    logger.bind(
        event="favorite.removed",
        path=path,
        user_id=user_id,
        by=getattr(request.state, "user_email", None),
        request_id=getattr(request.state, "request_id", None),
    ).info("favorite removed")
