"""Reading the change log, and undoing from it.

GET  /changes?photo=<path>           a photo's history, newest first
GET  /changes?by_user=<user id>      everything one account changed
POST /changes/{id}/undo              put one change back
POST /changes/batch/{batch_id}/undo  put a whole bulk edit back

Seeing history needs CAN_VIEW_HISTORY. Undoing your own change needs
CAN_UNDO_OWN_CHANGES, anyone else's CAN_UNDO_ANY_CHANGE. Before sessions,
all three were the owner's alone (legacy=is_admin_request).

Undo refuses (409) if the value has changed since the change being undone —
it names who changed it and when, so the newer edit can be undone first or a
version restored deliberately. It never overwrites a newer edit silently.
"""
import uuid

from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from app.db.neo4j import get_session
from app.deps import can, current_email, current_user, is_admin_request
from app.log import logger
from app.services import changes as log_

router = APIRouter(prefix="/changes", tags=["changes"])


def _own(request: Request, ch: dict) -> bool:
    user = current_user(request)
    if ch["by_user"]:
        return bool(user and str(user["id"]) == ch["by_user"])
    return bool(ch["by_email"] and ch["by_email"] == current_email(request))


def _may_undo(request: Request, ch: dict) -> bool:
    flag = "CAN_UNDO_OWN_CHANGES" if _own(request, ch) else "CAN_UNDO_ANY_CHANGE"
    return can(request, flag, legacy=is_admin_request(request))


async def _names(rows: list[dict]) -> None:
    """Who made each change, as a name the family would recognise."""
    ids = {r["by_person_id"] for r in rows if r.get("by_person_id")}
    names = {}
    if ids:
        async with get_session() as s:
            names = {r["id"]: r["name"] for r in await (await s.run(
                "MATCH (p:Person) WHERE p.id IN $ids RETURN p.id AS id, p.name AS name",
                ids=list(ids))).data()}
    for r in rows:
        r["by_name"] = names.get(r.get("by_person_id")) or r.get("by_email")


@router.get("")
async def list_changes(request: Request, photo: str | None = None, by_user: str | None = None):
    if not can(request, "CAN_VIEW_HISTORY", legacy=is_admin_request(request)):
        raise HTTPException(403, "Not allowed")
    if bool(photo) == bool(by_user):
        raise HTTPException(400, "Ask about one photo or one person")
    rows = await run_in_threadpool(log_.for_thing if photo else log_.by_user, photo or by_user)
    await _names(rows)
    for r in rows:
        r["can_undo"] = (not r["undone_by"]
                         and (r["field"] in log_.FIELDS or r["field"] == "face"
                              or (r["field"] in ("person", "album", "circle") and (r["after"] or {}).get("scope")))
                         and _may_undo(request, r))
    return {"changes": rows}


async def _undo(request: Request, ch: dict, batch_id: str | None = None) -> dict:
    """Put CH back. Raises 409 if already undone or changed since."""
    if ch["undone_by"]:
        raise HTTPException(409, "That change has already been undone.")
    if ch["field"] in ("face", "person", "album", "circle"):
        if not _may_undo(request, ch):
            raise HTTPException(403, "Not allowed")
        if ch["field"] == "face":
            from app.routers import face_tags
            return await face_tags.undo(ch, request, batch_id)
        from app.services import person_history
        return await person_history.undo(ch, request, batch_id)
    if ch["field"] not in log_.FIELDS:
        if (ch.get("after") or {}).get("action") == "delete":
            raise HTTPException(409, "A deleted photo is brought back from Admin → Trash.")
        raise HTTPException(409, "Picture edits are undone with “Back to original”, which undoes them all.")
    if not _may_undo(request, ch):
        raise HTTPException(403, "Not allowed")
    path, field = ch["thing_id"], ch["field"]
    async with get_session() as s:
        current = await log_.read(s, path, field)
        if current is None:
            raise HTTPException(404, "Photo not found")
        if current != ch["after"]:
            newer = (await run_in_threadpool(log_.for_thing, path, 50))
            newer = next((n for n in newer if n["field"] == field and n["id"] > ch["id"]), None)
            if newer:
                await _names([newer])
            raise HTTPException(409, {
                "message": "This was changed again since, so undoing would overwrite that.",
                "newer": newer and {"id": newer["id"], "by_name": newer["by_name"],
                                    "created_at": newer["created_at"], "after": newer["after"]},
            })
        await log_.apply(s, path, field, ch["before"])
        try:
            new_id = await log_.record(request, field, path, current, ch["before"],
                                       batch_id=batch_id, undoes=ch["id"])
        except Exception:
            await log_.apply(s, path, field, current)
            raise log_.NOT_RECORDED
    logger.bind(event="change.undone", change_id=ch["id"], undo_id=new_id, path=path, field=field,
                by=getattr(request.state, "user_email", None),
                request_id=getattr(request.state, "request_id", None)).info("change undone")
    return {"undone": ch["id"], "change": new_id, "value": ch["before"]}


@router.post("/{change_id}/undo")
async def undo_one(change_id: int, request: Request):
    ch = await run_in_threadpool(log_.one, change_id)
    if not ch:
        raise HTTPException(404, "No such change")
    return await _undo(request, ch)


@router.post("/batch/{batch_id}/undo")
async def undo_batch(batch_id: str, request: Request):
    """Undo every change in a bulk edit that can still be undone safely; report
    the rest (already undone, or changed again since) rather than forcing them."""
    rows = [r for r in await run_in_threadpool(log_.batch, batch_id) if not r["undoes"]]
    if not rows:
        raise HTTPException(404, "No such batch")
    # Permission first, for all of it — never undo half a batch and then refuse.
    if not all(_may_undo(request, ch) for ch in rows if not ch["undone_by"]):
        raise HTTPException(403, "Not allowed")
    undo_batch_id = uuid.uuid4().hex[:12]
    done, skipped = [], []
    for ch in rows:
        try:
            done.append((await _undo(request, ch, undo_batch_id))["undone"])
        except HTTPException as e:
            skipped.append({"id": ch["id"], "path": ch["thing_id"], "reason": e.detail})
    return {"undone": done, "skipped": skipped, "batch": undo_batch_id}
