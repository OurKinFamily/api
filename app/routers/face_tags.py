"""Tagging faces from a photo — the part of faces that family can help with.

Decided with Stephen, 2026-11-29. Each action is its own permission, every
one lands in the change log (field 'face') with an undo:

  POST /face-tags/tag        name a face            CAN_TAG_FACES, or — for the
                                                    recognizer's own guess only —
                                                    CAN_CONFIRM_FACE_GUESSES
  POST /face-tags/untag      remove a tag           CAN_UNTAG_OWN_FACES (tags they
                                                    made) / CAN_UNTAG_ANY_FACE
  POST /face-tags/dismiss    "a stranger, don't ask" CAN_DISMISS_FACES
  POST /face-tags/undismiss  bring a face back      CAN_DISMISS_FACES
  POST /face-tags/reject     "not this person"      CAN_REJECT_FACE_GUESSES

The review pages (clusters, Unassigned, Suggestions) stay on app.routers.faces,
owner-only.

Every tag now remembers who made it (r.tagged_by: account id, or the email
before sessions). Tags made before that don't — they count as the owner's,
so "remove tags they made" never reaches them.
"""
import json
import uuid

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from app.config import settings
from app.db.neo4j import get_session
from app.deps import can, current_email, current_user
from app.log import logger
from app.services import changes as history

router = APIRouter(prefix="/face-tags", tags=["face-tags"])


class TagBody(BaseModel):
    photo_path: str
    face_index: int
    person_id: str
    via_guess: bool = False        # "yes" to the recognizer's suggestion


class UntagBody(BaseModel):
    photo_path: str
    face_index: int | None = None  # None: a tag on the whole photo, tied to no face
    person_id: str


class FacesBody(BaseModel):
    photo_path: str
    face_indexes: list[int]


class RejectBody(FacesBody):
    person_id: str


def _me(request: Request) -> str | None:
    user = current_user(request)
    return str(user["id"]) if user else current_email(request)


def _ctx(request: Request) -> dict:
    return {"by": getattr(request.state, "user_email", None),
            "request_id": getattr(request.state, "request_id", None)}


def _forget_caches() -> None:
    from app.auth import scope
    scope.forget()           # who's in which photo changed: scopes follow at once
    from app.routers import faces
    faces._neo4j_assigned = None
    faces._neo4j_skipped = None
    faces._invalidate_brain()


async def _rebuild_brain(person_id: str) -> None:
    try:
        from app.services.brain import rebuild_person_brain
        async with get_session() as session:
            await rebuild_person_brain(person_id, session)
    except Exception as e:   # noqa: BLE001 — the tag stands; the model catches up later
        logger.warning("brain rebuild failed for {}: {}", person_id, e)
    _forget_caches()


async def _name(session, person_id: str) -> str | None:
    rec = await (await session.run("MATCH (p:Person {id: $id}) RETURN p.name AS n", id=person_id)).single()
    return rec["n"] if rec else None


def _guess_for(photo_path: str, face_index: int) -> str | None:
    """The recognizer's current suggestion for this face (a person id)."""
    from app.routers.faces import _load_brain
    from app.services.face_guess import guess_people
    sidecar = settings.photos_root / f"{photo_path}.faces.json"
    try:
        faces = [f for f in json.loads(sidecar.read_text()).get("faces", [])
                 if f.get("face_index") == face_index]
    except (OSError, json.JSONDecodeError):
        return None
    g = guess_people(_load_brain(), photo_path, faces).get(face_index)
    return g["person_id"] if g else None


# ── graph steps, shared by the actions and their undos ───────────────────────
#
# A face index of None is a tag on the whole photo: the person is in it, but no
# face was found (or none was picked). Cypher never matches a null inside
# {face_index: $fi}, so those are asked for by name.

def _this_tag(fi: int | None) -> str:
    return "r.face_index IS NULL" if fi is None else "r.face_index = $fi"


async def _put_tag(session, photo_path: str, fi: int, person_id: str, props: dict | None = None,
                   tagged_by: str | None = None) -> bool:
    from app.routers.faces import canonical_crop_path
    props = dict(props or {})
    props.setdefault("crop_path", canonical_crop_path(photo_path, fi))
    props.setdefault("photo_path", photo_path)
    if tagged_by is not None:
        props["tagged_by"] = tagged_by
    rec = await (await session.run(
        """
        MATCH (p:Person {id: $pid}), (m:Media {path: $path})
        MERGE (p)-[r:APPEARS_IN {face_index: $fi}]->(m)
        SET r += $props
        RETURN 1 AS ok
        """, pid=person_id, path=photo_path, fi=fi, props=props)).single()
    return bool(rec)


async def _put_whole_tag(session, photo_path: str, person_id: str, props: dict | None) -> None:
    # CREATE, not MERGE: MERGE would settle for a tag this person has on a face.
    await session.run(
        """
        MATCH (p:Person {id: $pid}), (m:Media {path: $path})
        CREATE (p)-[r:APPEARS_IN]->(m)
        SET r = $props
        """, pid=person_id, path=photo_path, props=dict(props or {}))


async def _tag_props(session, photo_path: str, fi: int | None, person_id: str) -> dict | None:
    rec = await (await session.run(
        f"""
        MATCH (:Person {{id: $pid}})-[r:APPEARS_IN]->(:Media {{path: $path}})
        WHERE {_this_tag(fi)}
        RETURN properties(r) AS props LIMIT 1
        """, pid=person_id, path=photo_path, fi=fi)).single()
    return dict(rec["props"]) if rec else None


async def _drop_tag(session, photo_path: str, fi: int | None, person_id: str) -> None:
    await session.run(
        f"""
        MATCH (:Person {{id: $pid}})-[r:APPEARS_IN]->(:Media {{path: $path}})
        WHERE {_this_tag(fi)}
        DELETE r
        """, pid=person_id, path=photo_path, fi=fi)


async def _skipped(session, photo_path: str) -> set[int]:
    rec = await (await session.run(
        "MATCH (m:Media {path: $path}) RETURN coalesce(m.skipped_faces, []) AS s", path=photo_path)).single()
    return set(rec["s"]) if rec else set()


# ── the actions ──────────────────────────────────────────────────────────────

@router.post("/tag")
async def tag(body: TagBody, request: Request):
    if not can(request, "CAN_TAG_FACES"):
        # Saying "yes" to the recognizer is allowed on its own — but only to
        # the person it actually suggested for this face, checked here, so the
        # yes button can't be used to name anyone else.
        if not (body.via_guess and can(request, "CAN_CONFIRM_FACE_GUESSES")
                and _guess_for(body.photo_path, body.face_index) == body.person_id):
            raise HTTPException(403, "Not allowed")
    async with get_session() as session:
        if await _tag_props(session, body.photo_path, body.face_index, body.person_id):
            return {"tagged": False, "already": True}
        if not await _put_tag(session, body.photo_path, body.face_index, body.person_id,
                              tagged_by=_me(request)):
            raise HTTPException(404, "Photo or person not found")
        name = await _name(session, body.person_id)
    await _rebuild_brain(body.person_id)
    action = "confirm" if body.via_guess else "tag"
    await history.record(request, "face", body.photo_path, None,
                         {"action": action, "face_index": body.face_index,
                          "person_id": body.person_id, "name": name})
    logger.bind(event="face.assigned", photo_path=body.photo_path, face_index=body.face_index,
                person_id=body.person_id, person_name=name, source=action, **_ctx(request)).info("face tagged")
    return {"tagged": True}


def _may_untag(request: Request, props: dict) -> bool:
    mine = props.get("tagged_by") is not None and props.get("tagged_by") == _me(request)
    return can(request, "CAN_UNTAG_ANY_FACE") or (mine and can(request, "CAN_UNTAG_OWN_FACES"))


@router.post("/untag")
async def untag(body: UntagBody, request: Request):
    async with get_session() as session:
        props = await _tag_props(session, body.photo_path, body.face_index, body.person_id)
        if props is None:
            raise HTTPException(404, "That face isn't tagged as that person.")
        if not _may_untag(request, props):
            raise HTTPException(403, "Not allowed")
        await _drop_tag(session, body.photo_path, body.face_index, body.person_id)
        name = await _name(session, body.person_id)
    negatives = 0
    if body.face_index is None:
        _forget_caches()         # no face, so nothing for the recognizer to learn
    else:
        try:
            from app.services.brain import append_negatives
            negatives = append_negatives(body.person_id, [(body.photo_path, body.face_index)])
        except Exception as e:   # noqa: BLE001
            logger.warning("could not record negative for {}: {}", body.person_id, e)
        await _rebuild_brain(body.person_id)
    await history.record(request, "face", body.photo_path, None,
                         {"action": "untag", "face_index": body.face_index, "person_id": body.person_id,
                          "name": name, "props": props, "taught_no": bool(negatives)})
    logger.bind(event="face.unassigned", photo_path=body.photo_path, face_index=body.face_index,
                person_id=body.person_id, person_name=name, **_ctx(request)).info("face untagged")
    return {"untagged": True}


async def _set_dismissed(request: Request, body: FacesBody, dismissed: bool) -> dict:
    if not can(request, "CAN_DISMISS_FACES"):
        raise HTTPException(403, "Not allowed")
    from app.routers.faces import _add_skipped_faces, _remove_skipped_faces
    async with get_session() as session:
        now = await _skipped(session, body.photo_path)
    todo = [fi for fi in body.face_indexes if (fi in now) != dismissed]
    if not todo:
        return {"changed": 0}
    items = [(body.photo_path, fi) for fi in todo]
    await (_add_skipped_faces if dismissed else _remove_skipped_faces)(items)
    _forget_caches()
    batch = uuid.uuid4().hex[:12] if len(todo) > 1 else None
    for fi in todo:
        await history.record(request, "face", body.photo_path, None,
                             {"action": "dismiss" if dismissed else "undismiss", "face_index": fi},
                             batch_id=batch)
    logger.bind(event="face.skipped" if dismissed else "face.unskipped", photo_path=body.photo_path,
                count=len(todo), **_ctx(request)).info("faces dismissed" if dismissed else "faces brought back")
    return {"changed": len(todo)}


@router.post("/dismiss")
async def dismiss(body: FacesBody, request: Request):
    return await _set_dismissed(request, body, True)


@router.post("/undismiss")
async def undismiss(body: FacesBody, request: Request):
    return await _set_dismissed(request, body, False)


@router.post("/reject")
async def reject(body: RejectBody, request: Request):
    if not can(request, "CAN_REJECT_FACE_GUESSES"):
        raise HTTPException(403, "Not allowed")
    from app.services.brain import append_negatives, read_negatives
    # Only what the recognizer actually took in is recorded: someone with no
    # face model yet has nothing to be taught (and is never suggested), so a
    # "no" about them changes nothing and has nothing to undo.
    notes = lambda: {(p, int(f)) for p, f in (read_negatives(body.person_id) or [])}
    before = notes()
    append_negatives(body.person_id, [(body.photo_path, fi) for fi in body.face_indexes])
    after = notes()
    todo = [fi for fi in body.face_indexes if (body.photo_path, fi) in after - before]
    if todo:
        _forget_caches()
    async with get_session() as session:
        name = await _name(session, body.person_id)
    batch = uuid.uuid4().hex[:12] if len(todo) > 1 else None
    for fi in todo:
        await history.record(request, "face", body.photo_path, None,
                             {"action": "reject", "face_index": fi, "person_id": body.person_id, "name": name},
                             batch_id=batch)
    logger.bind(event="face.rejected", photo_path=body.photo_path, person_id=body.person_id,
                person_name=name, count=len(todo), **_ctx(request)).info("face guess rejected")
    return {"added": len(todo)}


# ── undo (called from app.routers.changes for field 'face') ──────────────────

CHANGED_SINCE = "This was changed again since, so undoing would overwrite that."


async def undo(ch: dict, request: Request, batch_id: str | None = None) -> dict:
    """Reverse one face change; 409 if the face has moved on since."""
    a = ch["after"] or {}
    path, fi, pid, action = ch["thing_id"], a.get("face_index"), a.get("person_id"), a.get("action")
    from app.routers.faces import _add_skipped_faces, _remove_skipped_faces
    from app.services.brain import read_negatives, remove_negatives
    async with get_session() as session:
        if action in ("tag", "confirm"):
            if await _tag_props(session, path, fi, pid) is None:
                raise HTTPException(409, CHANGED_SINCE)
            await _drop_tag(session, path, fi, pid)
            back = {"action": "untag", "face_index": fi, "person_id": pid, "name": a.get("name")}
        elif action == "untag":
            if await _tag_props(session, path, fi, pid) is not None:
                raise HTTPException(409, CHANGED_SINCE)
            if fi is None:
                await _put_whole_tag(session, path, pid, a.get("props"))
            else:
                await _put_tag(session, path, fi, pid, props=a.get("props"))
            if a.get("taught_no"):
                remove_negatives(pid, [(path, fi)])
            back = {"action": "tag", "face_index": fi, "person_id": pid, "name": a.get("name")}
        elif action in ("dismiss", "undismiss"):
            dismissed = fi in await _skipped(session, path)
            if dismissed != (action == "dismiss"):
                raise HTTPException(409, CHANGED_SINCE)
            await (_remove_skipped_faces if action == "dismiss" else _add_skipped_faces)([(path, fi)])
            back = {"action": "undismiss" if action == "dismiss" else "dismiss", "face_index": fi}
        elif action == "reject":
            if (path, fi) not in {(p, int(f)) for p, f in (read_negatives(pid) or [])}:
                raise HTTPException(409, CHANGED_SINCE)
            remove_negatives(pid, [(path, fi)])
            back = {"action": "unreject", "face_index": fi, "person_id": pid, "name": a.get("name")}
        else:
            raise HTTPException(409, "That kind of face change can't be undone here.")
    if pid and fi is not None:
        await _rebuild_brain(pid)
    else:
        _forget_caches()
    new_id = await history.record(request, "face", path, None, back, batch_id=batch_id, undoes=ch["id"])
    return {"undone": ch["id"], "change": new_id}
