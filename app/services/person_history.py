"""History and undo for changes to people (Core Rule 2), one way for all of them.

Every person change says up front exactly what it can touch — a SCOPE — and
is recorded as a snapshot of that scope before and after:

  {"kind": "props", "person": id, "keys": [...]}
      fields on the person: facts, biography, portrait, cover
      (with "label": "Album", "node": id — an album's name, description…)
  {"kind": "album_media", "album": id, "paths": [...]}
      whether those photos are in that album, and when they were added
  {"kind": "edges", "ids": [person ids], "types": [...], "media": path?}
      the links of those types among those people (and that photo): parents,
      spouses, siblings (which are links to each parent), connections, and
      "is in this photo" — each with all its details (a marriage's end date…)

Undo checks the scope still looks exactly like "after" (otherwise someone
changed it since, and it refuses rather than overwrite them), then puts
"before" back exactly. Recorded in the change log as field 'person',
thing_type 'person', thing_id the person the change was made from.
"""
from fastapi import HTTPException, Request

from app.db.neo4j import get_session
from app.services import changes as history

CHANGED_SINCE = "This was changed again since, so undoing would overwrite that."


LABELS = ("Person", "Album")      # nodes whose fields can be snapshotted


def _plain(v):
    """A value as it will read back from the change log (JSON): graph dates
    and times become their ISO text, so "before" and "now" compare equal."""
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v.iso_format() if hasattr(v, "iso_format") else str(v)


def _plain_props(d: dict) -> dict:
    return {k: _plain(v) for k, v in d.items()}


def _node(scope: dict) -> tuple[str, str]:
    label = scope.get("label", "Person")
    assert label in LABELS            # interpolated into Cypher; never from input
    return label, scope.get("node") or scope["person"]


async def snapshot(session, scope: dict) -> dict:
    if scope["kind"] == "props":
        label, node = _node(scope)
        rec = await (await session.run(
            f"MATCH (n:{label} {{id: $id}}) RETURN properties(n) AS p", id=node)).single()
        props = _plain_props(dict(rec["p"])) if rec else {}
        return {"props": {k: props.get(k) for k in scope["keys"]}}
    if scope["kind"] == "album_media":
        rows = await (await session.run(
            """
            MATCH (a:Album {id: $aid})-[r:CONTAINS]->(m:Media) WHERE m.path IN $paths
            RETURN $aid AS a, m.path AS b, 'CONTAINS' AS t, properties(r) AS props
            """, aid=scope["album"], paths=scope["paths"])).data()
        return {"edges": sorted(({"a": r["a"], "b": r["b"], "t": r["t"], "props": _plain_props(dict(r["props"]))}
                                 for r in rows), key=lambda e: e["b"])}
    if scope.get("media"):
        rows = await (await session.run(
            """
            MATCH (x:Person)-[r]->(m:Media {path: $path})
            WHERE x.id IN $ids AND type(r) IN $types AND r.face_index IS NULL
            RETURN x.id AS a, $path AS b, type(r) AS t, properties(r) AS props
            """, ids=scope["ids"], types=scope["types"], path=scope["media"])).data()
    else:
        rows = await (await session.run(
            """
            MATCH (x:Person)-[r]->(y:Person)
            WHERE x.id IN $ids AND y.id IN $ids AND type(r) IN $types
            RETURN x.id AS a, y.id AS b, type(r) AS t, properties(r) AS props
            """, ids=scope["ids"], types=scope["types"])).data()
    edges = sorted(({"a": r["a"], "b": r["b"], "t": r["t"], "props": _plain_props(dict(r["props"]))} for r in rows),
                   key=lambda e: (e["a"], e["b"], e["t"]))
    return {"edges": edges}


async def restore(session, scope: dict, state: dict) -> None:
    if scope["kind"] == "props":
        label, node = _node(scope)
        await session.run(f"MATCH (n:{label} {{id: $id}}) SET n += $props", id=node, props=state["props"])
        return
    if scope["kind"] == "album_media":
        keep = {e["b"]: e["props"] for e in state["edges"]}
        await session.run(
            """
            MATCH (a:Album {id: $aid})-[r:CONTAINS]->(m:Media)
            WHERE m.path IN $paths AND NOT m.path IN $keep DELETE r
            """, aid=scope["album"], paths=scope["paths"], keep=list(keep))
        for path, props in keep.items():
            # added_at goes back as a real date, so albums keep sorting by it.
            await session.run(
                """
                MATCH (a:Album {id: $aid}), (m:Media {path: $p}) MERGE (a)-[r:CONTAINS]->(m)
                SET r = $props,
                    r.added_at = CASE WHEN $props.added_at IS NULL THEN null ELSE datetime($props.added_at) END
                """, aid=scope["album"], p=path, props=props)
        return
    now = (await snapshot(session, scope))["edges"]
    want = {(e["a"], e["b"], e["t"]): e for e in state["edges"]}
    target = "(y:Media {path: $b})" if scope.get("media") else "(y:Person {id: $b})"
    for e in now:
        if (e["a"], e["b"], e["t"]) not in want:
            await session.run(
                f"MATCH (x:Person {{id: $a}})-[r]->{target} WHERE type(r) = $t "
                + ("AND r.face_index IS NULL " if scope.get("media") else "") + "DELETE r",
                a=e["a"], b=e["b"], t=e["t"])
    for e in state["edges"]:
        # MERGE needs a literal type; these come from our own scopes, never input.
        assert e["t"] in ("PARENT_OF", "MARRIED_TO", "KNOWS", "APPEARS_IN")
        await session.run(
            f"MATCH (x:Person {{id: $a}}), {target} MERGE (x)-[r:{e['t']}]->(y) SET r = $props",
            a=e["a"], b=e["b"], props=e["props"])


async def record(request: Request, person_id: str, action: str, scope: dict,
                 before: dict, after: dict, thing_type: str = "person", **words) -> None:
    """Note a change, unless it changed nothing. WORDS (names and the like)
    are for the Edits tab to say it in a sentence. For an album, thing_type
    'album' and the album's id (the change log's field is then 'album')."""
    if before == after:
        return
    await history.record(request, thing_type, person_id, before,
                         {**after, "action": action, "scope": scope, **words},
                         thing_type=thing_type)


async def undo(ch: dict, request: Request, batch_id: str | None = None) -> dict:
    a = ch["after"] or {}
    scope = a.get("scope")
    if not scope:
        raise HTTPException(409, "That change can't be undone here.")
    after_state = {k: a[k] for k in ("props", "edges") if k in a}
    async with get_session() as session:
        if await snapshot(session, scope) != after_state:
            raise HTTPException(409, CHANGED_SINCE)
        await restore(session, scope, ch["before"])
    kind = ch.get("thing_type") or "person"
    new_id = await history.record(
        request, kind, ch["thing_id"], after_state,
        {**ch["before"], "action": "undo", "scope": scope, "undid": a.get("action"),
         **{k: a[k] for k in ("name", "target_name", "rel_type") if k in a}},
        batch_id=batch_id, undoes=ch["id"], thing_type=kind)
    return {"undone": ch["id"], "change": new_id}
