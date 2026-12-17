"""Face tagging permissions, decided with Stephen 2026-11-29. The graph steps
are faked; these pin who may do what (the steps themselves were run against
the real graph with throwaway data)."""
from contextlib import asynccontextmanager

import pytest
from httpx import ASGITransport, AsyncClient

import app.middleware.session as session_mod
import app.routers.face_tags as ft
from app.config import settings
from app.main import app

PATH = "archive/2026/11/a.jpg"


@pytest.fixture
def graph(monkeypatch):
    state = {"tags": {}, "recorded": [], "guess": "p-cayce"}

    @asynccontextmanager
    async def fake():
        yield None
    monkeypatch.setattr(ft, "get_session", fake)

    async def tag_props(s, path, fi, pid):
        return state["tags"].get((path, fi, pid))

    async def put_tag(s, path, fi, pid, props=None, tagged_by=None):
        state["tags"][(path, fi, pid)] = {**(props or {}), "tagged_by": tagged_by}
        return True

    async def drop_tag(s, path, fi, pid):
        state["tags"].pop((path, fi, pid), None)

    async def name(s, pid):
        return {"p-cayce": "Cayce", "p-bob": "Bob"}.get(pid)

    async def nothing(*a, **k):
        return None

    async def record(request, field, path, before, after, batch_id=None, undoes=None):
        state["recorded"].append(after)
        return len(state["recorded"])

    monkeypatch.setattr(ft, "_tag_props", tag_props)
    monkeypatch.setattr(ft, "_put_tag", put_tag)
    monkeypatch.setattr(ft, "_drop_tag", drop_tag)
    monkeypatch.setattr(ft, "_name", name)
    monkeypatch.setattr(ft, "_rebuild_brain", nothing)
    monkeypatch.setattr(ft, "_guess_for", lambda path, fi: state["guess"])
    monkeypatch.setattr(ft.history, "record", record)
    import app.services.brain as brain
    monkeypatch.setattr(brain, "append_negatives", lambda pid, items: len(list(items)))
    return state


def _as(monkeypatch, ents, uid="u-helper"):
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: {
        "id": uid, "email": f"{uid}@example.com", "is_owner": False, "person_id": "p",
        "grants": {"everything"}, "entitlements": ents})


async def _post(path, body):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        return await c.post(path, json=body)


def _tag(person="p-cayce", via_guess=False):
    return {"photo_path": PATH, "face_index": 2, "person_id": person, "via_guess": via_guess}


async def test_tagging_needs_the_flag(graph, monkeypatch):
    _as(monkeypatch, {})
    assert (await _post("/face-tags/tag", _tag())).status_code == 403
    _as(monkeypatch, {"CAN_TAG_FACES": "all"})
    r = await _post("/face-tags/tag", _tag("p-bob"))
    assert r.status_code == 200 and graph["tags"][(PATH, 2, "p-bob")]["tagged_by"] == "u-helper"
    assert graph["recorded"][-1]["action"] == "tag"


async def test_yes_only_confirms_the_recognizers_own_guess(graph, monkeypatch):
    _as(monkeypatch, {"CAN_CONFIRM_FACE_GUESSES": "all"})
    # The guess is Cayce: yes to Cayce works …
    assert (await _post("/face-tags/tag", _tag("p-cayce", via_guess=True))).status_code == 200
    assert graph["recorded"][-1]["action"] == "confirm"
    # … but not to anyone else, and not as plain tagging.
    assert (await _post("/face-tags/tag", {**_tag("p-bob", True), "face_index": 3})).status_code == 403
    assert (await _post("/face-tags/tag", {**_tag("p-cayce"), "face_index": 3})).status_code == 403


async def test_removing_their_own_tag_vs_anyones(graph, monkeypatch):
    graph["tags"][(PATH, 2, "p-cayce")] = {"tagged_by": "u-helper"}
    graph["tags"][(PATH, 4, "p-bob")] = {}                      # an old tag: nobody recorded
    body = lambda fi, pid: {"photo_path": PATH, "face_index": fi, "person_id": pid}
    _as(monkeypatch, {"CAN_UNTAG_OWN_FACES": "all"})
    assert (await _post("/face-tags/untag", body(4, "p-bob"))).status_code == 403   # counts as the owner's
    assert (await _post("/face-tags/untag", body(2, "p-cayce"))).status_code == 200
    _as(monkeypatch, {"CAN_UNTAG_ANY_FACE": "all"})
    assert (await _post("/face-tags/untag", body(4, "p-bob"))).status_code == 200
    assert graph["recorded"][-1]["props"] == {}


@pytest.mark.parametrize("path,flag", [
    ("/face-tags/dismiss", "CAN_DISMISS_FACES"),
    ("/face-tags/undismiss", "CAN_DISMISS_FACES"),
])
async def test_dismissing_needs_its_flag(graph, monkeypatch, path, flag):
    _as(monkeypatch, {})
    assert (await _post(path, {"photo_path": PATH, "face_indexes": [1]})).status_code == 403


async def test_no_needs_its_flag(graph, monkeypatch):
    _as(monkeypatch, {"CAN_CONFIRM_FACE_GUESSES": "all"})
    r = await _post("/face-tags/reject", {"photo_path": PATH, "face_indexes": [1], "person_id": "p-cayce"})
    assert r.status_code == 403


async def test_no_records_only_what_it_taught(graph, monkeypatch):
    import app.services.brain as brain
    notes = []
    monkeypatch.setattr(brain, "read_negatives", lambda pid: list(notes))
    monkeypatch.setattr(brain, "append_negatives",
                        lambda pid, items: notes.extend([list(i) for i in items]) or len(list(items)))
    _as(monkeypatch, {"CAN_REJECT_FACE_GUESSES": "all"})
    body = {"photo_path": PATH, "face_indexes": [1], "person_id": "p-cayce"}
    assert (await _post("/face-tags/reject", body)).json() == {"added": 1}
    assert graph["recorded"][-1] == {"action": "reject", "face_index": 1, "person_id": "p-cayce", "name": "Cayce"}
    n = len(graph["recorded"])
    assert (await _post("/face-tags/reject", body)).json() == {"added": 0}     # already known: nothing new
    assert len(graph["recorded"]) == n


async def test_no_about_someone_without_a_face_model_records_nothing(graph, monkeypatch):
    import app.services.brain as brain
    monkeypatch.setattr(brain, "read_negatives", lambda pid: [])
    monkeypatch.setattr(brain, "append_negatives", lambda pid, items: 0)
    _as(monkeypatch, {"CAN_REJECT_FACE_GUESSES": "all"})
    r = await _post("/face-tags/reject", {"photo_path": PATH, "face_indexes": [1], "person_id": "p-new"})
    assert r.json() == {"added": 0} and graph["recorded"] == []


async def test_a_tag_on_the_whole_photo_can_be_removed_and_put_back(graph, monkeypatch):
    # Bug (2026-12-17): people tagged with no face had an x that did nothing,
    # because removing a tag always asked for a face.
    import app.services.brain as brain
    taught = []
    monkeypatch.setattr(brain, "append_negatives", lambda pid, items: taught.append(pid) or 1)

    async def put_whole(s, path, pid, props):
        graph["tags"][(path, None, pid)] = dict(props or {})
    monkeypatch.setattr(ft, "_put_whole_tag", put_whole)
    graph["tags"] = {(PATH, None, "p-bob"): {}, (PATH, 2, "p-bob"): {}}
    _as(monkeypatch, {"CAN_UNTAG_OWN_FACES": "all"})
    body = {"photo_path": PATH, "face_index": None, "person_id": "p-bob"}
    assert (await _post("/face-tags/untag", body)).status_code == 403    # nobody recorded: the owner's
    _as(monkeypatch, {"CAN_UNTAG_ANY_FACE": "all"})
    assert (await _post("/face-tags/untag", body)).status_code == 200
    assert list(graph["tags"]) == [(PATH, 2, "p-bob")]                   # the face keeps its name
    change = graph["recorded"][-1]
    assert change["face_index"] is None and change["taught_no"] is False and taught == []
    await ft.undo({"id": 1, "thing_id": PATH, "after": change}, None)
    assert (PATH, None, "p-bob") in graph["tags"]
