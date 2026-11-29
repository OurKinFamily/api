"""The change log: every edit keeps old and new, and can be undone safely.

The graph and the `changes` table are both stood in for by dicts — these
tests are about the rules: nothing changes without a record, undo restores
the old value and is itself recorded, undo refuses to overwrite a newer edit,
and who may undo what.
"""
from contextlib import asynccontextmanager

import pytest
from httpx import ASGITransport, AsyncClient

import app.middleware.session as session_mod
import app.routers.changes as router_mod
from app.config import settings
from app.main import app
from app.services import changes as log_

PATH = "archive/1998/06/a.jpg"
D1998 = {"timestamp": "1998-06-01T12:00:00", "precision": "day", "source": "exif", "confidence": "medium"}
D2001 = {"timestamp": "2001-01-01T00:00:00", "precision": "year", "source": "manual", "confidence": "high"}
D2003 = {"timestamp": "2003-01-01T00:00:00", "precision": "year", "source": "manual", "confidence": "high"}


class World:
    """A photo's fields, and the change log, in memory."""

    def __init__(self, monkeypatch):
        self.graph = {(PATH, "date"): dict(D1998)}
        self.rows = []
        self.fail_insert = False

        async def read(session, path, field):
            v = self.graph.get((path, field))
            return dict(v) if v is not None else None

        async def apply(session, path, field, value):
            self.graph[(path, field)] = dict(value)

        def insert(thing_id, field, before, after, by_user, by_email, batch_id, undoes, thing_type="photo"):
            if self.fail_insert:
                raise RuntimeError("users db down")
            self.rows.append(dict(id=len(self.rows) + 1, thing_type="photo", thing_id=thing_id,
                                  field=field, before=before, after=after, by_user=by_user,
                                  by_email=by_email, batch_id=batch_id, undoes=undoes,
                                  created_at="2026-11-29T12:00:00Z", by_person_id=None))
            return len(self.rows)

        def with_undone(rows):
            out = []
            for r in sorted(rows, key=lambda r: -r["id"]):
                undone = next((x["id"] for x in self.rows if x["undoes"] == r["id"]), None)
                out.append({**r, "undone_by": undone})
            return out

        monkeypatch.setattr(log_, "read", read)
        monkeypatch.setattr(log_, "apply", apply)
        monkeypatch.setattr(log_, "_insert", insert)
        monkeypatch.setattr(log_, "for_thing", lambda t, limit=200: with_undone(
            [r for r in self.rows if r["thing_id"] == t]))
        monkeypatch.setattr(log_, "by_user", lambda u, limit=200: with_undone(
            [r for r in self.rows if r["by_user"] == u]))
        monkeypatch.setattr(log_, "one", lambda i: next(iter(with_undone(
            [r for r in self.rows if r["id"] == i])), None))
        monkeypatch.setattr(log_, "batch", lambda b: with_undone(
            [r for r in self.rows if r["batch_id"] == b]))

        @asynccontextmanager
        async def no_graph():
            yield None
        monkeypatch.setattr(router_mod, "get_session", no_graph)

    def edit(self, value, by_user="u-bob", batch=None):
        """Someone changes the date (as an edit endpoint would)."""
        before = self.graph[(PATH, "date")]
        self.graph[(PATH, "date")] = dict(value)
        return self._insert(PATH, "date", before, dict(value), by_user, None, batch, None)

    def _insert(self, *a):
        return log_._insert(*a)


@pytest.fixture
def world(monkeypatch):
    return World(monkeypatch)


def _as(monkeypatch, user_id, ents):
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: {
        "id": user_id, "email": f"{user_id}@example.com", "is_owner": False,
        "person_id": "p-" + user_id, "grants": {"everything"}, "entitlements": ents})


async def _post(path):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        return await c.post(path)


async def _get(path):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        return await c.get(path)


class _Req:
    def __init__(self, user=None):
        self.state = type("S", (), {"user": user})()
        self.headers = {}


# ── recording ────────────────────────────────────────────────────────────────

async def test_an_edit_is_recorded_with_old_and_new(world):
    world.graph[(PATH, "date")] = dict(D2001)
    ok = await log_.record_or_put_back(_Req({"id": "u-bob", "email": "b@example.com"}),
                                       None, "date", PATH, D1998, D2001)
    assert ok and world.rows[0]["before"] == D1998 and world.rows[0]["after"] == D2001
    assert world.rows[0]["by_user"] == "u-bob"


async def test_no_history_means_no_change(world):
    """If the row can't be written, the edit is put back."""
    world.graph[(PATH, "date")] = dict(D2001)
    world.fail_insert = True
    ok = await log_.record_or_put_back(_Req(), None, "date", PATH, D1998, D2001)
    assert not ok and world.graph[(PATH, "date")] == D1998 and world.rows == []


async def test_a_change_that_changed_nothing_is_not_recorded(world):
    assert await log_.record_or_put_back(_Req(), None, "date", PATH, D1998, D1998)
    assert world.rows == []


# ── undo ─────────────────────────────────────────────────────────────────────

async def test_undo_puts_the_old_value_back_and_is_itself_recorded(world, monkeypatch):
    cid = world.edit(D2001, by_user="u-bob")
    _as(monkeypatch, "u-bob", {"CAN_UNDO_OWN_CHANGES": None})
    r = await _post(f"/changes/{cid}/undo")
    assert r.status_code == 200
    assert world.graph[(PATH, "date")] == D1998
    undo = world.rows[-1]
    assert undo["undoes"] == cid and undo["before"] == D2001 and undo["after"] == D1998


async def test_undo_twice_is_refused(world, monkeypatch):
    cid = world.edit(D2001, by_user="u-bob")
    _as(monkeypatch, "u-bob", {"CAN_UNDO_OWN_CHANGES": None})
    await _post(f"/changes/{cid}/undo")
    assert (await _post(f"/changes/{cid}/undo")).status_code == 409


async def test_undo_never_overwrites_a_newer_edit(world, monkeypatch):
    bob = world.edit(D2001, by_user="u-bob")
    world.edit(D2003, by_user="u-cayce")
    _as(monkeypatch, "u-bob", {"CAN_UNDO_OWN_CHANGES": None})
    r = await _post(f"/changes/{bob}/undo")
    assert r.status_code == 409
    assert r.json()["detail"]["newer"]["after"] == D2003
    assert world.graph[(PATH, "date")] == D2003          # Cayce's edit stands


async def test_undoing_newest_first_walks_back_safely(world, monkeypatch):
    bob = world.edit(D2001, by_user="u-bob")
    cayce = world.edit(D2003, by_user="u-cayce")
    _as(monkeypatch, "u-owner", {"CAN_UNDO_ANY_CHANGE": None})
    assert (await _post(f"/changes/{cayce}/undo")).status_code == 200
    assert (await _post(f"/changes/{bob}/undo")).status_code == 200
    assert world.graph[(PATH, "date")] == D1998


@pytest.mark.parametrize("ents,status", [
    ({}, 403),
    ({"CAN_UNDO_OWN_CHANGES": None}, 403),           # it's Bob's, not theirs
    ({"CAN_UNDO_ANY_CHANGE": None}, 200),
])
async def test_undoing_someone_elses_change_needs_any(world, monkeypatch, ents, status):
    cid = world.edit(D2001, by_user="u-bob")
    _as(monkeypatch, "u-cayce", ents)
    assert (await _post(f"/changes/{cid}/undo")).status_code == status


async def test_an_undo_that_cannot_be_recorded_is_put_back(world, monkeypatch):
    cid = world.edit(D2001, by_user="u-bob")
    world.fail_insert = True
    _as(monkeypatch, "u-bob", {"CAN_UNDO_OWN_CHANGES": None})
    assert (await _post(f"/changes/{cid}/undo")).status_code == 503
    assert world.graph[(PATH, "date")] == D2001


async def test_a_bulk_edit_is_undone_together_skipping_what_moved_on(world, monkeypatch):
    other = "archive/1998/06/b.jpg"
    world.graph[(other, "date")] = dict(D1998)
    a = world.edit(D2001, batch="abcdef012345")
    world._insert(other, "date", D1998, D2001, "u-bob", None, "abcdef012345", None)
    world.graph[(other, "date")] = dict(D2003)            # someone moved b on since
    _as(monkeypatch, "u-bob", {"CAN_UNDO_OWN_CHANGES": None})
    r = (await _post("/changes/batch/abcdef012345/undo")).json()
    assert r["undone"] == [a] and r["skipped"][0]["path"] == other
    assert world.graph[(PATH, "date")] == D1998 and world.graph[(other, "date")] == D2003


# ── reading ──────────────────────────────────────────────────────────────────

async def test_history_needs_the_flag(world, monkeypatch):
    world.edit(D2001)
    _as(monkeypatch, "u-bob", {})
    assert (await _get(f"/changes?photo={PATH}")).status_code == 403


async def test_history_says_who_and_whether_you_may_undo(world, monkeypatch):
    world.edit(D2001, by_user="u-bob")
    _as(monkeypatch, "u-bob", {"CAN_VIEW_HISTORY": None, "CAN_UNDO_OWN_CHANGES": None})
    rows = (await _get(f"/changes?photo={PATH}")).json()["changes"]
    assert rows[0]["after"] == D2001 and rows[0]["can_undo"] is True
    assert rows[0]["by_name"] == None or isinstance(rows[0]["by_name"], str)


async def test_ask_about_one_thing(world, monkeypatch):
    _as(monkeypatch, "u-bob", {"CAN_VIEW_HISTORY": None})
    assert (await _get("/changes")).status_code == 400


def test_undo_paths_are_the_only_new_writes_let_through():
    from app.middleware.auth import ENTITLED_WRITE_PATTERNS
    rx = ENTITLED_WRITE_PATTERNS[0][1]
    assert rx.match("/changes/12/undo") and rx.match("/changes/batch/abcdef012345/undo")
    assert not rx.match("/changes/12") and not rx.match("/changes/12/undo/x")


# ── image edits ──────────────────────────────────────────────────────────────

async def test_a_picture_edit_points_to_back_to_original(world, monkeypatch):
    cid = world._insert(PATH, "image", {"width": 640}, {"action": "crop", "width": 320},
                        "u-bob", None, None, None)
    _as(monkeypatch, "u-bob", {"CAN_UNDO_OWN_CHANGES": None, "CAN_VIEW_HISTORY": None})
    r = await _post(f"/changes/{cid}/undo")
    assert r.status_code == 409 and "Back to original" in r.json()["detail"]
    rows = (await _get(f"/changes?photo={PATH}")).json()["changes"]
    assert rows[0]["can_undo"] is False


async def test_record_image_never_fails_the_edit(world, monkeypatch):
    world.fail_insert = True
    await log_.record_image(_Req(), PATH, "crop", {"width": 640}, {"width": 320, "height": 240, "version": 1})
    assert world.rows == []                       # logged as an error, edit stands


async def test_back_to_original_needs_its_flag_and_an_original(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "photos_root", tmp_path)
    _as(monkeypatch, "u-bob", {"CAN_VIEW_PHOTOS": "all"})
    assert (await _post("/gallery/media/original?path=archive/a.jpg")).status_code == 403
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: {
        "id": "u-owner", "email": "o@example.com", "is_owner": True, "person_id": "p",
        "grants": {"everything"}, "entitlements": {"CAN_VIEW_PHOTOS": "all", "CAN_RESTORE_ORIGINAL": None}})
    r = await _post("/gallery/media/original?path=archive/a.jpg")
    assert r.status_code == 404 and "No original" in r.json()["detail"]


# ── hide ─────────────────────────────────────────────────────────────────────

async def test_a_hide_is_undone_like_any_other_change(world, monkeypatch):
    world.graph[(PATH, "hidden")] = {"hidden": False, "reason": None}
    cid = world._insert(PATH, "hidden", {"hidden": False, "reason": None},
                        {"hidden": True, "reason": None}, "u-bob", None, None, None)
    world.graph[(PATH, "hidden")] = {"hidden": True, "reason": None}
    _as(monkeypatch, "u-bob", {"CAN_UNDO_OWN_CHANGES": None})
    assert (await _post(f"/changes/{cid}/undo")).status_code == 200
    assert world.graph[(PATH, "hidden")] == {"hidden": False, "reason": None}


async def test_hiding_needs_its_flag(monkeypatch):
    monkeypatch.setattr(settings, "users_db_url", "mysql://fake")
    monkeypatch.setattr(session_mod, "_resolve", lambda raw: {
        "id": "u-bob", "email": "b@example.com", "is_owner": False, "person_id": "p",
        "grants": {"everything"}, "entitlements": {"CAN_VIEW_PHOTOS": "all"}})
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           cookies={"ourkin_session": "x"}) as c:
        r = await c.patch("/gallery/media/hidden", json={"paths": [PATH], "hidden": True})
    assert r.status_code == 403 and r.json()["detail"] == "Not allowed"


def test_seeing_hidden_photos_needs_its_flag():
    from app.routers.gallery import _may_see_hidden
    assert not _may_see_hidden(_Req({"email": "b@example.com", "grants": {"everything"}, "entitlements": {"CAN_VIEW_PHOTOS": "all"}}))
    assert _may_see_hidden(_Req({"email": "b@example.com", "grants": {"everything"}, "entitlements": {"CAN_VIEW_HIDDEN_PHOTOS": "all"}}))


async def test_a_heritage_label_is_undone_like_any_other_change(world, monkeypatch):
    world.graph[(PATH, "heritage")] = {"heritage": False}
    cid = world._insert(PATH, "heritage", {"heritage": False}, {"heritage": True},
                        "u-bob", None, None, None)
    world.graph[(PATH, "heritage")] = {"heritage": True}
    _as(monkeypatch, "u-bob", {"CAN_UNDO_OWN_CHANGES": None})
    assert (await _post(f"/changes/{cid}/undo")).status_code == 200
    assert world.graph[(PATH, "heritage")] == {"heritage": False}


def test_the_heritage_field_sets_and_removes_the_label():
    from app.services import changes
    assert "heritage" in changes.FIELDS
    assert "m:Heritage" in changes._READ["heritage"]
    q = changes._APPLY["heritage"]
    assert "SET m:Heritage" in q and "REMOVE m:Heritage" in q
