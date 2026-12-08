"""Regression (2026-12-08): setting a photo's place from a shortcut wrote the
shortcut's name ("sandown-nh-house") into location_city, so the photo left
its town — the header search showed "sandown-nh-house, NH" with 4 photos and
"Sandown, NH" lost them. The name now goes to place_name; the town comes from
the nearest geocoded neighbour."""
from app.routers import gallery
from app.services.changes import _legacy_place


class _Rec(dict):
    def get(self, k, d=None):
        return super().get(k, d)


class _Result:
    def __init__(self, rec):
        self._rec = rec

    async def single(self):
        return self._rec


class _Session:
    def __init__(self, town):
        self.town, self.runs = town, []

    async def run(self, q, **kw):
        self.runs.append((q, kw))
        if "ORDER BY (n.latitude" in q:
            return _Result(_Rec(city=self.town[0], state=self.town[1]) if self.town else None)
        return _Result(_Rec(path=kw.get("path")))


def _set(s):
    """The location write itself (relinking places runs after it)."""
    return next((q, kw) for q, kw in s.runs if "SET m.original_latitude" in q)


async def _apply(tmp_path, monkeypatch, town, towns=None):
    (tmp_path / "a.jpg").write_bytes(b"x")
    monkeypatch.setattr(gallery.settings, "photos_root", tmp_path)
    monkeypatch.setattr(gallery, "_write_exif_gps", lambda *a, **k: True)
    s = _Session(town)
    await gallery._apply_location(s, "a.jpg", 42.958, -71.168, "sandown-nh-house", towns)
    return s


async def test_the_name_is_the_spot_and_the_town_comes_from_a_neighbour(tmp_path, monkeypatch):
    s = await _apply(tmp_path, monkeypatch, ("Sandown", "NH"))
    q, kw = _set(s)
    assert "m.place_name      = $place_name" in q
    assert "coalesce($place_name, m.location_city)" not in q
    assert kw["place_name"] == "sandown-nh-house"
    assert (kw["city"], kw["state"]) == ("Sandown", "NH")


async def test_with_no_neighbour_the_town_it_had_stays(tmp_path, monkeypatch):
    s = await _apply(tmp_path, monkeypatch, None)
    q, kw = _set(s)
    assert kw["city"] is None and "coalesce($city, m.location_city)" in q


async def test_the_photo_is_relinked_to_named_places(tmp_path, monkeypatch):
    s = await _apply(tmp_path, monkeypatch, ("Sandown", "NH"))
    assert any("MERGE (m)-[:AT]->(pl)" in q for q, _ in s.runs)


async def test_a_bulk_edit_looks_the_spot_up_once(tmp_path, monkeypatch):
    towns = {}
    await _apply(tmp_path, monkeypatch, ("Sandown", "NH"), towns)
    s = await _apply(tmp_path, monkeypatch, ("Elsewhere", "XX"), towns)
    assert not any("ORDER BY (n.latitude" in q for q, _ in s.runs)
    assert _set(s)[1]["city"] == "Sandown"


def test_an_old_history_entry_reads_its_place_name_as_the_town():
    old = {"latitude": 1.0, "longitude": 2.0, "place_name": "Sandown", "source": None}
    now = {"state": "NH", "place_name": "sandown-nh-house"}
    assert _legacy_place(old, now) == {**old, "city": "Sandown", "state": "NH",
                                      "place_name": "sandown-nh-house"}
    new = {**old, "city": "Sandown", "state": "NH"}
    assert _legacy_place(new, now) is new
