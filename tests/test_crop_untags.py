"""A crop that cuts someone out takes their tag off; back-to-original puts it
back exactly. The graph is a small fake that holds APPEARS_IN edges."""
import pytest

import app.routers.gallery as gallery
from app.config import settings
from app.services.restore import kept_tags_path

PATH = "archive/2026/11/a.jpg"


class FakeGraph:
    def __init__(self, edges):
        self.edges = edges              # {(person_id, face_index): props}
        self.names = {"p-cayce": "Cayce", "p-henry": "Henry", "p-old": "Old scan"}

    async def run(self, query, **kw):
        g = self

        class R:
            async def data(self_):
                return [{"person_id": pid, "name": g.names[pid], "props": dict(props)}
                        for (pid, fi), props in g.edges.items() if fi in kw["idx"]]
        if "DELETE r" in query:
            for key in [k for k in self.edges if k[1] in kw["idx"]]:
                del self.edges[key]
        elif "MERGE" in query:
            self.edges[(kw["pid"], kw["props"]["face_index"])] = dict(kw["props"])
        return R()


@pytest.fixture
def photos(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "photos_root", tmp_path)
    return tmp_path


def _props(fi):
    return {"face_index": fi, "photo_path": PATH, "crop_path": f"__faces/crops/a_face{fi}.jpg"}


async def test_cropped_out_tags_come_off_and_are_kept(photos):
    g = FakeGraph({("p-cayce", 0): _props(0), ("p-henry", 1): _props(1)})
    removed = await gallery._untag_cropped_out(g, PATH, [1])
    assert [r["name"] for r in removed] == ["Henry"]
    assert list(g.edges) == [("p-cayce", 0)]                  # Cayce still in frame
    assert kept_tags_path(photos, PATH).exists()


async def test_back_to_original_puts_them_back_exactly(photos):
    g = FakeGraph({("p-cayce", 0): _props(0), ("p-henry", 1): _props(1)})
    await gallery._untag_cropped_out(g, PATH, [1])
    await gallery._untag_cropped_out(g, PATH, [0])           # a second, tighter crop
    assert g.edges == {}
    back = await gallery._retag_from_original(g, PATH)
    assert {b["name"] for b in back} == {"Cayce", "Henry"}
    assert g.edges == {("p-cayce", 0): _props(0), ("p-henry", 1): _props(1)}
    assert not kept_tags_path(photos, PATH).exists()         # cleared once restored


async def test_a_crop_that_drops_nobody_tagged_changes_nothing(photos):
    g = FakeGraph({("p-cayce", 0): _props(0)})
    assert await gallery._untag_cropped_out(g, PATH, []) == []
    assert await gallery._untag_cropped_out(g, PATH, [7]) == []
    assert list(g.edges) == [("p-cayce", 0)] and not kept_tags_path(photos, PATH).exists()


async def test_going_back_with_nothing_kept_is_harmless(photos):
    g = FakeGraph({})
    assert await gallery._retag_from_original(g, PATH) == []
