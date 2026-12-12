"""A taped song carries who sings lead, for the Cassette Wall's 🎤 chip."""
from app.routers.heritage import _item_from_node

TAPE = "heritage/james_mcintosh_757/cassette_wall/the_fugitives_1967"


def test_a_track_passes_its_singer_through():
    item = _item_from_node({"path": f"{TAPE}/A7.flac", "title": "634-5789", "vocals": "Jimmy"})
    assert item["vocals"] == "Jimmy"


def test_a_track_with_no_singer_says_none():
    item = _item_from_node({"path": f"{TAPE}/A6.flac", "title": "Something You Got"})
    assert item["vocals"] is None
