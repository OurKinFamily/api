"""Repair runs only on scanned prints, and only up to REPAIR_MAX_MP —
checked before the graphics card is touched. regression(2026-11-29): a
24.5 MP phone photo ran the model out of GPU memory after minutes."""
import pytest

from app.routers.gallery import REPAIR_MAX_MP, _repairable


class _Session:
    def __init__(self, row):
        self.row = row

    async def run(self, *a, **k):
        row = self.row

        class R:
            async def single(self_):
                return row
        return R()


def _photo(**kw):
    base = {"heritage": False, "video": False, "make": None, "ts": "1952-08-22T10:49:21",
            "w": 1344, "h": 2464}
    return {**base, **kw}


@pytest.mark.parametrize("row,ok", [
    (_photo(heritage=True, ts="2015-01-01"), True),          # labelled scan, any date
    (_photo(), True),                                        # old print, no camera info
    (_photo(make="Apple", ts="2026-11-26T16:46:03", w=5712, h=4284), False),   # the phone photo
    (_photo(make=None, ts="2023-05-20T22:27:53"), False),    # modern screenshot/download
    (_photo(ts=None), False),                                # undated, unlabelled
    (_photo(video=True, heritage=True), False),
])
async def test_only_scans(row, ok):
    assert (await _repairable(_Session(row), "x"))["ok"] is ok


async def test_too_large_says_how_large():
    w = h = int((REPAIR_MAX_MP * 1e6) ** 0.5) + 100
    r = await _repairable(_Session(_photo(heritage=True, w=w, h=h)), "x")
    assert not r["ok"] and "Too large to repair" in r["reason"]


async def test_a_camera_photo_is_told_why():
    r = await _repairable(_Session(_photo(make="Apple", ts="2026-01-01")), "x")
    assert "scanned prints" in r["reason"]


async def test_missing_photo():
    assert (await _repairable(_Session(None), "x"))["ok"] is False
