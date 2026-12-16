"""Repair and colorize: previews are made beside the archive, one is kept, the
rest go — and the folder that gets deleted can never be anything else."""
import json

import pytest
from PIL import Image

from app.services import restore

PATH = "archive/1951/04/x.jpg"


@pytest.fixture
def photos(tmp_path):
    src = tmp_path / PATH
    src.parent.mkdir(parents=True)
    Image.new("RGB", (60, 40), "gray").save(src)
    return tmp_path


def _versions(photos, *names, state="done", pid=None):
    folder = restore.job_dir(photos, PATH)
    folder.mkdir(parents=True)
    for name, color in zip(names, ("white", "red", "blue")):
        Image.new("RGB", (60, 40), color).save(folder / f"{name}.png")
    (folder / "status.json").write_text(json.dumps(
        {"state": state, "stage": "", "error": None, "pid": pid}))
    return folder


@pytest.mark.parametrize("path", ["../../etc", "../archive/1951", "/etc/passwd", "..", "a/../../.."])
def test_never_leaves_the_preview_folder(photos, path):
    try:
        folder = restore.job_dir(photos, path)
    except ValueError:
        return
    assert folder.is_relative_to((photos / restore.PREVIEW_DIR).resolve())
    assert folder != (photos / restore.PREVIEW_DIR).resolve()


@pytest.mark.parametrize("choice", ["../x", "status", "marks", "color", "color1/..", ""])
def test_only_a_version_can_be_chosen(photos, choice):
    with pytest.raises(ValueError):
        restore.version_path(photos, PATH, choice)


def test_keeping_one_replaces_the_photo_keeps_the_original_and_deletes_the_rest(photos):
    before = (photos / PATH).read_bytes()
    folder = _versions(photos, "repaired", "color1", "color2")
    result = restore.apply_version(photos, PATH, "color1")
    with Image.open(photos / PATH) as im:
        assert im.format == "JPEG" and im.getpixel((30, 20))[0] > 200 > im.getpixel((30, 20))[2] + 100
    assert (photos / result["original"]).read_bytes() == before
    assert not folder.exists()


def test_discarding_leaves_the_photo_alone(photos):
    before = (photos / PATH).read_bytes()
    folder = _versions(photos, "repaired")
    restore.discard_versions(photos, PATH)
    assert not folder.exists() and (photos / PATH).read_bytes() == before


def test_versions_are_listed_in_the_order_they_were_made(photos):
    folder = _versions(photos, "repaired", "color2", "color1")
    (folder / "color1.png").rename(folder / "color10.png")
    assert restore.job_status(photos, PATH)["versions"] == ["repaired", "color2", "color10"]


def test_a_job_whose_process_is_gone_has_failed(photos):
    _versions(photos, state="running", pid=2 ** 22 + 1)
    assert restore.job_status(photos, PATH)["state"] == "failed"


def test_marks_must_be_a_png(photos):
    with pytest.raises(ValueError):
        restore.start_job(photos, PATH, steps=["repair"], marks="data:image/png;base64,aGVsbG8=")


FACES = {"faces": [{"bbox": [5, 5, 20, 20]}]}


def _faces(photos, boxes=None):
    (photos / f"{PATH}.faces.json").write_text(json.dumps(
        FACES if boxes is None else {"faces": [{"bbox": b} for b in boxes]}))


def _now(photos):
    return restore.kept_versions(photos, PATH)


def test_a_color_version_keeps_the_repair_and_the_original_too(photos):
    before = (photos / PATH).read_bytes()
    _versions(photos, "repaired", "color1", "color2")
    restore.apply_version(photos, PATH, "color2")
    kept = _now(photos)
    assert list(kept["paths"]) == ["original", "repaired", "color"] and kept["showing"] == "color"
    for name in ("repaired", "original", "color"):
        restore.show_version(photos, PATH, name)
        assert _now(photos)["showing"] == name and len(_now(photos)["paths"]) == 3
    restore.show_version(photos, PATH, "original")
    assert (photos / PATH).read_bytes() == before


def test_repairing_again_drops_the_color_made_from_the_old_repair(photos):
    _versions(photos, "repaired", "color1")
    restore.apply_version(photos, PATH, "color1")
    _versions(photos, "repaired")
    restore.apply_version(photos, PATH, "repaired")
    assert list(_now(photos)["paths"]) == ["original", "repaired"]


def test_coloring_an_older_repair_keeps_that_repair(photos):
    restore.preserve_original(photos, PATH)
    Image.new("RGB", (60, 40), "lightgray").save(photos / PATH)
    repaired = (photos / PATH).read_bytes()
    _versions(photos, "color1")
    restore.apply_version(photos, PATH, "color1", was_repaired=True)
    assert restore.kept_path(photos, PATH, "repaired").read_bytes() == repaired


def test_faces_added_since_survive_switching(photos):
    _faces(photos)
    _versions(photos, "repaired", "color1")
    restore.apply_version(photos, PATH, "color1")
    _faces(photos, [[5, 5, 20, 20], [30, 5, 45, 20]])
    restore.show_version(photos, PATH, "repaired")
    assert len(restore._boxes(photos / PATH)) == 2


def test_a_crop_since_is_undone_with_its_own_face_boxes(photos):
    _faces(photos)
    _versions(photos, "repaired", "color1")
    restore.apply_version(photos, PATH, "color1")
    Image.new("RGB", (30, 30), "red").save(photos / PATH)
    _faces(photos, [[0, 0, 15, 15]])
    assert _now(photos)["showing"] == "edited"
    result = restore.show_version(photos, PATH, "color")
    assert result["faces_replaced"] and restore._boxes(photos / PATH) == [[5, 5, 20, 20]]
    assert (result["width"], result["height"]) == (60, 40)


def test_back_to_original_still_works_and_leaves_the_versions_to_choose_from(photos):
    before = (photos / PATH).read_bytes()
    _versions(photos, "repaired", "color1")
    restore.apply_version(photos, PATH, "color1")
    restore.back_to_original(photos, PATH)
    assert (photos / PATH).read_bytes() == before and _now(photos)["showing"] == "original"
    restore.show_version(photos, PATH, "repaired")
    assert _now(photos)["showing"] == "repaired"
    assert restore.original_path(photos, PATH).read_bytes() == before


def test_a_photo_without_versions_has_none(photos):
    assert _now(photos) is None


def test_a_kept_version_is_the_same_photo_to_the_viewing_rules():
    from app.auth.scope import _archive_path
    assert _archive_path(f"versions/color/{PATH}") == PATH


def _sharpened(photos, *names):
    """Versions as a sharpening job leaves them: twice the size, with contrast curves."""
    folder = _versions(photos, "repaired", *names)
    for name in names:
        Image.new("RGB", (120, 80), (100, 100, 100)).save(folder / f"{name}.png")
    (folder / "tones.json").write_text(json.dumps(
        {"50": list(range(256)), "100": [min(255, v * 2) for v in range(256)]}))


def test_color_made_from_a_sharpened_photo_keeps_all_four(photos):
    _faces(photos)
    _sharpened(photos, "sharpened", "color1")
    result = restore.apply_version(photos, PATH, "color1")
    assert (result["width"], result["height"]) == (120, 80)
    assert list(_now(photos)["paths"]) == ["original", "repaired", "sharpened", "color"]
    boxes = {n: restore._boxes(restore.kept_path(photos, PATH, n)) for n in ("repaired", "sharpened", "color")}
    assert boxes == {"repaired": [[5, 5, 20, 20]], "sharpened": [[10, 10, 40, 40]], "color": [[10, 10, 40, 40]]}


def test_keeping_a_sharpened_one_drops_color_made_before_it(photos):
    _versions(photos, "repaired", "color1")
    restore.apply_version(photos, PATH, "color1")
    _sharpened(photos, "sharpened")
    restore.apply_version(photos, PATH, "sharpened")
    assert list(_now(photos)["paths"]) == ["original", "repaired", "sharpened"]


def test_the_chosen_contrast_is_what_gets_kept(photos):
    _sharpened(photos, "sharpened", "color1")
    restore.apply_version(photos, PATH, "color1", contrast=100)
    for name, value in (("repaired", 255), ("sharpened", 200), ("color", 200)):
        with Image.open(restore.kept_path(photos, PATH, name)) as im:
            assert abs(im.getpixel((5, 5))[0] - value) <= 2


def test_faces_added_since_survive_switching_to_a_different_size(photos):
    _faces(photos)
    _sharpened(photos, "sharpened")
    restore.apply_version(photos, PATH, "sharpened")
    _faces(photos, [[10, 10, 40, 40], [60, 10, 90, 40]])
    for _ in range(3):
        assert not restore.show_version(photos, PATH, "original")["faces_replaced"]
        assert restore._boxes(photos / PATH) == [[5, 5, 20, 20], [30, 5, 45, 20]]
        assert not restore.show_version(photos, PATH, "sharpened")["faces_replaced"]
    assert restore._boxes(photos / PATH) == [[10, 10, 40, 40], [60, 10, 90, 40]]


def test_sharpening_needs_the_faces_checked_first(photos):
    with pytest.raises(ValueError, match="faces"):
        restore.start_job(photos, PATH, steps=["sharpen"])


# ── filling a missing piece ──────────────────────────────────────────────────

HOLE = "data:image/png;base64,iVBORw0KGgo="   # enough of a PNG to be taken for one


@pytest.fixture
def commands(monkeypatch):
    """What would have been run, instead of running it."""
    run = []
    monkeypatch.setattr(restore, "_command", lambda *args: [str(a) for a in args])
    monkeypatch.setattr(restore.subprocess, "Popen", lambda command, **_: run.append(command))
    monkeypatch.setattr(restore.subprocess, "run", lambda command, **_: run.append(command))
    return run


def test_filling_passes_on_the_hole_and_what_belongs_there(photos, commands):
    restore.start_job(photos, PATH, steps=["fill"], marks=HOLE, text=" --his shoulder ")
    marks = restore.job_dir(photos, PATH) / "marks.png"
    assert commands[0][-3:] == ["--marks", str(marks), "--text=--his shoulder"]
    assert commands[0][commands[0].index("--steps") + 1] == "fill"
    (marks.parent / "status.json").write_text(json.dumps({"state": "done", "stage": "", "error": None, "pid": None}))
    restore.start_job(photos, PATH, steps=["fill"], more=True)   # the same hole and words again
    assert commands[1][-3:] == commands[0][-3:] and marks.is_file()


@pytest.mark.parametrize("wrong", [
    {"steps": ["fill"], "text": "his shoulder"},
    {"steps": ["fill"], "marks": HOLE, "text": "  "},
    {"steps": ["fill", "color"], "marks": HOLE, "text": "his shoulder"},
    {"steps": ["fill"], "more": True},
])
def test_filling_needs_a_hole_and_words_and_is_done_alone(photos, commands, wrong):
    with pytest.raises(ValueError):
        restore.start_job(photos, PATH, **wrong)
    assert not commands


def test_the_faces_can_be_found_without_a_margin(photos, commands):
    restore.detect_marks(photos, PATH, damage=False, faces=True, tight=True)
    restore.detect_marks(photos, PATH, damage=False, faces=True)
    assert [c[-1] == "--tight" for c in commands] == [True, False]


def test_filling_deletes_no_other_version(photos):
    """It may have been made from any of them, so none is out of date."""
    _versions(photos, "repaired", "color1")
    restore.apply_version(photos, PATH, "color1")
    _versions(photos, "filled1", "filled2")
    assert restore.job_status(photos, PATH)["versions"] == ["filled1", "filled2"]
    assert restore.apply_version(photos, PATH, "filled2")["showing"] == "filled"
    kept = _now(photos)
    assert list(kept["paths"]) == ["original", "filled", "repaired", "color"] and kept["showing"] == "filled"


def test_a_repair_made_from_a_filled_photo_keeps_the_filled_one(photos):
    _versions(photos, "filled1")
    restore.apply_version(photos, PATH, "filled1")
    _versions(photos, "repaired", "color1")
    restore.apply_version(photos, PATH, "color1")
    assert list(_now(photos)["paths"]) == ["original", "filled", "repaired", "color"]
