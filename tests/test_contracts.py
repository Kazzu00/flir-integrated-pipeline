import csv
from pathlib import Path

import pytest
from PIL import Image

from flir_integrated.contracts import assignments, check_boxes, digest, handoff, inside


def emit(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return path


def pair(folder):
    rows = []
    for index, variant in enumerate(["original", "nohud"]):
        loc = folder / variant
        loc.mkdir()
        Image.new("RGB", (8, 6), (index, 0, 0)).save(loc / "frame.png")
        (loc / "frame.txt").write_text("0 0.5 0.5 0.25 0.25\n")
        rows.append(
            {
                "pair_id": "p",
                "variant": variant,
                "source_member_path": "frame.png",
                "label_relative_path": "frame.txt",
                "image_sha256": digest(loc / "frame.png"),
                "content_id": digest(loc / "frame.png"),
                "label_sha256": digest(loc / "frame.txt"),
                "proposed_group_id": "g",
                "proposed_split": "train",
                "width": "8",
                "height": "6",
                "source_instance_count": "1",
                "human_object_review": "PENDING",
                "active_training_admission": "False",
            }
        )
    for r in rows:
        r["parent_original_content_id"] = rows[0]["content_id"]
    return rows


def test_real_formats_synthetic_pair(tmp_path):
    rows = pair(tmp_path)
    out = handoff(emit(tmp_path / "h.csv", rows), tmp_path)
    assert out[0]["content_id"] != out[1]["content_id"]
    assert out[1]["original_sha256"] == out[0]["content_id"]
    assert out[0]["timestamp"] is None


@pytest.mark.parametrize(
    "key,value",
    [
        ("proposed_split", "val"),
        ("parent_original_content_id", "wrong"),
        ("image_sha256", "wrong"),
        ("width", "7"),
        ("variant", "other"),
    ],
)
def test_rejects_bad_variant(tmp_path, key, value):
    rows = pair(tmp_path)
    rows[1][key] = value
    with pytest.raises(ValueError):
        handoff(emit(tmp_path / "h.csv", rows), tmp_path)


def test_collisions_and_missing_parent(tmp_path):
    rows = pair(tmp_path)
    for invalid in ([rows[0], rows[0]], rows[1:]):
        with pytest.raises(ValueError):
            handoff(emit(tmp_path / "h.csv", invalid), tmp_path)


def test_group_crossing(tmp_path):
    rows = pair(tmp_path)
    other = [dict(r, pair_id="q", proposed_split="val") for r in rows]
    with pytest.raises(ValueError, match="crosses splits"):
        handoff(emit(tmp_path / "h.csv", rows + other), tmp_path)


@pytest.mark.parametrize(
    "line", ["5 0.5 0.5 1 1", "0 nan 0.5 1 1", "0 0 0 1 1", "0 0.5 0.5 0 1"]
)
def test_boxes(tmp_path, line):
    path = tmp_path / "label"
    path.write_text(line)
    with pytest.raises(ValueError):
        check_boxes(path, 1)


def test_paths(tmp_path):
    with pytest.raises(ValueError):
        inside(tmp_path, Path("../escape"))


def test_frozen_test(tmp_path):
    raw = emit(
        tmp_path / "native.csv",
        [
            {
                "frame_id": "a",
                "content_id": "c",
                "original_split": "train",
                "split": "quarantine",
            },
            {
                "frame_id": "b",
                "content_id": "c",
                "original_split": "test",
                "split": "test",
            },
        ],
    )
    model = emit(tmp_path / "manifest.csv", [{"content_id": "c", "split": "test"}])
    assert assignments(raw, [model])["historical_crossings"]["train-test"] == 1
    emit(model, [{"content_id": "c", "split": "train"}])
    with pytest.raises(ValueError, match="Checkpoint split"):
        assignments(raw, [model])
