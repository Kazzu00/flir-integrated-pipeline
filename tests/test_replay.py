"""The three receipts and the PNG below are synthetic interface fixtures."""

import csv
import json

import pytest
from PIL import Image

from flir_integrated.cli import verify
from flir_integrated.contracts import digest


@pytest.mark.parametrize("damage", ["none", "png", "tensor_hash"])
def test_semantic_artifact_chain(tmp_path, damage):
    archive = tmp_path / "archive"
    old = archive / "inference_A_relative_coordinates"
    run = tmp_path / "run"
    new = run / "inference_A"
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    samples = archive / "samples.csv"
    with samples.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows([["pair_id", "variant"], ["example", "original"]])
    spec = {
        "variants": {"A": {"checkpoint": {"sha256": "fixture-checkpoint"}}},
        "samples": {"path": str(samples), "sha256": digest(samples)},
    }
    item = {
        "sample_alias": "sample-01",
        "pair_id": "example",
        "visual_variant": "original",
        "input_image_sha256": "fixture-input",
        "probabilities_sha256": "fixture-tensor",
        "original_size": [3, 4],
        "probability_shape": [3, 3, 4],
        "head_shapes": {},
    }
    for folder in (old, new):
        Image.new("L", (4, 3), 0).save(folder / "sample-01-stuff-argmax.png")
    item["argmax_sha256"] = digest(old / "sample-01-stuff-argmax.png")
    receipt = {
        "source_commit": "fixture",
        "spec_sha256": "fixture",
        "checkpoint_sha256": "fixture-checkpoint",
        "checkpoint_variant": "A",
        "classes": {},
        "state": "verified",
        "strict_weight_load_passed": True,
        "test_used": False,
        "training_executed": False,
        "full_panoptic_fusion_executed": False,
        "results": [item],
        "wall_seconds": 1,
        "packages": {},
    }
    (old / "INFERENCE_RECEIPT.json").write_text(json.dumps(receipt))
    summary = {
        "sourceReceipts": [
            {"id": "receipt-A", "sha256": digest(old / "INFERENCE_RECEIPT.json")}
        ]
    }
    if damage == "png":
        Image.new("L", (4, 3), 1).save(new / "sample-01-stuff-argmax.png")
    if damage == "tensor_hash":
        item["probabilities_sha256"] = "changed"
    (new / "INFERENCE_RECEIPT.json").write_text(json.dumps(receipt))
    rows = [
        {
            "occurrence_id": "example",
            "image_variant": "original",
            "content_id": "fixture-input",
        }
    ]
    if damage == "none":
        outputs, _, _ = verify(archive, spec, summary, rows, run, ("A",))
        assert outputs[0]["checkpoint_id"] == "fixture-checkpoint"
    else:
        with pytest.raises(ValueError):
            verify(archive, spec, summary, rows, run, ("A",))
