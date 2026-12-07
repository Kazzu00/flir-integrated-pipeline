"""Validate the documented format of a development hand-off, retaining its review state."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def match(path, expected):
    require(digest(path) == expected, f"Digest mismatch: {Path(path).name}")
    return Path(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def records(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def inside(root, name):
    path = (root / name).resolve()
    require(path.is_relative_to(root.resolve()), "Path escapes hand-off")
    return path


def check_boxes(path, expected):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    require(len(lines) == expected, "Object count differs")
    for line in lines:
        cid, *coords = line.split()
        require(
            cid in {"0", "1", "2", "3", "4"} and len(coords) == 4, "Unknown YOLO schema"
        )
        x, y, w, h = map(float, coords)
        require(all(math.isfinite(n) for n in (x, y, w, h)), "Non-finite box")
        # Allow one part per million for rounded YOLO text coordinates.
        require(
            w > 0
            and h > 0
            and x - w / 2 >= -1e-6
            and y - h / 2 >= -1e-6
            and x + w / 2 <= 1.000001
            and y + h / 2 <= 1.000001,
            "Box outside image",
        )


def handoff(source, views):
    manifest = []
    pairs = defaultdict(dict)
    for row in records(source):
        pair, variant = row["pair_id"], row["variant"]
        require(
            pair and variant in {"original", "nohud"}, "Unknown variant or empty pair"
        )
        require(variant not in pairs[pair], "Occurrence/variant collision")
        require(
            row["proposed_split"] in {"train", "val"} and row["proposed_group_id"],
            "Outside development policy",
        )
        path = inside(views / variant, row["source_member_path"])
        label = inside(views / variant, row["label_relative_path"])
        match(path, row["image_sha256"])
        match(label, row["label_sha256"])
        check_boxes(label, int(row["source_instance_count"]))
        require(row["image_sha256"] == row["content_id"], "Content identity differs")
        with Image.open(path) as im:
            im.load()
            width, height = im.size
            channels = len(im.getbands())
        require(
            (width, height) == (int(row["width"]), int(row["height"])),
            "Geometry differs",
        )
        entry = {
            "schema_version": "1.0",
            "occurrence_id": pair,
            "image_variant": variant,
            "content_id": row["content_id"],
            "original_sha256": row["parent_original_content_id"],
            "processed_sha256": row["image_sha256"],
            "processed_image_path": str(path.relative_to(views)),
            "width": width,
            "height": height,
            "channels": channels,
            "annotation_path": str(label.relative_to(views)),
            "annotation_sha256": row["label_sha256"],
            "annotation_schema": "handoff-yolo-vehicle-building-road-river-sdzi-v1",
            "group_id": row["proposed_group_id"],
            "split": row["proposed_split"],
            "split_policy": "laura-proposed-development",
            "provenance": "frozen-source-to-consumer-handoff",
            "review_state": row["human_object_review"],
            "training_admission": row["active_training_admission"],
            "source_video_id": None,
            "source_frame_index": None,
            "sequence_id": None,
            "timestamp": None,
            "cluster_id": None,
            "sensor_regime": None,
            "checkpoint_id": None,
            "prediction_path": None,
        }
        pairs[pair][variant] = entry
        manifest.append(entry)
    require(manifest, "Empty hand-off")
    owners = {}
    for variants in pairs.values():
        require(set(variants) == {"original", "nohud"}, "Incomplete pair")
        parent, child = variants["original"], variants["nohud"]
        for entry in variants.values():
            require(entry["original_sha256"] == parent["content_id"], "Parent mismatch")
            for key in ("split", "group_id", "width", "height", "annotation_sha256"):
                require(entry[key] == parent[key], f"Incompatible pair: {key}")
            entry["original_image_path"] = parent["processed_image_path"]
            entry["preprocessing_method"] = (
                "original" if entry is parent else "archived HUD removal"
            )
            entry["geometry"] = "same raster size and byte-identical normalised boxes"
            for key in ("group_id", "content_id", "original_sha256"):
                identifier = ("content" if key != "group_id" else "group", entry[key])
                require(
                    owners.setdefault(identifier, entry["split"]) == entry["split"],
                    "Indivisible unit crosses splits",
                )
        require(
            child["original_image_path"] == parent["processed_image_path"],
            "Broken lineage",
        )
    return manifest


def assignments(native_path, model_paths):
    rows = records(native_path)
    historical, assigned = defaultdict(set), defaultdict(set)
    seen = set()
    for row in rows:
        cid = row["content_id"]
        require(
            cid and row["frame_id"] and row["frame_id"] not in seen,
            "Occurrence collision",
        )
        seen.add(row["frame_id"])
        require(
            row["original_split"] in {"train", "val", "test"},
            "Unknown historical split",
        )
        require(
            row["split"] in {"train", "val", "test", "quarantine"}, "Unknown assignment"
        )
        historical[cid].add(row["original_split"])
        if row["split"] != "quarantine":
            assigned[cid].add(row["split"])
    priority = ["test", "val", "train"]
    canonical = {
        cid: next(s for s in priority if s in values)
        for cid, values in assigned.items()
    }
    require(canonical and canonical.keys() == historical.keys(), "Unassigned content")
    for path in model_paths:
        entries = records(path)
        mapping = {r["content_id"]: r["split"] for r in entries}
        require(
            len(mapping) == len(entries) and mapping == canonical,
            "Checkpoint split mismatch",
        )
    protected = {r["content_id"] for r in rows if r["original_split"] == "test"}
    require(
        protected == {c for c, s in canonical.items() if s == "test"},
        "Protected test mismatch",
    )
    return {
        "occurrences": len(seen),
        "unique_contents": len(canonical),
        "historical_crossing_groups": sum(len(v) > 1 for v in historical.values()),
        "historical_crossings": {
            f"{a}-{b}": sum({a, b} <= v for v in historical.values())
            for a, b in [("train", "val"), ("train", "test"), ("val", "test")]
        },
        "quarantined_occurrences": sum(r["split"] == "quarantine" for r in rows),
        "model_assignment": dict(Counter(canonical.values())),
        "protected_contents": len(protected),
    }
