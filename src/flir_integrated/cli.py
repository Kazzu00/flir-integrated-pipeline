"""Read frozen experiment receipts and replay only their admitted development sample."""

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import tomllib
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from .contracts import assignments, digest, handoff, match, read_json, records, require


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def bound(item):
    return match(item["path"], item["sha256"])


def evidence(config):
    archive = Path(os.environ["FLIR_OE5_ARCHIVE"])
    hand = Path(os.environ["FLIR_HANDOFF"])
    metrics = Path(os.environ["FLIR_OE4"])
    freeze = read_json(match(archive / "OE5_INFERENCE_FREEZE.json", config["freeze"]))
    spec = read_json(match(archive / "REAL_SMOKE_SPEC.json", config["spec"]))
    summary = read_json(
        match(archive / "OE5_INFERENCE_SUMMARY.json", freeze["summary_sha256"])
    )
    require(
        spec["source_commit"] == config["oe5_commit"] == summary["sourceCommit"],
        "Snapshot mismatch",
    )
    for name, sha in spec["source_files_SHA256"].items():
        match(Path(spec["source_root"]) / name, sha)
    for arm in spec["variants"].values():
        for name in ("checkpoint", "run_info", "train_log", "manifest"):
            bound(arm[name])
    source = match(hand / "source_to_consumer_handoff.csv", config["handoff"])
    manifest = handoff(source, hand / "views")
    assignments_report = assignments(
        bound(spec["native_assignment"]),
        [bound(v["manifest"]) for v in spec["variants"].values()],
    )
    selected = records(bound(spec["samples"]))
    index = {(r["occurrence_id"], r["image_variant"]): r for r in manifest}
    keys = [(s["pair_id"], s["variant"]) for s in selected]
    require(
        len(set(keys)) == len(keys) == 4 and len({p for p, _ in keys}) == 2,
        "Selection differs",
    )
    for s, key in zip(selected, keys, strict=True):
        row = index[key]
        require(
            (s["image_sha256"], s["group_id"], s["split"], s["label_sha256"])
            == (
                row["content_id"],
                row["group_id"],
                row["split"],
                row["annotation_sha256"],
            ),
            "Sample differs",
        )
    oe4 = read_json(match(metrics / "receipt.json", config["oe4_receipt"]))
    table = records(match(metrics / "comparison.csv", oe4["files"]["comparison.csv"]))
    require(
        oe4["protocol"] == "oe4_closeout_v2" and len(table) == 12,
        "Incorrect OE4 protocol",
    )
    require(
        len({(r["policy"], r["treatment"], r["cohort"]) for r in table}) == 12,
        "Duplicate OE4 cell",
    )
    native = match(
        archive / "run_real_smoke.py",
        freeze["implementation_sha256"]["run_real_smoke.py"],
    )
    return archive, spec, summary, manifest, assignments_report, table, native


def replay(archive, spec, native, out, summary, manifest, resume):
    reused = []
    shutil.copyfile(native, out / native.name)
    shutil.copyfile(archive / "REAL_SMOKE_SPEC.json", out / "REAL_SMOKE_SPEC.json")
    exe = archive / (
        ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"
    )
    for arm in spec["variants"]:
        if (
            resume
            and (resume / f"inference_{arm}" / "INFERENCE_RECEIPT.json").is_file()
        ):
            try:
                preds, _, _ = verify(archive, spec, summary, manifest, resume, (arm,))
            except (ValueError, KeyError, OSError):
                pass  # Recompute an incomplete or mismatched arm in the new run.
            else:
                destination = out / f"inference_{arm}"
                destination.mkdir()
                for pred in preds:
                    shutil.copy2(pred["prediction_path"], destination)
                shutil.copy2(
                    resume / destination.name / "INFERENCE_RECEIPT.json", destination
                )
                reused.append(arm)
                continue
        with (out / f"{arm}.log").open("x", encoding="utf-8") as log:
            subprocess.run(
                [str(exe), str(out / native.name), "--variant", arm],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONOPTIMIZE": "",
                },
            )

    return reused


def verify(archive, spec, summary, manifest, replay_dir, arms=("A", "B")):
    require(replay_dir.is_dir(), "Provide a completed replay directory")
    roots = {"A": "inference_A_relative_coordinates", "B": "inference_B"}
    selection = {(s["pair_id"], s["variant"]) for s in records(bound(spec["samples"]))}
    index = {(r["occurrence_id"], r["image_variant"]): r for r in manifest}
    predictions = []
    timings = {}
    environments = {}
    for arm in arms:
        reference = archive / roots[arm] / "INFERENCE_RECEIPT.json"
        expected = next(
            r["sha256"]
            for r in summary["sourceReceipts"]
            if r["id"] == f"receipt-{arm}"
        )
        archived = read_json(match(reference, expected))
        output = replay_dir / f"inference_{arm}"
        actual = read_json(output / "INFERENCE_RECEIPT.json")
        for key in (
            "source_commit",
            "spec_sha256",
            "checkpoint_sha256",
            "checkpoint_variant",
            "classes",
            "state",
            "strict_weight_load_passed",
            "test_used",
            "training_executed",
            "full_panoptic_fusion_executed",
        ):
            require(actual[key] == archived[key], f"{arm} receipt differs: {key}")
        require(
            actual["checkpoint_sha256"]
            == spec["variants"][arm]["checkpoint"]["sha256"],
            "Wrong weights",
        )
        timings[arm] = actual["wall_seconds"]
        environments[arm] = actual["packages"]
        seen = set()
        for a, b in zip(actual["results"], archived["results"], strict=True):
            for key in (
                "sample_alias",
                "pair_id",
                "visual_variant",
                "input_image_sha256",
                "probabilities_sha256",
                "argmax_sha256",
                "original_size",
                "probability_shape",
                "head_shapes",
            ):
                require(a[key] == b[key], f"{arm} prediction differs: {key}")
            key = (a["pair_id"], a["visual_variant"])
            require(key in selection and key not in seen, "Duplicate/unselected output")
            seen.add(key)
            row = index[key]
            require(row["content_id"] == a["input_image_sha256"], "Wrong input")
            path = output / (a["sample_alias"] + "-stuff-argmax.png")
            match(path, a["argmax_sha256"])
            match(reference.parent / path.name, b["argmax_sha256"])
            predictions.append(
                {
                    "occurrence_id": key[0],
                    "image_variant": key[1],
                    "checkpoint_id": actual["checkpoint_sha256"],
                    "prediction_path": str(path.resolve()),
                    "prediction_sha256": a["argmax_sha256"],
                    "probability_sha256": a["probabilities_sha256"],
                }
            )
        require(seen == selection, "Incomplete prediction set")
    return predictions, timings, environments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["doctor", "audit", "run", "verify"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--resume",
        type=Path,
        help="Reuse independently verified arms from an earlier run",
    )
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.resume and (args.stage != "run" or args.replay):
        parser.error("--resume requires run without --replay")
    config = tomllib.loads(args.config.read_text(encoding="utf-8-sig"))
    if args.dry_run:
        print(
            json.dumps(
                {
                    "stage": args.stage,
                    "required_mounts": ["FLIR_OE5_ARCHIVE", "FLIR_HANDOFF", "FLIR_OE4"],
                    "executes_models": args.stage == "run" and args.replay is None,
                }
            )
        )
        return
    run_id = uuid.uuid4().hex
    out = args.output.resolve() / run_id
    out.mkdir(parents=True)
    started = time.perf_counter()
    receipt = {
        "run_id": run_id,
        "stage": args.stage,
        "started_utc": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "config_sha256": digest(args.config),
        "command": sys.argv[1:],
        "pins": config,
        "seed": 0,
    }
    try:
        archive, spec, summary, manifest, splits, metrics, native = evidence(config)
        result = {
            "handoff_images": len(manifest),
            "development_pairs": len(manifest) // 2,
            "handoff_splits": dict(Counter(r["split"] for r in manifest)),
            "historical_assignment": splits,
            "oe4_cells": len(metrics),
            "new_training": False,
            "full_panoptic_run": False,
            "evaluation_of_complete_pipeline": False,
            "native_model_invoked": False,
        }
        if args.stage != "doctor":
            write(out / "development_manifest.json", manifest)
            with (out / "oe4_verified.csv").open(
                "x", encoding="utf-8", newline=""
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=metrics[0])
                writer.writeheader()
                writer.writerows(metrics)
        if args.stage in ("run", "verify"):
            location = args.replay
            if args.stage == "run" and location is None:
                reused = replay(
                    archive, spec, native, out, summary, manifest, args.resume
                )
                result["cached_arms"] = reused
                result["native_model_invoked"] = len(reused) < len(spec["variants"])
                location = out
            require(location is not None, "--replay required for verify")
            pred, times, packages = verify(archive, spec, summary, manifest, location)
            write(out / "prediction_manifest.json", pred)
            result.update(
                replay_predictions_verified=len(pred),
                replay_wall_seconds_by_model=times,
                replay_packages=packages,
                replay_location=str(location.resolve()),
            )
        write(out / "END_TO_END_RESULTS.json", result)
        receipt["state"] = "VERIFIED"
    except Exception as exc:
        receipt.update(state="FAILED", error=str(exc))
        raise
    finally:
        receipt["elapsed_seconds"] = time.perf_counter() - started
        receipt["outputs"] = {
            p.relative_to(out).as_posix(): digest(p)
            for p in out.rglob("*")
            if p.is_file()
        }
        write(out / "RUN_MANIFEST.json", receipt)
        print(
            json.dumps(
                {"run_id": run_id, "state": receipt["state"], "directory": str(out)}
            )
        )


if __name__ == "__main__":
    main()
