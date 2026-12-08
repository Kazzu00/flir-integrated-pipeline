"""Re-execute the frozen experiment using relocated, hash-bound study inputs."""

import argparse
import json
from pathlib import Path, PureWindowsPath

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flir_integrated.contracts import (
    assignments,
    handoff,
    match,
    read_json,
    records,
    require,
)
from flir_integrated.runtime import (
    command,
    execution,
    git_source,
    note,
    worker_env,
    write,
)


def validated_inputs(cfg):
    archive, hand, payload, oe4 = (
        Path(cfg[k]) for k in ("archive", "handoff", "payload", "oe4")
    )
    freeze = read_json(
        match(archive / "OE5_INFERENCE_FREEZE.json", cfg["freeze_sha256"])
    )
    spec = read_json(match(archive / "REAL_SMOKE_SPEC.json", cfg["spec_sha256"]))
    require(
        spec["source_commit"]
        == cfg["panoptic_revision"]
        == freeze["source_commit_execution"],
        "Frozen revision differs",
    )
    summary = read_json(
        match(archive / "OE5_INFERENCE_SUMMARY.json", freeze["summary_sha256"])
    )

    def bound_payload(item):
        parts = PureWindowsPath(item["path"]).parts
        relative = Path(*parts[parts.index("payload") + 1 :])
        require(
            (payload / relative).resolve().is_relative_to(payload.resolve()),
            "Invalid payload location",
        )
        return match(payload / relative, item["sha256"])

    selected = records(
        match(archive / "SMOKE_SELECTED_FOUR_IMAGES.csv", spec["samples"]["sha256"])
    )
    rows = handoff(
        match(hand / "source_to_consumer_handoff.csv", cfg["handoff_sha256"]),
        hand / "views",
    )
    indexed = {(r["occurrence_id"], r["image_variant"]): r for r in rows}
    arms = spec["variants"]
    require(set(arms) == {"A", "B"}, "Unexpected checkpoint arms")
    native = assignments(
        bound_payload(spec["native_assignment"]),
        [bound_payload(arm["manifest"]) for arm in arms.values()],
    )
    arm_inputs = {}
    for label, arm in arms.items():
        checkpoint = bound_payload(arm["checkpoint"])
        bound_payload(arm["run_info"])
        bound_payload(arm["train_log"])
        frozen_arm = (
            "inference_A_relative_coordinates" if label == "A" else "inference_B"
        )
        frozen_hash = next(
            r["sha256"]
            for r in summary["sourceReceipts"]
            if r["id"] == f"receipt-{label}"
        )
        native_receipt = read_json(
            match(archive / frozen_arm / "INFERENCE_RECEIPT.json", frozen_hash)
        )
        arm_inputs[label] = (checkpoint, arm["checkpoint"]["sha256"], native_receipt)
    require(
        len(selected) == 4 and len({r["pair_id"] for r in selected}) == 2,
        "Frozen selection differs",
    )
    inputs = []
    for row in selected:
        key = (row["pair_id"], row["variant"])
        sample = indexed[key]
        require(
            (
                sample["processed_sha256"],
                sample["group_id"],
                sample["split"],
                sample["annotation_sha256"],
            )
            == (
                row["image_sha256"],
                row["group_id"],
                row["split"],
                row["label_sha256"],
            ),
            "Frozen sample changed",
        )
        inputs.append(
            {**sample, "input": str(hand / "views" / sample["processed_image_path"])}
        )
    require(
        len({(r["occurrence_id"], r["image_variant"]) for r in inputs}) == 4,
        "Duplicate selection",
    )
    receipt = read_json(match(oe4 / "receipt.json", cfg["oe4_receipt_sha256"]))
    metrics = match(oe4 / "comparison.csv", receipt["files"]["comparison.csv"])
    reference = read_json(match(cfg["reference"], cfg["reference_sha256"]))
    expected = {
        (r["arm"], r["occurrence_id"], r["image_variant"]): r for r in reference
    }
    require(
        len(reference) == len(expected) == 8, "Expected eight reference predictions"
    )
    return rows, inputs, native, arm_inputs, expected, metrics


def reproduce(cfg, verbose):
    with execution(cfg["output"], "reproduce", cfg) as (out, report):
        rows, inputs, assignment, arms, expected, metrics = validated_inputs(cfg)
        manifests = out / "manifests"
        manifests.mkdir()
        logs = out / "logs"
        logs.mkdir()
        write(manifests / "development.json", rows)
        write(manifests / "assignments.json", assignment)
        (manifests / "oe4_archived.csv").write_bytes(metrics.read_bytes())
        note(
            "1/3",
            "Archived variants, annotations, groups, split and checkpoints verified",
        )
        lineage = manifests / "lineage.json"
        script = Path(__file__).resolve().parents[2] / "scripts/source_lineage.py"
        command(
            [
                cfg["python"],
                script,
                cfg["cleaning_repo"],
                cfg["videos"],
                cfg["handoff"],
                lineage,
            ],
            logs / "source.log",
            verbose=verbose,
        )
        proof = read_json(lineage)
        frames = {r["occurrence_id"]: r for r in proof["matches"]}
        require(
            len(frames) == len(proof["matches"]) == len(rows) // 2
            and all(r["pixel_equality"] for r in frames.values()),
            "Source frame verification failed",
        )
        note("2/3", f"{len(frames)} source frames match exactly")
        predictions = []
        with git_source(cfg["panoptic_repo"], cfg["panoptic_revision"]) as native:
            for arm, (weight, digest, receipt) in arms.items():
                target = out / "panoptic_maps" / arm
                target.mkdir(parents=True)
                request = manifests / f"inputs-{arm}.json"
                write(
                    request,
                    {
                        "images": inputs,
                        "checkpoint": str(weight),
                        "checkpoint_sha256": digest,
                        "semantic_reference": receipt["results"],
                    },
                )
                results = manifests / f"results-{arm}.json"
                command(
                    [
                        cfg["python"],
                        Path(__file__).resolve(),
                        request,
                        target,
                        native,
                        results,
                    ],
                    logs / f"{arm}.log",
                    env=worker_env(native),
                    verbose=verbose,
                )
                for row in read_json(results):
                    ref = expected[(arm, row["occurrence_id"], row["image_variant"])]
                    frame = frames[row["occurrence_id"]]
                    video_hash = proof["video_sha256"][frame["source_video_id"]]
                    require(
                        row["prediction_sha256"] == ref["prediction_sha256"]
                        and video_hash == ref["source_video_sha256"]
                        and frame["source_frame_index"] == ref["source_frame_index"]
                        and digest == ref["checkpoint_id"]
                        and row["split"] == ref["split"]
                        and row["group_id"] == ref["group_id"],
                        "Reference panoptic lineage or bytes differ",
                    )
                    predictions.append(
                        {
                            **row,
                            "arm": arm,
                            "source_video_sha256": video_hash,
                            "frame_index": frame["source_frame_index"],
                        }
                    )
        require(len(predictions) == len(expected), "Missing predictions")
        write(manifests / "integrated.json", predictions)
        report.update(
            processed_images=len(inputs),
            verified_outputs=len(predictions),
            failed_frames=0,
            checkpoint_arms=list(arms),
            inpainting_recomputed=False,
            assignments_refit=False,
            evaluation_performed=False,
        )
        note(
            "3/3",
            "Eight native panoptic hashes and semantic tensors match the frozen reference",
        )


def worker():
    import numpy as np
    from panoptic_mining.inference import predict as semantic_predict

    from flir_integrated.panoptic_worker import model_functions

    p = argparse.ArgumentParser()
    for field in ("request", "target", "native", "results"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    data = json.loads(args.request.read_text(encoding="utf-8"))
    weight = Path(data["checkpoint"])
    import hashlib

    from flir_integrated.runtime import sha as digest
    from flir_integrated.runtime import write as emit

    if digest(weight) != data["checkpoint_sha256"]:
        raise ValueError("Checkpoint bytes differ")
    predict, _, model = model_functions(args.native, weight, "cpu")
    output = []
    for index, (row, ref) in enumerate(
        zip(data["images"], data["semantic_reference"], strict=True), 1
    ):
        image = Path(row["input"])
        if (
            digest(image) != row["processed_sha256"]
            or row["processed_sha256"] != ref["input_image_sha256"]
        ):
            raise ValueError("Frozen image bytes differ")
        semantic = semantic_predict(model, image, model.image_size, device="cpu")
        if (
            hashlib.sha256(semantic.stuff_probs.tobytes()).hexdigest()
            != ref["probabilities_sha256"]
        ):
            raise ValueError("Semantic tensor bytes differ")
        pan, shape = predict(image)
        if (
            shape != (row["height"], row["width"])
            or pan.shape != shape
            or pan.dtype != np.uint32
        ):
            raise ValueError("Fused geometry or type mismatch")
        dest = args.target / f"sample-{index:02d}-panoptic.npy"
        np.save(dest, pan, allow_pickle=False)
        output.append(
            {**row, "prediction_path": str(dest), "prediction_sha256": digest(dest)}
        )
        print(f"Verified sample {index}", flush=True)
    emit(args.results, output)


if __name__ == "__main__":
    worker()
