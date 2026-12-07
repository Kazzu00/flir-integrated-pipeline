"""Join the frozen development hand-off, video proof and native panoptic outputs."""

import argparse
import json
from pathlib import Path

import numpy as np

from flir_integrated.contracts import digest, match, read_json, require


def join(run, lineage, arms):
    frozen = read_json(run / "RUN_MANIFEST.json")
    require(frozen["state"] == "VERIFIED", "Unverified input run")
    rows = read_json(
        match(
            run / "development_manifest.json",
            frozen["outputs"]["development_manifest.json"],
        )
    )
    predecessor = read_json(
        match(
            run / "prediction_manifest.json",
            frozen["outputs"]["prediction_manifest.json"],
        )
    )
    by_key = {(r["occurrence_id"], r["image_variant"]): r for r in rows}
    semantic = {
        (r["checkpoint_id"], r["occurrence_id"], r["image_variant"]): r
        for r in predecessor
    }
    proof = read_json(lineage)
    frames = {r["occurrence_id"]: r for r in proof["matches"]}
    require(len(frames) == len(proof["matches"]), "Ambiguous source occurrence")
    outputs = []
    seen = set()
    for arm in arms:
        receipt = read_json(arm / "decoder.json")
        require(receipt["panoptic_fusion"] is True, "Fusion not executed")
        native = read_json(arm / receipt["semantic_receipt"])
        require(
            native["test_used"] is False
            and native["checkpoint_sha256"] == receipt["checkpoint_sha256"]
            and native["source_commit"] == receipt["source_commit"],
            "Incompatible native receipt",
        )
        actual = {(r["pair_id"], r["visual_variant"]): r for r in native["results"]}
        for r in receipt["fused_outputs"]:
            key = (r["occurrence_id"], r["variant"])
            full = (receipt["checkpoint_sha256"], *key)
            require(
                full in semantic and full not in seen,
                "Unexpected or duplicate prediction",
            )
            seen.add(full)
            record = by_key[key]
            frame = frames[key[0]]
            require(
                frame["pixel_equality"]
                and frame["original_sha256"] == record["original_sha256"],
                "Raw-video lineage mismatch",
            )
            require(
                r["input_sha256"]
                == record["processed_sha256"]
                == actual[key]["input_image_sha256"],
                "Prediction input differs",
            )
            require(
                actual[key]["probabilities_sha256"]
                == semantic[full]["probability_sha256"],
                "Semantic tensor differs from archived replay",
            )
            pan = match(arm / r["prediction"], r["sha256"])
            arr = np.load(pan, allow_pickle=False)
            require(
                arr.shape == (record["height"], record["width"])
                and arr.dtype == np.uint32,
                "Invalid panoptic export",
            )
            ids = np.unique(arr)
            require(
                all(
                    int(v) in (0, 1, 2)
                    or 3 <= int(v) // 1000 <= 5
                    and int(v) % 1000 < 50
                    for v in ids
                ),
                "Unknown native segment identifier",
            )
            n = int((ids >= 3000).sum())
            require(n == r["visible_instance_segments"], "Segment count mismatch")
            outputs.append(
                {
                    **record,
                    "source_video_id": frame["source_video_id"],
                    "source_video_sha256": proof["video_sha256"][
                        frame["source_video_id"]
                    ],
                    "source_frame_index": frame["source_frame_index"],
                    "checkpoint_id": full[0],
                    "prediction_path": str(pan.resolve()),
                    "prediction_sha256": r["sha256"],
                    "visible_instance_segments": n,
                    "fusion_source_commit": receipt["source_commit"],
                    "fusion_script_sha256": digest(arm / "frozen_fusion.py"),
                    "arm": receipt["arm"],
                }
            )
    require(seen == semantic.keys(), "Missing final outputs")
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("lineage", type=Path)
    parser.add_argument("arms", type=Path, nargs=2)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    outputs = join(args.run, args.lineage, args.arms)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(outputs, out, indent=2)
    print(len(outputs), "verified panoptic exports")
