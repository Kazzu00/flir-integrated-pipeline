"""Retrospective CPU interface check on the four predeclared development images.

Execute with the archived OE5 interpreter. Retain only aggregate decoder diagnostics.
The original harness checks the training provenance and the allowlist for each input.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from unittest.mock import patch


def checked(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Frozen input differs: {path.name}")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("arm", choices=["A", "B"])
    p.add_argument(
        "--fusion-repository",
        type=Path,
        help="Use the baseline fusion from the same frozen Git commit",
    )
    args = p.parse_args()
    if not __debug__:
        raise ValueError("The frozen runner requires Python assertions")
    archive = Path(os.environ["FLIR_OE5_ARCHIVE"])
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8-sig"))
    spec_path = checked(archive / "REAL_SMOKE_SPEC.json", cfg["spec"])
    spec = json.loads(spec_path.read_text())
    freeze = json.loads(
        checked(archive / "OE5_INFERENCE_FREEZE.json", cfg["freeze"]).read_text()
    )
    runner = checked(
        archive / "run_real_smoke.py",
        freeze["implementation_sha256"]["run_real_smoke.py"],
    )
    for file, sha in spec["source_files_SHA256"].items():
        checked(Path(spec["source_root"]) / file, sha)
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(spec_path, args.out / spec_path.name)
    module_spec = importlib.util.spec_from_file_location(
        "frozen_semantic_smoke", runner
    )
    harness = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(harness)
    harness.OUT = args.out
    sys.path.insert(0, str(Path(spec["source_root"]) / "src"))
    import numpy as np
    import torch
    from panoptic_mining.models.panoptic_fcn import PanopticFCN

    fusion = None
    fused = []
    sample_spec = spec["samples"]
    with checked(Path(sample_spec["path"]), sample_spec["sha256"]).open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        samples = list(csv.DictReader(stream))
    if args.fusion_repository:
        source = subprocess.check_output(
            [
                "git",
                "-C",
                str(args.fusion_repository),
                "show",
                spec["source_commit"] + ":baseline/inference_panoptic_fcn.py",
            ]
        )
        fusion_file = args.out / "frozen_fusion.py"
        fusion_file.write_bytes(source)
        fs = importlib.util.spec_from_file_location("native_fusion", fusion_file)
        fusion = importlib.util.module_from_spec(fs)
        fs.loader.exec_module(fusion)
    original = PanopticFCN.forward
    n_forwards = n_calls = n_candidates = 0

    def observed(model, images):
        nonlocal n_forwards, n_calls, n_candidates
        output = original(model, images)
        n_forwards += 1
        for cls in range(output.thing_heatmap.shape[1]):
            # Use the pinned method defaults as a functional test, with no threshold fitting.
            masks = model.decode_instances(output, cls)
            n_calls += 1
            for score, mask in masks:
                if not (
                    0 <= score <= 1
                    and tuple(mask.shape) == tuple(output.mask_features.shape[-2:])
                    and torch.isfinite(mask).all().item()
                ):
                    raise ValueError("Invalid native candidate")
            n_candidates += len(masks)
        if fusion is not None:
            row = samples[n_forwards - 1]
            h, w = int(row["height"]), int(row["width"])

            # Supply the actual forward result already computed by the frozen native predictor.
            class CurrentOutput:
                num_stuff_classes = model.num_stuff_classes
                num_thing_classes = model.num_thing_classes
                decode_instances = model.decode_instances

                def __call__(self, inputs):
                    if inputs is not images:
                        raise ValueError("Batch mismatch")
                    return output

            pan = fusion.generate_panoptic_map(CurrentOutput(), images, h, w)
            if pan.dtype != np.uint32 or pan.shape != (h, w):
                raise ValueError("Invalid panoptic geometry or dtype")
            ids = np.unique(pan)
            if not all(
                int(i) < 3 or 3 <= int(i) // 1000 < 6 and int(i) % 1000 < 50
                for i in ids
            ):
                raise ValueError("Invalid encoded segment")
            path = args.out / f"sample-{n_forwards:02d}-panoptic.npy"
            np.save(path, pan, allow_pickle=False)
            fused.append(
                {
                    "occurrence_id": row["pair_id"],
                    "variant": row["variant"],
                    "input_sha256": row["image_sha256"],
                    "prediction": path.name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "shape": [h, w],
                    "visible_instance_segments": int((ids >= 3000).sum()),
                }
            )
        return output

    start = time.perf_counter()
    with patch.object(PanopticFCN, "forward", observed):
        receipt = harness.execute(args.arm)
    if not (n_forwards == 4 and n_calls == 12 and not receipt["test_used"]):
        raise ValueError("Incomplete development check")
    result = {
        "source_commit": spec["source_commit"],
        "arm": args.arm,
        "forwards": n_forwards,
        "class_calls": n_calls,
        "finite_candidate_masks": n_candidates,
        "wall_seconds": time.perf_counter() - start,
        "checkpoint_sha256": receipt["checkpoint_sha256"],
        "semantic_receipt": "inference_" + args.arm + "/INFERENCE_RECEIPT.json",
        "threshold_policy": "pinned native defaults",
        "instance_quality_measured": False,
        "panoptic_fusion": fusion is not None,
        "fused_outputs": fused,
    }
    (args.out / "decoder.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
