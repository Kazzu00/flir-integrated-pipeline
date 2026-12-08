"""Isolated adapter for the pinned Manuela model and temporal frame extraction."""

import argparse
import importlib.util
import math
from pathlib import Path
from unittest.mock import patch

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flir_integrated.runtime import execution, note, sha, write


def frames(path, output, fps, limit):
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(rate) or rate <= 0:
            raise ValueError(
                f"Cannot decode video or determine its nominal frame rate: {path}"
            )
        if fps and fps > rate:
            raise ValueError(f"Sampling rate {fps} exceeds nominal source rate {rate}")
        output.mkdir()
        frame_number = 0
        selected = 0
        while not limit or selected < limit:
            ok, frame = cap.read()
            if not ok:
                break
            if not fps or frame_number / rate + 1e-9 >= selected / fps:
                dest = output / f"frame-{frame_number:08d}.png"
                if not cv2.imwrite(str(dest), frame):
                    raise OSError(f"Cannot write {dest}")
                selected += 1
                yield dest, frame_number
            frame_number += 1
        if not selected:
            raise ValueError(f"No decodable frames: {path}")
    finally:
        cap.release()


def model_functions(source, checkpoint, device):
    import torch
    from panoptic_mining.data.torch_dataset import DEFAULT_CLASS_SPLIT
    from panoptic_mining.inference import load_image_like_training, load_model

    torch.manual_seed(0)
    if device == "cpu":
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
    elif not torch.cuda.is_available():
        raise ValueError("CUDA requested; torch.cuda.is_available() returned false")
    torch_load = torch.load

    def weights_only(*args, **kwargs):
        kwargs["weights_only"] = True
        return torch_load(*args, **kwargs)

    with patch.object(torch, "load", weights_only):
        model = load_model(checkpoint, device=device)
    spec = importlib.util.spec_from_file_location(
        "flir_native_fusion", source / "baseline/inference_panoptic_fcn.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    taxonomy = {
        "stuff": list(DEFAULT_CLASS_SPLIT.stuff_class_names),
        "things": list(DEFAULT_CLASS_SPLIT.thing_class_names),
    }

    def predict(image):
        tensor, (h, w) = load_image_like_training(image, model.image_size)
        return module.generate_panoptic_map(model, tensor.to(device), h, w), (h, w)

    return predict, taxonomy, model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["extract", "infer"])
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--kind", required=True, choices=["image", "video"])
    p.add_argument("--sampling-fps", type=float)
    p.add_argument("--max-frames", type=int)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--checkpoint-sha256")
    p.add_argument("--source", type=Path)
    p.add_argument("--revision")
    p.add_argument("--variant")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    with execution(
        args.output,
        args.stage,
        {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k != "source"
        },
    ) as (out, report):
        digest = sha(args.input)
        if args.stage == "infer":
            import numpy as np

            if sha(args.checkpoint) != args.checkpoint_sha256:
                raise ValueError("Checkpoint SHA-256 differs")
            predict, taxonomy, _ = model_functions(
                args.source, args.checkpoint, args.device
            )
            maps = out / "panoptic_maps"
            maps.mkdir()
            write(out / "taxonomy.json", taxonomy)
        images = (
            frames(args.input, out / "frames", args.sampling_fps, args.max_frames)
            if args.kind == "video"
            else [(args.input, None)]
        )
        records = []
        progress = out / "progress.log"
        for image, frame_idx in images:
            row = {
                "input_sha256": digest,
                "source_frame_index": frame_idx,
                "image_sha256": sha(image),
                "image": image.relative_to(out).as_posix()
                if args.kind == "video"
                else str(image),
            }
            if args.stage == "infer":
                pan, (h, w) = predict(image)
                if pan.shape != (h, w) or pan.dtype != np.uint32:
                    raise ValueError("Unexpected native panoptic encoding")
                dest = maps / f"{len(records) + 1:06d}.npy"
                np.save(dest, pan, allow_pickle=False)
                row.update(
                    prediction=dest.relative_to(out).as_posix(),
                    prediction_sha256=sha(dest),
                    height=h,
                    width=w,
                    visible_instance_segments=int((np.unique(pan) >= 3000).sum()),
                )
            records.append(row)
            status = f"{len(records)} frame(s) processed"
            with progress.open("a", encoding="utf-8") as stream:
                print(status, file=stream)
            note(args.stage, status)
        write(
            out / "predictions.json" if args.stage == "infer" else out / "frames.json",
            records,
        )
        report.update(
            processed_frames=len(records),
            failed_frames=0,
            ground_truth_evaluated=False,
            cleaning_applied=False,
            checkpoint_sha256=args.checkpoint_sha256,
            native_revision=args.revision,
        )


if __name__ == "__main__":
    main()
