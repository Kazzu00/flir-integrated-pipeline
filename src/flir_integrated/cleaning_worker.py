"""Native-code bridge for extraction, compositing and cleaned-frame inference."""

import argparse
import json
import math
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flir_integrated.runtime import sha, write


def extract(request):
    import cv2

    start, stop = request["source_window"]
    target = Path(request["original"])
    target.mkdir()
    cap = cv2.VideoCapture(request["video"])
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video cannot be opened with a valid nominal FPS")
        if start and (
            not cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != start
        ):
            raise ValueError(
                "Video backend cannot seek to the requested starting frame"
            )
        rows = []
        for index in range(start, stop):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Failed to decode source frame {index}")
            name = f"frame_{index + 1:08d}.png"
            dest = target / name
            if not cv2.imwrite(str(dest), frame, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
                raise OSError(f"Cannot write {dest}")
            rows.append(
                {
                    "index": index,
                    "name": name,
                    "sha256": sha(dest),
                    "height": frame.shape[0],
                    "width": frame.shape[1],
                }
            )
        write(
            Path(request["receipt"]),
            {
                "nominal_fps": fps,
                "frames": rows,
                "opencv": cv2.__version__,
                "timestamp_source": "unavailable",
            },
        )
    finally:
        cap.release()


def composite(request):
    sys.path.insert(0, str(Path(request["laura"]) / "scripts"))
    from construir_dataset_sin_hud import procesar

    orig, masks, fill = (Path(request[k]) for k in ("original", "masks", "filled"))
    dest = Path(request["output"])
    (dest / "images").mkdir(parents=True)
    indexes = [
        {r["index"] + 1: str(base / r["name"]) for r in request["frames"]}
        for base in (orig, masks, fill)
    ]
    for row in request["frames"]:
        index, name = row["index"] + 1, row["name"]
        result = procesar(
            {
                "fila": {"imagen": name, "frame": index},
                "img_original": str(orig / name),
                "idx_orig": indexes[0],
                "idx_mask": indexes[1],
                "idx_sin": indexes[2],
                "modo": "compuesto",
                "verificar": False,
                "salida": str(dest),
                "dilatar_mascara": request["dilation"],
                "suavizar_borde": request["feather"],
            }
        )
        if result["estado"] != "OK":
            raise ValueError(f"Native composite failed for {name}: {result['estado']}")


def denoise(request):
    import torch

    native = Path(request["laura"]) / "scripts/denoising.py"
    load = torch.load

    def weights_only(*args, **kwargs):
        kwargs["weights_only"] = True
        return load(*args, **kwargs)

    with patch.object(torch, "load", weights_only):
        checkpoint = torch.load(request["checkpoint"], map_location="cpu")
        if (
            checkpoint["metodo"] != request["method"]
            or checkpoint["paso"] != request["step"]
            or "modelo" not in checkpoint
        ):
            raise ValueError(
                "Denoiser checkpoint does not match the selected native winner"
            )
        args = [
            "inferir",
            "--checkpoint",
            request["checkpoint"],
            "--lista",
            request["selection"],
            "--entrada",
            request["input"],
            "--salida",
            request["output"],
            "--vecinos",
            "compuesto",
            "--tile",
            str(request["tile"]),
            "--overlap",
            str(request["overlap"]),
        ]
        if request["amp"]:
            args.append("--amp")
        if request["device"] == "cpu":
            args.append("--cpu")
        sys.path.insert(0, str(native.parent))
        with patch.object(sys, "argv", [str(native), *args]):
            runpy.run_path(str(native), run_name="__main__")


def panoptic(request):
    import numpy as np

    from flir_integrated.panoptic_worker import model_functions

    checkpoint = Path(request["checkpoint"])
    if sha(checkpoint) != request["checkpoint_sha256"]:
        raise ValueError("Panoptic checkpoint SHA-256 differs")
    predict, taxonomy, model = model_functions(
        Path(request["native"]), checkpoint, request["device"]
    )
    binding = request["compatibility"]
    if (
        list(model.image_size) != binding["network_size"]
        or taxonomy != binding["taxonomy"]
    ):
        raise ValueError(
            "Panoptic checkpoint disagrees with the reviewed network geometry or taxonomy"
        )
    if any(
        [r["height"], r["width"]] != binding["source_size"] for r in request["frames"]
    ):
        raise ValueError(
            "Cleaned frame geometry differs from the reviewed panoptic input"
        )
    output = Path(request["output"])
    output.mkdir()
    results = []
    for r in request["frames"]:
        image = Path(r["denoised"])
        if sha(image) != r["denoised_sha256"]:
            raise ValueError("Denoised input digest differs")
        mask, shape = predict(image)
        if (
            mask.shape != shape
            or shape != (r["height"], r["width"])
            or mask.dtype != np.uint32
        ):
            raise ValueError("Unexpected native panoptic geometry or dtype")
        ids = np.unique(mask)
        if not all(
            int(i) < 3 or 3 <= int(i) // 1000 < 6 and int(i) % 1000 < 50 for i in ids
        ):
            raise ValueError("Unexpected native panoptic segment ID")
        dest = output / (image.stem + ".npy")
        np.save(dest, mask, allow_pickle=False)
        results.append({**r, "panoptic": str(dest), "panoptic_sha256": sha(dest)})
    write(output / "predictions.json", results)
    write(output / "taxonomy.json", taxonomy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["extract", "composite", "denoise", "panoptic"]
    )
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    {
        "extract": extract,
        "composite": composite,
        "denoise": denoise,
        "panoptic": panoptic,
    }[args.stage](request)


if __name__ == "__main__":
    main()
