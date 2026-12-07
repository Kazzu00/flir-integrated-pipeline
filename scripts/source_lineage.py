"""Test the producer's one-based frame convention against archived original pixels."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("producer", "videos", "handoff", "output"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    rev = "50d5e41a4bd761b9cebcbb715d368737bf4598e8"
    config = json.loads(
        subprocess.check_output(
            ["git", "-C", str(args.producer), "show", rev + ":config/videos.json"]
        )
    )
    source = args.handoff / "source_to_consumer_handoff.csv"
    with source.open(encoding="utf-8-sig", newline="") as f:
        originals = [r for r in csv.DictReader(f) if r["variant"] == "original"]
    report = []
    video_hash = {}
    for row in originals:
        name = Path(row["source_member"]).stem
        m = re.fullmatch(r"(video\d+)_(\d+)_(\d+\.\d+)", name)
        if not m:
            raise ValueError("Unknown producer naming convention")
        video, number, _ = m.groups()
        src = args.videos / config[video]["archivo_original"]
        if video not in video_hash:
            video_hash[video] = sha(src)
        cap = cv2.VideoCapture(str(src))
        try:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(number) - 1):
                raise ValueError("Video seek failed")
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Video decode failed")
        finally:
            cap.release()
        archived = args.handoff / "views" / "original" / row["source_member_path"]
        if sha(archived) != row["image_sha256"]:
            raise ValueError("Original receipt mismatch")
        pixels = cv2.imdecode(np.fromfile(archived, np.uint8), cv2.IMREAD_COLOR)
        equal = np.array_equal(pixels, frame)
        report.append(
            {
                "occurrence_id": row["pair_id"],
                "source_video_id": video,
                "original_sha256": row["image_sha256"],
                "candidate_index_zero_based": int(number) - 1,
                "pixel_equality": bool(equal),
                "source_frame_index": int(number) - 1 if equal else None,
                "timestamp": None,
            }
        )
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(
            {
                "producer_commit": rev,
                "video_sha256": video_hash,
                "opencv": cv2.__version__,
                "handoff_sha256": sha(source),
                "matches": report,
            },
            f,
            indent=2,
        )
    print(
        "Exact decoded pixel matches:",
        sum(r["pixel_equality"] for r in report),
        "/",
        len(report),
    )


if __name__ == "__main__":
    main()
