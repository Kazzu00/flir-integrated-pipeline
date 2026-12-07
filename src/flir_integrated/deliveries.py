"""Audit the three frozen delivery ZIPs without extracting images or consulting test labels."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from .contracts import digest, match, records, require


def inspect_delivery(archive, sha, native_test):
    match(archive, sha)
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        require(len(names) == len(set(names)), "Duplicate ZIP member")
        [member] = [
            n for n in names if n.count("/") == 1 and n.endswith("/memberships.csv")
        ]
        parent = member.split("/")[0]
        raw = z.read(member)
        require(
            hashlib.sha256(raw).hexdigest() == digest(archive.parent / member),
            "Published and local memberships differ",
        )
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
        require(
            rows and len({r["occurrence_id"] for r in rows}) == len(rows),
            "Occurrence collision",
        )
        by_content, by_group = defaultdict(set), defaultdict(set)
        protected = set()
        for r in rows:
            require(r["split"] in {"train", "val", "test"}, "Unknown split")
            with z.open(parent + "/" + r["image_path"]) as stream:
                sha_image = hashlib.file_digest(stream, "sha256").hexdigest()
            require(
                sha_image == r["image_sha256"] == r["content_id"],
                "Image identity mismatch",
            )
            by_content[sha_image].add(r["split"])
            if r.get("group_id"):
                by_group[r["group_id"]].add(r["split"])
            if r["split"] == "test":
                protected.add(sha_image)
        group_crossings = sum(len(v) > 1 for v in by_group.values())
        content_crossings = sum(len(v) > 1 for v in by_content.values())
        if parent == "03_Sin_Ruido":
            require(
                group_crossings == content_crossings == 0,
                "Denoised group policy violated",
            )
        if parent == "01_Historico":
            require(
                protected == native_test,
                "Historical test and native checkpoint test differ",
            )
        return {
            "variant": parent,
            "archive_sha256": sha,
            "membership_sha256": hashlib.sha256(raw).hexdigest(),
            "occurrences": len(rows),
            "unique_contents": len(by_content),
            "splits": dict(Counter(r["split"] for r in rows)),
            "label_available": dict(Counter(r["label_available"] for r in rows)),
            "groups": len(by_group),
            "cross_split_groups": group_crossings,
            "cross_split_contents": content_crossings,
            "native_test_exact_content_overlap": len(native_test & protected),
            "historical_identity_status": dict(
                Counter(
                    r["historical_correspondence_status"]
                    for r in rows
                    if "historical_correspondence_status" in r
                )
            ),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("native_manifest", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    native_test = {
        r["content_id"] for r in records(args.native_manifest) if r["split"] == "test"
    }
    require(native_test, "Empty native test")
    receipts = (
        (args.root / "SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines()
    )
    require(len(receipts) == 3, "Expected three frozen delivery ZIPs")
    result = []
    for line in receipts:
        sha, name = line.split()
        require(Path(name).name == name, "Expected archive basename")
        result.append(inspect_delivery(args.root / name, sha, native_test))
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2)
    print(
        json.dumps(
            [
                {
                    k: r[k]
                    for k in (
                        "variant",
                        "occurrences",
                        "cross_split_contents",
                        "cross_split_groups",
                    )
                }
                for r in result
            ]
        )
    )


if __name__ == "__main__":
    main()
