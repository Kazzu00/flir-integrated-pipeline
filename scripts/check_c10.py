"""Verify the archived fixed-test C10 candidate against checkpoint test identity, without fitting."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from flir_integrated.contracts import match, read_json, records, require


def check(folder, native):
    files = {}
    for line in (
        (folder / "checksums.sha256").read_text(encoding="utf-8-sig").splitlines()
    ):
        sha, name = line.split(maxsplit=1)
        files[name.strip().replace("\\", "/")] = sha

    def checked(name):
        return match(folder / name, files[name])

    atoms = records(checked("candidate/C10/development_atomic_assignments.csv"))
    occ = records(checked("candidate/C10/development_occurrences.csv"))
    members = records(checked("candidate/C10/development_content_memberships.csv"))
    solver = read_json(checked("candidate/C10/solver.json"))
    groups = defaultdict(set)
    lookup = {}
    for r in atoms:
        require(
            r["content_id"] not in lookup and r["new_split"] in {"train", "val"},
            "Invalid C10 atom",
        )
        lookup[r["content_id"]] = r["new_split"]
        groups[r["group_id"]].add(r["new_split"])
    require(all(len(v) == 1 for v in groups.values()), "C10 group crosses splits")
    require(
        len(members) == len(lookup)
        and {r["content_id"]: r["membership_set"] for r in members} == lookup,
        "C10 content manifest differs",
    )
    require(
        len({r["frame_id"] for r in occ}) == len(occ)
        and {r["content_id"] for r in occ} == lookup.keys(),
        "Occurrence coverage differs",
    )
    require(
        all(lookup[r["content_id"]] == r["new_split"] for r in occ),
        "Occurrence split differs",
    )
    test = {r["content_id"] for r in records(native) if r["split"] == "test"}
    require(
        test and not test.intersection(lookup),
        "C10 development intersects protected test",
    )
    tech = read_json(checked("C10_TECHNICAL_IDENTITY.json"))["metadata"]
    reduction = read_json(checked("C10_REDUCTION_PROVENANCE.json"))
    return {
        "identity": {
            k: tech[k]
            for k in (
                "dataset_id",
                "feature_space_id",
                "reduction_space_id",
                "clustering_space_id",
            )
        },
        "model": reduction["model_id"],
        "revision": reduction["resolved_model_revision"],
        "reduction": reduction["config"],
        "clustering": tech["effective_parameters"],
        "solver": solver,
        "unique_groups": len(groups),
        "unique_contents": len(lookup),
        "occurrences": len(occ),
        "occurrence_splits": dict(Counter(r["new_split"] for r in occ)),
        "group_splits": dict(Counter(next(iter(v)) for v in groups.values())),
        "protected_overlap": 0,
        "protected_contents": len(test),
        "residual_archived": records(checked("tables/leakage_policy_comparison.csv")),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("checkpoint_manifest", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = check(args.folder, args.checkpoint_manifest)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2)
