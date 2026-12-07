"""Generate private, thesis-scale figures only from a verified run and the delivery audit."""

import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from PIL import Image

from flir_integrated.contracts import match, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("delivery_audit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--integrated", type=Path, required=True)
    args = parser.parse_args()
    run = args.run
    receipt = json.loads((run / "RUN_MANIFEST.json").read_text())
    require(receipt["state"] == "VERIFIED", "Unverified run")
    for name in (
        "development_manifest.json",
        "prediction_manifest.json",
        "oe4_verified.csv",
    ):
        match(run / name, receipt["outputs"][name])
    args.output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update(
        {"font.size": 10, "font.family": "DejaVu Sans", "pdf.fonttype": 42}
    )

    def save(fig, slug):
        for ext in ("pdf", "png"):
            fig.savefig(
                args.output / f"{slug}.{ext}",
                dpi=320,
                bbox_inches="tight",
                pad_inches=0.16,
            )
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for y, title, blocks in [
        (
            0.71,
            "Development",
            [
                "Source frames\n+ HUD regime",
                "Variant receipts\n+ parent identity",
                "Groups + MILP\nprotected test",
                "Frozen manifests\n+ evaluation",
            ],
        ),
        (
            0.22,
            "Inference",
            [
                "Fixed input\n+ regime",
                "Recorded\npreprocessing",
                "Checkpoint\n+ class schema",
                "Predictions\n+ receipt",
            ],
        ),
    ]:
        ax.text(0.01, y + 0.19, title, weight="bold", color="#154457")
        for i, block in enumerate(blocks):
            x = 0.115 + 0.255 * i
            ax.text(
                x,
                y,
                block,
                ha="center",
                va="center",
                bbox={"boxstyle": "round,pad=.48", "fc": "#eef4f3", "ec": "#38706b"},
            )
            if i < 3:
                ax.annotate(
                    "",
                    xy=(x + 0.16, y),
                    xytext=(x + 0.095, y),
                    arrowprops={"arrowstyle": "->", "color": "#38505d"},
                )
    fig.suptitle(
        "Conceptual architecture of the FLIR study", x=0.12, ha="left", weight="bold"
    )
    save(fig, "01_architecture")

    rows = json.loads((run / "development_manifest.json").read_text())
    preds = json.loads((run / "prediction_manifest.json").read_text())
    # The archived protocol selected the first train and validation pairs before prediction.
    first = min(
        p["occurrence_id"]
        for p in preds
        if any(
            r["occurrence_id"] == p["occurrence_id"] and r["split"] == "train"
            for r in rows
        )
    )
    selected = {r["image_variant"]: r for r in rows if r["occurrence_id"] == first}
    root = Path(os.environ["FLIR_HANDOFF"]) / "views"
    fig, grid = plt.subplots(2, 3, figsize=(8.6, 4.4), layout="constrained")
    axes = grid.flatten()
    for ax, v, title in zip(
        axes[:2], ["original", "nohud"], ["Original", "No HUD"], strict=True
    ):
        r = selected[v]
        with Image.open(
            match(root / r["processed_image_path"], r["processed_sha256"])
        ) as im:
            ax.imshow(im)
        ax.set_title(title)
    p = next(
        x
        for x in preds
        if x["occurrence_id"] == first
        and x["image_variant"] == "nohud"
        and Path(x["prediction_path"]).parent.name == "inference_A"
    )
    with Image.open(match(p["prediction_path"], p["prediction_sha256"])) as im:
        axes[2].imshow(
            im, cmap=ListedColormap(["#147d9a", "#dc9b58", "#ecebe7"]), vmin=0, vmax=2
        )
    axes[2].set_title("Checkpoint A · semantic map")
    joined = json.loads(args.integrated.read_text())
    fused = next(
        r
        for r in joined
        if r["arm"] == "A"
        and r["occurrence_id"] == first
        and r["image_variant"] == "nohud"
    )
    pan = np.load(
        match(Path(fused["prediction_path"]), fused["prediction_sha256"]),
        allow_pickle=False,
    )
    visible = np.unique(pan[pan >= 3000])
    seg = np.zeros_like(pan)
    for i, v in enumerate(visible, 1):
        seg[pan == v] = i
    axes[3].imshow(seg, cmap="viridis", interpolation="nearest")
    axes[3].set_title("Visible instance identifiers")
    display = pan.copy()
    for i, v in enumerate(visible, 3):
        display[pan == v] = i
    axes[4].imshow(
        display,
        cmap=ListedColormap(
            ["#147d9a", "#dc9b58", "#ecebe7", "#803d57", "#249769", "#755fa5"]
        ),
        vmin=0,
        vmax=5,
        interpolation="nearest",
    )
    axes[4].set_title("Native panoptic fusion")
    axes[5].text(
        0.02,
        0.7,
        "One original / no-HUD pair\n"
        "Proposed training split\n"
        "Checkpoint A ? epoch 150\n"
        f"{len(visible)} visible instance segments",
        va="center",
        fontsize=10,
    )
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Retrospective development example ? private", fontweight="bold")
    save(fig, "02_paired_panoptic_example")

    fig, ax = plt.subplots(figsize=(8.6, 2.5))
    ax.axis("off")
    boxes = [
        ("Original content", selected["original"]["content_id"][:14]),
        ("No-HUD content", selected["nohud"]["content_id"][:14]),
        ("Semantic map", p["prediction_sha256"][:14]),
    ]
    for i, (label, val) in enumerate(boxes):
        x = 0.15 + 0.35 * i
        ax.text(
            x,
            0.58,
            label + "\n" + val,
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=.65", "fc": "#edf3f4", "ec": "#537b80"},
        )
        if i < 2:
            ax.annotate(
                "",
                xy=(x + 0.25, 0.58),
                xytext=(x + 0.12, 0.58),
                arrowprops={"arrowstyle": "->"},
            )
    ax.text(
        0.5,
        0.15,
        "One verified pair · same dimensions and annotation bytes · proposed training group",
        ha="center",
    )
    fig.suptitle(
        "Lineage for the development example · SHA-256 prefixes", weight="bold"
    )
    save(fig, "03_lineage")

    with (run / "oe4_verified.csv").open() as stream:
        cells = [r for r in csv.DictReader(stream) if r["cohort"] == "five_class_macro"]
    fig, axes = plt.subplots(
        1, 2, figsize=(7.7, 3.3), sharey=True, layout="constrained"
    )
    for ax, metric in zip(axes, ["recall", "map50"], strict=True):
        for treatment, color, offset in [
            ("AUG_ON", "#207876", -0.16),
            ("AUG_OFF", "#d09050", 0.16),
        ]:
            lookup = {
                r["policy"].lower(): float(r[metric])
                for r in cells
                if r["treatment"] == treatment
            }
            ax.bar(
                [i + offset for i in range(3)],
                [lookup[s] for s in ("historica", "aleatoria", "c10")],
                0.30,
                label=treatment,
                color=color,
            )
        ax.set_xticks(range(3), ["Historical", "Random", "C10"])
        ax.set_title({"recall": "Recall", "map50": "mAP@50"}[metric])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Five-class macro score")
    axes[1].legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2
    )
    fig.suptitle("Archived OE4 · common 372-frame test · one seed", weight="bold")
    save(fig, "04_oe4_common_test")

    delivery = json.loads(args.delivery_audit.read_text())
    status = next(r for r in delivery if r["variant"] == "03_Sin_Ruido")[
        "historical_identity_status"
    ]
    fig, ax = plt.subplots(figsize=(6.4, 2.3), layout="constrained")
    labels = {
        "NOMINAL_ONLY_NOT_VERIFIED": "Nominal match only",
        "UNMAPPED_NOT_VERIFIED": "Unmapped",
    }
    bars = ax.barh(
        [labels[k] for k in status], list(status.values()), color=["#447984", "#bb8357"]
    )
    ax.bar_label(bars, padding=4)
    ax.set_xlim(0, max(status.values()) * 1.15)
    ax.set_xlabel("Denoised occurrences")
    ax.set_title("Transfer to historical FAC identities remains unverified", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "05_identity_limitations")


if __name__ == "__main__":
    main()
