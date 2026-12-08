"""Execute Laura's pinned cleaning stages on a bounded contiguous video clip."""

import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

from .contracts import match, records, require
from .runtime import command, execution, git_source, note, sha, worker_env, write

LAURA = "50d5e41a4bd761b9cebcbb715d368737bf4598e8"
NATIVE = "01facb17e363318191e4ae85e7907c899ee3d244"
WEIGHTS = ("raft-things.pth", "recurrent_flow_completion.pth", "ProPainter.pth")
WINNERS = {"HDEO_DDE_HAZE": "f2f", "HDEO_HAZE": "cvfsid", "HDEO_DDE": "puca"}
WINNER_STEPS = {"HDEO_DDE_HAZE": 5000, "HDEO_HAZE": 12000, "HDEO_DDE": 2000}
WORKER = Path(__file__).with_name("cleaning_worker.py")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest_path(config, key, base):
    loc = base / config[key]
    require(loc.is_file(), f"Missing {key}: {loc}")
    return match(loc, config[key + "_sha256"]).resolve()


def resources(section, names, base):
    missing = [
        f"{name}={section.get(name, '<unset>')}"
        for name in names
        if not section.get(name) or not (base / section[name]).exists()
    ]
    require(not missing, "Missing resources: " + ", ".join(missing))


def fingerprint(values):
    return hashlib.sha256(
        json.dumps(
            values, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def compatible(receipt, checkpoint_sha, signature):
    require(
        receipt.get("schema_version") == 1 and receipt.get("variant") == "denoised",
        "Expected a reviewed denoised checkpoint receipt",
    )
    require(
        receipt.get("checkpoint_sha256") == checkpoint_sha
        and receipt.get("panoptic_revision") == NATIVE,
        "Receipt does not bind this checkpoint and code revision",
    )
    require(
        receipt.get("cleaning_signature") == signature,
        f"Checkpoint receipt is for different cleaning weights or preprocessing; proposed signature is {signature}",
    )
    for key in ("source_size", "network_size"):
        shape = receipt.get(key)
        require(
            isinstance(shape, list)
            and len(shape) == 2
            and all(type(v) is int and v > 0 for v in shape),
            f"Missing or invalid checkpoint {key} [height,width]",
        )
    taxonomy = receipt.get("taxonomy")
    require(
        isinstance(taxonomy, dict)
        and set(taxonomy) == {"stuff", "things"}
        and all(
            isinstance(names, list)
            and len(names) == 3
            and all(isinstance(n, str) and n for n in names)
            for names in taxonomy.values()
        ),
        "Missing native taxonomy",
    )
    require(
        isinstance(receipt.get("evidence"), str) and receipt["evidence"].strip(),
        "Missing producer evidence",
    )


@contextmanager
def snapshot(repo, revision, parts=()):
    require(re.fullmatch(r"[0-9a-f]{40}", revision), "Expected a full Git commit SHA")
    with tempfile.TemporaryDirectory(prefix="flir-cleaning-") as temp:
        temp = Path(temp)
        archive = temp / "source.zip"
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "archive",
                "--format=zip",
                "-o",
                str(archive),
                revision,
                *parts,
            ],
            check=True,
        )
        source = temp / "src"
        shutil.unpack_archive(archive, source)
        yield source


def gpu_check(exe, indices, propainter):
    packages = "import imageio, imageio_ffmpeg, scipy, tqdm; " if propainter else ""
    script = (
        packages
        + "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)"
    )
    check = subprocess.run(
        [str(exe), "-c", script], text=True, capture_output=True, check=False
    )
    require(
        check.returncode == 0,
        "Cleaning CUDA environment could not be imported: " + check.stderr.strip(),
    )
    require(
        max(indices) < int(check.stdout.splitlines()[-1]),
        f"CUDA devices {indices} unavailable",
    )


def resolve(args):
    path = args.config.resolve()
    base = path.parent
    cfg = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    clip, laura = (cfg[k] for k in ("clip", "laura"))
    resources(clip, ("video",), base)
    resources(laura, ("repo", "python", "recipe"), base)
    recipe = digest_path(laura, "recipe", base)
    video = digest_path(clip, "video", base)
    require(re.fullmatch(r"video[1-9]\d*", clip["video_id"]), "Invalid native video_id")
    require(
        all(type(clip[k]) is int for k in ("first_frame", "count", "context"))
        and clip["count"] > 0
        and clip["first_frame"] >= clip["context"] >= 0,
        "Invalid clip window",
    )
    require(
        clip["count"] + 2 * clip["context"] <= 1000,
        "This adapter accepts bounded clips of at most 1000 frames",
    )
    settings = read(recipe)
    require(
        set(settings)
        >= {
            "hud_parameters",
            "inpaint_parameters",
            "dilation",
            "feather",
            "regime_threshold",
            "regime_max_fill",
        },
        "Cleaning recipe is incomplete",
    )
    require(
        type(settings["dilation"]) is int
        and settings["dilation"] >= 0
        and type(settings["feather"]) in (int, float)
        and math.isfinite(settings["feather"])
        and settings["feather"] >= 0,
        "Invalid native composite settings",
    )
    ready = {
        "clip": clip,
        "video": video,
        "laura": base / laura["repo"],
        "python": base / laura["python"],
        "recipe": settings,
        "recipe_sha256": sha(recipe),
        "config_sha256": sha(path),
        "video_sha256": clip["video_sha256"],
    }
    if args.stage == "masks":
        return ready
    if args.stage in ("hud", "run"):
        stage = cfg.get("propainter", {})
        resources(stage, ("repo", "weights_dir"), base)
        weights = {}
        require(
            (base / stage["weights_dir"]).is_dir(),
            "ProPainter weights_dir is not a directory",
        )
        for name in WEIGHTS:
            src = base / stage["weights_dir"] / name
            require(src.is_file(), f"Missing ProPainter weight: {src}")
            weights[name] = match(src, stage["weight_sha256"][name])
        minimum = int(settings["inpaint_parameters"]["neighbor_length"])
        required_context = max(
            1, minimum // 2, int(settings["inpaint_parameters"]["solapamiento_frames"])
        )
        require(
            clip["context"] >= required_context,
            f"The core requires {required_context} context frames on each side",
        )
        require(
            clip["count"] + 2 * clip["context"] >= minimum,
            "Clip too short for native ProPainter window",
        )
        gpu = stage["gpus"]
        require(
            isinstance(gpu, list)
            and gpu
            and all(type(i) is int and i >= 0 for i in gpu),
            "Invalid CUDA device list",
        )
        gpu_check(ready["python"], gpu, True)
        ready.update(
            propainter=base / stage["repo"],
            propainter_revision=stage["revision"],
            weights=weights,
            gpus=gpu,
        )
    if args.stage in ("denoise", "run"):
        models = cfg.get("denoisers", {})
        stage = cfg.get("denoise", {})
        require(
            stage.get("device") in ("cpu", "cuda") and type(stage.get("amp")) is bool,
            "Invalid denoising device or AMP",
        )
        require(
            type(stage.get("tile")) is int
            and type(stage.get("overlap")) is int
            and 0 <= stage["overlap"] < stage["tile"],
            "Invalid denoising tiles",
        )
        require(
            models and set(models) <= WINNERS.keys(),
            "Configure pinned checkpoints for the needed native regimes",
        )
        resources(
            {family: models[family].get("checkpoint") for family in models},
            models,
            base,
        )
        ready["models"] = {
            k: digest_path(v, "checkpoint", base) for k, v in models.items()
        }
        ready["denoise"] = {k: stage[k] for k in ("device", "amp", "tile", "overlap")}
        ready["denoise_hashes"] = {k: v["checkpoint_sha256"] for k, v in models.items()}
        if stage["device"] == "cuda":
            gpu_check(ready["python"], [0], False)
    if args.stage == "run":
        stage = cfg.get("panoptic", {})
        resources(stage, ("repo", "python", "checkpoint", "compatibility"), base)
        require(
            stage.get("device") in ("cpu", "cuda"),
            "Specify panoptic device cpu or cuda",
        )
        ready["panoptic"] = {
            **stage,
            "repo": base / stage["repo"],
            "python": base / stage["python"],
            "checkpoint": digest_path(stage, "checkpoint", base),
        }
        ready["compatibility"] = read(digest_path(stage, "compatibility", base))
        signature = signature_for(ready)
        compatible(ready["compatibility"], stage["checkpoint_sha256"], signature)
    return ready


def invoke(run, stage, python, data, native=None, verbose=False):
    request = run / f"{stage}.request.json"
    write(request, data)
    command(
        [python, WORKER, stage.split("-")[0], request],
        run / f"{stage}.log",
        env=worker_env(native),
        verbose=verbose,
    )


def image_records(folder, rows):
    actual = {path.name for path in folder.glob("*.png")}
    require(actual == {r["name"] for r in rows}, f"Frame coverage differs: {folder}")
    for row in rows:
        path = folder / row["name"]
        with Image.open(path) as im:
            im.load()
            require(
                im.size == (row["width"], row["height"]), f"Geometry differs: {path}"
            )
        yield sha(path)


def prepare(run, cfg, laura, verbose):
    clip = cfg["clip"]
    start = clip["first_frame"] - clip["context"]
    end = clip["first_frame"] + clip["count"] + clip["context"]
    video = run / "videos" / clip["video_id"]
    video.mkdir(parents=True)
    original = video / "frames_originales"
    receipt = run / "extraction.json"
    invoke(
        run,
        "extract",
        cfg["python"],
        {
            "video": str(cfg["video"]),
            "source_window": [start, end],
            "original": str(original),
            "receipt": str(receipt),
        },
        verbose=verbose,
    )
    extracted = read(receipt)
    settings = cfg["recipe"]
    native_config = {
        clip["video_id"]: {
            "extraccion": {"estado": "completada", "carpeta_salida": str(original)},
            "hud": {
                "parametros": settings["hud_parameters"],
                "limpieza": {
                    "parametros": inpainting(cfg)
                    if "gpus" in cfg
                    else settings["inpaint_parameters"]
                },
            },
        }
    }
    native_path = laura / "config/videos.json"
    write(native_path, native_config)
    command(
        [
            cfg["python"],
            laura / "scripts/detectar_regimen_hud.py",
            "carpeta",
            "--carpeta",
            original,
            "--video",
            clip["video_id"],
            "--paso",
            "1",
            "--workers",
            "1",
            "--umbral",
            str(settings["regime_threshold"]),
            "--max-relleno",
            str(settings["regime_max_fill"]),
            "--salida",
            run / "regimes.csv",
        ],
        run / "regime.log",
        cwd=laura,
        env=worker_env(),
        verbose=verbose,
    )
    command(
        [
            cfg["python"],
            laura / "scripts/segmentar_hud.py",
            "--video",
            clip["video_id"],
        ],
        run / "masks.log",
        cwd=laura,
        env=worker_env(),
        verbose=verbose,
    )
    rows = extracted["frames"]
    for row, digest in zip(
        rows, image_records(video / "mascaras_hud", rows), strict=True
    ):
        row["mask_sha256"] = digest
        row["target"] = (
            clip["first_frame"] <= row["index"] < clip["first_frame"] + clip["count"]
        )
    require(
        len(records(run / "regimes.csv")) == len(rows),
        "Native regime table coverage differs",
    )
    return {
        "source_sha256": cfg["video_sha256"],
        "source_window": [start, end],
        "video_id": clip["video_id"],
        "fps_nominal": extracted["nominal_fps"],
        "original": str(original),
        "masks": str(video / "mascaras_hud"),
        "regimes": str(run / "regimes.csv"),
        "regime_sha256": sha(run / "regimes.csv"),
        "frames": rows,
    }


def inpainting(cfg):
    return {
        **cfg["recipe"]["inpaint_parameters"],
        "gpus": cfg["gpus"],
        "eliminar_temporales": False,
    }


def fill(run, cfg, laura, receipt, verbose):
    settings = cfg["recipe"]
    with snapshot(cfg["propainter"], cfg["propainter_revision"]) as native:
        (native / "weights").mkdir(exist_ok=True)
        require(
            (native / "inference_propainter.py").is_file(),
            "Missing native ProPainter entrypoint",
        )
        for name, src in cfg["weights"].items():
            shutil.copy2(src, native / "weights" / name)
        hud = laura / "scripts/limpiar_hud.py"
        # Set only component locations. All inference/blocks remain native.
        command(
            [
                cfg["python"],
                "-c",
                (
                    "import runpy,sys; p,src,vid=sys.argv[1:]; m=runpy.run_path(p); "
                    "from pathlib import Path; g=m['main'].__globals__; "
                    "g.update(RUTA_PROPAINTER=Path(src),RUTA_INFERENCIA=Path(src)/'inference_propainter.py'); "
                    "sys.argv=[p,'--video',vid]; m['main']()"
                ),
                hud,
                native,
                receipt["video_id"],
            ],
            run / "inpaint.log",
            cwd=laura,
            env=worker_env(),
            verbose=verbose,
        )
    filled = Path(receipt["original"]).parent / "frames_sin_hud"
    comp = run / "nohud"
    invoke(
        run,
        "composite",
        cfg["python"],
        {
            **receipt,
            "laura": str(laura),
            "filled": str(filled),
            "output": str(comp),
            "dilation": settings["dilation"],
            "feather": settings["feather"],
        },
        verbose=verbose,
    )
    for row, digest in zip(
        receipt["frames"],
        image_records(comp / "images", receipt["frames"]),
        strict=True,
    ):
        row["nohud_sha256"] = digest
    provenance = {
        "laura_revision": LAURA,
        "recipe_sha256": cfg["recipe_sha256"],
        "propainter_revision": cfg["propainter_revision"],
        "propainter_weights": {k: sha(p) for k, p in sorted(cfg["weights"].items())},
    }
    return {
        **receipt,
        "filled": str(filled),
        "nohud": str(comp / "images"),
        "profile": provenance,
    }


def signature_for(cfg):
    return fingerprint(
        {
            "hud": {
                "laura_revision": LAURA,
                "recipe_sha256": cfg["recipe_sha256"],
                "propainter_revision": cfg["propainter_revision"],
                "propainter_weights": {
                    k: sha(p) for k, p in sorted(cfg["weights"].items())
                },
            },
            "denoising": cfg["denoise"],
            "denoisers": cfg["denoise_hashes"],
        }
    )


def prior_receipt(path, cfg):
    from .console import verify_report

    manifest = verify_report(path)
    require(
        manifest["operation"] == "cleaning-hud",
        "Expected a successful cleaning hud run",
    )
    receipt = read(path / "hud.json")
    require(
        receipt["profile"]["recipe_sha256"] == cfg["recipe_sha256"]
        and receipt["profile"]["laura_revision"] == LAURA
        and receipt["source_sha256"] == cfg["video_sha256"]
        and receipt["source_window"]
        == [
            cfg["clip"]["first_frame"] - cfg["clip"]["context"],
            cfg["clip"]["first_frame"] + cfg["clip"]["count"] + cfg["clip"]["context"],
        ],
        "Prior HUD recipe, video identity or window differs",
    )
    return receipt


def denoised(run, cfg, laura, receipt, verbose):
    rows = receipt["frames"]
    targets = [r for r in rows if r["target"]]
    file = Path(receipt["regimes"])
    match(file, receipt["regime_sha256"])
    regime = {int(r["frame"]) - 1: r for r in records(file)}
    require(set(regime) == {r["index"] for r in rows}, "Regime indices differ")
    by_index = {r["index"]: r for r in rows}
    for r in rows:
        for field, key in (
            ("original", "sha256"),
            ("masks", "mask_sha256"),
            ("nohud", "nohud_sha256"),
        ):
            match(Path(receipt[field]) / r["name"], r[key])
    groups = {family: [] for family in WINNERS}
    for row in targets:
        regime_row = regime[row["index"]]
        family = regime_row["regimen"]
        require(
            family in WINNERS,
            f"Frame {row['index']}: unknown or unsupported native regime {family}",
        )
        require(
            family in cfg["models"],
            f"Missing winning checkpoint for measured regime {family}",
        )
        require(
            regime_row["origen"] == "leido",
            f"Frame {row['index']}: native regime is temporally filled; no direct routing evidence",
        )
        if WINNERS[family] == "f2f":
            require(
                all(
                    row["index"] + d in by_index
                    and regime[row["index"] + d]["regimen"] == family
                    for d in (-1, 1)
                ),
                "Frame2Frame requires same-regime neighbors on both sides",
            )
        row["regime"] = family
        groups[family].append(row)
    native_cfg = laura / "config/videos.json"
    write(
        native_cfg,
        {
            receipt["video_id"]: {
                "extraccion": {"carpeta_salida": receipt["original"]},
                "hud": {
                    "carpeta_salida": receipt["masks"],
                    "limpieza": {"carpeta_salida": receipt["filled"]},
                },
            }
        },
    )
    output = run / "denoised"
    output.mkdir()
    for family, selected in groups.items():
        if not selected:
            continue
        listing = run / f"{family}.csv"
        with listing.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["imagen", "video", "frame"])
            writer.writerows(
                (r["name"], receipt["video_id"], r["index"] + 1) for r in selected
            )
        location = output / family
        invoke(
            run,
            f"denoise-{family}",
            cfg["python"],
            {
                "laura": str(laura),
                "checkpoint": str(
                    match(cfg["models"][family], cfg["denoise_hashes"][family])
                ),
                "method": WINNERS[family],
                "step": WINNER_STEPS[family],
                "selection": str(listing),
                "input": receipt["nohud"],
                "output": str(location),
                **cfg["denoise"],
            },
            verbose=verbose,
        )
        native = read(location / "inferencia.json")
        require(
            native["metodo"] == WINNERS[family] and native["vecinos_faltantes"] == 0,
            f"Unexpected native inference or substituted temporal neighbor: {family}",
        )
        if family == "HDEO_DDE_HAZE":
            corrected = output / (family + "-ycolor")
            command(
                [
                    cfg["python"],
                    laura / "scripts/color_original.py",
                    "--entrada",
                    receipt["nohud"],
                    "--base",
                    location,
                    "--salida",
                    corrected,
                ],
                run / "color.log",
                cwd=laura,
                env=worker_env(),
                verbose=verbose,
            )
            location = corrected
        for row, digest in zip(
            selected, image_records(location, selected), strict=True
        ):
            row.update(denoised=str(location / row["name"]), denoised_sha256=digest)
    return targets


def main(args):
    if args.verbose and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    cfg = resolve(args)
    prior = (
        prior_receipt(args.hud_run.resolve(), cfg) if args.stage == "denoise" else None
    )
    if args.dry_run:
        note("cleaning", f"Validated mounted resources for {args.stage}")
        return
    with execution(
        args.output or Path("artifacts"),
        "cleaning-" + args.stage,
        {
            "config_sha256": cfg["config_sha256"],
            "laura_revision": LAURA,
            "clip": cfg["clip"],
            "recipe_sha256": cfg["recipe_sha256"],
        },
    ) as (run, report):
        with snapshot(
            cfg["laura"],
            LAURA,
            ("scripts", "config/plantillas_hud.npz", "config/denoising/ganadores.json"),
        ) as native:
            if prior is None:
                note(
                    "masks",
                    "Extracting contiguous frames and decoding the original HUD",
                )
                receipt = prepare(run, cfg, native, args.verbose)
                write(run / "masks.json", receipt)
                report["frames_segmented"] = len(receipt["frames"])
                if args.stage == "masks":
                    return
                note(
                    "hud",
                    "Running native ProPainter and composing at source resolution",
                )
                receipt = fill(run, cfg, native, receipt, args.verbose)
                write(run / "hud.json", receipt)
                if args.stage == "hud":
                    return
            else:
                receipt = prior
            note("denoise", "Running the native checkpoint for each measured regime")
            rows = denoised(run, cfg, native, receipt, args.verbose)
            write(run / "denoised.json", rows)
            report["frames_denoised"] = len(rows)
        if args.stage == "run":
            pan = cfg["panoptic"]
            with git_source(pan["repo"], NATIVE) as native:
                invoke(
                    run,
                    "panoptic",
                    pan["python"],
                    {
                        "native": str(native),
                        "device": pan["device"],
                        "checkpoint": str(pan["checkpoint"]),
                        "checkpoint_sha256": pan["checkpoint_sha256"],
                        "compatibility": cfg["compatibility"],
                        "frames": rows,
                        "output": str(run / "panoptic_maps"),
                    },
                    native=native,
                    verbose=args.verbose,
                )
            report.update(
                panoptic_maps=len(rows),
                cleaning_signature=signature_for(cfg),
                evaluation_performed=False,
            )
