"""Console interface for the three FLIR workflows."""

import argparse
import importlib.metadata
import json
import math
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from . import cli
from .reproduction import reproduce, validated_inputs
from .runtime import command, execution, git_source, note, sha, worker_env

ROOT = Path(__file__).resolve().parents[2]
PINS = tomllib.loads((ROOT / "configs/components.toml").read_text(encoding="utf-8"))
# Frozen S1-0 revision: only for the byte-level scientific replay.
NATIVE = PINS["panoptic"]["revision"]
# Final revision (C10 partition, ResNet-50 COCO): inference and development stages.
FINAL = PINS["panoptic"]["final_revision"]
JORGE = PINS["partitioning"]["revision"]
DEVELOPMENT = {
    "grouping extract": ("jorge", ("features", "extract")),
    "grouping cluster": ("jorge", ("clustering", "compare")),
    "splitting build": ("jorge", ("splitting", "build")),
    "splitting fixed-test": ("jorge", ("splitting", "fixed-test-train-val")),
    "splitting verify": ("jorge", ("splitting", "verify-fixed-test-train-val")),
    "panoptic prepare": ("manuela", ("scripts/build_split_from_csv.py",)),
    "panoptic evaluate": ("manuela", ("evaluate", "panoptic-quality")),
}
PATHS = {
    "input",
    "output",
    "checkpoint",
    "panoptic_repo",
    "jorge_repo",
    "python",
    "cleaning_repo",
    "videos",
    "archive",
    "handoff",
    "payload",
    "oe4",
    "reference",
}
REPRO_PATHS = (
    "archive",
    "handoff",
    "payload",
    "oe4",
    "reference",
    "cleaning_repo",
    "videos",
    "panoptic_repo",
    "python",
)


def config(args):
    path = args.config
    cfg = tomllib.loads(path.read_text(encoding="utf-8-sig")) if path else {}
    if extra := cfg.keys() - (
        PATHS
        | {
            "kind",
            "variant",
            "device",
            "sampling_fps",
            "max_frames",
            "checkpoint_sha256",
            "freeze_sha256",
            "spec_sha256",
            "handoff_sha256",
            "oe4_receipt_sha256",
            "reference_sha256",
            "panoptic_revision",
        }
    ):
        raise ValueError(f"Unknown settings: {sorted(extra)}")
    for k in PATHS & cfg.keys():
        cfg[k] = str((path.resolve().parent / cfg[k]).resolve())
    for k in PATHS | {
        "kind",
        "variant",
        "device",
        "sampling_fps",
        "max_frames",
        "checkpoint_sha256",
    }:
        if (v := getattr(args, k, None)) is not None:
            cfg[k] = str(v.resolve()) if isinstance(v, Path) else v
    cfg.setdefault("output", str(Path("artifacts").resolve()))
    cfg.setdefault("python", sys.executable)
    cfg.setdefault("device", "cpu")
    return cfg


def frozen(cfg):
    """The scientific replay always reads the frozen S1-0 panoptic revision."""
    cfg.setdefault("panoptic_revision", NATIVE)
    return cfg


def need(cfg, paths, dirs=()):
    for field in paths:
        if not cfg.get(field):
            raise ValueError(f"Missing setting: {field}")
        path = Path(cfg[field])
        if not (path.is_dir() if field in dirs else path.is_file()):
            raise FileNotFoundError(f"{field}: {path}")
    target = Path(cfg["output"])
    if target.exists() and not target.is_dir():
        raise ValueError(f"Output is not a directory: {target}")


def hash_settings(cfg, names):
    for name in names:
        if not re.fullmatch(r"[0-9a-f]{64}", str(cfg.get(name, ""))):
            raise ValueError(f"{name} must contain the expected lowercase SHA-256")


def revision(repo, expected, *, checked_out=False):
    ref = "HEAD" if checked_out else expected + "^{commit}"
    run = subprocess.run(
        ["git", "-C", repo, "rev-parse", "--verify", ref],
        capture_output=True,
        text=True,
        check=False,
    )
    if run.returncode or run.stdout.strip() != expected:
        raise ValueError(
            f"{repo} must {'check out' if checked_out else 'contain'} commit {expected}"
        )


def vision(cfg, stage, args):
    cfg.setdefault("kind", "video" if stage == "extract" else None)
    need(cfg, ("input", "python"))
    if cfg["kind"] not in ("image", "video") or (
        stage == "extract" and cfg["kind"] != "video"
    ):
        raise ValueError(
            "Specify --kind image or --kind video; data extract accepts video"
        )
    fps = cfg.get("sampling_fps")
    limit = cfg.get("max_frames")
    if fps is not None and (
        not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0
    ):
        raise ValueError("sampling_fps must be finite and positive")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("max_frames must be a positive integer")
    if cfg["kind"] == "image" and (fps is not None or limit is not None):
        raise ValueError("Sampling settings apply to videos")
    argv = [
        cfg["python"],
        ROOT / "src/flir_integrated/panoptic_worker.py",
        stage,
        "--input",
        cfg["input"],
        "--output",
        cfg["output"],
        "--kind",
        cfg["kind"],
    ]
    for option in ("sampling_fps", "max_frames"):
        if cfg.get(option) is not None:
            argv.extend(["--" + option.replace("_", "-"), str(cfg[option])])
    if stage == "extract":
        if args.dry_run:
            note(
                stage,
                "Input exists. Planned extraction in the isolated OpenCV environment",
            )
        else:
            subprocess.run([str(v) for v in argv], check=True, env=worker_env())
        return
    need(cfg, ("panoptic_repo", "checkpoint"), ("panoptic_repo",))
    hash_settings(cfg, ("checkpoint_sha256",))
    if sha(Path(cfg["checkpoint"])) != cfg["checkpoint_sha256"]:
        raise ValueError("Checkpoint SHA-256 differs")
    if cfg.get("variant") not in ("original", "nohud", "denoised"):
        raise ValueError(
            "Declare --variant original, nohud or denoised. The CLI uses the supplied pixels"
        )
    if cfg["device"] not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if cfg.get("panoptic_revision", FINAL) != FINAL:
        raise ValueError(f"Inference is bound to the final panoptic revision {FINAL}")
    revision(cfg["panoptic_repo"], FINAL)
    if args.dry_run:
        note(
            stage,
            "Input and weights verified. Planned native inference using supplied pixels",
        )
        return
    with git_source(cfg["panoptic_repo"], FINAL) as native:
        argv.extend(
            [
                "--source",
                native,
                "--checkpoint",
                cfg["checkpoint"],
                "--checkpoint-sha256",
                cfg["checkpoint_sha256"],
                "--revision",
                FINAL,
                "--variant",
                cfg["variant"],
                "--device",
                cfg["device"],
            ]
        )
        subprocess.run([str(v) for v in argv], check=True, env=worker_env(native))


def verify_report(folder):
    path = folder / "run_manifest.json"
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt["state"] != "completed":
        raise ValueError(f"Run state is {receipt['state']}")
    for target, expected in receipt["artifacts_sha256"].items():
        artifact = (folder / target).resolve()
        if not artifact.is_relative_to(folder.resolve()) or sha(artifact) != expected:
            raise ValueError(f"Artifact differs: {target}")
    return {
        **{k: v for k, v in receipt.items() if k != "artifacts_sha256"},
        "verified_files": len(receipt["artifacts_sha256"]),
        "directory": str(folder.resolve()),
    }


def doctor(cfg):
    results = {
        "python": sys.version.split()[0],
        "pillow": importlib.metadata.version("pillow"),
        "ffmpeg": shutil.which("ffmpeg"),
        "git": shutil.which("git"),
        "output": cfg["output"],
        "nvidia_smi": shutil.which("nvidia-smi"),
        "vision_python": cfg["python"],
        "configured_paths": {},
    }
    for name in sorted(PATHS & cfg.keys()):
        path = Path(cfg[name])
        results["configured_paths"][name] = {"path": str(path), "exists": path.exists()}
    errors = [
        name
        for name, details in results["configured_paths"].items()
        if not details["exists"] and name != "output"
    ]
    out = Path(cfg["output"])
    parent = next((p for p in (out, *out.parents) if p.is_dir()), None)
    results["output_existing_parent"] = str(parent) if parent else None
    from os import W_OK, access

    results["output_parent_writable"] = bool(parent and access(parent, W_OK))
    if not results["output_parent_writable"]:
        errors.append("output")
    for key, rev in (
        ("panoptic_repo", NATIVE),
        ("panoptic_repo", FINAL),
        ("cleaning_repo", PINS["cleaning"]["revision"]),
        ("jorge_repo", JORGE),
    ):
        if key in cfg and key not in errors:
            try:
                revision(cfg[key], rev)
            except (ValueError, OSError) as exc:
                errors.append(str(exc))
    if (
        "checkpoint" in cfg
        and "checkpoint" not in errors
        and (
            not cfg.get("checkpoint_sha256")
            or sha(Path(cfg["checkpoint"])) != cfg["checkpoint_sha256"]
        )
    ):
        errors.append("checkpoint digest missing or mismatched")
    probe = (
        subprocess.run(
            [
                cfg["python"],
                "-c",
                "import json,torch,cv2;print(json.dumps(dict(torch=torch.__version__,opencv=cv2.__version__,cuda_build=torch.version.cuda,cuda_available=torch.cuda.is_available())))",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if "python" not in errors
        else None
    )
    results["vision"] = (
        json.loads(probe.stdout.splitlines()[-1])
        if probe and probe.returncode == 0
        else None
    )
    if "panoptic_repo" in cfg and results["vision"] is None:
        errors.append("vision interpreter must import torch and cv2")
    if (
        results["vision"]
        and cfg["device"] == "cuda"
        and not results["vision"]["cuda_available"]
    ):
        errors.append("CUDA not available")
    if "archive" in cfg:
        try:
            validated_inputs(frozen(cfg))
        except (ValueError, KeyError, OSError, TypeError) as exc:
            errors.append(f"Reproduction evidence: {exc}")
    results["errors"] = errors
    print(json.dumps(results, indent=2))
    if errors:
        raise ValueError("Doctor found missing or incompatible resources")


def native_command(cfg, name, arguments, opts):
    owner, parts = DEVELOPMENT[name]
    repokey = "jorge_repo" if owner == "jorge" else "panoptic_repo"
    need(cfg, (repokey, "python"), (repokey,))
    repo = cfg[repokey]
    if arguments and arguments[0] == "--":
        arguments = arguments[1:]

    def execute(source):
        if owner == "jorge":
            exe = [
                cfg["python"],
                "-c",
                "from flir_pipeline.cli import app; app()",
                *parts,
            ]
        elif name == "panoptic prepare":
            exe = [cfg["python"], source / parts[0]]
        else:
            exe = [
                cfg["python"],
                "-c",
                "from panoptic_mining.cli import app; app()",
                *parts,
            ]
        if opts.dry_run:
            note(name, "Validated repository. Native arguments: " + str(arguments))
        elif "--help" in arguments:
            subprocess.run(
                [str(v) for v in [*exe, *arguments]],
                cwd=repo,
                env=worker_env(source),
                check=True,
            )
        else:
            with execution(
                cfg["output"],
                name,
                {
                    "native_argv": arguments,
                    "repo": repo,
                    "revision": JORGE if owner == "jorge" else FINAL,
                },
            ) as (out, report):
                command(
                    [*exe, *arguments],
                    out / "native.log",
                    cwd=repo,
                    env=worker_env(source),
                    verbose=opts.verbose,
                )
                report["native_exit_code"] = 0

    if owner == "jorge":
        revision(repo, JORGE, checked_out=True)
        execute(Path(repo))
    else:
        revision(repo, FINAL)
        with git_source(repo, FINAL) as source:
            execute(source)


def parser():
    p = argparse.ArgumentParser(prog="flir-integrated", description=__doc__)
    p.add_argument(
        "--version",
        action="version",
        version=importlib.metadata.version("flir-integrated-pipeline"),
    )
    sub = p.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="Copy a versioned template to a new local TOML")
    init.add_argument("workflow", choices=["reproduction", "inference", "development"])
    init.add_argument("--destination", type=Path)
    ui = sub.add_parser("ui", help="Open the local web interface on 127.0.0.1")
    ui.add_argument("--port", type=int, default=8501)
    ui.add_argument("--no-browser", action="store_true")

    def common(q):
        q.add_argument("--config", type=Path)
        q.add_argument("--output", type=Path, help="Parent directory for run receipts")
        q.add_argument("--dry-run", action="store_true")
        q.add_argument("--verbose", action="store_true")
        return q

    def vision_options(q):
        q.add_argument("--input", type=Path)
        q.add_argument("--kind", choices=["image", "video"])
        q.add_argument("--checkpoint", type=Path)
        q.add_argument("--checkpoint-sha256")
        q.add_argument("--variant", choices=["original", "nohud", "denoised"])
        q.add_argument("--device", choices=["cpu", "cuda"])
        q.add_argument("--sampling-fps", type=float)
        q.add_argument("--max-frames", type=int)

    for name in ("doctor", "reproduce"):
        common(sub.add_parser(name))
    for name in ("verify", "report", "status"):
        q = sub.add_parser(name)
        q.add_argument("directory", type=Path)
    run = common(
        sub.add_parser("run", help="Run a development stage, inference or reproduction")
    )
    run.add_argument(
        "--mode", choices=["development", "inference", "reproduction"], required=True
    )
    run.add_argument("--stage", choices=list(DEVELOPMENT) + ["data extract"])
    vision_options(run)
    cleaning = sub.add_parser("cleaning", help="Laura's native clip cleaning")
    clean_sub = cleaning.add_subparsers(dest="stage", required=True)
    for stage in ("masks", "hud", "denoise", "run"):
        child = common(clean_sub.add_parser(stage))
        if stage == "denoise":
            child.add_argument("--hud-run", type=Path, required=True)
    for group, options in {
        "data": ["audit", "extract"],
        "grouping": ["extract", "cluster"],
        "splitting": ["build", "fixed-test", "verify"],
        "panoptic": ["prepare", "infer", "evaluate"],
    }.items():
        q = sub.add_parser(group)
        children = q.add_subparsers(dest="stage", required=True)
        for stage in options:
            dest = common(children.add_parser(stage))
            if (group, stage) in (("panoptic", "infer"), ("data", "extract")):
                vision_options(dest)
    return p


def main():
    args = sys.argv[1:]
    if args and (
        args[0] == "audit"
        or args[0] == "run"
        and "--mode" not in args
        and "--config" in args
        or args[0] == "verify"
        and "--replay" in args
    ):
        return cli.main()
    marker = args.index("--") if "--" in args else len(args)
    opts = parser().parse_args(args[:marker])
    forwarded = args[marker + 1 :]
    try:
        op = opts.command
        if op == "init":
            template = ROOT / "configs" / f"{opts.workflow}.example.toml"
            destination = (
                opts.destination or Path("configs") / f"{opts.workflow}.local.toml"
            )
            with destination.open("x", encoding="utf-8") as stream:
                stream.write(template.read_text(encoding="utf-8"))
            print(destination.resolve())
            return 0
        if op == "ui":
            from .webui import launch

            return launch(opts.port, not opts.no_browser)
        if op in ("verify", "report", "status"):
            print(json.dumps(verify_report(opts.directory), indent=2))
            return 0
        if op == "cleaning":
            from .cleaning import main as run_cleaning

            if opts.config is None:
                raise ValueError("cleaning requires --config")
            run_cleaning(opts)
            return 0
        cfg = config(opts)
        if op == "doctor":
            doctor(cfg)
        elif op == "reproduce" or op == "run" and opts.mode == "reproduction":
            need(
                cfg,
                REPRO_PATHS,
                (
                    "archive",
                    "handoff",
                    "payload",
                    "oe4",
                    "cleaning_repo",
                    "videos",
                    "panoptic_repo",
                ),
            )
            hash_settings(
                cfg,
                (
                    "freeze_sha256",
                    "spec_sha256",
                    "handoff_sha256",
                    "oe4_receipt_sha256",
                    "reference_sha256",
                ),
            )
            if cfg.get("panoptic_revision", NATIVE) != NATIVE:
                raise ValueError(f"The scientific replay is bound to {NATIVE}")
            revision(cfg["panoptic_repo"], NATIVE)
            revision(cfg["cleaning_repo"], PINS["cleaning"]["revision"])
            if opts.dry_run:
                validated_inputs(frozen(cfg))
                note(
                    op,
                    "Frozen inputs verified. Planned source lineage and panoptic replay",
                )
            else:
                reproduce(frozen(cfg), opts.verbose)
        elif op == "data" and opts.stage == "audit":
            need(
                cfg,
                REPRO_PATHS,
                (
                    "archive",
                    "handoff",
                    "payload",
                    "oe4",
                    "cleaning_repo",
                    "videos",
                    "panoptic_repo",
                ),
            )
            hash_settings(
                cfg,
                (
                    "freeze_sha256",
                    "spec_sha256",
                    "handoff_sha256",
                    "oe4_receipt_sha256",
                    "reference_sha256",
                ),
            )
            if opts.dry_run:
                validated_inputs(frozen(cfg))
                note(op, "Frozen audit inputs verified")
                return 0
            with execution(cfg["output"], "audit", cfg) as (_out, report):
                rows, selected, assignment, *_ = validated_inputs(frozen(cfg))
                report.update(
                    views=len(rows), selected=len(selected), assignment=assignment
                )
        elif (op == "panoptic" and opts.stage == "infer") or (
            op == "run" and opts.mode == "inference"
        ):
            vision(cfg, "infer", opts)
        elif (op == "data" and opts.stage == "extract") or (
            op == "run" and opts.stage == "data extract"
        ):
            vision(cfg, "extract", opts)
        else:
            name = opts.stage if op == "run" else f"{op} {opts.stage}"
            if name not in DEVELOPMENT:
                raise ValueError("--mode development requires a supported --stage")
            native_command(cfg, name, forwarded, opts)
        return 0
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"flir-integrated: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
