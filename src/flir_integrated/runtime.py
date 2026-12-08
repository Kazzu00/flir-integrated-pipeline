"""Run-specific evidence and pinned external code loading."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def note(stage, message):
    print(f"[{stage}] {message}", flush=True)


@contextmanager
def execution(root, operation, config):
    out = Path(root).resolve() / uuid.uuid4().hex
    out.mkdir(parents=True)
    start = time.perf_counter()
    report = {
        "operation": operation,
        "python": sys.version.split()[0],
        "state": "running",
        "started_at": datetime.now(UTC).isoformat(),
    }
    write(out / "config.resolved.json", config)
    note(operation, str(out))
    try:
        yield out, report
        report["state"] = "completed"
    except BaseException as exc:
        report.update(state="failed", error=str(exc))
        (out / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        report.update(elapsed_seconds=time.perf_counter() - start)
        report["artifacts_sha256"] = {
            p.relative_to(out).as_posix(): sha(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
        }
        write(out / "run_manifest.json", report)
        note(
            operation, f"{report['state']} · {report['elapsed_seconds']:.2f} s · {out}"
        )


def command(argv, logfile, *, cwd=None, env=None, verbose=False):
    with (
        logfile.open("w", encoding="utf-8") as log,
        subprocess.Popen(
            [str(v) for v in argv],
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as proc,
    ):
        for line in proc.stdout:
            log.write(line)
            if verbose:
                print(line.rstrip(), flush=True)
        status = proc.wait()
    if status:
        last = logfile.read_text(encoding="utf-8").splitlines()[-4:]
        raise RuntimeError(f"Child exited {status}. See {logfile}\n" + "\n".join(last))


@contextmanager
def git_source(repo, revision):
    with tempfile.TemporaryDirectory(prefix="flir-source-") as temp:
        archive = Path(temp) / "source.zip"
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
                "src",
                "baseline/inference_panoptic_fcn.py",
                "scripts",
                "configs",
            ],
            check=True,
        )
        source = Path(temp) / "tree"
        shutil.unpack_archive(archive, source)
        yield source


def worker_env(source=None):
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONOPTIMIZE": "",
    }
    if source is not None:
        env["PYTHONPATH"] = str(source / "src")
    return env
