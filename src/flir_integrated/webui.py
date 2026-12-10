"""Logic behind the local web interface.

The interface never reimplements a stage: it writes a derived local TOML, calls the
existing console commands (always with --dry-run first), reads the receipts they leave
and shows them. Native regime codes are mapped here to neutral labels A, B and C, and
every text that reaches the screen or the interface log goes through sanitize().
"""

import csv
import json
import math
import os
import re
import subprocess
import sys
import threading
import tomllib
import webbrowser
from datetime import datetime
from pathlib import Path

from . import cleaning
from .runtime import sha

ROOT = Path(__file__).resolve().parents[2]
HOST = "127.0.0.1"
APP = Path(__file__).with_name("webui_app.py")
QUALITY_WORKER = Path(__file__).with_name("quality_worker.py")
CONSOLE = (sys.executable, "-m", "flir_integrated.console")
VIDEO_SUFFIXES = {".mp4", ".avi", ".mkv", ".mov"}
UNKNOWN = "desconocido"
MINORITY_SHARE = 0.10
EDGE_GOAL = 0.8
FRAC_BORDES = 0.10
SIGMA_SUAVE = 1.5
HUD_CHANGE_THRESHOLD = 8

# Native regime code -> neutral label. Only the labels are ever shown.
_LABELS = dict(zip(cleaning.WINNERS, "ABC", strict=True))
_CODE = re.compile(
    r"(?<![A-Za-z0-9])(?:HD[A-Z]{2}(?:_[A-Z0-9]+)*|DESCONOCIDO)(?![A-Za-z0-9])"
)

MODES = {
    "mascaras": ("Solo máscaras de HUD", ("masks",)),
    "sin_hud": ("Quitar HUD", ("hud",)),
    "limpieza": ("Quitar HUD y limpiar grano", ("hud", "denoise")),
    "limpieza_panoptico": (
        "Quitar HUD, limpiar y segmentar con panoptic infer",
        ("hud", "denoise", "infer"),
    ),
    "completo": ("Cadena completa con cleaning run", ("run",)),
}
STAGES = {
    "masks": "cleaning masks",
    "hud": "cleaning hud",
    "denoise": "cleaning denoise",
    "run": "cleaning run",
    "infer": "panoptic infer",
}
# Stages whose arguments depend on the output of an earlier stage.
DEFERRED = {"denoise", "infer"}


def label(code):
    return _LABELS.get(str(code).strip(), UNKNOWN)


def sanitize(text):
    return _CODE.sub(lambda m: label(m.group(0)), str(text))


def decimal(value, digits=2):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "s/d"
    return f"{value:.{digits}f}".replace(".", ",")


# --------------------------------------------------------------------------- TOML


def load_toml(path):
    return tomllib.loads(Path(path).read_text(encoding="utf-8-sig"))


def _key(name):
    return name if re.fullmatch(r"[A-Za-z0-9_-]+", name) else json.dumps(name)


def _value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("TOML values must be finite")
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ", ".join(_value(v) for v in value) + "]"
    raise TypeError(f"Unsupported TOML value: {type(value).__name__}")


def dump_toml(data, prefix=()):
    lines = [
        f"{_key(k)} = {_value(v)}" for k, v in data.items() if not isinstance(v, dict)
    ]
    for k, v in data.items():
        if isinstance(v, dict):
            header = ".".join(_key(p) for p in (*prefix, k))
            lines.extend(["", f"[{header}]", dump_toml(v, (*prefix, k)).strip("\n")])
    return "\n".join(lines).strip("\n") + "\n"


def derived_path(base):
    base = Path(base)
    stem = base.name.removesuffix(".toml").removesuffix(".ui.local")
    stem = stem.removesuffix(".local").removesuffix(".example")
    return base.with_name(f"{stem}.ui.local.toml")


def clip_video(base):
    base = Path(base)
    clip = load_toml(base).get("clip", {})
    return (base.parent / clip["video"]).resolve() if clip.get("video") else None


def video_candidates(base):
    current = clip_video(base)
    if current is None or not current.parent.is_dir():
        return [current] if current else []
    found = sorted(
        p.resolve()
        for p in current.parent.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES
    )
    return found if current in found else [current, *found]


def derive_config(base, video, video_id, first_frame, count):
    """Write a local TOML next to the chosen one with the selected clip window."""
    base = Path(base).resolve()
    video = Path(video).resolve()
    cfg = load_toml(base)
    clip = cfg.setdefault("clip", {})
    if clip_video(base) != video:
        if not video.is_file():
            raise FileNotFoundError(f"video: {video}")
        clip["video_sha256"] = sha(video)
    clip.update(
        video=str(video), video_id=video_id, first_frame=first_frame, count=count
    )
    target = derived_path(base)
    target.write_text(dump_toml(cfg), encoding="utf-8")
    return target


_PATH_KEYS = {"video", "repo", "python", "recipe", "weights_dir", "checkpoint"}
_PATH_KEYS |= {"compatibility", "panoptic_repo", "input"}


def inventory(path):
    """Every path the TOML declares and whether it exists, without validating it."""
    path = Path(path)
    rows = []

    def walk(section, prefix):
        for k, v in section.items():
            name = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                walk(v, name)
            elif k in _PATH_KEYS and isinstance(v, str) and v:
                target = (path.parent / v).resolve()
                rows.append(
                    {"recurso": sanitize(name), "existe": target.exists(), "ruta": v}
                )
                if k == "weights_dir":
                    for weight in cleaning.WEIGHTS:
                        rows.append(
                            {
                                "recurso": f"{prefix}.{weight}",
                                "existe": (target / weight).is_file(),
                                "ruta": f"{v}/{weight}",
                            }
                        )

    walk(load_toml(path), "")
    return [{**r, "ruta": sanitize(r["ruta"])} for r in rows]


# ----------------------------------------------------------------------- commands


def stage_argv(stage, config, output, *, hud_run=None, image=None, infer_config=None):
    if stage in ("masks", "hud", "run", "denoise"):
        argv = [*CONSOLE, "cleaning", stage, "--config", str(config)]
        argv += ["--output", str(output)]
        if stage == "denoise":
            argv += ["--hud-run", str(hud_run)]
        return argv
    if stage == "infer":
        return [
            *CONSOLE,
            "panoptic",
            "infer",
            "--config",
            str(infer_config),
            "--input",
            str(image),
            "--kind",
            "image",
            "--variant",
            "denoised",
            "--output",
            str(output),
        ]
    raise ValueError(f"Unknown stage: {stage}")


def call(argv, on_line=None, cwd=ROOT):
    """Run one console command; return its exit code and sanitized combined output."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    lines = []
    with subprocess.Popen(
        [str(a) for a in argv],
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as proc:
        for raw in proc.stdout:
            line = sanitize(raw.rstrip())
            lines.append(line)
            if on_line:
                on_line(line)
        code = proc.wait()
    return code, "\n".join(lines)


def missing_resources(text):
    """Turn a failed dry-run message into a list of the resources it names."""
    found = []
    for line in text.splitlines():
        if not line.startswith("flir-integrated: "):
            continue
        message = line.removeprefix("flir-integrated: ").strip()
        if message.startswith("Missing resources:"):
            found += [p.strip() for p in message.split(":", 1)[1].split(",")]
        else:
            found.append(message)
    lines = [line for line in text.splitlines() if line.strip()]
    return found or [lines[-1] if lines else "sin detalle"]


def run_dirs(output):
    output = Path(output)
    if not output.is_dir():
        return set()
    return {p for p in output.iterdir() if (p / "run_manifest.json").is_file()}


def parse_json(text):
    start = text.find("{")
    return json.loads(text[start:]) if start >= 0 else None


def preflight(plan, config, output, infer_config=None):
    """Dry-run every stage that can be checked now; later stages wait for inputs."""
    results = []
    for stage in plan:
        if stage in DEFERRED:
            results.append(
                {
                    "etapa": STAGES[stage],
                    "estado": "pendiente",
                    "detalle": "Se comprueba con --dry-run al llegar a la etapa, "
                    "porque necesita la salida de la anterior.",
                    "faltantes": [],
                }
            )
            continue
        code, text = call([*stage_argv(stage, config, output), "--dry-run"])
        results.append(
            {
                "etapa": STAGES[stage],
                "estado": "listo" if code == 0 else "faltan recursos",
                "detalle": text,
                "faltantes": [] if code == 0 else missing_resources(text),
            }
        )
    if "infer" in plan and infer_config is None:
        results.append(
            {
                "etapa": STAGES["infer"],
                "estado": "faltan recursos",
                "detalle": "Elige un TOML de inferencia.",
                "faltantes": ["TOML de inferencia"],
            }
        )
    return results


class Job:
    """Runs a plan of console commands in a background thread."""

    def __init__(self, plan, config, output, infer_config=None, runner=call):
        self.plan = list(plan)
        self.config = Path(config)
        self.output = Path(output)
        self.infer_config = Path(infer_config) if infer_config else None
        self.runner = runner
        self.state = "pendiente"
        self.lines = []
        self.stages = {
            s: {"estado": "pendiente", "faltantes": [], "runs": [], "verify": {}}
            for s in self.plan
        }
        self.lock = threading.Lock()
        self.thread = None
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.log_path = self.output / "ui-logs" / f"{stamp}.log"

    # Every line the job emits is sanitized before it is stored or written.
    def log(self, line):
        line = sanitize(line)
        with self.lock:
            self.lines.append(line)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")

    def start(self):
        self.state = "ejecutando"
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    @property
    def running(self):
        return self.state == "ejecutando"

    @property
    def progress(self):
        done = sum(s["estado"] == "completado" for s in self.stages.values())
        return done / max(1, len(self.stages))

    def runs(self):
        return [Path(d) for s in self.stages.values() for d in s["runs"]]

    def _argvs(self, stage):
        if stage == "denoise":
            hud = self.stages["hud"]["runs"]
            if not hud:
                raise ValueError("La limpieza necesita una corrida de HUD completada")
            return [stage_argv(stage, self.config, self.output, hud_run=hud[-1])]
        if stage == "infer":
            if self.infer_config is None:
                raise ValueError("panoptic infer necesita un TOML de inferencia")
            frames = load_results(self.runs())["frames"]
            images = [f["clean"] for f in frames if f.get("clean")]
            if not images:
                raise ValueError("No hay frames limpios para segmentar")
            return [
                stage_argv(
                    stage,
                    self.config,
                    self.output,
                    image=image,
                    infer_config=self.infer_config,
                )
                for image in images
            ]
        return [stage_argv(stage, self.config, self.output)]

    def run(self):
        try:
            for stage in self.plan:
                info = self.stages[stage]
                info["estado"] = "comprobando"
                self.log(f"== {STAGES[stage]}")
                argvs = self._argvs(stage)
                self.log("$ " + " ".join(map(str, argvs[0][2:])) + " --dry-run")
                code, text = self.runner([*argvs[0], "--dry-run"], self.log)
                text = sanitize(text)
                if code:
                    info.update(
                        estado="faltan recursos", faltantes=missing_resources(text)
                    )
                    raise RuntimeError(f"{STAGES[stage]}: el dry-run falló")
                info["estado"] = "ejecutando"
                for argv in argvs:
                    before = run_dirs(self.output)
                    self.log("$ " + " ".join(map(str, argv[2:])) + " --verbose")
                    code, _ = self.runner([*argv, "--verbose"], self.log)
                    created = sorted(run_dirs(self.output) - before)
                    info["runs"] += [str(d) for d in created]
                    for folder in created:
                        vcode, vtext = self.runner([*CONSOLE, "verify", str(folder)])
                        vtext = sanitize(vtext)
                        info["verify"][str(folder)] = (
                            parse_json(vtext) if vcode == 0 else {"error": vtext}
                        )
                    if code:
                        info["estado"] = "fallido"
                        raise RuntimeError(f"{STAGES[stage]} terminó con código {code}")
                info["estado"] = "completado"
            self.state = "completado"
            self.log("== Plan completado")
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            self.state = "fallido"
            self.log(f"!! {exc}")
        finally:
            if self.state == "ejecutando":  # an unexpected error escaped
                self.state = "fallido"
                self.log("!! Error inesperado; revisa la consola del servidor")


# ------------------------------------------------------------------------ results


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_results(folders):
    """Collect the receipts that existing commands left in their run directories."""
    found = {}
    infer = {}
    for folder in map(Path, folders):
        for name in ("masks.json", "hud.json", "denoised.json"):
            if (folder / name).is_file():
                found[name] = _read(folder / name)
        maps = folder / "panoptic_maps" / "predictions.json"
        if maps.is_file():
            for row in _read(maps):
                infer[row["name"]] = {
                    "map": row["panoptic"],
                    "taxonomy": folder / "panoptic_maps" / "taxonomy.json",
                }
        if (folder / "predictions.json").is_file():
            for row in _read(folder / "predictions.json"):
                if "prediction" in row:
                    infer[Path(row["image"]).name] = {
                        "map": str(folder / row["prediction"]),
                        "taxonomy": folder / "taxonomy.json",
                    }
    base = found.get("hud.json") or found.get("masks.json")
    clean = {r["name"]: r for r in found.get("denoised.json", [])}
    frames = []
    for row in base["frames"] if base else []:
        if not row.get("target"):
            continue
        name = row["name"]
        entry = {
            "index": row["index"],
            "name": name,
            "original": str(Path(base["original"]) / name),
            "mask": str(Path(base["masks"]) / name),
        }
        if "nohud" in base:
            entry["nohud"] = str(Path(base["nohud"]) / name)
        if name in clean:
            entry["clean"] = clean[name]["denoised"]
            if name in infer:
                entry["panoptic"] = infer[name]["map"]
                entry["taxonomy"] = str(infer[name]["taxonomy"])
        frames.append(entry)
    return {"receipt": base, "frames": frames}


def regime_table(results):
    receipt = results["receipt"]
    if not receipt or not Path(receipt.get("regimes", "")).is_file():
        return []
    with open(receipt["regimes"], newline="", encoding="utf-8-sig") as stream:
        native = {int(r["frame"]) - 1: r for r in csv.DictReader(stream)}
    rows = []
    for row in receipt["frames"]:
        info = native.get(row["index"], {})
        rows.append(
            {
                "frame": row["index"],
                "objetivo": bool(row.get("target")),
                "régimen": label(info.get("regimen", "")),
                "origen": "leído" if info.get("origen") == "leido" else "rellenado",
            }
        )
    return rows


def regime_warnings(rows):
    warnings = []
    unknown = [r["frame"] for r in rows if r["régimen"] == UNKNOWN]
    if unknown:
        warnings.append(
            f"Régimen desconocido en {len(unknown)} frame(s): {_frames(unknown)}. "
            "La limpieza no tiene un modelo para ellos."
        )
    targets = [r for r in rows if r["objetivo"]]
    counts = {}
    for r in targets:
        counts[r["régimen"]] = counts.get(r["régimen"], 0) + 1
    for name, n in sorted(counts.items()):
        if name != UNKNOWN and len(counts) > 1 and n / len(targets) < MINORITY_SHARE:
            warnings.append(
                f"Régimen {name} es minoritario: {n} de {len(targets)} frames "
                f"objetivo ({decimal(100 * n / len(targets), 1)} %)."
            )
    filled = [r["frame"] for r in targets if r["origen"] != "leído"]
    if filled:
        warnings.append(
            f"Régimen rellenado, no leído, en {len(filled)} frame(s) objetivo: "
            f"{_frames(filled)}."
        )
    return warnings


def _frames(values, limit=12):
    shown = ", ".join(map(str, values[:limit]))
    return shown + (" …" if len(values) > limit else "")


# ------------------------------------------------------------------------ quality


def hud_removed_pct(original, nohud, mask, threshold=HUD_CHANGE_THRESHOLD):
    """Share of HUD-mask pixels whose colour changed after removal."""
    import numpy as np
    from PIL import Image

    with Image.open(mask) as m:
        hud = np.asarray(m.convert("L")) > 127
    if not hud.any():
        return None
    with Image.open(original) as a, Image.open(nohud) as b:
        diff = np.abs(
            np.asarray(a.convert("RGB"), np.int16)
            - np.asarray(b.convert("RGB"), np.int16)
        ).max(axis=2)
    return float(100 * (diff[hud] > threshold).mean())


def percentile(values, q):
    """Linear interpolation, the same rule as numpy.percentile."""
    values = sorted(v for v in values if v is not None and math.isfinite(v))
    if not values:
        return None
    pos = (len(values) - 1) * q / 100
    low = math.floor(pos)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (pos - low)


def fac_metrics(config, frames, runner=subprocess.run):
    """Grain, edge retention and ΔE from proyecto-FAC, run in its own environment."""
    cfg = load_toml(config)
    base = Path(config).parent
    laura = cfg.get("laura", {})
    repo, python = (base / laura.get(k, "") for k in ("repo", "python"))
    pairs = [f for f in frames if f.get("nohud") and f.get("clean")]
    if not pairs:
        return {"error": "No hay pares sin HUD y limpio en estas corridas"}
    if not laura.get("repo") or not (repo / ".git").exists() or not python.is_file():
        return {"error": "proyecto-FAC o su intérprete no están disponibles"}
    try:
        with cleaning.snapshot(repo, cleaning.LAURA, ("scripts",)) as source:
            request = source / "quality.request.json"
            result = source / "quality.result.json"
            request.write_text(
                json.dumps(
                    {
                        "scripts": str(source / "scripts"),
                        "frac_bordes": FRAC_BORDES,
                        "sigma_suave": SIGMA_SUAVE,
                        "frames": pairs,
                        "output": str(result),
                    }
                ),
                encoding="utf-8",
            )
            run = runner(
                [str(python), str(QUALITY_WORKER), str(request)],
                capture_output=True,
                text=True,
                check=False,
            )
            if run.returncode:
                tail = (run.stderr or run.stdout).strip().splitlines()[-3:]
                return {"error": sanitize("\n".join(tail))}
            return _read(result)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        return {"error": sanitize(exc)}


def quality_report(frames, metrics):
    """Per-frame rows and a clip summary. No ground-truth labels are used."""
    by_name = {r["name"]: r for r in metrics.get("frames", [])}
    rows = []
    for f in frames:
        m = by_name.get(f["name"], {})
        removed = (
            hud_removed_pct(f["original"], f["nohud"], f["mask"])
            if f.get("nohud") and Path(f["mask"]).is_file()
            else None
        )
        grain_in, grain_out = m.get("grano_entrada"), m.get("grano_salida")
        reduction = (
            100 * (1 - grain_out / grain_in)
            if grain_in and grain_out is not None
            else None
        )
        rows.append(
            {
                "frame": f["index"],
                "hud_quitado_pct": removed,
                "reduccion_grano_pct": reduction,
                "bordes_conservados": m.get("retencion_bordes"),
                "delta_e": m.get("delta_e_suave"),
            }
        )
    edges_p25 = percentile([r["bordes_conservados"] for r in rows], 25)
    summary = {
        "frames": len(rows),
        "hud_quitado_pct_media": _mean([r["hud_quitado_pct"] for r in rows]),
        "reduccion_grano_pct_p50": percentile(
            [r["reduccion_grano_pct"] for r in rows], 50
        ),
        "bordes_conservados_p25": edges_p25,
        "cumple_meta_bordes": None if edges_p25 is None else edges_p25 >= EDGE_GOAL,
        "delta_e_p50": percentile([r["delta_e"] for r in rows], 50),
    }
    return rows, summary


def _mean(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return sum(values) / len(values) if values else None


# ----------------------------------------------------------------------- panoptic


def _colour(segment):
    value = (int(segment) * 2654435761) & 0xFFFFFF
    return (
        64 + (value >> 16) % 192,
        64 + (value >> 8 & 255) % 192,
        64 + (value & 255) % 192,
    )


def segment_name(segment, taxonomy):
    segment = int(segment)
    if segment < 3:
        names = taxonomy.get("stuff", [])
        return names[segment] if segment < len(names) else f"fondo {segment}"
    names = taxonomy.get("things", [])
    cls = segment // 1000 - 3
    base = names[cls] if 0 <= cls < len(names) else f"clase {cls}"
    return f"{base} #{segment % 1000}"


def overlay(image, panoptic, taxonomy_path=None, alpha=0.45):
    """Blend the native panoptic map over the clean frame; returns image and legend."""
    import numpy as np
    from PIL import Image

    taxonomy = {}
    if taxonomy_path and Path(taxonomy_path).is_file():
        taxonomy = _read(taxonomy_path)
    seg = np.load(panoptic, allow_pickle=False)
    with Image.open(image) as im:
        rgb = np.asarray(im.convert("RGB"), np.float32)
    if seg.shape != rgb.shape[:2]:
        raise ValueError("El mapa panóptico no coincide con la geometría del frame")
    tint = rgb.copy()
    legend = []
    for segment in np.unique(seg):
        name = segment_name(segment, taxonomy)
        if name == "none":
            continue
        colour = _colour(segment)
        tint[seg == segment] = colour
        legend.append({"segmento": int(segment), "clase": name, "color": colour})
    blended = (1 - alpha) * rgb + alpha * tint
    return Image.fromarray(blended.clip(0, 255).astype(np.uint8)), legend


# ------------------------------------------------------------------------- launch


def manifest(folder):
    path = Path(folder) / "run_manifest.json"
    return path if path.is_file() else None


def verify(folder, runner=call):
    code, text = runner([*CONSOLE, "verify", str(folder)])
    text = sanitize(text)
    return parse_json(text) if code == 0 else {"error": text}


def launch(port=8501, open_browser=True):
    url = f"http://{HOST}:{port}"
    argv = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP),
        "--server.address",
        HOST,
        "--server.port",
        str(port),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
        "--browser.serverAddress",
        HOST,
        "--server.fileWatcherType",
        "none",
        "--client.toolbarMode",
        "minimal",
    ]
    print(f"[ui] {url} (solo {HOST})", flush=True)
    if open_browser:
        threading.Timer(2.0, webbrowser.open, (url,)).start()
    try:
        return subprocess.call(argv, cwd=ROOT)
    except KeyboardInterrupt:
        return 0
