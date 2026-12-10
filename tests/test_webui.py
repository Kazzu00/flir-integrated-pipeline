"""Local web interface: synthetic receipts, no FLIR data, weights or GPU."""

import json
import sys
import tomllib
import types

import numpy as np
import pytest
from PIL import Image

from flir_integrated import cleaning, console, quality_worker, webui
from flir_integrated.runtime import execution, sha, write

CODES = list(cleaning.WINNERS)
FOREIGN = "HDIR_C_WH"


def leaks(text):
    text = str(text)
    return [c for c in [*CODES, FOREIGN, "HDEO", "HDIR", "DESCONOCIDO"] if c in text]


def synthetic_run(root, regimes):
    """A run directory shaped like cleaning hud + denoise + panoptic receipts."""
    with execution(root, "cleaning-run", {}) as (run, report):
        dirs = {
            k: run / k for k in ("orig", "masks", "nohud", "clean", "panoptic_maps")
        }
        for d in dirs.values():
            d.mkdir()
        frames, denoised, maps = [], [], []
        for i, code in enumerate(regimes):
            name = f"frame_{i + 1:08d}.png"
            base = np.full((6, 8, 3), 40 + 10 * i, np.uint8)
            base[:2, :4] = 255
            Image.fromarray(base).save(dirs["orig"] / name)
            mask = np.zeros((6, 8), np.uint8)
            mask[:2, :4] = 255
            Image.fromarray(mask).save(dirs["masks"] / name)
            nohud = base.copy()
            nohud[:2, :2] = 40
            Image.fromarray(nohud).save(dirs["nohud"] / name)
            Image.fromarray(nohud).save(dirs["clean"] / name)
            seg = np.zeros((6, 8), np.uint32)
            seg[3:, :] = 2
            seg[3:, 4:] = 3001
            np.save(dirs["panoptic_maps"] / f"frame_{i + 1:08d}.npy", seg)
            frames.append(
                {
                    "index": i,
                    "name": name,
                    "width": 8,
                    "height": 6,
                    "target": 0 < i < len(regimes) - 1,
                }
            )
            if frames[-1]["target"]:
                denoised.append({**frames[-1], "denoised": str(dirs["clean"] / name)})
                maps.append(
                    {
                        "name": name,
                        "panoptic": str(
                            dirs["panoptic_maps"] / f"frame_{i + 1:08d}.npy"
                        ),
                    }
                )
        with (run / "regimes.csv").open("w", encoding="utf-8") as stream:
            stream.write("video,frame,regimen,sensor,origen\n")
            for i, code in enumerate(regimes):
                origin = "rellenado" if code.endswith("*") else "leido"
                code = code.rstrip("*")
                stream.write(f"video1,{i + 1},{code},{code.split('_')[0]},{origin}\n")
        receipt = {
            "original": str(dirs["orig"]),
            "masks": str(dirs["masks"]),
            "nohud": str(dirs["nohud"]),
            "regimes": str(run / "regimes.csv"),
            "frames": frames,
        }
        write(run / "masks.json", receipt)
        write(run / "hud.json", receipt)
        write(run / "denoised.json", denoised)
        write(dirs["panoptic_maps"] / "predictions.json", maps)
        write(
            dirs["panoptic_maps"] / "taxonomy.json",
            {
                "stuff": ["river", "road", "none"],
                "things": ["vehicle", "building", "machinery"],
            },
        )
        report["frames"] = len(frames)
    return run


def test_sanitize_maps_codes_to_neutral_labels():
    text = (
        f"regime {CODES[0]}; denoised/{CODES[1]}-ycolor/x.png "
        f"{CODES[2]}_cvfsid {FOREIGN} DESCONOCIDO HDEO"
    )
    clean = webui.sanitize(text)
    assert leaks(clean) == []
    assert "regime A" in clean and "/B-ycolor/" in clean and "C_cvfsid" in clean
    assert clean.count(webui.UNKNOWN) == 3
    assert webui.label(CODES[1]) == "B" and webui.label("") == webui.UNKNOWN


def test_toml_round_trip_and_derived_config(tmp_path):
    (tmp_path / "a.mp4").write_bytes(b"first synthetic video")
    other = tmp_path / "videos"
    other.mkdir()
    (other / "b.mp4").write_bytes(b"second synthetic video")
    base = tmp_path / "cleaning.local.toml"
    data = {
        "clip": {
            "video_id": "video1",
            "video": "a.mp4",
            "video_sha256": "pinned",
            "first_frame": 20,
            "count": 4,
            "context": 10,
        },
        "laura": {"repo": "repo", "flag": True, "ratio": 0.5, "gpus": [0, 1]},
        "propainter": {"weight_sha256": {"ProPainter.pth": "x"}},
        "denoisers": {CODES[0]: {"checkpoint": "m.pt"}},
    }
    base.write_text(webui.dump_toml(data), encoding="utf-8")
    assert tomllib.loads(base.read_text(encoding="utf-8")) == data

    same = webui.derive_config(base, tmp_path / "a.mp4", "video1", 30, 5)
    assert same.name == "cleaning.ui.local.toml" and same.parent == tmp_path
    derived = tomllib.loads(same.read_text(encoding="utf-8"))
    assert derived["clip"]["video_sha256"] == "pinned"
    assert (derived["clip"]["first_frame"], derived["clip"]["count"]) == (30, 5)
    assert derived["laura"] == data["laura"]

    moved = webui.derive_config(base, other / "b.mp4", "video2", 30, 5)
    clip = tomllib.loads(moved.read_text(encoding="utf-8"))["clip"]
    assert clip["video_sha256"] == sha(other / "b.mp4") and clip["video_id"] == "video2"
    assert webui.derived_path(moved) == moved
    rows = webui.inventory(moved)
    assert {
        "recurso": "denoisers.A.checkpoint",
        "existe": False,
        "ruta": "m.pt",
    } in rows
    assert leaks(rows) == []


def test_derived_toml_is_ignored_by_git(tmp_path):
    import subprocess

    target = webui.derived_path(webui.ROOT / "configs" / "cleaning.local.toml")
    check = subprocess.run(
        ["git", "-C", str(webui.ROOT), "check-ignore", "-q", str(target)], check=False
    )
    assert check.returncode == 0


class FakeCLI:
    """Records argv and leaves a run directory for every real (not dry-run) stage."""

    def __init__(self, output, fail_dry=None):
        self.output, self.fail_dry, self.calls = output, fail_dry, []

    def __call__(self, argv, on_line=None):
        argv = [str(a) for a in argv]
        self.calls.append(argv)
        if "verify" in argv:
            return 0, json.dumps({"state": "completed", "verified_files": 1})
        if "--dry-run" in argv:
            if self.fail_dry and self.fail_dry in argv:
                return (
                    1,
                    f"flir-integrated: Missing resources: repo=<unset>, {CODES[0]}=m.pt",
                )
            return 0, "[cleaning] Validated"
        if on_line:
            on_line(f"[denoise] routing {CODES[2]}")
        with execution(self.output, "fake", {}):
            pass
        return 0, ""


def test_job_dry_runs_first_and_chains_hud_run(tmp_path):
    fake = FakeCLI(tmp_path)
    job = webui.Job(("hud", "denoise"), tmp_path / "c.toml", tmp_path, runner=fake)
    job.run()
    assert job.state == "completado" and job.progress == 1
    stages = [
        c[c.index("cleaning") + 1] if "cleaning" in c else "verify" for c in fake.calls
    ]
    assert stages == ["hud", "hud", "verify", "denoise", "denoise", "verify"]
    assert "--dry-run" in fake.calls[0] and "--verbose" in fake.calls[1]
    hud_run = job.stages["hud"]["runs"][0]
    assert fake.calls[3][fake.calls[3].index("--hud-run") + 1] == hud_run
    assert all(v["state"] == "completed" for v in job.stages["hud"]["verify"].values())
    log = job.log_path.read_text(encoding="utf-8")
    assert "routing C" in log and leaks(log) == [] and leaks(job.lines) == []


def test_job_stops_on_failed_dry_run(tmp_path):
    fake = FakeCLI(tmp_path, fail_dry="hud")
    job = webui.Job(("hud", "denoise"), tmp_path / "c.toml", tmp_path, runner=fake)
    job.run()
    assert job.state == "fallido" and len(fake.calls) == 1
    assert job.stages["hud"]["faltantes"] == ["repo=<unset>", "A=m.pt"]
    assert job.stages["denoise"]["estado"] == "pendiente"
    assert webui.run_dirs(tmp_path) == set()


def test_preflight_uses_real_cli_dry_run(tmp_path):
    video = tmp_path / "synthetic.mp4"
    video.write_bytes(b"not decoded during preflight")
    recipe = tmp_path / "recipe.json"
    recipe.write_text("{}")
    config = tmp_path / "cleaning.local.toml"
    config.write_text(
        f'[clip]\nvideo_id="video1"\nvideo="synthetic.mp4"\nvideo_sha256="{sha(video)}"\n'
        "first_frame=6\ncount=2\ncontext=3\n"
        '[laura]\nrepo="missing-repo"\npython="synthetic.mp4"\nrecipe="recipe.json"\n'
        f'recipe_sha256="{sha(recipe)}"\n'
    )
    results = webui.preflight(("hud", "denoise", "infer"), config, tmp_path / "out")
    assert [r["estado"] for r in results] == [
        "faltan recursos",
        "pendiente",
        "pendiente",
        "faltan recursos",
    ]
    assert results[0]["faltantes"] == ["repo=missing-repo"]
    assert not (tmp_path / "out").exists()


def test_results_regimes_and_warnings(tmp_path):
    codes = [CODES[0]] * 12 + [CODES[1], FOREIGN, CODES[0] + "*", CODES[0]]
    run = synthetic_run(tmp_path, codes)
    results = webui.load_results([run])
    frames = results["frames"]
    assert [f["index"] for f in frames] == list(range(1, 15))
    assert all(f.get("panoptic") and f.get("clean") for f in frames)
    rows = webui.regime_table(results)
    assert {r["régimen"] for r in rows} == {"A", "B", webui.UNKNOWN}
    assert set(rows[0]) == {"frame", "objetivo", "régimen", "origen"}
    warnings = webui.regime_warnings(rows)
    assert any("desconocido en 1 frame(s): 13" in w for w in warnings)
    assert any(w.startswith("Régimen B es minoritario: 1 de 14") for w in warnings)
    assert any("rellenado" in w and "14" in w for w in warnings)
    assert leaks(rows) == [] and leaks(warnings) == []


def test_quality_report_without_labels(tmp_path):
    run = synthetic_run(tmp_path, [CODES[0]] * 4)
    frames = webui.load_results([run])["frames"]
    assert (
        webui.hud_removed_pct(
            frames[0]["original"], frames[0]["nohud"], frames[0]["mask"]
        )
        == 50
    )
    metrics = {
        "frames": [
            {
                "name": frames[0]["name"],
                "grano_entrada": 4.0,
                "grano_salida": 1.0,
                "retencion_bordes": 0.9,
                "delta_e_suave": 1.2,
            },
            {
                "name": frames[1]["name"],
                "grano_entrada": 4.0,
                "grano_salida": 2.0,
                "retencion_bordes": 0.7,
                "delta_e_suave": float("nan"),
            },
        ]
    }
    rows, summary = webui.quality_report(frames, metrics)
    assert [r["reduccion_grano_pct"] for r in rows] == [75, 50]
    assert summary["bordes_conservados_p25"] == pytest.approx(0.75)
    assert summary["cumple_meta_bordes"] is False
    assert summary["delta_e_p50"] == 1.2 and summary["hud_quitado_pct_media"] == 50
    assert webui.percentile([1, 2, 3, 4], 25) == np.percentile([1, 2, 3, 4], 25)
    assert webui.decimal(0.8, 1) == "0,8" and webui.decimal(None) == "s/d"
    rows, summary = webui.quality_report(frames, {"error": "x"})
    assert summary["cumple_meta_bordes"] is None and rows[0]["hud_quitado_pct"] == 50


def test_fac_metrics_reports_missing_producer(tmp_path):
    config = tmp_path / "c.toml"
    config.write_text('[laura]\nrepo="absent"\npython="absent.exe"\n')
    frames = [{"name": "f.png", "nohud": "a", "clean": "b", "mask": "m"}]
    assert "proyecto-FAC" in webui.fac_metrics(config, frames)["error"]
    assert "No hay pares" in webui.fac_metrics(config, [{"name": "f"}])["error"]


def test_quality_worker_calls_fac_metricas_par(tmp_path, monkeypatch):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "evaluar_denoising.py").write_text(
        "def metricas_par(entrada, salida, frac, sigma, mascara_hud=None):\n"
        "    assert (frac, sigma, mascara_hud) == (0.1, 1.5, 'hud')\n"
        "    same = entrada == salida\n"
        "    return {'grano': 4.0 if same else 1.0, 'retencion_bordes': 0.9,"
        " 'delta_e_suave': 0.0 if same else 1.5}\n"
    )

    class Mask:
        def __gt__(self, other):
            return "hud"

    fake_cv2 = types.SimpleNamespace(
        IMREAD_COLOR=1,
        IMREAD_GRAYSCALE=0,
        imread=lambda path, flag: Mask() if flag == 0 else path,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.delitem(sys.modules, "evaluar_denoising", raising=False)
    request = tmp_path / "request.json"
    result = tmp_path / "result.json"
    request.write_text(
        json.dumps(
            {
                "scripts": str(scripts),
                "frac_bordes": 0.1,
                "sigma_suave": 1.5,
                "output": str(result),
                "frames": [
                    {"name": "f.png", "nohud": "noisy", "clean": "clean", "mask": "m"}
                ],
            }
        )
    )
    quality_worker.main(request)
    assert json.loads(result.read_text())["frames"] == [
        {
            "name": "f.png",
            "grano_entrada": 4.0,
            "grano_salida": 1.0,
            "retencion_bordes": 0.9,
            "delta_e_suave": 1.5,
        }
    ]


def test_panoptic_overlay(tmp_path):
    run = synthetic_run(tmp_path, [CODES[0]] * 3)
    frame = webui.load_results([run])["frames"][0]
    image, legend = webui.overlay(frame["clean"], frame["panoptic"], frame["taxonomy"])
    assert image.size == (8, 6)
    assert [r["clase"] for r in legend] == ["river", "vehicle #1"]


def test_ui_command_binds_loopback(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        webui.subprocess, "call", lambda argv, cwd: seen.setdefault("argv", argv) and 0
    )
    monkeypatch.setattr(
        "sys.argv", ["flir-integrated", "ui", "--no-browser", "--port", "8765"]
    )
    assert console.main() == 0
    argv = seen["argv"]
    assert argv[argv.index("--server.address") + 1] == "127.0.0.1"
    assert argv[argv.index("--server.port") + 1] == "8765"
    assert str(webui.APP) in argv


def test_app_renders_synthetic_run_without_sensor_names(tmp_path):
    from streamlit.testing.v1 import AppTest

    run = synthetic_run(tmp_path, [CODES[0]] * 8 + [CODES[2], FOREIGN])
    app = AppTest.from_file(str(webui.APP), default_timeout=60)
    app.run()
    app.sidebar.text_area(key="runs").input(str(run)).run()
    assert not app.exception
    shown = [w.value for w in app.warning] + [m.value for m in app.markdown]
    shown += [d.value.to_string() for d in app.dataframe]
    shown += [m.label + str(m.value) for m in app.metric]
    assert any("desconocido" in w for w in shown)
    assert any("Régimen C" in s for s in shown)
    assert leaks(shown) == []
