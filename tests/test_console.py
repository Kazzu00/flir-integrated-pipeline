"""Offline CLI/configuration and artifact integrity checks."""

import json
from pathlib import Path

import pytest

from flir_integrated import console
from flir_integrated.runtime import execution, write


def invoke(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["flir-integrated", *map(str, args)])
    return console.main()


def test_help_and_version(monkeypatch, capsys):
    for option, expected in (("--help", "reproduce"), ("--version", "0.1.0")):
        with pytest.raises(SystemExit, match="0"):
            invoke(monkeypatch, option)
        assert expected in capsys.readouterr().out


def test_missing_reproduction_mount(monkeypatch, tmp_path, capsys):
    cfg = tmp_path / "empty.toml"
    cfg.touch()
    assert invoke(monkeypatch, "reproduce", "--config", cfg, "--dry-run") == 1
    assert "Missing setting: archive" in capsys.readouterr().err


def test_resolve_and_override(monkeypatch, tmp_path, capsys):
    cfg = tmp_path / "inference.toml"
    cfg.write_text('input = "missing.mp4"\nkind = "video"\n')
    source = tmp_path / "synthetic.mp4"
    source.touch()
    assert (
        invoke(
            monkeypatch,
            "data",
            "extract",
            "--input",
            source,
            "--config",
            cfg,
            "--dry-run",
        )
        == 0
    )
    assert "Planned extraction" in capsys.readouterr().out


def test_verify_detects_changed_outputs(monkeypatch, tmp_path, capsys):
    with execution(tmp_path, "test", {}) as (folder, report):
        write(folder / "predictions.json", {"synthetic": True})
        report["processed_frames"] = 1
    assert invoke(monkeypatch, "verify", folder) == 0
    receipt = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
    assert receipt["state"] == "completed"
    path = Path(folder / "predictions.json")
    path.write_text("{}")
    assert invoke(monkeypatch, "report", folder) == 1
    assert "Artifact differs" in capsys.readouterr().err
