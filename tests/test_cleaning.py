"""Contract tests for the native-cleaning adapter without model weights or GPU."""

import json

import pytest
from PIL import Image

from flir_integrated import cleaning, console
from flir_integrated.runtime import sha


def setup_clip(folder):
    video = folder / "synthetic.mp4"
    video.write_bytes(b"fixed fixture; the preflight must not decode this")
    recipe = folder / "recipe.json"
    recipe.write_text(
        json.dumps(
            {
                "hud_parameters": {},
                "inpaint_parameters": {},
                "dilation": 2,
                "feather": 1.5,
                "regime_threshold": 0.6,
                "regime_max_fill": 300,
            }
        )
    )
    return (
        folder / "config.toml",
        f"""
[clip]
video_id="video1"
video="synthetic.mp4"
video_sha256="{sha(video)}"
first_frame=6
count=2
context=3
[laura]
repo="."
python="synthetic.mp4"
recipe="recipe.json"
recipe_sha256="{sha(recipe)}"
""",
    )


@pytest.mark.parametrize(
    ("stage", "expected"),
    [("hud", "Missing resources: repo="), ("run", "Missing resources: repo=")],
)
def test_missing_runtime_cannot_fall_back(
    monkeypatch, tmp_path, capsys, stage, expected
):
    config, text = setup_clip(tmp_path)
    config.write_text(text)
    output = tmp_path / "out"
    monkeypatch.setattr(
        "sys.argv",
        [
            "flir-integrated",
            "cleaning",
            stage,
            "--config",
            str(config),
            "--output",
            str(output),
        ],
    )
    assert console.main() == 1
    assert expected in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("variant", "nohud"),
        ("checkpoint_sha256", "b"),
        ("cleaning_signature", "different"),
        ("source_size", [0, 1280]),
        ("taxonomy", {"stuff": [], "things": []}),
    ],
)
def test_checkpoint_is_bound_to_exact_preprocessing(key, bad):
    receipt = {
        "schema_version": 1,
        "variant": "denoised",
        "checkpoint_sha256": "a",
        "panoptic_revision": cleaning.NATIVE,
        "cleaning_signature": "cleaning",
        "evidence": "synthetic producer receipt fixture",
        "source_size": [720, 1280],
        "network_size": [576, 1024],
        "taxonomy": {
            "stuff": ["river", "road", "none"],
            "things": ["vehicle", "building", "machinery"],
        },
    }
    cleaning.compatible(receipt, "a", "cleaning")
    with pytest.raises(ValueError):
        cleaning.compatible({**receipt, key: bad}, "a", "cleaning")


def test_frame_coverage_and_geometry(tmp_path):
    path = tmp_path / "frame_00000001.png"
    Image.new("RGB", (8, 6)).save(path)
    assert list(
        cleaning.image_records(tmp_path, [{"name": path.name, "width": 8, "height": 6}])
    ) == [sha(path)]
    with pytest.raises(ValueError, match="Geometry"):
        list(
            cleaning.image_records(
                tmp_path, [{"name": path.name, "width": 6, "height": 8}]
            )
        )
    with pytest.raises(ValueError, match="coverage"):
        list(cleaning.image_records(tmp_path, []))
