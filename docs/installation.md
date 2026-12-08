# Installation

Use a clean Git clone with Python 3.11 and uv. From its root:

```console
uv sync --locked --python 3.11
uv run --locked python -m flir_integrated.console --version
uv run --locked python -m flir_integrated.console doctor
```

On PowerShell, activate the core environment with `. .\.venv\Scripts\Activate.ps1`. On Linux use `source .venv/bin/activate`. Activation is optional with uv. The CLI currently uses the checkout's pinned configs and scripts. If Windows application control blocks a generated launcher, use module invocation. Run the tests as `uv run --offline --locked python -m pytest -q`.

Keep an isolated vision environment and configure the interpreter with the `python` setting. The validated local CPU environment used Python 3.11.9, torch 2.7.1+cpu, torchvision 0.22.1+cpu, NumPy 2.4.6, opencv-python-headless 4.11.0.86 and Pillow 13.0.0. The vintage archive has an `ENVIRONMENT_LOCK.txt` for the full environment. Install compatible platform wheels from the package sources available to your institution. Use the public development pins in [components.toml](../configs/components.toml) to acquire upstream repos, then check their native setup instructions. Use the CPU index for the archived CPU builds and a separate CUDA environment for CUDA.

```powershell
uv venv --python 3.11 .venv-vision
$vision = Join-Path (Get-Location).Path '.venv-vision/Scripts/python.exe'
uv pip install --python $vision --index https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
uv pip install --python $vision numpy==2.4.6 opencv-python-headless==4.11.0.86 pillow==13.0.0 pyyaml==6.0.3
```

The core lockfile is used on Windows and Linux CI. Data, Git remotes, weights and optional GPU builds are mounted separately. Native PQ and dataset stages may require additional upstream packages. Keep their interpreter separate from the replay environment when their versions differ.
