# Scientific reproduction

The frozen benchmark links two selected pairs to source videos, ten checked views, group assignments, native S1-0 checkpoint train/val/test manifests and eight Panoptic FCN results. A scientific replay checks the same model outputs on the selected frames. It measures reproducibility within the recorded training and preprocessing configuration.

## Required mounts

- **archive** contains `OE5_INFERENCE_FREEZE.json`, `REAL_SMOKE_SPEC.json`, `OE5_INFERENCE_SUMMARY.json`, `SMOKE_SELECTED_FOUR_IMAGES.csv`, and the two frozen semantic receipt directories.
- **handoff** contains `source_to_consumer_handoff.csv` and `views/`.
- **payload** is the root directly containing the A/B checkpoint directories and the archived partition manifest directory.
- **oe4** contains `receipt.json` and `comparison.csv`.
- **reference** is `integrated_manifest.json` from the validated complete replay. The new code compares expected map digests and lineage from this manifest.
- **videos** points to the authorised raw videos named by Laura's pinned `config/videos.json`.
- **python** points to an isolated CPU interpreter for native inference and video decoding. The Git component objects must be available locally.

Use [the example](../configs/reproduction.example.toml) and fill all five digest fields from the trusted original receipts. In the original workspace the first four are recorded in `study.local.toml` as `freeze`, `spec`, `handoff` and `oe4_receipt`. The fifth is the archived `integrated_manifest.json` checksum in `reports/RUN_MANIFEST.json`. The public repository intentionally keeps study hashes and model artifacts in the authorised archive.

```powershell
uv run --locked python -m flir_integrated.console doctor --config configs/reproduction.local.toml
uv run --locked python -m flir_integrated.console data audit --config configs/reproduction.local.toml
uv run --locked python -m flir_integrated.console reproduce --config configs/reproduction.local.toml --verbose
uv run --locked python -m flir_integrated.console verify $run
```

Set `$run` to the printed run directory. The original demonstration's 105.55 s is a historical CPU wall time. Byte-level equality is checked for the eight outputs and archived semantic tensors. Runtime may vary with machine, storage and environment. The [quick start](../QUICKSTART.md) gives the original PowerShell command and local artifact layout.
