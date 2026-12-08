# Troubleshooting

| Symptom | Check |
|---|---|
| Launcher blocked in Windows | Use `uv run --locked python -m flir_integrated.console`. |
| Missing input, repository or checkpoint | Run doctor with the local TOML. Use the pinned revision from `configs/components.toml`. Supply the file named in the error. |
| Incorrect digest | Obtain the original resource and signed-off receipt. The verifier checks bytes before consumption. |
| Inference import or CUDA error | Check the isolated vision interpreter and platform wheels. The archived replay requires a compatible CPU interpreter. |
| Semantic checksum differs on replay | Compare Python, NumPy, OpenCV, Torch, checkpoint and input digests with the archived environment. A scientifically equivalent hardware configuration can have different floating-point bytes. |
| Native tool returns nonzero | Open `logs/`, `native.log` or `error.log` in the printed directory and inspect the specific upstream error. |
| Earlier output is incomplete | Keep its receipt for diagnosis and start a new run. The archived semantic rerun alone supports `--resume`. |
| `panoptic evaluate` rejects an input | Supply the matching per-class NPZ masks from the original evaluation protocol. Raw per-frame uint32 fusion maps are a different format. |
