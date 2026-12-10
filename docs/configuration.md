# Configuration

Copy a versioned example to a private `*.local.toml`. Use paths relative to the config directory or absolute paths on your own machine. Omitted `output` defaults to `artifacts/` in the working directory. The command-line `--output`, `--input`, `--kind`, `--variant`, `--device`, `--checkpoint`, `--checkpoint-sha256`, `--sampling-fps` and `--max-frames` override corresponding TOML fields where supported.

| Workflow | Required resources |
|---|---|
| Reproduction | Archive, handoff, payload, OE4 receipts, reference manifest, video directory, Laura and Manuela Git repositories, and isolated CPU Python. Use each expected digest from a trusted copy of the archived run. |
| Inference | Manuela repository containing the final pinned revision (`final_revision`), vision Python, checkpoint and expected SHA-256, input kind and variant, device. Sampling applies to video. Without a requested sampling rate, all frames are decoded. |
| Extract | OpenCV Python, video path and optional sampling rate/max frames. |
| Jorge stages | Pinned checkout at HEAD and its native Python. Pass stage-specific flags after `--`. |
| Manuela preparation/evaluation | Git object at the final pinned revision (`final_revision`) and a Python environment with its native packages. |

The historical smoke retains `study.local.toml`, `REAL_SMOKE_SPEC.json` and their original mounts. The modern replay validates original receipts by digest, then locates the mounted data using the configured archive root, the CSV relative view locations, and paths inside the archived payload.
