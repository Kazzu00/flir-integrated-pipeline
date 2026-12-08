# Native cleaning adapter

The development branch adds Laura's HUD reading, segmentation, ProPainter call, full-resolution compositing and trained denoiser dispatch. The source is extracted contiguously with OpenCV. The adapter gives the original implementation a temporary working configuration at its pinned commit, then joins predictions by source frame index. The video originals and upstream checkouts are read-only inputs. The previously tagged v0.1.0 replay still uses its original archived paths and code.

```powershell
uv sync --locked
uv run --offline --locked python -m flir_integrated.console cleaning masks --config configs/cleaning.local.toml --verbose
uv run --locked python -m flir_integrated.console cleaning hud --config configs/cleaning.local.toml --verbose
uv run --locked python -m flir_integrated.console cleaning denoise --config configs/cleaning.local.toml --hud-run $hudRun --verbose
uv run --locked python -m flir_integrated.console cleaning run --config configs/cleaning.local.toml --verbose
```

`masks` stops after the native regime reader and binary mask generation. `hud` also runs inpainting and composes no-HUD images at source resolution. `denoise` consumes a completed HUD run, verifies its hashes, and invokes the trained winner for each directly observed regime. `run` includes native Panoptic FCN preprocessing, prediction, instance decoding and fusion. Each command has `--dry-run` for checking resources. The latter stages are gated by missing private resources in the current workspace. Mask generation was exercised on an actual clip.

## Resource and compatibility contract

Copy [the example](../configs/cleaning.example.toml) to a local TOML. The recipe JSON must include the producer's `hud_parameters` and `inpaint_parameters` from `config/videos.json` or the effective producer receipt, plus `dilation`, `feather`, `regime_threshold` and `regime_max_fill`. For the archived video1 configuration, blocks are 250 frames for mask support and 80 with 10 overlapping frames for ProPainter, at 960 × 540 with neighbour length 10, reference stride 10 and subvideo length 40. The final native composite returns to source resolution. A bounded clip has less context than the historical complete flight. Its output requires its own evaluation identity.

Mount the three ProPainter files at the verified revision, and obtain the effective runtime compatible with that CUDA build. Denoiser weights are separately supplied and checked against the producer's winning method and training step. The current adapter rejects unknown regimes, filled regime readings for the target frame, missing Frame2Frame neighbours and native fallback to the centre image. It never executes a denoiser training command.

Manuela's compatibility receipt is a JSON object with schema_version 1, variant `denoised`, checkpoint_sha256, panoptic_revision, cleaning_signature, source_size and network_size as [height,width], taxonomy with ordered stuff and things channels, and an evidence string referencing the producer's run or approved protocol. The approved signature fixes the recipe digest, Laura and ProPainter revisions, ProPainter file digests, denoiser digests and denoising options. A mismatched receipt prints the proposed signature for the producer to review. A handwritten variant name alone provides no evidence of interchangeability.

The result manifest records the contiguous source window, hashes of frames, masks and stage outputs, native regime table and fused maps. Verify a completed run with `flir_integrated.console verify DIRECTORY`. All real run artifacts belong in private storage. The masks smoke measured staging and interoperability. It provided neither inpainted pixels nor panoptic accuracy.
