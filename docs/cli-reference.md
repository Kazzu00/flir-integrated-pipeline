# CLI reference

Every example uses the Python entry point that also backs `flir-integrated`. Paths passed in TOML are relative to that TOML. Paths passed on the command line are relative to the shell's current directory.

| Command | Contract |
|---|---|
| `--help`, `--version` | Show the parser or version. Add `--help` to a subcommand for its options. |
| `init reproduction\|inference\|development [--destination FILE]` | Copy the corresponding TOML template. Fails if the destination exists. |
| `doctor [--config FILE]` | Check Python, Pillow, Git, FFmpeg discovery, output permissions, configured paths, pinned repositories and checkpoint hashes. With a vision Python, probes imports and CUDA. With archive inputs, verifies the frozen receipts. |
| `data audit --config FILE` | Inspect the frozen study's views, assignments, checkpoints, and reference receipts. |
| `data extract --config FILE --input VIDEO [--sampling-fps FPS] [--max-frames N]` | Decode and export original frames with OpenCV. |
| `grouping extract`, `grouping cluster` | Delegate to Jorge's `features extract` or `clustering compare`. |
| `splitting build`, `splitting fixed-test`, `splitting verify` | Delegate to Jorge's `splitting build`, `fixed-test-train-val`, or `verify-fixed-test-train-val`. |
| `panoptic prepare` | Run Manuela's `scripts/build_split_from_csv.py` in the selected native environment. |
| `panoptic infer` | Decode input, load a pinned checkpoint, run the native model and export fused maps. |
| `panoptic evaluate` | Run Manuela's `evaluate panoptic-quality` on paired per-class NPZ inputs. |
| `reproduce --config FILE` | Replay native inference with both archived checkpoints and check all eight outputs. |
| `run --mode reproduction\|development\|inference` | Select reproduction, one development command via `--stage`, or image/video inference. |
| `ui [--port N] [--no-browser]` | Open the local Streamlit interface on 127.0.0.1. It calls the cleaning, panoptic and verify commands, dry-run first. See the README section "Interfaz web". |
| `status DIRECTORY`, `verify DIRECTORY`, `report DIRECTORY` | Verify all files listed in a completed run manifest and print its result summary. |

`--output` selects the run parent. `--verbose` echoes captured upstream progress where available. `--dry-run` validates configured prerequisites and prints the operation. For delegated tools it validates the checkout and reports the forwarded arguments. Original tools validate their own inputs during execution. Codes are 0 for success, 1 for runtime/resource errors and 2 for parser misuse. The historical module provides its own four commands and resumes independently verified semantic arms via `run --resume DIRECTORY`.

## Delegated development commands

Copy [development.example.toml](../configs/development.example.toml) to a local file. Choose the upstream interpreter and checkout. Supply native arguments after `--`. Native relative paths are resolved in the upstream checkout. Use absolute inputs and outputs for cross-repository work. The first commands print upstream help without processing data.

```powershell
uv run --locked python -m flir_integrated.console grouping extract --config configs/development.local.toml -- --help
uv run --locked python -m flir_integrated.console grouping cluster --config configs/development.local.toml -- --help
uv run --locked python -m flir_integrated.console splitting build --config configs/development.local.toml -- --help
uv run --locked python -m flir_integrated.console panoptic prepare --config configs/panoptic-development.local.toml -- --help
```

Jorge's `build` consumes `$inputs` (YAML with manifest/features/similarity), `$comparison` (selected clustering comparison), `$labels` (YOLO ZIP), and the cluster-aware configuration. `$splitOutput` is a new output root outside existing data. A fresh fixed-test experiment instead supplies `$audit`, `$previous`, `$proposal`, and `$review` from the same native provenance lineage. Fixed-test outputs are provisional.

```powershell
uv run --locked python -m flir_integrated.console splitting build --config configs/development.local.toml --verbose -- --inputs $inputs --comparison $comparison --labels-archive $labels --config configs/splits/cluster_aware_research.yaml --output $splitOutput
uv run --locked python -m flir_integrated.console splitting fixed-test --config configs/development.local.toml --verbose -- --audit $audit --previous $previous --proposal $proposal --review $review --output $splitOutput
uv run --locked python -m flir_integrated.console run --mode development --stage 'splitting verify' --config configs/development.local.toml --verbose -- $splitOutput
```

The original pilot can be inspected with `splitting verify ... -- $pilot`, where `$pilot` points to the archived `fixed_test_train_val_v1/pilot-20261013-a`. This validates snapshots and identities. The upstream `--replay` flag recomputes its checks under the original protocol. See the splitting runbooks in Jorge's pinned checkout for admission criteria and inputs.

For Manuela set `panoptic_repo` and `python` in `panoptic-development.local.toml`. The preparation function expects a membership CSV with `content_id,split` and a producer frame index. The result is a YOLO-style tree with labels and manifests. Reconcile the taxonomy and identity contract before preparing pseudomasks or scoring.

```powershell
uv run --locked python -m flir_integrated.console panoptic prepare --config configs/panoptic-development.local.toml --verbose -- --partition-csv $frameIndex --assignment $assignment --images-root $imageRoot --labels-root $labelRoot --unique-content --out $datasetOutput
uv run --locked python -m flir_integrated.console panoptic evaluate --config configs/panoptic-development.local.toml --verbose -- $predictionMasks $referenceMasks --iou-threshold 0.5
```

The evaluation command expects one NPZ key per class with aligned mask arrays. Prediction and reference rows must implement the same sample sequence, taxonomy and instance semantics. The native PQ/SQ/RQ command consumes this format. An inference run exports one encoded map per frame. A dataset-specific conversion and accepted ground truth are needed to evaluate those predictions.
