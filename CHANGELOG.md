# Changelog

## Unreleased

- Pin the final panoptic revision (`final_revision`, C10 partition, ResNet-50 COCO) for inference and development stages; the frozen S1-0 revision remains bound to the scientific replay.
- Record the SHA-256 of the final checkpoint in the inference example and the measured CUDA inference time in the limitations.

## 0.1.0

- Preserve the historical PowerShell study and add a single console entry point for reproduction, offline inference and delegated experimental stages.
- Verify frozen semantic tensors and panoptic map hashes using configurable archive mounts.
- Export native panoptic predictions for an image or sampled video with the supplied input variant.
- Validate run artifacts, configuration and setup from the CLI.
- Document archive access, variant limitations, checkpoint and upstream pins, protected split requirements and operational differences.
- Add offline synthetic contract and CLI tests on Windows and Linux.
