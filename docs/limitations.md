# Limitations

| Capability | Scope |
|---|---|
| Frozen replay | Native fused outputs and semantic tensor bytes verified on four development views. Data and model resources are separately mounted. |
| Native image/video inference | Works on declared input pixels with an authorised and compatible checkpoint. The input variant is metadata. Single-image validation used an archived no-HUD view. Video smoke uses a bounded selection from an existing research video. There is no new-site quality claim. |
| Full raw-to-cleaned workflow | The integrator does not automate HUD removal or denoising. Production of the historic variants needs Laura's effective checkpoints, HUD models/masks and temporal-window policy. |
| Native splitting | Development wrappers delegate to existing upstream interfaces. Prior saved splits can be inspected. New training/test admission remains under the original methodology. |
| Scientific panoptic evaluation | The native metric entry point needs matching ground truth and prediction masks with compatible taxonomy. The final checkpoint (ResNet-50 COCO, C10 completo, seed 0) is pinned by SHA-256 in `configs/inference.example.toml`; the weights and the 40 hand-drawn reference masks are shared separately, not through Git. |
| Systems | Core CI covers Windows and Linux. The integrated replay is verified locally on CPU. On CUDA, the final model was timed with the native `scripts/time_inference.py` of the panoptic repository: 74 ms per 720×1280 frame (13 frames/s, 744 MB peak GPU memory) on an NVIDIA GeForce RTX 5060 Laptop GPU, over 406 C10 test frames. Hypatia requires a separate execution and evidence. |

The archive does not establish temporal independence, perfect ground truth or scientific performance of the combined system. Functional output counts measure execution, while metric interpretation belongs to an admitted evaluation protocol.
