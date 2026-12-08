# Architecture

The integrator owns file contracts, orchestration and provenance. Upstream projects retain the methods and scientific settings. Package source resides in `src/flir_integrated`. Isolated Python subprocesses import Manuela's code from a temporary Git archive at the pinned revision. The integrator uses her train-time BGR preprocessing, instance decoder and historical fusion. Loading restricts the checkpoint to weights and allowed primitives, with a required expected hash.

Laura's replay adapter reads her pinned video configuration and tests the source index against the actual decoded pixels. The historical no-HUD views remain archived inputs. Jorge's adapter validates assignments during replay. Development can call his pinned feature, clustering and splitting commands with native arguments. `run --mode development` operates one stage per invocation so each experiment can supply its own validated inputs.

Video inference can stream decoded frames and save only the selected PNGs and corresponding panoptic maps. The native model loads once per run. Raw playback uses the original pixels. Cleaned inference uses the supplied no-HUD or denoised pixels. Grouping and MILP belong to experimental dataset design.

The remaining video automation requires an adapter for Laura's HUD/denoising environment and a variant contract with image digests, source frame indices and exact cleaning versions. A future adapter must apply the right configuration and resources before inference, explicitly record any missing/inapplicable variant, and validate compatibility with the selected Panoptic FCN checkpoint on authorised independent footage.
