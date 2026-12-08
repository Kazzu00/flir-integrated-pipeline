# Data contracts

**Handoff.** One record per occurrence and variant. Both entries in a pair share the original digest, group, assignment and annotation hash. Each processed file has its own digest and dimensions. The archive retains proposals and review state. Canonical FAC and C10 identity requires a verified crosswalk.

**Inference.** `predictions.json` binds each map to source and image SHA-256, frame index when available and original dimensions. `taxonomy.json` records native class order. Each fused map is a single uint32 array at original resolution. Native semantic IDs are 0 to 2 (river, road, none for the archived checkpoints). Instance IDs use `(thing class index + 3) * 1000 + instance index`. The native overlap rule can leave some candidate masks invisible in the final fused map.

**Reproduction.** `manifests/integrated.json` binds every arm to input, source lineage, group, split and map hash. `manifests/development.json` preserves paired view metadata. `assignments.json` records validated counts rather than assigning a new test. `oe4_archived.csv` is archived evidence.

**Run.** Each completed run writes `config.resolved.json` and `run_manifest.json` with elapsed time, state and artifact hashes. Failed runs retain logs/status. Some delegated upstream stages write scientific outputs to their native destination, passing only their logs and commands through the integration run directory. The reference artifacts and any absolute paths in these manifests must stay in the local research archive.
