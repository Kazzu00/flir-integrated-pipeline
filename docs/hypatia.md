# Hypatia

The included [Slurm job](../jobs/check.sbatch) audits the three frozen delivery ZIPs. Configure `FLIR_AUDIT_PYTHON` (installed integrator interpreter), `FLIR_DELIVERY_DIR`, `FLIR_NATIVE_MANIFEST` and `FLIR_AUDIT_OUTPUT` before submitting. The job uses a CPU and checks content integrity and archived split counts.

Inference accepts a CUDA device in a compatible upstream environment. Run doctor inside the allocated node with the intended interpreter to check the build and device. Remote Slurm submission and CUDA inference have not been validated for this release.
