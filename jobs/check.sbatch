#!/bin/bash
#SBATCH --job-name=flir-handoff-audit
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:15:00
set -eu
umask 077
: "${FLIR_AUDIT_PYTHON:?}" "${FLIR_DELIVERY_DIR:?}" "${FLIR_AUDIT_OUTPUT:?}"
 : "${FLIR_NATIVE_MANIFEST:?}"
"$FLIR_AUDIT_PYTHON" -m flir_integrated.deliveries "$FLIR_DELIVERY_DIR" "$FLIR_NATIVE_MANIFEST" "$FLIR_AUDIT_OUTPUT"
