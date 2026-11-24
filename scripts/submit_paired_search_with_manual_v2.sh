#!/bin/bash
# Run with bash, NOT sbatch. Submits training and dependent manual evaluation arrays.
set -euo pipefail
PAIRED_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PAIRED_TRAIN_RESULT="$(sbatch --parsable "${PAIRED_SCRIPT_DIR}/train_pointnet_paired_search_gravel_v2_job.sh")"
PAIRED_TRAIN_ID="${PAIRED_TRAIN_RESULT%%;*}"
case "$PAIRED_TRAIN_ID" in ''|*[!0-9]*) echo "Unexpected sbatch result; inspect queue: ${PAIRED_TRAIN_RESULT}" >&2; exit 1;; esac
printf 'Training array: %s\n' "$PAIRED_TRAIN_ID"
if PAIRED_MANUAL_RESULT="$(sbatch --parsable --dependency="afterany:${PAIRED_TRAIN_ID}" "${PAIRED_SCRIPT_DIR}/evaluate_manual_paired_search_v2_job.sh" "$PAIRED_TRAIN_ID")"; then
 printf 'Dependent manual array: %s\n' "${PAIRED_MANUAL_RESULT%%;*}"
 printf 'After completion: python %s/rank_manual_paired_search_v2.py --array-id %s\n' "$PAIRED_SCRIPT_DIR" "$PAIRED_TRAIN_ID"
else
 echo 'Training was submitted; manual submission failed. Do NOT rerun this whole wrapper.' >&2
 printf 'Submit only: sbatch --dependency=afterany:%s %s/evaluate_manual_paired_search_v2_job.sh %s\n' "$PAIRED_TRAIN_ID" "$PAIRED_SCRIPT_DIR" "$PAIRED_TRAIN_ID" >&2
 exit 1
fi
