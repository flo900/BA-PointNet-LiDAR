#!/bin/bash
#SBATCH --job-name=manual_paired_search_v2
#SBATCH --partition=earth-5
#SBATCH --array=0-23%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/manual_paired_search_v2_%A_%a.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/manual_paired_search_v2_%A_%a.err
set -e
if [ "$#" -ne 1 ]; then echo 'Pass training array ID' >&2; exit 1; fi
case "$1" in ''|*[!0-9]*) echo 'Invalid training array ID' >&2; exit 1;; esac
PAIRED_TRAIN_ARRAY="$1"
PAIRED_RUN="/cfs/earth/scratch/troxlflo/BA/runs/paired_search_gravel_v2_${PAIRED_TRAIN_ARRAY}_${SLURM_ARRAY_TASK_ID}"
if [ ! -f "${PAIRED_RUN}/completion.json" ]; then
 echo 'Training incomplete/missing; manual evaluation skipped.'; exit 0
fi
source /net/home/troxlflo/BA/Projektarbeit-2/scripts/setup_env.sh
conda activate /cfs/earth/scratch/troxlflo/.conda/envs/ba_pointnet
python -u /net/home/troxlflo/BA/Projektarbeit-2/scripts/evaluate_manual_paired_search_v2.py \
 --run-dir "$PAIRED_RUN" \
 --manual-reference-evaluation /cfs/earth/scratch/troxlflo/BA/data/qa/manual_paired_gravel_v2_1147866 \
 --output-dir "/cfs/earth/scratch/troxlflo/BA/data/qa/manual_paired_search_v2_${PAIRED_TRAIN_ARRAY}_${SLURM_ARRAY_TASK_ID}"
