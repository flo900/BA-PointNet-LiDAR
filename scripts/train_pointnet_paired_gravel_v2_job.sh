#!/bin/bash
#SBATCH --job-name=paired_gravel_v2
#SBATCH --partition=earth-5
#SBATCH --array=0-1%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/paired_gravel_v2_%A_%a.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/paired_gravel_v2_%A_%a.err
set -e
source /net/home/troxlflo/BA/Projektarbeit-2/scripts/setup_env.sh
conda activate /cfs/earth/scratch/troxlflo/.conda/envs/ba_pointnet
case "$SLURM_ARRAY_TASK_ID" in
 0) PAIRED_MODALITY=rgb ;;
 1) PAIRED_MODALITY=rgb_nir ;;
 *) echo 'Unexpected task ID' >&2; exit 1 ;;
esac
python -u /net/home/troxlflo/BA/Projektarbeit-2/scripts/train_pointnet_paired_gravel_v2.py \
 --modality "$PAIRED_MODALITY" \
 --data-dir /cfs/earth/scratch/troxlflo/BA/data/processed/waedenswil_pointnet_split_B_rgb_v1 \
 --overlay-dir /cfs/earth/scratch/troxlflo/BA/data/processed/gravel_labels_v2_1147154 \
 --nir-dir /cfs/earth/scratch/troxlflo/BA/data/processed/nir_v1_1145813 \
 --comparison-run-dir /cfs/earth/scratch/troxlflo/BA/runs/train_split_B_rgb_unsealed6_v1_1105715 \
 --baseline-run-dir /cfs/earth/scratch/troxlflo/BA/runs/train_split_B_b24_1065610 \
 --output-dir "/cfs/earth/scratch/troxlflo/BA/runs/paired_gravel_v2_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" \
 --epochs 50 --batch-size 24 --num-workers 2 --patience 10 --seed 42
