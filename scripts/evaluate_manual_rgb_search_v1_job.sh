#!/bin/bash
#SBATCH --job-name=manual_rgb_search_v1
#SBATCH --partition=earth-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/manual_rgb_search_v1_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/manual_rgb_search_v1_%j.err
set -e
source /net/home/troxlflo/BA/Projektarbeit-2/scripts/setup_env.sh
conda activate /cfs/earth/scratch/troxlflo/.conda/envs/ba_pointnet

# Three read-only inference passes on one GPU; no training or test evaluation.
for SEARCH_TASK in 0 5 8; do
    echo "=== Search 1077691 task ${SEARCH_TASK} ==="
    python -u /net/home/troxlflo/BA/Projektarbeit-2/scripts/evaluate_manual_rgb_search_v1.py \
        --data-dir /cfs/earth/scratch/troxlflo/BA/data/processed/waedenswil_pointnet_split_B_rgb_v1 \
        --checkpoint /cfs/earth/scratch/troxlflo/BA/runs/rgb_search_v1_1077691_${SEARCH_TASK}/best_checkpoint.pth \
        --previous-evaluation /cfs/earth/scratch/troxlflo/BA/data/qa/manual_rgb_normalized_v1_1077677 \
        --reference /cfs/earth/scratch/troxlflo/BA/data/qa/manuelle_referenz_v1/garten_referenz_auswertung_v1.gpkg \
        --output-dir /cfs/earth/scratch/troxlflo/BA/data/qa/manual_rgb_search_v1_${SLURM_JOB_ID}_task${SEARCH_TASK}
done
