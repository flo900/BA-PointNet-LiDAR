#!/bin/bash
#SBATCH --job-name=manual_lidar_norm_v1
#SBATCH --partition=earth-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/manual_lidar_norm_v1_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/manual_lidar_norm_v1_%j.err
set -e
source /net/home/troxlflo/BA/Projektarbeit-2/scripts/setup_env.sh
conda activate /cfs/earth/scratch/troxlflo/.conda/envs/ba_pointnet

# Inference only; normalization is imported from the exact training script.
python -u /net/home/troxlflo/BA/Projektarbeit-2/scripts/evaluate_manual_lidar_normalized_v1.py \
    --data-dir /cfs/earth/scratch/troxlflo/BA/data/processed/waedenswil_pointnet_split_B_v1 \
    --checkpoint /cfs/earth/scratch/troxlflo/BA/runs/train_split_B_lidar_normalized_v1_1077684/best_checkpoint.pth \
    --previous-evaluation /cfs/earth/scratch/troxlflo/BA/data/qa/manual_open_v1_1075028 \
    --reference /cfs/earth/scratch/troxlflo/BA/data/qa/manuelle_referenz_v1/garten_referenz_auswertung_v1.gpkg \
    --output-dir /cfs/earth/scratch/troxlflo/BA/data/qa/manual_lidar_normalized_v1_${SLURM_JOB_ID}
