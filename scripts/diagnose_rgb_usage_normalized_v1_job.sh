#!/bin/bash
#SBATCH --job-name=rgb_usage_normalized_v1
#SBATCH --partition=earth-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/rgb_usage_normalized_v1_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/rgb_usage_normalized_v1_%j.err
set -e

# Use the existing GPU environment, with absolute paths for the scratch job.
source /net/home/troxlflo/BA/Projektarbeit-2/scripts/setup_env.sh
conda activate /cfs/earth/scratch/troxlflo/.conda/envs/ba_pointnet

# Four evaluation passes: original colours, then three within-tile shuffles.
# No optimizer, no training, no test data; each run writes to a new directory.
python -u /net/home/troxlflo/BA/Projektarbeit-2/scripts/diagnose_rgb_usage_normalized_v1.py \
    --data-dir /cfs/earth/scratch/troxlflo/BA/data/processed/waedenswil_pointnet_split_B_rgb_v1 \
    --checkpoint /cfs/earth/scratch/troxlflo/BA/runs/train_split_B_rgb_normalized_v1_1077667/best_checkpoint.pth \
    --diagnosis-dir /cfs/earth/scratch/troxlflo/BA/data/qa/manual_open_v1_1075028 \
    --reference /cfs/earth/scratch/troxlflo/BA/data/qa/manuelle_referenz_v1/garten_referenz_auswertung_v1.gpkg \
    --output-dir /cfs/earth/scratch/troxlflo/BA/data/qa/rgb_usage_normalized_v1_${SLURM_JOB_ID} \
    --batch-size 24
