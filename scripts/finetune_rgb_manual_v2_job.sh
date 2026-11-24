#!/bin/bash
#SBATCH --job-name=rgb_manual_ft_v2
#SBATCH --partition=earth-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/rgb_manual_ft_v2_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/rgb_manual_ft_v2_%j.err
# The working directory must be in global scratch; scripts remain in home.
set -e

# Existing GPU environment; RGB extraction dependencies are not needed here.
source /net/home/troxlflo/BA/Projektarbeit-2/scripts/setup_env.sh
conda activate /cfs/earth/scratch/troxlflo/.conda/envs/ba_pointnet
# This pilot uses eight corrected training tiles only.
# Inputs are read only. SLURM_JOB_ID gives each run a separate output folder.
python -u /net/home/troxlflo/BA/Projektarbeit-2/scripts/finetune_rgb_manual_v2.py \
 --data-dir /cfs/earth/scratch/troxlflo/BA/data/processed/waedenswil_pointnet_split_B_rgb_v2_labels_v1 \
 --parent-data /cfs/earth/scratch/troxlflo/BA/data/processed/waedenswil_pointnet_split_B_rgb_v1 \
 --parent-checkpoint /cfs/earth/scratch/troxlflo/BA/runs/train_split_B_rgb_v1_1073682/best_checkpoint.pth \
 --diagnosis-dir /cfs/earth/scratch/troxlflo/BA/data/qa/manual_open_v1_1075028 \
 --reference /cfs/earth/scratch/troxlflo/BA/data/qa/manuelle_referenz_v1/garten_referenz_auswertung_v1.gpkg \
 --output-dir /cfs/earth/scratch/troxlflo/BA/runs/rgb_manual_ft_v2_${SLURM_JOB_ID} \
 --epochs 10 --lr 0.0001
