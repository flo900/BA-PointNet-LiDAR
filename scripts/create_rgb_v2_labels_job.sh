#!/bin/bash
#SBATCH --job-name=rgb_v2_labels
#SBATCH --partition=earth-5
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/rgb_v2_labels_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/rgb_v2_labels_%j.err
set -euo pipefail
/cfs/earth/scratch/troxlflo/.conda/envs/ba_rgb/bin/python -u \
 /net/home/troxlflo/BA/Projektarbeit-2/scripts/create_rgb_v2_labels.py \
 --source-dir /cfs/earth/scratch/troxlflo/BA/data/processed/waedenswil_pointnet_split_B_rgb_v1 \
 --diagnosis-dir /cfs/earth/scratch/troxlflo/BA/data/qa/manual_open_v1_1075028 \
 --reference /cfs/earth/scratch/troxlflo/BA/data/qa/manuelle_referenz_v1/garten_referenz_auswertung_v1.gpkg \
 --output-dir /cfs/earth/scratch/troxlflo/BA/data/processed/waedenswil_pointnet_split_B_rgb_v2_labels_v1
