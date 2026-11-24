#!/bin/bash
#SBATCH --job-name=inspect_gravel_v1
#SBATCH --partition=earth-5
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/inspect_gravel_v1_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/inspect_gravel_v1_%j.err
set -e
/cfs/earth/scratch/troxlflo/.conda/envs/ba_rgb/bin/python -u \
 /net/home/troxlflo/BA/Projektarbeit-2/scripts/inspect_gravel_v1.py \
 --reference /cfs/earth/scratch/troxlflo/BA/data/qa/Kiesplatz_layer/Kiesplatz.gpkg \
 --data-dir /cfs/earth/scratch/troxlflo/BA/data/processed/waedenswil_pointnet_split_B_rgb_v1 \
 --overlay-dir /cfs/earth/scratch/troxlflo/BA/data/processed/unsealed_labels_v1_1105712
