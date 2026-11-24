#!/bin/bash
#SBATCH --job-name=gravel_labels_v2
#SBATCH --partition=earth-5
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/gravel_labels_v2_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/gravel_labels_v2_%j.err
set -e
/cfs/earth/scratch/troxlflo/.conda/envs/ba_rgb/bin/python -u \
 /net/home/troxlflo/BA/Projektarbeit-2/scripts/create_gravel_labels_v2.py \
 --source-dir /cfs/earth/scratch/troxlflo/BA/data/processed/waedenswil_pointnet_split_B_rgb_v1 \
 --previous-overlay /cfs/earth/scratch/troxlflo/BA/data/processed/unsealed_labels_v1_1105712 \
 --reference /cfs/earth/scratch/troxlflo/BA/data/qa/Kiesplatz_layer/Kiesplatz.gpkg \
 --output-dir "/cfs/earth/scratch/troxlflo/BA/data/processed/gravel_labels_v2_${SLURM_JOB_ID}"
