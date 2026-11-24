#!/bin/bash
#SBATCH --job-name=export_nir_test_v1
#SBATCH --partition=earth-5
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/export_nir_test_v1_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/export_nir_test_v1_%j.err
set -euo pipefail
/cfs/earth/scratch/troxlflo/.conda/envs/ba_rgb/bin/python -u \
 /net/home/troxlflo/BA/Projektarbeit-2/scripts/export_nir_test_v1.py \
 --source-dir /cfs/earth/scratch/troxlflo/BA/data/processed/waedenswil_pointnet_split_B_rgb_v1 \
 --training-nir-dir /cfs/earth/scratch/troxlflo/BA/data/processed/nir_v1_1145813 \
 --image /cfs/earth/scratch/troxlflo/BA/data/raw/NIR/SwissimageRS1.tif \
 --output-dir "/cfs/earth/scratch/troxlflo/BA/data/processed/nir_test_v1_${SLURM_JOB_ID}"
