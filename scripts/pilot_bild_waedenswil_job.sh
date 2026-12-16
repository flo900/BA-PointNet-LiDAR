#!/bin/bash
#SBATCH --job-name=pilot_bild
#SBATCH --partition=earth-5
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/pilot_bild_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/pilot_bild_%j.err
set -eo pipefail
repo=/net/home/troxlflo/BA/Projektarbeit-2
data=/cfs/earth/scratch/troxlflo/BA/data
unset PROJ_DATA PROJ_LIB
/cfs/earth/scratch/troxlflo/.conda/envs/ba_rgb/bin/python -u "$repo/scripts/export_inference_images.py" \
 --source "$data/qa/pilot_waedenswil_1439317" --expected 32 \
 --rgb "$data/raw/swissimage_2025_rgb" --year 2025 \
 --nir "$data/raw/NIR/SwissimageRS1.tif" \
 --out "$data/qa/pilot_bild_waedenswil_${SLURM_JOB_ID}"
