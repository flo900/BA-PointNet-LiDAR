#!/bin/bash
#SBATCH --job-name=garden_surface_v1
#SBATCH --partition=earth-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/garden_surface_v1_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/garden_surface_v1_%j.err
set -euo pipefail
export OMP_NUM_THREADS=4
/cfs/earth/scratch/troxlflo/.conda/envs/ba_rgb/bin/python -u \
 /net/home/troxlflo/BA/Projektarbeit-2/scripts/diagnose_surface_gardens_v1.py \
 --reference /cfs/earth/scratch/troxlflo/BA/data/qa/manuelle_referenz_v1/garten_referenz_auswertung_v1.gpkg \
 --lidar-dir /cfs/earth/scratch/troxlflo/BA/data/raw/lidar \
 --output-dir /cfs/earth/scratch/troxlflo/BA/data/qa/garden_surface_v1_${SLURM_JOB_ID}
