#!/bin/bash
#SBATCH --job-name=manual_ground_v7
#SBATCH --partition=earth-5
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/manual_ground_v7_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/manual_ground_v7_%j.err
set -euo pipefail
/cfs/earth/scratch/troxlflo/.conda/envs/ba_rgb/bin/python -u \
 /net/home/troxlflo/BA/Projektarbeit-2/scripts/neuauswertung_bodennah_v7.py \
 --output-dir "/cfs/earth/scratch/troxlflo/BA/data/qa/manual_ground_v7_${SLURM_JOB_ID}"
