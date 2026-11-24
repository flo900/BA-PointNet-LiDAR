#!/bin/bash
#SBATCH --job-name=av_categories_v1
#SBATCH --partition=earth-5
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/av_categories_v1_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/av_categories_v1_%j.err
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
/cfs/earth/scratch/troxlflo/.conda/envs/ba_rgb/bin/python -u \
  /net/home/troxlflo/BA/Projektarbeit-2/scripts/evaluate_av_categories_v1.py \
  --output-dir "/cfs/earth/scratch/troxlflo/BA/data/qa/av_categories_v1_${SLURM_JOB_ID}" \
  --export-points
