#!/bin/bash
#SBATCH --job-name=swissimagers_qa_v1
#SBATCH --partition=earth-5
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/swissimagers_qa_v1_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/swissimagers_qa_v1_%j.err
set -euo pipefail
export PYTHONUNBUFFERED=1
export GDAL_CACHEMAX=256
/cfs/earth/scratch/troxlflo/.conda/envs/ba_rgb/bin/python \
  /net/home/troxlflo/BA/Projektarbeit-2/scripts/pruefe_swissimagers_ueberlappung_v1.py \
  --input /cfs/earth/scratch/troxlflo/BA/data/raw/solothurn/SwissimageRS \
  --output "/cfs/earth/scratch/troxlflo/BA/data/qa/swissimagers_qa_v1_${SLURM_JOB_ID}"
