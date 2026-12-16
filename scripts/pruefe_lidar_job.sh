#!/bin/bash
#SBATCH --job-name=qa_lidar
#SBATCH --partition=earth-5
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/qa_lidar_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/qa_lidar_%j.err
set -eo pipefail
repo=/net/home/troxlflo/BA/Projektarbeit-2
source "$repo/scripts/setup_env.sh"
conda activate /cfs/earth/scratch/troxlflo/.conda/envs/ba_lidar
export RAYON_NUM_THREADS=2
python -u "$repo/scripts/pruefe_lidar.py" \
    --config "$repo/configs/solothurn.yaml" \
    --urls "$repo/configs/lidar_urls.csv" \
    --out "/cfs/earth/scratch/troxlflo/BA/data/qa/qa_lidar_${SLURM_JOB_ID}"
