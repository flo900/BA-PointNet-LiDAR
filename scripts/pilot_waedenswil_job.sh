#!/bin/bash
#SBATCH --job-name=pilot_lidar
#SBATCH --partition=earth-5
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/pilot_lidar_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/pilot_lidar_%j.err
set -eo pipefail
repo=/net/home/troxlflo/BA/Projektarbeit-2
source "$repo/scripts/setup_env.sh"
conda activate /cfs/earth/scratch/troxlflo/.conda/envs/ba_lidar
python -u "$repo/scripts/preprocess_inference.py" --config "$repo/configs/waedenswil.yaml" \
    --tile 2691-1232 --chunks 42 43 --compare \
    --out "/cfs/earth/scratch/troxlflo/BA/data/qa/pilot_waedenswil_${SLURM_JOB_ID}"
