#!/bin/bash
#SBATCH --job-name=ba_prep
#SBATCH --partition=earth-5
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/ba_prep_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/ba_prep_%j.err
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/setup_env.sh
envs=/cfs/earth/scratch/troxlflo/.conda/envs
conda activate "$envs/ba_lidar"
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u workflow_parallel/scripts/run.py "$1" --rgb-python "$envs/ba_rgb/bin/python" --mode "${2:-pilot}" --batch "${3:-}"
