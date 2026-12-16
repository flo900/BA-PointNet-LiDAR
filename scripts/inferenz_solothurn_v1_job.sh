#!/bin/bash
#SBATCH --job-name=so_inferenz_full
#SBATCH --partition=earth-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/so_inferenz_full_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/so_inferenz_full_%j.err
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/setup_env.sh
conda activate /cfs/earth/scratch/troxlflo/.conda/envs/ba_pointnet
python -u scripts/inferenz_solothurn_v1.py
