#!/bin/bash
#SBATCH --job-name=checkpoint_audit_v1
#SBATCH --partition=earth-5
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/checkpoint_audit_v1_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/checkpoint_audit_v1_%j.err
set -e
source /net/home/troxlflo/BA/Projektarbeit-2/scripts/setup_env.sh
conda activate /cfs/earth/scratch/troxlflo/.conda/envs/ba_pointnet
python -u /net/home/troxlflo/BA/Projektarbeit-2/scripts/pruefe_modell_checkpoints_v1.py \
 --manifest /net/home/troxlflo/BA/Projektarbeit-2/scripts/checkpoint_pruefmanifest_v1.json \
 --output-dir "/cfs/earth/scratch/troxlflo/BA/data/qa/checkpoint_audit_v1_${SLURM_JOB_ID}"
