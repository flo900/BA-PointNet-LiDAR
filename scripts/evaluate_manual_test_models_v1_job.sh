#!/bin/bash
#SBATCH --job-name=manual_test_models_v1
#SBATCH --partition=earth-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/manual_test_models_v1_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/manual_test_models_v1_%j.err
set -e
source /net/home/troxlflo/BA/Projektarbeit-2/scripts/setup_env.sh
conda activate /cfs/earth/scratch/troxlflo/.conda/envs/ba_pointnet
python -u /net/home/troxlflo/BA/Projektarbeit-2/scripts/evaluate_manual_test_models_v1.py \
 --reference-dir /cfs/earth/scratch/troxlflo/BA/data/qa/manual_test_prepare_all6_v2_1179701 \
 --data-dir /cfs/earth/scratch/troxlflo/BA/data/processed/waedenswil_pointnet_split_B_rgb_v1 \
 --lidar-dir /cfs/earth/scratch/troxlflo/BA/data/processed/waedenswil_pointnet_split_B_v1 \
 --nir-dir /cfs/earth/scratch/troxlflo/BA/data/processed/nir_test_v1_1179733 \
 --output-dir "/cfs/earth/scratch/troxlflo/BA/data/qa/manual_test_models_v1_${SLURM_JOB_ID}" \
 --batch-size 4
