#!/bin/bash
#SBATCH --job-name=manual_rgb_nir6_v1
#SBATCH --partition=earth-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/manual_rgb_nir6_v1_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/manual_rgb_nir6_v1_%j.err
set -e
source /net/home/troxlflo/BA/Projektarbeit-2/scripts/setup_env.sh
conda activate /cfs/earth/scratch/troxlflo/.conda/envs/ba_pointnet
python -u /net/home/troxlflo/BA/Projektarbeit-2/scripts/evaluate_manual_rgb_nir6_v1.py \
 --data-dir /cfs/earth/scratch/troxlflo/BA/data/processed/waedenswil_pointnet_split_B_rgb_v1 \
 --nir-dir /cfs/earth/scratch/troxlflo/BA/data/processed/nir_v1_1145813 \
 --reference /cfs/earth/scratch/troxlflo/BA/data/qa/manuelle_referenz_v2/manuelle_referenz_unsealed_v1.gpkg \
 --clean-reference /cfs/earth/scratch/troxlflo/BA/data/qa/manuelle_referenz_v1/garten_referenz_auswertung_v1.gpkg \
 --rgb-run /cfs/earth/scratch/troxlflo/BA/runs/train_split_B_rgb_unsealed6_v1_1105715 \
 --nir-run /cfs/earth/scratch/troxlflo/BA/runs/train_split_B_rgb_nir_unsealed6_v1_1145908 \
 --output-dir /cfs/earth/scratch/troxlflo/BA/data/qa/manual_rgb_nir6_v1_${SLURM_JOB_ID}
