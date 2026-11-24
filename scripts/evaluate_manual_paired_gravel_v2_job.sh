#!/bin/bash
#SBATCH --job-name=manual_paired_gravel_v2
#SBATCH --partition=earth-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/manual_paired_gravel_v2_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/manual_paired_gravel_v2_%j.err
set -e
source /net/home/troxlflo/BA/Projektarbeit-2/scripts/setup_env.sh
conda activate /cfs/earth/scratch/troxlflo/.conda/envs/ba_pointnet
python -u /net/home/troxlflo/BA/Projektarbeit-2/scripts/evaluate_manual_paired_gravel_v2.py \
 --data-dir /cfs/earth/scratch/troxlflo/BA/data/processed/waedenswil_pointnet_split_B_rgb_v1 \
 --nir-dir /cfs/earth/scratch/troxlflo/BA/data/processed/nir_v1_1145813 \
 --reference /cfs/earth/scratch/troxlflo/BA/data/qa/manuelle_referenz_v2/manuelle_referenz_unsealed_v1.gpkg \
 --clean-reference /cfs/earth/scratch/troxlflo/BA/data/qa/manuelle_referenz_v1/garten_referenz_auswertung_v1.gpkg \
 --rgb-run /cfs/earth/scratch/troxlflo/BA/runs/paired_gravel_v2_1147219_0 \
 --nir-run /cfs/earth/scratch/troxlflo/BA/runs/paired_gravel_v2_1147219_1 \
 --previous-evaluation /cfs/earth/scratch/troxlflo/BA/data/qa/manual_rgb_nir6_v1_1146607 \
 --output-dir /cfs/earth/scratch/troxlflo/BA/data/qa/manual_paired_gravel_v2_${SLURM_JOB_ID}
