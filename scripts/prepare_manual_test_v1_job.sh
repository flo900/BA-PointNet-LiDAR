#!/bin/bash
#SBATCH --job-name=manual_test_prepare_all6_v2
#SBATCH --partition=earth-5
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/manual_test_prepare_all6_v2_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/manual_test_prepare_all6_v2_%j.err
set -e
/cfs/earth/scratch/troxlflo/.conda/envs/ba_rgb/bin/python -u \
 /net/home/troxlflo/BA/Projektarbeit-2/scripts/prepare_manual_test_v1.py \
 --reference /cfs/earth/scratch/troxlflo/BA/data/qa/manuelle_testreferenz_v3/Manuelle_referenz_testgebiet_v3.gpkg \
 --data-dir /cfs/earth/scratch/troxlflo/BA/data/processed/waedenswil_pointnet_split_B_rgb_v1 \
 --nir-dir /cfs/earth/scratch/troxlflo/BA/data/processed/nir_v1_1145813 \
 --output-dir "/cfs/earth/scratch/troxlflo/BA/data/qa/manual_test_prepare_all6_v2_${SLURM_JOB_ID}"
