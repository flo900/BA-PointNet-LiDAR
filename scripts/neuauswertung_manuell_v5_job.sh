#!/bin/bash
#SBATCH --job-name=manual_rescore_v5
#SBATCH --partition=earth-5
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/manual_rescore_v5_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/manual_rescore_v5_%j.err
set -euo pipefail
/cfs/earth/scratch/troxlflo/.conda/envs/ba_rgb/bin/python -u \
 /net/home/troxlflo/BA/Projektarbeit-2/scripts/neuauswertung_manuell_v5.py \
 --reference /cfs/earth/scratch/troxlflo/BA/data/qa/manuelle_testreferenz_v5/Manuelle_referenz_testgebiet_v5_geprueft.gpkg \
 --data-dir /cfs/earth/scratch/troxlflo/BA/data/processed/waedenswil_pointnet_split_B_rgb_v1 \
 --previous-evaluation /cfs/earth/scratch/troxlflo/BA/data/qa/manual_test_models_v1_1179804 \
 --output-dir "/cfs/earth/scratch/troxlflo/BA/data/qa/manual_rescore_v5_${SLURM_JOB_ID}"
