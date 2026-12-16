#!/bin/bash
#SBATCH --job-name=swissimagers_mosaik_v1
#SBATCH --partition=earth-5
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/swissimagers_mosaik_v1_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/swissimagers_mosaik_v1_%j.err
set -euo pipefail
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
PYTHON=/cfs/earth/scratch/troxlflo/.conda/envs/ba_rgb/bin/python
SCRIPTS=/net/home/troxlflo/BA/Projektarbeit-2/scripts
# Use Rasterio's matching PROJ data; no inherited CLI-specific PROJ path.
unset PROJ_DATA PROJ_LIB || true
"$PYTHON" "$SCRIPTS/test_swissimagers_mosaik_fluglinien_v1.py"
"$PYTHON" "$SCRIPTS/swissimagers_mosaik_fluglinien_v1.py" \
  --input /cfs/earth/scratch/troxlflo/BA/data/raw/solothurn/SwissimageRS \
  --metadata /cfs/earth/scratch/troxlflo/BA/data/raw/solothurn/SwissimageRS/2023_p1_metadata.gpkg \
  --output "/cfs/earth/scratch/troxlflo/BA/data/intermediate/solothurn/swissimagers_fluglinien_v1_${SLURM_JOB_ID}"
