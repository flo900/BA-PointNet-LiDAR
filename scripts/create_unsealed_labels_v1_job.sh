#!/bin/bash
#SBATCH --job-name=unsealed_labels_v1
#SBATCH --partition=earth-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/unsealed_labels_v1_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/unsealed_labels_v1_%j.err
set -e
source /net/home/troxlflo/BA/Projektarbeit-2/scripts/setup_env.sh
conda activate ba_lidar
python -u /net/home/troxlflo/BA/Projektarbeit-2/scripts/create_unsealed_labels_v1.py \
 --source-dir /cfs/earth/scratch/troxlflo/BA/data/processed/waedenswil_pointnet_split_B_rgb_v1 \
 --buffer /cfs/earth/scratch/troxlflo/BA/data/raw/swisstlm3d/swisstlm3d_buffer.gpkg \
 --layer buffered \
 --output-dir /cfs/earth/scratch/troxlflo/BA/data/processed/unsealed_labels_v1_${SLURM_JOB_ID}
