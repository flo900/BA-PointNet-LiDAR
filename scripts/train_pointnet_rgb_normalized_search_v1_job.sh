#!/bin/bash
#SBATCH --job-name=rgb_search_v1
#SBATCH --partition=earth-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-11%2
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/rgb_search_v1_%A_%a.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/rgb_search_v1_%A_%a.err
set -eo pipefail
source /net/home/troxlflo/BA/Projektarbeit-2/scripts/setup_env.sh
conda activate /cfs/earth/scratch/troxlflo/.conda/envs/ba_pointnet
SEARCH_WEIGHTS=(0.4 0.6 0.8)
SEARCH_LRS=(0.001 0.0005)
SEARCH_AUGS=(off mild)
SEARCH_TASK=${SLURM_ARRAY_TASK_ID:?Submit as array}
if (( SEARCH_TASK < 0 || SEARCH_TASK > 11 )); then exit 2; fi
SEARCH_W=${SEARCH_WEIGHTS[$((SEARCH_TASK / 4))]}
SEARCH_LR=${SEARCH_LRS[$(((SEARCH_TASK / 2) % 2))]}
SEARCH_AUG=${SEARCH_AUGS[$((SEARCH_TASK % 2))]}
SEARCH_RUN="/cfs/earth/scratch/troxlflo/BA/runs/rgb_search_v1_${SLURM_ARRAY_JOB_ID}_${SEARCH_TASK}"
echo "task=$SEARCH_TASK impervious_weight=$SEARCH_W max_lr=$SEARCH_LR augmentation=$SEARCH_AUG output=$SEARCH_RUN"
python -u /net/home/troxlflo/BA/Projektarbeit-2/scripts/train_pointnet_rgb_normalized_search_v1.py \
    --data-dir /cfs/earth/scratch/troxlflo/BA/data/processed/waedenswil_pointnet_split_B_rgb_v1 \
    --baseline-run-dir /cfs/earth/scratch/troxlflo/BA/runs/train_split_B_b24_1065610 \
    --output-dir "$SEARCH_RUN" --impervious-weight "$SEARCH_W" --max-lr "$SEARCH_LR" \
    --rgb-augmentation "$SEARCH_AUG" --epochs 50 --batch-size 24 --num-workers 2 --patience 10 --seed 42
