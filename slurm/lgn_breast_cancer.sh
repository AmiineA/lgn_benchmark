#!/bin/bash
#SBATCH --job-name=lgn-breast
#SBATCH --account=def-vidalthi
#SBATCH --array=0-9
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

# ── configurable via sbatch --export ─────────────────────────────────────────
NUMERIC_ENCODING=${NUMERIC_ENCODING:-onehot}
# ─────────────────────────────────────────────────────────────────────────────

PROJECT=/home/amineamr/projects/def-vidalthi/amineamr/lgn
VENV=$PROJECT/env
BENCH=$PROJECT/lgn_benchmark

module purge
module load python/3.10 cuda/12.2

source $VENV/bin/activate

cd $BENCH

python scripts/train_lgn.py \
    --dataset breast_cancer \
    --k 128 --l 5 --tau 10.0 \
    --num-iterations 600 \
    --batch-size 100 \
    --eval-freq 200 \
    --numeric-encoding "$NUMERIC_ENCODING" \
    --seed $SLURM_ARRAY_TASK_ID \
    --out $BENCH/saved_models

echo "Done: breast_cancer seed=$SLURM_ARRAY_TASK_ID enc=$NUMERIC_ENCODING"
