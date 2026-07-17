#!/bin/bash
#SBATCH --job-name=lgn-adult
#SBATCH --account=def-vidalthi
#SBATCH --array=0-9
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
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
    --dataset adult \
    --k 256 --l 5 --tau 13.333 \
    --num-iterations 100000 \
    --numeric-encoding "$NUMERIC_ENCODING" \
    --seed $SLURM_ARRAY_TASK_ID \
    --out $BENCH/saved_models

echo "Done: adult seed=$SLURM_ARRAY_TASK_ID"
