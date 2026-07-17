#!/bin/bash
#SBATCH --job-name=lgn-compas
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

# 4 layers x 200 neurons (k=201: nearest multiple of 3, required for
# compas's 3-way Low/Medium/High GroupSum output). tau=6.666 chosen from a
# grid search over 3.333/6.666/10/20/33.333/66.666, 3 seeds each (see
# aggregate_compas_tau_grid.py). num-iterations=97400 = 200 epochs at
# batch-size=100 (48638 train rows).
python scripts/train_lgn.py \
    --dataset compas \
    --k 201 --l 4 --tau 6.666 \
    --num-iterations 97400 \
    --batch-size 100 \
    --eval-freq 9740 \
    --numeric-encoding "$NUMERIC_ENCODING" \
    --seed $SLURM_ARRAY_TASK_ID \
    --out $BENCH/saved_models

echo "Done: compas seed=$SLURM_ARRAY_TASK_ID"
