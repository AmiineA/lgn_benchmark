#!/bin/bash
#SBATCH --job-name=lgn-single
#SBATCH --account=def-vidalthi
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# ── configurable via sbatch --export or by editing here ──────────────────────
DATASET=${DATASET:-adult}
SEED=${SEED:-0}
NUMERIC_ENCODING=${NUMERIC_ENCODING:-onehot}
# ─────────────────────────────────────────────────────────────────────────────

PROJECT=/home/amineamr/projects/def-vidalthi/amineamr/lgn
VENV=$PROJECT/env
BENCH=$PROJECT/lgn_benchmark

module purge
module load python/3.10 cuda/12.2

source $VENV/bin/activate

cd $BENCH

# Pick config based on dataset (matches run_benchmark.py's _CONFIGS)
if [ "$DATASET" = "adult" ]; then
    K=256; L=5; TAU=13.333; NUM_ITERATIONS=100000; BATCH_SIZE=128; EVAL_FREQ=2000
elif [ "$DATASET" = "breast_cancer" ]; then
    K=128; L=5; TAU=10.0;   NUM_ITERATIONS=600;    BATCH_SIZE=100; EVAL_FREQ=200
elif [ "$DATASET" = "compas" ]; then
    # tau=6.666 chosen from a grid search over 3.333/6.666/10/20/33.333/66.666,
    # 3 seeds each (see aggregate_compas_tau_grid.py). k=201: nearest multiple
    # of 3 to 200 (GroupSum needs k divisible by C=3 classes).
    K=201; L=4; TAU=6.666;  NUM_ITERATIONS=97400;  BATCH_SIZE=100; EVAL_FREQ=9740
else
    echo "Unknown dataset: $DATASET"; exit 1
fi

python scripts/train_lgn.py \
    --dataset "$DATASET" \
    --k $K --l $L --tau $TAU \
    --num-iterations $NUM_ITERATIONS \
    --batch-size $BATCH_SIZE \
    --eval-freq $EVAL_FREQ \
    --numeric-encoding "$NUMERIC_ENCODING" \
    --seed $SEED \
    --out $BENCH/saved_models

echo "Done: $DATASET seed=$SEED enc=$NUMERIC_ENCODING"
