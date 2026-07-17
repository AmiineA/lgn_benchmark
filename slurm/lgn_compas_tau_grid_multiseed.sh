#!/bin/bash
#SBATCH --job-name=lgn-compas-tau-ms
#SBATCH --account=def-vidalthi
#SBATCH --array=0-5
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

# Multi-seed tau grid search on compas: each array task trains SEEDS seeds at
# one fixed tau, so tau values can be compared by mean +/- std test_acc
# instead of a single run each (a lone seed per tau can't tell you whether a
# ranking is robust, or just an artifact of that particular random init).
#
# All seeds/taus share the same architecture and data pipeline, so the only
# things that differ run-to-run are tau (across array tasks) and the random
# init/data order (across seeds within a task).
#
# 4 layers x 200 neurons/layer -> k=201 (nearest multiple of 3; GroupSum
# needs k divisible by C=3 for compas's Low/Medium/High output).
#
# --num-iterations = 200 epochs at batch_size=100:
#   48638 train rows / 100 = 487 batches/epoch (last batch partial)
#   487 * 200 epochs = 97400 iterations
#
# tau grid (array index -> tau): 0->3.333, 1->6.666, 2->10, 3->20, 4->33.333, 5->66.666
TAUS=(3.333 6.666 10 20 33.333 66.666)
TAU=${TAUS[$SLURM_ARRAY_TASK_ID]}
SEEDS=(0 1 2)

K=201
L=4
NUM_ITERATIONS=97400
BATCH_SIZE=100
EVAL_FREQ=9740

PROJECT=/home/amineamr/projects/def-vidalthi/amineamr/lgn
VENV=$PROJECT/env
BENCH=$PROJECT/lgn_benchmark

module purge
module load python/3.10 cuda/12.2

source $VENV/bin/activate

cd $BENCH

for SEED in "${SEEDS[@]}"; do
    echo "=== compas tau=$TAU seed=$SEED ==="
    python scripts/train_lgn.py \
        --dataset compas \
        --k $K --l $L --tau $TAU \
        --num-iterations $NUM_ITERATIONS \
        --batch-size $BATCH_SIZE \
        --eval-freq $EVAL_FREQ \
        --numeric-encoding onehot \
        --seed $SEED \
        --out $BENCH/saved_models/compas_tau_grid/tau_${TAU}
done

echo "Done: compas tau=$TAU k=$K l=$L seeds=${SEEDS[*]}"
