#!/bin/bash
#SBATCH --job-name=lgn-compas-tau
#SBATCH --account=def-vidalthi
#SBATCH --array=0-4
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

# 4 layers x 200 neurons/layer, tau grid search on compas.
#
# k=201 not 200: GroupSum requires k divisible by C=3 (compas has 3 classes:
# Low/Medium/High), and 201 is the nearest multiple of 3 to the requested 200.
#
# --num-iterations = 200 epochs at batch_size=100:
#   48638 train rows / 100 = 487 batches/epoch (last batch partial, drop_last=False)
#   487 * 200 epochs = 97400 iterations
#
# tau grid (array index -> tau): 0->1, 1->1/0.3, 2->1/0.1, 3->1/0.03, 4->1/0.01
TAUS=(1 3.333 10 33.333 100)
TAU=${TAUS[$SLURM_ARRAY_TASK_ID]}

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

python scripts/train_lgn.py \
    --dataset compas \
    --k $K --l $L --tau $TAU \
    --num-iterations $NUM_ITERATIONS \
    --batch-size $BATCH_SIZE \
    --eval-freq $EVAL_FREQ \
    --numeric-encoding onehot \
    --seed 0 \
    --out $BENCH/saved_models/compas_tau_grid/tau_${TAU}

echo "Done: compas tau=$TAU k=$K l=$L"
