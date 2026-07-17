#!/bin/bash
#SBATCH --job-name=lgn-enc-full
#SBATCH --account=def-vidalthi
#SBATCH --array=0-39
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

# Full-dataset (no subsampling) adult/compas thermo-vs-onehot comparison,
# for the report table -- fixes the earlier version of that table, which
# trained adult/compas on the 600-row grid-search subsample while
# breast_cancer/wdbc/diabetes already used their full train sets.
#
# Uses each dataset's "large" config (adult: l=5 k=348 tau=43.5; compas:
# l=5 k=81 tau=5.2), 200 epochs at batch_size=100 computed against the FULL
# train size (adult: 60400 iters; compas: 97400 iters) -- much longer than
# the 600-row-subsampled runs elsewhere in this project.
#
# 40 tasks = 2 datasets x 2 encodings x 10 seeds, one training run each
# (see run_encoding_compare_full_task.py). No checkpoints saved.
#
# python scripts/run_encoding_compare_full_task.py --task-id 0   # print/run a single combo locally
# aggregate afterward with a short one-off script over grid_search/encoding_compare_full/

PROJECT=/home/amineamr/projects/def-vidalthi/amineamr/lgn
VENV=$PROJECT/env
BENCH=$PROJECT/lgn_benchmark

module purge
module load python/3.10 cuda/12.2

source $VENV/bin/activate

cd $BENCH

python scripts/run_encoding_compare_full_task.py --task-id $SLURM_ARRAY_TASK_ID

echo "Done: task_id=$SLURM_ARRAY_TASK_ID"
