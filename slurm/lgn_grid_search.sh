#!/bin/bash
#SBATCH --job-name=lgn-grid
#SBATCH --account=def-vidalthi
#SBATCH --array=0-149
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

# LGN hyperparameter grid search (k=width, l=depth, tau) -- one dataset per
# submission, all 150 (l, k, tau) combos as one SLURM array (see
# lgn_grid_config.py for how the grid is built; every dataset has exactly
# 150 combos so this one --array size works for any of them). Each array
# task runs all 10 seeds for its one combo sequentially
# (run_lgn_grid_task.py) and saves only the results JSON, no checkpoints.
# k spans [in_dim/2, in_dim*3] (10 points) -- wide enough that small/mid/
# large model-size buckets picked from the results later are meaningfully
# different in gate count, not just ~1.67x apart the way depth alone is.
#
# Run "one or two datasets per day" by submitting separately (--job-name
# makes each array individually identifiable in squeue/scancel/logs):
#   sbatch --job-name=lgn-grid-wdbc          --export=DATASET=wdbc          slurm/lgn_grid_search.sh
#   sbatch --job-name=lgn-grid-diabetes      --export=DATASET=diabetes      slurm/lgn_grid_search.sh
#   sbatch --job-name=lgn-grid-breast_cancer --export=DATASET=breast_cancer slurm/lgn_grid_search.sh
#   sbatch --job-name=lgn-grid-adult         --export=DATASET=adult         slurm/lgn_grid_search.sh   # subsampled to 600 train rows
#   sbatch --job-name=lgn-grid-compas        --export=DATASET=compas        slurm/lgn_grid_search.sh   # subsampled to 600 train rows
#
# python lgn_grid_config.py                 # print the full combo list + train_cfg per dataset
# python lgn_grid_config.py --verify-dims    # re-check in_dim/n_classes/n_train assumptions
# python aggregate_lgn_grid.py --dataset $DATASET   # once done

# ── configurable via sbatch --export ─────────────────────────────────────────
DATASET=${DATASET:?"pass --export=DATASET=<adult|breast_cancer|compas|wdbc|diabetes>"}
# ─────────────────────────────────────────────────────────────────────────────

PROJECT=/home/amineamr/projects/def-vidalthi/amineamr/lgn
VENV=$PROJECT/env
BENCH=$PROJECT/lgn_benchmark

module purge
module load python/3.10 cuda/12.2

source $VENV/bin/activate

cd $BENCH

python grid_search/run_lgn_grid_task.py --dataset "$DATASET" --task-id $SLURM_ARRAY_TASK_ID \
    --out grid_search/runs

echo "Done: dataset=$DATASET task_id=$SLURM_ARRAY_TASK_ID"
