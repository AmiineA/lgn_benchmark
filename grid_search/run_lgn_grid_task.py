"""
Execute one (l, k, tau) combo from lgn_grid_config.DATASET_GRIDS[dataset]
across all 10 seeds, sequentially, as one SLURM array task (see
slurm/lgn_grid_search.sh). Every dataset has exactly 150 combos, so the same
--array=0-149 works for any --dataset.

Output layout, under grid_search/runs/ by default -- kept fully separate
from saved_models/ (production checkpoints) and aggregated_runs/ (their
aggregates), so this large/disposable grid-search output never mixes with
those (mirrors slurm/lgn_compas_tau_grid_multiseed.sh's directory pattern):
    <out>/<dataset>/<combo_dir>/<dataset>/lgn_l{l}_k{k}_seed{s}_onehot.json
(the inner <dataset> is train_lgn.py's own automatic info_path append.)

No model checkpoints are saved (train_lgn.py --no-checkpoint) -- only the
results JSON, per combo per seed.

Idempotent: skips any (combo, seed) whose JSON already exists, so a
partially-failed or requeued array task only redoes missing work.

Usage:
    python run_lgn_grid_task.py --dataset wdbc --task-id 0..89
"""

import argparse
import os
import subprocess
import sys

from lgn_grid_config import (DATASET_GRIDS, SEEDS, TRAIN_CFG, NUMERIC_ENCODING,
                             MAX_TRAIN_SAMPLES, combo_dir)

# train_lgn.py lives in scripts/, a sibling of this file's own grid_search/
# directory -- resolved relative to __file__ so this works regardless of CWD.
_TRAIN_LGN_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "train_lgn.py")


def _stem(l, k, seed, numeric_encoding):
    suffix = "thermo" if numeric_encoding == "thermometer" else "onehot"
    return f"lgn_l{l}_k{k}_seed{seed}_{suffix}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=list(DATASET_GRIDS.keys()))
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--out", default="grid_search/runs",
                        help="Separate from saved_models/ (production checkpoints) and "
                             "aggregated_runs/ (their aggregates) on purpose.")
    args = parser.parse_args()

    grid = DATASET_GRIDS[args.dataset]
    if not (0 <= args.task_id < len(grid)):
        raise SystemExit(f"--task-id {args.task_id} out of range [0, {len(grid) - 1}] "
                          f"for dataset={args.dataset}")

    combo = grid[args.task_id]
    dataset, l, k, tau = combo["dataset"], combo["l"], combo["k"], combo["tau"]
    cfg = TRAIN_CFG[dataset]

    # train_lgn.py appends /dataset/ to whatever --out it's given.
    combo_out = os.path.join(args.out, dataset, combo_dir(combo))
    result_dir = os.path.join(combo_out, dataset)

    print(f"[task {args.task_id}/{len(grid) - 1}] dataset={dataset} l={l} k={k} tau={tau} "
          f"-> {result_dir}")

    for seed in SEEDS:
        json_path = os.path.join(result_dir, f"{_stem(l, k, seed, NUMERIC_ENCODING)}.json")
        if os.path.exists(json_path):
            print(f"  seed={seed}: already done, skipping")
            continue
        cmd = [
            sys.executable, _TRAIN_LGN_PATH,
            "--dataset", dataset,
            "--k", str(k), "--l", str(l), "--tau", str(tau),
            "--num-iterations", str(cfg["num_iterations"]),
            "--batch-size", str(cfg["batch_size"]),
            "--eval-freq", str(cfg["eval_freq"]),
            "--numeric-encoding", NUMERIC_ENCODING,
            "--no-checkpoint",
            "--seed", str(seed),
            "--out", combo_out,
        ]
        if dataset in MAX_TRAIN_SAMPLES:
            cmd += ["--max-train-samples", str(MAX_TRAIN_SAMPLES[dataset])]
        print(f"  seed={seed}: {' '.join(cmd)}")
        ret = subprocess.run(cmd, check=False)
        if ret.returncode != 0:
            print(f"  [ERROR] seed={seed} exited non-zero, continuing with remaining seeds")

    print(f"[task {args.task_id}] done")


if __name__ == "__main__":
    main()
