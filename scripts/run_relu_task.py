#!/usr/bin/env python3
"""
Execute one ReLU architecture across all seeds, sequentially, as one SLURM
array task. Same pattern as run_lgn_task.py.

    python scripts/run_relu_task.py --dataset compas --task-id 0..7
"""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from relu_grid_config import DATASET_GRIDS, SEEDS  # noqa: E402
from sizes import relu_name  # noqa: E402

_TRAIN_RELU = Path(__file__).resolve().parent / "train_relu.py"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(DATASET_GRIDS.keys()))
    p.add_argument("--task-id", type=int, required=True)
    p.add_argument("--select-fraction", type=float, default=0.0,
                   help="early stopping, with the width judged on this held-out "
                        "share of the training split; use a separate --out")
    p.add_argument("--out", default="results/relu")
    args = p.parse_args()

    grid = DATASET_GRIDS[args.dataset]
    if not (0 <= args.task_id < len(grid)):
        raise SystemExit(f"--task-id {args.task_id} out of range "
                         f"[0, {len(grid) - 1}] for dataset={args.dataset}")

    combo = grid[args.task_id]
    print(f"[task {args.task_id}/{len(grid) - 1}] {args.dataset} arch={combo['arch']}")

    for seed in SEEDS:
        stem = relu_name(combo['arch'], seed)
        result_json = Path(args.out) / args.dataset / f"{stem}.json"
        if result_json.is_file():
            print(f"  seed={seed}: already done, skipping")
            continue
        print(f"  seed={seed}: training...", flush=True)
        subprocess.run([
            sys.executable, str(_TRAIN_RELU),
            "--dataset", args.dataset, "--arch", combo["arch"], "--seed", str(seed),
            "--out", args.out,
            # Patience in epochs: at 50, some 4-unit networks on German Credit
            # (3 steps per epoch) stopped before learning anything.
            *(["--early-stopping", "--n-iter-no-change", "200", "--no-checkpoint",
               "--select-fraction", str(args.select_fraction)]
              if args.select_fraction else []),
        ], check=True)

    print(f"done: {args.dataset} task {args.task_id}")


if __name__ == "__main__":
    main()
