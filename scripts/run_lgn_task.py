#!/usr/bin/env python3
"""
Execute one (rung, k, tau) combo across all seeds, sequentially, as one SLURM
array task. Every
dataset has exactly N_COMBOS entries in its grid, so one --array bound works
for any --dataset, and each task does 10 seeds' worth of work rather than 1 --
fewer, larger array tasks schedule better than exploding seeds into the array.

Idempotent: skips any (combo, seed) whose result JSON already exists, so a
requeued or partially-failed array task only redoes missing work.

    python scripts/run_lgn_task.py --dataset compas --task-id 0..23
"""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lgn_grid_config import DATASET_GRIDS, SEEDS, train_cfg, combo_dir  # noqa: E402
from sizes import lgn_name  # noqa: E402

_TRAIN_LGN = Path(__file__).resolve().parent / "train_lgn.py"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(DATASET_GRIDS.keys()))
    p.add_argument("--task-id", type=int, required=True)
    p.add_argument("--val-fraction", type=float, default=0.0,
                   help="select on a held-out part of the training split; use "
                        "a separate --out, since finished runs are skipped")
    p.add_argument("--out", default="results/lgn")
    args = p.parse_args()

    grid = DATASET_GRIDS[args.dataset]
    if not (0 <= args.task_id < len(grid)):
        raise SystemExit(f"--task-id {args.task_id} out of range "
                         f"[0, {len(grid) - 1}] for dataset={args.dataset}")

    combo = grid[args.task_id]
    cfg = train_cfg(args.dataset, args.val_fraction)
    out_dir = Path(args.out) / combo_dir(combo)

    print(f"[task {args.task_id}/{len(grid) - 1}] {args.dataset} "
          f"rung={combo['rung']} l={combo['l']} k={combo['k']} tau={combo['tau']:g} "
          f"iters={cfg['num_iterations']} -> {out_dir}")

    for seed in SEEDS:
        stem = lgn_name(combo['l'], combo['k'], combo['tau'], seed)
        result_json = out_dir / args.dataset / f"{stem}.json"
        if result_json.is_file():
            print(f"  seed={seed}: already done, skipping")
            continue
        print(f"  seed={seed}: training...", flush=True)
        subprocess.run([
            sys.executable, str(_TRAIN_LGN),
            "--dataset", args.dataset, "--k", str(combo["k"]), "--l", str(combo["l"]),
            "--tau", f"{combo['tau']:g}", "--seed", str(seed), "--rung", combo["rung"],
            "--num-iterations", str(cfg["num_iterations"]),
            "--batch-size", str(cfg["batch_size"]),
            "--eval-freq", str(cfg["eval_freq"]),
            "--val-fraction", str(args.val_fraction),
            "--no-checkpoint",             # the grid keeps results JSONs only;
                                            # the winning (rung, tau) is retrained
                                            # with a checkpoint afterwards
            "--out", str(out_dir),
        ], check=True)

    print(f"done: {args.dataset} task {args.task_id}")


if __name__ == "__main__":
    main()
