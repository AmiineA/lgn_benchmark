"""
One (dataset, encoding, seed) run of the adult/compas full-dataset
thermo-vs-onehot comparison, for the report table -- unlike
run_encoding_compare.py, this trains on the FULL train set (no
max_train_samples subsampling) and tests on the full test set, matching
how breast_cancer/wdbc/diabetes were already done for that same table.

Uses each dataset's "large" config from the small/mid/large selection
(adult: l=5 k=348 tau=43.5; compas: l=5 k=81 tau=5.2) and the standard
200-epochs-at-batch-100 rule, but computed against the FULL train size
(adult: 30162 rows -> 60400 iters; compas: 48638 rows -> 97400 iters), not
the 600-row subsample used elsewhere in this project for compute reasons.

40 total combos (2 datasets x 2 encodings x 10 seeds), one per SLURM array
task (see slurm/encoding_compare_full.sh). No checkpoints saved -- only
the results JSON, matching the rest of this comparison.

Usage:
    python scripts/run_encoding_compare_full_task.py --task-id 0..39
"""

import argparse
import math
import os
import subprocess
import sys

_TRAIN_LGN_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_lgn.py")

LARGE_CONFIGS = {
    "adult":  {"l": 5, "k": 348, "tau": 43.5},
    "compas": {"l": 5, "k": 81,  "tau": 5.2},
}

# Full (unsampled) train-set sizes -- drives num_iterations at 200 epochs, batch_size=100.
N_TRAIN_FULL = {"adult": 30162, "compas": 48638}

DATASETS = ["adult", "compas"]
ENCODINGS = ["onehot", "thermometer"]
SEEDS = list(range(10))

OUT_ROOT = "grid_search/encoding_compare_full"


def train_cfg(dataset):
    n_train = N_TRAIN_FULL[dataset]
    num_iterations = math.ceil(n_train / 100) * 200
    return {"num_iterations": num_iterations, "batch_size": 100, "eval_freq": num_iterations // 5}


def build_combos():
    combos = []
    for dataset in DATASETS:
        for encoding in ENCODINGS:
            for seed in SEEDS:
                combos.append({"dataset": dataset, "encoding": encoding, "seed": seed})
    return combos


COMBOS = build_combos()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--out", default=OUT_ROOT)
    args = parser.parse_args()

    if not (0 <= args.task_id < len(COMBOS)):
        raise SystemExit(f"--task-id {args.task_id} out of range [0, {len(COMBOS) - 1}]")

    combo = COMBOS[args.task_id]
    dataset, encoding, seed = combo["dataset"], combo["encoding"], combo["seed"]
    cfg = LARGE_CONFIGS[dataset]
    cfg_train = train_cfg(dataset)

    out_dir = os.path.join(args.out, dataset, encoding)
    enc_suffix = "thermo" if encoding == "thermometer" else "onehot"
    stem = f"lgn_l{cfg['l']}_k{cfg['k']}_seed{seed}_{enc_suffix}"
    json_path = os.path.join(out_dir, dataset, f"{stem}.json")

    print(f"[task {args.task_id}/{len(COMBOS) - 1}] dataset={dataset} encoding={encoding} seed={seed} "
          f"l={cfg['l']} k={cfg['k']} tau={cfg['tau']} iters={cfg_train['num_iterations']} (full dataset)")

    if os.path.exists(json_path):
        print(f"  already done, skipping: {json_path}")
        return

    cmd = [
        sys.executable, _TRAIN_LGN_PATH,
        "--dataset", dataset,
        "--k", str(cfg["k"]), "--l", str(cfg["l"]), "--tau", str(cfg["tau"]),
        "--num-iterations", str(cfg_train["num_iterations"]),
        "--batch-size", str(cfg_train["batch_size"]),
        "--eval-freq", str(cfg_train["eval_freq"]),
        "--numeric-encoding", encoding,
        "--no-checkpoint",
        "--seed", str(seed),
        "--out", out_dir,
    ]
    print("  " + " ".join(cmd))
    ret = subprocess.run(cmd, check=False)
    if ret.returncode != 0:
        print(f"  [ERROR] task {args.task_id} exited non-zero")
        sys.exit(1)
    print(f"[task {args.task_id}] done")


if __name__ == "__main__":
    main()
