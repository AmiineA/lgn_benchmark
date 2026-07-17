"""
Retrain each dataset's "large" model config (from the grid search's
small/mid/large selection) under both numeric_encoding="onehot" and
"thermometer", 10 seeds each -- the grid search only ever used onehot and
saved no checkpoints, so this comparison needs fresh runs.

Same (l, k, tau) reused for both encodings: tau only depends on (k, C) via
the sqrt(k/C) rule, not on in_dim/encoding, and k already satisfies
k*2 >= in_dim for onehot, whose in_dim is >= thermometer's for the same
feature set, so the constraint holds for both without adjustment.

Usage:
    python scripts/run_encoding_compare.py
"""

import json
import os
import subprocess
import sys

# grid_search/ is a sibling top-level directory, not part of the
# lgn_benchmark package -- add the repo root so it's importable regardless
# of CWD (python's own sys.path[0] is this SCRIPT's directory, scripts/,
# which doesn't contain grid_search/).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from grid_search.lgn_grid_config import TRAIN_CFG, MAX_TRAIN_SAMPLES

_TRAIN_LGN_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_lgn.py")

LARGE_CONFIGS = {
    "adult":         {"l": 5, "k": 348, "tau": 43.5},
    "breast_cancer": {"l": 5, "k": 152, "tau": 28.8},
    "compas":        {"l": 5, "k": 81,  "tau": 5.2},
    "wdbc":          {"l": 5, "k": 900, "tau": 6.4},
    "diabetes":      {"l": 5, "k": 240, "tau": 36.1},
}

SEEDS = list(range(10))
OUT_ROOT = "grid_search/encoding_compare"


def main():
    results = {}
    for dataset, cfg in LARGE_CONFIGS.items():
        cfg_train = TRAIN_CFG[dataset]
        results[dataset] = {}
        for encoding in ["onehot", "thermometer"]:
            out_dir = os.path.join(OUT_ROOT, dataset, encoding)
            accs = []
            for seed in SEEDS:
                suffix = "thermo" if encoding == "thermometer" else "onehot"
                json_path = os.path.join(
                    out_dir, dataset,
                    f"lgn_l{cfg['l']}_k{cfg['k']}_seed{seed}_{suffix}.json")
                if not os.path.exists(json_path):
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
                    if dataset in MAX_TRAIN_SAMPLES:
                        cmd += ["--max-train-samples", str(MAX_TRAIN_SAMPLES[dataset])]
                    print(f"[{dataset}/{encoding}] seed={seed}: running...")
                    ret = subprocess.run(cmd, check=False, capture_output=True, text=True)
                    if ret.returncode != 0:
                        print(f"  [ERROR] {ret.stderr[-2000:]}")
                        continue
                with open(json_path) as f:
                    accs.append(json.load(f)["test_acc"])
            mean = sum(accs) / len(accs)
            std = (sum((a - mean) ** 2 for a in accs) / len(accs)) ** 0.5
            results[dataset][encoding] = {"mean": mean, "std": std, "n": len(accs), "accs": accs}
            print(f"[{dataset}/{encoding}] mean={mean:.4f} std={std:.4f} (n={len(accs)})")

    with open(os.path.join(OUT_ROOT, "summary.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {os.path.join(OUT_ROOT, 'summary.json')}")


if __name__ == "__main__":
    main()
