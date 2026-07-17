"""
Train and save (.pt checkpoint + results JSON) the small/mid/large LGN
config for each of the 5 datasets, one seed, for downstream robustness
analysis. Unlike the grid search and run_encoding_compare.py, checkpoints
ARE saved here (no --no-checkpoint) since the whole point is to load these
models again later.

Configs are the small/mid/large selections from the completed grid search
(see the "Small/mid/large model selection" writeup): for each of the three
tested widths k (smallest, geometric-mean-closest, largest), the best
(l, tau) combination across the full grid -- the grid search itself was run
under onehot, but l/k/tau don't need re-tuning for a different encoding:
tau depends only on (k, C) via the sqrt(k/C) rule, not on in_dim/encoding,
and k already satisfies k*2>=in_dim for onehot, whose in_dim is >=
thermometer's in_dim for the same feature set, so the constraint holds for
either encoding without adjustment (same reasoning as run_encoding_compare.py).

Saves to saved_models/<dataset>/lgn_l{l}_k{k}_seed{seed}_{onehot,thermo}.pt
-- same convention as every other checkpoint in this project. l/k/encoding
already uniquely identify which size a given file is (see MANIFEST written
alongside).

Usage:
    python scripts/train_small_mid_large.py
"""

import json
import os
import subprocess
import sys

# grid_search/ is a sibling top-level directory, not part of the
# lgn_benchmark package -- add the repo root so it's importable regardless
# of CWD (see run_encoding_compare.py for the same fix).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from grid_search.lgn_grid_config import TRAIN_CFG, MAX_TRAIN_SAMPLES

_TRAIN_LGN_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_lgn.py")

CONFIGS = {
    "adult":         {"small": {"l": 4, "k": 58,  "tau": 5.4},
                      "mid":   {"l": 5, "k": 156, "tau": 8.8},
                      "large": {"l": 5, "k": 348, "tau": 43.5}},
    "breast_cancer": {"small": {"l": 5, "k": 26,  "tau": 3.6},
                      "mid":   {"l": 4, "k": 58,  "tau": 5.4},
                      "large": {"l": 5, "k": 152, "tau": 28.8}},
    "compas":        {"small": {"l": 5, "k": 15,  "tau": 0.7},
                      "mid":   {"l": 5, "k": 36,  "tau": 3.5},
                      "large": {"l": 5, "k": 81,  "tau": 5.2}},
    "wdbc":          {"small": {"l": 5, "k": 150, "tau": 8.7},
                      "mid":   {"l": 4, "k": 332, "tau": 12.9},
                      "large": {"l": 5, "k": 900, "tau": 6.4}},
    "diabetes":      {"small": {"l": 4, "k": 40,  "tau": 4.5},
                      "mid":   {"l": 5, "k": 88,  "tau": 21.9},
                      "large": {"l": 5, "k": 240, "tau": 36.1}},
}

SEED = 0
NUMERIC_ENCODING = "thermometer"
OUT = "saved_models"


def main():
    manifest = {}
    for dataset, sizes in CONFIGS.items():
        cfg_train = TRAIN_CFG[dataset]
        manifest[dataset] = {}
        enc_suffix = "thermo" if NUMERIC_ENCODING == "thermometer" else "onehot"
        for size, cfg in sizes.items():
            stem = f"lgn_l{cfg['l']}_k{cfg['k']}_seed{SEED}_{enc_suffix}"
            json_path = os.path.join(OUT, dataset, f"{stem}.json")
            pt_path = os.path.join(OUT, dataset, f"{stem}.pt")
            manifest[dataset][size] = {**cfg, "seed": SEED, "file_stem": stem}

            if os.path.exists(pt_path) and os.path.exists(json_path):
                print(f"[{dataset}/{size}] already exists, skipping: {pt_path}")
                continue

            cmd = [
                sys.executable, _TRAIN_LGN_PATH,
                "--dataset", dataset,
                "--k", str(cfg["k"]), "--l", str(cfg["l"]), "--tau", str(cfg["tau"]),
                "--num-iterations", str(cfg_train["num_iterations"]),
                "--batch-size", str(cfg_train["batch_size"]),
                "--eval-freq", str(cfg_train["eval_freq"]),
                "--numeric-encoding", NUMERIC_ENCODING,
                "--seed", str(SEED),
                "--out", OUT,
            ]
            if dataset in MAX_TRAIN_SAMPLES:
                cmd += ["--max-train-samples", str(MAX_TRAIN_SAMPLES[dataset])]
            print(f"[{dataset}/{size}] training: l={cfg['l']} k={cfg['k']} tau={cfg['tau']}")
            ret = subprocess.run(cmd, check=False, capture_output=True, text=True)
            if ret.returncode != 0:
                print(f"  [ERROR]\n{ret.stderr[-2000:]}")
                continue
            with open(json_path) as f:
                acc = json.load(f)["test_acc"]
            print(f"  saved -> {pt_path}  (test_acc={acc:.4f})")

    enc_suffix = "thermo" if NUMERIC_ENCODING == "thermometer" else "onehot"
    manifest_path = os.path.join(OUT, f"small_mid_large_manifest_{enc_suffix}.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest -> {manifest_path}")


if __name__ == "__main__":
    main()
