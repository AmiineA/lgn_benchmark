"""
Aggregate the full-dataset adult/compas thermo-vs-onehot comparison
(slurm/encoding_compare_full.sh) into mean +/- std test_acc per
(dataset, encoding) across the 10 seeds -- for the report table, to
replace the earlier 600-row-subsampled adult/compas rows with full-dataset
numbers matching how breast_cancer/wdbc/diabetes were already done.

Usage:
    python scripts/aggregate_encoding_compare_full.py
"""

import glob
import json
import os

import numpy as np

from run_encoding_compare_full_task import DATASETS, ENCODINGS, LARGE_CONFIGS, OUT_ROOT


def _agg(values: list) -> dict:
    arr = np.array(values, dtype=float)
    return {"mean": round(float(arr.mean()), 6), "std": round(float(arr.std()), 6)}


def main():
    results = {}
    for dataset in DATASETS:
        results[dataset] = {}
        for encoding in ENCODINGS:
            result_dir = os.path.join(OUT_ROOT, dataset, encoding, dataset)
            accs = []
            for path in sorted(glob.glob(os.path.join(result_dir, "*.json"))):
                with open(path) as f:
                    accs.append(json.load(f)["test_acc"])
            if not accs:
                print(f"[{dataset}/{encoding}] no results yet")
                continue
            agg = _agg(accs)
            results[dataset][encoding] = {**agg, "n": len(accs), "accs": accs}
            cfg = LARGE_CONFIGS[dataset]
            flag = "" if len(accs) == 10 else f"  (** only {len(accs)}/10 seeds so far)"
            print(f"[{dataset}/{encoding}] l={cfg['l']} k={cfg['k']} tau={cfg['tau']}  "
                  f"acc={agg['mean']*100:.2f}% (std={agg['std']*100:.2f}%){flag}")

    out_path = os.path.join(OUT_ROOT, "summary.json")
    os.makedirs(OUT_ROOT, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
