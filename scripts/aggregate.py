"""
Aggregate per-seed JSON files from saved_models/{dataset}/ into mean ± std.

Handles both LGN JSONs (one record per file) and tree JSONs (multiple models
per file). Groups files by stripping _seed{N} from the filename stem.

Does NOT move, delete, or modify any source files.

Usage:
    python scripts/aggregate.py                                  # adult + breast_cancer
    python scripts/aggregate.py --datasets adult
    python scripts/aggregate.py --saved-models-dir saved_models --out aggregated_runs
"""

import argparse
import json
import os
import re
from collections import defaultdict

import numpy as np


def _agg(values: list) -> dict:
    arr = np.array(values, dtype=float)
    return {"mean": round(float(arr.mean()), 6), "std": round(float(arr.std()), 6)}


def _aggregate_lgn(group_key: str, records: list, ds_out: str):
    n = len(records)
    agg = {
        "model":   "lgn",
        "dataset": records[0]["dataset"],
        "config":  {k: records[0][k]
                    for k in ("k", "l", "tau", "numeric_encoding", "num_iterations")
                    if k in records[0]},
        "n_runs":  n,
        "seeds":   sorted(r["seed"] for r in records if "seed" in r),
        "test_acc":                 _agg([r["test_acc"]                 for r in records]),
        "infer_time_per_sample_ns": _agg([r["infer_time_per_sample_ns"] for r in records]),
        "train_time_s":             _agg([r["train_time_s"]             for r in records]),
    }
    out_path = os.path.join(ds_out, f"{group_key}_runs{n}.json")
    with open(out_path, "w") as f:
        json.dump(agg, f, indent=2)

    print(f"  {os.path.basename(out_path)}")
    print(f"    seeds={agg['seeds']}")
    print(f"    acc  = {agg['test_acc']['mean']:.4f} ± {agg['test_acc']['std']:.4f}")
    print(f"    infer= {agg['infer_time_per_sample_ns']['mean']:.2f} ± "
          f"{agg['infer_time_per_sample_ns']['std']:.2f} ns/sample")


def _aggregate_trees(group_key: str, records: list, ds_out: str):
    n = len(records)
    model_names = list(records[0]["models"].keys())
    models_agg = {}
    for name in model_names:
        model_records = [r["models"][name] for r in records if name in r["models"]]
        models_agg[name] = {
            "n_runs":                   len(model_records),
            "test_acc":                 _agg([r["test_acc"]                 for r in model_records]),
            "infer_time_per_sample_ns": _agg([r["infer_time_per_sample_ns"] for r in model_records]),
            "n_params":                 model_records[0]["n_params"],
        }
    agg = {
        "dataset": records[0]["dataset"],
        "n_runs":  n,
        "seeds":   sorted(r["seed"] for r in records if "seed" in r),
        "models":  models_agg,
    }
    out_path = os.path.join(ds_out, f"{group_key}_runs{n}.json")
    with open(out_path, "w") as f:
        json.dump(agg, f, indent=2)

    print(f"  {os.path.basename(out_path)}")
    print(f"    seeds={agg['seeds']}")
    for name, s in models_agg.items():
        print(f"    {name:<22} acc={s['test_acc']['mean']:.4f} ± {s['test_acc']['std']:.4f}")


def aggregate_dataset(dataset: str, saved_dir: str, out_dir: str):
    ds_saved = os.path.join(saved_dir, dataset)
    ds_out   = os.path.join(out_dir,   dataset)

    if not os.path.isdir(ds_saved):
        print(f"  [skip] no directory: {ds_saved}")
        return

    # Group JSON files by config key (filename stem with _seed{N} removed)
    groups: dict[str, list] = defaultdict(list)
    for fname in sorted(os.listdir(ds_saved)):
        if not fname.endswith(".json"):
            continue
        stem      = fname[:-5]
        group_key = re.sub(r"_seed\d+", "", stem)
        with open(os.path.join(ds_saved, fname)) as f:
            groups[group_key].append(json.load(f))

    if not groups:
        print(f"  [skip] no JSON files in {ds_saved}")
        return

    os.makedirs(ds_out, exist_ok=True)

    for group_key, records in sorted(groups.items()):
        if records[0].get("model") == "lgn":
            _aggregate_lgn(group_key, records, ds_out)
        elif "models" in records[0]:
            _aggregate_trees(group_key, records, ds_out)
        else:
            print(f"  [skip] unrecognised format: {group_key}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["adult", "breast_cancer"])
    parser.add_argument("--saved-models-dir", default="saved_models")
    parser.add_argument("--out", default="aggregated_runs")
    args = parser.parse_args()

    for dataset in args.datasets:
        print(f"\n=== {dataset} ===")
        aggregate_dataset(dataset, args.saved_models_dir, args.out)



if __name__ == "__main__":
    main()
