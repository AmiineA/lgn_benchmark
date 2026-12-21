#!/usr/bin/env python3
"""
The temperature of the small and mid MNIST LGNs, selected on a validation split.

    python scripts/mnist_tau_val.py --task-id 0..19    # one (rung, seed), five taus
    python scripts/mnist_tau_val.py --select           # once every task is done

Same rule as on tabular data: each tau of the grid (study_config.mnist_tau_grid)
is trained with ten seeds on 80% of the training set, for the same 200 epochs,
and the tau of highest mean accuracy on the other 20% wins. The test set plays no
part. No checkpoint is kept: the networks of the benchmark are trained on the
full training set, and exist for every tau of the grid. A finished run is
skipped, so resubmitting a task only redoes what is missing.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

import study_config as cfg  # noqa: E402
from sizes import lgn_name  # noqa: E402

OUT = REPO / "results" / "mnist_tau_val"
VAL_FRACTION = 0.2
TASKS = [(r, s) for r in ("small", "mid") for s in cfg.MNIST_SEEDS]
LAYERS, _, _, FULL_ITERS, BATCH = cfg.MNIST_LGN
ITERS = round(FULL_ITERS * (1 - VAL_FRACTION))         # the same number of epochs


def record(rung, tau, seed) -> Path:
    return OUT / "mnist" / f"{lgn_name(LAYERS, cfg.MNIST_BENCH_LGN_K[rung], tau, seed)}.json"


def train(task_id: int) -> None:
    rung, seed = TASKS[task_id]
    k = cfg.MNIST_BENCH_LGN_K[rung]
    for tau in cfg.mnist_tau_grid(k):
        if record(rung, tau, seed).is_file():
            print(f"skip {rung} tau={tau:g} seed={seed} (already done)")
            continue
        subprocess.run(
            [sys.executable, str(REPO / "scripts" / "train_lgn.py"),
             "--dataset", "mnist", "--l", str(LAYERS), "--k", str(k), "--tau", repr(tau),
             "--seed", str(seed), "--rung", rung, "--num-iterations", str(ITERS),
             "--batch-size", str(BATCH), "--eval-freq", "0",
             "--val-fraction", str(VAL_FRACTION), "--no-checkpoint", "--out", str(OUT)],
            cwd=REPO, check=True)


def select() -> int:
    used = json.loads((REPO / "results" / "instances" / "mnist_bench.json").read_text())["lgn_tau"]
    missing, changed, out = [], [], {}
    for rung in ("small", "mid"):
        rows = {}
        for tau in cfg.mnist_tau_grid(cfg.MNIST_BENCH_LGN_K[rung]):
            files = [record(rung, tau, s) for s in cfg.MNIST_SEEDS]
            missing += [f.name for f in files if not f.is_file()]
            acc = [json.loads(f.read_text())["val_accuracy"] for f in files if f.is_file()]
            if len(acc) > 1:
                rows[tau] = {"mean": st.fmean(acc), "std": st.stdev(acc), "n": len(acc)}
                print(f"{rung:<5} tau={tau:<6g} validation accuracy "
                      f"{rows[tau]['mean']:.4f} +/- {rows[tau]['std']:.4f} (n={len(acc)})")
        if rows:
            best = max(rows, key=lambda t: rows[t]["mean"])
            out[rung] = {"tau": best, "grid": {str(t): r for t, r in rows.items()}}
            print(f"{rung:<5} -> tau={best:g} (benchmark uses {used[rung]:g})")
            changed += [rung] * (best != used[rung])
    if missing:
        print(f"{len(missing)} runs missing, e.g. {missing[:3]}: nothing written")
        return 1
    (OUT / "selected.json").write_text(json.dumps(out, indent=1))
    print("CHANGED: " + ", ".join(changed) + " -- redo its audits and timings" if changed
          else "same temperatures as the benchmark: nothing to redo")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--task-id", type=int, choices=range(len(TASKS)))
    g.add_argument("--select", action="store_true")
    args = p.parse_args(argv)
    if args.select:
        return select()
    train(args.task_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
