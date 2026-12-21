#!/usr/bin/env python3
"""
Train one cell of the mechanism study (see study_config.py).

    python scripts/train_study.py --family relu --list
    python scripts/train_study.py --family lgn  --task-id 7

Each cell calls the family's own trainer (train_relu.py / train_lgn.py) as a
subprocess, so the study uses exactly the code path of the main benchmark. A
cell whose checkpoint and record both exist is skipped, so a failed or
timed-out array task is refilled by resubmitting its index.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

import study_config as cfg  # noqa: E402
from sizes import lgn_name, relu_name  # noqa: E402


def out_dir(family: str, c: dict) -> Path:
    sub = "lgn" if family == "lgn" and c["group"] in ("sweep", "mnist") else \
          f"lgn_{c['group']}" if family == "lgn" else "relu"
    return REPO / cfg.OUT / sub


def stem(family: str, c: dict) -> tuple[str, str]:
    if family == "relu":
        return relu_name(c['arch'], c['seed']), ".joblib"
    return lgn_name(c['l'], c['k'], c['tau'], c['seed']), ".pt"


def command(family: str, c: dict) -> list[str]:
    out = str(out_dir(family, c))
    if family == "relu":
        return [sys.executable, str(REPO / "scripts" / "train_relu.py"),
                "--dataset", c["dataset"], "--arch", c["arch"],
                "--seed", str(c["seed"]), "--early-stopping", "--out", out]
    return [sys.executable, str(REPO / "scripts" / "train_lgn.py"),
            "--dataset", c["dataset"], "--l", str(c["l"]), "--k", str(c["k"]),
            "--tau", repr(c["tau"]), "--seed", str(c["seed"]),
            "--num-iterations", str(c["iters"]), "--batch-size", str(c["batch"]),
            "--eval-freq", "0", "--rung", c["group"], "--out", out]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", required=True, choices=("relu", "lgn"))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--task-id", type=int)
    g.add_argument("--list", action="store_true", help="print the cells and exit")
    args = p.parse_args(argv)

    cells = cfg.cells(args.family)
    if args.list:
        for i, c in enumerate(cells):
            s, suf = stem(args.family, c)
            d = out_dir(args.family, c) / c["dataset"]
            done = (d / f"{s}.json").is_file() and (d / f"{s}{suf}").is_file()
            print(f"{i:4d}  {'done' if done else '    '}  {c['group']:<7} {c['dataset']:<12} {s}")
        print(f"{len(cells)} cells -> array=0-{len(cells) - 1}")
        return 0

    c = cells[args.task_id]
    s, suf = stem(args.family, c)
    d = out_dir(args.family, c) / c["dataset"]
    if (d / f"{s}.json").is_file() and (d / f"{s}{suf}").is_file():
        print(f"skip {c} (already done)")
        return 0
    print(f"task {args.task_id}: {c}", flush=True)
    return subprocess.run(command(args.family, c), cwd=REPO).returncode


if __name__ == "__main__":
    raise SystemExit(main())
