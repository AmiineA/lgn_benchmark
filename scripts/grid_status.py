#!/usr/bin/env python3
"""
Is the grid actually complete?

    python scripts/grid_status.py --family lgn
    python scripts/grid_status.py --family relu

Run this BEFORE trusting a selection. The array jobs are idempotent -- a task
skips seeds whose JSON already exists -- which is what makes a requeue cheap,
but it also means a task that hit the wall clock leaves a PARTIAL cell behind
and says nothing about it afterwards. A selection built on 4 of 10 seeds looks
exactly like one built on all 10; only the seed count distinguishes them, and
that is what this prints.

Missing cells are reported as the exact resubmission commands that would fill
them, since the fix is always "rerun these task-ids" and working that mapping
out by hand from a combo list is error-prone.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lgn_grid_config import DATASET_GRIDS as LGN_GRIDS, SEEDS as LGN_SEEDS, combo_dir  # noqa: E402
from relu_grid_config import DATASET_GRIDS as RELU_GRIDS, SEEDS as RELU_SEEDS          # noqa: E402
from sizes import lgn_name, relu_name  # noqa: E402


def lgn_expected(root: Path):
    """(dataset, task_id, seed) -> the JSON that should exist."""
    for ds, grid in LGN_GRIDS.items():
        for task_id, c in enumerate(grid):
            for seed in LGN_SEEDS:
                stem = lgn_name(c['l'], c['k'], c['tau'], seed)
                yield ds, task_id, seed, root / combo_dir(c) / ds / f"{stem}.json"


def relu_expected(root: Path):
    for ds, grid in RELU_GRIDS.items():
        for task_id, c in enumerate(grid):
            for seed in RELU_SEEDS:
                yield ds, task_id, seed, root / ds / f"{relu_name(c['arch'], seed)}.json"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", choices=("lgn", "relu"), required=True)
    p.add_argument("--results", default=None)
    p.add_argument("--quiet", action="store_true", help="only the summary line")
    args = p.parse_args(argv)

    default_root = "results/lgn_tau_grid" if args.family == "lgn" else "results/relu"
    root = Path(args.results or default_root)
    if not root.is_dir():
        print(f"no results under {root} -- nothing pulled back yet?")
        return 1

    expected = list(lgn_expected(root) if args.family == "lgn" else relu_expected(root))
    missing_by_task = defaultdict(set)      # (dataset, task_id) -> missing seeds
    present = 0
    bad = []
    for ds, task_id, seed, path in expected:
        if not path.is_file():
            missing_by_task[(ds, task_id)].add(seed)
            continue
        try:
            json.loads(path.read_text())
            present += 1
        except json.JSONDecodeError:
            # A truncated JSON means the job died mid-write. It would parse as
            # "present" to a file-existence check and then break the reducer,
            # so it is called out separately.
            bad.append(path)

    total = len(expected)
    print(f"{args.family}: {present}/{total} runs present "
          f"({100 * present / total:.1f}%)")

    if bad:
        print(f"\n{len(bad)} CORRUPT json (job died mid-write) -- delete and rerun:")
        for b in bad[:10]:
            print(f"  {b}")

    if not missing_by_task and not bad:
        print("grid complete.")
        return 0

    if not args.quiet and missing_by_task:
        by_ds = defaultdict(list)
        for (ds, task_id), seeds in sorted(missing_by_task.items()):
            by_ds[ds].append((task_id, seeds))
        script = ("slurm/lgn_tau_grid.sh" if args.family == "lgn"
                  else "slurm/relu_grid.sh")
        print(f"\nincomplete cells, and how to fill them:")
        for ds, items in sorted(by_ds.items()):
            ids = sorted(t for t, _ in items)
            partial = [(t, s) for t, s in items if len(s) < len(LGN_SEEDS)]
            print(f"\n  {ds}: {len(items)} of "
                  f"{len(LGN_GRIDS[ds]) if args.family == 'lgn' else len(RELU_GRIDS[ds])} "
                  f"tasks incomplete")
            if partial:
                print(f"    partial (some seeds done): "
                      f"{', '.join(f'task {t} missing {sorted(s)}' for t, s in partial[:4])}"
                      f"{' ...' if len(partial) > 4 else ''}")
            print(f"    sbatch --job-name={args.family}-{ds} --export=DATASET={ds} "
                  f"--array={_ranges(ids)} {script}")
    return 1


def _ranges(ids: list[int]) -> str:
    """Compress [0,1,2,5,7,8] -> '0-2,5,7-8' for a SLURM --array argument."""
    if not ids:
        return ""
    out, start, prev = [], ids[0], ids[0]
    for i in ids[1:] + [None]:
        if i is not None and i == prev + 1:
            prev = i
            continue
        out.append(str(start) if start == prev else f"{start}-{prev}")
        if i is not None:
            start = prev = i
    return ",".join(out)


if __name__ == "__main__":
    raise SystemExit(main())
