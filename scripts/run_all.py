"""
Campaign driver: loop the (dataset, arch, norm, backend) cells.

`run_one.py` handles one cell. This walks the grid, and its only real job is
to make a long campaign survivable:

  * **Per-cell isolation.** A cell that raises is recorded as failed and the
    sweep continues. One broken backend, one missing export or one Julia
    hiccup must not cost the other thirty-nine cells.
  * **Resume.** A cell whose `summary.json` already exists is skipped unless
    `--force`. Campaigns here run for hours; re-running from scratch after an
    interruption is not acceptable.
  * **Honest cell selection.** Backends are only paired with norms they
    actually support: α,β-CROWN is L∞-only (**B-15**), and MIPVerify answers a
    different question entirely so it is opt-in rather than swept by default
    (**B-5**).

It writes no numbers of its own. Everything lands in `results/` as the same
per-instance `Result` JSONs `run_one.py` produces, and `report.py` is the only
thing that reads them back.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common import config  # noqa: E402
from common.encoding import DATASETS  # noqa: E402
from models.train_relu import LADDER  # noqa: E402
from runners import run_one  # noqa: E402

# Which norms each backend can legitimately answer. Not a convenience list:
# pairing a backend with a norm it cannot express is exactly the "silent
# substitution" the ledger forbids.
# One method: the study's ReLU side is OMLT+Gurobi and nothing else.
BACKEND_NORMS = {
    "omlt": ("L1", "Linf"),
}

DEFAULT_BACKENDS = ("omlt",)


def cells(datasets, archs, norms, backends):
    for ds, arch, norm, backend in itertools.product(datasets, archs, norms, backends):
        if norm not in BACKEND_NORMS[backend]:
            continue
        yield ds, arch, norm, backend


def already_done(dataset, arch, norm, backend, seed, out_root: Path,
                 lgn_k: int | None = None) -> bool:
    leaf = backend if lgn_k is None else f"{backend}_k{lgn_k}"
    return (out_root / dataset / f"seed{seed}" / arch / norm / leaf
            / "summary.json").is_file()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="*", default=list(DATASETS), choices=list(DATASETS))
    p.add_argument("--archs", nargs="*", default=None, choices=list(LADDER),
                   help="default: the dataset's three reported rungs "
                        "(problem.reported_rungs in config/solver.yaml)")
    p.add_argument("--norms", nargs="*", default=["L1", "Linf"], choices=["L1", "Linf"])
    p.add_argument("--backends", nargs="*", default=list(DEFAULT_BACKENDS),
                   choices=sorted(BACKEND_NORMS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-samples", type=int, default=100)
    p.add_argument("--limit", type=int, default=None,
                   help="cap instances per cell (smoke runs)")
    p.add_argument("--force", action="store_true",
                   help="re-run cells that already have a summary.json")
    p.add_argument("--dry-run", action="store_true", help="list cells and exit")
    p.add_argument("--lgn-k", type=int, default=None,
                   help="replay this LGN checkpoint's attacked-point list "
                        "(default: the smallest committed one)")
    p.add_argument("--solver", default="gurobi", choices=["gurobi", "highs"])
    args = p.parse_args(argv)

    # Per dataset, because the reported rungs are configured per dataset.
    todo = []
    for ds in args.datasets:
        archs = args.archs or config.reported_rungs(ds)
        todo.extend(cells([ds], archs, args.norms, args.backends))
    out_root = run_one.RESULTS_ROOT

    if args.dry_run:
        for ds, arch, norm, backend in todo:
            state = "done" if already_done(ds, arch, norm, backend, args.seed, out_root, args.lgn_k) else "pending"
            print(f"  {ds:<14} {arch:<7} {norm:<5} {backend:<10} {state}")
        print(f"\n{len(todo)} cells")
        return 0

    started = time.time()
    log: list[dict] = []
    for i, (ds, arch, norm, backend) in enumerate(todo, 1):
        head = f"[{i}/{len(todo)}] {ds}/{arch}/{norm}/{backend}"
        if not args.force and already_done(ds, arch, norm, backend, args.seed, out_root, args.lgn_k):
            print(f"{head}  SKIP (already done; --force to redo)")
            log.append({"cell": head, "status": "skipped"})
            continue

        print(f"{head}")
        t0 = time.time()
        try:
            summary = run_one.run(
                ds, arch, norm, backend=backend, seed=args.seed,
                n_samples=args.n_samples, limit=args.limit,
                solver_name=args.solver, lgn_k=args.lgn_k)
            status = "skipped_backend" if summary.get("skipped") else "ok"
            log.append({"cell": head, "status": status,
                        "n_validated": summary.get("n_validated"),
                        "n_failed": summary.get("n_failed"),
                        "elapsed_s": time.time() - t0})
        except Exception as exc:                       # noqa: BLE001
            # One cell must never take the campaign down.
            print(f"    ! FAILED: {type(exc).__name__}: {exc}")
            traceback.print_exc(limit=3)
            log.append({"cell": head, "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "elapsed_s": time.time() - t0})

    out_root.mkdir(parents=True, exist_ok=True)
    path = out_root / f"campaign_seed{args.seed}.json"
    path.write_text(json.dumps(
        {"elapsed_s": time.time() - started, "cells": log}, indent=2))

    ok = sum(1 for e in log if e["status"] == "ok")
    bad = sum(1 for e in log if e["status"] == "error")
    print(f"\n{ok} ok, {bad} failed, {len(log) - ok - bad} skipped "
          f"in {time.time() - started:.0f}s -> {path}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
