#!/usr/bin/env python3
"""
Retrain the selected models (each dataset x {lgn,relu} x {small,mid,large})
WITH checkpoints, so the benchmark has something to load.

The grids ran with --no-checkpoint: they existed to CHOOSE the configurations,
and keeping 1260 + 840 checkpoints to throw all but the selected ones away would have
cost far more inodes than the project quota had (it did not have them: the LGN
grid later died on exactly that limit). So the selected configurations are
retrained here, once, and only these keep their weights.

    python scripts/retrain_selected.py --family lgn --task-id 0   # one cell
    python scripts/retrain_selected.py --all                      # everything

WHY BOTH FAMILIES ARE RETRAINED, even though every ReLU checkpoint already
exists on disk from the grid. Training TIME is a reported column, and a time is
only meaningful against the machine that produced it. The ReLU grid times came
from cluster CPUs and the LGN grid times from cluster GPUs, in different jobs,
months apart. Rerunning both here means every training time in the final table
comes from ONE machine in ONE session. The ReLU refit is ~40 minutes total, which
is a small price for removing a cross-machine comparison from the headline table.

DEVICE. LGN trains on GPU (difflogic ships custom CUDA kernels and the gate
count makes it worth it); ReLU trains on CPU because sklearn's MLPClassifier has
no GPU path at all. That is a real non-equivalence and it is NOT hidden: --lgn-cpu-probe
measures LGN's CPU training throughput separately so the table can carry an
honest CPU-vs-CPU row next to the as-trained GPU number. Measured on this
project's own sizes, moving ReLU to torch/CUDA makes it 4.8x SLOWER (adult/8x8:
193.9 s CUDA vs 40.0 s sklearn-CPU) -- at 553 parameters and batch 200 every
step is kernel-launch-bound -- so CPU is not a handicap imposed on ReLU, it is
ReLU's fastest path.

Idempotent per (family, dataset, rung, seed): a cell whose checkpoint AND
result json both exist is skipped, so a timed-out array task is refilled by
resubmitting it rather than by redoing the whole sweep.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from sizes import RUNGS, lgn_name, relu_name  # noqa: E402

N_SEEDS = 10
OUT_ROOT = REPO / "results" / "selected_models"


SELECTION = None      # --selection: a selection file other than the one in use


def selected(family: str) -> dict:
    p = Path(SELECTION or REPO / "results" / f"selected_{family}.json")
    if not p.is_file():
        raise SystemExit(f"missing {p} -- run scripts/select_models.py --family {family} first")
    return json.loads(p.read_text())


def cells(family: str) -> list[tuple[str, str]]:
    """(dataset, rung) pairs in a FIXED order, so a SLURM task id maps to the
    same cell across submissions and resumes."""
    sel = selected(family)
    return [(ds, rung) for ds in sorted(sel) for rung in RUNGS if rung in sel[ds]]


def _done(out_dir: Path, stem: str, ckpt_suffix: str) -> bool:
    return (out_dir / f"{stem}.json").is_file() and (out_dir / f"{stem}{ckpt_suffix}").is_file()


def train_lgn_cell(dataset: str, rung: str, cfg: dict, seeds, verbose=True) -> None:
    out = OUT_ROOT / "lgn" / rung
    for seed in seeds:
        stem = lgn_name(cfg['l'], cfg['k'], cfg['tau'], seed)
        if _done(out / dataset, stem, ".pt"):
            if verbose:
                print(f"  skip {dataset}/{rung}/seed{seed} (already done)")
            continue
        # Reuses train_lgn.py rather than reimplementing the loop: the numbers
        # must come from the same code path the grid used, minus --no-checkpoint.
        cmd = [sys.executable, str(REPO / "scripts" / "train_lgn.py"),
               "--dataset", dataset, "--k", str(cfg["k"]), "--l", str(cfg["l"]),
               "--tau", str(cfg["tau"]), "--seed", str(seed), "--rung", rung,
               "--num-iterations", str(cfg["num_iterations"]),
               "--batch-size", str(cfg["batch_size"]),
               # MUST be the grid's own eval_freq, not 0. Evaluating mid-training
               # perturbs the fit: DataLoader draws a base seed from the GLOBAL
               # RNG every time an iterator is created -- including the test
               # loader's, which does not even shuffle -- so each evaluation
               # consumes a draw and shifts every later train shuffle. Passing 0
               # here (to silence progress output) changed Students/small/seed0
               # from the grid's 0.6455696203 to 0.6708860759, i.e. it silently
               # trained a different network than the one the selection chose.
               "--eval-freq", str(cfg["eval_freq"]),
               "--out", str(out)]
        subprocess.run(cmd, check=True, cwd=REPO)


def train_relu_cell(dataset: str, rung: str, cfg: dict, seeds, verbose=True,
                    early_stopping=False) -> None:
    # Own directory with early stopping: file names carry only the architecture
    # and the seed, so the two kinds of network would overwrite each other.
    out = OUT_ROOT / ("relu_es" if early_stopping else "relu") / rung
    for seed in seeds:
        stem = relu_name(cfg['arch'], seed)
        if _done(out / dataset, stem, ".joblib"):
            if verbose:
                print(f"  skip {dataset}/{rung}/seed{seed} (already done)")
            continue
        cmd = [sys.executable, str(REPO / "scripts" / "train_relu.py"),
               "--dataset", dataset, "--arch", cfg["arch"],
               "--seed", str(seed), "--out", str(out),
               # Same patience as the width grid (run_relu_task.py).
               *(["--early-stopping", "--n-iter-no-change", "200"]
                 if early_stopping else [])]
        subprocess.run(cmd, check=True, cwd=REPO)


def lgn_cpu_probe(reps: int = 3, probe_iters: int = 200) -> dict:
    """LGN training throughput on CPU, as seconds-per-iteration x the real
    iteration count -- never by actually running the full CPU training.

    A full CPU retrain of adult/large (k=348, l=5, 200 epochs) would take hours
    per seed and tell us nothing a per-iteration rate does not: the training
    loop is a steady repetition of one identical step, so the rate IS the whole
    story. Warm-up iterations are discarded (lazy CUDA-free kernel selection,
    allocator growth and the first backward's graph construction all land
    there), and the median over `reps` is reported because a single scheduling
    hiccup moves a mean and does not move a median.
    """
    import statistics

    import torch

    from lgn_grid_config import train_cfg
    from lgnrob.datasets.loaders import load_for_lgn
    from lgnrob.models.lgn import build_lgn

    sel = selected("lgn")
    out = {}
    for ds in sorted(sel):
        cfg_iters = train_cfg(ds)["num_iterations"]
        for rung in (r for r in RUNGS if r in sel[ds]):
            e = sel[ds][rung]
            loaders, _, _, C, in_dim = load_for_lgn(ds, seed=0, batch_size=128)
            model = build_lgn(in_dim, C, k=e["k"], l=e["l"], tau=e["tau"], device="cpu")
            loss_fn = torch.nn.CrossEntropyLoss()
            opt = torch.optim.Adam(model.parameters(), lr=0.01)
            model.train()

            batches = []
            it = iter(loaders.train)
            for _ in range(probe_iters + 20):
                try:
                    batches.append(next(it))
                except StopIteration:
                    it = iter(loaders.train)
                    batches.append(next(it))

            def step(xb, yb):
                opt.zero_grad()
                loss_fn(model(xb), yb).backward()
                opt.step()

            for xb, yb in batches[:20]:          # warm-up, discarded
                step(xb, yb)

            rates = []
            for _ in range(reps):
                t0 = time.perf_counter()
                for xb, yb in batches[20:20 + probe_iters]:
                    step(xb, yb)
                rates.append((time.perf_counter() - t0) / probe_iters)
            per_it = statistics.median(rates)
            out[f"{ds}/{rung}"] = {
                "dataset": ds, "rung": rung, "k": e["k"], "l": e["l"],
                "s_per_iteration_cpu": per_it,
                "num_iterations": cfg_iters,
                "est_train_time_s_cpu": per_it * cfg_iters,
                "probe_iters": probe_iters, "reps": reps,
            }
            print(f"  {ds:<15}{rung:<7}k={e['k']:<5}"
                  f"{per_it*1e3:8.2f} ms/it -> est {per_it*cfg_iters:8.1f} s "
                  f"for {cfg_iters} iters (CPU)")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", choices=("lgn", "relu"))
    p.add_argument("--task-id", type=int, help="index into cells(family), for a SLURM array")
    p.add_argument("--all", action="store_true")
    p.add_argument("--dataset", action="append", help="restrict to these datasets")
    p.add_argument("--seeds", type=int, default=N_SEEDS)
    p.add_argument("--selection", default=None, metavar="JSON",
                   help="with --family: train the models of this selection "
                        "instead of results/selected_<family>.json")
    p.add_argument("--early-stopping", action="store_true",
                   help="relu: train with early stopping, into "
                        "results/selected_models/relu_es")
    p.add_argument("--lgn-cpu-probe", action="store_true",
                   help="measure LGN CPU training throughput; writes "
                        "results/lgn_cpu_train_probe.json")
    args = p.parse_args(argv)
    if args.selection:
        if not args.family:
            p.error("--selection needs --family")
        global SELECTION
        SELECTION = args.selection

    if args.lgn_cpu_probe:
        print("LGN CPU training throughput (per-iteration x iteration count):")
        res = lgn_cpu_probe()
        out = REPO / "results" / "lgn_cpu_train_probe.json"
        out.write_text(json.dumps(res, indent=1))
        print(f"\nwrote {out}")
        return 0

    seeds = range(args.seeds)
    families = ("lgn", "relu") if args.all else ([args.family] if args.family else [])
    if not families:
        p.error("pass --family, --all, or --lgn-cpu-probe")

    for fam in families:
        sel = selected(fam)
        todo = cells(fam)
        if args.task_id is not None:
            if not 0 <= args.task_id < len(todo):
                p.error(f"--task-id must be in [0,{len(todo)}) for family {fam}")
            todo = [todo[args.task_id]]
        if args.dataset:
            todo = [(ds, rung) for ds, rung in todo if ds in args.dataset]
        for ds, rung in todo:
            e = sel[ds][rung]
            print(f"[{fam}] {ds}/{rung} {e['label']}")
            if fam == "lgn":
                from lgn_grid_config import train_cfg
                cfg = {"k": e["k"], "l": e["l"], "tau": e["tau"], **train_cfg(ds)}
                train_lgn_cell(ds, rung, cfg, seeds)
            else:
                train_relu_cell(ds, rung, {"arch": e["arch"]}, seeds,
                                early_stopping=args.early_stopping)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
