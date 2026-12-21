#!/usr/bin/env python3
"""
Train one Logic Gate Network on the shared encoded space.

One (dataset, k, l, tau, seed) per invocation, so a grid search is an array
job rather than a loop inside one long process: a crashed or timed-out cell
costs one point of the grid, not the whole sweep.

    python scripts/train_lgn.py --dataset compas --k 64 --l 4 --tau 10

Follows Petersen et al.'s procedure (difflogic `LogicLayer` + `GroupSum`), and
reads data through `lgnrob.datasets.loaders` so the network is trained on
exactly the bits the verifier will later reason about.

WHAT `tau` DOES, and why it is searched rather than fixed. `GroupSum` divides
the summed class scores by `tau` before the softmax. It therefore sets how
sharp the training signal is: too small and the softmax saturates and
gradients vanish, too large and every class score collapses together and the
network cannot separate them. It does not change the network's *discrete*
behaviour at inference -- the argmax over summed gate outputs is invariant to
a positive scale -- so tau is a pure optimisation knob, and the right value
depends on `k` (more gates means larger raw sums). That coupling is why the
grid is over (k, l, tau) jointly rather than tau tuned once.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from lgnrob.datasets.loaders import load_for_lgn
from lgnrob.models.lgn import build_lgn, save_lgn_checkpoint
from sizes import lgn_name


def evaluate(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in loader:
            pred = model(xb.to(device).float()).argmax(-1).cpu()
            correct += (pred == yb).sum().item()
            total += len(yb)
    return correct / total if total else float("nan")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--k", type=int, required=True, help="gates per hidden layer")
    p.add_argument("--l", type=int, required=True, help="number of logic layers")
    p.add_argument("--tau", type=float, default=10.0, help="GroupSum temperature")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rung", default=None,
                   help="small|mid|large -- recorded, not used for training, so a\n                        grid result can be grouped without re-deriving k from in_dim")
    p.add_argument("--num-iterations", "-ni", type=int, default=2000)
    p.add_argument("--batch-size", "-bs", type=int, default=128)
    p.add_argument("--learning-rate", "-lr", type=float, default=0.01)
    p.add_argument("--grad-factor", type=float, default=1.0)
    p.add_argument("--eval-freq", type=int, default=500)
    p.add_argument("--val-fraction", type=float, default=0.0,
                   help="hold out this share of the training split and record "
                        "val_accuracy, for selecting tau without the test set")
    p.add_argument("--out", default="results/lgn")
    p.add_argument("--no-checkpoint", action="store_true")
    p.add_argument("--no-warmup", action="store_true",
                   help="skip the device warm-up (see below); the recorded "
                        "train_time_s then includes CUDA start-up cost")
    p.add_argument("--warmup-iters", type=int, default=30)
    args = p.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # WARM-UP, before any seeding. The first training step on CUDA pays context
    # creation, kernel module loading and the caching allocator's first growth
    # -- costs that belong to the process rather than to this model, and that
    # would otherwise be charged to whichever configuration happened to run
    # first. A throwaway model on SYNTHETIC tensors absorbs them.
    #
    # It runs BEFORE torch.manual_seed, and on random data rather than real
    # batches, on purpose: the train DataLoader draws its shuffle from torch's
    # GLOBAL RNG at iteration time, so warming up on real batches would advance
    # that stream and silently change the batch order -- and hence the fitted
    # network -- relative to the grid runs these results must stay comparable
    # with. Warming first and seeding after leaves every downstream draw
    # identical, which is asserted by tests/test_warmup_determinism.py.
    if not args.no_warmup:
        w_in = max(8, 2 * args.k)
        _wm = build_lgn(w_in, 2, k=args.k, l=args.l, tau=args.tau,
                        device=device).to(device)
        _wo = torch.optim.Adam(_wm.parameters(), lr=args.learning_rate)
        _wl = torch.nn.CrossEntropyLoss()
        _wm.train()
        for _ in range(args.warmup_iters):
            xb = torch.randint(0, 2, (args.batch_size, w_in), device=device).float()
            yb = torch.randint(0, 2, (args.batch_size,), device=device)
            _wo.zero_grad()
            _wl(_wm(xb), yb).backward()
            _wo.step()
        del _wm, _wo, _wl
        if device == "cuda":
            torch.cuda.synchronize()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    loaders, _, _, C, in_dim = load_for_lgn(
        args.dataset, seed=args.seed, batch_size=args.batch_size,
        val_fraction=args.val_fraction)

    # difflogic wires each gate to two inputs, so a layer narrower than half
    # the input width cannot even read every input bit once. Caught here with
    # the actual numbers rather than as an assertion inside the library.
    if args.k * 2 < in_dim:
        print(f"SKIP {args.dataset} k={args.k}: needs k >= {-(-in_dim // 2)} "
              f"for in_dim={in_dim} (each gate reads 2 inputs)")
        return 0

    model = build_lgn(in_dim, C, k=args.k, l=args.l, tau=args.tau,
                      grad_factor=args.grad_factor, device=device).to(device)
    loss_fn = torch.nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    t0 = time.perf_counter()
    it = 0
    train_iter = iter(loaders.train)
    model.train()
    while it < args.num_iterations:
        try:
            xb, yb = next(train_iter)
        except StopIteration:
            train_iter = iter(loaders.train)
            continue
        xb, yb = xb.to(device).float(), yb.to(device)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        it += 1
        if args.eval_freq and it % args.eval_freq == 0:
            print(f"  it {it:>6}  loss {loss.item():.4f}  "
                  f"test {evaluate(model, loaders.test, device):.4f}", flush=True)
            model.train()
    train_time_s = time.perf_counter() - t0

    test_acc = evaluate(model, loaders.test, device)
    train_acc = evaluate(model, loaders.train, device)

    out_dir = Path(args.out) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = lgn_name(args.l, args.k, args.tau, args.seed)

    n_params = args.k * args.l          # one 16-way gate choice per gate
    record = {
        "family": "lgn", "dataset": args.dataset, "seed": args.seed,
        "k": args.k, "l": args.l, "tau": args.tau, "in_dim": in_dim,
        "n_classes": C, "n_gates": n_params,
        "num_iterations": args.num_iterations, "batch_size": args.batch_size,
        "learning_rate": args.learning_rate, "grad_factor": args.grad_factor,
        "rung": args.rung,
        "train_accuracy": train_acc, "test_accuracy": test_acc,
        "train_time_s": train_time_s, "device": device,
    }
    if loaders.val is not None:
        record["val_fraction"] = args.val_fraction
        record["val_accuracy"] = evaluate(model, loaders.val, device)

    if not args.no_checkpoint:
        ckpt = out_dir / f"{stem}.pt"
        save_lgn_checkpoint(ckpt, model, {
            "dataset": args.dataset, "k": args.k, "l": args.l, "tau": args.tau,
            "seed": args.seed, "in_dim": in_dim, "C": C,
            "numeric_encoding": "thermometer",
        })
        record["checkpoint"] = str(ckpt)
        record["checkpoint_bytes"] = ckpt.stat().st_size

    (out_dir / f"{stem}.json").write_text(json.dumps(record, indent=1))
    print(f"{args.dataset} l={args.l} k={args.k} tau={args.tau:g} -> "
          f"test {test_acc:.4f}  ({train_time_s:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
