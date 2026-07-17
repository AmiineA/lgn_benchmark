"""
Train a Logic Gate Neural Network on a tabular dataset.

Training procedure copied exactly from Petersen et al. experiments/main.py:
  - difflogic.LogicLayer + GroupSum (same library, same layer)
  - Iteration-based training with load_n / train / eval functions from the paper
  - All three random seeds (torch, random, numpy) set before data loading
  - torch.set_num_threads(1) for single-threaded, reproducible timing
  - Inputs rounded to {0,1} during evaluation (matches paper's .round() call)

All in-training evaluation (test_acc_eval_mode/test_acc_train_mode, and the
best_test_acc_eval_mode this run ever saw) runs on the TEST loader -- there
is no validation split -- so none of it is used for model selection; the
saved checkpoint is always whatever is in memory after the full
--num-iterations budget, not the iteration that happened to score best.
best_test_acc_eval_mode is reported purely as a diagnostic (e.g. to notice
late-training regressions), not acted on.

Compiled inference uses both paper tricks:
  - Boolean vectorisation: 64 samples packed into one int64, bitwise ops
  - Logic-gate adder: GroupSum computed via XOR/AND carry chain in C

Usage:
    python train_lgn.py --dataset adult         --k 100 --l 3 --seed 0
    python train_lgn.py --dataset breast_cancer --k 100 --l 3 --seed 0

Saves:
    saved_models/<dataset>/lgn_l<l>_k<k>_seed<seed>_<enc>.pt
    saved_models/<dataset>/lgn_l<l>_k<k>_seed<seed>_<enc>.json
"""

import math
import os
import json
import time
import random
import argparse
import importlib

import numpy as np
import torch
from tqdm import tqdm

# Match Petersen et al.: single-threaded for reproducible timing.
torch.set_num_threads(1)

from difflogic import CompiledLogicNet

from lgn_model import build_lgn, collect_connections


# ---------------------------------------------------------------------------
# Training + eval — copied from Petersen et al. experiments/main.py
# ---------------------------------------------------------------------------

def load_n(loader, n):
    """Yield exactly n batches, cycling through loader as needed."""
    i = 0
    while i < n:
        for x in loader:
            yield x
            i += 1
            if i == n:
                break


def train(model, x, y, loss_fn, optimizer):
    x = model(x)
    loss = loss_fn(x, y)
    optimizer.zero_grad()
    loss.backward()
    grad_norm = sum(
        p.grad.norm().item() ** 2 for p in model.parameters() if p.grad is not None
    ) ** 0.5
    optimizer.step()
    return loss.item(), grad_norm


def eval_acc(model, loader, mode, device="cpu"):
    """Evaluate accuracy in train or eval mode; inputs rounded to {0,1}.
    Sample-weighted (not a mean of per-batch means): the last batch from a
    DataLoader is frequently smaller than the rest, so averaging per-batch
    accuracies directly would over-weight each of that batch's individual
    samples relative to a full batch's samples."""
    orig_mode = model.training
    with torch.no_grad():
        model.train(mode=mode)
        n_correct = 0
        n_total = 0
        for x, y in loader:
            preds = model(x.float().round().to(device)).argmax(-1)
            n_correct += (preds == y.to(device)).sum().item()
            n_total += y.shape[0]
        model.train(mode=orig_mode)
    return n_correct / n_total


_N_TIMING_REPS = 200


def compiled_accuracy(model, loader, in_dim):
    """
    Compile the trained model to C and measure accuracy + inference time.

    Both tricks from Petersen et al. are active here (via difflogic):
      - 64 bool samples packed into one int64; all gates run simultaneously.
      - GroupSum via XOR/AND binary adder (no per-sample memory writes).

    Only the raw ctypes call is timed; Python packing overhead is excluded.
    Minimum over _N_TIMING_REPS repetitions for a stable estimate.
    """
    compiled = CompiledLogicNet(model, num_bits=64)
    compiled.compile(opt_level=3)

    X = torch.cat([x for x, _ in loader]).numpy().astype(bool)
    y = torch.cat([yb for _, yb in loader]).numpy()
    n_samples = len(y)

    num_bits = compiled.num_bits          # 64
    n_iter   = math.ceil(n_samples / num_bits)
    pad_len  = n_iter * num_bits - n_samples
    X_packed = np.concatenate([X, np.zeros_like(X[:pad_len])]).reshape(-1).astype(np.bool_)
    out      = np.zeros(n_iter * num_bits * compiled.num_classes, dtype=np.int32)

    compiled.lib_fn(X_packed, out, n_iter)  # warmup

    best = float("inf")
    for _ in range(_N_TIMING_REPS):
        t0 = time.perf_counter()
        compiled.lib_fn(X_packed, out, n_iter)
        best = min(best, time.perf_counter() - t0)

    logits = torch.tensor(out).view(n_iter * num_bits, compiled.num_classes)[:n_samples]
    preds  = logits.argmax(-1).numpy()
    return float((preds == y).mean()), best / n_samples


def main():
    parser = argparse.ArgumentParser(
        description="Train LGN (difflogic) — exact Petersen et al. procedure."
    )
    parser.add_argument("--dataset", choices=["adult", "breast_cancer", "compas", "wdbc", "diabetes"], required=True)
    parser.add_argument("--k",   type=int, required=True, help="Gates per hidden layer")
    parser.add_argument("--l",   type=int, required=True, help="Number of LogicLayer layers")
    parser.add_argument("--tau", type=float, default=10.0, help="GroupSum temperature (default: 10)")
    parser.add_argument("--seed", "-s", type=int, default=0)
    parser.add_argument("--num-iterations", "-ni", type=int, default=50_000)
    parser.add_argument("--batch-size",     "-bs", type=int, default=128)
    parser.add_argument("--learning-rate",  "-lr", type=float, default=0.01)
    parser.add_argument("--weight-decay",   "-wd", type=float, default=0.0)
    parser.add_argument("--eval-freq",      "-ef", type=int, default=2_000)
    parser.add_argument("--grad-factor",          type=float, default=1.0)
    parser.add_argument("--out", type=str, default="saved_models")
    parser.add_argument(
        "--numeric-encoding", choices=["onehot", "thermometer"], default="thermometer",
        help="How binned numeric features are encoded for LGN inputs."
    )
    parser.add_argument(
        "--encoding-size", type=int, default=10,
        help="diabetes/wdbc only (ignored, with a note, for other datasets): "
             "nominal number of quantile bins per numeric feature. The "
             "EFFECTIVE bucket count per feature may be smaller after "
             "duplicate-edge deduplication (see datasets/encoding.py's "
             "fit_bin_edges) -- this value plus the resulting layout is "
             "recorded in the checkpoint's meta so robustness_lgn.py can "
             "reconstruct the identical encoding at verification time."
    )
    parser.add_argument(
        "--max-train-samples", type=int, default=None,
        help="Cap the train split at this many rows, a fixed subsample (adult, "
             "compas only -- ignored for other datasets). For cheap large "
             "hyperparameter grid searches: dataset size drives iteration count "
             "at a fixed epoch budget, not model size."
    )
    parser.add_argument(
        "--no-checkpoint", action="store_true",
        help="Skip saving the .pt model checkpoint (still saves the results JSON). "
             "For large grid searches where only the metrics are needed."
    )
    args = parser.parse_args()

    assert args.num_iterations % args.eval_freq == 0, (
        f"--num-iterations ({args.num_iterations}) must be divisible by "
        f"--eval-freq ({args.eval_freq})"
    )
    if args.dataset == "compas" and args.k % 3 != 0:
        parser.error("--k must be divisible by 3 for compas (3 output classes)")

    # Seed everything before any data loading or model construction.
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    ds_mod    = importlib.import_module(f"datasets.{args.dataset}")
    info_path = os.path.join(args.out, args.dataset)
    os.makedirs(info_path, exist_ok=True)

    print(f"Loading {args.dataset} (seed={args.seed}) ...")
    lgn_kwargs = dict(seed=args.seed, batch_size=args.batch_size, info_path=info_path,
                      numeric_encoding=args.numeric_encoding)
    if args.dataset in ("adult", "compas") and args.max_train_samples is not None:
        lgn_kwargs["max_train_samples"] = args.max_train_samples
    if args.dataset in ("diabetes", "wdbc"):
        lgn_kwargs["encoding_size"] = args.encoding_size
    else:
        print(f"  note: --encoding-size is ignored for {args.dataset} (only applies to: diabetes, wdbc)")
    loaders, _, _, C, in_dim = ds_mod.load_for_lgn(**lgn_kwargs)
    print(f"  in_dim={in_dim}, C={C}")
    print(vars(args))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  device={device}")

    model     = build_lgn(in_dim, C, k=args.k, l=args.l, tau=args.tau,
                          grad_factor=args.grad_factor, device=device)
    loss_fn   = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=args.learning_rate, weight_decay=args.weight_decay)

    best_acc              = 0.0
    running_losses        = []
    running_grad_norms    = []
    train_time_total      = 0.0
    eval_time_total       = 0.0

    for i, (x, y) in tqdm(
        enumerate(load_n(loaders.train, args.num_iterations)),
        desc="iteration",
        total=args.num_iterations,
    ):
        x = x.float().to(device)
        y = y.to(device)
        t0 = time.perf_counter()
        loss, grad_norm = train(model, x, y, loss_fn, optimizer)
        train_time_total += time.perf_counter() - t0
        running_losses.append(loss)
        running_grad_norms.append(grad_norm)

        if (i + 1) % args.eval_freq == 0:
            t_eval = time.perf_counter()
            test_acc_eval  = eval_acc(model, loaders.test, mode=False, device=device)
            test_acc_train = eval_acc(model, loaders.test, mode=True,  device=device)
            eval_time_total += time.perf_counter() - t_eval
            mean_loss      = float(np.mean(running_losses))
            mean_grad_norm = float(np.mean(running_grad_norms))
            running_losses.clear()
            running_grad_norms.clear()

            r = {
                "test_acc_eval_mode":  test_acc_eval,
                "test_acc_train_mode": test_acc_train,
                "loss":      mean_loss,
                "grad_norm": mean_grad_norm,
            }
            print(r)

            if test_acc_eval > best_acc:
                best_acc = test_acc_eval

    train_time = train_time_total

    # Compiled inference always on CPU — move model back before compiling
    model.cpu()
    test_acc, infer_time_per_sample = compiled_accuracy(model, loaders.test, in_dim)
    print(f"Test accuracy (compiled) : {test_acc:.4f}")
    print(f"Training time (pure)     : {train_time:.2f}s")
    print(f"Eval time (excluded)     : {eval_time_total:.2f}s")
    print(f"Infer time               : {infer_time_per_sample * 1e9:.2f} ns/sample")

    enc_suffix = "thermo" if args.numeric_encoding == "thermometer" else "onehot"
    stem       = f"lgn_l{args.l}_k{args.k}_seed{args.seed}_{enc_suffix}"
    ckpt_path  = os.path.join(info_path, f"{stem}.pt")
    encoding_size_meta = args.encoding_size if args.dataset in ("diabetes", "wdbc") else None
    if not args.no_checkpoint:
        torch.save(
            {
                "model_state": model.state_dict(),
                "connections": collect_connections(model),
                "meta": {
                    "dataset": args.dataset,
                    "k": args.k, "l": args.l, "tau": args.tau,
                    "numeric_encoding": args.numeric_encoding,
                    "seed": args.seed, "in_dim": in_dim, "C": C,
                    "encoding_size": encoding_size_meta,
                },
            },
            ckpt_path,
        )

    meta = {
        "model":   "lgn",
        "dataset": args.dataset,
        "k": args.k, "l": args.l, "tau": args.tau,
        "numeric_encoding": args.numeric_encoding,
        "seed": args.seed,
        "encoding_size": encoding_size_meta,
        "num_iterations": args.num_iterations,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "grad_factor": args.grad_factor,
        "in_dim": in_dim, "C": C,
        "train_time_s":             round(train_time, 4),
        "eval_time_s":              round(eval_time_total, 4),
        "infer_time_per_sample_ns": round(infer_time_per_sample * 1e9, 4),
        "test_acc":                 round(test_acc, 6),
        "best_test_acc_eval_mode":  round(best_acc, 6),
    }
    with open(os.path.join(info_path, f"{stem}.json"), "w") as f:
        json.dump(meta, f, indent=2)
    if not args.no_checkpoint:
        print(f"Saved checkpoint → {ckpt_path}")
    print(f"Saved results → {os.path.join(info_path, f'{stem}.json')}")


if __name__ == "__main__":
    main()
