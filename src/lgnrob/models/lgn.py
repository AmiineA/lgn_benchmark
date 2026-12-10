"""
LGN model construction, compiled inference, and checkpoint IO -- shared by
scripts/train_lgn.py (training) and lgnrob.verify.lgn_circuit
(verification), so the latter (a library module) never depends on a CLI
script.
"""

import math
import time

import numpy as np
import torch
from difflogic import LogicLayer, GroupSum, CompiledLogicNet

from lgnrob.config_lgn import DEFAULT_ENCODING_SIZE, QUANTILE_BINNED_DATASETS, N_TIMING_REPS


def build_lgn(in_dim: int, C: int, k: int, l: int, tau: float,
              grad_factor: float = 1.0, device: str = "cpu"):
    """Identical to Petersen et al.'s 'randomly_connected' setup."""
    assert k * 2 >= in_dim, f"k={k} too small for in_dim={in_dim}: need k >= {math.ceil(in_dim/2)}"
    layers = [torch.nn.Flatten()]
    layers.append(LogicLayer(in_dim=in_dim, out_dim=k,
                             device=device, grad_factor=grad_factor, connections='unique'))
    for _ in range(l - 1):
        layers.append(LogicLayer(in_dim=k, out_dim=k,
                                 device=device, grad_factor=grad_factor, connections='unique'))
    layers.append(GroupSum(k=C, tau=tau))
    return torch.nn.Sequential(*layers)


def collect_connections(model) -> dict:
    return {
        name: module.indices
        for name, module in model.named_modules()
        if isinstance(module, LogicLayer)
    }


# ---------------------------------------------------------------------------
# Checkpoint IO
# ---------------------------------------------------------------------------

def save_lgn_checkpoint(path, model, meta: dict):
    """Counterpart to load_lgn_checkpoint below. meta must carry whatever
    load_lgn_checkpoint/build_lgn need to reconstruct the model (dataset,
    k, l, tau, in_dim, C) plus whatever robustness verification needs to
    reconstruct the matching data encoding (numeric_encoding, seed,
    encoding_size) -- see train_lgn.py's meta dict for the full set."""
    torch.save(
        {
            "model_state": model.state_dict(),
            "connections": collect_connections(model),
            "meta": meta,
        },
        path,
    )


def load_lgn_checkpoint(path, device="cpu"):
    """Reconstructs a trained LGN via build_lgn + the saved state_dict
    (LogicLayer.selected_inputs round-trips through state_dict() as a
    registered buffer, so no separate connection-restoration step is
    needed)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    meta = ckpt["meta"]
    model = build_lgn(meta["in_dim"], meta["C"], meta["k"], meta["l"], meta["tau"], device=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, meta


def resolve_encoding_size(meta, dataset):
    """
    The encoding_size to reconstruct a checkpoint's data with: the value
    recorded in the checkpoint's own meta, or the project default for a
    checkpoint that predates the 'encoding_size' meta field -- with a loud
    warning in that case for the quantile-binned datasets, where assuming
    the default is WRONG if the checkpoint was actually trained with a
    non-default --encoding-size. Single-sourced here so
    run_robustness_lgn.py and run_robustness_paired.py resolve it (and warn)
    identically.
    """
    encoding_size = meta.get("encoding_size")
    if encoding_size is None:
        encoding_size = DEFAULT_ENCODING_SIZE
        if dataset in QUANTILE_BINNED_DATASETS:
            print(f"  WARNING: checkpoint meta has no 'encoding_size' (predates that field) "
                  f"-- assuming the default ({DEFAULT_ENCODING_SIZE}). If this checkpoint "
                  f"was trained with a non-default --encoding-size, this reconstruction will "
                  f"be WRONG. Retrain to get a checkpoint with 'encoding_size' recorded.")
    return encoding_size


# ---------------------------------------------------------------------------
# Compiled inference (Petersen et al.'s two tricks: boolean vectorisation +
# a logic-gate adder for GroupSum)
# ---------------------------------------------------------------------------


def compiled_accuracy(model, loader, in_dim):
    """
    Compile the trained model to C and measure accuracy plus TWO per-sample
    inference times (each the minimum over N_TIMING_REPS full test-set
    passes, single-threaded):

      raw -- the compiled C call only (boolean vectorisation: 64 samples
             packed per int64; logic-gate adder for GroupSum). Matches
             Petersen et al.'s timing methodology; excludes Python packing
             and argmax.
      e2e -- packing + C call + argmax, the full prediction pipeline. This
             is the number directly comparable to a tree model's
             clf.predict() latency, which likewise includes its own
             dispatch/validation/argmax overhead (see models/trees._infer).

    Returns (accuracy, raw_time_per_sample_s, e2e_time_per_sample_s).
    """
    compiled = CompiledLogicNet(model, num_bits=64)
    compiled.compile(opt_level=3)

    X = torch.cat([x for x, _ in loader]).numpy().astype(bool)
    y = torch.cat([yb for _, yb in loader]).numpy()
    n_samples = len(y)

    num_bits = compiled.num_bits          # 64
    n_iter   = math.ceil(n_samples / num_bits)
    pad_len  = n_iter * num_bits - n_samples

    def _pack():
        return np.concatenate([X, np.zeros_like(X[:pad_len])]).reshape(-1).astype(np.bool_)

    X_packed = _pack()
    out      = np.zeros(n_iter * num_bits * compiled.num_classes, dtype=np.int32)

    compiled.lib_fn(X_packed, out, n_iter)  # warmup

    best_raw = float("inf")
    for _ in range(N_TIMING_REPS):
        t0 = time.perf_counter()
        compiled.lib_fn(X_packed, out, n_iter)
        best_raw = min(best_raw, time.perf_counter() - t0)

    best_e2e = float("inf")
    preds_t = None
    for _ in range(N_TIMING_REPS):
        t0 = time.perf_counter()
        packed = _pack()
        compiled.lib_fn(packed, out, n_iter)
        preds_t = torch.tensor(out).view(n_iter * num_bits, compiled.num_classes)[:n_samples].argmax(-1)
        best_e2e = min(best_e2e, time.perf_counter() - t0)

    preds = preds_t.numpy()
    return float((preds == y).mean()), best_raw / n_samples, best_e2e / n_samples
