"""
LGN model construction, compiled inference, and checkpoint IO -- shared by
scripts/train_lgn.py (training) and lgn_benchmark.robustness.lgn_circuit
(verification), so the latter (a library module) never depends on a CLI
script.
"""

import math
import time

import numpy as np
import torch
from difflogic import LogicLayer, GroupSum, CompiledLogicNet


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


# ---------------------------------------------------------------------------
# Compiled inference (Petersen et al.'s two tricks: boolean vectorisation +
# a logic-gate adder for GroupSum)
# ---------------------------------------------------------------------------

_N_TIMING_REPS = 200


def compiled_accuracy(model, loader, in_dim):
    """
    Compile the trained model to C and measure accuracy + inference time.

    Both tricks from Petersen et al. are active here (via difflogic):
      - Boolean vectorisation: 64 samples packed into one int64, bitwise ops
      - Logic-gate adder: GroupSum computed via XOR/AND carry chain in C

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
