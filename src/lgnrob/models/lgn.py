"""
LGN construction (difflogic) and checkpoint IO, shared by training, the
verifiers and the benchmarks.
"""

import math

import torch
from difflogic import LogicLayer, GroupSum


def build_lgn(in_dim: int, C: int, k: int, l: int, tau: float,
              grad_factor: float = 1.0, device: str = "cpu"):
    """Identical to Petersen et al.'s 'randomly_connected' setup. 'unique'
    wiring gives each gate its own pair of inputs, so a first layer with more
    gates than the in_dim (in_dim - 1) / 2 distinct pairs is wired with
    difflogic's 'random' option instead, which allows repeated pairs. Loading
    a checkpoint restores the saved wiring either way."""
    assert k * 2 >= in_dim, f"k={k} too small for in_dim={in_dim}: need k >= {math.ceil(in_dim/2)}"
    first = 'unique' if k <= in_dim * (in_dim - 1) // 2 else 'random'
    layers = [torch.nn.Flatten()]
    layers.append(LogicLayer(in_dim=in_dim, out_dim=k,
                             device=device, grad_factor=grad_factor, connections=first))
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
