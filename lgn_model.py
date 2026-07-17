"""
LGN model construction -- shared by train_lgn.py (training) and
robustness/lgn_circuit.py (verification), so the latter (a library module)
does not import from the former (a CLI script).
"""

import math

from difflogic import LogicLayer, GroupSum
import torch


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
