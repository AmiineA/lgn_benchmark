#!/usr/bin/env python3
"""
LGN widths of equal memory to the ReLU networks of the memory-matched study
sweeps (study_config.MEM_*), from the footprint definition itself
(lgnrob.footprint): the inference object of an architecture is built from
placeholder weights and wiring of the right shapes, and its pickled size does
not depend on their values.

    python scripts/memory_match.py            # print the table
    python scripts/memory_match.py --check    # also assert study_config agrees

Width sweep: ReLU 2 hidden layers of w units against LGN 4 layers of m gates,
m = the even width whose footprint is closest to the ReLU network's.
Depth sweep: ReLU L hidden layers of 32 units against LGN L layers of one
fixed width m, the one that keeps the footprint ratio closest to 1 over
L = 1..6 (the ReLU network's first layer, n x 32 weights, makes an exact
match at every depth impossible with one width).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

from lgnrob import footprint as fp  # noqa: E402

N_INPUTS = {"adult": 58, "credit_card": 62}   # encoded input bits
N_CLASSES = 2


def relu_bytes(n: int, hidden: list[int], C: int = N_CLASSES) -> int:
    dims = [n, *hidden, 1 if C == 2 else C]   # one logit for two classes
    coefs = [np.zeros((a, b), np.float32) for a, b in zip(dims, dims[1:])]
    inter = [np.zeros(b, np.float32) for b in dims[1:]]
    return fp.memory_footprint(fp.relu_inference_object(coefs, inter))


def lgn_bytes(n: int, sizes: list[int], C: int = N_CLASSES) -> int:
    first = np.cumsum([0, n, *sizes])
    G = sum(sizes)
    pred = np.concatenate([np.full(s, first[i]) for i, s in enumerate(sizes)])
    net = SimpleNamespace(n_inputs=n, n_classes=C, layer_sizes=list(sizes),
                          op_ids=np.zeros(G, np.int64), pred_a=pred, pred_b=pred)
    return fp.memory_footprint(fp.lgn_inference_object(net))


def _closest_even(f, target: int) -> int:
    """Even m >= 2 with f(m) closest to target, f increasing in m."""
    hi = 2
    while f(hi) < target:
        hi *= 2
    lo = max(2, hi // 2)
    while hi - lo > 2:                       # bisection on even widths
        mid = (lo + hi) // 2
        mid -= mid % 2
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
    return min((lo, hi), key=lambda m: abs(f(m) - target))


def match_width(n: int, w: int, relu_layers: int = 2, lgn_layers: int = 4) -> int:
    return _closest_even(lambda m: lgn_bytes(n, [m] * lgn_layers),
                         relu_bytes(n, [w] * relu_layers))


def match_depth(n: int, units: int = 32, depths=range(1, 7)) -> int:
    """One width for every depth: the ratio LGN / ReLU rises with L (the ReLU
    first layer weighs more than the others), so the width that minimises the
    worst |log ratio| balances L = 1 against L = max(depths)."""
    def worst(m):
        return max(abs(math.log(lgn_bytes(n, [m] * L) / relu_bytes(n, [units] * L)))
                   for L in (min(depths), max(depths)))
    lo, hi = 2, 2 ** 15
    while hi - lo > 4:                       # worst() is unimodal in m
        a = lo + (hi - lo) // 3
        b = hi - (hi - lo) // 3
        if worst(a) < worst(b):
            hi = b
        else:
            lo = a
    return min(range(lo - lo % 2, hi + 2, 2), key=worst)


def table() -> dict:
    import study_config as cfg
    out = {}
    for ds, n in N_INPUTS.items():
        width = {w: match_width(n, w) for w in cfg.MEM_RELU_WIDTHS}
        depth = match_depth(n, cfg.MEM_RELU_DEPTH_UNITS, cfg.MEM_DEPTHS)
        out[ds] = {"width": width, "depth": depth}
        print(f"== {ds} (n = {n}, unique-pair cap {n * (n - 1) // 2})")
        print(f"  width sweep: ReLU {cfg.MEM_RELU_WIDTH_LAYERS} x w  vs  "
              f"LGN {cfg.MEM_LGN_WIDTH_LAYERS} x m")
        for w, m in width.items():
            r = relu_bytes(n, [w] * cfg.MEM_RELU_WIDTH_LAYERS)
            g = lgn_bytes(n, [m] * cfg.MEM_LGN_WIDTH_LAYERS)
            print(f"    w={w:4d}  m={m:6d}  ReLU {r:8,d} B  LGN {g:8,d} B  ratio {g / r:.3f}")
        print(f"  depth sweep: ReLU L x {cfg.MEM_RELU_DEPTH_UNITS}  vs  LGN L x {depth}")
        for L in cfg.MEM_DEPTHS:
            r = relu_bytes(n, [cfg.MEM_RELU_DEPTH_UNITS] * L)
            g = lgn_bytes(n, [depth] * L)
            print(f"    L={L}  ReLU {r:8,d} B  LGN {g:8,d} B  ratio {g / r:.3f}")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true",
                   help="fail if study_config.MEM_LGN_* differ from the computed widths")
    args = p.parse_args(argv)
    t = table()
    if args.check:
        import study_config as cfg
        for ds in N_INPUTS:
            assert cfg.MEM_LGN_WIDTH[ds] == t[ds]["width"], (ds, cfg.MEM_LGN_WIDTH[ds])
            assert cfg.MEM_LGN_DEPTH_WIDTH[ds] == t[ds]["depth"], ds
        print("study_config agrees")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
