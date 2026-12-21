"""Shared helpers for the ClearLGN tests -- not collected as tests."""

import itertools

import numpy as np
import torch

from lgnrob.verify.clearlgn.layout import FeatureLayout
from lgnrob.verify.gatenet import GateNet
from lgnrob.verify.layout_adapter import CatBitSpec, NumBitSpec


class GateNetModule(torch.nn.Module):
    """
    A torch module whose forward pass is a hand-built GateNet's class scores.

    Needed because the witness validation in the ClearLGN loop deliberately
    goes through `validate_adversarial_example_lgn`, i.e. through a REAL
    forward pass rather than through the reasoning that produced the witness.
    For circuits assembled by hand (the small worked example, the
    L1 double-flip fixtures) there is no trained difflogic module to point it
    at, so this stands in. Tests that use a difflogic-trained network use the
    real module instead.
    """

    def __init__(self, gatenet):
        super().__init__()
        self.gatenet = gatenet

    def forward(self, x):
        scores = self.gatenet.class_scores(x.detach().cpu().numpy())
        return torch.tensor(scores, dtype=torch.float32)


def make_gatenet(n_inputs, layers, n_classes):
    """
    Build a GateNet from an explicit description.

    `layers` is a list of layers, each a list of (op_id, pred_a, pred_b) with
    predecessors given as GLOBAL node ids (input bits are 0..n_inputs-1).
    """
    op_ids, pred_a, pred_b, sizes = [], [], [], []
    for layer in layers:
        sizes.append(len(layer))
        for op, a, b in layer:
            op_ids.append(op)
            pred_a.append(a)
            pred_b.append(b)
    return GateNet(
        n_inputs=n_inputs,
        layer_sizes=tuple(sizes),
        op_ids=np.asarray(op_ids, dtype=np.int64),
        pred_a=np.asarray(pred_a, dtype=np.int64),
        pred_b=np.asarray(pred_b, dtype=np.int64),
        n_classes=n_classes,
    )


def make_layout(numeric_buckets=(), cat_lengths=(), gamma=0.5):
    """A FeatureLayout with the given numeric bucket counts (thermometer) and
    categorical block widths, laid out contiguously in that order."""
    numeric_specs, cat_specs = [], []
    pos = 0
    for i, k in enumerate(numeric_buckets):
        spec = NumBitSpec(f"n{i}", pos, k - 1, tuple(range(k)))
        numeric_specs.append(spec)
        pos += spec.width
    for i, m in enumerate(cat_lengths):
        cat_specs.append(CatBitSpec(f"c{i}", pos, m))
        pos += m
    weights = {s.name: 1.0 / (s.n_buckets - 1) for s in numeric_specs}
    layout = FeatureLayout(numeric_specs, cat_specs, weights, gamma)
    return layout, numeric_specs, cat_specs, weights


def enumerate_valid(layout):
    """Every valid encoding in X, as an (N, n_bits) array. Only usable for
    small layouts -- which is the point: the brute-force tests need the whole
    space."""
    ranges = [range(b.n_levels) for b in layout.blocks]
    rows = [layout.encode(levels) for levels in itertools.product(*ranges)]
    return np.asarray(rows, dtype=np.int64)


def brute_force_r_star(gatenet, layout, x0, pred_class, norm):
    """
    r* computed by exhaustive enumeration of the valid input space -- the
    ground truth the MILP is checked against on tiny instances. Returns
    (r_star_or_None, witness_or_None); None means the point is robust.
    """
    X = enumerate_valid(layout)
    preds = gatenet.predict(X)
    levels0 = layout.levels_at(x0)
    best, best_x = None, None
    for x, p in zip(X, preds):
        if int(p) == int(pred_class):
            continue
        d = layout.distance(levels0, layout.levels_at(x), norm)
        if best is None or d < best:
            best, best_x = d, x
    return best, best_x
