"""
The MILP, MaxSAT and CP-SAT audits with the shared record against enumeration of every
valid input, on small random circuits. Each is skipped if its package is missing.
"""

import importlib
import itertools
from fractions import Fraction

import numpy as np
import pytest

from _clearlgn_helpers import GateNetModule, make_gatenet
from lgnrob.verify.layout_adapter import CatBitSpec, NumBitSpec

NS = [NumBitSpec("a", 0, 3, tuple(range(4))), NumBitSpec("b", 3, 2, tuple(range(3)))]
CS = [CatBitSpec("c", 5, 3)]
W = {"a": 1 / 3, "b": 1 / 2}
INPUTS = [([int(i < a) for i in range(3)] + [int(i < b) for i in range(2)]
           + [int(i == c) for i in range(3)], (a, b, c))
          for a, b, c in itertools.product(range(4), range(3), range(3))]


def distance(u, v):
    return (Fraction(abs(u[0] - v[0]), 3) + Fraction(abs(u[1] - v[1]), 2)
            + (Fraction(1, 2) if u[2] != v[2] else 0))


def random_net(rng, n_classes, width=12):
    layers, first, prev = [], 0, 8
    for w in (width, width, 12):
        layers.append([(int(rng.integers(16)), first + int(rng.integers(prev)),
                        first + int(rng.integers(prev))) for _ in range(w)])
        first, prev = first + prev, w
    return make_gatenet(8, layers, n_classes)


CONFIGS = [("maxsat", dict(solver="gc4", card="native", stratified=True)),
           ("maxsat", dict(solver="mc", card="native", stratified=False)),
           ("maxsat", dict(solver="g3", card="totalizer", stratified=True)),
           ("maxsat", dict(solver="cd195", card="kmtotalizer", stratified=False)),
           ("cpsat", {}), ("milp", {})]


def solver(name):
    pytest.importorskip({"maxsat": "pysat", "cpsat": "ortools", "milp": "gurobipy"}[name])
    module = "milp.solve" if name == "milp" else f"sat.{name}"
    return importlib.import_module(f"lgnrob.verify.{module}").solve_point


@pytest.mark.parametrize("name,options", CONFIGS)
@pytest.mark.parametrize("n_classes,targeted", [(2, False), (3, False), (3, True), (4, True)])
def test_optimum_matches_enumeration(name, options, n_classes, targeted):
    solve_point = solver(name)
    rng = np.random.default_rng(n_classes)
    flipped = robust = 0
    for _ in range(25):
        net = random_net(rng, n_classes)
        X = np.array([bits for bits, _ in INPUTS], dtype=np.float64)
        pred = np.asarray(net.class_scores(X)).argmax(-1)     # ties: smallest index
        i = int(rng.integers(len(INPUTS)))
        target = int(rng.choice([c for c in range(n_classes) if c != pred[i]])) \
            if targeted else None
        other = [distance(INPUTS[i][1], lv) for (_, lv), p in zip(INPUTS, pred)
                 if (p == target if targeted else p != pred[i])]
        r = solve_point(GateNetModule(net), X[i], int(pred[i]), n_classes, NS, CS, W,
                        30, gatenet=net, target_class=target, **options)
        assert r["exact"]
        assert r["r_star"] == (str(min(other)) if other else None)
        assert r["status"] == ("optimal" if other else "robust")
        parts = sum(r[k] for k in ("extract_s", "encode_s", "solve_s", "check_s"))
        assert abs(parts - r["total_s"]) < 1e-9
        for trace, sign in ((r["upper_trace"], 1), (r["lower_trace"], -1)):
            assert not other or all(sign * (v - r["distance"]) >= -1e-9 for _, v in trace)
        flipped, robust = flipped + bool(other), robust + (not other)
    assert flipped and robust


@pytest.mark.parametrize("name", ["maxsat", "cpsat"])
def test_time_limit_is_reported_as_timeout(name):
    net = random_net(np.random.default_rng(0), 2)
    r = solver(name)(GateNetModule(net), INPUTS[0][0], 0, 2, NS, CS, W, 0, gatenet=net)
    assert r["status"] == "timeout" and not r["exact"] and r["r_star"] is None
