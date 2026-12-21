"""
Unit tests of the LGN MILP (lgnrob.verify.milp.lgn_milp): every operator's
rows against its truth table, then the unreduced model solved directly on
small random circuits. Skipped if gurobipy is not installed.
"""

import numpy as np
import pytest
import torch

gp = pytest.importorskip("gurobipy")

from lgnrob.models.lgn import build_lgn
from lgnrob.verify.gatenet import GateNet
from lgnrob.verify.layout_adapter import CatBitSpec, NumBitSpec
from lgnrob.verify.milp.lgn_milp import (
    build_milp_model, _add_gate_constraints, _EQ_OPS, _PRIM_OPS,
)


# ---------------------------------------------------------------------------
# Gate linearization: exhaustive truth-table check for all 16 ops and all 4
# (a, b) assignments -- built as a tiny standalone Gurobi model per assignment (a,
# b fixed via equality constraints), asserting the solved z matches.
# ---------------------------------------------------------------------------

def _ground_truth(op_id, a, b):
    table = {
        0: lambda a, b: False, 1: lambda a, b: a and b,
        2: lambda a, b: a and not b, 3: lambda a, b: a,
        4: lambda a, b: (not a) and b, 5: lambda a, b: b,
        6: lambda a, b: a != b, 7: lambda a, b: a or b,
        8: lambda a, b: not (a or b), 9: lambda a, b: not (a != b),
        10: lambda a, b: not b, 11: lambda a, b: (not b) or a,
        12: lambda a, b: not a, 13: lambda a, b: (not a) or b,
        14: lambda a, b: not (a and b), 15: lambda a, b: True,
    }
    return table[op_id](a, b)


@pytest.mark.parametrize("op_id", range(16))
def test_gate_linearization_matches_truth_table(op_id):
    for a_val in (0.0, 1.0):
        for b_val in (0.0, 1.0):
            m = gp.Model()
            m.Params.OutputFlag = 0
            a = m.addVar(lb=0.0, ub=1.0, vtype=gp.GRB.CONTINUOUS)
            b = m.addVar(lb=0.0, ub=1.0, vtype=gp.GRB.CONTINUOUS)
            z = m.addVar(lb=0.0, ub=1.0, vtype=gp.GRB.CONTINUOUS)
            m.addConstr(a == a_val)
            m.addConstr(b == b_val)
            _add_gate_constraints(m, op_id, a, b, z, name="g")
            m.setObjective(0, gp.GRB.MINIMIZE)
            m.optimize()
            assert m.Status == gp.GRB.OPTIMAL, (op_id, a_val, b_val, m.Status)
            expected = float(_ground_truth(op_id, bool(a_val), bool(b_val)))
            assert abs(z.X - expected) < 1e-9, (op_id, a_val, b_val, z.X, expected)


def test_gate_op_table_covers_all_16_ops():
    assert set(_EQ_OPS) | set(_PRIM_OPS) == set(range(16))


# ---------------------------------------------------------------------------
# Random circuits, and the MILP built and solved directly
# ---------------------------------------------------------------------------

_IN_DIM = 8


def _random_circuit(seed):
    torch.manual_seed(seed)
    model = build_lgn(in_dim=_IN_DIM, C=2, k=_IN_DIM, l=2, tau=10.0)
    model.eval()
    numeric_specs = [_thermometer("f0", 0, 4), _thermometer("f1", 3, 4)]
    cat_specs = [CatBitSpec("cat0", start=6, length=2)]
    return model, numeric_specs, cat_specs


def _thermometer(name, start, n_buckets):
    return NumBitSpec(name, start, n_buckets - 1, tuple(range(n_buckets)))


def _weights(numeric_specs):
    return {f.name: 1.0 / (f.n_buckets - 1) for f in numeric_specs}


def _solve(model, in_dim, x, pred, numeric_specs, cat_specs, objective="l1"):
    """{"robust", "distance", "xp", "gate_values", "status"} of the unreduced MILP."""
    gm = gp.Model()
    gm.Params.OutputFlag = 0
    gm.Params.Threads = 1
    gm.Params.IntFeasTol = 1e-9
    gm.Params.FeasibilityTol = 1e-9
    built = build_milp_model(gm, GateNet.from_torch(model), in_dim, x, pred, 2,
                             numeric_specs, cat_specs, _weights(numeric_specs),
                             objective=objective)
    gm.optimize()
    if gm.Status == gp.GRB.INFEASIBLE:
        return {"robust": True, "distance": None, "status": "INFEASIBLE"}
    assert gm.Status == gp.GRB.OPTIMAL, gm.Status
    return {"robust": False, "distance": gm.ObjVal, "xp": built.input_bits(),
            "gate_values": np.array([z.X for z in built.gate_vars]), "status": "OPTIMAL"}


def _attackable_point(model, seed):
    rng = np.random.RandomState(seed)
    f0b, f1b = rng.randint(0, 4), rng.randint(0, 4)
    f0 = [1.0] * f0b + [0.0] * (3 - f0b)
    f1 = [1.0] * f1b + [0.0] * (3 - f1b)
    cat = [0.0, 0.0]
    cat[rng.randint(0, 2)] = 1.0
    x = np.array(f0 + f1 + cat)
    with torch.no_grad():
        pred = int(model(torch.tensor(x, dtype=torch.float32).round().reshape(1, _IN_DIM)).argmax(-1).item())
    return x, pred


# ---------------------------------------------------------------------------
# Core correctness: z_g integrality, witness validity, distance recomputation
# ---------------------------------------------------------------------------

def test_gate_outputs_integral_and_witness_valid_on_flip():
    found_a_flip = False
    for seed in range(20):
        model, numeric_specs, cat_specs = _random_circuit(seed)
        x, pred = _attackable_point(model, seed)
        weights = _weights(numeric_specs)
        verdict = _solve(model, _IN_DIM, x, pred, numeric_specs, cat_specs)
        if verdict["robust"]:
            continue
        found_a_flip = True
        gate_vals = verdict["gate_values"]
        assert np.all((np.abs(gate_vals) < 1e-9) | (np.abs(gate_vals - 1.0) < 1e-9)), gate_vals

        xp = verdict["xp"]
        # Independent re-derivation of the objective from xp (numpy only,
        # no Gurobi involved) must match the solver's own reported value.
        recomputed = 0.0
        for feat in numeric_specs:
            w = weights[feat.name]
            orig_seg = x[feat.start:feat.start + feat.width]
            new_seg = xp[feat.start:feat.start + feat.width]
            orig_level = int(round(float(orig_seg.sum())))
            new_level = int(round(float(new_seg.sum())))
            recomputed += w * abs(new_level - orig_level)
        for block in cat_specs:
            c0 = int(np.argmax(x[block.start:block.start + block.length]))
            recomputed += 0.5 * (1.0 - xp[block.start + c0])
        assert abs(recomputed - verdict["distance"]) < 1e-6, (recomputed, verdict["distance"])
    assert found_a_flip, "no seed produced a flip -- test is vacuous"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_already_misclassified_point_gives_zero_distance():
    """Passing pred_class != the point's OWN winning class (an
    'already-misclassified relative to pred_class' point) must find x'=x0
    itself as a witness, at distance 0."""
    model, numeric_specs, cat_specs = _random_circuit(seed=0)
    x, real_pred = _attackable_point(model, seed=0)
    fake_pred = 1 - real_pred  # the class x is actually NOT predicted as
    res = _solve(model, _IN_DIM, x, fake_pred, numeric_specs, cat_specs)
    assert res["robust"] is False
    assert res["distance"] < 1e-9


def test_k_f_equals_2_numeric_feature():
    """A numeric feature with n_buckets=2 (thermometer width=1, a single
    bit) must encode/optimize without error."""
    torch.manual_seed(42)
    in_dim = 6
    model = build_lgn(in_dim=in_dim, C=2, k=in_dim, l=2, tau=10.0)
    model.eval()
    numeric_specs = [_thermometer("f0", 0, 2)]
    cat_specs = [CatBitSpec("cat0", start=1, length=5)]
    for f0 in (0.0, 1.0):
        for c in range(5):
            cat = [0.0] * 5
            cat[c] = 1.0
            x = np.array([f0] + cat)
            with torch.no_grad():
                pred = int(model(torch.tensor(x, dtype=torch.float32).round().reshape(1, in_dim)).argmax(-1).item())
            res = _solve(model, in_dim, x, pred, numeric_specs, cat_specs)
            assert res["robust"] in (True, False)
            if not res["robust"]:
                assert res["distance"] >= -1e-9


def test_infeasible_point_is_certified_robust():
    """At least one seed among a batch of random circuits/points must be
    provably unflippable (INFEASIBLE) -- covered by seed 2 in the earlier
    exploration run, re-verified here as a standing regression test."""
    any_robust = False
    for seed in range(20):
        model, numeric_specs, cat_specs = _random_circuit(seed)
        x, pred = _attackable_point(model, seed)
        res = _solve(model, _IN_DIM, x, pred, numeric_specs, cat_specs)
        if res["robust"]:
            any_robust = True
            assert res["distance"] is None
    assert any_robust, "no seed produced a robust point -- test is vacuous"


def test_linf_never_exceeds_l1():
    """max(costs) <= sum(costs) for any nonneg costs, so the Linf radius can
    never exceed the L1 radius."""
    for seed in range(15):
        model, numeric_specs, cat_specs = _random_circuit(seed)
        x, pred = _attackable_point(model, seed)
        res_l1 = _solve(model, _IN_DIM, x, pred, numeric_specs, cat_specs, "l1")
        res_linf = _solve(model, _IN_DIM, x, pred, numeric_specs, cat_specs, "linf")
        assert res_l1["robust"] == res_linf["robust"], seed
        if not res_l1["robust"]:
            assert res_linf["distance"] <= res_l1["distance"] + 1e-6, seed
