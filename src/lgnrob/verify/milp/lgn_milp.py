"""
MILP backend (Gurobi) for LGN adversarial-distance verification -- a
baseline alternative to the Z3/SAT backend (lgn_circuit.CachedLgnCircuit +
robustness/variant_c.py's L_inf / robustness/variant_d.py's L_1), solved to
PROVEN OPTIMALITY via a single direct MILP optimization per point.

Drop-in swappable with the Z3 side for a single attacked point:
MilpSearch.search() returns the same core keys as
LgnVariantCSearch.search()/LgnVariantDSearch.search() --
{"robust", "distance", "lower", "flip_to_class", "n_examples", "n_queries",
"search_time_s", "changed_features"} -- plus MILP-only "instrumentation".
Reuses existing infrastructure rather than duplicating it: model/checkpoint
loading is models.lgn.load_lgn_checkpoint (caller's responsibility, exactly
as for the Z3 side's compute_rob_*_lgn), bit layout is
robustness.lgn_circuit.lgn_layout / compute_feature_weights_lgn, adversarial
-example validation against the REAL PyTorch forward pass is
robustness.lgn_circuit.validate_adversarial_example_lgn, and
"changed_features" is robustness.feature_importance.changed_feature_names_lgn.

Tie-break convention: identical to lgn_circuit.flip_constraint (argmax's
lower-index-wins rule), but that function encodes it as a strict/non-strict
choice per (pred_class, other_class) pair -- NOT as a single scalar delta,
despite a naive MILP misclassification constraint
(s_c >= s_y + delta - M*(1-u_c)) suggesting one. See _tie_delta: delta is
ADAPTIVE, one value per rival class, exactly mirroring flip_constraint.

Baseline scope only -- deliberately NOT implemented here (would contaminate
timing comparisons against the Z3 baseline, these come later):
no warm starts, no custom cuts/heuristics tuning, no circuit-level
presolve/simplification pass of our own (every gate constraint for the
FULL literal circuit is always emitted -- Gurobi's own default internal MIP
presolve is left untouched, since that is just "how Gurobi solves a model
handed to it", not a technique we are adding on top), and no model reuse
across points or queries -- a fresh gp.Model is built from scratch for
every MilpSearch.search() call.

ClearLGN (robustness/clearlgn/) is that circuit-level reduction, added as a
LAYER ON TOP rather than folded in here. It reaches this module through
exactly two optional arguments of build_milp_model -- `reduction` and
`budget` -- both defaulting to absent. With both absent the emitted model is
the baseline above, unchanged: same rows, same order, same names. That is
what makes the ablation ladder meaningful, since rung 1 IS this baseline and
must not quietly acquire any of the reduction's benefit. The one structural
change made for ClearLGN's sake is that the circuit is now read from a
robustness.gatenet.GateNet instead of being walked out of the torch module
inline; GateNet extracts the same `selected_inputs` wiring and
`weights.argmax(-1)` operators, so this is a change of plumbing, not of
formulation.

gurobipy is an OPTIONAL dependency: this module (and the rest of the
package) imports cleanly without it installed; only actually building/
solving a model requires it (see require_gurobi()) and a Gurobi license.
"""

import time

import numpy as np
import torch

from lgnrob.config_lgn import CATEGORICAL_SWITCH_COST
from lgnrob.verify.gatenet import GateNet
from lgnrob.verify.lgn_circuit import (
    validate_adversarial_example_lgn, AdversarialExampleInvalid,
)
from lgnrob.verify.feature_importance import changed_feature_names_lgn
from lgnrob.verify.sampling import select_sample_indices

try:
    import gurobipy as gp
    from gurobipy import GRB
    _HAS_GUROBI = True
except ImportError:
    _HAS_GUROBI = False


def require_gurobi():
    if not _HAS_GUROBI:
        raise RuntimeError(
            "gurobipy is not installed -- the MILP backend needs it "
            "(pip install 'lgn-benchmark[milp]', or 'pip install gurobipy' "
            "directly) plus a valid Gurobi license. The Z3 backend "
            "(robustness.variant_c / robustness.variant_d) has no such "
            "dependency and remains fully usable without it."
        )


# ---------------------------------------------------------------------------
# Gate linearization: one generic helper for all 16 difflogic op ids,
# identical op-id table to lgn_circuit._gate_expr (verified against
# difflogic's own functional.py bin_op; cross-checked truth-table-exact
# against this module's own table during development).
#
# 6 ops (A, B, NOT A, NOT B, constants 0/1) reduce to a plain equality
# constraint (the "EQ bucket"); the remaining 10 reduce to one of
# AND/OR/XOR with 0-2 of the two inputs complemented and (for NAND/NOR/
# XNOR specifically) the output complemented -- z is replaced by 1-z, per
# the task spec's own phrasing, rather than pushing the complementation
# onto the inputs via De Morgan (a XOR(1-a,b) reformulation of XNOR would
# also be correct, but doesn't match the "z replaced by 1-z" wording of
# what was asked).
# ---------------------------------------------------------------------------

_EQ_OPS = {
    0: lambda a, b: 0,
    3: lambda a, b: a,
    5: lambda a, b: b,
    10: lambda a, b: 1 - b,
    12: lambda a, b: 1 - a,
    15: lambda a, b: 1,
}

# op_id -> (base, complement_a, complement_b, complement_z)
_PRIM_OPS = {
    1:  ("AND", False, False, False),  # A AND B
    2:  ("AND", False, True,  False),  # A AND NOT B  ("not(A implies B)")
    4:  ("AND", True,  False, False),  # NOT A AND B
    6:  ("XOR", False, False, False),
    7:  ("OR",  False, False, False),
    8:  ("OR",  False, False, True),   # NOR = 1 - OR(a, b)
    9:  ("XOR", False, False, True),   # XNOR = 1 - XOR(a, b)
    11: ("OR",  False, True,  False),  # A OR NOT B
    13: ("OR",  True,  False, False),  # NOT A OR B  ("A implies B")
    14: ("AND", False, False, True),   # NAND = 1 - AND(a, b)
}


def _add_gate_constraints(m, op_id, a, b, z, name):
    """Adds the linear constraints forcing the CONTINUOUS [0, 1] var z to
    equal difflogic op `op_id` applied to a, b (each an input BINARY var
    or an upstream gate's z). z is never declared integer -- these
    constraints (the standard convex-hull-of-{0,1}^2 linearizations of
    AND/OR/XOR) force it to an exact 0/1 value whenever a, b themselves
    are 0/1, which holds inductively from the binary input vars up
    through every layer."""
    if op_id in _EQ_OPS:
        m.addConstr(z == _EQ_OPS[op_id](a, b), name=name)
        return
    base, ca, cb, cz = _PRIM_OPS[op_id]
    x = (1 - a) if ca else a
    y = (1 - b) if cb else b
    w = (1 - z) if cz else z
    if base == "AND":
        m.addConstr(w <= x, name=f"{name}_c1")
        m.addConstr(w <= y, name=f"{name}_c2")
        m.addConstr(w >= x + y - 1, name=f"{name}_c3")
    elif base == "OR":
        m.addConstr(w >= x, name=f"{name}_c1")
        m.addConstr(w >= y, name=f"{name}_c2")
        m.addConstr(w <= x + y, name=f"{name}_c3")
    elif base == "XOR":
        m.addConstr(w >= x - y, name=f"{name}_c1")
        m.addConstr(w >= y - x, name=f"{name}_c2")
        m.addConstr(w <= x + y, name=f"{name}_c3")
        m.addConstr(w <= 2 - x - y, name=f"{name}_c4")
    else:
        raise AssertionError(op_id)  # pragma: no cover


# ---------------------------------------------------------------------------
# Bulk gate emission.
#
# The circuit contributes ~4G rows, and emitting them one at a time through
# `addConstr` costs ~29 us per gate in gurobipy call overhead -- which on
# these models is the single largest term in the whole pipeline, larger than
# the solve. Measured on 6000 three-term rows: addConstr 114 ms,
# addLConstr+LinExpr 28 ms, addMConstr with a scipy CSR 7.3 ms. So the rows
# are assembled as COO triplets in numpy and handed over in ONE call.
#
# This changes HOW the rows are emitted, never WHICH rows: the system below
# is the same eq. (7)/(8) linearization _add_gate_constraints writes, and
# tests/test_clearlgn_equivalence.py checks the two builders produce models
# with identical constraint matrices (as multisets of rows) and identical
# optima. The row-by-row builder is kept as the readable reference the fast
# path is tested against.
#
# Affine forms. Every node's value is written  c * x[col] + o  with
# c in {-1, 0, +1}; c = 0 means the node is a constant (a bit frozen by
# Lemma 5, or a gate certified constant by Theorem 8) and contributes only to
# the right-hand side. A contracted gate takes its root's form with the sign
# flipped and the offset complemented when the parity is odd. Because
# `alias_root` is always a fully RESOLVED root, all four cases are pure
# gathers with no sequential dependency -- there is no per-gate Python loop
# anywhere in this path.
# ---------------------------------------------------------------------------

# base -> list of rows, each (sw, sx, sy, k, kx, ky, kw, sense), meaning
#   sw*cw*W + sx*cx*X + sy*cy*Y  <sense>  k + kx*ox + ky*oy + kw*ow
_ROW_TEMPLATES = {
    "AND": [
        (1, -1, 0, 0, 1, 0, -1, "<"),      # w <= x
        (1, 0, -1, 0, 0, 1, -1, "<"),      # w <= y
        (1, -1, -1, -1, 1, 1, -1, ">"),    # w >= x + y - 1
    ],
    "OR": [
        (1, -1, 0, 0, 1, 0, -1, ">"),      # w >= x
        (1, 0, -1, 0, 0, 1, -1, ">"),      # w >= y
        (1, -1, -1, 0, 1, 1, -1, "<"),     # w <= x + y
    ],
    "XOR": [
        (1, -1, 1, 0, 1, -1, -1, ">"),     # w >= x - y
        (1, 1, -1, 0, -1, 1, -1, ">"),     # w >= y - x
        (1, -1, -1, 0, 1, 1, -1, "<"),     # w <= x + y
        (1, 1, 1, 2, -1, -1, -1, "<"),     # w <= 2 - x - y
    ],
}

# op_id -> (coef, offset) of the right-hand side of the degenerate ops, as a
# function of the RAW (uncomplemented) predecessor forms.
_EQ_RHS = {
    0:  lambda ca, oa, cb, ob: (0.0, 0.0, 0.0, 0.0),          # z = 0
    15: lambda ca, oa, cb, ob: (0.0, 0.0, 0.0, 1.0),          # z = 1
    3:  lambda ca, oa, cb, ob: (ca, oa, 0.0, 0.0),            # z = a
    12: lambda ca, oa, cb, ob: (-ca, 1.0 - oa, 0.0, 0.0),     # z = 1 - a
    5:  lambda ca, oa, cb, ob: (0.0, 0.0, cb, ob),            # z = b
    10: lambda ca, oa, cb, ob: (0.0, 0.0, -cb, 1.0 - ob),     # z = 1 - b
}


def _affine_forms(gatenet, reduction, n_free_bits, bit_col, bit_const):
    """
    Per-NODE affine form (coef, col, offset) for the whole circuit, computed
    with vectorized gathers. Returns (coef, col, off, gate_col), where
    `gate_col` is the column of each SURVIVING gate (-1 for the rest).
    """
    n_nodes, n_inputs = gatenet.n_nodes, gatenet.n_inputs
    coef = np.zeros(n_nodes, dtype=np.float64)
    col = np.full(n_nodes, -1, dtype=np.int64)
    off = np.zeros(n_nodes, dtype=np.float64)

    free = bit_col >= 0
    coef[:n_inputs][free] = 1.0
    col[:n_inputs][free] = bit_col[free]
    off[:n_inputs][~free] = bit_const[~free]

    if reduction is None or reduction.kind is None:
        kind = np.zeros(gatenet.n_gates, dtype=np.int8)
    else:
        kind = reduction.kind
    survives = kind == 0
    gate_col = np.full(gatenet.n_gates, -1, dtype=np.int64)
    gate_col[survives] = n_free_bits + np.arange(int(survives.sum()))

    g_nodes = n_inputs + np.arange(gatenet.n_gates)
    coef[g_nodes[survives]] = 1.0
    col[g_nodes[survives]] = gate_col[survives]

    if reduction is not None and reduction.kind is not None:
        is_const = kind == 1
        off[g_nodes[is_const]] = reduction.const_val[is_const]
        is_alias = kind == 2
        if is_alias.any():
            roots = reduction.alias_root[is_alias]
            par = reduction.alias_parity[is_alias].astype(np.float64)
            # parity 0: (c, o) ; parity 1: (-c, 1 - o)
            sign = 1.0 - 2.0 * par
            coef[g_nodes[is_alias]] = sign * coef[roots]
            col[g_nodes[is_alias]] = col[roots]
            off[g_nodes[is_alias]] = par + sign * off[roots]
    return coef, col, off, gate_col


def _add_gate_constraints_bulk(m, gatenet, columns, coef, col, off, gate_col):
    """Emit every gate row of the surviving circuit in a single addMConstr."""
    import scipy.sparse as sp

    survives = np.flatnonzero(gate_col >= 0)
    if len(survives) == 0:
        return
    n_inputs = gatenet.n_inputs
    a_nodes = gatenet.pred_a[survives]
    b_nodes = gatenet.pred_b[survives]
    ops = gatenet.op_ids[survives]
    cw_col = gate_col[survives]

    rows_i, rows_j, rows_v, rhs, sense = [], [], [], [], []
    n_rows = 0

    def emit(sel, w_c, w_col, x_c, x_col, x_o, y_c, y_col, y_o, w_o, templates):
        nonlocal n_rows
        for (sw, sx, sy, k, kx, ky, kw, sn) in templates:
            r = n_rows + np.arange(len(sel))
            n_rows += len(sel)
            for mult, c, cc in ((sw, w_c, w_col), (sx, x_c, x_col), (sy, y_c, y_col)):
                if mult == 0:
                    continue
                nz = c != 0.0
                rows_i.append(r[nz]); rows_j.append(cc[nz]); rows_v.append(mult * c[nz])
            rhs.append(k + kx * x_o + ky * y_o + kw * w_o)
            sense.append(np.full(len(sel), sn))

    for op_id in np.unique(ops):
        sel = np.flatnonzero(ops == op_id)
        ca, oa = coef[a_nodes[sel]], off[a_nodes[sel]]
        cb, ob = coef[b_nodes[sel]], off[b_nodes[sel]]
        ja, jb = col[a_nodes[sel]], col[b_nodes[sel]]
        jw = cw_col[sel]
        op_id = int(op_id)
        if op_id in _EQ_RHS:
            ea_c, ea_o, eb_c, eb_o = _EQ_RHS[op_id](ca, oa, cb, ob)
            ea_c = np.broadcast_to(np.asarray(ea_c, dtype=np.float64), ca.shape)
            eb_c = np.broadcast_to(np.asarray(eb_c, dtype=np.float64), cb.shape)
            const = (np.broadcast_to(np.asarray(ea_o, dtype=np.float64), ca.shape)
                     + np.broadcast_to(np.asarray(eb_o, dtype=np.float64), cb.shape))
            r = n_rows + np.arange(len(sel))
            n_rows += len(sel)
            rows_i.append(r); rows_j.append(jw); rows_v.append(np.ones(len(sel)))
            for c, j in ((-ea_c, ja), (-eb_c, jb)):
                nz = c != 0.0
                rows_i.append(r[nz]); rows_j.append(j[nz]); rows_v.append(c[nz])
            rhs.append(const)
            sense.append(np.full(len(sel), "="))
            continue
        base, cmp_a, cmp_b, cmp_z = _PRIM_OPS[op_id]
        cx, ox = (-ca, 1.0 - oa) if cmp_a else (ca, oa)
        cy, oy = (-cb, 1.0 - ob) if cmp_b else (cb, ob)
        cw = np.full(len(sel), -1.0 if cmp_z else 1.0)
        ow = np.full(len(sel), 1.0 if cmp_z else 0.0)
        emit(sel, cw, jw, cx, ja, ox, cy, jb, oy, ow, _ROW_TEMPLATES[base])

    A = sp.csr_matrix(
        (np.concatenate(rows_v),
         (np.concatenate(rows_i), np.concatenate(rows_j))),
        shape=(n_rows, len(columns)),
    )
    m.addMConstr(A, columns, np.concatenate(sense), np.concatenate(rhs))


def _build_gate_circuit(m, gatenet, node_value, reduction=None):
    """
    Gurobi counterpart to lgn_circuit.encode_lgn_circuit: one continuous z
    var per gate, constrained by _add_gate_constraints.

    Takes a robustness.gatenet.GateNet rather than the torch module. That
    extraction reads the SAME two pieces of state this function used to read
    inline (`selected_inputs` for the wiring, `weights.argmax(-1)` for the
    hardened operator) and asserts the strict layering they imply, so with
    `reduction=None` the emitted rows -- their number, their order and their
    names -- are exactly what this function emitted before. The indirection
    exists so that the SAME builder can also emit a ClearLGN-REDUCED circuit
    (robustness/clearlgn/), instead of a second builder that would have to be
    kept in step with this one by test alone.

    `node_value` is a dict, pre-populated with the input bits' values (a
    Gurobi Var, or a plain float for a bit frozen by Lemma 5) and filled in
    here for every gate node.

    `reduction`, when given, is a clearlgn.reduce.Reduction. Its effect is
    entirely local to this loop:
      - a gate in `dead_nodes` is not emitted at all;
      - a gate with verdict ("const", v) becomes the float v -- no variable,
        no rows, and the value folds into the class-score constant;
      - a gate with verdict ("alias", root, parity) becomes node_value[root]
        or 1 - node_value[root] -- again no variable and no rows;
      - anything else is emitted exactly as in the unreduced case, with its
        predecessor references read out of node_value, which already holds
        the resolved value of any contracted predecessor.

    Returns (class_chunks, gate_vars): class_chunks[c] is the list of value
    expressions GroupSum assigns to class c (Vars, floats, or LinExprs), and
    gate_vars is every z Var actually created, in creation order, for the
    "all z_g are within 1e-9 of 0/1" validation.
    """
    gate_vars = []
    verdicts = reduction.gate_verdict if reduction is not None else {}
    dead = reduction.dead_nodes if reduction is not None else frozenset()

    for layer in range(1, gatenet.n_layers + 1):
        offset = gatenet.gate_offset(layer)
        for gi in gatenet.gates_in_layer(layer):
            node = gatenet.node_of_gate(gi)
            if node in dead:
                continue
            g = gi - offset                     # index within the layer
            layer_idx = layer - 1               # 0-based, as the names always were
            verdict = verdicts.get(node)
            if verdict is not None:
                if verdict[0] == "const":
                    node_value[node] = float(verdict[1])
                else:
                    _, root, parity = verdict
                    src = node_value[root]
                    node_value[node] = (1 - src) if parity else src
                continue
            a = node_value[int(gatenet.pred_a[gi])]
            b = node_value[int(gatenet.pred_b[gi])]
            z = m.addVar(lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name=f"z_{layer_idx}_{g}")
            _add_gate_constraints(m, int(gatenet.op_ids[gi]), a, b, z,
                                  name=f"gate_{layer_idx}_{g}")
            node_value[node] = z
            gate_vars.append(z)

    class_chunks = [
        [node_value[node] for node in group] for group in gatenet.output_groups()
    ]
    return class_chunks, gate_vars


# ---------------------------------------------------------------------------
# Input-domain constraints (matches lgn_circuit.NumericBitSpec/CatBitSpec's
# validity semantics, restated directly per the task's own formulation
# rather than reusing lgn_circuit.numeric_domain_constraint/
# cat_domain_constraint -- those build z3.Or-over-options expressions and
# also carry the Z3-side's "stay pinned"/all-zero-vocabulary exceptions
# (see cat_domain_constraint's docstring), which the MILP spec does not
# call for: every categorical block here is always free to move to any of
# its `length` valid one-hot positions).
# ---------------------------------------------------------------------------

def _is_const(v):
    """A bit fixed by Lemma 5 is passed through as a plain float instead of a
    Gurobi Var (see build_milp_model), so validity rows have to know the
    difference. With no reduction every bit is a Var and every branch below
    that mentions constants is dead code."""
    return isinstance(v, (int, float))


def _add_numeric_domain(m, bits, feat):
    """Thermometer monotonicity t[i+1] <= t[i], or one-hot sum == 1.

    A row all of whose bits were frozen carries no variable. Gurobi rejects
    such a row, and it would be vacuous anyway -- but only if it actually
    HOLDS, so it is asserted rather than skipped silently: a violated one
    would mean Lemma 5 fixed a bit to a value outside X, which is a
    soundness bug and not something to shrug off."""
    if feat.encoding == "thermometer":
        for i in range(feat.width - 1):
            lhs, rhs = bits[i + 1], bits[i]
            if _is_const(lhs) and _is_const(rhs):
                assert lhs <= rhs + 1e-9, (
                    f"frozen thermometer bits of {feat.name!r} violate monotonicity "
                    f"at index {i}: {rhs} then {lhs}"
                )
                continue
            m.addConstr(lhs <= rhs, name=f"thermo_{feat.name}_{i}")
    else:
        if all(_is_const(b) for b in bits):
            assert abs(sum(bits) - 1) < 1e-9, f"frozen one-hot block {feat.name!r} is invalid"
            return
        m.addConstr(gp.quicksum(bits) == 1, name=f"onehot_{feat.name}")


def _add_cat_domain(m, bits, block):
    if all(_is_const(b) for b in bits):
        assert abs(sum(bits) - 1) < 1e-9, f"frozen one-hot block {block.name!r} is invalid"
        return
    m.addConstr(gp.quicksum(bits) == 1, name=f"cat_{block.name}")


def _orig_level(example, feat):
    """Original bucket/rank index v0_f, recovered from example's own bits
    -- popcount for thermometer (bits[i]=1 for i < v0), argmax for onehot."""
    seg = np.asarray(example[feat.start:feat.start + feat.width], dtype=np.float64)
    if feat.encoding == "thermometer":
        return int(round(float(seg.sum())))
    return int(np.argmax(seg))


def _orig_cat_index(example, block):
    seg = np.asarray(example[block.start:block.start + block.length], dtype=np.float64)
    return int(np.argmax(seg))


def _numeric_l1_expr(bits, feat, orig_level):
    """Unweighted ordinal distance |v - v0_f| as a linear expression in the
    thermometer bits, exact by monotonicity (no abs-value linearization, no
    auxiliary variables) -- t[i] = 1 iff level > i (0-based bit index), so:
        |v - v0| = sum_{i >= v0} t[i] + sum_{i < v0} (1 - t[i])
    (equivalent to the task's 1-based "i > v0_f" / "i <= v0_f" split, just
    restated 0-based to match this repo's own bit convention -- see
    lgn_circuit.numeric_domain_constraint)."""
    width = feat.width
    return (gp.quicksum(bits[i] for i in range(orig_level, width))
            + gp.quicksum(1 - bits[i] for i in range(orig_level)))


# ---------------------------------------------------------------------------
# Adaptive tie-break: NOT a single scalar delta -- see module docstring.
# Mirrors lgn_circuit.flip_constraint exactly (argmax's lower-index-wins
# rule): a rival with a HIGHER class index must strictly exceed pred's
# score (delta=1, since scores are integer popcounts, s_c > s_y is exactly
# s_c >= s_y + 1); a rival with a LOWER class index only needs to match it
# (delta=0 -- a tie resolves TO the lower index, which is a real flip).
# ---------------------------------------------------------------------------

def _tie_delta(pred_class, other_class):
    return 1 if other_class > pred_class else 0


# ---------------------------------------------------------------------------
# Instrumentation
# ---------------------------------------------------------------------------

_STATUS_NAMES = {}


def _status_name(code):
    if not _STATUS_NAMES and _HAS_GUROBI:
        for name in dir(GRB.Status):
            if name.isupper():
                _STATUS_NAMES[getattr(GRB.Status, name)] = name
    return _STATUS_NAMES.get(code, str(code))


def _model_size(m):
    m.update()
    return {
        "n_binary_vars": int(m.NumBinVars),
        "n_continuous_vars": int(m.NumVars - m.NumIntVars),
        "n_constraints": int(m.NumConstrs),
        "n_nonzeros": int(m.NumNZs),
    }


def _root_relaxation(m):
    """Solves the LP relaxation (all integrality dropped) as a SEPARATE
    gp.Model.relax() solve, purely for instrumentation -- not a technique
    applied to the real MILP solve itself (that still sees the full
    integer model), so this does not count as "presolving the circuit"."""
    relaxed = m.relax()
    relaxed.Params.OutputFlag = 0
    relaxed.optimize()
    if relaxed.Status == GRB.OPTIMAL:
        return float(relaxed.ObjVal), int(relaxed.IterCount)
    return None, int(relaxed.IterCount)


# ---------------------------------------------------------------------------
# The model builder -- ONE builder for both the unreduced model (this
# module's own baseline, ablation rung 1) and the ClearLGN-reduced one
# (robustness/clearlgn/). Called with reduction=None and budget=None it
# emits exactly the model MilpSearch has always emitted: same rows, same
# order, same names. tests/test_milp_lgn.py, tests/test_milp_parity.py and
# tests/test_milp_highs_parity.py pin that; tests/test_clearlgn_equivalence.py
# pins that the reduced model has the same optimal value.
# ---------------------------------------------------------------------------

class BuiltModel:
    """What build_milp_model produced, for the caller to read solutions and
    instrumentation out of."""

    __slots__ = ("input_values", "gate_vars", "node_value", "class_scores",
                 "u", "eps", "distance_expr", "other_classes")

    def __init__(self, input_values, gate_vars, node_value, class_scores,
                 u, eps, distance_expr, other_classes):
        self.input_values = input_values
        self.gate_vars = gate_vars
        self.node_value = node_value
        self.class_scores = class_scores
        self.u = u
        self.eps = eps
        self.distance_expr = distance_expr
        self.other_classes = other_classes

    def input_bits(self):
        """The solved input assignment as a 0/1 array. Frozen bits are plain
        floats and are read back directly rather than off a variable."""
        return np.array([
            (1.0 if float(v) > 0.5 else 0.0) if isinstance(v, (int, float))
            else (1.0 if v.X > 0.5 else 0.0)
            for v in self.input_values
        ])


def build_milp_model(m, gatenet, in_dim, example, pred_class, n_classes,
                     numeric_specs, cat_specs, weights,
                     objective="l1", cat_switch_cost=CATEGORICAL_SWITCH_COST,
                     reduction=None, budget=None, bulk=True, target_class=None):
    """
    Emits the formulation of the paper's Section 3 into the Gurobi model `m`.

    `target_class` (optional) asks for the closest x classified as that class,
    instead of the closest x classified as anything but `pred_class`. It is a
    conjunction -- the target beats every other class under the tie rule --
    so it needs no indicator binaries and no big-M.

    `reduction` (a clearlgn.reduce.Reduction) and `budget` (a float, the
    beta of the paper's M(beta)) are the ONLY two ways ClearLGN influences
    the model. Both default to "absent", which is the unreduced baseline.

      reduction -> input bits frozen by Lemma 5 are passed to the rows as
                   plain floats instead of binary variables (so they are
                   genuinely gone, not merely bounded), and gates certified
                   constant or degenerate by Theorem 8 are folded away
                   (see _build_gate_circuit).
      budget    -> one extra row, d(x^0, x) <= budget. This is the budget
                   constraint of Definition 4, and it is what makes
                   Theorem 8(a)'s dichotomy -- infeasible iff r* > beta --
                   the thing the solver's verdict reports.

    `bulk` selects how the ~4G circuit rows reach Gurobi: True assembles them
    as a sparse matrix and sends them in one addMConstr (~15x faster, see the
    note above _ROW_TEMPLATES); False emits them one at a time through
    _build_gate_circuit. Both produce the SAME model -- same rows, same
    optimum -- and tests/test_clearlgn_equivalence.py checks that against the
    row-by-row reference, which is kept precisely so the fast path has
    something independent to be checked against.
    """
    frozen = reduction.frozen_bits if reduction is not None else {}

    n_free = in_dim - len(frozen)
    free_vars = list(m.addVars(n_free, vtype=GRB.BINARY, name="x").values())
    bit_col = np.full(in_dim, -1, dtype=np.int64)
    bit_const = np.zeros(in_dim, dtype=np.float64)
    input_values, k = [], 0
    for i in range(in_dim):
        if i in frozen:
            input_values.append(float(frozen[i]))
            bit_const[i] = float(frozen[i])
        else:
            bit_col[i] = k
            input_values.append(free_vars[k])
            k += 1
    for feat in numeric_specs:
        _add_numeric_domain(m, input_values[feat.start:feat.start + feat.width], feat)
    for block in cat_specs:
        _add_cat_domain(m, input_values[block.start:block.start + block.length], block)

    node_value = None
    if bulk:
        coef, col, off, gate_col = _affine_forms(
            gatenet, reduction, n_free, bit_col, bit_const)
        n_surviving = int((gate_col >= 0).sum())
        gate_vars = list(m.addVars(n_surviving, lb=0.0, ub=1.0,
                                   vtype=GRB.CONTINUOUS, name="z").values())
        columns = free_vars + gate_vars
        m.update()
        _add_gate_constraints_bulk(m, gatenet, columns, coef, col, off, gate_col)
        class_scores = []
        for group in gatenet.output_groups():
            nodes = np.asarray(group, dtype=np.int64)
            c, j, o = coef[nodes], col[nodes], off[nodes]
            nz = c != 0.0
            expr = gp.LinExpr(c[nz].tolist(), [columns[int(t)] for t in j[nz]])
            expr.addConstant(float(o.sum()))
            class_scores.append(expr)
        per_class = gatenet.class_size
    else:
        node_value = {i: input_values[i] for i in range(in_dim)}
        class_chunks, gate_vars = _build_gate_circuit(m, gatenet, node_value, reduction)
        per_class = len(class_chunks[0])
        class_scores = [gp.quicksum(chunk) for chunk in class_chunks]

    other_classes = [c for c in range(n_classes) if c != pred_class]
    u = None
    if target_class is not None:
        if target_class == pred_class:
            raise ValueError("target_class equals pred_class")
        # t is the arg max iff s_t >= s_c + [t > c] for every c != t: ties go
        # to the smaller index, so t must beat a smaller-index class strictly.
        for c in range(n_classes):
            if c != target_class:
                m.addConstr(class_scores[target_class]
                            >= class_scores[c] + _tie_delta(c, target_class),
                            name=f"target_{c}")
        other_classes = [target_class]
    elif n_classes == 2:
        rival = other_classes[0]
        delta = _tie_delta(pred_class, rival)
        m.addConstr(class_scores[rival] >= class_scores[pred_class] + delta, name="flip")
    else:
        # Big-M must cover the worst case s_c - s_pred can legitimately
        # be (-per_class, when s_c=0 and s_pred=per_class) PLUS the
        # largest possible delta_c (1), so M = per_class + 1 (not just
        # per_class -- that would be exactly 1 short in the delta_c=1
        # case and could wrongly force an inactive constraint active).
        M = per_class + 1
        u = m.addVars(other_classes, vtype=GRB.BINARY, name="u")
        m.addConstr(gp.quicksum(u[c] for c in other_classes) == 1, name="u_sum")
        for c in other_classes:
            delta_c = _tie_delta(pred_class, c)
            m.addConstr(
                class_scores[c] >= class_scores[pred_class] + delta_c - M * (1 - u[c]),
                name=f"flip_{c}",
            )

    numeric_terms = []
    for feat in numeric_specs:
        w = weights[feat.name]
        if w <= 1e-12:
            continue
        bits = input_values[feat.start:feat.start + feat.width]
        orig_level = _orig_level(example, feat)
        numeric_terms.append(w * _numeric_l1_expr(bits, feat, orig_level))
    cat_terms = []
    for block in cat_specs:
        bits = input_values[block.start:block.start + block.length]
        c0 = _orig_cat_index(example, block)
        cat_terms.append(cat_switch_cost * (1 - bits[c0]))

    eps = None
    if objective == "l1":
        distance_expr = gp.quicksum(numeric_terms) + gp.quicksum(cat_terms)
        m.setObjective(distance_expr, GRB.MINIMIZE)
    else:
        eps = m.addVar(lb=0.0, name="eps")
        for t in numeric_terms + cat_terms:
            m.addConstr(eps >= t, name="linf_bound")
        distance_expr = eps
        m.setObjective(eps, GRB.MINIMIZE)

    if budget is not None:
        # The budget row of Definition 4. Under Linf, "eps <= budget" is
        # equivalent to bounding every per-feature term, because eps is
        # already constrained above each of them.
        m.addConstr(distance_expr <= budget, name="budget")

    return BuiltModel(input_values, gate_vars, node_value, class_scores,
                      u, eps, distance_expr, other_classes)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

class MilpSearch:
    """
    Builds and solves ONE MILP per attacked point (fresh gp.Model, no reuse
    -- see module docstring), certifying r* -- the exact minimal adversarial
    distance -- to proven optimality, or proving robustness via global
    infeasibility of "some valid x' with f(x') != y" (no saturation-budget
    query needed, unlike the Z3 side's bisection: MILP feasibility over the
    UNCONSTRAINED distance is itself the full-perturbation-space check).

    objective: "l1" (default -- sum of numeric + categorical costs) or
    "linf" (max via one epsilon variable, eps >= every per-feature cost).
    cat_switch_cost: CATEGORICAL_SWITCH_COST by default, a configurable
    parameter (not hardcoded) per the task spec.
    Requires a THERMOMETER-encoded checkpoint, same rationale as the Z3
    side's L_inf/L_1 (Hamming distance == bucket distance only holds for
    thermometer).
    """

    def __init__(self, model, in_dim, example_bits, pred_class, n_classes,
                 numeric_specs, cat_specs, weights,
                 objective="l1", cat_switch_cost=CATEGORICAL_SWITCH_COST,
                 time_limit=None, seed=0,
                 gatenet=None, reduction=None, budget=None, target_class=None):
        require_gurobi()
        for feat in numeric_specs:
            if feat.encoding != "thermometer":
                raise ValueError(
                    f"MilpSearch requires a THERMOMETER-encoded checkpoint -- "
                    f"got numeric_specs[{feat.name!r}].encoding={feat.encoding!r}"
                )
        if objective not in ("l1", "linf"):
            raise ValueError(f"objective must be 'l1' or 'linf', got {objective!r}")

        self.model = model
        self.in_dim = in_dim
        self.example = np.asarray(example_bits, dtype=np.float64)
        self.pred_class = pred_class
        self.n_classes = n_classes
        self.numeric_specs = numeric_specs
        self.cat_specs = cat_specs
        self.weights = weights
        self.objective = objective
        self.cat_switch_cost = cat_switch_cost
        self.time_limit = time_limit
        self.seed = seed
        # ClearLGN hooks. Both absent -> the unreduced baseline this class has
        # always solved (ablation rung 1). `gatenet` is extracted from `model`
        # on demand; callers that already have one (the ClearLGN loop, which
        # reuses it across iterations) pass it in to avoid re-walking the
        # torch module every solve.
        self.gatenet = gatenet if gatenet is not None else GateNet.from_torch(model)
        self.reduction = reduction
        self.budget = budget
        self.target_class = target_class

        self.flip_to_class = None
        self.search_time_s = None
        self.instrumentation = None
        self._gurobi_model = None
        self._gate_vars = None
        self._input_vars = None

    def search(self):
        t0 = time.perf_counter()

        gm = gp.Model("lgn_milp")
        gm.Params.OutputFlag = 0
        gm.Params.Threads = 1
        gm.Params.Seed = self.seed
        gm.Params.IntFeasTol = 1e-9
        gm.Params.FeasibilityTol = 1e-9
        if self.time_limit is not None:
            gm.Params.TimeLimit = self.time_limit

        built = build_milp_model(
            gm, self.gatenet, self.in_dim, self.example, self.pred_class,
            self.n_classes, self.numeric_specs, self.cat_specs, self.weights,
            objective=self.objective, cat_switch_cost=self.cat_switch_cost,
            reduction=self.reduction, budget=self.budget,
            target_class=self.target_class,
        )
        input_vars, gate_vars, u = built.input_values, built.gate_vars, built.u

        build_time_s = time.perf_counter() - t0
        size = _model_size(gm)

        # Gurobi's size-limited free/"Restricted" license (the default for
        # a bare `pip install gurobipy` with no license file, see the
        # "Restricted license" banner printed at first use) refuses to
        # optimize ANY model -- including the root relaxation solved for
        # instrumentation -- past a fixed variable/constraint count,
        # regardless of how easy or hard the actual problem is. This is a
        # licensing ceiling, not an algorithmic one: treated the same way
        # as an inconclusive Gurobi status (robust=None, see below) rather
        # than crashing the caller, so a scale ladder can record "MILP
        # stopped here because of the license, not because it got hard"
        # and let the license-free Z3 side keep climbing past it.
        try:
            root_bound, root_iters = _root_relaxation(gm)
            t_solve0 = time.perf_counter()
            gm.optimize()
            solve_time_s = time.perf_counter() - t_solve0
            status = int(gm.Status)
        except gp.GurobiError as e:
            self.instrumentation = {
                "status": "LICENSE_LIMIT", "error": str(e),
                "build_time_s": build_time_s, "solve_time_s": None,
                "root_relaxation_bound": None, "root_gap": None,
                "root_simplex_iterations": None, "node_count": None,
                "simplex_iterations": None, "mip_gap": None,
                **size,
            }
            self._gurobi_model = gm
            self._gate_vars = gate_vars
            self._input_vars = input_vars
            self._built = built
            self.search_time_s = time.perf_counter() - t0
            return {"robust": None, "distance": None, "lower": None}

        instrumentation = {
            "status": _status_name(status),
            "build_time_s": build_time_s,
            "solve_time_s": solve_time_s,
            "root_relaxation_bound": root_bound,
            "root_gap": (
                None if root_bound is None or status not in (GRB.OPTIMAL,)
                else (abs(gm.ObjVal - root_bound) / max(abs(gm.ObjVal), 1e-12))
            ),
            "root_simplex_iterations": root_iters,
            "node_count": int(gm.NodeCount),
            "simplex_iterations": int(gm.IterCount),
            "mip_gap": float(gm.MIPGap) if status == GRB.OPTIMAL else None,
            **size,
        }
        self.instrumentation = instrumentation
        self._gurobi_model = gm
        self._gate_vars = gate_vars
        self._input_vars = input_vars
        self._built = built
        self.search_time_s = time.perf_counter() - t0

        if status == GRB.INFEASIBLE:
            return {"robust": True, "distance": None, "lower": None}

        if status != GRB.OPTIMAL:
            # Inconclusive (e.g. TIME_LIMIT before either an optimal proof
            # or infeasibility was reached) -- deliberately NOT raised here:
            # this method is the raw per-point solve, instrumentation and
            # all. Verdict-POLICY enforcement (see __init__.py's docstring:
            # every per-sample result must be 'flipped' or 'robust', never
            # inconclusive) belongs to the caller -- attack_distance_milp
            # raises on this below, but scripts/milp_scale_ladder.py calls
            # MilpSearch.search() directly so it can inspect a timed-out
            # point's instrumentation (bound, gap, node count so far)
            # instead of losing it to an exception.
            return {"robust": None, "distance": None, "lower": None}

        xp = built.input_bits()
        if self.target_class is not None:
            self.flip_to_class = self.target_class
        elif self.n_classes == 2:
            self.flip_to_class = built.other_classes[0]
        else:
            self.flip_to_class = next(c for c in built.other_classes if u[c].X > 0.5)

        validate_adversarial_example_lgn(
            xp, self.pred_class, self.model, self.in_dim,
            self.numeric_specs, self.cat_specs, orig_example=self.example,
        )

        return {"robust": False, "distance": float(gm.ObjVal), "lower": float(gm.ObjVal), "_xp": xp}

    def gate_values(self):
        """z_g for every gate in the just-solved model, in creation order --
        exposed for the "all z_g within 1e-9 of 0/1" validation. Only valid
        after a search() call that returned robust=False."""
        return np.array([v.X for v in self._gate_vars])


def attack_distance_milp(model, in_dim, example_bits, pred_class, n_classes,
                          numeric_specs, cat_specs, weights,
                          objective="l1", cat_switch_cost=CATEGORICAL_SWITCH_COST,
                          time_limit=None, seed=0):
    """Certifies a single point -- MILP counterpart to
    variant_c.attack_distance_mixed_lgn / variant_d.attack_distance_sum_lgn.
    Returns the same core keys those return (robust/distance/lower/
    flip_to_class/n_examples/n_queries/search_time_s/changed_features), so a
    caller can swap backends without touching its result-handling code."""
    search = MilpSearch(
        model, in_dim, example_bits, pred_class, n_classes,
        numeric_specs, cat_specs, weights,
        objective=objective, cat_switch_cost=cat_switch_cost,
        time_limit=time_limit, seed=seed,
    )
    verdict = search.search()
    if verdict["robust"] is None:
        raise RuntimeError(
            f"MILP solve for this point did not reach a conclusive verdict "
            f"(Gurobi status={search.instrumentation['status']}, "
            f"time_limit={time_limit}) -- per this package's verdict policy "
            f"(see robustness/__init__.py), every result must be either "
            f"'flipped' or 'robust', never inconclusive; raise time_limit if "
            f"the model/machine is legitimately this slow."
        )
    xp = verdict.pop("_xp", None)
    changed_features = (
        None if verdict["robust"]
        else changed_feature_names_lgn(search.example, xp, numeric_specs, cat_specs)
    )
    return {
        **verdict,
        "flip_to_class": search.flip_to_class,
        "n_examples": 0 if verdict["robust"] else 1,
        "n_queries": 1,
        "search_time_s": search.search_time_s,
        "changed_features": changed_features,
        "instrumentation": search.instrumentation,
    }


def _summarize_milp(per_sample, y_test, correct_idx, skipped_incorrect, objective):
    distances = np.array([r["distance"] for r in per_sample if not r["robust"]])
    search_times = np.array([r["search_time_s"] for r in per_sample])
    n_robust = sum(1 for r in per_sample if r["robust"])
    key = "rob_l1" if objective == "l1" else "rob_linf"
    return {
        "n_samples": len(per_sample),
        "n_correct": int(len(correct_idx)),
        "n_total": int(len(y_test)),
        f"{key}_mean": float(distances.mean()) if len(distances) else None,
        f"{key}_std": float(distances.std()) if len(distances) else None,
        "n_robust": n_robust,
        "n_flipped": len(per_sample) - n_robust,
        "robust_fraction": (n_robust / len(per_sample)) if per_sample else None,
        "search_time_mean_s": float(search_times.mean()) if len(search_times) else None,
        "skipped_incorrect": skipped_incorrect,
        "per_sample": per_sample,
    }


def compute_rob_milp_lgn(dataset, model, meta, X_test_bits, y_test, n_classes=2,
                          n_samples=50, seed=0, sample_indices=None,
                          objective="l1", cat_switch_cost=CATEGORICAL_SWITCH_COST,
                          time_limit=None, encoding_size=10):
    """
    Test-set driver, MILP counterpart to variant_c.compute_rob_mixed_lgn /
    variant_d.compute_rob_l1_lgn -- same calling convention (dataset, an
    already-loaded model+meta from models.lgn.load_lgn_checkpoint, and the
    reconstructed test arrays), so it's a drop-in swap in
    scripts/run_robustness_lgn.py alongside the existing compute_rob_*_lgn
    functions.
    """
    from lgnrob.verify.lgn_circuit import lgn_layout, compute_feature_weights_lgn

    numeric_encoding = meta["numeric_encoding"]
    if numeric_encoding != "thermometer":
        raise ValueError(
            f"MILP L1/L_inf requires a THERMOMETER-encoded checkpoint -- "
            f"got numeric_encoding={numeric_encoding!r} in checkpoint meta."
        )
    in_dim = meta["in_dim"]
    numeric_specs, cat_specs = lgn_layout(
        dataset, numeric_encoding=numeric_encoding, seed=seed, encoding_size=encoding_size,
    )
    weights = compute_feature_weights_lgn(numeric_specs)

    X_test_bits = np.asarray(X_test_bits, dtype=np.float64)
    with torch.no_grad():
        X_t = torch.tensor(X_test_bits, dtype=torch.float32).round()
        preds = model(X_t).argmax(-1).numpy()
    correct_idx = np.where(preds == y_test)[0]
    chosen, skipped_incorrect = select_sample_indices(correct_idx, n_samples, seed, sample_indices)

    per_sample = []
    for i in chosen:
        pred_i = int(preds[i])
        res = attack_distance_milp(
            model, in_dim, X_test_bits[i], pred_i, n_classes,
            numeric_specs, cat_specs, weights,
            objective=objective, cat_switch_cost=cat_switch_cost,
            time_limit=time_limit, seed=seed,
        )
        res["test_index"] = int(i)
        per_sample.append(res)

    return _summarize_milp(per_sample, y_test, correct_idx, skipped_incorrect, objective)
