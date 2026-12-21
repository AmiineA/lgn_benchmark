"""
The MILP of an LGN robustness query (Gurobi), the formulation of the paper:
binary input bits, one continuous [0, 1] variable per gate forced
to its exact 0/1 value by the convex-hull rows of AND, OR or XOR, the input
domain (thermometer monotonicity, one-hot blocks), the class flip, and the
weighted L1 (or Linf) distance to the original point as the objective.

ClearLGN (verify/clearlgn/) uses this same builder through two optional
arguments of build_milp_model, `reduction` and `budget`; without them the
model is the unreduced formulation, rung 1 of the ablation ladder.

Ties between class scores go to the lower class index, as torch's argmax:
see _tie_delta.
"""

import numpy as np
import gurobipy as gp
import scipy.sparse as sp
from gurobipy import GRB

from lgnrob.config import CATEGORICAL_SWITCH_COST


# ---------------------------------------------------------------------------
# Gate linearization. 6 of the 16 difflogic operators are a copy, a negation
# or a constant of an input (_EQ_RHS below); the other 10 are AND, OR or XOR
# with some of the inputs and the output complemented (NAND = 1 - AND, ...).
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


# ---------------------------------------------------------------------------
# Row-by-row gate rows: the readable reference. build_milp_model(bulk=False)
# emits the circuit through these, one gate at a time;
# tests/test_clearlgn_equivalence.py checks that the bulk builder below emits
# the same rows, and tests/test_milp_lgn.py checks each operator's rows
# against its truth table.
# ---------------------------------------------------------------------------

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


def _build_gate_circuit(m, gatenet, node_value, reduction=None):
    """
    One continuous z var per gate, constrained by _add_gate_constraints.

    `node_value` is a dict, pre-populated with the input bits' values (a
    Gurobi Var, or a plain float for a bit frozen by ClearLGN) and filled in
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
            layer_idx = layer - 1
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
# Gate rows, emitted in bulk: the circuit contributes ~4G rows, and adding
# them one at a time through addConstr costs ~29 us per gate in gurobipy call
# overhead, more than the solve itself on these models. Measured on 6000
# three-term rows: addConstr 114 ms, addLConstr+LinExpr 28 ms, addMConstr with
# a scipy CSR 7.3 ms. So the rows are assembled as COO triplets in numpy and
# handed over in ONE call.
#
# Affine forms. Every node's value is written  c * x[col] + o  with
# c in {-1, 0, +1}; c = 0 means the node is a constant (a frozen input bit,
# or a gate ClearLGN certified constant) and contributes only to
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


# ---------------------------------------------------------------------------
# Input domain, objective terms and the tie rule
# ---------------------------------------------------------------------------

def _is_const(v):
    """A frozen input bit is passed through as a plain float instead of a
    Gurobi Var (see build_milp_model), so validity rows have to know the
    difference. With no reduction every bit is a Var and every branch below
    that mentions constants is dead code."""
    return isinstance(v, (int, float))


def _add_numeric_domain(m, bits, feat):
    """Thermometer monotonicity t[i+1] <= t[i], or one-hot sum == 1.

    A row all of whose bits were frozen carries no variable. Gurobi rejects
    such a row, and it would be vacuous anyway -- but only if it actually
    HOLDS, so it is asserted rather than skipped silently: a violated one
    would mean freezing fixed a bit to an invalid encoding, which is a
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
    (bit indices 0-based)."""
    width = feat.width
    return (gp.quicksum(bits[i] for i in range(orig_level, width))
            + gp.quicksum(1 - bits[i] for i in range(orig_level)))


# ---------------------------------------------------------------------------
# Adaptive tie-break: NOT a single scalar delta -- see module docstring.
# It follows argmax's rule exactly (the lower index wins a tie): a rival with a HIGHER class index must strictly exceed pred's
# score (delta=1, since scores are integer popcounts, s_c > s_y is exactly
# s_c >= s_y + 1); a rival with a LOWER class index only needs to match it
# (delta=0 -- a tie resolves TO the lower index, which is a real flip).
# ---------------------------------------------------------------------------

def _tie_delta(pred_class, other_class):
    return 1 if other_class > pred_class else 0


# ---------------------------------------------------------------------------
# Model statistics, read by ClearLGN's instrumentation
# ---------------------------------------------------------------------------

def model_size(m):
    m.update()
    return {
        "n_binary_vars": int(m.NumBinVars),
        "n_continuous_vars": int(m.NumVars - m.NumIntVars),
        "n_constraints": int(m.NumConstrs),
        "n_nonzeros": int(m.NumNZs),
    }


def root_relaxation(m, time_limit=None):
    """Solves the LP relaxation (all integrality dropped) as a SEPARATE
    gp.Model.relax() solve, purely for instrumentation -- not a technique
    applied to the real MILP solve itself (that still sees the full
    integer model), so this does not count as "presolving the circuit"."""
    relaxed = m.relax()
    relaxed.Params.OutputFlag = 0
    if time_limit is not None:           # then (None, iterations) if reached
        relaxed.Params.TimeLimit = time_limit
    relaxed.optimize()
    if relaxed.Status == GRB.OPTIMAL:
        return float(relaxed.ObjVal), int(relaxed.IterCount)
    return None, int(relaxed.IterCount)


# ---------------------------------------------------------------------------
# The model builder: one builder for the unreduced model (ablation rung 1)
# and the ClearLGN-reduced one.
# ---------------------------------------------------------------------------

class BuiltModel:
    """What build_milp_model produced, for the caller to read solutions and
    instrumentation out of."""

    __slots__ = ("input_values", "gate_vars", "class_scores",
                 "u", "eps", "distance_expr", "other_classes")

    def __init__(self, input_values, gate_vars, class_scores,
                 u, eps, distance_expr, other_classes):
        self.input_values = input_values
        self.gate_vars = gate_vars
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
    Emits the LGN MILP into the Gurobi model `m`.

    `target_class` (optional) asks for the closest x classified as that class,
    instead of the closest x classified as anything but `pred_class`. It is a
    conjunction -- the target beats every other class under the tie rule --
    so it needs no indicator binaries and no big-M.

    `reduction` (a clearlgn.reduce.Reduction) and `budget` (a float, the
    beta of the reduced model M(beta)) are the ONLY two ways ClearLGN influences
    the model. Both default to "absent", which is the unreduced baseline.

      reduction -> frozen input bits are passed to the rows as
                   plain floats instead of binary variables (so they are
                   genuinely gone, not merely bounded), and gates certified
                   constant or degenerate by gate fixing are folded away
                   (see _affine_forms).
      budget    -> one extra row, d(x^0, x) <= budget. This is the budget
                   constraint, and it is what makes the dichotomy
                   -- infeasible iff r* > beta --
                   the thing the solver's verdict reports.

    `bulk=False` emits the circuit row by row (_build_gate_circuit), the
    readable reference that the bulk builder is tested against.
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
    else:
        node_value = {i: input_values[i] for i in range(in_dim)}
        class_chunks, gate_vars = _build_gate_circuit(m, gatenet, node_value, reduction)
        class_scores = [gp.quicksum(chunk) for chunk in class_chunks]
    per_class = gatenet.class_size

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
        # The budget row. Under Linf, "eps <= budget" is
        # equivalent to bounding every per-feature term, because eps is
        # already constrained above each of them.
        m.addConstr(distance_expr <= budget, name="budget")

    return BuiltModel(input_values, gate_vars, class_scores,
                      u, eps, distance_expr, other_classes)
