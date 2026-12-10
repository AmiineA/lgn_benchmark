"""
The 16 two-input Boolean operators as TRUTH TABLES, plus the gate-reduction
classification of the paper's Theorem 8 (thm:fix).

Single source of truth for "what does difflogic op id `o` compute", shared by
robustness/gatenet.py (the numpy forward pass) and
robustness/clearlgn/reduce.py (gate fixing and contraction). The existing
z3 encoding (robustness/lgn_circuit._gate_expr) and Gurobi linearization
(robustness/milp_lgn._EQ_OPS/_PRIM_OPS) remain the authorities for their own
backends; tests/test_clearlgn_truth_table.py pins THIS table against
_gate_expr for all 16 x 4 entries, so the three can never drift.

The mapping is the identity on the truth table read MSB-first, which is
exactly difflogic's own bin_op ordering:

    op_id(a, b) = (op_id >> (3 - 2a - b)) & 1

  id  op(0,0) op(0,1) op(1,0) op(1,1)   name
   0     0       0       0       0      FALSE
   1     0       0       0       1      A AND B
   2     0       0       1       0      A AND NOT B
   3     0       0       1       1      A
   4     0       1       0       0      NOT A AND B
   5     0       1       0       1      B
   6     0       1       1       0      XOR
   7     0       1       1       1      OR
   8     1       0       0       0      NOR
   9     1       0       0       1      XNOR
  10     1       0       1       0      NOT B
  11     1       0       1       1      A OR NOT B
  12     1       1       0       0      NOT A
  13     1       1       0       1      NOT A OR B
  14     1       1       1       0      NAND
  15     1       1       1       1      TRUE

Gate reduction is deliberately implemented ONCE, as a scan over this table
(classify_gate below) -- never as 16 hand-written special cases. Theorem 8's
familiar corollaries ("an AND with one input certified 1 is a wire", "an AND
with one input certified 0 is the constant 0") fall out of the scan without
being enumerated.
"""

import numpy as np

# op_id -> (op(0,0), op(0,1), op(1,0), op(1,1)), index = 2*a + b.
OP_TABLE = tuple(
    tuple((op_id >> (3 - 2 * a - b)) & 1 for a in (0, 1) for b in (0, 1))
    for op_id in range(16)
)

OP_NAMES = (
    "FALSE", "AND", "A_AND_NOT_B", "A", "NOT_A_AND_B", "B", "XOR", "OR",
    "NOR", "XNOR", "NOT_B", "A_OR_NOT_B", "NOT_A", "NOT_A_OR_B", "NAND", "TRUE",
)

# All four corners of {0,1}^2, in the OP_TABLE index order (2*a + b).
ALL_PAIRS = ((0, 0), (0, 1), (1, 0), (1, 1))


def apply_op(op_id, a, b):
    """op_id applied to two bits. Scalar path (tests, tiny circuits)."""
    return OP_TABLE[op_id][2 * a + b]


def apply_op_vec(op_ids, a, b):
    """Vectorized apply_op over numpy arrays of bits -- the whole point of
    the shift formulation. `op_ids` broadcasts against `a`/`b` (e.g. op_ids
    of shape (W,) against a, b of shape (N, W) for a batch of N inputs)."""
    return np.right_shift(op_ids, 3 - 2 * a.astype(np.int64) - b.astype(np.int64)) & 1


# ---------------------------------------------------------------------------
# Theorem 8 (thm:fix): gate reduction from the surviving pair set P_g.
# ---------------------------------------------------------------------------

# Verdict kinds returned by classify_gate.
CONST = "const"        # payload: the constant value c
WIRE_A = "wire_a"      # z_g == z_a
INV_A = "inv_a"        # z_g == 1 - z_a
WIRE_B = "wire_b"      # z_g == z_b
INV_B = "inv_b"        # z_g == 1 - z_b
SURVIVES = "survives"  # payload: None


def classify_gate(op_id, pairs):
    """
    Theorem 8 applied to a gate with operator `op_id` and surviving pair set
    `pairs` (an iterable of (alpha, alpha') corners not certified infeasible).

    Returns (kind, payload):
      (CONST, c)        -- op_g(P_g) = {c}: the gate is a constant, deletable,
                           its value folded into the downstream score constant
                           (Theorem 8(a)).
      (WIRE_A, None)    -- op_g(alpha, alpha') == alpha on all of P_g: the gate
                           is a wire to a, contractible (Theorem 8(b)).
      (INV_A, None)     -- ... == 1 - alpha: an inverter of a.
      (WIRE_B, None) / (INV_B, None) -- the same two tests against b.
      (SURVIVES, None)  -- none of the above; the gate is emitted unchanged.

    The checks are applied in the order of Theorem 8's own statement:
    constant FIRST, then a, then b. Order matters -- when a predecessor is
    certified constant, both the constant and the wire test can fire, and the
    constant is strictly stronger (it removes a variable rather than aliasing
    one).

    An empty `pairs` would mean the gate's predecessors jointly attain no
    value at all, i.e. R^0(beta) is empty; that cannot happen, since x^0
    itself is always in R^0(beta) for every beta >= 0. It is an assertion,
    not a branch.
    """
    pairs = tuple(pairs)
    assert pairs, (
        "empty surviving pair set: R^0(beta) always contains x^0, so every "
        "gate attains at least the corner its predecessors take at x^0 -- an "
        "empty P_g means the certified domains are unsound"
    )
    table = OP_TABLE[op_id]
    values = {table[2 * a + b] for a, b in pairs}
    if len(values) == 1:
        return CONST, next(iter(values))
    if all(table[2 * a + b] == a for a, b in pairs):
        return WIRE_A, None
    if all(table[2 * a + b] == 1 - a for a, b in pairs):
        return INV_A, None
    if all(table[2 * a + b] == b for a, b in pairs):
        return WIRE_B, None
    if all(table[2 * a + b] == 1 - b for a, b in pairs):
        return INV_B, None
    return SURVIVES, None


def image(op_id, pairs):
    """op_g(P_g) -- the set of values the gate can take on the surviving
    pairs. This is exactly the certified domain of the gate's output, and is
    what Proposition 12 (prop:arity) says is the best possible: no
    information about three or more gates in the previous layer can shrink
    it further, because the gate is a function of the pair alone."""
    table = OP_TABLE[op_id]
    return frozenset(table[2 * a + b] for a, b in pairs)


# ---------------------------------------------------------------------------
# Bitmask tables: Theorem 8 as a single array lookup.
#
# classify_gate above is the readable statement of Theorem 8, but it costs
# ~2 us per gate in frozensets, sorted() and all()-over-generators -- and the
# theorem is four table lookups. So the same function is PRECOMPUTED here
# over every possible input, giving a 16 x 16 array indexed by
# (op_id, pair mask), which the vectorized reducer gathers from.
#
# Encodings:
#   domain mask  : bit v set iff value v is still possible.
#                  {0} -> 0b01, {1} -> 0b10, {0,1} -> 0b11
#   pair mask    : bit (2a + b) set iff corner (alpha, alpha') = (a, b)
#                  survives. The full square is 0b1111.
#
# The tables are built BY CALLING classify_gate and image, so the fast path
# and the readable path cannot drift apart: a change to Theorem 8's statement
# regenerates both.
# ---------------------------------------------------------------------------

SURVIVE_CODE = 0
CONST0_CODE = 1
CONST1_CODE = 2
WIRE_A_CODE = 3
INV_A_CODE = 4
WIRE_B_CODE = 5
INV_B_CODE = 6

_KIND_TO_CODE = {
    WIRE_A: WIRE_A_CODE, INV_A: INV_A_CODE,
    WIRE_B: WIRE_B_CODE, INV_B: INV_B_CODE,
    SURVIVES: SURVIVE_CODE,
}


def _pairs_of_mask(pm):
    return tuple((a, b) for a in (0, 1) for b in (0, 1) if (pm >> (2 * a + b)) & 1)


def _build_tables():
    classify = np.zeros((16, 16), dtype=np.int8)
    domain = np.zeros((16, 16), dtype=np.int8)
    for op_id in range(16):
        for pm in range(16):
            pairs = _pairs_of_mask(pm)
            if not pairs:
                classify[op_id, pm] = -1        # empty: never valid, see below
                domain[op_id, pm] = 0
                continue
            kind, payload = classify_gate(op_id, pairs)
            classify[op_id, pm] = (
                (CONST0_CODE if payload == 0 else CONST1_CODE) if kind == CONST
                else _KIND_TO_CODE[kind]
            )
            dom = image(op_id, pairs)
            domain[op_id, pm] = sum(1 << v for v in dom)
    return classify, domain


CLASSIFY_TABLE, IMAGE_TABLE = _build_tables()

# box(da, db): the pair mask of D_a x D_b, for every (domain, domain) pair.
BOX_TABLE = np.zeros((4, 4), dtype=np.int8)
for _da in range(4):
    for _db in range(4):
        BOX_TABLE[_da, _db] = sum(
            1 << (2 * _a + _b)
            for _a in (0, 1) for _b in (0, 1)
            if ((_da >> _a) & 1) and ((_db >> _b) & 1)
        )

# Corners with alpha XOR alpha' == r, used by the same-root refinement.
DIAGONAL_MASK = np.array([0b1001, 0b0110], dtype=np.int8)   # r = 0, r = 1
