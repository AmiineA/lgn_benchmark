"""
Binary-adder-tree sum + comparator, ported from
../difflogic_verify/utils/sorting_network.py (its adder_tree/binary_gt/
binary_ge/_add_two_binary functions) for robustness/variant_d.py's L_1
("sum of per-feature costs <= budget") constraint.

Why this instead of z3.Sum([z3.If(...), ...]) <= budget or z3.PbLe: that
source repo's own analysis (utils/verification_utils.py,
encode_class_diff_general_pure_sat, replacing an earlier z3.PbLe-based
encoding kept commented out for benchmarking) found Z3's own arithmetic/
pseudo-boolean tactics are opaque to the Tseitin CNF conversion -- PbLe over
many terms expands into an unpredictable, sometimes large auxiliary circuit
internally, whereas a ripple-carry binary adder gives a KNOWN, LINEAR O(n)
auxiliary-variable count with depth-1 (Tseitin-friendly) constraints
throughout (see adder_tree's own docstring for the source repo's measured
~23x aux-variable reduction vs. a sorting-network approach).

Structural simplification versus the source repo's own use (comparing two
DYNAMIC vote totals, both sides variable): every query here compares one
dynamic total (the realized cost, built ONCE per attacked point and reused
across every budget probed in that point's search, see variant_d.py) against
a budget that is always a known PYTHON INTEGER at encoding time (the
bisection loop only ever probes constant candidate budgets) -- so the
comparator's "b" side is always encoded as fixed BoolVal bits (int_to_bits),
never a second dynamic sum.

ctx: every function threads an optional z3 Context through to each fresh
Bool()/BoolVal() -- None uses the global context (the LGN side's own
convention, see lgn_circuit.py), an explicit Context matches a
CachedTreeVerifier's own per-model context (cached_verifier.ctx, see
tree_verifier.py's CachedTreeVerifier.ctx docstring) so these expressions
can mix into the SAME check(*constraints) call as veritas-wrapped
constraints, exactly as robustness/variant_b.py's z3.Bool/z3.AtMost usage
already does.
"""

from z3 import Or, And, Bool, Not, Xor, BoolVal

_adder_counter = [0]


def _new_abool(prefix, ctx):
    uid = _adder_counter[0]
    _adder_counter[0] += 1
    return Bool(f"adr_{prefix}_{uid}", ctx)


def _add_two_binary(a, b, cl, prefix, ctx):
    """
    Ripple-carry adder for two binary numbers (LSB-first Bool lists).
    Returns an LSB-first result list of length max(len(a), len(b)) + 1.

    All constraints are kept at depth-1 (each constraint is var == depth-1
    expr) so Tseitin CNF conversion stays O(1) per clause and does not
    introduce extra auxiliary variables. Per adder cell: 6 fresh aux vars, 6
    depth-1 constraints.
    """
    n = max(len(a), len(b))
    a = list(a) + [BoolVal(False, ctx)] * (n - len(a))
    b = list(b) + [BoolVal(False, ctx)] * (n - len(b))
    result = []
    carry = BoolVal(False, ctx)
    for i in range(n):
        # sum = XOR(a, b, carry) -- split into two depth-1 XORs.
        t = _new_abool(f"{prefix}_t", ctx)   # t = b XOR carry
        s = _new_abool(f"{prefix}_s", ctx)   # s = a XOR t = XOR(a, b, carry)
        cl.append(t == Xor(b[i], carry))
        cl.append(s == Xor(a[i], t))

        # carry_out = MAJ(a, b, carry) -- split into three depth-1 ANDs + one OR.
        ab = _new_abool(f"{prefix}_ab", ctx)
        bc = _new_abool(f"{prefix}_bc", ctx)
        ac = _new_abool(f"{prefix}_ac", ctx)
        c = _new_abool(f"{prefix}_c", ctx)
        cl.append(ab == And(a[i], b[i]))
        cl.append(bc == And(b[i], carry))
        cl.append(ac == And(a[i], carry))
        cl.append(c == Or(ab, bc, ac))

        result.append(s)
        carry = c
    result.append(carry)
    return result


def adder_tree(bits, constraints_list, prefix, ctx=None):
    """
    Compute sum(bits) as a binary number (LSB-first) using a binary adder
    tree -- O(n) auxiliary Bool variables with depth-1 biconditional
    constraints (Tseitin-friendly), vs. an O(n log^2 n) sorting-network
    approach that would be needed if the full sorted order (not just the
    total) were required. Returns a list of Bool vars [lsb, ..., msb].

    Each element of `bits` may be a single Bool (the original difflogic_verify
    use case: summing many single-bit indicators, e.g. class votes) OR
    itself an LSB-first Bool list (robustness/variant_d.py's use: summing
    several features'/blocks' own MULTI-bit tick-cost numbers) -- both are
    normalized to a list-of-numbers below and reduced identically.
    """
    if not bits:
        return [BoolVal(False, ctx)]
    nums = [b if isinstance(b, list) else [b] for b in bits]
    while len(nums) > 1:
        paired = []
        for i in range(0, len(nums) - 1, 2):
            paired.append(_add_two_binary(nums[i], nums[i + 1], constraints_list, prefix, ctx))
        if len(nums) % 2 == 1:
            paired.append(nums[-1])
        nums = paired
    return nums[0]


def binary_gt(a, b, constraints_list, prefix, ctx=None):
    """
    Returns a fresh Bool var that is True iff binary number a > b. a and b
    are LSB-first Bool lists (may have different lengths). Introduces
    2 * max(len(a), len(b)) + 1 auxiliary variables.
    """
    m = max(len(a), len(b))
    a = list(a) + [BoolVal(False, ctx)] * (m - len(a))
    b = list(b) + [BoolVal(False, ctx)] * (m - len(b))

    # eq_above[i] = "a[j] == b[j] for all j > i" (all bits strictly above i).
    eq_above = [None] * m
    eq_above[m - 1] = BoolVal(True, ctx)
    for i in range(m - 2, -1, -1):
        v = _new_abool(f"{prefix}_eq", ctx)
        constraints_list.append(v == And(Not(Xor(a[i + 1], b[i + 1])), eq_above[i + 1]))
        eq_above[i] = v

    # a > b iff some position i has a[i]=1, b[i]=0, and all higher bits equal.
    gt_bits = []
    for i in range(m):
        v = _new_abool(f"{prefix}_gti", ctx)
        constraints_list.append(v == And(a[i], Not(b[i]), eq_above[i]))
        gt_bits.append(v)

    result = _new_abool(f"{prefix}_gt", ctx)
    constraints_list.append(result == Or(gt_bits))
    return result


def binary_ge(a, b, constraints_list, prefix, ctx=None):
    """Returns a fresh Bool var that is True iff binary number a >= b.
    Encoded as NOT (b > a)."""
    b_gt_a = binary_gt(b, a, constraints_list, prefix + "_rev", ctx)
    result = _new_abool(f"{prefix}_ge", ctx)
    constraints_list.append(result == Not(b_gt_a))
    return result


def binary_le(a, b, constraints_list, prefix, ctx=None):
    """Returns a fresh Bool var that is True iff binary number a <= b.
    Encoded as NOT (a > b) -- the direction variant_d.py's budget check
    needs ("realized cost <= budget")."""
    a_gt_b = binary_gt(a, b, constraints_list, prefix + "_rev", ctx)
    result = _new_abool(f"{prefix}_le", ctx)
    constraints_list.append(result == Not(a_gt_b))
    return result


def int_to_bits(value, n_bits, ctx=None):
    """LSB-first list of BoolVal constants encoding the non-negative Python
    int `value` in exactly n_bits bits (value must fit: value < 2**n_bits) --
    the fixed-constant side of a binary_le/binary_gt comparison, see module
    docstring."""
    if value < 0 or value >= (1 << n_bits):
        raise ValueError(f"{value} does not fit in {n_bits} bits")
    return [BoolVal(bool((value >> i) & 1), ctx) for i in range(n_bits)]
