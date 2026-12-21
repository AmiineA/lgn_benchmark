"""
The reduction itself: certified domains, surviving pair sets, gate fixing
and contraction.

Gate fixing, in one line: if every corner (z_a, z_b) a gate g can still see
within the budget maps to the same output, g is a constant; if the output
always equals (or negates) one input, g is a wire (or an inverter) and is
contracted onto it. Done on an over-approximation of the reachable corners,
this never changes the optimum when r* <= beta.

One forward sweep over layers. At layer ell, every gate's two predecessors
already carry a certified domain, so forming P_g and classifying the gate is
O(1) per gate (four table lookups), and the number of candidate pairs is
sum_ell |L_{ell+1}| = O(G). No scoring heuristic picks candidates: a gate
has two inputs, so the only pairs worth certifying are the wiring-induced
ones.

How P_g is formed
=================
LAYER 1 -- both predecessors are input bits, so the isolated costs
c_p(alpha) are available in O(1) (clearlgn/freezing.isolated_cost). When the
predecessors' SUPPORTS are disjoint, the two bits can be set independently
(splice the two feature blocks), and the EXACT pair set follows from two
scalar comparisons:

    Linf : Pi_g = D_a x D_b, unconditionally.
    L1   : Pi_g = D_a x D_b, EXCEPT when ell_a <= beta, ell_b <= beta and
           ell_a + ell_b > beta, in which case the double-flip corner
           (1 - z_a(x^0), 1 - z_b(x^0)) is removed.

That L1 exception is not an edge case to be skipped: it is an EXTRA
certified exclusion that the box test cannot see (both bits are individually
free, so the box is the full square), and gate fixing can then turn the gate
into a wire or a constant where it otherwise would have survived. It fires
whenever two cheap-but-not-that-cheap bits from different features feed the
same gate, which on a real layer 1 is common.

When the supports are NOT disjoint -- the two bits belong to the SAME
feature block -- splicing does not apply and the box test is used. Two bits of one
thermometer block have disjoint CONES but are coupled through v_f, so
splicing them independently is invalid. clearlgn/static.supports_disjoint is
the only test used here; cones are never consulted for this purpose.

LAYERS >= 2 -- the box test only, P_g = D_a x D_b from the certified
domains, as scoped. The exact pair test would need bounds on c_p(alpha) for
GATES, which is itself a minimal-distance problem on the subcircuit feeding
p, and is out of scope. Omitting it only RETAINS corners, which weakens the
reduction and can never make it unsound.

Same-root refinement (flagged)
==============================
After contraction, a gate's two distinct predecessor references can resolve
to the SAME representative, possibly through an inversion. Then only the
pairs (v, v XOR parity) are attainable, not the whole square. This is exact
(not an approximation), costs one comparison, and is available purely from
the contraction bookkeeping -- no query of any kind. It is nonetheless
strictly MORE than "the box test", so it is behind its own flag
(`same_root_refinement`, default on) and reported separately. Turning it off
reproduces the literal box test at every layer >= 2. Without it, a
double-inversion chain feeding both inputs of a gate fails to collapse.

Soundness direction, stated once
================================
P_g is defined as the set of corners NOT certified infeasible, so it always
OVER-approximates the true reachable set Pi_g, and gate fixing needs only
P_g superset-of Pi_g. Every branch below therefore errs by KEEPING corners.
Failing to exclude weakens the reduction; it can never make it unsound.
"""

import math
import time
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from lgnrob.verify.gate_truth_table import (
    classify_gate, image, CONST, WIRE_A, INV_A, WIRE_B, INV_B,
)
from lgnrob.verify.clearlgn.freezing import freeze, reachable, is_inf
from lgnrob.verify.clearlgn.parity_uf import ParityUnionFind

BOTH = frozenset((0, 1))


class PairSetOracle:
    """
    Extension point for the stronger certificates this module does NOT
    implement.

    The certification query Q_ell(p = alpha, q = alpha') ("can p and q take
    these values together within the budget?") can be answered at three
    increasing levels of effort, and ANY negative answer is a valid
    certificate:

      1. box test                    -- O(1), implemented (`_box_pairs`)
      2. LP relaxation of S_ell(beta) -- NOT implemented
      3. S_ell(beta) as an integer program -- NOT implemented

    plus the exact pair test at layers >= 2, which needs lower bounds on
    c_p(alpha) for gates -- also NOT implemented.

    To add one: implement `exclude(gatenet, layer, gate_index, a, b, pairs,
    ctx)` returning a possibly-smaller subset of `pairs`, and pass an
    instance as `Reducer(..., oracles=[...])`. Reduction.certificates_by_source
    already carries a per-source tally so an added oracle's contribution is
    attributable in the ablation. A returned superset, or any corner the
    oracle cannot rule out, is safe by the soundness direction above; the
    reducer asserts the result is a subset of what it was given.
    """

    name = "abstract"

    def exclude(self, ctx, layer, gate_index, node_a, node_b, pairs):
        raise NotImplementedError


@dataclass
class Reduction:
    """The per-instance result handed to the model builder."""
    beta: object
    norm: str
    frozen_bits: dict                 # input bit -> fixed value (input freezing)
    uf: ParityUnionFind

    # `gate_verdict` (node -> verdict tuple) and `domains` (node -> frozenset)
    # are exposed as PROPERTIES built on demand from the arrays below, not as
    # eagerly-materialized dicts. Nothing on the fast path reads either one --
    # the bulk model builder consumes `kind`/`alias_root`/`alias_parity`
    # directly -- so building them every call spent ~20% of the reduction on
    # output nobody asked for. They stay available, and identical, for the
    # row-by-row builder, the tests and any inspection.
    domain_mask: np.ndarray = None    # node -> 2-bit mask, 0 = absent
    dead_nodes: frozenset = frozenset()   # network-level, budget-independent

    # The same verdicts as flat numpy arrays over GATE INDEX, so a consumer
    # never has to walk the dict gate by gate in Python. This is what lets
    # lgn_milp build the whole reduced constraint matrix with vectorized
    # gathers instead of a per-gate loop -- and it is only possible because
    # `alias_root` is a fully RESOLVED root (never itself an alias), so the
    # gather has no sequential dependency to unroll.
    #   kind: 0 = survives, 1 = constant, 2 = alias, 3 = dead
    kind: np.ndarray = None
    const_val: np.ndarray = None      # valid where kind == 1
    alias_root: np.ndarray = None     # NODE id, valid where kind == 2
    alias_parity: np.ndarray = None   # valid where kind == 2

    n_const_gates: int = 0
    n_contracted_gates: int = 0
    n_dead_gates: int = 0
    per_layer: tuple = ()             # per layer: dict of counts
    n_l1_pair_exclusions: int = 0     # L1 double-flip removals
    n_same_root_refinements: int = 0
    certificates_by_source: dict = field(default_factory=dict)
    reduce_time_s: float = 0.0

    # Contraction-chain census. Depth d means a gate stands for something d
    # contraction hops away; `inverting` counts chains whose accumulated
    # parity is odd. Recorded because a polarity bug is invisible on chains
    # of depth 1 -- a test that only ever built those would pass while
    # proving nothing about the XOR accumulation.
    #
    # n_chained_inversions is the one that matters for that: it counts
    # contractions onto an ALREADY-INVERTED source, which is precisely where
    # the XOR has work to do. It is strictly narrower than
    # n_deep_inverting_chains, and the difference is not cosmetic -- a depth-2
    # chain that inverts on its LAST hop only has odd final parity while
    # exercising no accumulation whatsoever.
    chain_depth_histogram: dict = field(default_factory=dict)   # depth -> count
    n_inverting_chains: int = 0
    n_deep_inverting_chains: int = 0    # depth >= 2 AND odd final parity
    n_chained_inversions: int = 0       # contracted onto an inverted source

    @property
    def max_chain_depth(self):
        return max(self.chain_depth_histogram, default=0)

    @property
    def domains(self):
        """node -> frozenset certified domain. Built on first access."""
        cached = getattr(self, "_domains_cache", None)
        if cached is None:
            cached = {i: _MASK_TO_SET[int(v)]
                      for i, v in enumerate(self.domain_mask) if v}
            object.__setattr__(self, "_domains_cache", cached)
        return cached

    @property
    def gate_verdict(self):
        """gate NODE -> ("const", v) | ("alias", root, parity). Built on first
        access from the flat arrays."""
        cached = getattr(self, "_verdict_cache", None)
        if cached is None:
            n_inputs = len(self.domain_mask) - len(self.kind)
            cached = {}
            for g in np.flatnonzero(self.kind == 1):
                cached[int(n_inputs + g)] = ("const", int(self.const_val[g]))
            for g in np.flatnonzero(self.kind == 2):
                cached[int(n_inputs + g)] = (
                    "alias", int(self.alias_root[g]), int(self.alias_parity[g]))
            object.__setattr__(self, "_verdict_cache", cached)
        return cached

    @property
    def n_eliminated_gates(self):
        """Constant + contracted + dead -- gates that leave the model."""
        return self.n_const_gates + self.n_contracted_gates + self.n_dead_gates

    def gate_is_eliminated(self, node):
        return node in self.gate_verdict

    def resolve(self, node):
        return self.uf.resolve(node)


@dataclass
class ReduceContext:
    """Everything a pair-set oracle may look at. Passed verbatim to
    PairSetOracle.exclude so an added escalation level needs no new plumbing."""
    gatenet: object
    layout: object
    static: object
    origin: object                 # freezing.OriginCosts
    freezing: object               # freezing.Freezing
    beta: object
    norm: str
    domains: list                  # node -> frozenset, filled in as the sweep runs
    uf: ParityUnionFind


def _domain_after_parity(domain, parity):
    """The certified domain of a reference `node` that resolves to
    `root XOR parity`, given root's domain."""
    if parity == 0:
        return domain
    return frozenset(1 - v for v in domain)


def reduce_network_reference(gatenet, layout, static, origin, beta, norm,
                   use_freezing=True, use_gate_fixing=True,
                   use_layer1_pair_test=True, same_root_refinement=True,
                   oracles=(), debug=False):
    """
    Readable, scalar reference implementation of one reduction pass. Kept as
    the thing `reduce_network_vectorized` is checked against, not as the
    production path -- it costs ~8 us per gate in frozensets, sorted() and
    all()-over-generators, which on a 4500-gate network is 35 ms and is enough
    on its own to turn a win into a loss.

    One reduction pass at budget `beta` (a Fraction, or freezing.INF for "no
    budget", which reduces nothing and reproduces the unreduced model).

    The ablation flags map onto the ladder (clearlgn/loop.py):
      use_freezing=False, use_gate_fixing=False   -> rung 1 (base model)
      use_freezing=True,  use_gate_fixing=False   -> rung 2 (+ freezing)
      use_gate_fixing=True, use_layer1_pair_test=False -> rung 3 (+ box test)
      use_layer1_pair_test=True                   -> rung 4 (+ pair test)
    """
    t0 = time.perf_counter()
    n_inputs = gatenet.n_inputs

    if use_freezing and not is_inf(beta):
        frz = freeze(origin, beta)
    else:
        frz = freeze(origin, float("inf"))

    domains = [None] * gatenet.n_nodes
    for bit in range(n_inputs):
        domains[bit] = frz.domains[bit]

    uf = ParityUnionFind(gatenet.n_nodes)
    ctx = ReduceContext(
        gatenet=gatenet, layout=layout, static=static, origin=origin,
        freezing=frz, beta=beta, norm=norm, domains=domains, uf=uf,
    )

    verdict = {}
    n_gates = gatenet.n_gates
    kind = np.zeros(n_gates, dtype=np.int8)          # 0 = survives
    const_val = np.zeros(n_gates, dtype=np.int8)
    alias_root = np.zeros(n_gates, dtype=np.int64)
    alias_parity = np.zeros(n_gates, dtype=np.int8)
    counts_by_layer = []
    n_const = n_alias = 0
    n_l1_excl = 0
    n_same_root = 0
    sources = {"box": 0, "layer1_pair_test": 0, "same_root": 0}
    for o in oracles:
        sources.setdefault(o.name, 0)

    # Dead gates leave the model regardless of the budget: they are removed
    # by the network-level pass, not by anything beta-dependent, and are
    # counted separately so the per-instance reduction ratio is not inflated
    # by them. They are NOT given a verdict: by definition no surviving gate
    # and no output group references one, so there is nothing to resolve --
    # recording them as a constant would put a value in the union-find that
    # is only correct at x^0, which is exactly the kind of thing that later
    # reads as a plausible wrong answer.
    dead = frozenset(static.dead_gate_nodes)

    x0_values = gatenet.node_values(origin.z0) if debug else None

    for layer in range(1, gatenet.n_layers + 1):
        layer_const = layer_alias = layer_survive = layer_dead = 0
        for gi in gatenet.gates_in_layer(layer):
            node = gatenet.node_of_gate(gi)
            if node in dead:
                domains[node] = BOTH        # never consulted: nothing reads a dead gate
                kind[gi] = 3
                layer_dead += 1
                continue

            a = int(gatenet.pred_a[gi])
            b = int(gatenet.pred_b[gi])
            ra = uf.resolve(a)
            rb = uf.resolve(b)
            da = _reference_domain(ra, domains)
            db = _reference_domain(rb, domains)

            if not use_gate_fixing:
                # Rung <= 2: no gate reasoning at all. The gate still gets a
                # domain (needed only for instrumentation), but is never
                # classified, so nothing is contracted and the emitted
                # circuit is the full one (modulo frozen input bits).
                domains[node] = image(int(gatenet.op_ids[gi]), _box_pairs(BOTH, BOTH))
                layer_survive += 1
                continue

            pairs = _box_pairs(da, db)
            sources["box"] += 1

            # Same-root refinement: exact, free, flagged (see module docstring).
            if same_root_refinement and ra[0] == "var" and rb[0] == "var" and ra[1] == rb[1]:
                rel_parity = ra[2] ^ rb[2]
                tightened = tuple(p for p in pairs if (p[0] ^ p[1]) == rel_parity)
                if tightened and len(tightened) < len(pairs):
                    pairs = tightened
                    n_same_root += 1
                    sources["same_root"] += 1

            # The L1 double-flip exclusion, at layer 1 only.
            if (use_layer1_pair_test and layer == 1 and norm == "l1"
                    and not is_inf(beta) and a < n_inputs and b < n_inputs
                    and static.supports_disjoint(a, b)):
                excluded = _l1_double_flip_exclusion(origin, beta, a, b, pairs)
                if excluded is not None:
                    pairs = excluded
                    n_l1_excl += 1
                    sources["layer1_pair_test"] += 1

            for oracle in oracles:
                before = pairs
                pairs = tuple(oracle.exclude(ctx, layer, gi, a, b, pairs))
                assert set(pairs) <= set(before), (
                    f"pair-set oracle {oracle.name!r} ADDED corners; an oracle may "
                    f"only certify exclusions, never re-admit"
                )
                if len(pairs) < len(before):
                    sources[oracle.name] += 1

            verdict_kind, payload = classify_gate(int(gatenet.op_ids[gi]), pairs)
            domains[node] = image(int(gatenet.op_ids[gi]), pairs)

            if verdict_kind == CONST:
                uf.set_const(node, payload)
                verdict[node] = ("const", payload)
                kind[gi], const_val[gi] = 1, payload
                layer_const += 1
            elif verdict_kind in (WIRE_A, INV_A, WIRE_B, INV_B):
                src = a if verdict_kind in (WIRE_A, INV_A) else b
                parity = 1 if verdict_kind in (INV_A, INV_B) else 0
                uf.set_alias(node, src, parity)
                res = uf.resolve(node)
                if res[0] == "const":
                    verdict[node] = ("const", res[1])
                    kind[gi], const_val[gi] = 1, res[1]
                    layer_const += 1
                else:
                    verdict[node] = ("alias", res[1], res[2])
                    kind[gi], alias_root[gi], alias_parity[gi] = 2, res[1], res[2]
                    layer_alias += 1
            else:
                layer_survive += 1

            if debug:
                _assert_origin_consistent(node, domains[node], x0_values)

        counts_by_layer.append({
            "layer": layer,
            "width": gatenet.layer_sizes[layer - 1],
            "constant": layer_const,
            "contracted": layer_alias,
            "dead": layer_dead,
            "surviving": layer_survive,
        })
        n_const += layer_const
        n_alias += layer_alias

    # Contraction-chain census (see Reduction's field docs).
    depth_hist = {}
    n_inverting = n_deep_inverting = 0
    for node, v in verdict.items():
        if v[0] != "alias":
            continue
        d = uf.chain_depth(node)
        depth_hist[d] = depth_hist.get(d, 0) + 1
        if v[2]:
            n_inverting += 1
            if d >= 2:
                n_deep_inverting += 1

    red = Reduction(
        beta=beta, norm=norm,
        frozen_bits=dict(frz.frozen) if use_freezing else {},
        domain_mask=np.asarray(
            [0 if d is None else sum(1 << v for v in d) for d in domains],
            dtype=np.int8),
        uf=uf,
        dead_nodes=dead,
        n_const_gates=n_const,
        n_contracted_gates=n_alias,
        n_dead_gates=len(dead),
        per_layer=tuple(counts_by_layer),
        n_l1_pair_exclusions=n_l1_excl,
        n_same_root_refinements=n_same_root,
        certificates_by_source=sources,
        reduce_time_s=time.perf_counter() - t0,
        chain_depth_histogram=depth_hist,
        n_inverting_chains=n_inverting,
        n_deep_inverting_chains=n_deep_inverting,
        n_chained_inversions=uf.n_chained_inversions(),
        kind=kind, const_val=const_val,
        alias_root=alias_root, alias_parity=alias_parity,
    )
    if debug:
        _assert_reduction_sound(gatenet, layout, origin, red, beta, norm)
    return red


def _reference_domain(resolved, domains):
    """Certified domain of a predecessor REFERENCE, after resolving it
    through the contraction structure."""
    if resolved[0] == "const":
        return frozenset((resolved[1],))
    _, root, parity = resolved
    return _domain_after_parity(domains[root], parity)


def _box_pairs(da, db):
    """The box test: P_g = D_a x D_b. The cheapest (O(1)) certificate."""
    return tuple((a, b) for a in sorted(da) for b in sorted(db))


def _l1_double_flip_exclusion(origin, beta, bit_a, bit_b, pairs):
    """
    The L1 double-flip exclusion. Returns the tightened pair tuple, or None if the
    exception does not apply.

    Under L1 the only corner of D_a x D_b that can fail to be attainable is
    the DOUBLE-FLIP corner (1 - z_a(x^0), 1 - z_b(x^0)), and it fails exactly
    when both bits are individually affordable but not jointly:

        ell_a <= beta,  ell_b <= beta,  ell_a + ell_b > beta.

    Note this is the one place the norm matters: under Linf,
    Pi_g = D_a x D_b unconditionally, so there is nothing to exclude and
    the box test is already exact.
    """
    la = origin.flip_cost[bit_a]
    lb = origin.flip_cost[bit_b]
    if not (reachable(la, beta) and reachable(lb, beta)):
        return None                      # one of them is frozen: the corner is
                                         # already absent from the box
    if la + lb <= beta:
        return None                      # jointly affordable: the corner is real
    corner = (1 - int(origin.z0[bit_a]), 1 - int(origin.z0[bit_b]))
    tightened = tuple(p for p in pairs if p != corner)
    if len(tightened) == len(pairs):
        return None
    assert tightened, "removing one corner of a 4-corner box cannot empty it"
    return tightened


def _assert_origin_consistent(node, domain, x0_values):
    """x^0 is in R^0(beta) for every beta >= 0, so every certified domain
    must contain the value the node takes at x^0. A violated domain is the
    signature of an unsound exclusion."""
    assert int(x0_values[node]) in domain, (
        f"certified domain of node {node} is {sorted(domain)} but the node takes "
        f"{int(x0_values[node])} at x^0 -- x^0 is always within budget, so this "
        f"exclusion is unsound"
    )


def _assert_reduction_sound(gatenet, layout, origin, red, beta, norm):
    """
    Debug-mode check that the reduced circuit agrees with the original on
    x^0 itself. Cheap (one forward pass) and catches the whole class of
    contraction-bookkeeping errors that produce a plausible wrong answer.
    The exhaustive version -- agreement on EVERY point within budget -- is
    tests/test_clearlgn_contraction.py's randomized equivalence test.
    """
    truth = gatenet.node_values(origin.z0)
    for node in range(gatenet.n_inputs, gatenet.n_nodes):
        res = red.uf.resolve(node)
        if res[0] == "const":
            got = res[1]
        else:
            got = int(truth[res[1]]) ^ res[2]
        assert got == int(truth[node]), (
            f"reduced circuit disagrees with the original at x^0, node {node}: "
            f"{got} vs {int(truth[node])} -- contraction bookkeeping is wrong"
        )


def reduced_node_values(gatenet, red, x):
    """
    Evaluate the REDUCED circuit at `x`: constants folded, contracted gates
    replaced by their resolved source (with parity), surviving gates
    computed normally. Used by the equivalence tests to check that the
    reduced circuit matches the original for every input within budget --
    the check that a wrong contraction cannot survive.
    """
    from lgnrob.verify.gate_truth_table import apply_op
    n_inputs = gatenet.n_inputs
    values = np.empty(gatenet.n_nodes, dtype=np.int64)
    values[:n_inputs] = (np.asarray(x) > 0.5).astype(np.int64)
    for gi in range(gatenet.n_gates):
        node = n_inputs + gi
        res = red.uf.resolve(node)
        if res[0] == "const":
            values[node] = res[1]
        elif res[1] != node:
            values[node] = values[res[1]] ^ res[2]
        else:
            values[node] = apply_op(
                int(gatenet.op_ids[gi]),
                int(values[int(gatenet.pred_a[gi])]),
                int(values[int(gatenet.pred_b[gi])]),
            )
    return values


# ---------------------------------------------------------------------------
# The vectorized reducer: one numpy step per LAYER, not per gate.
#
# Gate fixing is four table lookups, so it should cost tens of nanoseconds per
# gate, not the ~8 us the reference implementation spends on frozensets,
# sorted() and all()-over-generators. Everything below is the same reduction;
# only the representation changed:
#
#   certified domain -> a 2-bit mask (bit v set iff v is possible)
#   surviving pairs  -> a 4-bit mask (bit 2a+b set iff that corner survives)
#   gate fixing      -> CLASSIFY_TABLE[op, pairmask], one gather
#   op_g(P_g)        -> IMAGE_TABLE[op, pairmask], one gather
#
# Gates within a layer are independent -- their predecessors all live in
# earlier layers -- so a whole layer is one vectorized step. The contraction
# structure is carried in flat arrays (root, parity) rather than a union-find,
# which is possible for the same reason the union-find could compress
# eagerly: an alias always points at an already-RESOLVED root.
#
# Exact arithmetic is preserved by working in INTEGER MULTIPLES OF eta.
# Every achievable distance is a multiple of eta (clearlgn/grid.py), so every cost
# and the budget become exact integers, and the pair-test comparisons
# become integer comparisons -- no Fractions in the inner loop and no floats
# anywhere.
# ---------------------------------------------------------------------------

_INF_UNITS = np.iinfo(np.int64).max


def _accumulate_parity(source_parity, flip):
    """
    Parity of a contraction onto `source`: the hop's own inversion XOR the
    parity the source already carried.

    Factored out and named for one reason: it is the single line whose failure
    mode is a plausible-but-wrong distance, and a mutation test
    (tests/test_clearlgn_contraction.py) injects the classic bug here --
    dropping `source_parity` -- to confirm the equivalence check actually
    catches it. Inlining it would leave the vectorized path's copy of the XOR
    accumulation untested.
    """
    return (source_parity ^ flip).astype(np.int8)


def _cost_units(origin, scale):
    """(c_p(0), c_p(1), ell_p) as exact integer arrays, cached per scale."""
    cache = getattr(origin, "_unit_cache", None)
    if cache is None:
        cache = {}
        object.__setattr__(origin, "_unit_cache", cache)
    hit = cache.get(scale)
    if hit is None:
        n = len(origin.cost0)
        hit = tuple(
            np.fromiter((_to_units(c, scale) for c in col), np.int64, n)
            for col in (origin.cost0, origin.cost1, origin.flip_cost)
        )
        cache[scale] = hit
    return hit


def _to_units(value, scale):
    """
    An exact cost as an integer, by scaling with a common denominator.

    NOT "how many eta-steps": eta divides every achievable DISTANCE, but the
    budget handed to the reducer need not itself lie on that grid -- the API
    accepts any beta, and the reduction is sound for any beta. So `scale` is the
    lcm of the grid denominator and the budget's own denominator, which makes
    every quantity in the comparison an exact integer without assuming
    anything about beta.
    """
    from lgnrob.verify.clearlgn.freezing import is_inf
    if is_inf(value):
        return _INF_UNITS
    q = Fraction(value) * scale
    assert q.denominator == 1, (
        f"cost {value} is not an integer multiple of 1/{scale}; the exact "
        f"integer comparison below would silently round"
    )
    return int(q)


def reduce_network_vectorized(gatenet, layout, static, origin, beta, norm,
                              use_freezing=True, use_gate_fixing=True,
                              use_layer1_pair_test=True,
                              same_root_refinement=True, oracles=(), debug=False):
    """Vectorized equivalent of `reduce_network_reference`; same signature,
    same Reduction. `oracles` are not supported here -- an oracle is a Python
    callback per gate, so a run that uses one falls back to the reference."""
    from lgnrob.verify.clearlgn.freezing import is_inf
    from lgnrob.verify.clearlgn.grid import grid_gap
    from lgnrob.verify.gate_truth_table import (
        BOX_TABLE, CLASSIFY_TABLE, DIAGONAL_MASK, IMAGE_TABLE,
        CONST0_CODE, CONST1_CODE, WIRE_A_CODE, INV_A_CODE, WIRE_B_CODE,
        INV_B_CODE, SURVIVE_CODE,
    )
    t0 = time.perf_counter()
    eta = grid_gap(layout)
    n_inputs, n_gates, n_nodes = gatenet.n_inputs, gatenet.n_gates, gatenet.n_nodes

    # -- input bits: certified domains from the isolated costs -------------
    # Common denominator for the exact integer comparisons: the grid
    # denominator, widened by the budget's own if beta happens to sit off the
    # grid (which the API permits even though the loop never does it).
    scale = eta.denominator
    if not is_inf(beta):
        scale = math.lcm(scale, Fraction(beta).denominator)
    beta_u = _INF_UNITS if is_inf(beta) else _to_units(beta, scale)
    # The isolated costs depend on (layout, x^0) only, never on beta, so the
    # Fraction -> integer conversion is cached on the OriginCosts: the outer
    # loop reduces the same instance at several budgets and would otherwise
    # redo it every time.
    c0, c1, lf = _cost_units(origin, scale)
    if use_freezing and not is_inf(beta):
        ok0, ok1 = c0 <= beta_u, c1 <= beta_u
    else:
        ok0, ok1 = c0 < _INF_UNITS, c1 < _INF_UNITS

    domain = np.zeros(n_nodes, dtype=np.int8)
    domain[:n_inputs] = ok0.astype(np.int8) | (ok1.astype(np.int8) << 1)
    assert (domain[:n_inputs] != 0).all(), "x^0's own value always survives"

    frozen_bits = {}
    frozen_idx = np.flatnonzero(domain[:n_inputs] != 0b11)
    for bit in frozen_idx:
        frozen_bits[int(bit)] = int(domain[bit] == 0b10)

    # -- contraction state, as flat arrays -----------------------------------
    is_const = np.zeros(n_nodes, dtype=bool)
    const_of = np.zeros(n_nodes, dtype=np.int8)
    root = np.arange(n_nodes, dtype=np.int64)
    parity = np.zeros(n_nodes, dtype=np.int8)
    depth = np.zeros(n_nodes, dtype=np.int32)
    is_const[:n_inputs] = domain[:n_inputs] != 0b11
    const_of[:n_inputs] = (domain[:n_inputs] == 0b10).astype(np.int8)

    kind_arr = np.zeros(n_gates, dtype=np.int8)
    const_val = np.zeros(n_gates, dtype=np.int8)
    alias_root = np.zeros(n_gates, dtype=np.int64)
    alias_parity = np.zeros(n_gates, dtype=np.int8)

    dead = frozenset(static.dead_gate_nodes)
    dead_mask = np.zeros(n_gates, dtype=bool)
    if dead:
        dead_mask[np.fromiter((n - n_inputs for n in dead), np.int64, len(dead))] = True
    kind_arr[dead_mask] = 3

    counts_by_layer = []
    n_l1_excl = n_same_root = n_chained_inv = 0
    sources = {"box": 0, "layer1_pair_test": 0, "same_root": 0}

    for layer in range(1, gatenet.n_layers + 1):
        gi = np.asarray(gatenet.gates_in_layer(layer), dtype=np.int64)
        dead_here = gi[dead_mask[gi]]
        domain[n_inputs + dead_here] = 0b11   # never read; kept equal to the
                                              # reference so the two Reductions
                                              # compare field for field
        live = gi[~dead_mask[gi]]
        nodes = n_inputs + live
        a = gatenet.pred_a[live]
        b = gatenet.pred_b[live]
        ops = gatenet.op_ids[live]

        if not use_gate_fixing:
            domain[nodes] = IMAGE_TABLE[ops, 0b1111]
            counts_by_layer.append({
                "layer": layer, "width": gatenet.layer_sizes[layer - 1],
                "constant": 0, "contracted": 0,
                "dead": int(dead_mask[gi].sum()), "surviving": len(live),
            })
            continue

        pm = BOX_TABLE[domain[a], domain[b]].astype(np.int8)
        sources["box"] += len(live)

        if same_root_refinement:
            same = (~is_const[a]) & (~is_const[b]) & (root[a] == root[b])
            if same.any():
                rel = (parity[a] ^ parity[b])[same]
                tightened = pm[same] & DIAGONAL_MASK[rel]
                changed = (tightened != pm[same]) & (tightened != 0)
                idx = np.flatnonzero(same)[changed]
                pm[idx] &= DIAGONAL_MASK[(parity[a] ^ parity[b])[idx]]
                n_same_root += int(changed.sum())
                sources["same_root"] += int(changed.sum())

        # The L1 double-flip exclusion, layer 1 only.
        if (use_layer1_pair_test and layer == 1 and norm == "l1"
                and not is_inf(beta)):
            ok = (a < n_inputs) & (b < n_inputs)
            if ok.any():
                cand = np.flatnonzero(ok)
                aa, bb = a[cand], b[cand]
                disjoint = np.fromiter(
                    (static.supports_disjoint(int(p), int(q)) for p, q in zip(aa, bb)),
                    bool, len(cand))
                la, lb = lf[aa], lf[bb]
                fires = (disjoint & (la <= beta_u) & (lb <= beta_u)
                         & (la < _INF_UNITS) & (lb < _INF_UNITS)
                         & ((la + lb) > beta_u))
                sel = cand[fires]
                if len(sel):
                    corner = (1 << (2 * (1 - origin.z0[a[sel]]) + (1 - origin.z0[b[sel]])))
                    before = pm[sel].copy()
                    pm[sel] &= ~corner.astype(np.int8)
                    hit = pm[sel] != before
                    assert (pm[sel] != 0).all(), "removing one corner cannot empty P_g"
                    n_l1_excl += int(hit.sum())
                    sources["layer1_pair_test"] += int(hit.sum())

        assert (pm != 0).all(), (
            "empty surviving pair set -- x^0 is always in R^0(beta), so the "
            "certified domains are unsound"
        )
        code = CLASSIFY_TABLE[ops, pm]
        domain[nodes] = IMAGE_TABLE[ops, pm]

        # -- apply the verdicts, all vectorized ----------------------------
        cst = (code == CONST0_CODE) | (code == CONST1_CODE)
        if cst.any():
            v = (code[cst] == CONST1_CODE).astype(np.int8)
            is_const[nodes[cst]] = True
            const_of[nodes[cst]] = v
            kind_arr[live[cst]] = 1
            const_val[live[cst]] = v

        for c, src, flip in ((WIRE_A_CODE, a, 0), (INV_A_CODE, a, 1),
                             (WIRE_B_CODE, b, 0), (INV_B_CODE, b, 1)):
            sel = code == c
            if not sel.any():
                continue
            s_nodes, s_src = nodes[sel], src[sel]
            # An alias onto a constant source collapses to a constant.
            to_const = is_const[s_src]
            if to_const.any():
                v = (const_of[s_src[to_const]] ^ flip).astype(np.int8)
                is_const[s_nodes[to_const]] = True
                const_of[s_nodes[to_const]] = v
                kind_arr[s_nodes[to_const] - n_inputs] = 1
                const_val[s_nodes[to_const] - n_inputs] = v
            var = ~to_const
            if var.any():
                vn, vs = s_nodes[var], s_src[var]
                p = _accumulate_parity(parity[vs], flip)
                n_chained_inv += int((parity[vs] == 1).sum())
                root[vn] = root[vs]
                parity[vn] = p
                depth[vn] = depth[vs] + 1
                kind_arr[vn - n_inputs] = 2
                alias_root[vn - n_inputs] = root[vs]
                alias_parity[vn - n_inputs] = p

        n_c = int(cst.sum()) + int(
            sum(np.count_nonzero((code == c) & is_const[src])
                for c, src in ((WIRE_A_CODE, a), (INV_A_CODE, a),
                               (WIRE_B_CODE, b), (INV_B_CODE, b))))
        n_a = int((code >= WIRE_A_CODE).sum()) - (n_c - int(cst.sum()))
        counts_by_layer.append({
            "layer": layer, "width": gatenet.layer_sizes[layer - 1],
            "constant": n_c, "contracted": n_a,
            "dead": int(dead_mask[gi].sum()),
            "surviving": int((code == SURVIVE_CODE).sum()),
        })

    depth_hist = {}
    alias_g = np.flatnonzero(kind_arr == 2)
    if len(alias_g):
        d, c = np.unique(depth[n_inputs + alias_g], return_counts=True)
        depth_hist = {int(k): int(v) for k, v in zip(d, c)}

    red = Reduction(
        beta=beta, norm=norm,
        frozen_bits=frozen_bits if use_freezing else {},
        domain_mask=domain,
        uf=_ArrayContraction(root, parity, is_const, const_of, depth, n_chained_inv),
        dead_nodes=dead,
        n_const_gates=int((kind_arr == 1).sum()),
        n_contracted_gates=int((kind_arr == 2).sum()),
        n_dead_gates=len(dead),
        per_layer=tuple(counts_by_layer),
        n_l1_pair_exclusions=n_l1_excl,
        n_same_root_refinements=n_same_root,
        certificates_by_source=sources,
        reduce_time_s=time.perf_counter() - t0,
        chain_depth_histogram=depth_hist,
        n_inverting_chains=int((alias_parity[alias_g] == 1).sum()) if len(alias_g) else 0,
        n_deep_inverting_chains=int(
            ((alias_parity[alias_g] == 1) & (depth[n_inputs + alias_g] >= 2)).sum()
        ) if len(alias_g) else 0,
        n_chained_inversions=n_chained_inv,
        kind=kind_arr, const_val=const_val,
        alias_root=alias_root, alias_parity=alias_parity,
    )
    if debug:
        _assert_reduction_sound(gatenet, layout, origin, red, beta, norm)
    return red


_MASK_TO_SET = {0b01: frozenset((0,)), 0b10: frozenset((1,)),
                0b11: frozenset((0, 1))}


class _ArrayContraction:
    """`Reduction.uf`-compatible view over the vectorized reducer's flat
    arrays, so consumers and tests written against ParityUnionFind's
    `resolve` / `chain_depth` keep working unchanged."""

    __slots__ = ("_root", "_parity", "_is_const", "_const", "_depth", "_chained")

    def __init__(self, root, parity, is_const, const_of, depth, chained):
        self._root, self._parity = root, parity
        self._is_const, self._const = is_const, const_of
        self._depth, self._chained = depth, chained

    def resolve(self, node):
        if self._is_const[node]:
            return ("const", int(self._const[node]))
        return ("var", int(self._root[node]), int(self._parity[node]))

    def find(self, node):
        return int(self._root[node]), int(self._parity[node])

    def chain_depth(self, node):
        return int(self._depth[node])

    def n_chained_inversions(self):
        return self._chained

    def n_constants(self):
        return int(self._is_const.sum())


def reduce_network(gatenet, layout, static, origin, beta, norm,
                   use_freezing=True, use_gate_fixing=True,
                   use_layer1_pair_test=True, same_root_refinement=True,
                   oracles=(), debug=False, vectorized=True):
    """
    One reduction pass at budget `beta`. Dispatches to the vectorized
    implementation by default and to the scalar reference when an oracle is
    supplied (an oracle is a per-gate Python callback, which cannot be
    vectorized) or when `vectorized=False`.

    tests/test_clearlgn_vectorized.py checks the two produce identical
    Reductions -- same frozen bits, same verdicts, same counts -- across
    random circuits, budgets and norms.
    """
    impl = reduce_network_vectorized if (vectorized and not oracles) \
        else reduce_network_reference
    kwargs = dict(use_freezing=use_freezing, use_gate_fixing=use_gate_fixing,
                  use_layer1_pair_test=use_layer1_pair_test,
                  same_root_refinement=same_root_refinement, debug=debug)
    if impl is reduce_network_reference:
        kwargs["oracles"] = oracles
    return impl(gatenet, layout, static, origin, beta, norm, **kwargs)
