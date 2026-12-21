"""
The audit of an LGN as a logical optimisation problem, shared by the MaxSAT and
CP-SAT methods (maxsat.py, cpsat.py).

    minimise    D d(x0, x)
    subject to  x valid, f(x) = target

Literals are nonzero integers: v is variable v, -v its negation. Variable i + 1
is input bit i. A gate gets a variable and clauses only when it is neither
constant nor equal to an input or its negation: 3 clauses for an AND-type gate,
4 for an XOR-type gate. The target class c beats y iff s_c - s_y >= sigma
(sigma = 1 if c > y, else 0, by the tie rule), i.e. iff at least kappa + sigma of
the literals {z : z in group c} u {not z : z in group y} hold. The distance is a
weighted sum of input literals, scaled by the common denominator D to integers.
"""

import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from lgnrob.verify.witness import validate_adversarial_example_lgn

GAMMA = Fraction(1, 2)            # cost of changing a category


@dataclass
class Problem:
    n_vars: int
    D: int                                          # cost = D * distance
    clauses: list = field(default_factory=list)     # each a list of literals
    exactly_one: list = field(default_factory=list)  # one-hot blocks
    soft: list = field(default_factory=list)        # (literal, weight): pay if false
    # one ({literal: multiplicity}, bound) per class to beat: the true literals
    # must sum to at least the bound
    scores: list = field(default_factory=list)


def _gate(op, a, b, true, new_var, clauses):
    """Literal equal to op(a, b)."""
    rows = []                     # (p, q, value) for each consistent input pair
    for p in (0, 1):
        for q in (0, 1):
            if (a == true and not p) or (a == -true and p) \
                    or (b == true and not q) or (b == -true and q) \
                    or (a == b and p != q) or (a == -b and p == q):
                continue
            rows.append((p, q, (op >> (3 - (2 * p + q))) & 1))
    for lit, col in ((true, [1] * len(rows)), (a, [r[0] for r in rows]),
                     (b, [r[1] for r in rows])):
        values = [r[2] for r in rows]
        if values == col:
            return lit
        if values == [1 - c for c in col]:
            return -lit
    z = new_var()
    ones = [r for r in rows if r[2]]
    if len(ones) == 2:            # XOR, XNOR
        for p, q, v in rows:
            clauses.append([-a if p else a, -b if q else b, z if v else -z])
    else:                         # one corner has a value of its own
        (p, q, v), = ones if len(ones) == 1 else [r for r in rows if not r[2]]
        la, lb, lz = (a if p else -a), (b if q else -b), (z if v else -z)
        clauses += [[-la, -lb, lz], [-lz, la], [-lz, lb]]
    return z


def _beats(target, rival, bound, true):
    """(multiplicity of each literal, bound): at least `bound` of the target's
    literals and the negations of the rival's hold. Constants are removed."""
    score = {}
    for v in target + [-r for r in rival]:
        if v == true:
            bound -= 1
        elif -v in score:         # v and not v: exactly one of them holds
            bound -= 1
            score[-v] -= 1
            if not score[-v]:
                del score[-v]
        elif v != -true:
            score[v] = score.get(v, 0) + 1
    return score, bound


def encode(net, x, pred, target, numeric_specs, cat_specs, weights, rivals=None) -> Problem:
    """The problem of one point and one target class; `net` is a GateNet. The
    target must beat the classes `rivals`, by default the predicted one only:
    the closest point where some class beats the prediction is the closest
    point of another class. A targeted query names all the other classes."""
    x = [int(round(float(v))) for v in x]
    n = net.n_inputs
    true = n + 1                  # a variable fixed to true, for constants
    steps = {f.name: Fraction(1, f.n_buckets - 1)
             for f in numeric_specs if f.n_buckets > 1 and weights[f.name] > 0}
    P = Problem(true, math.lcm(*(s.denominator for s in steps.values()), GAMMA.denominator))
    P.clauses.append([true])

    def new_var():
        P.n_vars += 1
        return P.n_vars

    for f in numeric_specs:
        bits = range(f.start + 1, f.start + f.width + 1)
        P.clauses += [[-hi, lo] for lo, hi in zip(bits, bits[1:])]
        if f.name in steps:
            P.soft += [(v if x[v - 1] else -v, int(P.D * steps[f.name])) for v in bits]
    for c in cat_specs:
        bits = list(range(c.start + 1, c.start + c.length + 1))
        P.exactly_one.append(bits)
        P.soft.append((next(v for v in bits if x[v - 1]), int(P.D * GAMMA)))

    lit = list(range(1, n + 1))
    for op, a, b in zip(net.op_ids.tolist(), net.pred_a.tolist(), net.pred_b.tolist()):
        lit.append(_gate(op, lit[a], lit[b], true, new_var, P.clauses))

    groups = net.output_groups()
    for c in rivals or [pred]:
        P.scores.append(_beats([lit[g] for g in groups[target]], [lit[g] for g in groups[c]],
                               net.class_size + (1 if target > c else 0), true))
    return P


def exact_distance(bits, x, numeric_specs, cat_specs) -> Fraction:
    """d(x, bits), as an exact fraction."""
    bits, x = np.asarray(bits), np.asarray(x)
    d = sum((Fraction(int(round(np.abs(bits[f.start:f.start + f.width]
                                       - x[f.start:f.start + f.width]).sum())),
                      f.n_buckets - 1)
             for f in numeric_specs if f.n_buckets > 1), Fraction(0))
    return d + sum((GAMMA for c in cat_specs
                    if np.any(bits[c.start:c.start + c.length]
                              != x[c.start:c.start + c.length])), Fraction(0))


def checked_distance(bits, cost, model, net, x, pred, numeric_specs, cat_specs,
                     target_class=None) -> Fraction:
    """The exact distance of a returned input, once the network itself is seen to
    classify it differently (as `target_class` if given) and the distance to
    agree with `cost`, the solver's own value."""
    bits = np.asarray(bits, dtype=np.float64)
    validate_adversarial_example_lgn(bits, pred, model, net.n_inputs, numeric_specs,
                                     cat_specs, np.asarray(x))
    if target_class is not None and int(net.predict(bits[None])[0]) != target_class:
        raise RuntimeError("the returned point is not in the target class")
    d = exact_distance(bits, x, numeric_specs, cat_specs)
    if abs(float(d) - float(cost)) > 1e-6:
        raise RuntimeError(f"solver cost {cost} but the returned point is at distance {d}")
    return d


def queries(net, x, pred, n_classes, numeric_specs, cat_specs, weights, target_class=None):
    """The problems whose best optimum is r*: one per other class, or a single
    one if a target class is given."""
    others = [c for c in range(n_classes) if c != pred]
    args = (numeric_specs, cat_specs, weights)
    if target_class is None:
        return [encode(net, x, pred, c, *args) for c in others]
    return [encode(net, x, pred, target_class, *args,
                   rivals=[c for c in range(n_classes) if c != target_class])]


def problem_stats(P: Problem) -> dict:
    return {"n_vars": P.n_vars, "n_clauses": len(P.clauses),
            "n_literals": sum(map(len, P.clauses)), "n_soft": len(P.soft),
            "soft_weight_sum": sum(w for _, w in P.soft), "cost_scale": P.D,
            "n_exactly_one": len(P.exactly_one),
            "n_score_constraints": len(P.scores),
            "score_literals": sum(len(s) for s, _ in P.scores),
            "score_terms": sum(sum(s.values()) for s, _ in P.scores),
            "score_bound": max(b for _, b in P.scores)}
