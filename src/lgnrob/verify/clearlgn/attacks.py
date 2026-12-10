"""
PART 4 -- heuristic initializers. Any valid adversarial point gives an upper
bound on r*, and hence the first budget beta the loop of Algorithm 1 runs
with. They are behind one interface so they can be swapped and benchmarked
against each other on the same instances.

All of them evaluate candidates through GateNet.class_scores, which is
bitwise and vectorized over the whole batch -- one numpy shift per LAYER,
not per candidate. Hardened LGN inference is nanosecond-scale precisely
because it is bitwise; looping a torch forward pass per candidate would
throw that away and make "nearly free" false.

A flip is decided by the MODEL's own prediction (`predict(x) != y`), never
by a label. A training point with a different label that the model happens
to classify the same way is not an adversarial example, and using it would
report an upper bound that is not attained.

Two of the five can return more than an upper bound:

  * RadiusBoundedEnumeration enumerates valid points in increasing distance
    order. If it finds a flip at distance d having exhausted everything
    cheaper, then d IS r* -- every smaller distance was ruled out by
    exhaustion, not by heuristic failure -- and it says so via `exact=True`,
    which lets the loop return immediately. If it exhausts the cutoff with
    no flip, that certifies r* > cutoff and is recorded as `lower_bound`.
    Both claims are void if the candidate cap truncated the enumeration,
    and the result then says so rather than quietly overstating.
  * SolverOnly is the control: no attack at all, beta = +inf on the first
    pass, so the first solve is the unreduced model. It exists so the
    ablation can attribute anything the initializers buy.
"""

import heapq
import time
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from lgnrob.verify.clearlgn.layout import NUMERIC


@dataclass
class InitResult:
    """What an initializer certifies. `distance` is EXACT (a Fraction),
    recomputed from the returned point's own decoded levels -- never a float
    accumulated during the search."""
    name: str
    x: object = None                  # the adversarial bit vector, or None
    distance: object = None           # Fraction, or None if nothing was found
    exact: bool = False               # `distance` is provably r*, not just <= it
    lower_bound: object = None        # certified r* > lower_bound, or None
    n_evaluated: int = 0
    truncated: bool = False           # a cap cut the search short
    time_s: float = 0.0

    @property
    def found(self):
        return self.x is not None


@dataclass
class AttackContext:
    gatenet: object
    layout: object
    x0: np.ndarray
    levels0: tuple
    pred_class: int
    norm: str
    rng: object = None
    X_train_bits: object = None       # for NearestOppositePoint
    target_class: int = None          # targeted query: success = predicted as this

    def flips(self, X):
        """Boolean mask: which rows of X the MODEL predicts differently from
        x^0's class -- or, for a targeted query, predicts as the target."""
        if self.target_class is not None:
            return self.gatenet.predict(X) == self.target_class
        return self.gatenet.predict(X) != self.pred_class

    def exact_distance(self, x):
        return self.layout.distance(self.levels0, self.layout.levels_at(x), self.norm)


# ---------------------------------------------------------------------------
# Vectorized level decoding / distance, shared by every initializer.
# ---------------------------------------------------------------------------

def levels_matrix(layout, X):
    """(N, n_bits) bit matrix -> (N, n_blocks) per-feature levels."""
    X = np.asarray(X)
    if X.ndim == 1:
        X = X[None, :]
    out = np.empty((X.shape[0], len(layout.blocks)), dtype=np.int64)
    for b in layout.blocks:
        seg = X[:, b.start:b.start + b.width]
        if b.kind == NUMERIC:
            out[:, b.index] = np.rint(seg.sum(axis=1)).astype(np.int64)
        else:
            out[:, b.index] = np.argmax(seg, axis=1)
    return out


def distance_vector(layout, levels0, L, norm):
    """Float distances for RANKING only -- the winner's distance is always
    recomputed exactly as a Fraction before it leaves an initializer."""
    terms = np.empty((L.shape[0], len(layout.blocks)), dtype=np.float64)
    for b in layout.blocks:
        if b.kind == NUMERIC:
            terms[:, b.index] = float(b.step_cost) * np.abs(L[:, b.index] - levels0[b.index])
        else:
            terms[:, b.index] = float(b.switch_cost) * (L[:, b.index] != levels0[b.index])
    return terms.sum(axis=1) if norm == "l1" else terms.max(axis=1)


def encode_levels(layout, L):
    """(N, n_blocks) levels -> (N, n_bits) valid encodings."""
    L = np.atleast_2d(L)
    X = np.zeros((L.shape[0], layout.n_bits), dtype=np.int64)
    for b in layout.blocks:
        v = L[:, b.index]
        idx = np.arange(b.width)[None, :]
        if b.kind == NUMERIC:
            X[:, b.start:b.start + b.width] = (idx < v[:, None]).astype(np.int64)
        else:
            X[:, b.start:b.start + b.width] = (idx == v[:, None]).astype(np.int64)
    return X


def _best_of(ctx, X, name, n_evaluated=None, truncated=False, t0=None):
    """Pick the cheapest flipping row of X, with the exact distance."""
    if len(X) == 0:
        return InitResult(name=name, n_evaluated=0, truncated=truncated,
                          time_s=(time.perf_counter() - t0) if t0 is not None else 0.0)
    mask = ctx.flips(X)
    n = len(X) if n_evaluated is None else n_evaluated
    if not mask.any():
        return InitResult(name=name, n_evaluated=n, truncated=truncated,
                          time_s=(time.perf_counter() - t0) if t0 is not None else 0.0)
    cand = X[mask]
    L = levels_matrix(ctx.layout, cand)
    d = distance_vector(ctx.layout, ctx.levels0, L, ctx.norm)
    i = int(np.argmin(d))
    x = cand[i]
    return InitResult(
        name=name, x=x, distance=ctx.exact_distance(x), n_evaluated=n,
        truncated=truncated, time_s=(time.perf_counter() - t0) if t0 is not None else 0.0,
    )


# ---------------------------------------------------------------------------
# The initializers
# ---------------------------------------------------------------------------

class Initializer:
    """Common interface: `run(ctx) -> InitResult`."""
    name = "abstract"

    def run(self, ctx):
        raise NotImplementedError


class SolverOnly(Initializer):
    """Control: no attack. The loop starts at beta = +inf, i.e. the
    unreduced model, so any difference against the other initializers is
    attributable to the bound they supply."""
    name = "solver_only"

    def run(self, ctx):
        return InitResult(name=self.name)


class NearestOppositePoint(Initializer):
    """
    The nearest training point the MODEL classifies differently.

    Requires ctx.X_train_bits. The filter is on `gatenet.predict(...)`, not
    on the training label: a mislabelled-but-consistently-classified point
    is not adversarial, and using its label would produce an "upper bound"
    that no valid input attains.
    """
    name = "nearest_opposite"

    def __init__(self, max_points=None):
        self.max_points = max_points

    def run(self, ctx):
        t0 = time.perf_counter()
        if ctx.X_train_bits is None:
            return InitResult(name=self.name, time_s=time.perf_counter() - t0)
        X = np.asarray(ctx.X_train_bits)
        if self.max_points is not None and len(X) > self.max_points:
            idx = np.asarray(ctx.rng.choice(len(X), self.max_points, replace=False))
            X = X[idx]
        X = (X > 0.5).astype(np.int64)
        return _best_of(ctx, X, self.name, t0=t0)


class RandomValidSampling(Initializer):
    """M random VALID points (a uniformly random level per feature block, so
    every sample satisfies the monotonicity/one-hot constraints by
    construction rather than by rejection). Nearly free at ns-scale
    inference, and surprisingly effective on wide layouts where the
    enumeration cannot reach far."""
    name = "random_sampling"

    def __init__(self, n_restarts=2000, first_witness=False):
        self.n_restarts = n_restarts
        # Return the FIRST flipping draw instead of the closest one. The draws
        # are i.i.d. and unordered, so "first" is an arbitrary sample rather
        # than a cheap one: it saves only the distance evaluation over the
        # flipping subset, and gives away the min over the sample.
        self.first_witness = bool(first_witness)

    def run(self, ctx):
        t0 = time.perf_counter()
        rng = ctx.rng if ctx.rng is not None else np.random.RandomState(0)
        blocks = ctx.layout.blocks
        L = np.empty((self.n_restarts, len(blocks)), dtype=np.int64)
        for b in blocks:
            L[:, b.index] = rng.randint(0, b.n_levels, size=self.n_restarts)
        X = encode_levels(ctx.layout, L)
        if self.first_witness:
            mask = ctx.flips(X)
            if not mask.any():
                return InitResult(name=self.name, n_evaluated=len(X),
                                  time_s=time.perf_counter() - t0)
            i = int(np.argmax(mask))
            return InitResult(name=self.name, x=X[i],
                              distance=ctx.exact_distance(X[i]),
                              n_evaluated=len(X),
                              time_s=time.perf_counter() - t0)
        return _best_of(ctx, X, self.name, t0=t0)


class RadiusBoundedEnumeration(Initializer):
    """
    Enumerate valid points in increasing distance order, up to `cutoff`.

    The one initializer that can certify rather than merely bound:
      * a flip at distance d, with everything cheaper exhausted, means
        d = r* EXACTLY (exact=True) -- the loop can return immediately;
      * exhausting the cutoff with no flip certifies r* > cutoff
        (lower_bound=cutoff).

    Both claims require the enumeration to have been COMPLETE. `max_candidates`
    caps it, and when the cap bites, `truncated=True` is set and neither claim
    is made -- the result degrades to a plain upper bound (or to nothing).
    Silently keeping the "exact" flag under truncation is precisely the kind
    of thing that turns a time-limited answer into a reported-as-proven one.

    Candidates are generated by a best-first walk over per-block moves
    (a heap keyed by exact accumulated cost), so the ordering is by true
    distance and not by an approximation of it.
    """
    name = "radius_enumeration"

    def __init__(self, cutoff, max_candidates=200_000, batch=4096):
        self.cutoff = Fraction(cutoff)
        self.max_candidates = max_candidates
        self.batch = batch

    def run(self, ctx):
        t0 = time.perf_counter()
        layout = ctx.layout
        blocks = layout.blocks
        # Per block, the moves available and their exact costs, cheapest first.
        moves = []
        for b in blocks:
            v0 = ctx.levels0[b.index]
            opts = sorted(
                ((b.cost(v0, v), v) for v in range(b.n_levels) if v != v0),
                key=lambda t: t[0],
            )
            moves.append([(c, v) for c, v in opts if c <= self.cutoff])

        base = tuple(ctx.levels0)
        # Best-first over "which blocks have been moved", keyed by exact cost.
        # `seen` is keyed by the level tuple, so a point reachable two ways is
        # generated once.
        heap = [(Fraction(0), 0, base)]
        seen = {base}
        order = []
        truncated = False
        counter = 1
        while heap:
            cost, _, levels = heapq.heappop(heap)
            order.append((cost, levels))
            if len(order) >= self.max_candidates:
                truncated = bool(heap)
                break
            for bi, opts in enumerate(moves):
                if levels[bi] != base[bi]:
                    continue          # each block is moved at most once
                for c, v in opts:
                    nxt = levels[:bi] + (v,) + levels[bi + 1:]
                    if nxt in seen:
                        continue
                    new_cost = (cost + c) if ctx.norm == "l1" else max(cost, c)
                    if new_cost > self.cutoff:
                        continue
                    seen.add(nxt)
                    heapq.heappush(heap, (new_cost, counter, nxt))
                    counter += 1

        # Evaluate in the generated (increasing-distance) order, in batches,
        # and stop at the first flip -- everything before it was cheaper and
        # did not flip.
        n_eval = 0
        for start in range(0, len(order), self.batch):
            chunk = order[start:start + self.batch]
            X = encode_levels(layout, np.asarray([lv for _, lv in chunk], dtype=np.int64))
            mask = ctx.flips(X)
            n_eval += len(chunk)
            if mask.any():
                i = int(np.argmax(mask))
                x = X[i]
                d = ctx.exact_distance(x)
                assert d == chunk[i][0], (d, chunk[i][0])
                return InitResult(
                    name=self.name, x=x, distance=d, exact=not truncated,
                    n_evaluated=n_eval, truncated=truncated,
                    time_s=time.perf_counter() - t0,
                )
        return InitResult(
            name=self.name,
            lower_bound=None if truncated else self.cutoff,
            n_evaluated=n_eval, truncated=truncated,
            time_s=time.perf_counter() - t0,
        )


class GreedyMarginDescent(Initializer):
    """
    Repeatedly apply the single feature move that most decreases the margin
    s_y - max_{c != y} s_c, breaking ties toward the cheapest move. Stop at a
    flip, or when no move improves.

    Numeric features move one bucket at a time (the cheapest granular step,
    which also keeps the walk on the ordinal structure the encoding is for);
    categorical blocks may jump to any other category, since every switch
    costs the same gamma. All moves at a step are evaluated in ONE batch.
    """
    name = "greedy_margin"

    def __init__(self, max_steps=None, criterion="lex"):
        self.max_steps = max_steps
        if criterion not in ("lex", "rate"):
            raise ValueError(f"criterion must be 'lex' or 'rate', got {criterion!r}")
        # "lex"  : minimise (margin, delta_cost) lexicographically. Margin
        #          dominates, so a cost-1.0 binary flip is taken over a
        #          cost-1/9 bucket step whenever it buys one more unit of
        #          integer margin.
        # "rate" : maximise margin gain PER UNIT DISTANCE, the greedy-knapsack
        #          criterion. Same neighbourhood, same flip test, same
        #          stopping rule; only the choice among improving moves
        #          differs, which is what makes the two comparable.
        self.criterion = criterion
        if criterion == "rate":
            self.name = "greedy_rate"

    def _margin(self, ctx, X):
        s = ctx.gatenet.class_scores(X)
        if ctx.target_class is not None:
            # Targeted: how far the best non-target class is above the target.
            tgt = s[:, ctx.target_class].copy()
            rival = s.copy()
            rival[:, ctx.target_class] = np.iinfo(np.int64).min
            return rival.max(axis=1) - tgt
        own = s[:, ctx.pred_class].copy()
        rival = s.copy()
        rival[:, ctx.pred_class] = np.iinfo(np.int64).min
        return own - rival.max(axis=1)

    def run(self, ctx):
        t0 = time.perf_counter()
        layout = ctx.layout
        levels = list(ctx.levels0)
        max_steps = self.max_steps if self.max_steps is not None else 4 * len(layout.blocks)
        n_eval = 0
        cur_margin = int(self._margin(ctx, encode_levels(layout, np.asarray([levels]))[0:1])[0])

        for _ in range(max_steps):
            cand_levels, cand_cost = [], []
            for b in layout.blocks:
                v = levels[b.index]
                targets = ([t for t in (v - 1, v + 1) if 0 <= t < b.n_levels]
                           if b.kind == NUMERIC
                           else [t for t in range(b.n_levels) if t != v])
                for t in targets:
                    nxt = list(levels)
                    nxt[b.index] = t
                    cand_levels.append(nxt)
                    cand_cost.append(b.cost(ctx.levels0[b.index], t)
                                     - b.cost(ctx.levels0[b.index], v))
            if not cand_levels:
                break
            X = encode_levels(layout, np.asarray(cand_levels, dtype=np.int64))
            n_eval += len(X)
            flipped = ctx.flips(X)
            if flipped.any():
                return _best_of(ctx, X[flipped], self.name, n_evaluated=n_eval, t0=t0)
            margins = self._margin(ctx, X)
            if self.criterion == "lex":
                best = min(
                    range(len(X)),
                    key=lambda i: (int(margins[i]), cand_cost[i]),
                )
            else:
                # Rank only the strictly improving moves, by gain per unit
                # distance. A move that gains margin at zero or negative cost
                # beats every positive-cost move, so it forms its own tier.
                improving = [i for i in range(len(X))
                             if int(margins[i]) < cur_margin]
                if not improving:
                    break
                def _key(i):
                    gain = cur_margin - int(margins[i])
                    dc = cand_cost[i]
                    if dc <= 0:
                        return (0, dc, -gain)
                    return (1, -Fraction(gain) / Fraction(dc), dc)
                best = min(improving, key=_key)
            if int(margins[best]) >= cur_margin:
                break              # no move improves: a local minimum
            cur_margin = int(margins[best])
            levels = cand_levels[best]

        return InitResult(name=self.name, n_evaluated=n_eval,
                          time_s=time.perf_counter() - t0)


INITIALIZERS = {
    "solver_only": SolverOnly,
    "nearest_opposite": NearestOppositePoint,
    "random_sampling": RandomValidSampling,
    "radius_enumeration": RadiusBoundedEnumeration,
    "greedy_margin": GreedyMarginDescent,
    "greedy_rate": lambda **kw: GreedyMarginDescent(criterion="rate", **kw),
}


def make_initializer(name, **kwargs):
    if name not in INITIALIZERS:
        raise ValueError(
            f"unknown initializer {name!r}; available: {sorted(INITIALIZERS)}"
        )
    return INITIALIZERS[name](**kwargs)


class ChainInitializer(Initializer):
    """Run several initializers and keep the best (smallest) upper bound,
    while preserving any EXACT verdict or lower bound the components
    certified. Used as the default: the enumeration is exact but shallow,
    the greedy walk is deep but heuristic, and they fail on different
    instances.

    `stop_on_found` stops at the first component that returns ANY adversarial
    point rather than only at one that returns an EXACT one. Only
    `radius_enumeration` can ever set `exact`, so without this flag a run that
    the shallow enumeration does not settle pays for every remaining component
    -- the greedy walk and 2000 random samples -- even once a counterexample
    is in hand. Soundness is unaffected either way: Theorem 3 holds for an
    arbitrary budget, so a looser beta can only weaken the reduction, never
    the answer. What it trades is attack time against freezing: the later
    components exist to tighten beta, and a beta that freezes nothing was not
    worth the samples that found it."""

    def __init__(self, initializers, stop_on_found=False):
        self.initializers = list(initializers)
        self.stop_on_found = bool(stop_on_found)
        self.name = "+".join(i.name for i in self.initializers)
        if self.stop_on_found:
            self.name += "|first"

    def run(self, ctx):
        t0 = time.perf_counter()
        best = None
        lower = None
        n_eval = 0
        parts = []
        for init in self.initializers:
            r = init.run(ctx)
            parts.append(r)
            n_eval += r.n_evaluated
            if r.lower_bound is not None and (lower is None or r.lower_bound > lower):
                lower = r.lower_bound
            if r.found and (best is None or r.distance < best.distance):
                best = r
            if r.exact and r.found:
                # Provably r*: nothing cheaper can exist, so stop.
                return InitResult(
                    name=self.name, x=r.x, distance=r.distance, exact=True,
                    lower_bound=lower, n_evaluated=n_eval,
                    time_s=time.perf_counter() - t0,
                )
            if self.stop_on_found and r.found:
                # An upper bound, not a proof: `exact` stays False so the loop
                # still solves M(beta) rather than trusting this distance.
                return InitResult(
                    name=self.name, x=best.x, distance=best.distance,
                    exact=False, lower_bound=lower, n_evaluated=n_eval,
                    truncated=any(p.truncated for p in parts),
                    time_s=time.perf_counter() - t0,
                )
        if best is None:
            return InitResult(name=self.name, lower_bound=lower, n_evaluated=n_eval,
                              truncated=any(p.truncated for p in parts),
                              time_s=time.perf_counter() - t0)
        return InitResult(
            name=self.name, x=best.x, distance=best.distance, exact=False,
            lower_bound=lower, n_evaluated=n_eval,
            truncated=any(p.truncated for p in parts),
            time_s=time.perf_counter() - t0,
        )
