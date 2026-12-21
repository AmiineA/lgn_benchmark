"""
Exact robustness radius of an LGN by weighted partial MaxSAT, solved with RC2
(Ignatiev et al., 2019) from PySAT. The problem of encoding.py maps directly:
its clauses are hard, each term of the distance is a unit soft clause, and the
comparison of the two class scores is one hard cardinality constraint, either
compiled to clauses or, by default, left to a SAT solver that propagates such
constraints natively (Gluecard, i.e. Glucose with cardinality constraints).

The time limit covers the solver, not the encoding, as for the MILP.
"""

import threading
import time

from pysat.card import CardEnc, EncType
from pysat.examples.rc2 import RC2, RC2Stratified
from pysat.formula import WCNFPlus

from lgnrob.verify.gatenet import GateNet
from lgnrob.verify.sat.encoding import checked_distance, problem_stats, queries
from lgnrob.verify.sat.result import Clock, record

CARD_ENCODINGS = {"totalizer": EncType.totalizer, "cardnetwork": EncType.cardnetwrk,
                  "seqcounter": EncType.seqcounter, "kmtotalizer": EncType.kmtotalizer,
                  "native": None}


def to_wcnf(P, card):
    F = WCNFPlus()
    F.extend(P.clauses)
    for bits in P.exactly_one:
        F.append(bits)
        F.extend([[-u, -v] for i, u in enumerate(bits) for v in bits[i + 1:]])
    top, copies = P.n_vars, {}           # literal -> its copies, for repetitions
    for score, bound in P.scores:
        lits = []
        for v, k in score.items():
            c = copies.setdefault(v, [v])
            while len(c) < k:
                top += 1
                F.extend([[-top, v], [top, -v]])
                c.append(top)
            lits += c[:k]
        if bound > len(lits):
            F.append([])                 # cannot be reached: no solution
        elif bound > 0 and card == "native":   # sum(l) >= b  <=>  sum(not l) <= len - b
            F.append([[-v for v in lits], len(lits) - bound], is_atmost=True)
        elif bound > 0:
            enc = CardEnc.atleast(lits, bound=bound, top_id=top, encoding=CARD_ENCODINGS[card])
            top = max(top, enc.nv)
            F.extend(enc.clauses)
    for v, w in P.soft:
        F.append([v], weight=w)
    return F


class _Stopped(Exception):
    """The time limit was reached."""


def traced(base):
    """RC2 that notes when its bounds move and how large its cores are."""

    class Traced(base):
        def start(self, t0):
            self.t0, self.lowers, self.uppers = t0, [], []
            self.core_sizes, self.n_calls, self.n_levels = [], 0, 0
            self.late = threading.Event()

        def _call_oracle(self, *a, **k):
            self.n_calls += 1
            out = super()._call_oracle(*a, **k)
            if self.late.is_set():
                raise _Stopped
            return out

        def process_core(self):
            self.core_sizes.append(len(self.core))
            super().process_core()
            self.lowers.append((time.perf_counter() - self.t0, self.cost))

        def compute_(self):
            self.n_levels += 1
            out = super().compute_()
            self.lowers.append((time.perf_counter() - self.t0, self.cost))
            return out

        def finish_level(self):              # stratification: a model of this level
            super().finish_level()
            self.uppers.append((time.perf_counter() - self.t0, self.ubnd))

    return Traced


def _compute(rc2, seconds):
    """(model or None, whether the limit was reached). The interrupt is repeated
    until the SAT call under way returns; RC2 would then go on with its other
    calls, so the first one to end after the limit stops the search."""
    finished = threading.Event()

    def watchdog():
        if finished.wait(max(0.0, seconds)):
            return
        rc2.late.set()
        while not finished.wait(0.05):
            rc2.interrupt()

    thread = threading.Thread(target=watchdog, daemon=True)
    thread.start()
    try:
        m = rc2.compute(expect_interrupt=True)
    except _Stopped:
        m = None
    finally:
        finished.set()
        thread.join()
    return (None, True) if rc2.late.is_set() else (m, False)


def solve_point(model, x, pred, n_classes, numeric_specs, cat_specs, weights,
                time_limit, solver="gc4", card="native", stratified=True, target_class=None,
                gatenet=None):
    """The record (result.py) of one point."""
    clock = Clock()
    net = GateNet.from_torch(model) if gatenet is None else gatenet
    clock.lap("extract_s")
    problems = queries(net, x, pred, n_classes, numeric_specs, cat_specs, weights, target_class)
    formulas = [to_wcnf(P, card) for P in problems]
    cls = traced(RC2Stratified if stratified else RC2)
    solvers = [None if [] in F.hard else
               cls(F, solver=solver, adapt=True, exhaust=True, minz=True) for F in formulas]
    clock.lap("encode_s")
    best, late, runs, D = None, False, [], problems[0].D
    t0 = time.perf_counter()
    try:
        for rc2 in solvers:
            if rc2 is None:
                continue
            rc2.start(t0)
            m, late = _compute(rc2, time_limit - (time.perf_counter() - t0))
            runs.append(rc2)
            if m is not None:
                rc2.uppers.append((time.perf_counter() - t0, rc2.cost))
                if best is None or rc2.cost < best[0]:
                    best = (rc2.cost, [int(v > 0) for v in m[:net.n_inputs]])
            if late:
                break
        clock.lap("solve_s")
        d = None
        if best is not None:
            d = checked_distance(best[1], best[0] / D, model, net, x, pred, numeric_specs,
                                 cat_specs, target_class)
        clock.lap("check_s")
        times = clock.stop()
        single = len(problems) == 1       # else a bound holds for one class only
        # only the bounds reached before the limit are kept
        lowers = [(t, c / D) for r in runs for t, c in r.lowers if t <= time_limit] \
            if single else []
        uppers = [(t, c / D) for r in runs for t, c in r.uppers if t <= time_limit or not late]
        sizes = [s for r in runs for s in r.core_sizes]
        stats = {"n_cores": len(sizes), "core_sizes": sizes[:2000],
                 "n_oracle_calls": sum(r.n_calls for r in runs),
                 "n_levels": sum(r.n_levels for r in runs),
                 "oracle_s": sum(r.oracle_time() for r in runs)}
        for r in runs:
            for k, v in (r.oracle.accum_stats() or {}).items():
                stats[k] = stats.get(k, 0) + v
        size = {**problem_stats(problems[0]), "wcnf_vars": max(F.nv for F in formulas),
                "wcnf_hard": max(len(F.hard) for F in formulas),
                "native_cardinality": max(len(F.atms) for F in formulas)}
    finally:
        for rc2 in solvers:
            if rc2 is not None:
                rc2.delete()
    if late:
        return record("timeout", None, min((c for _, c in uppers), default=None),
                      max((c for _, c in lowers), default=0.0), times, uppers, lowers,
                      size, stats)
    if best is None:
        return record("robust", None, None, None, times, [], lowers, size, stats)
    return record("optimal", d, d, d, times, uppers, lowers, size, stats, witness=best[1])
