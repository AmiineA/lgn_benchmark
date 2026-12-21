"""
ClearLGN -- certified layerwise reduction for exact minimal-distance
adversarial search on hardened logic gate networks (the ClearLGN algorithm of
the paper).

ClearLGN is a layer ON TOP of the LGN MILP (verify/milp/lgn_milp.py), never a
replacement for it: both remain independently runnable so the ablation ladder
can attribute any speedup to a specific component. The unreduced model is
ablation rung 1, the plain MILP that lgn_milp.build_milp_model builds.

The idea in one paragraph. An upper bound `beta` on the answer is cheap
(any heuristic attack gives one) and constrains the search hard: within
distance `beta` of x^0 most input bits cannot change at all, so most gates
cannot change value either, so they are constants and can be deleted. What
survives is a much smaller circuit with the SAME optimal value whenever
r* <= beta, and the solver's own verdict on it -- infeasible, optimal, or
timed out -- tells the loop which side of r* the budget landed on.

Module map
==========
  gate_truth_table.py (package-level)  the 16 operators as truth tables and
      the gate classification used for fixing -- one scan, not 16 special cases.
  gatenet.py (package-level)           GateNet: solver-agnostic circuit view
      + vectorized numpy forward pass.

  clearlgn/layout.py    FeatureLayout: numeric/categorical blocks unified,
      with EXACT Fraction costs. All budgets and distances are Fractions.
  clearlgn/grid.py      the grid gap eta = 1/lcm(...): every distance is a
      multiple of it. Computed with fractions.Fraction and math.lcm -- never
      floats.
  clearlgn/static.py    network-level and amortizable: layering, cone(g) and
      supp(g) (kept strictly separate, see that module), dead-gate removal.
      Cached per network hash.
  clearlgn/freezing.py  per instance: input freezing (a bit whose cheapest
      flip costs more than the budget is fixed), and the isolated cost
      c_p(alpha) of every input bit, which is O(1).
  clearlgn/parity_uf.py union-find with parity -- the contraction
      bookkeeping, where a wrong answer looks plausible.
  clearlgn/reduce.py    certified domains, the exact layer-1 pair test
      (including the L1 double-flip exclusion), the box test above layer 1,
      gate fixing, contraction.
  clearlgn/attacks.py   heuristic initializers behind one interface.
  clearlgn/loop.py      the outer loop with its four solver-verdict branches,
      and the ablation ladder.
  clearlgn/instrument.py the per-instance record.

Scope (cheap and exact certificates only)
=========================================
IMPLEMENTED: cone/supp precomputation, dead-gate removal, input freezing,
gate fixing and contraction via the box test, the exact pair-set test
RESTRICTED TO LAYER 1 (where c_p(alpha) is O(1)), the outer loop with all
four branches, the initializers, and the instrumentation.

NOT IMPLEMENTED, by design: pairwise certification via LP or IP relaxations
of the reachable set S_ell(beta), and the pair test at layers >= 2 (which
needs bounds on c_p(alpha) for GATES, not just bits). Both slot in behind
`reduce.PairSetOracle` without touching anything else -- see that protocol's
docstring for exactly where. Nothing here needs them: every omitted
certificate merely RETAINS a corner in P_g, which weakens the reduction and
can never make it unsound.
"""

from lgnrob.verify.clearlgn.grid import grid_gap
from lgnrob.verify.clearlgn.layout import FeatureLayout
from lgnrob.verify.clearlgn.loop import (
    ClearLgnConfig, clearlgn_solve, ABLATION_LEVELS,
)

__all__ = [
    "FeatureLayout", "grid_gap", "ClearLgnConfig", "clearlgn_solve",
    "ABLATION_LEVELS",
]
