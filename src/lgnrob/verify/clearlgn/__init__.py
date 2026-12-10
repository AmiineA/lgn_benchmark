"""
ClearLGN -- certified layerwise reduction for exact minimal-distance
adversarial search on hardened logic gate networks (Section 4 and
Algorithm 1 of the paper).

ClearLGN is a layer ON TOP of the MILP of Section 3 (robustness/milp_lgn.py),
never a replacement for it: both remain independently runnable so the
ablation ladder can attribute any speedup to a specific component. The
unreduced model is ablation rung 1 and is byte-for-byte the model
robustness/milp_lgn.MilpSearch has always built.

The idea in one paragraph. An upper bound `beta` on the answer is cheap
(any heuristic attack gives one) and constrains the search hard: within
distance `beta` of x^0 most input bits cannot change at all, so most gates
cannot change value either, so they are constants and can be deleted. What
survives is a much smaller circuit with the SAME optimal value
(Theorem 8/thm:sound), and the solver's own verdict on it -- infeasible,
optimal, or timed out -- tells the loop which side of r* the budget landed
on (Algorithm 1, Theorem 14/thm:loop).

Module map
==========
  gate_truth_table.py (package-level)  the 16 operators as truth tables and
      Theorem 8's gate classification -- one scan, not 16 special cases.
  gatenet.py (package-level)           GateNet: solver-agnostic circuit view
      + vectorized numpy forward pass.

  clearlgn/layout.py    FeatureLayout: numeric/categorical blocks unified,
      with EXACT Fraction costs. All budgets and distances are Fractions.
  clearlgn/grid.py      the grid gap eta = 1/lcm(...) of Remark 2, computed
      with fractions.Fraction and math.lcm -- never floats.
  clearlgn/static.py    PART 1, network-level and amortizable: layering,
      cone(g) and supp(g) (Definition 11 -- kept strictly separate, see
      that module), dead-gate removal. Cached per network hash.
  clearlgn/freezing.py  PART 2.1, per instance: Lemma 5 input freezing, and
      the isolated costs c_p(alpha) of Definition 13 for input bits (O(1),
      read straight off Lemma 5).
  clearlgn/parity_uf.py union-find with parity -- the contraction
      bookkeeping (PART 2.4), where a wrong answer looks plausible.
  clearlgn/reduce.py    PARTS 2.2-2.4: certified domains, the exact layer-1
      pair test (Proposition 14 / Corollary 15 incl. the L1 double-flip
      exclusion), the box test above layer 1, Theorem 8, contraction.
  clearlgn/attacks.py   PART 4: heuristic initializers behind one interface.
  clearlgn/loop.py      PART 3: Algorithm 1, all four solver-verdict
      branches, the ablation ladder.
  clearlgn/instrument.py PART 5: the per-instance record and tidy CSV/JSON.

Scope of this pass (Tier A -- cheap and exact)
==============================================
IMPLEMENTED: cone/supp precomputation, dead-gate removal, input freezing,
gate fixing and contraction via the box test, the exact pair-set test of
Proposition 14 / Corollary 15 RESTRICTED TO LAYER 1 (where c_p(alpha) is
O(1) from Lemma 5), the outer loop with all four branches, the
initializers, and the instrumentation.

NOT IMPLEMENTED, by design: pairwise certification via LP or IP relaxations
of S_ell(beta) (Definition 6, escalation levels 2 and 3), and Proposition 14
at layers >= 2 (which needs bounds on c_p(alpha) for GATES, not just bits).
Both slot in behind `reduce.PairSetOracle` without touching anything else --
see that protocol's docstring for exactly where. Nothing in Tier A needs
them: every omitted certificate merely RETAINS a corner in P_g, which
weakens the reduction and can never make it unsound (Remark 12).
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
