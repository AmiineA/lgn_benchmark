"""
The model sizes, as a rule rather than a search.

LGN. Depth is fixed at l = 5. Width is tied to the encoded input width:

    small = in_dim        mid = 2 * small        large = 3 * mid  ( = 6 * in_dim )

Tying k to in_dim rather than fixing absolute widths is what makes "small" mean
the same thing on compas (12 bits) and credit_card (62 bits): a network whose
first layer has roughly one gate per input bit, versus one with six times that.
Absolute widths would make the same number a wide model on one dataset and a
starved one on another.

`k = in_dim` always satisfies difflogic's `k * 2 >= in_dim` requirement (each
gate reads two inputs), so no size in this ladder is ever infeasible.

TAU is the one thing searched. `GroupSum` divides the summed class scores by
tau before the softmax, so tau sets how sharp the training signal is. Its
natural scale follows from the architecture: with C = 2 classes, GroupSum sums
k/2 gate outputs per class, and a sum of k/2 roughly independent {0,1} terms
fluctuates on the order of sqrt(k/2). Dividing by that scale is what puts the
logits at O(1), where the softmax is neither saturated nor flat. So
`round(sqrt(k/2))` is the theory-motivated value, and the grid brackets it
across three orders of magnitude rather than trusting it.

Tau does NOT change the network's discrete behaviour: argmax over summed gate
outputs is invariant to a positive rescaling. It is a pure optimisation knob,
which is why it is searched at training time and never appears in
verification.
"""

from __future__ import annotations

import math

L_FIXED = 5

# Multipliers on tau_base(k) = round(sqrt(k/2)), NOT absolute tau values --
# the grid must be centered on the theory value and scale with k, otherwise
# the same 7 numbers get tested whether k is 12 or 480, which brackets
# nothing meaningful once k is large. alpha=1.0 IS the theory value, so it
# never needs folding in separately. Spans two orders of magnitude either
# side so a badly-scaled tau is visible as a collapse at one end rather than
# as a quiet few-point loss.
ALPHA_GRID = (0.1, 1.0, 3.0, 10.0, 33.0, 66.0, 100.0)

# Accuracy at a fixed tau varies run to run (gate connections are random and
# the optimiser is stochastic), and the differences between neighbouring taus
# can be smaller than that variation. Averaging over seeds is what makes the
# argmax mean something.
N_TAU_SEEDS = 10

RUNGS = ("small", "mid", "large")


def _round_up_to_even(k: int) -> int:
    """GroupSum splits its input evenly across C classes and asserts
    `x.shape[-1] % C == 0` at the forward pass -- silently, only when a batch
    actually runs, not at construction. Every dataset here is binary (C=2),
    so k must be even. Rounding UP never
    SHRINKS a rung below what the rule asked for.
    """
    return k if k % 2 == 0 else k + 1


def _max_unique_connections(in_dim: int) -> int:
    """The hard cap on a first LogicLayer's gate count under 'unique'
    connections (build_lgn's fixed mode): each gate reads an UNORDERED pair of
    DISTINCT inputs and no two gates may read the same pair, so the gate count
    cannot exceed C(in_dim, 2). difflogic enforces this with an assertion deep
    in get_unique_connections, not a documented bound, so it is computed here
    rather than discovered by a crash.
    """
    return in_dim * (in_dim - 1) // 2


def k_for(in_dim: int) -> dict[str, int]:
    """The three widths for a dataset of this encoded width.

    The rule is small = in_dim, mid = 2*small, large = 3*mid, then EVERY value
    is (a) rounded up to even, for GroupSum, and (b) capped at
    C(in_dim, 2), the 'unique'-connections limit on the first layer. (b) only
    bites on the narrowest datasets: compas (in_dim=12) asks for large=72
    against a cap of 66, so its large rung is 66, not 72 -- a real
    architectural ceiling, not a free choice, and recorded here rather than
    silently absorbed by a crash 20 minutes into a cluster job.
    """
    cap = _max_unique_connections(in_dim)
    small = _round_up_to_even(min(int(in_dim), cap))
    mid = _round_up_to_even(min(2 * small, cap))
    large = _round_up_to_even(min(3 * mid, cap))
    return {"small": small, "mid": mid, "large": large}


def tau_base(k: int) -> int:
    """round(sqrt(k/2)) -- the scale that puts GroupSum's output at O(1).

    k/2 because GroupSum splits the gates evenly across the C = 2 classes;
    every dataset in this study is binary, so this is exact rather than an
    approximation that would need revisiting for a multiclass dataset.
    """
    return max(1, round(math.sqrt(k / 2.0)))


def tau_grid(k: int) -> list[float]:
    """The bracket, centered on the theory value: alpha * round(sqrt(k/2))
    for each alpha in ALPHA_GRID. alpha=1.0 gives the theory value exactly, so
    it never needs folding in as an extra point -- unlike a fixed absolute
    grid, this one moves with k, which is the whole point: k ranges from 12
    to several hundred across the rungs and datasets here, so a fixed
    absolute bracket would test the same numbers regardless of scale.
    """
    base = float(tau_base(k))
    return sorted(base * alpha for alpha in ALPHA_GRID)


# File names. A trained model is saved as <name>_seed<s>.{pt,json,...}; the
# name alone (no seed) is its label in the selection and result files.

def lgn_name(l: int, k: int, tau: float, seed: int | None = None) -> str:
    name = f"lgn_l{l}_k{k}_tau{tau:g}"
    return name if seed is None else f"{name}_seed{seed}"


def relu_models(entry: dict) -> str:
    """Folder of results/selected_models/ holding the networks of an entry of
    results/selected_relu.json: "relu_es" (early stopping) where it says so."""
    return entry.get("models", "relu")


def relu_name(arch: str, seed: int | None = None) -> str:
    name = f"relu_{arch}"
    return name if seed is None else f"{name}_seed{seed}"
