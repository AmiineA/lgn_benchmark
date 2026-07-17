"""
Regression tests for the all-zeros categorical block fix: a test row whose
categorical block was never observed during training (tree side:
OneHotEncoder(handle_unknown="ignore") on a train-only split) legitimately
encodes as all-zero -- not a real one-hot category, but an unavoidable input
the model can and does receive. Two failure modes fixed:
  - Variant B's domain constraint must allow "unchanged" for such a block
    (previously: the domain enumeration only had real one-hot patterns, so
    "unchanged" directly contradicted the domain, forcing the solver to
    always count the block as changed).
  - The validators must not reject a PINNED (Variant A) or untouched
    (Variant B, k excludes this block) all-zero block as invalid, but must
    still reject the solver freshly SETTING a block to all-zero when it
    didn't start that way.
"""

import numpy as np
import pytest
import z3

from lgn_benchmark.robustness.tree_verifier import (
    CategoricalBlock, validate_adversarial_example, AdversarialExampleInvalid,
)
from lgn_benchmark.robustness.variant_b import _domain_constraint
from lgn_benchmark.robustness.lgn_circuit import CatBitSpec, validate_adversarial_example_lgn


# ---------------------------------------------------------------------------
# Tree side
# ---------------------------------------------------------------------------

def test_domain_constraint_allows_staying_allzero():
    block = {"kind": "categorical", "length": 3, "orig": [0.0, 0.0, 0.0]}
    raw_vars = [z3.Real(f"x{i}") for i in range(3)]
    s = z3.Solver()
    s.add(_domain_constraint(raw_vars, block))
    s.add(*[raw_vars[i] == 0.0 for i in range(3)])
    assert s.check() == z3.sat


def test_domain_constraint_rejects_moving_to_allzero():
    block = {"kind": "categorical", "length": 3, "orig": [1.0, 0.0, 0.0]}
    raw_vars = [z3.Real(f"x{i}") for i in range(3)]
    s = z3.Solver()
    s.add(_domain_constraint(raw_vars, block))
    s.add(*[raw_vars[i] == 0.0 for i in range(3)])
    assert s.check() == z3.unsat


def test_validator_accepts_pinned_allzero_block():
    block = CategoricalBlock("cat", start=0, length=3)
    xp = np.array([0.0, 0.0, 0.0])
    orig = np.array([0.0, 0.0, 0.0])
    validate_adversarial_example(xp, pred_class=0, predict_fn=lambda x: 1,
                                  numeric_features=[], cat_blocks=[block], orig_example=orig)


def test_validator_rejects_fresh_allzero_block():
    block = CategoricalBlock("cat", start=0, length=3)
    xp = np.array([0.0, 0.0, 0.0])
    orig = np.array([1.0, 0.0, 0.0])
    with pytest.raises(AdversarialExampleInvalid):
        validate_adversarial_example(xp, pred_class=0, predict_fn=lambda x: 1,
                                      numeric_features=[], cat_blocks=[block], orig_example=orig)


def test_validator_still_rejects_invalid_fractional_bits():
    block = CategoricalBlock("cat", start=0, length=3)
    xp = np.array([0.5, 0.5, 0.0])
    orig = np.array([0.0, 0.0, 0.0])
    with pytest.raises(AdversarialExampleInvalid):
        validate_adversarial_example(xp, pred_class=0, predict_fn=lambda x: 1,
                                      numeric_features=[], cat_blocks=[block], orig_example=orig)


# ---------------------------------------------------------------------------
# LGN side (defensive parity -- LGN's own encoders use complete vocabularies,
# so this is not expected to trigger in practice, but the code path exists).
# ---------------------------------------------------------------------------

def test_validator_lgn_accepts_pinned_allzero_block():
    block = CatBitSpec("cat", start=0, length=3)
    xp = np.array([0.0, 0.0, 0.0])
    orig = np.array([0.0, 0.0, 0.0])

    import torch

    class _FlipModel(torch.nn.Module):
        """Always predicts class 1, regardless of input -- a stand-in real
        forward pass for testing the validator's bit-pattern checks in
        isolation from any actual trained model."""
        def forward(self, x):
            return torch.tensor([[0.0, 1.0]])

    validate_adversarial_example_lgn(
        xp, pred_class=0, model=_FlipModel(), in_dim=3,
        numeric_specs=[], cat_specs=[block], orig_example=orig,
    )


def test_validator_lgn_rejects_fresh_allzero_block():
    block = CatBitSpec("cat", start=0, length=3)
    xp = np.array([0.0, 0.0, 0.0])
    orig = np.array([1.0, 0.0, 0.0])

    import torch

    class _FlipModel(torch.nn.Module):
        def forward(self, x):
            return torch.tensor([[0.0, 1.0]])

    from lgn_benchmark.robustness.lgn_circuit import AdversarialExampleInvalid as LgnInvalid
    with pytest.raises(LgnInvalid):
        validate_adversarial_example_lgn(
            xp, pred_class=0, model=_FlipModel(), in_dim=3,
            numeric_specs=[], cat_specs=[block], orig_example=orig,
        )
