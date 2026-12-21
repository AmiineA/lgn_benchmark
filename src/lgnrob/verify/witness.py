"""
Check of a counterexample of an LGN, independent of the encoding and the solver
that found it: a valid input, and a different class under the torch model's own
forward pass.
"""

import numpy as np
import torch


class AdversarialExampleInvalid(Exception):
    pass


def validate_adversarial_example_lgn(xp_bits, pred_class, model, in_dim, numeric_specs,
                                      cat_specs, orig_example, tol=1e-6):
    problems = []
    for feat in numeric_specs:
        seg = xp_bits[feat.start:feat.start + feat.width]
        if feat.encoding == "thermometer":
            ok = any(np.allclose(seg, [1.0] * b + [0.0] * (feat.width - b), atol=tol)
                     for b in range(feat.n_buckets))
        else:
            ok = any(np.allclose(seg, [1.0 if i == b else 0.0 for i in range(feat.width)], atol=tol)
                     for b in range(feat.n_buckets))
        if not ok:
            problems.append(f"numeric '{feat.name}': bits {seg} are not a valid "
                             f"{feat.encoding} encoding")
    for block in cat_specs:
        seg = xp_bits[block.start:block.start + block.length]
        orig_seg = orig_example[block.start:block.start + block.length]
        orig_all_zero = np.all(np.abs(orig_seg) < tol)
        is_onehot = any(np.allclose(seg, [1.0 if i == c else 0.0 for i in range(block.length)], atol=tol)
                        for c in range(block.length))
        is_all_zero = np.all(np.abs(seg) < tol)
        if not (is_onehot or (orig_all_zero and is_all_zero)):
            problems.append(f"categorical '{block.name}': bits {seg} are not valid one-hot")

    with torch.no_grad():
        x_t = torch.tensor(xp_bits, dtype=torch.float32).reshape(1, in_dim).round()
        pred_xp = int(model(x_t).argmax(-1).item())
    if pred_xp == pred_class:
        problems.append(f"class did not flip: model predicts class {pred_xp}, "
                         f"same as the original point's class {pred_class}")

    if problems:
        raise AdversarialExampleInvalid(
            "solver returned an invalid/non-flipping adversarial example:\n  "
            + "\n  ".join(problems) + f"\n  xp={xp_bits.tolist()}"
        )
