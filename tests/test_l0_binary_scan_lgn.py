"""
LGN counterpart to test_l0_binary_scan.py: attack_l0_lgn(k_scan="binary")
must agree with attack_l0_lgn(k_scan="linear") on a real (untrained --
gate op_ids are already well-defined from random init, no gradient descent
needed for this comparison) LGN gate circuit. Self-contained (builds its
own tiny model) rather than depending on a pre-trained saved_models/
checkpoint, since those are gitignored build artifacts, not guaranteed to
exist in a fresh checkout.
"""

import numpy as np
import torch

from lgn_benchmark.models.lgn import build_lgn
from lgn_benchmark.robustness.lgn_circuit import CachedLgnCircuit, NumericBitSpec
from lgn_benchmark.robustness.variant_b import attack_l0_lgn

_IN_DIM = 8


def _random_circuit(seed):
    torch.manual_seed(seed)
    model = build_lgn(in_dim=_IN_DIM, C=2, k=_IN_DIM, l=2, tau=10.0)
    model.eval()
    # Each input bit is its own independent block (thermometer, n_buckets=2
    # -> width 1), mirroring test_l0_exact.py's one-bit-per-block toy setup.
    numeric_specs = [NumericBitSpec(f"b{i}", start=i, encoding="thermometer", n_buckets=2)
                      for i in range(_IN_DIM)]
    circuit = CachedLgnCircuit(model, _IN_DIM, base_timeout_s=5.0, numeric_specs=numeric_specs)
    return model, circuit, numeric_specs


def _find_attackable_point(model, seed, n_classes=2):
    """First random {0,1}^8 point whose predicted class has at least one
    other class (always true for n_classes=2) -- just needs a real
    pred_class to attack from."""
    rng = np.random.RandomState(seed)
    x = rng.randint(0, 2, size=_IN_DIM).astype(np.float64)
    with torch.no_grad():
        x_t = torch.tensor(x, dtype=torch.float32).round().reshape(1, _IN_DIM)
        pred = int(model(x_t).argmax(-1).item())
    return x, pred


def test_lgn_binary_scan_matches_linear_scan():
    for seed in (0, 1, 2, 3, 4):
        model, circuit, numeric_specs = _random_circuit(seed)
        example, pred_class = _find_attackable_point(model, seed)

        results = {}
        for k_scan in ("linear", "binary"):
            results[k_scan] = attack_l0_lgn(
                circuit, model, _IN_DIM, example, pred_class, n_classes=2,
                numeric_specs=numeric_specs, cat_specs=[],
                max_time=15.0, per_query_timeout=3.0, k_scan=k_scan,
            )

        linear, binary = results["linear"], results["binary"]
        assert linear["outcome"] == binary["outcome"], seed
        assert linear["k"] == binary["k"], seed
        assert linear["exact"] and binary["exact"], seed
        if linear["outcome"] == "flipped":
            assert linear["flip_to_class"] == binary["flip_to_class"], seed
            # NOT asserting binary's n_queries <= linear's here: bisection
            # always probes k=d first, so when the true minimal k is small,
            # linear (which tries k=1 immediately) can use FEWER queries --
            # exactly the "measure before switching the default" nuance
            # attack_l0's docstring documents. test_l0_binary_scan.py's
            # test_binary_scan_matches_linear_scan_larger_d asserts the
            # query-count win for a case constructed so the true k is large.
