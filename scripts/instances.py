"""
Instance construction, aligned to the LGN reference runs.

The choice that matters here: WHICH test rows to attack.

Robustness is only defined over correctly-classified points, and the LGN and
a ReLU network do not classify the same points correctly. Three options, and
only one of them supports per-point comparison:

  (a) re-sample independently with the same seed from the ReLU model's own
      correct set -- gives different points, so nothing can be compared per
      point;
  (b) replay the LGN reference run's exact `test_index` list -- maximal
      overlap, but some of those points the ReLU model gets wrong;
  (c) replay that list, restricted to points the ReLU model ALSO classifies
      correctly, recording the rest as skipped.

(c) is what lgn_benchmark itself does across models
(`sampling.intersect_correctly_classified`), and it is what this module does,
via lgn_benchmark's own `select_sample_indices(correct_idx, ...,
sample_indices=lgn_indices)` -- the same function, called with the reference
list as the explicit override. It returns `(chosen, skipped_incorrect)` and we
record both.

Without a reference run on disk for a (dataset, norm) pair, the fallback is
(a) with the reference seed, and the instances are flagged `aligned=False` so
no downstream table silently claims a per-point comparison it cannot support.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lgnrob.verify.sampling import select_sample_indices  # noqa: E402

from common import config, reference  # noqa: E402
from common.datasets import correct_indices, load_test_split  # noqa: E402
from common.encoding import decode, discretization_id, layout  # noqa: E402
from common.flip import relu_epsilon  # noqa: E402
from common.forward import predict  # noqa: E402
from common.schema import Instance  # noqa: E402
from models.export import load_canonical  # noqa: E402


@dataclass
class InstanceSet:
    dataset: str
    arch: str
    norm: str
    seed: int
    instances: list[Instance]
    # Points the LGN attacked that this ReLU model misclassifies, so they are
    # not eligible. Reported, never silently dropped.
    skipped_incorrect: list[int]
    aligned: bool
    lgn_reference: reference.LgnReference | None

    def __len__(self) -> int:
        return len(self.instances)


def build(dataset: str, arch: str, norm: str, seed: int = 0,
          n_samples: int = 100, encoding_size: int | None = None,
          time_limit_s: float | None = None,
          align_to_lgn: bool = True, lgn_k: int | None = None) -> InstanceSet:
    cfg = config.load()
    encoding_size = encoding_size or int(cfg["problem"]["encoding_size"])
    cat_cost = float(cfg["problem"]["categorical_mismatch_cost"])
    rel_eps = float(cfg["tie_break"]["relu_epsilon_rel"])
    if time_limit_s is None:
        time_limit_s = float(cfg["gurobi"]["time_limit_s"])

    artifact = load_canonical(dataset, arch, seed)
    meta = artifact.meta
    specs = layout(dataset, seed, encoding_size)

    disc_id = discretization_id(dataset, seed, encoding_size)
    if meta["discretization_id"] != disc_id:
        raise RuntimeError(
            f"discretization mismatch for {dataset}/{arch}: the artifact was "
            f"trained against {meta['discretization_id']} but the current "
            f"encoding hashes to {disc_id}. Refusing to run -- this is exactly "
            f"the silent mismatch discretization_id exists to catch.")

    X, y, n_classes = load_test_split(dataset, seed, encoding_size)
    y_pred = predict(artifact.payload["coefs"], artifact.payload["intercepts"], X)
    correct = correct_indices(y, y_pred)

    # `lgn_k` selects WHICH committed LGN checkpoint's point list to replay.
    # It matters because each checkpoint sampled its 100 points from its own
    # model's correctly-classified set, so the checkpoints attack essentially
    # disjoint rows. A ReLU run can therefore only be paired against the one
    # checkpoint it replayed; comparing against a different k needs its own
    # run. Default (None) takes the smallest committed checkpoint.
    ref = (reference.load(dataset, norm, k=lgn_k, sample_seed=seed)
           if align_to_lgn else None)
    if align_to_lgn and lgn_k is not None and ref is None:
        raise RuntimeError(
            f"no fresh committed LGN run for {dataset}/{norm} at k={lgn_k}; "
            f"available: {sorted({r.k for r in reference.available(dataset) if r.norm == norm})}")
    if ref is not None:
        chosen, skipped = select_sample_indices(
            correct, n_samples, seed, sample_indices=ref.test_indices)
        aligned = True
    else:
        chosen, skipped = select_sample_indices(correct, n_samples, seed)
        aligned = False

    # One absolute epsilon per model, derived once from the recorded
    # logit_scale, and written into every Instance so a result can be read
    # without re-opening the model metadata.
    epsilon = relu_epsilon(float(meta["logit_scale"]), rel_eps)

    instances = []
    for idx in chosen:
        bits = np.asarray(X[idx], dtype=np.int8)
        instances.append(Instance(
            dataset_name=dataset, split_seed=seed, encoding_size=encoding_size,
            discretization_id=disc_id, model_id=meta["model_id"],
            sample_index=int(idx),
            x0_encoded=[int(b) for b in bits],
            x0_decoded=[int(v) for v in decode(bits, specs)],
            true_class=int(y[idx]), pred_class=int(y_pred[idx]),
            n_classes=int(n_classes), feature_schema=specs, norm=norm,
            categorical_mismatch_cost=cat_cost,
            tie_delta=epsilon, tie_delta_rel=rel_eps,
            logit_scale=float(meta["logit_scale"]),
            output_convention=meta["output_convention"],
            time_limit_s=time_limit_s,
        ))

    return InstanceSet(dataset=dataset, arch=arch, norm=norm, seed=seed,
                       instances=instances, skipped_incorrect=[int(i) for i in skipped],
                       aligned=aligned, lgn_reference=ref)
