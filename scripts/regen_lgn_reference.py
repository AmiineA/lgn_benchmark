"""
Regenerate the LGN reference on a point set SHARED by every checkpoint size.

Why this exists. The committed campaign
(`lgn_benchmark/lgn_sat_vs_milp_on_datasets/`) attacked each checkpoint on its
own sample: `select_sample_indices` draws 100 rows with
`rng.choice(correct_idx, 100)`, and `correct_idx` differs per model, so the
draws land in different places. That is harmless where the correct set is
small -- on wdbc you draw 100 from ~110 and are forced to share ~92 rows -- and
fatal on adult, where you draw 100 from ~12700 and share **zero**.

To be clear about what is and is not disjoint: the checkpoints'
correctly-classified SETS overlap almost entirely (any two adult checkpoints
agree on at least 10258 of 15060 test rows -- they are all ~84% accurate on the
same split). It is only the 100-row samples that miss each other, and purely by
chance.

So this script does what `sampling.intersect_correctly_classified` exists for:

    1. load every checkpoint for the dataset;
    2. compute each one's correctly-classified indices;
    3. INTERSECT them -- the rows every LGN size gets right;
    4. draw the sample ONCE from that intersection;
    5. solve the MILP for every checkpoint on that one list.

Every size is then measured on identical rows, so their medians are comparable
to each other and a single ReLU run replaying the list is comparable to all of
them at once.

WHAT IS REUSED, NOT REIMPLEMENTED. The solving is `lgn_benchmark`'s own
`compute_rob_milp_lgn` with its own settings; the sampling is its own
`select_sample_indices`; the loading is its own `load_lgn_checkpoint`. This
script contributes the intersection and nothing else -- if it computed a
distance itself, the whole point of the harness would be lost.

The Z3 side is deliberately NOT run: it costs ~10 minutes per checkpoint and
this comparison uses the Gurobi column only.

OUTPUT goes to `lgn_reference_shared/<dataset>/`, never over the committed
files -- those are the evidence behind published numbers and are not ours to
overwrite. `common/reference.py` prefers the shared-point files when present.

    python runners/regen_lgn_reference.py --dataset adult
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from common.reference import LGN_BENCHMARK_ROOT, NORM_TO_OBJECTIVE  # noqa: E402

OUT_ROOT = REPO_ROOT / "lgn_reference_shared"


def _objective_for(dataset: str) -> str:
    """Which norm the committed campaign used for this dataset. Mirrors
    `compare_real_robustness._objective_for` exactly -- L1 everywhere except
    wdbc, whose LGN side does not support L1 (see variant_d's note on the
    adder-tree scalability wall)."""
    return "linf" if dataset == "wdbc" else "l1"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--n-samples", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--time-limit", type=float, default=None)
    p.add_argument("--out", default=str(OUT_ROOT))
    args = p.parse_args(argv)

    # lgn_benchmark's CLIs resolve `saved_models/...` relative to its own root.
    os.chdir(LGN_BENCHMARK_ROOT)

    import torch
    from lgnrob.config_lgn import DEFAULT_ENCODING_SIZE
    from lgnrob.models.lgn import load_lgn_checkpoint
    from lgnrob.verify.milp.lgn_milp import compute_rob_milp_lgn, require_gurobi
    from lgnrob.verify.sampling import (intersect_correctly_classified,
                                                   select_sample_indices)
    sys.path.insert(0, str(LGN_BENCHMARK_ROOT / "scripts"))
    from compare_real_robustness import _load_test_arrays   # noqa: E402

    require_gurobi()

    ckpts = sorted(glob.glob(f"saved_models/{args.dataset}/lgn_*_thermo.pt"))
    if not ckpts:
        print(f"no checkpoints under saved_models/{args.dataset}/")
        return 1

    objective = _objective_for(args.dataset)
    print(f"{args.dataset}: {len(ckpts)} checkpoints, objective={objective}")

    # --- 1..3: every checkpoint's correct set, then the intersection --------
    loaded, correct_by_model = [], {}
    for path in ckpts:
        model, meta = load_lgn_checkpoint(path)
        X_test, y_test, n_classes = _load_test_arrays(
            args.dataset, meta["numeric_encoding"], meta["seed"],
            meta.get("encoding_size") or DEFAULT_ENCODING_SIZE)
        with torch.no_grad():
            preds = model(torch.tensor(X_test, dtype=torch.float32).round()).argmax(-1).numpy()
        correct = np.where(preds == y_test)[0]
        name = f"lgn_l{meta['l']}_k{meta['k']}"
        correct_by_model[name] = correct
        loaded.append((name, path, model, meta, X_test, y_test, n_classes))
        print(f"  {name:<16} correct {len(correct)}/{len(y_test)}")

    common = intersect_correctly_classified(correct_by_model)
    print(f"\n  rows every size classifies correctly: {len(common)}")
    if len(common) < args.n_samples:
        print(f"  (fewer than the {args.n_samples} requested; attacking all of them)")

    # --- 4: draw ONCE, from the intersection --------------------------------
    shared, _ = select_sample_indices(common, args.n_samples, args.seed,
                                      sample_indices=None)
    shared = sorted(int(i) for i in shared)
    print(f"  sampled {len(shared)} shared points (seed {args.seed})\n")

    # --- 5: solve every checkpoint on that one list -------------------------
    out_dir = Path(args.out) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, path, model, meta, X_test, y_test, n_classes in loaded:
        t0 = time.perf_counter()
        summary = compute_rob_milp_lgn(
            args.dataset, model, meta, X_test, y_test, n_classes=n_classes,
            sample_indices=shared, objective=objective,
            time_limit=args.time_limit,
            encoding_size=meta.get("encoding_size") or DEFAULT_ENCODING_SIZE)
        elapsed = time.perf_counter() - t0
        got = [int(e["test_index"]) for e in summary["per_sample"]]
        if got != shared:
            raise RuntimeError(
                f"{name} solved {len(got)} points but not the shared list -- the "
                f"whole point of this script is that every size sees identical "
                f"rows, so a mismatch is fatal rather than a warning")

        record = {
            "dataset": args.dataset,
            "checkpoint": path,
            "l": meta["l"], "k": meta["k"],
            "objective": objective,
            "n_samples_requested": args.n_samples,
            "sample_seed": args.seed,
            "milp_backend": "gurobi",
            # The distinguishing field: these rows were chosen ONCE, from the
            # intersection, so every checkpoint in this directory shares them.
            "shared_points": True,
            "shared_test_indices": shared,
            "n_common_correct": int(len(common)),
            "models": {"gurobi": summary},
        }
        f = out_dir / f"shared_gurobi_l{meta['l']}_k{meta['k']}_{objective}_seed{args.seed}.json"
        f.write_text(json.dumps(record, indent=1))
        written.append(f)
        print(f"  {name:<16} {elapsed:6.1f}s  "
              f"mean_solve={summary.get('search_time_mean_s', float('nan')):.4f}s  "
              f"-> {f.name}")

    print(f"\n{len(written)} files -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
