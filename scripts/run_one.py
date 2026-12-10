"""
Run one (dataset, arch, norm) sweep through one backend and write Results.

    python runners/run_one.py --dataset diabetes --arch 16 --norm L1 --backend omlt
    python runners/run_one.py --dataset diabetes --arch 16 --norm L1 --limit 5 --solver highs

The runner never imports a backend's dependencies -- it builds a job file,
launches the backend's entrypoint in that backend's own environment, and
validates whatever comes back. A backend whose environment is missing is
SKIPPED with a message, never allowed to block the rest.

Results are written one JSON per instance under
`results/<dataset>/seed<seed>/<arch>/<norm>/<backend>/`, plus a run-level
summary carrying the environment provenance, the LGN reference alignment and
the skipped-point list.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from common import config, provenance, store  # noqa: E402
from common.encoding import DATASETS  # noqa: E402
from models.export import load_canonical  # noqa: E402
from models.train_relu import ARTIFACT_ROOT, LADDER  # noqa: E402
from runners import instances  # noqa: E402

RESULTS_ROOT = REPO_ROOT / "results"

# The single ReLU method of the study. MACE (SMT) and MIPVerify were removed
# from scope -- see "Considered and excluded" in NON_EQUIVALENCES.md.
BACKENDS = {"omlt"}


def run(dataset: str, arch: str, norm: str, backend: str = "omlt", seed: int = 0,
        n_samples: int = 100, limit: int | None = None,
        formulation: str | None = None, solver_name: str = "gurobi",
        warmups: int | None = None, repeats: int | None = None,
        out_root: Path = RESULTS_ROOT,
        lgn_k: int | None = None, pin_cpu: int | None = 0) -> dict:
    """One (dataset, arch, norm) cell of the single ReLU pipeline."""
    from backends.omlt import adapter
    if not adapter.available():
        print(f"[skip] backend {backend!r} is not installed; "
              f"the rest of the harness is unaffected")
        return {"skipped": True, "backend": backend}

    iset = instances.build(dataset, arch, norm, seed=seed, n_samples=n_samples,
                           lgn_k=lgn_k)
    art = load_canonical(dataset, arch, seed)
    onnx_path = ARTIFACT_ROOT / dataset / f"seed{seed}" / arch / "exports" / "model.onnx"
    if not onnx_path.is_file():
        raise FileNotFoundError(
            f"{onnx_path} is missing; run `python models/export.py --all --seed {seed}`")

    env = provenance.capture(str(REPO_ROOT / "external"))
    formulation = formulation or getattr(adapter, "DEFAULT_FORMULATION", None)

    label = backend
    # ONE file per study. `lgn_k` separates runs aligned to different LGN
    # checkpoints: they attacked different rows and are different studies.
    out_path = store.cell_path(out_root, dataset, seed, label, norm, arch, lgn_k)

    todo = iset.instances if limit is None else iset.instances[:limit]
    if not iset.aligned:
        print(f"[note] no LGN reference for ({dataset}, {norm}); points were sampled "
              f"independently, so per-point comparison against the LGN is NOT available")

    cell_results, cell_instances, n_valid, n_failed = [], [], 0, 0
    for i, inst in enumerate(todo, 1):
        if True:
            result = adapter.run(inst, onnx_path, art.payload["coefs"],
                                 art.payload["intercepts"], formulation=formulation,
                                 warmups=warmups, repeats=repeats, env_provenance=env,
                                 solver_name=solver_name, pin_cpu=pin_cpu)
        cell_results.append(result)
        cell_instances.append(inst)
        n_valid += bool(result.validated)
        n_failed += result.status == "error"

        lgn = (iset.lgn_reference.distances.get(inst.sample_index)
               if iset.lgn_reference else None)
        shown = f"r*={_fmt(result.objective)}"
        print(f"  [{i:>3}/{len(todo)}] idx={inst.sample_index:<5} "
              f"{result.status:<9} {shown} "
              f"lgn={_fmt(lgn)} valid={result.validated} "
              f"t_solve={result.timings.t_solve:.3f}s")
        if result.validation_error:
            print(f"        ! {result.validation_error[:300]}")

    summary = {
        "dataset": dataset, "arch": arch, "norm": norm, "backend": label,
        "lgn_k": lgn_k,
        "seed": seed, "formulation": formulation, "solver": solver_name,
        "model_id": art.model_id,
        "discretization_id": art.meta["discretization_id"],
        "test_accuracy": art.meta["test_accuracy"],
        "logit_scale": art.meta["logit_scale"],
        "n_instances": len(todo), "n_validated": n_valid, "n_failed": n_failed,
        "aligned_to_lgn": iset.aligned,
        "lgn_reference": (None if iset.lgn_reference is None else {
            "path": str(iset.lgn_reference.path),
            "model": iset.lgn_reference.model_name,
            "norm": iset.lgn_reference.norm,
            "n_points": len(iset.lgn_reference.test_indices),
        }),
        "skipped_incorrect": iset.skipped_incorrect,
        "pin_cpu": pin_cpu,
        "env": env,
    }
    # A single write replaces the whole study. The previous layout could not
    # do this: `--force` rewrote summary.json but left the earlier run's
    # per-instance files in place, so a re-run against a different point list
    # silently left BOTH sets in the directory (observed: adult/16/L1 holding
    # 192 points for a 94-point run).
    store.save_cell(out_path, summary, cell_results, cell_instances)
    print(f"\n{n_valid}/{len(todo)} validated, {n_failed} errored -> {out_path}")
    return {**summary, "path": str(out_path)}


def _fmt(v):
    return "     -    " if v is None else f"{v:9.6f}"


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    # Not `required=True`: --coverage is a standalone query that needs none
    # of them, and argparse would reject it before we ever got to look.
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--arch", choices=sorted(LADDER))
    p.add_argument("--norm", choices=["L1", "Linf"])
    p.add_argument("--backend", default="omlt", choices=sorted(BACKENDS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-samples", type=int, default=100)
    p.add_argument("--limit", type=int, default=None,
                   help="only the first N instances (smoke runs)")
    p.add_argument("--formulation", default=None,
                   help="OMLT ReLU formulation; default relu_bigm")
    p.add_argument("--solver", default="gurobi", choices=["gurobi", "highs"],
                   help="highs is a verification fallback only -- its timings are "
                        "NOT comparable to the Gurobi-produced LGN reference")
    p.add_argument("--warmups", type=int, default=None)
    p.add_argument("--repeats", type=int, default=None)
    p.add_argument("--pin-cpu", type=int, default=0,
                   help="core every solve is pinned to. Concurrent runs MUST use "
                        "different cores: two runs on one core timeshare it and "
                        "inflate every solve time (measured 2.2x). -1 disables "
                        "pinning entirely.")
    p.add_argument("--lgn-k", type=int, default=None,
                   help="replay THIS committed LGN checkpoint's attacked-point "
                        "list (default: the smallest). Each checkpoint sampled "
                        "its own points, so pairing against k=116 needs a run "
                        "made with --lgn-k 116.")
    p.add_argument("--coverage", action="store_true",
                   help="print which LGN reference runs exist and exit")
    args = p.parse_args(argv)

    if args.coverage:
        from common import reference
        print(json.dumps(reference.coverage_table(), indent=2, sort_keys=True))
        return 0

    missing = [n for n in ("dataset", "arch", "norm") if getattr(args, n) is None]
    if missing:
        p.error("the following arguments are required: "
                + ", ".join(f"--{n}" for n in missing))

    if args.solver == "highs":
        print("[warn] solver=highs is a verification fallback. Correctness "
              "properties still hold, but no timing produced this way is "
              "comparable to the Gurobi-produced LGN reference numbers.")

    run(args.dataset, args.arch, args.norm, backend=args.backend, seed=args.seed,
        n_samples=args.n_samples, limit=args.limit, formulation=args.formulation,
        solver_name=args.solver, warmups=args.warmups, repeats=args.repeats,
        lgn_k=args.lgn_k,
        pin_cpu=None if args.pin_cpu < 0 else args.pin_cpu)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
