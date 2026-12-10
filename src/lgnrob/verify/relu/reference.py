"""
The LGN reference numbers, read from lgn_benchmark's committed runs.

Source: `lgn_benchmark/lgn_sat_vs_milp_on_datasets/<dataset>/
z3_vs_gurobi_l{l}_k{k}_{objective}_seed{seed}.json` -- the paired Z3-versus-
Gurobi campaign. Each file records, per attacked point, the test-split row
index (`test_index`) and the certified minimal distance (`distance`), for one
LGN checkpoint at one norm.

Two things this module is for:

  1. **Point alignment.** The ReLU backends must attack the SAME test rows the
     LGN did, or per-point comparison is meaningless. The reference files carry
     the exact `test_index` list `select_sample_indices(correct_idx, 100,
     seed=0)` produced for each LGN checkpoint, so we replay it rather than
     re-sampling and hoping.
  2. **Cross-checking.** `r*` is a property of the MODEL, so the LGN's value
     and a ReLU network's value are different numbers and must not be asserted
     equal. What the reference gives us is a same-points, same-metric,
     same-solver-settings column to put beside ours -- and a sanity floor: both
     families are solving over the identical discrete input space, so any ReLU
     distance exceeding the maximum achievable distance on that space, or any
     value off the achievable grid, is a bug.

NORM COVERAGE IS NOT UNIFORM, and this constrains what can be compared:

    adult, breast_cancer, diabetes  ->  L1   only
    wdbc                            ->  Linf only

There is no committed LGN run of the other norm for any of these four. A
request for an unavailable (dataset, norm) pair returns None rather than
falling back to the other norm -- silently substituting a norm is exactly the
kind of quiet substitution the ledger exists to prevent.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

# lgn_benchmark lives beside this repo. Overridable for a relocated checkout.
LGN_BENCHMARK_ROOT = Path(os.environ.get(
    "LGN_BENCHMARK_ROOT",
    Path(__file__).resolve().parents[2] / "lgn_benchmark"))

REFERENCE_DIR = LGN_BENCHMARK_ROOT / "lgn_sat_vs_milp_on_datasets"

_FILE_RE = re.compile(
    r"(?:z3_vs_gurobi|shared_gurobi)_l(?P<l>\d+)_k(?P<k>\d+)_"
    r"(?P<objective>l1|linf)_seed(?P<seed>\d+)\.json$")

# Reference runs whose attacked points were drawn ONCE from the intersection of
# every checkpoint's correctly-classified set (runners/regen_lgn_reference.py),
# so all sizes share identical rows. Preferred over the committed per-checkpoint
# campaign wherever both exist, because only the shared-point files let the
# sizes be compared to each other and to one ReLU run at the same time.
SHARED_DIR = Path(__file__).resolve().parents[1] / "lgn_reference_shared"

# lgn_benchmark's objective strings <-> our norm names.
OBJECTIVE_TO_NORM = {"l1": "L1", "linf": "Linf"}
NORM_TO_OBJECTIVE = {v: k for k, v in OBJECTIVE_TO_NORM.items()}


@dataclass(frozen=True)
class LgnReference:
    """One committed LGN run: one checkpoint, one norm, one seed."""

    dataset: str
    l: int
    k: int
    norm: str                       # "L1" | "Linf"
    sample_seed: int
    checkpoint: str
    per_query_timeout: float | None
    n_correct: int
    n_total: int
    # Binary-variable count from the run's own instrumentation. For the LGN
    # MILP this IS the input dimension: its gate variables are continuous and
    # forced integral by the gate constraints, so the only binaries are the
    # input bits (ledger B-2). That makes it a decisive staleness detector --
    # see `stale_reason`.
    n_binary_vars: int | None
    # test_index -> certified minimal distance (None where the point was
    # certified ROBUST, i.e. no adversarial example exists at any distance).
    distances: dict[int, float | None]
    # test_index -> LGN wall-clock for that point, for the timing column.
    search_time_s: dict[int, float]
    # test_index -> the LGN MILP's GUROBI-INTERNAL solve time, i.e. what
    # milp_lgn.py measures with perf_counter around `gm.optimize()`.
    #
    # This, not `search_time_s`, is the number our OMLT `t_solve` is
    # comparable to: both wrap the identical gurobipy call on the raw model,
    # with no modelling-layer work inside the measured region. `search_time_s`
    # additionally contains the LGN side's model construction, so pairing it
    # against our `t_solve` would charge one family for build time and not the
    # other. Ledger A-6.
    solve_time_s: dict[int, float]
    # test_index -> pre-presolve MILP size, for the model-size column.
    n_binary_vars_per_sample: dict[int, int]
    path: Path
    # True when the attacked rows were drawn once from the intersection of
    # every checkpoint's correctly-classified set, so all sizes share them.
    shared_points: bool = False

    @property
    def test_indices(self) -> list[int]:
        """In file order -- the order select_sample_indices produced."""
        return list(self.distances.keys())

    @property
    def model_name(self) -> str:
        return f"lgn_l{self.l}_k{self.k}"


def _parse(path: Path) -> LgnReference:
    record = json.loads(path.read_text())
    m = _FILE_RE.search(path.name)
    if m is None:
        raise ValueError(f"unrecognised reference filename: {path.name}")
    gurobi = record["models"]["gurobi"]
    per_sample = gurobi["per_sample"]

    n_binary_vars = next(
        (e["instrumentation"]["n_binary_vars"] for e in per_sample
         if isinstance(e.get("instrumentation"), dict)
         and e["instrumentation"].get("n_binary_vars") is not None), None)

    distances, times, solve_times, bin_vars = {}, {}, {}, {}
    for entry in per_sample:
        idx = int(entry["test_index"])
        distances[idx] = None if entry["robust"] else float(entry["distance"])
        times[idx] = float(entry["search_time_s"])
        instr = entry.get("instrumentation") or {}
        if instr.get("solve_time_s") is not None:
            solve_times[idx] = float(instr["solve_time_s"])
        if instr.get("n_binary_vars") is not None:
            bin_vars[idx] = int(instr["n_binary_vars"])

    # The Z3 and Gurobi sides of the committed files attack an identical point
    # list; if that ever stopped holding, the file's own point alignment would
    # be ambiguous and we should not silently pick one. The shared-point files
    # carry the Gurobi column only (the Z3 side costs ~10 min per checkpoint
    # and this comparison does not use it), so there is nothing to cross-check.
    if "z3" in record["models"]:
        z3_indices = [int(e["test_index"]) for e in record["models"]["z3"]["per_sample"]]
        if z3_indices != list(distances):
            raise ValueError(
                f"{path.name}: the Z3 and Gurobi sides attack different points, so "
                f"this file has no single canonical point list")

    return LgnReference(
        dataset=record["dataset"], l=int(record["l"]), k=int(record["k"]),
        norm=OBJECTIVE_TO_NORM[record["objective"]],
        sample_seed=int(record["sample_seed"]),
        checkpoint=record["checkpoint"],
        per_query_timeout=record.get("per_query_timeout"),
        n_correct=int(gurobi["n_correct"]), n_total=int(gurobi["n_total"]),
        n_binary_vars=n_binary_vars,
        distances=distances, search_time_s=times, solve_time_s=solve_times,
        n_binary_vars_per_sample=bin_vars, path=path,
        shared_points=bool(record.get("shared_points")),
    )


def stale_reason(ref: "LgnReference", encoding_size: int) -> str | None:
    """Why this reference cannot be compared against the current encoding.

    `lgn_benchmark` is a live sibling repo, not a frozen dependency, and it
    HAS changed mid-project: adult's categorical widths moved from a fixed
    option-list allocation to the train-fit vocabulary, taking `in_dim` from
    112 to 111 and invalidating every distance in the reference runs that
    predated it. Those files still parse perfectly and still contain plausible
    numbers, so nothing about them announces the problem.

    The check that catches it: the LGN MILP's binary variables are exactly the
    input bits (its gate variables are continuous, ledger B-2), so a run's
    recorded `n_binary_vars` must equal the current `in_dim`. If it does not,
    the run was produced against a different encoding and its distances are
    not comparable to anything computed now.
    """
    from common.encoding import DATASETS, in_dim, layout
    if ref.dataset not in DATASETS:
        # compas has committed runs too, but it is the multiclass dataset this
        # project deliberately excludes -- not stale, just out of scope.
        return f"{ref.dataset} is out of scope for this harness"
    if ref.n_binary_vars is None:
        return None            # older files without instrumentation: unknown, not stale
    current = in_dim(layout(ref.dataset, ref.sample_seed, encoding_size))
    if ref.n_binary_vars != current:
        return (f"{ref.path.name} records n_binary_vars={ref.n_binary_vars} but the "
                f"current {ref.dataset} encoding has in_dim={current}; the run "
                f"predates an encoding change in lgn_benchmark and its distances "
                f"are not comparable")
    return None


def available(dataset: str | None = None, prefer_shared: bool = True
              ) -> list[LgnReference]:
    """Every reference run, optionally filtered to one dataset.

    When a (dataset, norm) has shared-point files, they REPLACE the committed
    per-checkpoint runs for that pair rather than joining them: mixing the two
    would put two rows for the same checkpoint in one table, measured on
    different points. The committed runs stay reachable with
    `prefer_shared=False`.
    """
    out = []
    for root, pattern in ((SHARED_DIR, "*/shared_gurobi_*.json"),
                          (REFERENCE_DIR, "*/z3_vs_gurobi_*.json")):
        if not root.is_dir():
            continue
        for path in sorted(root.glob(pattern)):
            if dataset is not None and path.parent.name != dataset:
                continue
            try:
                out.append(_parse(path))
            except (ValueError, KeyError):
                continue

    if prefer_shared:
        shadowed = {(r.dataset, r.norm) for r in out if r.shared_points}
        out = [r for r in out
               if r.shared_points or (r.dataset, r.norm) not in shadowed]
    return out


def load(dataset: str, norm: str, k: int | None = None, l: int = 5,
         sample_seed: int = 0, encoding_size: int = 10,
         allow_stale: bool = False) -> LgnReference | None:
    """The reference run for this (dataset, norm), or None if there is none.

    `k=None` returns the SMALLEST committed checkpoint, which is the one to
    cross-check against first: it is the cheapest to re-solve and the most
    likely to terminate everywhere.

    Returns None rather than substituting the other norm. Coverage is
    L1 for adult/breast_cancer/diabetes and Linf for wdbc, and a caller that
    quietly accepted the wrong norm would produce a plausible, wrong table.
    """
    candidates = [r for r in available(dataset)
                  if r.norm == norm and r.l == l and r.sample_seed == sample_seed
                  and (k is None or r.k == k)]
    if not candidates:
        return None

    if not allow_stale:
        fresh = []
        for r in candidates:
            why = stale_reason(r, encoding_size)
            if why is None:
                fresh.append(r)
            else:
                print(f"[stale reference] {why}")
        if not fresh:
            print(f"[stale reference] every committed LGN run for "
                  f"({dataset}, {norm}) predates the current encoding; "
                  f"per-point comparison is unavailable until they are "
                  f"regenerated")
            return None
        candidates = fresh

    return min(candidates, key=lambda r: r.k)


def covered_norms(dataset: str) -> set[str]:
    return {r.norm for r in available(dataset)}


def coverage_table() -> dict[str, dict[str, list[int]]]:
    """{dataset: {norm: [k, ...]}} -- what actually exists on disk. Printed by
    the runner so a missing pair is visible up front rather than at the point
    a comparison silently has nothing to compare against."""
    table: dict[str, dict[str, list[int]]] = {}
    for ref in available():
        table.setdefault(ref.dataset, {}).setdefault(ref.norm, []).append(ref.k)
    for norms in table.values():
        for ks in norms.values():
            ks.sort()
    return table
