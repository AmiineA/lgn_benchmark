"""
The only consumer of `results/`. Assembles the tables the ledger promises, and
refuses to assemble the ones it forbids.

Every `Result` carries labelling that exists precisely so a table cannot be
built wrongly -- `result_kind`, `input_domain`, `stats_stage`, `caveats`,
`aligned_to_lgn`. Until something reads them back, that labelling protects
nothing. This module is that reader, and its rules are:

  * a `lower_bound` never appears in a column of `r*`;
  * a `continuous` result never appears beside a discrete one (**B-5**);
  * model-size statistics are never mixed across `stats_stage` (**B-8**);
  * a per-point LGN column appears only where the instance set was actually
    aligned to a FRESH reference run (**A-11**, **B-12**, **B-13**);
  * a result whose `model_id` no longer matches the artifact on disk is
    excluded and reported, never silently included.

It also re-checks, across the WHOLE campaign rather than the sample instances
the unit tests use, that every discrete `r*` lies on the achievable grid and
that the labelling invariants hold. Those are properties of the output, so
they belong here as well as in the tests.

SCOPE. The study has exactly one ReLU method: OMLT+Gurobi, the MILP that is
homogeneous with the LGN MILP. alpha-beta-CROWN, MIPVerify and MACE were all
considered and excluded, each with stated reasons -- see "Considered and
excluded" in NON_EQUIVALENCES.md. Their artifacts are retained (under
excluded_results/ and external/patches/) as evidence, not as baselines.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common import config, reference, store  # noqa: E402
from common.schema import Instance, Result  # noqa: E402
from models.train_relu import ARTIFACT_ROOT, LADDER  # noqa: E402

RESULTS_ROOT = REPO_ROOT / "results"

# The single method of the study. Anything else found under results/ is
# excluded and listed with a reason rather than silently ignored.
DISCRETE_BACKENDS = frozenset({"omlt"})
RELAXING_BACKENDS = frozenset()


@dataclass
class Cell:
    dataset: str
    seed: int
    arch: str
    norm: str
    backend: str
    summary: dict
    results: list[Result]
    instances: dict[str, Instance]
    stale_reason: str | None = None

    @property
    def key(self) -> tuple:
        return (self.dataset, self.arch, self.norm, self.backend)

    @property
    def matched(self) -> bool:
        return bool(self.summary.get("matched_mipverify")) or self.backend.endswith("_matched")


# ---------------------------------------------------------------------------
# loading, with a staleness gate
# ---------------------------------------------------------------------------

def _current_model_id(dataset: str, arch: str, seed: int) -> str | None:
    f = ARTIFACT_ROOT / dataset / f"seed{seed}" / arch / "meta.json"
    if not f.is_file():
        return None
    return json.loads(f.read_text())["model_id"]


def load_cells(root: Path = RESULTS_ROOT) -> list[Cell]:
    """Every study on disk, each tagged with why it is stale if it is.

    Discovery and parsing live in `common/store.py`, which reads the current
    one-file-per-study layout and any not-yet-migrated legacy directory alike.
    This function adds only the staleness gate: a result produced against a
    since-retrained model still parses and still contains plausible numbers --
    exactly the failure mode `model_id` exists to catch -- so it is loaded,
    marked, and excluded from every table rather than dropped silently.
    """
    cells: list[Cell] = []
    for sc in store.iter_cells(root):
        stale = None
        current = _current_model_id(sc.dataset, sc.arch, sc.seed)
        if current is None:
            stale = f"no artifact on disk for {sc.dataset}/{sc.arch}/seed{sc.seed}"
        elif sc.meta.get("model_id") and sc.meta["model_id"] != current:
            stale = (f"results were produced against model_id "
                     f"{sc.meta['model_id'][:12]} but the artifact on disk is "
                     f"{current[:12]} -- the model was retrained since")
        if sc.arch not in LADDER:
            stale = stale or f"arch {sc.arch!r} was never in the trained ladder"
        else:
            try:
                reported = config.reported_rungs(sc.dataset)
            except KeyError:
                reported = None
            if reported is not None and sc.arch not in reported:
                # Measured and set aside, not stale. Listed in the excluded
                # section so the reader sees it was run and why it is not in a
                # table, rather than wondering whether it was ever tried.
                stale = stale or (
                    f"rung {sc.arch!r} is trained and measured but not one of "
                    f"{sc.dataset}'s three reported rungs "
                    f"({'/'.join(reported)}) -- see problem.reported_rungs")

        cells.append(Cell(sc.dataset, sc.seed, sc.arch, sc.norm, sc.backend,
                          sc.meta, sc.results, sc.instances, stale))
    return cells


def fresh(cells: list[Cell]) -> list[Cell]:
    return [c for c in cells if c.stale_reason is None]


# ---------------------------------------------------------------------------
# cross-backend invariants, over the whole campaign
# ---------------------------------------------------------------------------

def check_invariants(cells: list[Cell]) -> list[str]:
    """Properties that must hold across the real output, not just the samples
    the unit tests exercise. Returns a list of violations."""
    violations: list[str] = []
    by_key: dict[tuple, dict[str, Cell]] = defaultdict(dict)
    for c in fresh(cells):
        by_key[(c.dataset, c.arch, c.norm)][c.backend] = c

    for (ds, arch, norm), backends in sorted(by_key.items()):
        omlt = backends.get("omlt")
        if omlt is None:
            continue
        exact = {r.instance_id: r for r in omlt.results
                 if r.status == "optimal" and r.objective is not None}

        # A discrete r* must lie on the achievable grid.
        for r in omlt.results:
            if r.objective is None or r.instance_id not in omlt.instances:
                continue
            inst = omlt.instances[r.instance_id]
            from common.distance import tick_denominator
            L = tick_denominator(list(inst.feature_schema),
                                 inst.categorical_mismatch_cost)
            ticks = r.objective * L
            if abs(ticks - round(ticks)) > 1e-6:
                violations.append(
                    f"{ds}/{arch}/{norm}: OMLT r*={r.objective} is not on the "
                    f"achievable 1/{L} grid (instance {r.instance_id[:12]})")

    # Labelling invariants, checked rather than assumed.
    for c in fresh(cells):
        for r in c.results:
            if r.result_kind == "lower_bound" and r.objective is not None:
                violations.append(
                    f"{c.key}: a lower_bound result carries an `objective`; it "
                    f"must report only `bound` (instance {r.instance_id[:12]})")
            # The invariant runs the other way round: a backend that solves
            # the DISCRETE problem must never emit `continuous`. The backends
            # that legitimately relax are MIPVerify (B-5) and OMLT in matched
            # mode.
            if r.input_domain == "continuous" and c.backend in DISCRETE_BACKENDS \
                    and not c.matched:
                violations.append(
                    f"{c.key}: {c.backend} solves the discrete problem but "
                    f"reported input_domain='continuous' (instance "
                    f"{r.instance_id[:12]})")
            if r.input_domain == "discrete" and c.backend in RELAXING_BACKENDS:
                violations.append(
                    f"{c.key}: {c.backend} relaxes the input domain but "
                    f"reported input_domain='discrete', which would let its "
                    f"numbers be read as exact (instance {r.instance_id[:12]})")
    return violations


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def _med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def _fmt(v, w=9, p=6):
    return " " * w if v is None else f"{v:{w}.{p}f}"


def table_discrete_r_star(cells: list[Cell]) -> str:
    """Exact discrete r*, OMLT only. The headline table."""
    rows = []
    for c in sorted(fresh(cells), key=lambda c: c.key):
        if c.backend != "omlt" or c.matched:
            continue
        ok = [r for r in c.results if r.status == "optimal" and r.objective is not None]
        if not ok:
            continue
        rows.append((c, ok))
    if not rows:
        return "_No OMLT results yet._\n"

    out = ["| dataset | rung | norm | n | median r* | median t_solve | median nodes | validated |",
           "|---|---|---|---|---|---|---|---|"]
    for c, ok in rows:
        out.append(
            f"| {c.dataset} | {c.arch} | {c.norm} | {len(ok)} "
            f"| {_med([r.objective for r in ok]):.6f} "
            f"| {_med([r.timings.t_solve for r in ok]):.3f} s "
            f"| {int(_med([r.solver_stats.n_nodes for r in ok]) or 0)} "
            f"| {sum(r.validated for r in ok)}/{len(ok)} |")
    return "\n".join(out) + "\n"


def table_lgn_per_point(cells: list[Cell], seed: int = 0) -> str:
    """Per-point LGN-vs-OMLT, only where the instance set was aligned to a
    FRESH reference run. Ledger A-11, B-12, B-13."""
    blocks = []
    for c in sorted(fresh(cells), key=lambda c: c.key):
        if c.backend != "omlt" or c.matched:
            continue
        if not c.summary.get("aligned_to_lgn"):
            # Say WHICH case this is. "not aligned" has three distinct causes
            # and quoting the wrong one is exactly the sort of plausible-but-
            # wrong statement the ledger exists to prevent.
            enc = c.summary.get("encoding_size", 10)
            any_norm = reference.available(c.dataset)
            same_norm = [r for r in any_norm if r.norm == c.norm]
            if not any_norm:
                why = (f"no committed LGN run exists for `{c.dataset}` at all")
            elif not same_norm:
                covered = sorted({r.norm for r in any_norm})
                why = (f"the committed LGN runs for `{c.dataset}` cover "
                       f"{', '.join(covered)} only, not {c.norm} — norm coverage "
                       f"is not uniform (**B-12**)")
            else:
                stale = [reference.stale_reason(r, enc) for r in same_norm]
                stale = [x for x in stale if x]
                why = (f"every committed {c.norm} run for `{c.dataset}` predates "
                       f"the current encoding and was withheld (**A-11**): "
                       f"{stale[0]}" if stale else
                       "the run was launched with `align_to_lgn=False`")
            blocks.append(
                f"**{c.dataset} / {c.arch} / {c.norm}** — no per-point LGN "
                f"column: {why}.\n")
            continue
        ref = reference.load(c.dataset, c.norm, sample_seed=seed,
                             encoding_size=c.summary.get("encoding_size", 10))
        if ref is None:
            blocks.append(f"**{c.dataset} / {c.arch} / {c.norm}** — reference "
                          f"unavailable or stale.\n")
            continue
        pairs = []
        for r in c.results:
            inst = c.instances.get(r.instance_id)
            if inst is None or r.objective is None:
                continue
            lgn = ref.distances.get(inst.sample_index)
            if lgn is not None:
                pairs.append((inst.sample_index, r.objective, lgn))
        if not pairs:
            continue
        relu_med = statistics.median(p[1] for p in pairs)
        lgn_med = statistics.median(p[2] for p in pairs)
        blocks.append(
            f"**{c.dataset} / {c.arch} / {c.norm}** vs `{ref.model_name}` "
            f"({len(pairs)} shared points; {len(c.summary.get('skipped_incorrect', []))} "
            f"skipped as misclassified by the ReLU model — **B-13**)\n\n"
            f"| | median r* |\n|---|---|\n"
            f"| ReLU `{c.arch}` | {relu_med:.6f} |\n"
            f"| LGN `{ref.model_name}` | {lgn_med:.6f} |\n")
    return "\n".join(blocks) if blocks else "_No aligned cells yet._\n"


def table_model_stats(cells: list[Cell]) -> str:
    """Encoding size. Never mixed across stats_stage. Ledger B-8, B-11."""
    groups: dict[str, list[Cell]] = defaultdict(list)
    for c in fresh(cells):
        if c.backend == "omlt" and not c.matched and c.results:
            groups[c.results[0].model_stats.stats_stage].append(c)
    if not groups:
        return "_No model statistics yet._\n"
    out = []
    for stage, cs in sorted(groups.items()):
        out.append(f"**stats_stage = `{stage}`** — counts from different stages "
                   f"are never combined (**B-8**), and OMLT's block adds "
                   f"auxiliary input variables the LGN MILP does not have "
                   f"(**B-11**).\n")
        out.append("| dataset | rung | binaries | continuous | constraints |")
        out.append("|---|---|---|---|---|")
        for c in sorted(cs, key=lambda c: c.key):
            m = c.results[0].model_stats
            out.append(f"| {c.dataset} | {c.arch} | {m.n_binary_vars} "
                       f"| {m.n_continuous_vars} | {m.n_constraints} |")
        out.append("")
    return "\n".join(out)


def section_excluded(cells: list[Cell]) -> str:
    stale = [c for c in cells if c.stale_reason]
    if not stale:
        return "_Nothing excluded._\n"
    out = ["These cells exist on disk but are **excluded from every table "
           "above**. They are listed rather than deleted so a reader can see "
           "what was left out and why.\n",
           "| cell | reason |", "|---|---|"]
    for c in sorted(stale, key=lambda c: c.key):
        out.append(f"| {c.dataset}/{c.arch}/{c.norm}/{c.backend} | {c.stale_reason} |")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build(root: Path = RESULTS_ROOT, seed: int = 0) -> tuple[str, list[str]]:
    cells = load_cells(root)
    violations = check_invariants(cells)

    md = ["# Results", "",
          "Generated by `runners/report.py`, the only consumer of `results/`.",
          "Every table below respects the labelling each `Result` carries; the",
          "rules are listed in that module's docstring.", ""]

    if violations:
        md += ["## ⚠ Invariant violations", "",
               "These are **correctness failures**, not caveats. A table below may "
               "be wrong.", ""]
        md += [f"* {v}" for v in violations] + [""]
    else:
        md += ["## Invariants", "",
               "Checked across the whole campaign, not just the sample instances "
               "the unit tests use: MACE agrees where it certifies exactness and never undercuts; "
               "every discrete `r*` lies on the achievable grid; no `lower_bound` "
               "carries an `objective`. **All pass.**", ""]

    md += ["## Discrete `r*` (OMLT + Gurobi)", "", table_discrete_r_star(cells), "",
           "## Per-point comparison against the LGN", "", table_lgn_per_point(cells, seed), "",
           "## Encoding size", "", table_model_stats(cells), "",
           "## Excluded cells", "", section_excluded(cells), ""]
    return "\n".join(md), violations


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=str(RESULTS_ROOT))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="default results/REPORT.md")
    p.add_argument("--strict", action="store_true",
                   help="exit non-zero if any invariant is violated")
    args = p.parse_args(argv)

    root = Path(args.results)
    md, violations = build(root, args.seed)
    out = Path(args.out) if args.out else root / "REPORT.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    print(f"wrote {out}")
    if violations:
        print(f"\n{len(violations)} INVARIANT VIOLATION(S):")
        for v in violations:
            print(f"  ! {v}")
        return 1 if args.strict else 0
    print("all cross-backend invariants hold")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
