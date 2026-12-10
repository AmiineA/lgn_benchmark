"""
The LGN-versus-ReLU comparison: paired JSON, histograms, and a LaTeX table.

This is the artifact the benchmark exists to produce. It pairs, per attacked
point, the exact discrete `r*` and the Gurobi solve time of

    the LGN MILP   (lgn_benchmark/lgn_sat_vs_milp_on_datasets/*.json)
    the ReLU MILP  (this repo's results/, OMLT + Gurobi)

on the SAME test rows, the SAME discrete input space, the SAME weighted
metric and the SAME solver settings.

WHICH TIME IS COMPARED, and why it is not the obvious one. Both sides record
several timers. We pair the GUROBI-INTERNAL solve time on each side:

    LGN   milp_lgn.py        perf_counter around `gm.optimize()`
    ReLU  omlt/entrypoint.py perf_counter around `gm.optimize()`

`gm` is the raw gurobipy model on both sides (ours via Pyomo's
`gurobi_persistent`), so neither measurement contains any modelling-layer
work -- no LP file is written, nothing is parsed back. The LGN files' own
`search_time_s` is NOT used: it additionally contains that side's model
construction, so pairing it against our `t_solve` would charge one family for
build time and not the other.

Gurobi's deterministic `Work` is reported for the ReLU side wherever it is
available. It is the better cost metric -- machine-independent, immune to the
scheduling noise WSL2 adds to every wall clock -- but the committed LGN runs
predate its capture, so it cannot yet be paired. It is reported alone, clearly
labelled, rather than silently omitted or silently compared against nothing.

OUTPUT SHAPE mirrors lgn_benchmark's own paired files (`{"models": {name:
{...}}}` with a `per_sample` list), so the same downstream tooling reads both.

    python runners/compare_lgn.py                 # everything available
    python runners/compare_lgn.py --no-plots      # JSON + LaTeX only
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common import reference  # noqa: E402
from runners.report import fresh, load_cells  # noqa: E402

# Every figure, table and paired JSON lands here -- one place to look, and
# nothing a reader needs is left only in a terminal.
OUT_ROOT = REPO_ROOT / "plots"


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------

def _pctl(values: list[float], q: float) -> float | None:
    """The q-th percentile by nearest-rank, which needs no interpolation
    convention and is therefore reproducible across numpy/statistics
    versions. Returns None on an empty sample rather than raising."""
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return None
    k = max(1, min(len(xs), int(round(q / 100.0 * len(xs) + 0.5))))
    return float(xs[k - 1])


def _stats(values: list[float]) -> dict:
    xs = [v for v in values if v is not None]
    if not xs:
        return {"n": 0, "median": None, "p90": None, "mean": None,
                "std": None, "min": None, "max": None}
    return {
        "n": len(xs),
        "median": float(statistics.median(xs)),
        "p90": _pctl(xs, 90),
        "mean": float(statistics.fmean(xs)),
        "std": float(statistics.pstdev(xs)) if len(xs) > 1 else 0.0,
        "min": float(min(xs)),
        "max": float(max(xs)),
    }


# ---------------------------------------------------------------------------
# pairing
# ---------------------------------------------------------------------------

def relu_cells_for(cells, dataset: str, norm: str, seed: int):
    """Fresh, aligned, non-matched OMLT cells for one (dataset, norm),
    restricted to the dataset's three REPORTED rungs.

    `fresh()` has already dropped the unreported rungs, but the filter is
    repeated here rather than assumed: this module is what a reader points at
    to ask "which sizes are in this table", and the answer should be visible
    in it.
    """
    from common import config as _config
    try:
        reported = set(_config.reported_rungs(dataset))
    except KeyError:
        reported = None
    out = []
    for c in fresh(cells):
        if reported is not None and c.arch not in reported:
            continue
        if c.backend != "omlt" or c.matched:
            continue
        if c.dataset != dataset or c.norm != norm or c.seed != seed:
            continue
        if not c.summary.get("aligned_to_lgn"):
            # Without alignment the two sides attacked different rows, so a
            # per-point pairing is not available. Ledger B-12/B-13.
            continue
        out.append(c)
    return sorted(out, key=lambda c: c.arch)


def build_multi(dataset: str, norm: str, seed: int, cells,
                refs: list, min_shared: int = 20) -> dict | None:
    """EVERY LGN checkpoint and every ReLU rung in one record, over the rows
    all of them attacked.

    Whether this is possible is a property of the dataset, not of the models.
    Each committed LGN run drew 100 points with `rng.choice(correct_idx, 100)`;
    the checkpoints' correctly-classified sets overlap almost entirely (on
    adult, any two share at least 10258 of 15060 rows), but the SAMPLES
    collide only as often as chance allows. Drawing 100 from wdbc's ~110
    correct rows forces ~92 in common; drawing 100 from adult's ~12700 gives
    ~1. So this mode works on breast_cancer/diabetes/wdbc and not on adult,
    which falls back to one record per checkpoint.

    Returns None when the shared set is too small to support a median.
    """
    relu = relu_cells_for(cells, dataset, norm, seed)
    if not relu or len(refs) < 2:
        return None

    point_sets = [set(r.test_indices) for r in refs]
    point_sets += [{c.instances[r.instance_id].sample_index
                    for r in c.results if r.instance_id in c.instances}
                   for c in relu]
    shared = set.intersection(*point_sets)
    if len(shared) < min_shared:
        return None

    models: dict[str, dict] = {}
    for ref in sorted(refs, key=lambda r: r.k):
        per_sample = [{
            "test_index": idx,
            "robust": ref.distances.get(idx) is None,
            "distance": ref.distances.get(idx),
            "solve_time_s": ref.solve_time_s.get(idx),
            "search_time_s": ref.search_time_s.get(idx),
            "n_binary_vars": ref.n_binary_vars_per_sample.get(idx),
            "gurobi_work": None,
        } for idx in ref.test_indices]
        models[f"lgn_l{ref.l}_k{ref.k}"] = {
            "family": "lgn", "size": ref.k, "arch": f"l{ref.l}_k{ref.k}",
            "source": str(ref.path),
            "test_accuracy": (ref.n_correct / ref.n_total) if ref.n_total else None,
            "n_correct": ref.n_correct, "n_total": ref.n_total,
            "distance": _stats([p["distance"] for p in per_sample]),
            "solve_time_s": _stats([p["solve_time_s"] for p in per_sample]),
            "gurobi_work": _stats([]),
            "n_robust": sum(1 for p in per_sample if p["robust"]),
            "per_sample": per_sample,
        }
    for c in relu:
        models[f"relu_{c.arch}"] = _relu_model(c)

    return {
        "dataset": dataset, "norm": norm, "seed": seed,
        "lgn_checkpoint": "all",
        "metric": "weighted discrete distance (common/distance.py)",
        "timing_field": "solve_time_s = perf_counter around gm.optimize() on "
                        "both sides; no modelling layer inside the measured region",
        "work_available": {"lgn": False, "relu": True},
        "n_shared_points": len(shared),
        "shared_test_indices": sorted(shared),
        "models": models,
    }


def _relu_model(c) -> dict:
    per_sample = []
    for r in c.results:
        inst = c.instances.get(r.instance_id)
        if inst is None:
            continue
        per_sample.append({
            "test_index": inst.sample_index,
            "robust": r.status == "infeasible",
            "distance": r.objective,
            "solve_time_s": r.timings.t_solve,
            "gurobi_runtime_s": r.timings.t_solve_self_reported,
            "gurobi_work": r.solver_stats.gurobi_work,
            "n_binary_vars": r.model_stats.n_binary_vars,
            "n_nodes": r.solver_stats.n_nodes,
            "validated": r.validated,
        })
    per_sample.sort(key=lambda p: p["test_index"])
    return {
        "family": "relu", "size": c.arch, "arch": c.arch,
        "source": str(c.summary.get("model_id", ""))[:12],
        "test_accuracy": c.summary.get("test_accuracy"),
        "distance": _stats([p["distance"] for p in per_sample]),
        "solve_time_s": _stats([p["solve_time_s"] for p in per_sample]),
        "gurobi_work": _stats([p["gurobi_work"] for p in per_sample]),
        "n_robust": sum(1 for p in per_sample if p["robust"]),
        "n_validated": sum(1 for p in per_sample if p["validated"]),
        "skipped_incorrect": c.summary.get("skipped_incorrect", []),
        "per_sample": per_sample,
    }


def build_pair(dataset: str, norm: str, seed: int, cells,
               ref: "reference.LgnReference") -> dict | None:
    """One paired record: ONE LGN checkpoint against every ReLU rung aligned
    to it.

    Grouping by checkpoint is forced by how the LGN campaign sampled. Each
    committed run drew its 100 points from its OWN model's correctly-classified
    set, so the checkpoints attack essentially disjoint rows -- measured on
    adult/L1, |k58 ∩ k116| = 0 and |k116 ∩ k348| = 2. There is no point set
    shared by all of them, so a single record spanning every checkpoint would
    always intersect to nothing. What IS shared is one checkpoint's rows with
    the ReLU runs replaying that checkpoint's list (94-97 of 100 here, the
    remainder being rows the ReLU model misclassifies -- ledger B-13).
    """
    relu = relu_cells_for(cells, dataset, norm, seed)
    ref_points = set(ref.test_indices)
    # Pair only ReLU cells that replayed THIS checkpoint's list. The summary
    # records which one it was, so this is read rather than guessed from row
    # overlap -- two checkpoints could in principle share rows by chance, and
    # a pairing built on coincidence is not a pairing.
    kept = []
    for c in relu:
        declared = (c.summary.get("lgn_reference") or {}).get("model")
        if declared and declared != ref.model_name:
            continue
        pts = {c.instances[r.instance_id].sample_index
               for r in c.results if r.instance_id in c.instances}
        if pts & ref_points:
            kept.append(c)
    if not kept:
        return None
    relu = kept

    models: dict[str, dict] = {}
    per_sample = []
    for idx in ref.test_indices:
        d = ref.distances.get(idx)
        per_sample.append({
            "test_index": idx,
            "robust": d is None,
            "distance": d,
            "solve_time_s": ref.solve_time_s.get(idx),
            "search_time_s": ref.search_time_s.get(idx),
            "n_binary_vars": ref.n_binary_vars_per_sample.get(idx),
            "gurobi_work": None,   # not captured by the committed runs
        })
    models[f"lgn_l{ref.l}_k{ref.k}"] = {
        "family": "lgn", "size": ref.k, "arch": f"l{ref.l}_k{ref.k}",
        "source": str(ref.path),
        # The reference run records how many test rows this checkpoint got
        # right, which IS its test accuracy on the same split the ReLU models
        # are scored on -- so the two families' accuracy columns are
        # commensurable even though everything else about them is not.
        "test_accuracy": (ref.n_correct / ref.n_total) if ref.n_total else None,
        "n_correct": ref.n_correct, "n_total": ref.n_total,
        "distance": _stats([p["distance"] for p in per_sample]),
        "solve_time_s": _stats([p["solve_time_s"] for p in per_sample]),
        "gurobi_work": _stats([]),
        "n_robust": sum(1 for p in per_sample if p["robust"]),
        "per_sample": per_sample,
    }

    for c in relu:
        per_sample = []
        for r in c.results:
            inst = c.instances.get(r.instance_id)
            if inst is None:
                continue
            per_sample.append({
                "test_index": inst.sample_index,
                "robust": r.status == "infeasible",
                "distance": r.objective,
                "solve_time_s": r.timings.t_solve,
                "gurobi_runtime_s": r.timings.t_solve_self_reported,
                "gurobi_work": r.solver_stats.gurobi_work,
                "n_binary_vars": r.model_stats.n_binary_vars,
                "n_nodes": r.solver_stats.n_nodes,
                "validated": r.validated,
            })
        per_sample.sort(key=lambda p: p["test_index"])
        models[f"relu_{c.arch}"] = {
            "family": "relu", "size": c.arch, "arch": c.arch,
            "source": str(c.summary.get("model_id", ""))[:12],
            "test_accuracy": c.summary.get("test_accuracy"),
            "distance": _stats([p["distance"] for p in per_sample]),
            "solve_time_s": _stats([p["solve_time_s"] for p in per_sample]),
            "gurobi_work": _stats([p["gurobi_work"] for p in per_sample]),
            "n_robust": sum(1 for p in per_sample if p["robust"]),
            "n_validated": sum(1 for p in per_sample if p["validated"]),
            "skipped_incorrect": c.summary.get("skipped_incorrect", []),
            "per_sample": per_sample,
        }

    # The shared point set: only rows every model in the record attacked. A
    # median taken over different point sets per model is not a comparison,
    # so the intersection is computed once and recorded on the file.
    index_sets = [{p["test_index"] for p in m["per_sample"]} for m in models.values()]
    shared = sorted(set.intersection(*index_sets)) if index_sets else []

    return {
        "dataset": dataset, "norm": norm, "seed": seed,
        "lgn_checkpoint": f"lgn_l{ref.l}_k{ref.k}",
        "metric": "weighted discrete distance (common/distance.py)",
        "timing_field": "solve_time_s = perf_counter around gm.optimize() on "
                        "both sides; no modelling layer inside the measured region",
        "work_available": {"lgn": False, "relu": True},
        "n_shared_points": len(shared),
        "shared_test_indices": shared,
        "models": models,
    }


def restrict_to_shared(record: dict) -> dict:
    """Per-model stats recomputed over the SHARED points only.

    Kept separate from the full-sample stats rather than overwriting them, so
    a reader can see both what each model achieved on its own points and what
    the like-for-like subset says.
    """
    shared = set(record["shared_test_indices"])
    for m in record["models"].values():
        sub = [p for p in m["per_sample"] if p["test_index"] in shared]
        m["shared"] = {
            "n": len(sub),
            "distance": _stats([p["distance"] for p in sub]),
            "solve_time_s": _stats([p["solve_time_s"] for p in sub]),
            "gurobi_work": _stats([p.get("gurobi_work") for p in sub]),
        }
    return record


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------

def plot_record(record: dict, out_dir: Path, stem: str) -> list[Path]:
    """Two figures: attack-distance and Gurobi solve-time distributions, one
    panel per model, shared bins so the panels are directly comparable."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("  [skip] matplotlib not installed; no figures")
        return []

    ds, norm = record["dataset"], record["norm"]
    shared = set(record["shared_test_indices"])
    # Same ordering as the tables: LGN first, then rungs in LADDER order. A
    # string sort puts relu_16 above relu_4 and the panels read as a scaling
    # curve running backwards.
    names = [n for n, _ in sorted(record["models"].items(), key=_row_order)]
    written = []

    for field, label, logx, fname in (
        ("distance", f"minimal {norm} attack distance $r^\\star$", False, "hist"),
        ("solve_time_s", "Gurobi solve time (s)", True, "search_time_hist"),
    ):
        series = {}
        for name in names:   # insertion order == _row_order
            vals = [p[field] for p in record["models"][name]["per_sample"]
                    if p["test_index"] in shared and p.get(field) is not None]
            if vals:
                series[name] = vals
        if not series:
            continue

        allv = [v for vs in series.values() for v in vs]
        if logx:
            lo = max(min(allv), 1e-6)
            bins = np.logspace(np.log10(lo), np.log10(max(allv) * 1.05), 30)
        else:
            bins = np.linspace(min(allv), max(allv) * 1.05, 30)

        n = len(series)
        fig, axes = plt.subplots(n, 1, figsize=(7.2, 1.9 * n + 0.8),
                                 sharex=True, squeeze=False)
        for ax, (name, vals) in zip(axes[:, 0], series.items()):
            is_lgn = record["models"][name]["family"] == "lgn"
            ax.hist(vals, bins=bins, color="#4C72B0" if is_lgn else "#DD8452",
                    edgecolor="white", linewidth=0.5)
            med = statistics.median(vals)
            ax.axvline(med, color="black", linestyle="--", linewidth=1.2)
            p90 = _pctl(vals, 90)
            ax.set_ylabel(name, fontsize=8)
            ax.text(0.985, 0.90,
                    f"median {med:.4g}   p90 {p90:.4g}   n={len(vals)}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9))
            if logx:
                ax.set_xscale("log")
        axes[-1, 0].set_xlabel(label)
        fig.suptitle(f"{ds} · {norm} · {record['lgn_checkpoint']} vs ReLU "
                     f"({len(shared)} shared points)", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        p = out_dir / f"{stem}_{fname}.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(p)
    return written


# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------

def latex_table(records: list[dict]) -> str:
    """One row per model (LGN checkpoints then ReLU rungs), median and p90 of
    both the robustness and the Gurobi solve time, over the shared points."""
    lines = [
        "% Generated by runners/compare_lgn.py -- do not edit by hand.",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{@{}llrrrrrr@{}}",
        "\\toprule",
        "\\textbf{dataset} & \\textbf{model} & \\textbf{acc.} & \\textbf{$n$} "
        "& \\multicolumn{2}{c}{\\textbf{$r^\\star$}} "
        "& \\multicolumn{2}{c}{\\textbf{Gurobi solve time (s)}} \\\\",
        "\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
        " & & & & median & p90 & median & p90 \\\\",
        "\\midrule",
    ]
    for rec in records:
        ds, norm = rec["dataset"], rec["norm"]
        items = sorted(rec["models"].items(), key=_row_order)
        first = True
        for name, m in items:
            s = m["shared"]
            d, t = s["distance"], s["solve_time_s"]
            head = f"{ds} ({norm})" if first else ""
            first = False
            acc = m.get("test_accuracy")
            lines.append(
                f"{head} & \\texttt{{{name.replace('_', chr(92) + '_')}}} "
                f"& {'---' if acc is None else format(acc, '.4f')} & {s['n']} "
                f"& {_tex(d['median'])} & {_tex(d['p90'])} "
                f"& {_tex(t['median'], 4)} & {_tex(t['p90'], 4)} \\\\")
        lines.append("\\midrule")
    if lines[-1] == "\\midrule":
        lines.pop()
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Test accuracy, exact discrete robustness $r^\\star$ and Gurobi "
        "solve time, LGN versus ReLU, over the points both families attacked and "
        "both classify correctly. Accuracy is over the full test split, not the "
        "attacked subset. Both timings wrap \\texttt{gm.optimize()} on the raw "
        "gurobipy model, so neither contains modelling-layer work.}",
        "\\label{tab:lgn-vs-relu}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def _tex(v, places: int = 3) -> str:
    return "---" if v is None else f"{v:.{places}f}"


def _row_order(item):
    """LGN checkpoints first, then ReLU rungs in LADDER order.

    Sorting the rung labels as strings puts '16' before '4', which reads as a
    scaling curve that goes backwards.
    """
    from models.train_relu import LADDER
    ladder = list(LADDER)
    name, m = item
    if m["family"] == "lgn":
        return (0, int(m["size"]), "")
    arch = str(m["size"])
    return (1, ladder.index(arch) if arch in ladder else len(ladder), arch)


def markdown_table(records: list[dict]) -> str:
    out = ["| dataset | model | acc | n | median r* | p90 r* | median t_solve | p90 t_solve |",
           "|---|---|---|---|---|---|---|---|"]
    for rec in records:
        items = sorted(rec["models"].items(), key=_row_order)
        for name, m in items:
            s = m["shared"]
            d, t = s["distance"], s["solve_time_s"]
            acc = m.get("test_accuracy")
            out.append(
                f"| {rec['dataset']} ({rec['norm']}) | `{name}` "
                f"| {'---' if acc is None else format(acc, '.4f')} | {s['n']} "
                f"| {_tex(d['median'])} | {_tex(d['p90'])} "
                f"| {_tex(t['median'], 4)} | {_tex(t['p90'], 4)} |")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(OUT_ROOT))
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cells = load_cells()

    records = []
    # Only the (dataset, norm) pairs the committed LGN campaign actually
    # covers; asking for the other norm returns nothing rather than silently
    # substituting. Ledger B-12.
    skipped: list[str] = []
    for dataset in ("adult", "breast_cancer", "diabetes", "wdbc"):
        for norm in ("L1", "Linf"):
            refs = [r for r in reference.available(dataset)
                    if r.norm == norm and r.sample_seed == args.seed
                    and reference.stale_reason(r, 10) is None]

            # Preferred: every LGN size in ONE table, over the rows they all
            # attacked. Possible wherever the checkpoints' 100-point samples
            # collide enough -- see build_multi.
            multi = build_multi(dataset, norm, args.seed, cells, refs)
            if multi is not None:
                multi = restrict_to_shared(multi)
                records.append(multi)
                stem = f"{dataset}_{norm}_allk_seed{args.seed}"
                (out_dir / f"{stem}.json").write_text(
                    json.dumps(multi, indent=1, sort_keys=False))
                print(f"wrote {out_dir/(stem+'.json')}  "
                      f"({len(multi['models'])} models incl. all "
                      f"{len(refs)} LGN sizes, {multi['n_shared_points']} shared points)")
                if not args.no_plots:
                    for f in plot_record(multi, out_dir, stem):
                        print(f"wrote {f}")
                continue

            # Say WHICH reason. "no combined table" has two quite different
            # causes and quoting the wrong one sends the reader to fix the
            # wrong thing.
            if len(refs) > 1:
                if not relu_cells_for(cells, dataset, norm, args.seed):
                    skipped.append(
                        f"{dataset}/{norm}: no ReLU results yet -- run the OMLT "
                        f"sweep for this dataset/norm")
                else:
                    n_lgn = len(set.intersection(*[set(r.test_indices) for r in refs]))
                    skipped.append(
                        f"{dataset}/{norm}: the {len(refs)} LGN checkpoints share "
                        f"only {n_lgn} sampled rows, too few for one combined "
                        f"table. Their correctly-classified sets DO overlap; it "
                        f"is the 100-point draws that miss each other, because "
                        f"the test split is far larger than 100. Falling back to "
                        f"one table per checkpoint")
            for ref in sorted(refs, key=lambda r: r.k):
                rec = build_pair(dataset, norm, args.seed, cells, ref)
                if rec is None:
                    skipped.append(
                        f"{dataset}/{norm}/lgn_l{ref.l}_k{ref.k}: no ReLU cell "
                        f"is aligned to this checkpoint's point list")
                    continue
                rec = restrict_to_shared(rec)
                records.append(rec)
                stem = f"{dataset}_{norm}_l{ref.l}_k{ref.k}_seed{args.seed}"
                path = out_dir / f"{stem}.json"
                path.write_text(json.dumps(rec, indent=1, sort_keys=False))
                print(f"wrote {path}  ({len(rec['models'])} models, "
                      f"{rec['n_shared_points']} shared points)")
                if not args.no_plots:
                    for f in plot_record(rec, out_dir, stem):
                        print(f"wrote {f}")

    if skipped:
        print("\nnot paired (each LGN checkpoint sampled its own points, so a "
              "ReLU run must replay that checkpoint's list):")
        for s in skipped:
            print(f"  - {s}")

    if not records:
        print("No paired (LGN, ReLU) cells found. Run the OMLT sweep on a "
              "dataset/norm the committed LGN campaign covers:\n"
              "  adult/breast_cancer/diabetes -> L1,  wdbc -> Linf")
        return 1

    (out_dir / "summary.tex").write_text(latex_table(records))
    (out_dir / "summary.md").write_text(markdown_table(records))
    print(f"wrote {out_dir/'summary.tex'}\nwrote {out_dir/'summary.md'}")
    print()
    print(markdown_table(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
