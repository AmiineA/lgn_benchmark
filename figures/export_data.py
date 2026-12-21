#!/usr/bin/env python3
"""
Extract the numbers every figure plots, from results/, into figures/<name>/data.json.

    python figures/export_data.py            # all figures
    python figures/export_data.py tradeoff   # one figure

This is the only step that reads results/ (raw per-point files, git-ignored and
large). Each figures/<name>/plot.py then reads only its own data.json, so a
figure can be restyled, or its numbers edited, without the raw results or a
rerun. See figures/README.md for the figure -> report -> source map.
"""
from __future__ import annotations

import datetime
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

FIG = Path(__file__).resolve().parent
REPO = FIG.parent
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]


def write(name, data, sources):
    data = {"generated": datetime.datetime.now().isoformat(timespec="seconds"),
            "generated_by": "figures/export_data.py", "sources": sources, **data}
    (FIG / name / "data.json").write_text(json.dumps(data, indent=1))
    print(f"wrote figures/{name}/data.json")


# --------------------------------------------------------------------------
# Mechanism study (report/study): Figures 1-2 and Table 4
# --------------------------------------------------------------------------
STUDY_DATASETS = {"adult": "Adult", "credit_card": "Credit Card"}
DEPTH_FIXED = {"relu": 64, "lgn": 256}       # width held fixed in the depth sweep


def _sweep(cells, axis):
    from analyze_study import arch_key
    out = defaultdict(lambda: defaultdict(list))
    for d in cells:
        c = d["cell"]
        if c["group"] != "sweep":
            continue
        _, depth, width = arch_key(c)
        if axis == "depth" and width == DEPTH_FIXED[c["family"]]:
            out[(c["dataset"], d["method"])][depth].append(d)
        if axis == "width" and depth == 3:
            out[(c["dataset"], d["method"])][width].append(d)
    return out


def merged_cells(base, long):
    """The cells of protocol `base`, each replaced by its `long` (600 s) file
    when one exists. A base cell without a long file is kept only if all its
    points were solved: a longer limit cannot change those. MIPVerify cells
    are the exception, since their 600 s cap per point already applied."""
    from analyze_study import load_cells, point_fields
    # the group too: some ReLU networks belong to both families of sweeps
    key = lambda d: (d["cell"]["group"], d["model"], d["method"])      # noqa: E731
    by = {key(d): d for d in load_cells(base)}
    by.update({key(d): d for d in load_cells(long)})
    keep = []
    for d in by.values():
        if (d.get("time_limit_s", 60.0) < 600 and d["method"] != "mipverify" and not
                all(point_fields(d["method"], p)[0] for p in d["points"])):
            print(f"  no {long} file for {d['model']} {d['method']} and it has "
                  f"unsolved points: left out")
            continue
        keep.append(d)
    return keep


def study_time(limit=600.0):
    """Figure fig:time at a 600 s limit. Every time is the method's whole
    search for the point; for MIPVerify that is its bound tightening plus its
    search, both inside one 600 s budget."""
    from analyze_study import point_fields
    cells = merged_cells(None, "t600")
    panels = []
    for ds in STUDY_DATASETS:
        for axis in ("depth", "width"):
            data, series = _sweep(cells, axis), {}
            for m in ("milp", "omlt", "omlt_relaxed", "mipverify"):
                by = data[(ds, m)]
                s = {"x": [], "q25": [], "median": [], "q75": [], "solved_pct": [], "n": []}
                for x in sorted(by):
                    F = [point_fields(m, p) for d in by[x] for p in d["points"]]
                    # MIPVerify: bounds + search (f[2]); a point that hit its
                    # cap while still computing bounds counts at the limit
                    T = [f[2] if m == "mipverify" else f[1] for f in F]
                    q = np.percentile([limit if t is None else min(t, limit) for t in T],
                                      [25, 50, 75])
                    s["x"].append(x)
                    s["q25"].append(float(q[0])); s["median"].append(float(q[1]))
                    s["q75"].append(float(q[2]))
                    s["solved_pct"].append(100 * sum(f[0] for f in F) / len(F))
                    s["n"].append(len(F))
                series[m] = s
            panels.append({"dataset": ds, "axis": axis, "series": series})
    write("study_time", {"limit_s": limit,
                         "time": "solver time capped at the limit; MIPVerify: bound "
                                 "tightening + search",
                         "panels": panels},
          ["results/robustness/study/*__t600.json, and the untagged files of the "
           "cells with nothing left unsolved at 60 s"])


def study_memory(limit=600.0):
    """Audit time of LGNs and ReLU networks of equal memory (study_config
    MEM_*). x is the ReLU network's depth or units per layer; the LGN plotted
    at the same x has the matching footprint."""
    import study_config as C
    from analyze_study import load_cells, point_fields
    from memory_match import N_INPUTS, lgn_bytes, relu_bytes
    cells = [d for d in load_cells("t600") if d["cell"]["group"] == "mem"]
    panels = []
    for ds in STUDY_DATASETS:
        n = N_INPUTS[ds]
        kd, kw = C.MEM_LGN_DEPTH_WIDTH[ds], C.MEM_LGN_WIDTH[ds]
        rl, ll = C.MEM_RELU_WIDTH_LAYERS, C.MEM_LGN_WIDTH_LAYERS
        # x -> (ReLU hidden widths, LGN layers, LGN gates per layer)
        axes = {"depth": {L: ([C.MEM_RELU_DEPTH_UNITS] * L, L, kd) for L in C.MEM_DEPTHS},
                "width": {w: ([w] * rl, ll, kw[w]) for w in C.MEM_RELU_WIDTHS}}
        for axis, pts in axes.items():
            series = {}
            for m in ("milp", "omlt", "omlt_relaxed", "mipverify"):
                s = {"x": [], "q25": [], "median": [], "q75": [], "solved_pct": [], "n": []}
                for x, (hidden, l, k) in pts.items():
                    arch = "x".join(map(str, hidden))
                    F = [point_fields(m, p) for d in cells
                         if d["method"] == m and d["cell"]["dataset"] == ds
                         and ((d["cell"]["l"], d["cell"]["k"]) == (l, k) if m == "milp"
                              else d["cell"]["arch"] == arch)
                         for p in d["points"]]
                    assert len(F) == 150, (ds, m, x, len(F))
                    T = [f[2] for f in F]        # construction + search
                    q = np.percentile([limit if t is None else min(t, limit) for t in T],
                                      [25, 50, 75])
                    s["x"].append(x)
                    s["q25"].append(float(q[0])); s["median"].append(float(q[1]))
                    s["q75"].append(float(q[2]))
                    s["solved_pct"].append(100 * sum(f[0] for f in F) / len(F))
                    s["n"].append(len(F))
                series[m] = s
            panels.append({"dataset": ds, "axis": axis, "series": series, "sizes": [
                {"x": x, "relu": hidden, "lgn": [k] * l,
                 "relu_bytes": relu_bytes(n, hidden), "lgn_bytes": lgn_bytes(n, [k] * l)}
                for x, (hidden, l, k) in pts.items()]})
    write("study_memory", {"limit_s": limit,
                           "time": "total time of the audit (construction of the model, "
                                   "bound tightening, search), capped at the limit",
                           "panels": panels},
          ["results/robustness/study/*__mem_*__t600.json"])


def study_mechanisms():
    from analyze_study import drop_false_optima, load_cells
    cells = list(load_cells())
    # E3: the LGNs of the depth sweep encoded as their ReLU embedding (big-M,
    # OMLT, FeasibilityTol 1e-6). Depth only: E3 did not vary the width. The
    # one false optimum of E3 is left out of the root gap.
    embed, _ = drop_false_optima([d for d in load_cells("e3") if d["method"] == "omlt_embed"])
    for d in embed:
        d["points"] = [p for p in d["points"] if p["status"] != "false_optimum"]

    def bigm(d):
        r = d["diagnostics"].get("relu")
        return r and r["layers"][-1]["median_bigM"]

    def unstable(d):
        r = d["diagnostics"].get("relu")
        return r and 100 * r["n_unstable"] / r["n_units"]

    def nnz(d):
        return st.median(p["n_nonzeros"] for p in d["points"])

    def gap(d):
        g = [100 * p["root_gap"] for p in d["points"] if p.get("root_gap") is not None]
        return st.median(g) if g else None

    fns = {"bigm": bigm, "unstable_pct": unstable, "nonzeros": nnz, "root_gap_pct": gap}
    out = {}
    for axis in ("depth", "width"):
        data = _sweep(cells, axis)
        out[axis] = {}
        for key, f in fns.items():
            out[axis][key] = {}
            for m in ("milp", "omlt"):
                out[axis][key][m] = {}
                for ds in STUDY_DATASETS:
                    by = data[(ds, m)]
                    pts = [(x, [v for v in map(f, by[x]) if v is not None]) for x in sorted(by)]
                    out[axis][key][m][ds] = [[x, st.median(v)] for x, v in pts if v]
            out[axis][key]["omlt_embed"] = {}
            for ds in STUDY_DATASETS:
                by = defaultdict(list)
                if axis == "depth":
                    for d in embed:
                        if d["cell"]["dataset"] == ds and d["cell"]["k"] == DEPTH_FIXED["lgn"]:
                            by[d["cell"]["l"]].append(d)
                pts = [(x, [v for v in map(f, by[x]) if v is not None]) for x in sorted(by)]
                out[axis][key]["omlt_embed"][ds] = [[x, st.median(v)] for x, v in pts if v]
    write("study_mechanisms", {"statistic": "median over the three seeds of the per-model value",
                               "panels": out},
          ["results/robustness/study/*.json (analyze_study.load_cells)",
           "results/robustness/study/*__omlt_embed__e3.json (depth row only)"])


def e3_table(limit=600.0):
    from analyze_study import drop_false_optima, point_fields
    cells, n_false = drop_false_optima(merged_cells("e3", "e3t600"))
    R = defaultdict(list)
    for d in cells:
        R[(d["cell"]["dataset"], d["cell"]["l"], d["method"])] += \
            [point_fields(d["method"], p) for p in d["points"]]
    rows = []
    for ds in STUDY_DATASETS:
        for l in range(1, 7):
            row = {"dataset": ds, "layers": l}
            for m in ("milp", "omlt_embed"):
                F = R[(ds, l, m)]
                row[m] = {"n": len(F), "solved_pct": 100 * sum(f[0] for f in F) / len(F),
                          "median_time_s": st.median(f[2] for f in F),
                          "median_nodes": st.median(f[3] for f in F)}
            rows.append(row)
    write("e3_table", {"limit_s": limit,
                       "false_optima_counted_unsolved": n_false, "rows": rows},
          ["results/robustness/study/*__e3t600.json, and the *__e3.json cells "
           "with nothing left unsolved at 60 s"])


# --------------------------------------------------------------------------
# Main benchmark (report/draft): trade-off figure
# --------------------------------------------------------------------------
def tradeoff():
    import bench_results as B
    out = {}
    for ds, title in B.DATASETS:
        rows = []
        for fam, short, mk, path_of in B.models(ds):
            r, t, c = B.per_seed(path_of)
            rows.append({"family": fam, "model": short, "marker": mk, "n_seeds": len(r),
                         "r_mean": float(r.mean()), "r_std": float(r.std(ddof=1)),
                         "time_s": float(t.mean()), "certified": float(c.mean())})
        out[ds] = {"title": title, "models": rows}
    write("tradeoff", {"r": "mean over seeds of the per-seed mean r* over exact points",
                       "time": "mean over seeds of the per-seed median pipeline time (s)",
                       "datasets": out},
          [f"{B.ROOT.relative_to(REPO)}/{{lgn,relu,trees}}/*.json", "results/selected_lgn.json"])


# --------------------------------------------------------------------------
# Main benchmark: the per-dataset tables and the ClearLGN table
# --------------------------------------------------------------------------
TREES = {"Decision tree": "decision_tree", "Random forest": "random_forest",
         "XGBoost": "xgboost"}


def _infer_ns(name):
    """{(family, dataset, rung) or (tree, dataset): mean ns per sample over the
    timed seeds}, every model on the same node (slurm/benchmark_vector_lgn.sh).
    LGNs: 256 samples per operation; ReLU: PyTorch; trees: their library."""
    out = defaultdict(list)
    d = json.loads((REPO / "results" / name).read_text())
    for r in d.get("records", []):
        for fam, key in (("lgn", "vector_256"), ("relu", "relu")):
            out[fam, r["dataset"], r["rung"]].append(r["times"][key]["ns_per_sample"])
    for r in d.get("per_seed", []):
        out[r["model"], r["dataset"]].append(r["ns_per_sample"])
    return {k: float(np.mean(v)) for k, v in out.items()}, d["environment"]["cpu"]


def _tree_stats(ds, tree, infer):
    recs = [json.loads((REPO / "results" / "selected_models" / "trees" / tree / ds /
                        f"{tree}_seed{s}.json").read_text()) for s in range(10)]
    m = lambda k: float(np.mean([r[k] for r in recs]))           # noqa: E731
    return {"acc_pct": 100 * m("test_accuracy"), "train_s": m("train_time_s"),
            "infer_ns": infer[tree, ds], "infer_kind": "library predict",
            "footprint_kb": m("footprint_bytes") / 1024, "size": int(m("n_nodes")),
            "size_unit": "nodes"}


def bench_tables():
    """Accuracy, training and inference time and footprint from the benchmark
    (benchmark_final.json, benchmark_vector_*.json, tree records), robustness and audit time from the
    robustness runs (bench_results.ROOT, set by LGNROB_ROBUSTNESS_DIR)."""
    import bench_results as B
    from tables_10seeds import clear_cells, model_cells
    bench = json.loads((REPO / "results" / "benchmark_final.json").read_text())
    agg = {(a["family"], a["dataset"], a["rung"]): a for a in bench["aggregated"]}
    infer, infer_cpu = _infer_ns("benchmark_vector_lgn.json")
    infer_trees, _ = _infer_ns("benchmark_vector_trees.json")
    sel = {f: json.loads((REPO / "results" / f"selected_{f}.json").read_text())
           for f in ("lgn", "relu")}
    out = {}
    for ds, title in B.DATASETS:
        rows = []
        for fam, FAM in (("lgn", "LGN"), ("relu", "ReLU")):
            for rung in ("small", "mid", "large"):
                a = agg[(fam, ds, rung)]
                st_ = {"acc_pct": 100 * a["test_accuracy"]["mean"],
                       "train_s": a["train_time_s"]["mean"],
                       "infer_ns": infer[fam, ds, rung],
                       "infer_kind": "vector_lgn, 256 bits" if fam == "lgn"
                                     else "PyTorch float32",
                       "footprint_kb": a["footprint_bytes"]["mean"] / 1024,
                       "size": a["size"], "size_unit": a["size_unit"]}
                rows.append({"model": f"{FAM} {rung}", **st_,
                             "config": sel[fam][ds][rung]})
        for name, tree in TREES.items():
            rows.append({"model": name, **_tree_stats(ds, tree, infer_trees)})
        for r in rows:
            rr, mean, med, p90, p25, p75, n_to, n = model_cells(ds, r["model"])
            r.update(r_star=rr, audit_mean=mean, audit_median=med, audit_p90=p90,
                     audit_p25=p25, audit_p75=p75, n_timeout=n_to, n_points=n)
        clear = []
        for rung in ("small", "mid", "large"):
            rt, mm, cm, smed, smean = clear_cells(ds, rung)
            clear.append({"rung": rung, "gates": agg[("lgn", ds, rung)]["size"],
                          "r_median": rt, "milp_ms": mm, "clearlgn_ms": cm,
                          "speedup_median": smed, "speedup_mean": smean})
        out[ds] = {"title": title, "n_bits": agg[("lgn", ds, "small")]["in_dim"],
                   "rows": rows, "clearlgn": clear}
    env = bench["environment"]
    write("bench_tables", {
        "hardware_inference": infer_cpu,
        "hardware_footprint_run": f"{env['cpu']} + {env['gpu']}",
        "robustness_dir": str(B.ROOT.relative_to(REPO)),
        "r_star": "mean over seeds of the per-seed mean over exact points (sd)",
        "audit": "mean over seeds of the per-seed mean, median and 90th percentile of the time (sd); p25/p75 pooled",
        "datasets": out},
        ["results/benchmark_final.json", "results/benchmark_vector_lgn.json",
         "results/benchmark_vector_trees.json", "results/selected_models/trees/*/*/*.json",
         f"{B.ROOT.relative_to(REPO)}/{{lgn,relu,trees}}/*.json"])


# --------------------------------------------------------------------------
# MNIST benchmark and matched pair
# --------------------------------------------------------------------------
def mnist_table():
    sys.path.insert(0, str(REPO / "scripts"))
    import study_config as C
    from sizes import lgn_name, relu_name
    sel = json.loads((REPO / "results" / "instances" / "mnist_bench.json").read_text())
    bpath = REPO / "results" / "benchmark_mnist_final.json"
    bench = ({(a["family"], a["rung"]): a for a in json.loads(bpath.read_text())["aggregated"]}
             if bpath.is_file() else {})
    infer, _ = _infer_ns("benchmark_vector_lgn_mnist.json")
    rob = REPO / "results" / "robustness" / "images_targeted"
    rows = []
    for fam in ("lgn", "relu"):
        for rung in ("small", "mid", "large"):
            if fam == "lgn":
                k, tau = sel["lgn_k"][rung], sel["lgn_tau"][rung]
                stem = lambda s: lgn_name(C.MNIST_LGN[0], k, tau, s)      # noqa: E731
                cfg = {"l": C.MNIST_LGN[0], "k": k, "tau": tau, "gates": C.MNIST_LGN[0] * k}
            else:
                arch = sel["relu_arch"][rung]
                stem = lambda s: relu_name(arch, s)                        # noqa: E731
                cfg = {"arch": arch}
            recs = [json.loads((REPO / "results" / "study_models" / fam / "mnist" /
                                f"{stem(s)}.json").read_text()) for s in C.MNIST_SEEDS]
            row = {"model": f"{'LGN' if fam == 'lgn' else 'ReLU'} {rung}", "config": cfg,
                   "acc_pct": 100 * float(np.mean([r["test_accuracy"] for r in recs])),
                   "acc_sd": 100 * float(np.std([r["test_accuracy"] for r in recs], ddof=1)),
                   "train_s": float(np.mean([r["train_time_s"] for r in recs])),
                   "train_device": recs[0].get("device", "cpu")}
            if fam == "relu":
                cfg["params"] = recs[0]["n_parameters"]
            b = bench.get((fam, rung))
            row["footprint_kb"] = b["footprint_bytes"]["mean"] / 1024 if b else None
            row["infer_ns"] = infer[fam, "mnist", rung]
            for meth in (("milp", "clearlgn") if fam == "lgn" else ("omlt",)):
                P = [p for s in C.MNIST_SEEDS for p in json.loads(
                    (rob / "bench" / f"mnist__{fam}_{rung}_seed{s}__{meth}.json"
                     ).read_text())["points"]]
                solved = [p for p in P if p["status"] == "optimal"]
                t = [p["pipeline_s"] for p in P]
                row[meth] = {"n": len(P), "solved": len(solved),
                             "r_mean_solved": float(np.mean([p["distance"] for p in solved]))
                             if solved else None,
                             "time_median_s": float(np.median(t)),
                             "time_p25_s": float(np.percentile(t, 25)),
                             "time_p75_s": float(np.percentile(t, 75)),
                             "time_p90_s": float(np.percentile(t, 90))}
            rows.append(row)
    # LGN rows solved by both methods agree on r*?
    write("mnist_table", {
        "limit_s": 600.0, "points_per_model": 50, "seeds": len(C.MNIST_SEEDS),
        "distance": "number of flipped pixels of the binarized image, targeted",
        "benchmark_file": "results/benchmark_mnist_final.json" if bench else None,
        "rows": rows},
        ["results/study_models/{lgn,relu}/mnist/*.json",
         "results/robustness/images_targeted/bench/*.json",
         "results/benchmark_mnist_final.json"])


def train_table():
    """The same wiring trained for 2,000 and 20,000 iterations (Adult, 5 layers of
    256 gates, three seeds), on the audited points that the two share."""
    src = REPO / "results" / "robustness" / "study"
    runs, gates = defaultdict(dict), defaultdict(list)
    for s in range(3):
        F = {(it, m): json.loads((src / f"adult__{tag}lgn_l5_k256_tau13.3333_seed{s}__{m}.json")
                                 .read_text())
             for it, tag in (("2000", "it2000_"), ("20000", "")) for m in ("milp", "clearlgn")}
        P = {k: {p["test_index"]: p for p in d["points"]} for k, d in F.items()}
        shared = set.intersection(*(set(p) for p in P.values()))
        for (it, m), p in P.items():
            assert all(p[i]["status"] == "optimal" for i in shared)
            runs[it, m].update({(s, i): p[i] for i in shared})
        for it in ("2000", "20000"):
            d = F[it, "milp"]
            g = d["diagnostics"]["lgn"]
            gates[it].append([d["test_accuracy"], g["const_fraction"] + g["copy_fraction"],
                              g["and_type_fraction"], g["xor_fraction"],
                              g["per_layer"][-1]["xor"]])
    a, b = runs["2000", "milp"], runs["20000", "milp"]
    subsets = {"all": set(a), "same": {i for i in a if a[i]["r_star"] == b[i]["r_star"]},
               "farther": {i for i in a if b[i]["distance"] > a[i]["distance"] + 1e-9}}
    subsets["closer"] = subsets["all"] - subsets["same"] - subsets["farther"]
    models = {it: {**dict(zip(("accuracy_pct", "affine_pct", "and_pct", "xor_pct",
                               "xor_last_layer_pct"),
                              (100 * np.mean(gates[it], axis=0)).tolist())),
                   "r_mean": float(np.mean([p["distance"] for p in runs[it, "milp"].values()])),
                   **{f"{m}_median_ms": 1000 * float(np.median(
                       [p["pipeline_s"] for p in runs[it, m].values()]))
                      for m in ("milp", "clearlgn")}} for it in ("2000", "20000")}
    slow = {n: {"n": len(S), **{m: float(np.median([runs["20000", m][i]["pipeline_s"]
                                                    / runs["2000", m][i]["pipeline_s"] for i in S]))
                                for m in ("milp", "clearlgn")}} for n, S in subsets.items()}
    write("train_table", {"n_points": len(a), "seeds": 3, "models": models,
                          "slowdown": "median over points of time(20000) / time(2000)",
                          "slowdowns": slow},
          ["results/robustness/study/adult__{it2000_,}lgn_l5_k256_tau13.3333_seed*__"
           "{milp,clearlgn}.json"])


EXPORTS = {"study_time": study_time, "study_memory": study_memory,
           "study_mechanisms": study_mechanisms,
           "e3_table": e3_table, "tradeoff": tradeoff,
           "bench_tables": bench_tables, "mnist_table": mnist_table,
           "train_table": train_table}

if __name__ == "__main__":
    for name in sys.argv[1:] or EXPORTS:
        EXPORTS[name]()
