"""
Reading the main benchmark's result files (5 datasets x 10 seeds), shared by
tables_10seeds.py and figures/export_data.py.

Files: <root>/{lgn,relu,trees}/<dataset>__<model>[__<method>]<seed tag>.json,
where <root> is results/robustness, or $LGNROB_ROBUSTNESS_DIR (relative to
the repository) -- the variable the audit runners write with, e.g.
results/robustness_final for the final runs.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from lgnrob.datasets.ocean import seed_tag  # noqa: E402

ROOT = REPO / os.environ.get("LGNROB_ROBUSTNESS_DIR", "results/robustness")
DATASETS = [("adult", "Adult"), ("credit_card", "Credit Card"), ("compas", "COMPAS"),
            ("german_credit", "German Credit"), ("phishing", "Phishing")]
SEEDS = range(10)
TREES = (("decision_tree", "DT", "^"), ("random_forest", "RF", "s"), ("xgboost", "XGB", "D"))


def lgn_path(ds, rung, method, seed) -> Path:
    return ROOT / "lgn" / f"{ds}__{rung}__{method}{seed_tag(seed)}.json"


def relu_path(ds, rung, seed) -> Path:
    return ROOT / "relu" / f"{ds}__{rung}__omlt{seed_tag(seed)}.json"


def tree_path(ds, model, seed) -> Path:
    return ROOT / "trees" / f"{ds}__{model}{seed_tag(seed)}.json"


def exact(p) -> bool:
    """Solved to optimality (or proven robust). Older files have no `exact`."""
    return p.get("exact", p.get("status", "optimal") == "optimal")


def ptime(p) -> float:
    """The audit time of one point: the certification pipeline, scaffolding excluded."""
    return p.get("pipeline_s", p.get("t_total_wall"))


def points(path) -> list[dict]:
    return json.loads(Path(path).read_text())["points"]


def per_seed(path_of):
    """Per seed that has a file: (mean r* over exact points, median time,
    certified fraction), as three arrays."""
    r, t, c = [], [], []
    for s in SEEDS:
        f = Path(path_of(s))
        if not f.is_file():
            continue
        pts = points(f)
        r.append(np.mean([p["distance"] for p in pts if exact(p)]))
        t.append(np.median([ptime(p) for p in pts]))
        c.append(np.mean([exact(p) for p in pts]))
    return np.array(r), np.array(t), np.array(c)


def models(ds):
    """(family, short name, marker, seed -> result path) for every model of a
    dataset. LGN times are ClearLGN's."""
    sl = json.loads((REPO / "results" / "selected_lgn.json").read_text())
    out = []
    for rung, short in (("small", "S"), ("mid", "M"), ("large", "L")):
        if rung in sl[ds]:
            out.append(("LGN", short, "o", lambda s, r=rung: lgn_path(ds, r, "clearlgn", s)))
            out.append(("ReLU", short, "o", lambda s, r=rung: relu_path(ds, r, s)))
    for m, short, mk in TREES:
        out.append(("Trees", short, mk, lambda s, m=m: tree_path(ds, m, s)))
    return out
