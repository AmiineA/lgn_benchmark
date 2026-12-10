"""
Shared robustness_runs/*.json discovery and model-entry extraction, used by
every figure-tooling script (scripts/plot_robustness.py,
scripts/plot_feature_importance.py) so they all agree on which JSON shapes
are supported, which model wins on a duplicate (paired files take
precedence), how an LGN entry's display name is derived from its recorded
l/k size, and a consistent model column/panel order (tree methods first in
a fixed order, then LGN sizes ascending).

Input files (all shapes produced by the robustness CLIs are supported):
  paired_l{l}_k{k}_{fixcat,l0,linf,l1}_seed*.json  -- {"models": {name: {...}}},
      the LGN keyed by size as lgn_l{l}_k{k}
  trees_*_{fixcat,l0,linf,l1}_seed*.json           -- {"models": {name: {...}}}
  lgn_l{l}_k{k}_*_{fixcat,l0,linf,l1}_seed*.json   -- flat single-LGN summary
Several LGN sizes are distinct models: run the paired (or standalone LGN)
CLI once per checkpoint size -- each writes a size-stamped file, and the
LGN's l/k become its model identity here. When the same model appears in
several files for one (dataset, variant), the paired file wins (its models
were attacked on identical points); the duplicate is skipped with a note.
Files without a recognizable schema (e.g. accuracy-only JSONs) are skipped
with a note.
"""

import glob
import json
import os
import re

# One entry per tree METHOD (fixed display/color order) -- a method keeps
# its position whether or not it's the tuned variant, since a collapsed
# figure/heatmap shows at most one column per method.
METHOD_ORDER = ["decision_tree", "random_forest", "xgboost"]

_CKPT_LK_RE = re.compile(r"l(\d+)_k(\d+)")


def lgn_sort_key(name):
    m = re.search(r"l(\d+)_k(\d+)", name)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def strip_tuned(name):
    """Base method name for a tree model: 'random_forest_tuned' ->
    'random_forest'. Leaves non-tuned and non-tree names unchanged."""
    return name[:-len("_tuned")] if name.endswith("_tuned") else name


def panel_order(name):
    """Sort key: tree methods first (fixed METHOD_ORDER), then LGN sizes
    ascending -- the shared column/panel order for every figure tool."""
    if name in METHOD_ORDER:
        return (0, METHOD_ORDER.index(name), (0, 0))
    base = strip_tuned(name)
    if base in METHOD_ORDER:
        return (0, METHOD_ORDER.index(base), (0, 0))
    return (1, 0, lgn_sort_key(name))


def collapse_tuned(models):
    """Drop the untuned variant of any tree method whose '_tuned' variant
    is also present, so a figure/heatmap shows one column per method (the
    tuned one) instead of both. LGN and decision_tree (no tuned variant)
    are untouched. `models`: dict[name] -> anything (values are opaque to
    this function)."""
    tuned_bases = {strip_tuned(n) for n in models if n.endswith("_tuned")}
    return {name: v for name, v in models.items() if name not in tuned_bases}


def _entry_name(raw_name, entry, checkpoint_path):
    """Size-aware display name: an LGN entry carrying l/k becomes
    'lgn_l{l}_k{k}' (so several sizes are distinct models/panels), matching
    the paired CLI's own model keys. Older files that predate the l/k
    fields fall back to parsing the run's recorded lgn_checkpoint path
    (saved_models/.../lgn_l{l}_k{k}_...pt) -- without this, two different
    LGN sizes from old-format files would both collapse to the ambiguous
    bare name 'lgn' and be treated as duplicates of each other. Anything
    else keeps its raw name."""
    if not raw_name.startswith("lgn"):
        return raw_name
    if "l" in entry and "k" in entry:
        return f"lgn_l{entry['l']}_k{entry['k']}"
    if checkpoint_path:
        m = _CKPT_LK_RE.search(os.path.basename(checkpoint_path))
        if m:
            return f"lgn_l{m.group(1)}_k{m.group(2)}"
    return raw_name


def model_entries(record, path):
    """Yields (model_name, model_summary) for any supported JSON shape."""
    checkpoint_path = record.get("lgn_checkpoint")
    if "models" in record:
        for name, entry in record["models"].items():
            yield _entry_name(name, entry, checkpoint_path), entry
    elif "per_sample" in record:
        # Standalone single-LGN summary (run_robustness_lgn.py): name it from
        # the record's own l/k (or checkpoint path) so it merges by size
        # with paired-file panels.
        yield _entry_name("lgn", record, checkpoint_path), record
    else:
        print(f"  [skip] {path}: no 'models' or 'per_sample' key (not a robustness run)")


def collect(runs_dir, datasets, extract_fn, valid_variants):
    """{(dataset, variant): {model_name: extracted}} across every readable
    JSON under runs_dir/<dataset>/*.json, paired files taking precedence on
    duplicate models.

    extract_fn(entry, variant) -> anything-or-None: turns one model's raw
    JSON summary into whatever the caller wants to collect (a plotted
    (values, stats) pair, a raw per_sample list, ...); None means "not
    plottable/usable, skip this model".
    valid_variants: container of acceptable "variant" field values --
    unrecognized or missing is skipped with a note (not a robustness run,
    or a variant this tool doesn't know about).
    """
    grouped = {}
    for dataset in datasets:
        paths = sorted(glob.glob(os.path.join(runs_dir, dataset, "*.json")))
        # Paired files first so their models win on name collisions.
        paths.sort(key=lambda p: 0 if os.path.basename(p).startswith("paired_") else 1)
        for path in paths:
            with open(path) as f:
                try:
                    record = json.load(f)
                except json.JSONDecodeError:
                    print(f"  [skip] {path}: not valid JSON")
                    continue
            variant = record.get("variant")
            if variant not in valid_variants:
                print(f"  [skip] {path}: no variant field (not a robustness run)")
                continue
            key = (dataset, variant)
            for name, entry in model_entries(record, path):
                extracted = extract_fn(entry, variant)
                if extracted is None:
                    continue
                if name in grouped.get(key, {}):
                    print(f"  [note] {path}: model {name!r} already covered by a "
                          f"higher-precedence file for {key}; skipping duplicate")
                    continue
                grouped.setdefault(key, {})[name] = extracted
    return grouped
