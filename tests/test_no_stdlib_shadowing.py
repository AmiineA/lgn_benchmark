"""
No module in this repo may share a name with a Python standard-library module.

This is not style. `scripts/select.py` shadowed the stdlib `select` module and
broke EVERY cluster job with a traceback pointing at `subprocess`:

    File ".../subprocess.py", line 76, in <module>
        import selectors
    File ".../selectors.py", line 318, in SelectSelector
        _select = select.select
    AttributeError: module 'select' has no attribute 'select'

Running `python scripts/run_relu_task.py` puts `scripts/` at the FRONT of
sys.path, so `scripts/select.py` won the import over the stdlib, and anything
importing `subprocess` died before reaching a single line of our code.

It passed every local test because CPython on this workstation compiles
`select` in as a BUILTIN (`sys.builtin_module_names`), and builtins cannot be
shadowed by a file. Alliance's python/3.10.13 ships it as an extension `.so`
found via sys.path, where a same-named file does win. So the bug was invisible
locally and fatal on the cluster -- exactly the kind that needs a test rather
than vigilance.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Directories whose modules can land on sys.path directly: a script's own
# directory is prepended by the interpreter, and src/ is put on PYTHONPATH by
# the SLURM jobs.
SEARCHED = ("scripts", "src/lgnrob", "src/lgnrob/datasets", "src/lgnrob/models",
            "src/lgnrob/verify", "src/lgnrob/verify/sat", "src/lgnrob/verify/milp",
            "src/lgnrob/verify/clearlgn", "src/lgnrob/verify/relu",
            "src/lgnrob/benchmark", "tests")


def _modules_in(rel: str) -> set[str]:
    d = ROOT / rel
    if not d.is_dir():
        return set()
    return {p.stem for p in d.glob("*.py") if p.stem != "__init__"}


@pytest.mark.parametrize("rel", SEARCHED)
def test_no_module_shadows_the_stdlib(rel):
    clashing = sorted(_modules_in(rel) & set(sys.stdlib_module_names))
    assert not clashing, (
        f"{rel}/ contains {clashing}, which shadow stdlib module(s) of the same "
        f"name. Any interpreter that finds this directory on sys.path before the "
        f"stdlib will import the wrong module -- and whether that happens depends "
        f"on whether the target Python compiles that module in as a builtin, so it "
        f"can pass locally and fail on a cluster. Rename the file.")


def test_the_selector_that_actually_broke_is_gone():
    """`scripts/select.py` specifically: it is worth naming, because the
    failure it produced pointed at `subprocess` and gave no hint that a file in
    this repo was the cause."""
    assert not (ROOT / "scripts" / "select.py").exists(), (
        "scripts/select.py is back. It shadows the stdlib `select` module and "
        "breaks every job that imports subprocess. It is called "
        "scripts/select_models.py.")


# ---------------------------------------------------------------------------
# The two architectural constraints k_for() must respect. Both were violated
# in the original rule and each broke a real dataset on Narval:
#   - compas/large (k=72) crashed difflogic's get_unique_connections with
#     AssertionError: (66, 66, 72) -- 'unique' connections cap gates at
#     C(in_dim, 2) pairs, and 72 > C(12, 2) = 66.
#   - students/small (k=79) crashed GroupSum's forward with
#     AssertionError: (torch.Size([128, 79]), 2) -- GroupSum needs the final
#     layer's width divisible by the class count (C=2 here), and 79 is odd.
# Neither surfaces until a batch actually runs a forward pass, so a rule that
# violates them looks fine at every check except the one that matters.
# ---------------------------------------------------------------------------

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "scripts"))
from sizes import k_for  # noqa: E402

_REAL_DATASETS = {
    "adult": 58, "credit_card": 62, "compas": 12,
    "german_credit": 48, "phishing": 44, "students": 79,
}


@pytest.mark.parametrize("dataset,in_dim", sorted(_REAL_DATASETS.items()))
def test_k_for_respects_groupsum_and_unique_connections(dataset, in_dim):
    cap = in_dim * (in_dim - 1) // 2       # C(in_dim, 2): the unique-connections limit
    ks = k_for(in_dim)
    for rung, k in ks.items():
        assert k % 2 == 0, (
            f"{dataset}/{rung}: k={k} is odd -- GroupSum requires the final "
            f"layer divisible by the class count and asserts so at the first "
            f"forward pass, not at construction")
        assert k <= cap, (
            f"{dataset}/{rung}: k={k} exceeds C({in_dim},2)={cap} -- "
            f"difflogic's 'unique' connections mode cannot give this many "
            f"gates distinct input pairs and asserts so inside "
            f"get_unique_connections, not before training starts")
        assert k * 2 >= in_dim, (
            f"{dataset}/{rung}: k={k} too small for in_dim={in_dim} "
            f"(each gate reads 2 inputs)")


def test_compas_large_is_capped_not_silently_wrong():
    """The one real dataset where the cap actually bites: pin the value so a
    future change to the rule cannot quietly drift past it again."""
    assert k_for(12)["large"] == 66


def test_students_small_is_rounded_up_not_down():
    """79 -> 80, not 78: rounding DOWN would shrink a rung below what the
    small=in_dim rule asked for; rounding UP is the only direction that keeps
    'small' at least as wide as in_dim."""
    assert k_for(79)["small"] == 80
