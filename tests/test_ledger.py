"""
The ledger is a first-class deliverable, so it gets tests.

The failure mode being guarded against: an entry gets added to the prose file
and not the JSON (or vice versa), and the machine-readable ledger a downstream
report reads silently omits a declared non-equivalence.
"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROSE = ROOT / "NON_EQUIVALENCES.md"
MACHINE = ROOT / "non_equivalences.json"

VALID_BACKENDS = {"lgn", "omlt", "mace", "mipverify", "abcrown"}


@pytest.fixture(scope="module")
def machine():
    return json.loads(MACHINE.read_text())


def test_both_ledgers_exist():
    assert PROSE.exists() and MACHINE.exists()


def test_ids_match_between_prose_and_json(machine):
    prose_ids = set(re.findall(r"^### ([AB]-\d+) ", PROSE.read_text(), flags=re.M))
    json_ids = {e["id"] for e in machine["entries"]}
    assert prose_ids == json_ids, (
        f"only in prose: {sorted(prose_ids - json_ids)}; "
        f"only in json: {sorted(json_ids - prose_ids)}")


def test_every_entry_is_classified_and_attributed(machine):
    for e in machine["entries"]:
        assert e["category"] in {"avoidable", "intrinsic"}, e["id"]
        assert e["status"], e["id"]
        assert e["title"], e["id"]
        assert e["what_differs"], e["id"]
        assert e["action"], e["id"]
        assert e["bias"], f"{e['id']} does not say how it biases the comparison"
        assert set(e["affects"]) <= VALID_BACKENDS, e["id"]


def test_avoidable_entries_are_actually_resolved(machine):
    """Category (A) exists to be homogenised. An open (A) entry means the
    benchmark is currently inhomogeneous in a way we could have fixed."""
    for e in machine["entries"]:
        if e["category"] == "avoidable":
            assert e["status"] == "homogenised", \
                f"{e['id']} is avoidable but status is {e['status']!r}"


def test_intrinsic_entries_declare_avoidability(machine):
    for e in machine["entries"]:
        if e["category"] == "intrinsic":
            assert "avoidable" in e, f"{e['id']} does not state whether it is avoidable"


def test_the_known_seed_entries_are_present(machine):
    """The entries that must survive any scope change, because they describe
    the LGN-versus-ReLU comparison itself rather than a particular tool.

    B-5 (MIPVerify) and B-6 (alpha-beta-CROWN) are deliberately NOT here any
    more: those methods were excluded from the study, and their rationale
    moved to `excluded_methods`. That move is asserted by
    `test_excluded_methods_are_named_with_reasons` rather than left implicit --
    dropping a method silently is the failure this file exists to prevent.
    """
    ids = {e["id"] for e in machine["entries"]}
    required = {
        "B-1",   # tie semantics
        "B-2",   # branching structure
        "B-7",   # bound-tightening attribution
        "B-8",   # pre- vs post-presolve statistics
    }
    assert required <= ids, f"missing ledger entries: {sorted(required - ids)}"
    # B-3/B-4 (MACE's objective and bisection) moved to excluded_methods with
    # MACE itself; asserting their absence pins the move.
    assert not {"B-3", "B-4", "B-19", "A-8"} & ids, \
        "MACE ledger entries must live in excluded_methods now"


def test_excluded_methods_are_named_with_reasons(machine):
    """A method removed from the study must be NAMED, with concrete reasons.

    The whole point of excluding alpha-beta-CROWN and MIPVerify was that they
    answer a different question -- not that they are bad. If the exclusion
    section ever degrades to a bare list, a reader cannot tell an informed
    scope decision from an oversight, which is exactly the impression the
    ledger exists to prevent.
    """
    excluded = machine.get("excluded_methods")
    assert excluded, "no excluded_methods section; a narrowed scope must say what it dropped"

    named = {e["method"] for e in excluded}
    assert {"alpha-beta-CROWN", "MIPVerify.jl", "MACE"} <= named

    for e in excluded:
        assert e.get("repo"), f"{e['method']} does not name its repository"
        assert e.get("status"), f"{e['method']} does not state its standing"
        assert len(e.get("reasons", [])) >= 1, \
            f"{e['method']} is excluded without a stated reason"
        assert all(len(r) > 40 for r in e["reasons"]), \
            f"{e['method']} has a reason too terse to be quotable"
        # Every id it superseded must be gone from the live ledger, or the
        # same concern would be declared twice and could drift apart.
        live = {x["id"] for x in machine["entries"]}
        assert not (set(e.get("superseded_ledger_entries", [])) & live), \
            f"{e['method']} claims to supersede entries that are still live"


def test_prose_names_the_excluded_methods_too():
    """Prose and JSON must agree that these were considered, not forgotten."""
    text = PROSE.read_text()
    assert "Considered and excluded" in text
    for name in ("CROWN", "MIPVerify"):
        assert name in text.split("Considered and excluded", 1)[1], \
            f"{name} is not named in the exclusion section"


def test_patched_entries_name_their_patch_file(machine):
    for e in machine["entries"]:
        if e["status"] == "homogenised_by_patch":
            assert e.get("patch"), f"{e['id']} claims a patch but does not name the file"
            assert e["patch"].startswith("external/patches/"), e["id"]


def test_mace_exclusion_names_the_patch(machine):
    """MACE left the study, but its objective patch is the kind of detail a
    reviewer asks about; the exclusion record must keep it findable."""
    mace = next(m for m in machine["excluded_methods"] if m["method"] == "MACE")
    assert "patch" in mace["retained_evidence"]
    assert any("340" in r or "bisection" in r.lower() for r in mace["reasons"])


# ---------------------------------------------------------------------------
# LGN reference staleness
# ---------------------------------------------------------------------------

def test_reference_staleness_is_detected():
    """`lgn_benchmark` is a live sibling repo, not a frozen dependency, and it
    changed mid-project: adult's categorical widths moved to the train-fit
    vocabulary, taking in_dim from 112 to 111. The committed reference runs
    that predate that still parse fine and still contain plausible distances,
    so nothing about them announces the problem.

    The LGN MILP's binaries are exactly its input bits (ledger B-2), so a
    run's recorded n_binary_vars must equal the current in_dim. This pins that
    check, in both directions.
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common import reference
    from common.encoding import in_dim, layout

    refs = reference.available()
    if not refs:
        import pytest
        pytest.skip("no committed LGN reference runs found")

    from common.encoding import DATASETS
    checked = 0
    for ref in refs:
        if ref.dataset not in DATASETS:
            # compas: excluded from this harness, reported as out of scope.
            assert "out of scope" in (reference.stale_reason(ref, 10) or "")
            continue
        if ref.n_binary_vars is None:
            continue
        checked += 1
        current = in_dim(layout(ref.dataset, ref.sample_seed, 10))
        why = reference.stale_reason(ref, 10)
        if ref.n_binary_vars == current:
            assert why is None, f"{ref.path.name} flagged stale but matches in_dim"
        else:
            assert why is not None, (
                f"{ref.path.name} has n_binary_vars={ref.n_binary_vars} against a "
                f"current in_dim of {current} and was NOT flagged stale")
    assert checked > 0, "no in-scope reference runs were actually checked"


def test_load_refuses_a_stale_reference_by_default():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common import reference
    from common.encoding import in_dim, layout

    for ds in ("adult", "breast_cancer", "wdbc", "diabetes"):
        for norm in ("L1", "Linf"):
            all_runs = [r for r in reference.available(ds) if r.norm == norm]
            if not all_runs:
                continue
            current = in_dim(layout(ds, 0, 10))
            any_fresh = any(r.n_binary_vars in (None, current) for r in all_runs)
            got = reference.load(ds, norm, encoding_size=10)
            if any_fresh:
                assert got is not None
            else:
                assert got is None, (
                    f"load() returned a stale reference for ({ds}, {norm}); a "
                    f"per-point comparison against it would be meaningless")
            # ...but it is still reachable deliberately, for inspection.
            assert reference.load(ds, norm, encoding_size=10, allow_stale=True) is not None


def test_a6_declares_the_timing_carve_out(machine):
    """A-6 describes the warm-up/repeat convention. The convention has a
    declared exception (0 warm-ups, 1 repeat for the two bisection backends),
    and the ledger is the QUOTABLE record -- so the exception must live here,
    not only in solver.yaml's comments.

    Nothing was false before this: discarding zero warm-ups and taking the
    median of one repeat are vacuously consistent with "warm-ups discarded,
    repeats aggregated by median and MAD". But a reader quoting A-6 would
    have described a protocol the runs did not follow uniformly.
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import yaml

    cfg = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "config" / "solver.yaml").read_text())
    override = cfg["timing"].get("repeats_override") or {}

    a6 = {e["id"]: e for e in machine["entries"]}["A-6"]
    prose = PROSE.read_text()
    a6_prose = prose[prose.index("### A-6"):prose.index("### A-7")]

    if override:
        assert "repeats_override" in a6["action"], \
            "A-6 (json) does not mention the repeats_override carve-out"
        assert "repeats_override" in a6_prose, \
            "A-6 (prose) does not mention the repeats_override carve-out"
        # The ledger spells backends for a human reader ("alpha-beta-CROWN",
        # "α,β-CROWN") while the config uses the key ("abcrown"). Accept any
        # spelling -- the requirement is that the entry NAMES the backend, not
        # that it copies the key.
        aliases = {
            "abcrown": ("abcrown", "alpha-beta-crown", "α,β-crown"),
            "mace": ("mace",),
            "omlt": ("omlt",),
            "mipverify": ("mipverify",),
        }
        haystack = (a6["action"] + " " + a6_prose).lower()
        for backend in override:
            assert any(a in haystack for a in aliases.get(backend, (backend,))), \
                f"A-6 does not name {backend}, which has a repeats override"
        # A single repeat yields a zero MAD by construction; saying so keeps a
        # reader from reading it as measured stability.
        assert "dispersion" in a6["bias"] or "dispersion" in a6_prose, \
            "A-6 does not warn that a single repeat carries no dispersion info"


def test_single_repeat_really_does_give_a_zero_mad():
    """The claim A-6 makes about `timing_mad` -- checked, not asserted."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.timing import median_and_mad
    med, mad = median_and_mad([42.0])
    assert med == 42.0 and mad == 0.0
