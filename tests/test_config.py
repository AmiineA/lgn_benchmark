"""
`config/solver.yaml` claims to be the single source of every shared parameter.
These tests make that claim mechanical rather than aspirational, because it
was violated three separate ways at once:

  * `mipverify.matched_omlt_mode` was read by nothing -- editing it changed
    nothing;
  * `mipverify.tightening_algorithm` was in the yaml while `driver.jl`
    hardcoded `MIPVerify.mip`, so the key was decorative;
  * `mipverify.tightening_time_limit_s` was consumed with a backend-side
    default of 20.0 while being ABSENT from the yaml -- a shared parameter
    living outside the single file.

And the timing protocol was declared but not honoured: the yaml said
`warmups: 2, repeats: 3` for a backend whose adapter hardcoded `warmups=0,
repeats=1`.
"""

import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "config" / "solver.yaml"

SEARCH_DIRS = ["common", "backends", "runners", "models"]
SEARCH_SUFFIXES = (".py", ".jl")


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load(CONFIG.read_text())


@pytest.fixture(scope="module")
def sources() -> str:
    out = []
    for d in SEARCH_DIRS:
        for p in (REPO_ROOT / d).rglob("*"):
            if p.suffix in SEARCH_SUFFIXES and p.is_file():
                out.append(p.read_text())
    return "\n".join(out)


def _leaf_keys(node, prefix=""):
    """Every leaf key path in the config."""
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _leaf_keys(v, f"{prefix}.{k}" if prefix else str(k))
    else:
        yield prefix


def test_config_parses_and_has_every_section(cfg):
    for section in ("problem", "tie_break", "gurobi", "timing", "validation"):
        assert section in cfg, f"missing section {section}"


def test_every_key_is_read_by_something(cfg, sources):
    """A key nobody consumes is decorative: editing it silently changes
    nothing, which is the exact drift this file exists to prevent."""
    unread = []
    for path in _leaf_keys(cfg):
        leaf = path.split(".")[-1]
        # Section names and per-backend map keys are addressed via their
        # parent, so look for the leaf name anywhere in the sources.
        if leaf in {"omlt", "mace", "mipverify", "abcrown"}:
            continue
        if not re.search(rf"\b{re.escape(leaf)}\b", sources):
            unread.append(path)
    assert not unread, (
        f"config keys read by no code (decorative -- editing them changes "
        f"nothing): {unread}")


def test_no_backend_supplies_a_fallback_for_a_config_key(sources):
    """`config.load()[...]` must index, not `.get(..., default)`.

    A backend-side default lets the yaml drift while runs use something else,
    which is indistinguishable from the yaml being correct.
    """
    offenders = re.findall(r'config\.load\(\)\[[^\]]+\]\.get\([^)]*,[^)]*\)', sources)
    assert not offenders, f"backend-side defaults for config keys: {offenders}"


def test_timing_protocol_is_honoured_not_just_declared(cfg):
    """The yaml declares warm-up and repeat counts per backend; every adapter
    must read them rather than hardcode its own."""
    from common import config
    for backend in ("omlt",):
        assert config.warmups(backend) == cfg["timing"]["warmups"][backend]
        expected = cfg["timing"].get("repeats_override", {}).get(
            backend, cfg["timing"]["repeats"])
        assert config.repeats(backend) == expected

    # And no adapter may hardcode the counts it was given a config for.
    for name in ("omlt",):
        text = (REPO_ROOT / "backends" / name / "adapter.py").read_text()
        assert "config.repeats(" in text, f"{name} adapter does not read repeats"
        assert "config.warmups(" in text, f"{name} adapter does not read warmups"
        assert not re.search(r"repeats\s*=\s*1\s*,\s*warmups\s*=\s*0", text), \
            f"{name} adapter hardcodes the timing protocol"


def test_the_timing_protocol_is_a_real_protocol(cfg):
    """Warm-ups exist and repeats are >= 3: the numbers in the paper are
    medians over repeated measured solves, not single shots."""
    assert cfg["timing"]["warmups"]["omlt"] >= 1
    assert cfg["timing"]["repeats"] >= 3
    assert cfg["timing"]["aggregate"] == "median"


def test_makefile_recipes_are_valid_shell():
    """A stray quote in a recipe makes the target unrunnable, and it is only
    discovered by whoever next rebuilds that environment."""
    import subprocess
    text = (REPO_ROOT / "Makefile").read_text()

    # Recipe lines continue with a trailing backslash, so they must be joined
    # before they are valid shell. Checking line-by-line reports false errors
    # on every continuation -- which is how this test failed when first
    # written.
    recipes, current = [], []
    for line in text.splitlines():
        if not line.startswith("\t"):
            if current:
                recipes.append("\n".join(current))
                current = []
            continue
        cmd = line.lstrip("\t")
        if not current:
            cmd = cmd.lstrip("@-")
        current.append(cmd)
        if not cmd.rstrip().endswith("\\"):
            recipes.append("\n".join(current))
            current = []
    if current:
        recipes.append("\n".join(current))

    bad = []
    for cmd in recipes:
        stripped = cmd.strip()
        if not stripped or stripped.startswith("#"):
            continue
        # Make expands $(VAR) before the shell sees it; substitute something
        # syntactically inert so the parse is about quoting, not variables.
        probe = re.sub(r"\$\([A-Za-z_][A-Za-z0-9_]*\)", "X", cmd)
        probe = probe.replace("$$", "$")
        r = subprocess.run(["sh", "-n", "-c", probe], capture_output=True, text=True)
        if r.returncode != 0:
            bad.append((stripped[:70], r.stderr.strip()[:60]))
    assert not bad, f"Makefile recipes with shell syntax errors: {bad}"
