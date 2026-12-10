import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# The four datasets in scope. adult is by far the slowest to load (it
# downloads and parses the UCI files on a cold cache), so tests that only need
# *a* dataset use FAST_DATASETS and the exhaustive ones are marked `slow`.
ALL_DATASETS = ["adult", "breast_cancer", "wdbc", "diabetes"]
FAST_DATASETS = ["breast_cancer", "wdbc", "diabetes"]

SEED = 0
ENCODING_SIZE = 10


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: exercises every dataset / trains models")


@pytest.fixture(scope="session")
def gurobi_reason():
    return gurobi_unusable_reason()


def gurobi_unusable_reason() -> str | None:
    """None if Gurobi can actually solve here, else why not.

    Importing `gurobipy` is NOT enough. The academic licence is node-locked to
    a hostid derived from the machine's MAC address, and under WSL2 that MAC
    is reassigned across restarts of the Hyper-V virtual switch -- at which
    point every `gp.Model()` raises `HostID mismatch` even though the package
    imports fine. A test guarded only on importability turns that environment
    failure into a wall of red that looks like a code regression.

    So the guard constructs a model. Tests that depend on Gurobi SKIP with the
    real reason attached, and the reason is surfaced in the run summary rather
    than swallowed -- a skipped correctness check is not the same as a passing
    one, and must not be mistaken for one.
    """
    try:
        import gurobipy as gp
    except ImportError as exc:
        return f"gurobipy not installed: {exc}"
    try:
        m = gp.Model()
        m.Params.OutputFlag = 0
        m.addVar(vtype="B")
        m.optimize()
        m.dispose()
    except Exception as exc:                            # noqa: BLE001
        return f"Gurobi present but unusable ({type(exc).__name__}: {exc})"
    return None


@pytest.fixture(scope="session")
def seed():
    return SEED


@pytest.fixture(scope="session")
def encoding_size():
    return ENCODING_SIZE
