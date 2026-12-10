"""
Environment provenance, captured per run.

Recorded because every timing number in this harness is only interpretable
against the machine that produced it, and because the campaign may be split
across machines (see README's note on WSL2 vs native Linux). A results file
that cannot say which host, which CPU, which driver and which solver version
produced it cannot be defended.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys


def _run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_info() -> dict:
    info = {"machine": platform.machine(), "processor": platform.processor() or None,
            "cores_logical": os.cpu_count()}
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    info["model"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    info["ram_kb"] = int(line.split()[1])
                    break
    except OSError:
        pass
    return info


def gpu_info() -> dict:
    if not shutil.which("nvidia-smi"):
        return {"present": False}
    q = _run(["nvidia-smi",
              "--query-gpu=name,driver_version,persistence_mode,clocks.sm,clocks.max.sm",
              "--format=csv,noheader"])
    if not q:
        return {"present": False}
    parts = [p.strip() for p in q.splitlines()[0].split(",")]
    keys = ["name", "driver_version", "persistence_mode", "clocks_sm_mhz", "clocks_max_sm_mhz"]
    return {"present": True, **dict(zip(keys, parts))}


def is_wsl() -> bool:
    """WSL2 adds scheduling and timer noise to CPU solvers, not only to the
    GPU. Recorded explicitly so a mixed campaign can be split by host class."""
    rel = platform.release().lower()
    return "microsoft" in rel or "wsl" in rel


def solver_versions() -> dict:
    v: dict = {}
    try:
        import gurobipy
        v["gurobipy"] = gurobipy.__version__
    except Exception:
        v["gurobipy"] = None
    for mod in ("numpy", "sklearn", "onnx", "onnxruntime", "pyomo", "omlt", "torch", "pysmt"):
        try:
            v[mod] = __import__(mod).__version__
        except Exception:
            v[mod] = None
    v["julia"] = _run(["julia", "--version"])
    return v


def repo_commit(path: str) -> str | None:
    if not os.path.isdir(path):
        return None
    return _run(["git", "-C", path, "rev-parse", "HEAD"])


def capture(external_root: str = "external") -> dict:
    """Everything a result needs to be reproducible and comparable."""
    return {
        "host": platform.node(),
        "os": platform.platform(),
        "wsl": is_wsl(),
        "python": sys.version.split()[0],
        "cpu": cpu_info(),
        "gpu": gpu_info(),
        "versions": solver_versions(),
        # No vendored verifier remains in the study (alpha-beta-CROWN, MACE
        # and MIPVerify were all excluded -- see "Considered and excluded" in
        # NON_EQUIVALENCES.md), so the only commit that matters is our own
        # and lgn_benchmark's, recorded below.
        "commits": {},
        "lgn_benchmark_commit": repo_commit(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "lgn_benchmark")
        ),
        "env_pins": {k: os.environ.get(k) for k in
                     ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                      "NUMEXPR_NUM_THREADS")},
    }
