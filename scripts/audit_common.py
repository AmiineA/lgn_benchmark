"""Helpers shared by the audit runners (run_robustness_*.py, audit_study.py).

  with_licence_retry   retry a call when the Gurobi token server is busy
  warm_gurobi          absorb Gurobi's one-off start-up cost before timing
  run_omlt             solve one ReLU job with the OMLT entrypoint
  atomic_write         write a result file so that a crash never truncates it
  uncontended          run one audit, and refuse its timing if the core was shared

Standard library only at import time: the tree runner imports this module from
OCEAN's separate environment.
"""
import json
import random
import resource
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

OMLT_ENTRYPOINT = (Path(__file__).resolve().parent.parent / "src" / "lgnrob" / "verify"
                   / "relu" / "omlt" / "entrypoint.py")


def is_licence_error(exc: BaseException) -> bool:
    return "token server" in str(exc).lower()


def with_licence_retry(fn, *a, tries=20, **k):
    """Call fn(*a, **k), retrying after a random back-off when it fails with
    "Did not receive reasonable data from token server". That is a licence
    checkout failure before any solving, so nothing it timed is kept. Any other
    error is raised unchanged. A solve that records its own errors must re-raise
    the licence ones (is_licence_error), or the retry never sees them."""
    for attempt in range(1, tries + 1):
        try:
            return fn(*a, **k)
        except Exception as e:                         # noqa: BLE001
            if not is_licence_error(e) or attempt == tries:
                raise
            wait = random.uniform(30, 120)
            print(f"  licence server busy (attempt {attempt}/{tries}), "
                  f"retrying in {wait:.0f}s", flush=True)
            time.sleep(wait)


def warm_gurobi() -> float:
    """Create an environment and solve a one-variable model, so that licence
    checkout and library loading are not charged to the first audited point.
    Returns the seconds this took (printed, then discarded)."""
    import gurobipy as gp

    t0 = time.perf_counter()
    m = gp.Model("warmup")
    m.Params.OutputFlag = 0
    m.Params.Threads = 1
    x = m.addVar(vtype=gp.GRB.BINARY)
    m.setObjective(x, gp.GRB.MINIMIZE)
    m.optimize()
    m.dispose()
    return time.perf_counter() - t0


def run_omlt(job: dict, where: str) -> tuple[dict, float]:
    """Solve one job (schema in entrypoint.py) in a fresh Python process.
    Returns (result, wall seconds including the process start).

    The entrypoint reports failures INSIDE its result file and exits 1 with an
    empty stderr, so the file is read first. A failure with a message is raised,
    with `where` naming the point; a Gurobi status the entrypoint does not map
    (e.g. numerical trouble) is an outcome of the point, recorded as
    "other:<termination>"."""
    with tempfile.TemporaryDirectory() as td:
        jp, rp = Path(td) / "job.json", Path(td) / "res.json"
        jp.write_text(json.dumps(job))
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, str(OMLT_ENTRYPOINT), "--job", str(jp),
                               "--out", str(rp)], capture_output=True, text=True)
        wall = time.perf_counter() - t0
        res = json.loads(rp.read_text()) if rp.is_file() else None
    if res is None:
        raise RuntimeError(f"{where}: the OMLT entrypoint wrote no result\n"
                           f"{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
    if res.get("status") == "error":
        if res.get("error") is not None:
            raise RuntimeError(f"{where}: {res['error']}\n"
                               f"{(res.get('traceback') or '')[-1500:]}")
        res["status"] = f"other:{res.get('solver_termination')}"
    return res, wall


# Exit code of a task that stopped because its node is contended (EX_TEMPFAIL).
CONTENDED_EXIT = 75
HOST = socket.gethostname().split(".")[0]          # the name SLURM --exclude takes
# Limits, set from the 4065 healthy OMLT solves longer than 1 s of the
# memory-matched study on EPYC 7532: Gurobi's seconds per unit of Work never
# passed 1.81 there, and reached 9 and more on contended cores.
MAX_SECONDS_PER_WORK = 2.5
MIN_PROBE_SHARE = 0.8           # CPU / wall time of a busy loop
MIN_SOLVE_SHARE = 0.5           # CPU / wall time of a solve longer than 10 s


class Contended(RuntimeError):
    """The timing just taken measures the node's load, not the method."""


def _cpu_seconds() -> float:
    """CPU time of this process and of its finished child processes."""
    return sum(r.ru_utime + r.ru_stime for r in
               (resource.getrusage(resource.RUSAGE_SELF),
                resource.getrusage(resource.RUSAGE_CHILDREN)))


def probe_share(seconds: float = 0.1) -> float:
    """Share of a core that a busy loop gets: about 1 on a free core."""
    t0, c0 = time.perf_counter(), time.process_time()
    while time.perf_counter() - t0 < seconds:
        pass
    return (time.process_time() - c0) / (time.perf_counter() - t0)


def uncontended(fn, *a, tries=3, wait=60, **k):
    """Call fn(*a, **k), which audits one point and returns its record (or a
    list of one record), and keep the result only if the core was not shared
    meanwhile. A suspect point is run again after `wait` seconds; after `tries`
    attempts Contended is raised, so that a slow node can never turn a solvable
    point into a recorded time-out. The host and the measured CPU shares are
    stored in the record."""
    why = ""
    for attempt in range(1, tries + 1):
        before = probe_share()
        t0, c0 = time.perf_counter(), _cpu_seconds()
        try:
            out = fn(*a, **k)
        except Contended as e:
            out, why = None, str(e)
        wall = time.perf_counter() - t0
        share = (_cpu_seconds() - c0) / wall if wall else 1.0
        probe = min(before, probe_share())
        if out is not None:
            rec = out[0] if isinstance(out, list) else out
            t, w = rec.get("t_solver"), rec.get("work")
            if probe < MIN_PROBE_SHARE:
                why = f"a busy loop got {probe:.0%} of the core"
            elif wall > 10 and share < MIN_SOLVE_SHARE:
                why = f"the solve got {share:.0%} of the core over {wall:.0f}s"
            elif t and w and t > 1 and t / w > MAX_SECONDS_PER_WORK:
                why = f"{t / w:.1f} s per unit of Gurobi Work"
            else:
                rec.update(host=HOST, cpu_share=round(share, 3),
                           probe_share=round(probe, 3))
                return out
        print(f"  contended core on {HOST} (attempt {attempt}/{tries}): "
              f"{why}; point not recorded", flush=True)
        if attempt < tries:
            time.sleep(wait)
    raise Contended(why)


def atomic_write(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(path)
