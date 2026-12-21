"""
The answer of one audit, in the same form for every solver (maxsat.py, cpsat.py, ../milp/solve.py).

Clock. `total_s` runs from the trained network and the point to the checked
adversarial point. It is the sum of
    extract_s  reading the gates of the network
    encode_s   writing the optimisation problem, in the solver's own objects
    solve_s    the solver; the time limit applies to this part only
    check_s    checking the returned input on the network
Measurements that a user would not need (root relaxation, presolved size) are
made after the clock has stopped; `probes_s` is what they took.

`upper_trace` and `lower_trace` are [seconds since the start of the solver,
distance]: the best adversarial point found so far and the best proved bound.
"""

import time


class Clock:
    def __init__(self):
        self.t0 = self.last = time.perf_counter()
        self.c0 = time.process_time()
        self.parts = {}

    def lap(self, name):
        now = time.perf_counter()
        self.parts[name] = now - self.last
        self.last = now

    def stop(self) -> dict:
        return {**self.parts, "total_s": self.last - self.t0,
                "cpu_s": time.process_time() - self.c0}


def reset_peak_memory():
    """Restart the kernel's peak-memory counter of this process (Linux)."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        pass


def memory_mb() -> dict:
    out = {}
    try:
        for line in open("/proc/self/status"):
            if line.startswith(("VmHWM", "VmRSS")):
                k, v = line.split(":")
                out[{"VmHWM": "peak_mb", "VmRSS": "rss_mb"}[k]] = int(v.split()[0]) / 1024
    except OSError:
        pass
    return out


def improving(trace, better):
    """The entries of a trace that improve on all the earlier ones."""
    out = []
    for t, v in trace:
        if not out or better(v, out[-1][1]):
            out.append([round(t, 6), v])
    return out


def record(status, distance, upper, lower, clock, uppers, lowers, size, stats, **extra) -> dict:
    """`distance` and `upper` are exact fractions or None. status: "optimal",
    "robust" (no adversarial point exists) or "timeout"."""
    return {"status": status, "exact": status != "timeout",
            "r_star": str(distance) if distance is not None else None,
            "distance": float(distance) if distance is not None else None,
            "upper": float(upper) if upper is not None else None,
            "lower": float(lower) if lower is not None else None,
            **clock, "upper_trace": improving(uppers, lambda a, b: a < b),
            "lower_trace": improving(lowers, lambda a, b: a > b),
            "size": size, "solver_stats": stats, **extra}
