"""
A C benchmark for the ReLU networks, the counterpart of the LGN's compiled one
(difflogic's CompiledLogicNet): weights baked in as constants, one batch of 64
samples kept in cache and replayed, a clock read inside the process, the same
compiler, flags and warm-up, and the complete class decision (logit > 0, or the
argmax with more than two classes).

THE KERNEL is the standard dense matrix-product micro-kernel of BLAS libraries
(Goto and van de Geijn, 2008): the running sums of up to 6 units for 2 vectors
of samples stay in registers while the inputs are scanned, with inputs and
weights stored in the order they are read. A plain triple loop writes every
partial sum back to memory and was up to 1.9 times slower than numpy's own
product on the wide networks, which would have charged the ReLU networks for a
bad implementation. The paper's ReLU times are PyTorch's, not this kernel's
(benchmark_models.time_reported); this one is kept as a like-for-like check.

CORRECTNESS. The program prints the sum of the predicted classes over its batch,
and `run()` refuses to return a time unless it matches numpy's. The input is
read from a file at run time, since a constant input lets the compiler
precompute the answer and remove the timed loop.
"""

from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from lgnrob.models.cbench import BATCH, MIN_RUN_S, RUNS, field, measure
from lgnrob.models.relu import relu_classes, relu_forward

VECTOR_BYTES = 32           # one AVX2 register
PANEL = 6                   # units per panel: 6 x 2 sums fit the 16 registers


def flush_subnormals(a: np.ndarray, dtype) -> np.ndarray:
    """`a` in `dtype`, with magnitudes below its smallest normal number set to 0.
    Weight decay drives the weights of dead units there, where each
    multiplication costs a CPU many times its usual price."""
    a = np.array(a, dtype=dtype, order="C")
    a[np.abs(a) < np.finfo(dtype).tiny] = 0
    return a


def _tile(ctype: str) -> int:
    """Samples processed together: two vectors."""
    return 2 * VECTOR_BYTES // (4 if ctype == "float" else 8)


def _c_array(name: str, arr: np.ndarray, ctype: str) -> str:
    """Always emit an exponent, never a bare integer: `0f` is not valid C."""
    flat = flush_subnormals(arr, np.float32 if ctype == "float" else np.float64).ravel()
    fmt = "{:.9e}f" if ctype == "float" else "{:.17e}"
    body = ", ".join(fmt.format(float(v)) for v in flat)
    return f"static const {ctype} {name}[{flat.size}] = {{{body}}};"


def _panels(n_out: int) -> list[tuple[int, int]]:
    return [(o, min(PANEL, n_out - o)) for o in range(0, n_out, PANEL)]


def generate_c(coefs, intercepts, ctype: str = "float", num_warmup: int = 500) -> str:
    T = _tile(ctype)
    vl = T // 2
    sizes = [coefs[0].shape[0]] + [c.shape[1] for c in coefs]
    n_input = sizes[0] * BATCH
    c = ["#include <stddef.h>", "#include <stdio.h>", "#include <stdlib.h>",
         "#include <time.h>",
         f"typedef {ctype} V __attribute__((vector_size({VECTOR_BYTES})));",
         f"typedef {'int' if ctype == 'float' else 'long long'} M "
         f"__attribute__((vector_size({VECTOR_BYTES})));", ""]
    for i, (W, b) in enumerate(zip(coefs, intercepts)):
        # Panel after panel, and inside a panel input after input.
        packed = np.concatenate([np.asarray(W)[:, o:o + h].ravel()
                                 for o, h in _panels(sizes[i + 1])])
        c += [_c_array(f"W{i}", packed, ctype), _c_array(f"b{i}", b, ctype)]
    c += [f"static {ctype} INP[{n_input}] __attribute__((aligned(64)));",
          "static volatile long _sink = 0;", "",
          "static __attribute__((noinline)) int mlp_batch(void) {",
          "    int total = 0;",
          f"    for (size_t t = 0; t < {BATCH // T}; ++t) {{",
          f"        const V *A0 = (const V *)&INP[t * {sizes[0] * T}];"]
    for i in range(len(coefs)):
        n_in, n_out, last = sizes[i], sizes[i + 1], i == len(coefs) - 1
        c.append(f"        V A{i + 1}[{2 * n_out}];")
        for o, h in _panels(n_out):
            c += ["        {", f"            const {ctype} *w = &W{i}[{o * n_in}];"]
            c += [f"            V s{j}_{v} = (V){{0}} + b{i}[{o + j}];"
                  for j in range(h) for v in (0, 1)]
            c += [f"            for (size_t d = 0; d < {n_in}; ++d, w += {h}) {{",
                  f"                const V x0 = A{i}[2 * d], x1 = A{i}[2 * d + 1];"]
            c += [f"                s{j}_{v} += x{v} * w[{j}];"
                  for j in range(h) for v in (0, 1)]
            c.append("            }")
            for j in range(h):
                for v in (0, 1):
                    s = f"s{j}_{v}"
                    val = s if last else f"(V)((M)({s} > 0) & (M){s})"
                    c.append(f"            A{i + 1}[{2 * (o + j) + v}] = {val};")
            c.append("        }")
    n_last, out = sizes[-1], f"A{len(coefs)}"
    c.append(f"        for (size_t s = 0; s < {T}; ++s) {{")
    if n_last == 1:
        c.append(f"            total += {out}[s / {vl}][s % {vl}] > 0;")
    else:                               # argmax: the first maximum wins, as in numpy
        c += ["            int best = 0;",
              f"            const {ctype} *z = (const {ctype} *){out};",
              f"            for (int o = 1; o < {n_last}; ++o)",
              f"                if (z[o * {T} + s] > z[best * {T} + s]) best = o;",
              "            total += best;"]
    c += ["        }", "    }", "    return total;", "}", "",
          "int main(int argc, char **argv) {",
          '    if (argc < 3) { fprintf(stderr, "usage: data batches\\n"); return 2; }',
          "    const long repeats = atol(argv[2]);",
          '    FILE *f = fopen(argv[1], "rb");',
          '    if (!f) { fprintf(stderr, "cannot open %s\\n", argv[1]); return 2; }',
          f"    if (fread(INP, sizeof({ctype}), {n_input}, f) != {n_input}) "
          '{ fprintf(stderr, "short read\\n"); return 2; }',
          "    fclose(f);", "    int r = 0;",
          f"    for (int i = 0; i < {num_warmup}; i++) r = mlp_batch();",
          "    struct timespec t0, t1;",
          "    clock_gettime(CLOCK_MONOTONIC, &t0);",
          "    for (long i = 0; i < repeats; i++) {",
          '        __asm__ volatile("" ::: "memory");',
          # The volatile sum makes every call observable: without it the
          # compiler keeps the last call only.
          "        _sink += mlp_batch();",
          "    }",
          "    clock_gettime(CLOCK_MONOTONIC, &t1);",
          "    double ns = ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec))"
          f" / ((double)repeats * {BATCH});",
          '    printf("Per sample: %.4f ns\\n", ns);',
          '    printf("Class sum: %d\\n", r);',
          "    return 0;", "}"]
    return "\n".join(c)


def run(coefs, intercepts, X: np.ndarray, ctype: str = "float",
        opt_level: int = 3, cc: str = "cc", runs: int = RUNS,
        min_run_s: float = MIN_RUN_S) -> dict:
    """Compile, time (see cbench.measure) and check against numpy."""
    Xb = np.ascontiguousarray(X[:BATCH], dtype=np.float64)
    if len(Xb) < BATCH:                       # tile a short split up to one batch
        Xb = np.concatenate([Xb] * (-(-BATCH // len(Xb))))[:BATCH]
    ref = int(relu_classes(relu_forward(coefs, intercepts, Xb)).sum())
    T = _tile(ctype)

    with tempfile.TemporaryDirectory(prefix="relu-bench-") as td:
        src, exe, data = Path(td) / "b.c", Path(td) / "b", Path(td) / "in.bin"
        src.write_text(generate_c(coefs, intercepts, ctype=ctype))
        t0 = time.perf_counter()
        r = subprocess.run([cc, f"-O{opt_level}", "-o", str(exe), str(src)],
                           capture_output=True, text=True)
        compile_time = time.perf_counter() - t0
        if r.returncode != 0:
            raise RuntimeError(f"ReLU benchmark compilation failed:\n{r.stderr[:2000]}")
        # T samples after T samples, and inside them input after input.
        np.concatenate([Xb[s:s + T].T.ravel() for s in range(0, BATCH, T)]).astype(
            np.float32 if ctype == "float" else np.float64).tofile(data)
        m = measure([str(exe), str(data)], runs, min_run_s)

    got = int(field(m.pop("stdout"), "Class sum"))
    if got != ref:
        raise AssertionError(
            f"the C kernel's predicted classes sum to {got} on the batch where "
            f"numpy's sum to {ref}: it is not computing this model ({ctype})")
    # A right answer does not prove that the timed loop ran. One core cannot
    # pass ~100 multiply-adds per ns with these vectors.
    macs = int(sum(c.size for c in coefs))
    if macs / m["ns_per_sample"] > 200.0:
        raise AssertionError(f"{m['ns_per_sample']:.4f} ns/sample for {macs} "
                             f"multiply-adds: the timed loop was optimised away")
    return {**m, "macs_per_sample": macs, "compile_time_s": compile_time,
            "ctype": ctype}
