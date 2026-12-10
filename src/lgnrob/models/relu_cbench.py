"""
A C benchmark for the ReLU family, mirroring difflogic's own.

WHY THIS EXISTS. The LGN side is timed by CompiledLogicNet.compile_benchmark:
weights baked into C as constants, one hot batch, a tight loop timed with
clock_gettime inside the process, `__asm__ volatile` barriers and a volatile
sink so nothing is optimised away. Timing the ReLU with numpy against that would
compare a cache-resident hand-compiled kernel with a memory-streaming BLAS call
and report the difference as an architectural result. It is not one.

So this generates the same shape of benchmark for the MLP, and deliberately
copies difflogic's choices rather than improving on them:

  * the same batch of 64 samples per call, so both families amortise call
    overhead over the same number of points;
  * the same `-O{opt_level}` flags and the same compiler, no -march=native on
    one side and not the other;
  * the same barrier/sink discipline;
  * the same divisor convention (repeats * batch), so "per sample" means the
    same thing in both outputs.

The kernel computes the full decision -- every layer plus the `logit > 0`
threshold -- so it is the counterpart of the LGN's `packed_cmp` variant (a
complete class decision), not of `gates` (which produces no decision at all).

CORRECTNESS. The generated program prints the number of positive predictions
over its batch; `run()` refuses to return a timing unless that matches the numpy
reference on the same batch. A fast kernel computing the wrong function is not a
faster model.
"""

from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

BATCH = 64          # matches difflogic's samples-per-packed-word


def _c_array(name: str, arr: np.ndarray, ctype: str) -> str:
    """Always emit an exponent, never a bare integer: `0f` and `1f` are invalid
    C float literals, and numpy formats plenty of weights as exactly that."""
    flat = np.asarray(arr).ravel()
    fmt = "{:.9e}f" if ctype == "float" else "{:.17e}"
    body = ", ".join(fmt.format(float(v)) for v in flat)
    return f"static const {ctype} {name}[{flat.size}] = {{{body}}};"


def generate_c(coefs, intercepts, X: np.ndarray, ctype: str = "float",
               num_warmup: int = 500, num_repeats: int = 200_000) -> str:
    """X must have exactly BATCH rows: the hot batch, replayed every iteration."""
    assert len(X) == BATCH, f"expected {BATCH} rows, got {len(X)}"
    in_dim = coefs[0].shape[0]
    sizes = [in_dim] + [c.shape[1] for c in coefs]
    widest = max(sizes)

    lines = ["#include <stddef.h>", "#include <stdio.h>", "#include <stdlib.h>",
             "#include <time.h>", ""]
    for i, (W, b) in enumerate(zip(coefs, intercepts)):
        lines.append(_c_array(f"W{i}", W, ctype))
        lines.append(_c_array(f"b{i}", b, ctype))
    # The INPUT is read from a file at run time, exactly as difflogic's own
    # benchmark does, and is NOT a compile-time constant. Baking it in lets the
    # compiler prove mlp_batch() is a pure function of constants and hoist the
    # whole call out of the timed loop -- which it does: an early version of
    # this file reported 0.0018 ns/sample for a 325-MAC network, i.e. the loop
    # had been optimised away entirely. The weights stay baked in because that
    # is the model, and it mirrors difflogic compiling gate ops into the code.
    lines += [f"static {ctype} INP[{X.size}];",
              "static volatile int _sink_i = 0;", ""]

    # One sample through the network: dense + ReLU per hidden layer, raw logit
    # out of the last. No final activation, matching the exported graph -- a
    # baked-in sigmoid here would silently change the decision boundary.
    # SAMPLE-MINOR layout: activations live as A[unit * BATCH + sample], so the
    # innermost loop runs over the 64 samples and vectorises cleanly (one AVX2
    # register holds 8 of them). The obvious layout -- a dot product per sample
    # -- cannot vectorise here because the hidden layers are only 4 to 64 units
    # wide, and it measured 47 ns/sample against numpy/BLAS's 25 ns on the same
    # model. This is the same blocking BLAS itself uses, so the comparison is
    # against ReLU's best rather than against a strawman loop.
    lines += [
        f"static __attribute__((noinline)) int mlp_batch(void) {{",
        f"    {ctype} A[{widest * BATCH}], Z[{widest * BATCH}];",
        f"    int positive = 0;",
        f"    for (size_t i = 0; i < {in_dim * BATCH}; ++i) A[i] = INP[i];",
    ]
    for i in range(len(coefs)):
        n_in, n_out = sizes[i], sizes[i + 1]
        last = (i == len(coefs) - 1)
        lines += [
            f"    for (size_t o = 0; o < {n_out}; ++o) {{",
            f"        {ctype} *zo = &Z[o * {BATCH}];",
            f"        for (size_t s = 0; s < {BATCH}; ++s) zo[s] = b{i}[o];",
            f"        for (size_t d = 0; d < {n_in}; ++d) {{",
            f"            const {ctype} w = W{i}[d * {n_out} + o];",
            f"            const {ctype} *ad = &A[d * {BATCH}];",
            f"            for (size_t s = 0; s < {BATCH}; ++s) zo[s] += ad[s] * w;",
            f"        }}",
            ("" if last else
             f"        for (size_t s = 0; s < {BATCH}; ++s) "
             f"zo[s] = zo[s] > 0 ? zo[s] : 0;"),
            f"    }}",
            f"    for (size_t i = 0; i < {n_out * BATCH}; ++i) A[i] = Z[i];",
        ]
    lines += [
        f"    for (size_t s = 0; s < {BATCH}; ++s) positive += (A[s] > 0);",
        f"    return positive;",
        f"}}",
        "",
        "int main(int argc, char **argv) {",
        "    int r = 0;",
        "    if (argc < 2) { fprintf(stderr, \"need data path\\n\"); return 2; }",
        "    FILE *f = fopen(argv[1], \"rb\");",
        "    if (!f) { fprintf(stderr, \"cannot open %s\\n\", argv[1]); return 2; }",
        f"    if (fread(INP, sizeof({ctype}), {X.size}, f) != {X.size}) "
        f"{{ fprintf(stderr, \"short read\\n\"); return 2; }}",
        "    fclose(f);",
        f"    for (int i = 0; i < {num_warmup}; i++) r = mlp_batch();",
        "    _sink_i = r;",
        "    struct timespec t0, t1;",
        "    clock_gettime(CLOCK_MONOTONIC, &t0);",
        f"    for (int i = 0; i < {num_repeats}; i++) {{",
        '        __asm__ volatile("" ::: "memory");',
        # Accumulate into the VOLATILE sink inside the loop. `r = mlp_batch();`
        # is not enough: only the final r is ever observed, so the compiler
        # deletes every call but the last -- which it did, reporting 0.002
        # ns/sample for a 320-MAC network. A volatile read-modify-write each
        # iteration makes every call observable. difflogic does not need this
        # because its kernel writes into an output buffer.
        "        _sink_i += mlp_batch();",
        "    }",
        "    clock_gettime(CLOCK_MONOTONIC, &t1);",
        "    _sink_i = r;",
        f"    double ns = ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec))"
        f" / ((double){num_repeats} * {BATCH});",
        '    printf("Per sample: %.4f ns\\n", ns);',
        '    printf("Positive: %d\\n", r);',
        "    return 0;",
        "}",
    ]
    return "\n".join(lines)


def run(coefs, intercepts, X: np.ndarray, ctype: str = "float",
        opt_level: int = 3, cc: str = "cc", num_repeats: int = 200_000,
        extra_flags: tuple = ()) -> dict:
    """Compile, verify against numpy, and return {ns_per_sample, compile_time_s}."""
    Xb = np.ascontiguousarray(X[:BATCH], dtype=np.float64)
    if len(Xb) < BATCH:                       # tile a short split up to one batch
        Xb = np.concatenate([Xb] * (-(-BATCH // len(Xb))))[:BATCH]

    a = Xb
    for W, b in zip(coefs[:-1], intercepts[:-1]):
        a = np.maximum(a @ W + b, 0.0)
    ref_positive = int(((a @ coefs[-1] + intercepts[-1]).ravel() > 0).sum())

    src = generate_c(coefs, intercepts, Xb, ctype=ctype, num_repeats=num_repeats)
    with tempfile.NamedTemporaryFile("w", suffix=".c", delete=False) as f:
        f.write(src)
        c_path = f.name
    exe = str(Path(tempfile.gettempdir()) / f"relu_bench_{ctype}_{opt_level}")
    t0 = time.perf_counter()
    r = subprocess.run([cc, f"-O{opt_level}", *extra_flags, "-o", exe, c_path],
                       capture_output=True)
    compile_time = time.perf_counter() - t0
    Path(c_path).unlink(missing_ok=True)
    if r.returncode != 0:
        raise RuntimeError(f"ReLU benchmark compilation failed:\n"
                           f"{r.stderr.decode()[:2000]}")

    data_path = Path(tempfile.gettempdir()) / f"relu_bench_in_{ctype}.bin"
    # Transposed to match the kernel's sample-minor layout: INP[d * BATCH + s].
    Xb.T.astype(np.float32 if ctype == "float" else np.float64
                ).ravel(order="C").tofile(data_path)
    out = subprocess.run([exe, str(data_path)], capture_output=True,
                         text=True, timeout=600)
    if out.returncode != 0:
        raise RuntimeError(f"ReLU benchmark run failed: {out.stderr[:500]}")
    ns = pos = None
    for line in out.stdout.splitlines():
        if line.startswith("Per sample:"):
            ns = float(line.split(":")[1].strip().split()[0])
        elif line.startswith("Positive:"):
            pos = int(line.split(":")[1])
    if ns is None or pos is None:
        raise RuntimeError(f"unparsable benchmark output: {out.stdout!r}")
    if pos != ref_positive:
        raise AssertionError(
            f"the C kernel predicts {pos} positives on the batch where numpy "
            f"predicts {ref_positive} -- it is not computing this model "
            f"({ctype}); its timing is meaningless")

    # PLAUSIBILITY GUARD. A correct result proves the kernel computes the right
    # function, not that the timed loop actually ran it: dead-store elimination
    # can delete every call but the last while main() still prints the right
    # answer. So the implied arithmetic rate is checked against something no
    # single core can do. MAX_MACS_PER_NS is deliberately generous -- ~8 MACs
    # per cycle from AVX2 FMA at ~5 GHz is about 40 -- so this only fires on
    # results that are physically impossible, never on merely fast ones.
    macs = int(sum(c.size for c in coefs))
    MAX_MACS_PER_NS = 200.0
    if ns > 0 and macs / ns > MAX_MACS_PER_NS:
        raise AssertionError(
            f"{ns:.4f} ns/sample for {macs} MACs implies {macs/ns:.0f} MACs/ns, "
            f"which no single core can sustain -- the timed loop was optimised "
            f"away rather than executed. Check that mlp_batch()'s result is "
            f"consumed inside the loop and that INP is not a compile-time "
            f"constant.")
    return {"ns_per_sample": ns, "macs_per_sample": macs,
            "macs_per_ns": macs / ns if ns else None,
            "compile_time_s": compile_time,
            "ctype": ctype, "opt_level": opt_level,
            "flags": list(extra_flags), "batch": BATCH,
            "n_positive": pos, "verified": True}
