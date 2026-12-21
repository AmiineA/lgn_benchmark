"""
Fast CPU inference of a trained logic gate network: the network is written out
as C, compiled, and evaluated on `bits` samples at once.

    from lgnrob.models.vector_lgn import VectorLGN

    fast = VectorLGN(model)            # a trained difflogic Sequential
    classes = fast.predict(X)          # X: bool array (samples, inputs)
    fast.source                        # the C code, usable without Python

Petersen et al. (2022) evaluate 64 samples per operation by packing them into an
int64, and note that vector instructions would be faster still. This module adds
two things to their scheme:

  * wider words: with bits=256, one AVX2 instruction evaluates a gate on 256
    samples (bits=512 for AVX-512, bits=64 for plain integers);
  * carry-save counting of the output neurons: about 5 operations per neuron,
    where adding them one by one to a binary counter takes 2 per counter bit,
    and a class decision taken on packed bits for any number of classes.

Predictions are those of the trained model, ties included: the first class with
the highest count wins, as with argmax. The C code uses GCC's vector
extensions and runs on one thread.
"""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from lgnrob.models.inference_artifact import lgn_inference_arrays

# difflogic's sixteen gates, in its own order (see inference_artifact._OPS).
GATES = ("(V){0}", "a & b", "a & ~b", "a", "~a & b", "b", "a ^ b", "a | b",
         "~(a | b)", "~(a ^ b)", "~b", "a | ~b", "~a", "~a | b", "~(a & b)",
         "~(V){0}")

# Most gates in one C function. A network that fits in one is written with a local
# variable per gate, which the compiler can keep in registers. Compilers take more
# than linear time in the length of a function, so a larger network is cut into
# several, which pass whole layers through memory.
GATES_PER_FUNCTION = 2000

RUNTIME = r"""
/* Writes the number of ones among x[0..n), sample by sample, as the BITS binary
   digits count[0] (lowest) to count[BITS - 1]. Overwrites x: each pass adds up
   one digit with full adders and leaves the carries, half as many, for the
   next digit. */
static void count_ones(V *x, size_t n, V *count) {
    for (int digit = 0; digit < BITS; ++digit) {
        size_t carries = 0, i = 1;
        V sum = n ? x[0] : (V){0};
        for (; i + 1 < n; i += 2) {
            const V a = x[i], b = x[i + 1], half = sum ^ a;
            x[carries++] = (sum & a) | (half & b);
            sum = half ^ b;
        }
        if (i < n) {
            const V a = x[i];
            x[carries++] = sum & a;
            sum ^= a;
        }
        count[digit] = sum;
        n = carries;
    }
}

/* Classes of one batch of packed samples, as CLASS_BITS binary digits. */
static __attribute__((noinline)) void classify(const V *in, V *cls, V *work) {
    V *out = network(in, work);
    V best[BITS], count[BITS];
    count_ones(out, GROUP, best);
    for (int d = 0; d < CLASS_BITS; ++d) cls[d] = (V){0};
    for (int c = 1; c < CLASSES; ++c) {
        count_ones(out + (size_t)c * GROUP, GROUP, count);
        V more = {0}, equal = ~(V){0};
        for (int d = BITS - 1; d >= 0; --d) {
            more |= equal & count[d] & ~best[d];
            equal &= ~(count[d] ^ best[d]);
        }
        for (int d = 0; d < BITS; ++d) best[d] ^= more & (best[d] ^ count[d]);
        for (int d = 0; d < CLASS_BITS; ++d)
            cls[d] = (c >> d & 1) ? (cls[d] | more) : (cls[d] & ~more);
    }
}

/* Packs n <= SAMPLES rows of INPUTS booleans: bit s of in[i] is input i of row s. */
static void pack(const uint8_t *rows, size_t n, V *in) {
    uint64_t *words = (uint64_t *)in;
    memset(in, 0, INPUTS * sizeof(V));
    for (size_t s = 0; s < n; ++s)
        for (size_t i = 0; i < INPUTS; ++i)
            words[i * LANES + s / 64] |= (uint64_t)(rows[s * INPUTS + i] != 0) << (s % 64);
}

static V *allocate(void) {
    return aligned_alloc(sizeof(V), (INPUTS + WORK) * sizeof(V));
}

/* Classes of n rows of INPUTS booleans. Returns 0, or -1 without memory. */
int lgn_predict(const uint8_t *rows, size_t n, int32_t *classes) {
    V *in = allocate(), cls[CLASS_BITS];
    if (!in) return -1;
    const uint64_t *digits = (const uint64_t *)cls;
    for (size_t start = 0; start < n; start += SAMPLES) {
        const size_t m = n - start < SAMPLES ? n - start : SAMPLES;
        pack(rows + start * INPUTS, m, in);
        classify(in, cls, in + INPUTS);
        for (size_t s = 0; s < m; ++s) {
            int32_t c = 0;
            for (int d = 0; d < CLASS_BITS; ++d)
                c |= (int32_t)(digits[d * LANES + s / 64] >> (s % 64) & 1) << d;
            classes[start + s] = c;
        }
    }
    free(in);
    return 0;
}

/* Nanoseconds per sample to classify the first SAMPLES rows `batches` times,
   already packed, after `warmup` untimed batches. Negative without memory. */
double lgn_time(const uint8_t *rows, long warmup, long batches) {
    V *in = allocate(), cls[CLASS_BITS];
    if (!in) return -1;
    struct timespec t0, t1;
    pack(rows, SAMPLES, in);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (long i = -warmup; i < batches; ++i) {
        if (i == 0) clock_gettime(CLOCK_MONOTONIC, &t0);
        classify(in, cls, in + INPUTS);
        __asm__ volatile("" : : "r"(cls) : "memory");   /* keeps every call */
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    free(in);
    return ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec))
           / ((double)batches * SAMPLES);
}
"""


def generate_c(layers: list[tuple[np.ndarray, np.ndarray]], n_inputs: int,
               n_classes: int, bits: int = 256) -> str:
    """C source of a network given as [(gate ids, input pairs)] per layer."""
    if bits not in (64, 128, 256, 512):
        raise ValueError(f"bits must be 64, 128, 256 or 512, not {bits}")
    widths = [len(ops) for ops, _ in layers]
    if n_classes < 2 or widths[-1] % n_classes:
        raise ValueError(f"{widths[-1]} output neurons for {n_classes} classes")
    group, widest = widths[-1] // n_classes, max(widths)
    vector = "may_alias" if bits == 64 else f"vector_size({bits // 8}), may_alias"
    c = ["/* Generated by lgnrob.models.vector_lgn. */",
         "#define _POSIX_C_SOURCE 200112L",
         "#include <stddef.h>", "#include <stdint.h>", "#include <stdlib.h>",
         "#include <string.h>", "#include <time.h>", "",
         f"#define INPUTS {n_inputs}", f"#define CLASSES {n_classes}",
         f"#define GROUP {group}            /* output neurons per class */",
         f"#define BITS {group.bit_length()}              /* digits of a class count */",
         f"#define CLASS_BITS {(n_classes - 1).bit_length()}",
         f"#define SAMPLES {bits}         /* per batch */",
         f"#define LANES {bits // 64}",
         f"#define WORK {2 * widest}          /* two layers of neurons */",
         f"typedef uint64_t V __attribute__(({vector}));", ""]

    write = _one_function if sum(widths) <= GATES_PER_FUNCTION else _several_functions
    return "\n".join(c + write(layers, widest)) + RUNTIME


def _gate(op: int, a: str, b: str) -> str:
    return "".join({"a": a, "b": b}.get(ch, ch) for ch in GATES[int(op)])


def _one_function(layers, widest: int) -> list[str]:
    c = ["static inline V *network(const V *in, V *work) {"]
    for l, (ops, pairs) in enumerate(layers):
        x = "in[{}]" if l == 0 else f"g{l - 1}_{{}}"
        y = "work[{}]" if l == len(layers) - 1 else f"const V g{l}_{{}}"
        c += [f"    {y.format(g)} = {_gate(op, x.format(a), x.format(b))};"
              for g, (op, (a, b)) in enumerate(zip(ops, pairs))]
    return c + ["    return work;", "}"]


def _several_functions(layers, widest: int) -> list[str]:
    """Layers alternate between the two halves of the work space."""
    c, calls = [], []
    for l, (ops, pairs) in enumerate(layers):
        source = "in" if l == 0 else f"work + {(l - 1) % 2 * widest}"
        for part, start in enumerate(range(0, len(ops), GATES_PER_FUNCTION)):
            c.append(f"static __attribute__((noinline)) void layer_{l}_{part}"
                     f"(const V *restrict x, V *restrict y) {{")
            for g in range(start, min(start + GATES_PER_FUNCTION, len(ops))):
                a, b = pairs[g]
                c.append(f"    y[{g}] = {_gate(ops[g], f'x[{a}]', f'x[{b}]')};")
            c += ["}", ""]
            calls.append(f"    layer_{l}_{part}({source}, work + {l % 2 * widest});")
    return c + ["static inline V *network(const V *in, V *work) {", *calls,
                f"    return work + {(len(layers) - 1) % 2 * widest};", "}"]


class VectorLGN:
    """A trained difflogic model (LogicLayers, then GroupSum), compiled."""

    def __init__(self, model, bits: int = 256, cc: str = "gcc",
                 flags: tuple[str, ...] = ("-O3", "-march=native")):
        arrays = lgn_inference_arrays(model)
        layers = [(arrays[f"ops_{i}"], arrays[f"conn_{i}"])
                  for i in range(int(arrays["n_layers"]))]
        first = next(m for m in model.modules() if hasattr(m, "in_dim"))
        self.n_inputs, self.bits = int(first.in_dim), bits
        self.source = generate_c(layers, self.n_inputs, int(arrays["n_classes"]), bits)

        with tempfile.TemporaryDirectory(prefix="vector-lgn-") as td:
            src, lib = Path(td) / "lgn.c", Path(td) / "lgn.so"
            src.write_text(self.source)
            r = subprocess.run([cc, *flags, "-shared", "-fPIC", "-o", str(lib), str(src)],
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"{cc} failed:\n{r.stderr[:2000]}")
            self._lib = ctypes.CDLL(str(lib))       # stays loaded without its file
        rows = np.ctypeslib.ndpointer(np.uint8, ndim=2, flags="C_CONTIGUOUS")
        self._lib.lgn_predict.argtypes = [
            rows, ctypes.c_size_t, np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")]
        self._lib.lgn_predict.restype = ctypes.c_int
        self._lib.lgn_time.argtypes = [rows, ctypes.c_long, ctypes.c_long]
        self._lib.lgn_time.restype = ctypes.c_double

    def _rows(self, X) -> np.ndarray:
        X = np.ascontiguousarray(np.asarray(X) != 0, dtype=np.uint8)
        if X.ndim != 2 or X.shape[1] != self.n_inputs:
            raise ValueError(f"expected (samples, {self.n_inputs}) inputs, got {X.shape}")
        return X

    def predict(self, X) -> np.ndarray:
        """Class of every row of X (boolean, or 0/1). Packing included."""
        X = self._rows(X)
        classes = np.empty(len(X), dtype=np.int32)
        if self._lib.lgn_predict(X, len(X), classes) != 0:
            raise MemoryError("lgn_predict could not allocate its work space")
        return classes

    def measure(self, X, **protocol) -> dict:
        """Time per sample on packed inputs, with the protocol of cbench."""
        from lgnrob.models.cbench import measure_batches

        X = self._rows(X)
        X = np.ascontiguousarray(X[np.arange(self.bits) % len(X)])

        def once(batches: int) -> float:
            ns = self._lib.lgn_time(X, 500, batches)
            if ns < 0:
                raise MemoryError("lgn_time could not allocate its work space")
            return ns

        return measure_batches(once, self.bits, **protocol)
