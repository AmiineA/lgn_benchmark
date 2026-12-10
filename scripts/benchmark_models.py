#!/usr/bin/env python3
"""
The benchmark table: accuracy, training time, inference time and memory
footprint for the 6 selected models (3 LGN rungs + 3 ReLU rungs) per dataset.

    python scripts/benchmark_models.py                  # every dataset
    python scripts/benchmark_models.py --dataset compas
    python scripts/benchmark_models.py --table          # re-render, no re-measure

BEST OF EACH FAMILY. Every engine that can run the trained model is timed, and
the fastest one is reported. The question the table answers is "how fast is this
model if you deploy it well", so handicapping either family with an engine
nobody would ship would answer a different question:

  LGN    CompiledLogicNet (C, num_bits in {8,16,32,64}, 64 samples per int64
         word); PackBitsTensor on CUDA (difflogic's bit-packed GPU kernel);
         plain torch on CPU and CUDA.
  ReLU   numpy/BLAS in float32 and float64; torch on CPU and CUDA; sklearn's
         own predict().

ReLU therefore gets a GPU path too -- the same trained weights on a different
engine -- so the comparison is not "GPU family versus CPU family". TRAINING is
the one place ReLU has no GPU option, because sklearn's MLPClassifier has none;
that is not a handicap imposed here, since a torch reimplementation measures
4.8x SLOWER at these sizes (adult/8x8: 193.9 s CUDA vs 40.0 s sklearn CPU --
at 553 parameters and batch 200 every step is kernel-launch-bound).

Because the winning engines differ, an LGN/ReLU speed ratio compares TOOLCHAINS
as well as architectures. The per-engine numbers are all kept in the json so the
report can say which comparison it is making.

TIMING. Warm-ups discarded, then REPEATS measured passes, and the MEDIAN is the
headline (min/MAD/max also recorded). Median rather than minimum is a deliberate
divergence from lgn_benchmark, which reports minima -- so numbers here are NOT
directly comparable with numbers published from that repo, and the report must
not mix them. CUDA engines synchronise inside the timed region, or they would
measure kernel launch rather than execution. Compile time is recorded but
excluded from inference: it is a one-off deployment cost.

SMALL TEST SPLITS ARE TILED. students has 79 test rows and german_credit 200,
where a single pass measures call overhead rather than throughput -- LGN reads
3.5x its steady-state cost there, ReLU only 1.2x, which would flatter ReLU for
no reason but split size. Inference is timed on the test split repeated up to
>= BENCH_MIN_SAMPLES rows and divided by that count. This is sound because both
paths are data-independent in control flow: the compiled LGN is branch-free
bitwise ops and the ReLU pass is a dense matmul, so a repeated row costs exactly
what a distinct one does. Accuracy is always computed on the TRUE split, and the
untiled timing is recorded alongside.

MEMORY FOOTPRINT is the size of the model in a form that can actually run
inference -- see lgnrob.models.inference_artifact. Neither training checkpoint
qualifies: an LGN .pt holds [k,16] float32 soft gate mixtures that exist only
for backprop, and a ReLU .joblib pickles optimiser state and loss curves. Both
families are exported to the arrays a forward pass touches, and the export is
rejected unless it reproduces every prediction exactly.
"""

from __future__ import annotations

import os

# Before numpy/torch import: BLAS reads these once at library init. Unpinned,
# numpy would use every core for the ReLU matmul while the compiled LGN kernel
# stays single-threaded, and the comparison would measure core count.
# lgn_benchmark achieves the same thing per call (nthread=1, n_jobs=1); the
# numpy path has no such argument, so it must be done through the environment.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from lgnrob.datasets.loaders import load_for_lgn, load_for_relu  # noqa: E402
from lgnrob.models import inference_artifact as IA  # noqa: E402
from lgnrob.models.lgn import build_lgn, load_lgn_checkpoint  # noqa: E402

RUNGS = ("small", "mid", "large")
SEL_ROOT = REPO / "results" / "selected_models"

WARMUPS = 3
REPEATS = 20
MIN_REPEATS = 5
# Per-engine wall-clock budget. The engines differ by orders of magnitude --
# plain torch evaluates all SIXTEEN gate ops per gate even in eval mode (it
# one-hots the argmax and still runs bin_op_s), so it costs ~16x the compiled
# kernel and would otherwise set the runtime of the whole sweep on its own.
# Fast engines still get the full REPEATS; slow ones get fewer, never below
# MIN_REPEATS, and the count actually used is recorded per engine.
ENGINE_BUDGET_S = 1.5

# Chosen from the measured convergence curve, not picked round -- rerun
# scripts/probe_batch_convergence.py to reproduce it. Per-sample cost is
# overhead-dominated below ~2048 rows (students/LGN reads 68.8 ns at 128 rows
# against 28.9 at 2048) and has plateaued by 8192. Going FURTHER is not free
# and not neutral: at 65536 rows the ReLU activations stop fitting in cache and
# its per-sample cost climbs 28 -> 37 ns while the LGN, whose working set is
# packed bits, stays flat. A larger batch would therefore hand the LGN a ~1.3x
# win that is a cache effect rather than a property of either model. 8192 is
# the smallest batch at which both families have converged.
BENCH_MIN_SAMPLES = 8192
COMPILED_NUM_BITS = (8, 16, 32, 64)
PACKBITS_COUNTS = (32, 64)
CUDA = torch.cuda.is_available()

# The C regime.
#
# -march=native BY DEFAULT: each family gets every instruction the machine
# actually has, which is what "compare the best of each" means. Pinning to a
# fixed ISA would deliberately leave performance unused -- mostly the ReLU's,
# since vector FMA is what its matmul wants, while the LGN is bitwise int64
# work and barely moves (1.588 -> 1.571 ns under native).
#
# Reproducibility comes from RECORDING the machine, not from constraining the
# compiler: the cpu model, the exact flags and the thread caps are all written
# into the results and printed above the table, and the whole benchmark is one
# SLURM job rather than an array, so every row of a given table is measured on
# a single node. --cbench-pin-isa is available for a run that must stay
# byte-comparable with one taken on different hardware.
#
# The flag rides on the compiler NAME because difflogic's compile_benchmark
# exposes only -O{level}; a wrapper is the only way to hand BOTH families
# identical flags, and unequal flags would be a real thumb on the scale.
CBENCH_REPEATS = 200_000
CBENCH_ISA = ("-mavx2", "-mfma")
CBENCH_CC = "gcc"


def _cpu_model() -> str:
    """Recorded with every result. Timings are only comparable across runs on
    the same CPU, and the way that goes wrong is nobody noticing it changed."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def _tile_to(X, min_n=BENCH_MIN_SAMPLES, multiple=64):
    n = len(X)
    target = max(min_n, n)
    target = ((target + multiple - 1) // multiple) * multiple
    return np.concatenate([X] * (-(-target // n)))[:target]


def _stats(v):
    a = np.asarray(v, dtype=np.float64)
    med = float(np.median(a))
    return {"median": med, "mad": float(np.median(np.abs(a - med))),
            "min": float(a.min()), "max": float(a.max()), "n": len(a)}


def _per_sample(st, n):
    return {k: (v / n if k != "n" else v) for k, v in st.items()}


def _timeit(fn, warmups=WARMUPS, repeats=REPEATS, budget=ENGINE_BUDGET_S):
    """Warm up, then measure under a wall-clock budget.

    The first warm-up call doubles as the probe that sets the repeat count: an
    engine costing 200 ms per call gets MIN_REPEATS passes rather than 20, so
    one slow engine cannot set the runtime of the entire sweep. The count used
    is returned so the table can never imply more samples than were taken.
    """
    t0 = time.perf_counter()
    fn()
    probe = time.perf_counter() - t0
    for _ in range(max(0, warmups - 1)):
        fn()
    n = repeats if probe <= 0 else int(min(repeats, max(MIN_REPEATS, budget // probe)))
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return out


def _sync():
    if CUDA:
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# Engine sweeps. Each returns {engine_name: (raw_fn, e2e_fn, predictions)}.
# `raw` evaluates the model with inputs already in the engine's native form on
# the right device; `e2e` starts from a host array and ends at class labels,
# so it carries packing and host/device transfer.
# ---------------------------------------------------------------------------

def lgn_engines(ckpt_path: Path, Xtest_bool: np.ndarray, Xbench_bool: np.ndarray):
    from difflogic import CompiledLogicNet, PackBitsTensor

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    model, _ = load_lgn_checkpoint(ckpt_path, device="cpu")
    model.eval()

    Xt = torch.tensor(Xbench_bool, dtype=torch.float32)
    with torch.no_grad():
        ref = model(torch.tensor(Xtest_bool, dtype=torch.float32)).argmax(-1).numpy()

    engines, extra = {}, {}
    n_bench = len(Xbench_bool)

    # --- compiled C, one entry per word width ---
    for nb in COMPILED_NUM_BITS:
        if n_bench % nb:
            continue
        t0 = time.perf_counter()
        c = CompiledLogicNet(model, num_bits=nb)
        c.compile(opt_level=3)
        extra[f"compile_time_s_bits{nb}"] = time.perf_counter() - t0
        n_it = n_bench // nb
        Xp = Xbench_bool.reshape(-1).astype(np.bool_)
        buf = np.zeros(n_bench * c.num_classes, dtype=np.int32)

        def _raw(c=c, Xp=Xp, buf=buf, n_it=n_it):
            c.lib_fn(Xp, buf, n_it)

        def _e2e(c=c, buf=buf, n_it=n_it, nb=nb):
            p = Xbench_bool.reshape(-1).astype(np.bool_)
            c.lib_fn(p, buf, n_it)
            return buf.reshape(n_bench, c.num_classes).argmax(-1)

        engines[f"compiled_c_bits{nb}"] = (_raw, _e2e)

    # --- difflogic's CUDA bit-packed kernel ---
    if CUDA:
        g = build_lgn(meta["in_dim"], meta["C"], meta["k"], meta["l"],
                      meta["tau"], device="cuda").cuda()
        g.load_state_dict(ck["model_state"])
        g.eval()
        Xb_cuda = torch.tensor(Xbench_bool, dtype=torch.bool).cuda()
        for bc in PACKBITS_COUNTS:
            try:
                with torch.no_grad():
                    g(PackBitsTensor(Xb_cuda.clone(), bit_count=bc))
            except Exception:
                continue

            # LogicLayer.forward_cuda_eval is documented "WARNING: this is an
            # in-place operation" -- it overwrites x.t. A PackBitsTensor is
            # therefore CONSUMED by a forward pass and cannot be reused across
            # timing repeats, so one must be built inside every call. That makes
            # this engine's "raw" number include its own packing, unlike the
            # compiled kernel whose raw excludes it: packbits is measured
            # conservatively, never flatteringly.
            def _raw(g=g, bc=bc, Xb_cuda=Xb_cuda):
                with torch.no_grad():
                    g(PackBitsTensor(Xb_cuda.clone(), bit_count=bc)).argmax(-1)
                _sync()

            def _e2e(g=g, bc=bc, Xbench_bool=Xbench_bool):
                with torch.no_grad():
                    t = torch.tensor(Xbench_bool, dtype=torch.bool).cuda()
                    r = g(PackBitsTensor(t, bit_count=bc)).argmax(-1).cpu().numpy()
                _sync()
                return r

            engines[f"packbits_cuda_{bc}"] = (_raw, _e2e)

        gd = build_lgn(meta["in_dim"], meta["C"], meta["k"], meta["l"],
                       meta["tau"], device="cuda").cuda()
        gd.load_state_dict(ck["model_state"])
        gd.eval()
        Xt_cuda = Xt.cuda()

        def _raw_tc(gd=gd, Xt_cuda=Xt_cuda):
            with torch.no_grad():
                gd(Xt_cuda).argmax(-1)
            _sync()

        def _e2e_tc(gd=gd, Xt=Xt):
            with torch.no_grad():
                r = gd(Xt.cuda()).argmax(-1).cpu().numpy()
            _sync()
            return r

        engines["torch_cuda"] = (_raw_tc, _e2e_tc)

    # --- plain torch on CPU: the honest floor ---
    def _raw_t(model=model, Xt=Xt):
        with torch.no_grad():
            model(Xt).argmax(-1)

    engines["torch_cpu"] = (_raw_t, lambda: model(Xt).argmax(-1).numpy())

    # Minimal inference artifact (also the numpy reference evaluator).
    arrays = IA.lgn_inference_arrays(model)
    IA.verify_lgn(model, arrays, Xtest_bool)
    extra["footprint_bytes"] = IA.array_bytes(arrays)
    extra["n_gates"] = meta["k"] * meta["l"]

    def _raw_np(arrays=arrays, Xbench_bool=Xbench_bool):
        IA.lgn_predict(arrays, Xbench_bool)

    engines["numpy_bool"] = (_raw_np, lambda: IA.lgn_predict(arrays, Xbench_bool))
    return engines, ref, extra


def relu_engines(npz_path: Path, Xtest: np.ndarray, Xbench: np.ndarray):
    with np.load(npz_path) as z:
        nL = sum(1 for k in z.files if k.startswith("W"))
        coefs = [z[f"W{i}"] for i in range(nL)]
        inter = [z[f"b{i}"] for i in range(nL)]

    def fwd(A, W, B):
        for w, b in zip(W[:-1], B[:-1]):
            A = np.maximum(A @ w + b, 0.0)
        return (A @ W[-1] + B[-1]).ravel()

    ref = (fwd(np.asarray(Xtest, np.float64), coefs, inter) > 0).astype(np.int64)

    engines, extra = {}, {}
    for name, dt in (("numpy_f64", np.float64), ("numpy_f32", np.float32)):
        W = [np.ascontiguousarray(c, dt) for c in coefs]
        B = [np.ascontiguousarray(b, dt) for b in inter]
        Xb = np.ascontiguousarray(Xbench, dt)
        engines[name] = (lambda W=W, B=B, Xb=Xb: fwd(Xb, W, B),
                         lambda W=W, B=B, Xb=Xb: (fwd(Xb, W, B) > 0).astype(np.int64))

    tW = [torch.tensor(np.ascontiguousarray(c, np.float32)) for c in coefs]
    tB = [torch.tensor(np.ascontiguousarray(b, np.float32)) for b in inter]

    def tfwd(A, W, B):
        for w, b in zip(W[:-1], B[:-1]):
            A = torch.relu(A @ w + b)
        return (A @ W[-1] + B[-1]).ravel()

    Xt = torch.tensor(np.ascontiguousarray(Xbench, np.float32))

    def _raw_cpu():
        with torch.no_grad():
            tfwd(Xt, tW, tB)

    engines["torch_cpu"] = (
        _raw_cpu,
        lambda: (tfwd(Xt, tW, tB) > 0).to(torch.int64).numpy())

    if CUDA:
        cW = [w.cuda() for w in tW]
        cB = [b.cuda() for b in tB]
        Xc = Xt.cuda()

        def _raw_cuda():
            with torch.no_grad():
                tfwd(Xc, cW, cB)
            _sync()

        def _e2e_cuda():
            with torch.no_grad():
                r = (tfwd(Xt.cuda(), cW, cB) > 0).to(torch.int64).cpu().numpy()
            _sync()
            return r

        engines["torch_cuda"] = (_raw_cuda, _e2e_cuda)

    arrays = IA.relu_inference_arrays(coefs, inter, dtype=np.float32)
    try:
        IA.verify_relu(coefs, inter, arrays, Xtest)
        extra["footprint_dtype"] = "float32"
    except AssertionError:
        arrays = IA.relu_inference_arrays(coefs, inter, dtype=np.float64)
        IA.verify_relu(coefs, inter, arrays, Xtest)
        extra["footprint_dtype"] = "float64"
    extra["footprint_bytes"] = IA.array_bytes(arrays)
    return engines, ref, extra


# ---------------------------------------------------------------------------
# The C regime: both families compiled to C, weights baked in, ONE hot batch of
# 64 samples replayed in a loop timed by clock_gettime inside the process, same
# compiler and same flags. This is the regime published LGN inference numbers
# come from, and the Python engines above cannot reach it -- not because of the
# argmax, but because lib_fn re-packs its bool input, mallocs three buffers and
# crosses the Python/C boundary on every call. Reported SEPARATELY from the
# streaming numbers rather than mixed with them: a hot 64-sample working set is
# a compute-bound microbenchmark, not deployed throughput, and the two answer
# different questions.
# ---------------------------------------------------------------------------

def cbench_lgn(model, X_bool: np.ndarray, in_dim: int, cc: str) -> dict:
    """difflogic's own benchmark, over its variants.

    'gates' is recorded but is NOT a prediction cost: it stops before GroupSum
    and yields no class decision. 'packed_cmp' is the fastest variant that
    actually decides a class -- it compares the two class counts in packed form,
    so there is no per-sample unpack and no argmax at all. It is only defined
    for 2 classes, which every dataset in this study is.
    """
    import subprocess
    from difflogic import CompiledLogicNet

    chunk = np.zeros(in_dim, dtype=np.uint64)
    for b in range(64):
        idx = np.nonzero(X_bool[b % len(X_bool)])[0]
        chunk[idx] |= np.uint64(1) << np.uint64(b)
    dp = Path(tempfile.gettempdir()) / "lgn_cbench_in.bin"
    chunk.astype("<u8").tofile(dp)

    c = CompiledLogicNet(model, num_bits=64)
    c.cpu_compiler = cc
    out = {}
    for v in ("gates", "packed_cmp", "full_gs"):
        try:
            exe = c.compile_benchmark(str(dp), num_warmup=500,
                                      num_repeats=CBENCH_REPEATS,
                                      opt_level=3, variant=v)
            r = subprocess.run([exe], capture_output=True, text=True, timeout=900)
            out[v] = float(r.stdout.split(":")[1].strip().split()[0])
        except Exception as exc:
            out[v] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
    return out


def cbench_relu(coefs, intercepts, X: np.ndarray, cc: str) -> dict:
    """The matching benchmark for the MLP: same 64-sample hot batch, same
    compiler and flags, same barrier/sink discipline, and the full decision
    (every layer plus the logit>0 threshold) so it is the counterpart of
    packed_cmp rather than of gates. See lgnrob.models.relu_cbench."""
    from lgnrob.models import relu_cbench as RC

    out = {}
    for ctype in ("float", "double"):
        try:
            out[ctype] = RC.run(coefs, intercepts, X, ctype=ctype, opt_level=3,
                                cc=cc, num_repeats=CBENCH_REPEATS)["ns_per_sample"]
        except Exception as exc:
            out[ctype] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
    return out


def bench_one(family, dataset, rung, cfg, seed, time_inference=True,
              run_cbench=False):
    if family == "lgn":
        d = SEL_ROOT / "lgn" / rung / dataset
        stem = f"lgn_l{cfg['l']}_k{cfg['k']}_tau{cfg['tau']:g}_seed{seed}"
        art, rec_p = d / f"{stem}.pt", d / f"{stem}.json"
    else:
        d = SEL_ROOT / "relu" / rung / dataset
        stem = f"relu_{cfg['arch']}_seed{seed}"
        art, rec_p = d / f"{stem}_weights.npz", d / f"{stem}.json"
    if not (art.is_file() and rec_p.is_file()):
        return None
    rec = json.loads(rec_p.read_text())

    if family == "lgn":
        loaders, _, _, C, in_dim = load_for_lgn(dataset, seed=seed, batch_size=512)
        X = torch.cat([x for x, _ in loaders.test]).numpy()
        y = torch.cat([yb for _, yb in loaders.test]).numpy()
        Xt = X.astype(bool)
    else:
        _, _, X, y, C, in_dim = load_for_relu(dataset, seed=seed)
        Xt = np.ascontiguousarray(X, np.float64)
    n = len(y)

    out = {
        "family": family, "dataset": dataset, "rung": rung, "seed": seed,
        "in_dim": in_dim, "n_test": n,
        "test_accuracy": rec["test_accuracy"],
        "train_accuracy": rec["train_accuracy"],
        "train_time_s": rec["train_time_s"],
        "train_device": rec.get("device", "cpu"),
        "bytes_original_artifact": (art.with_suffix(".pt").stat().st_size
                                    if family == "lgn"
                                    else (d / f"{stem}.joblib").stat().st_size),
    }
    if family == "lgn":
        out.update(k=cfg["k"], l=cfg["l"], tau=cfg["tau"])
    else:
        out.update(arch=cfg["arch"], n_parameters=rec["n_parameters"],
                   n_iter=rec["n_iter"], converged=rec["converged"])

    Xbench = _tile_to(Xt)
    n_bench = len(Xbench)
    build = lgn_engines if family == "lgn" else relu_engines
    engines, ref, extra = build(art, Xt, Xbench)
    out.update(extra)
    out["n_bench"] = n_bench

    acc = float((ref == y).mean())
    if abs(acc - rec["test_accuracy"]) > 1e-9:
        raise AssertionError(
            f"{family}/{dataset}/{rung}/seed{seed}: reference engine gives "
            f"accuracy {acc:.10f}, training record says {rec['test_accuracy']:.10f}")

    if not time_inference:
        out["engines"] = None
        return out

    per_engine = {}
    for name, (raw_fn, e2e_fn) in engines.items():
        try:
            raw_t = _timeit(raw_fn)
            e2e_t = _timeit(e2e_fn)
        except Exception as exc:                     # engine unusable here
            per_engine[name] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        per_engine[name] = {
            "raw_per_sample_s": _per_sample(_stats(raw_t), n_bench),
            "e2e_per_sample_s": _per_sample(_stats(e2e_t), n_bench),
        }
    ok = {k: v for k, v in per_engine.items() if "error" not in v}
    if not ok:
        raise RuntimeError(f"{family}/{dataset}/{rung}/seed{seed}: every engine failed")
    # The raw and e2e winners are chosen SEPARATELY, because they are not the
    # same engine: on CUDA the forward pass is the fastest thing available while
    # the host/device round trip dominates end to end (students/relu: torch_cuda
    # is 26.6 ns raw but 318 ns e2e, where numpy_f32 is 31.6 / 26.2). Reporting
    # the raw winner's e2e would libel a good engine with a number that belongs
    # to a different deployment question.
    best_raw = min(ok, key=lambda k: ok[k]["raw_per_sample_s"]["median"])
    best_e2e = min(ok, key=lambda k: ok[k]["e2e_per_sample_s"]["median"])
    if run_cbench:
        if family == "lgn":
            m, _ = load_lgn_checkpoint(art, device="cpu")
            m.eval()
            cb = cbench_lgn(m, Xt, in_dim, CBENCH_CC)
            # 'gates' produces no class decision, so it can never be the
            # reported prediction cost -- only variants that decide a class are
            # eligible to win.
            eligible = ("packed_cmp", "full_gs")
        else:
            with np.load(art) as z:
                nL = sum(1 for k in z.files if k.startswith("W"))
                cf = [z[f"W{i}"] for i in range(nL)]
                ic = [z[f"b{i}"] for i in range(nL)]
            cb = cbench_relu(cf, ic, Xt, CBENCH_CC)
            eligible = ("float", "double")
        out["cbench"] = cb
        ok_cb = {k: v for k, v in cb.items()
                 if k in eligible and not isinstance(v, dict)}
        if ok_cb:
            bw = min(ok_cb, key=ok_cb.get)
            out["cbench_best_variant"] = bw
            out["t_infer_c_ns_per_sample"] = ok_cb[bw]

    out["engines"] = per_engine
    out["best_engine"] = best_raw
    out["best_engine_e2e"] = best_e2e
    out["t_infer_raw_per_sample_s"] = ok[best_raw]["raw_per_sample_s"]
    out["t_infer_e2e_per_sample_s"] = ok[best_e2e]["e2e_per_sample_s"]
    return out


def aggregate(runs, timed):
    def ms(key, src=None):
        v = [r[key] for r in (src or runs) if r.get(key) is not None]
        return {"mean": statistics.fmean(v),
                "std": statistics.pstdev(v) if len(v) > 1 else 0.0, "n": len(v)}

    def md(key):
        v = [r[key]["median"] for r in timed]
        m = float(np.median(v))
        return {"median": m, "mad": float(np.median(np.abs(np.asarray(v) - m))),
                "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)}

    r0 = runs[0]
    o = {
        "family": r0["family"], "dataset": r0["dataset"], "rung": r0["rung"],
        "n_seeds_accuracy": len(runs), "n_seeds_timed": len(timed),
        "in_dim": r0["in_dim"], "n_test": r0["n_test"], "n_bench": timed[0]["n_bench"],
        "test_accuracy": ms("test_accuracy"),
        "train_time_s": ms("train_time_s"), "train_device": r0["train_device"],
        "footprint_bytes": ms("footprint_bytes"),
        "bytes_original_artifact": ms("bytes_original_artifact"),
        "t_infer_raw_per_sample_s": md("t_infer_raw_per_sample_s"),
        "t_infer_e2e_per_sample_s": md("t_infer_e2e_per_sample_s"),
        "best_engine": statistics.mode([r["best_engine"] for r in timed]),
        "t_infer_c_ns_per_sample": ([r["t_infer_c_ns_per_sample"] for r in runs
                                     if r.get("t_infer_c_ns_per_sample")] or [None])[0],
        "cbench_best_variant": ([r.get("cbench_best_variant") for r in runs
                                 if r.get("cbench_best_variant")] or [None])[0],
        "cbench": ([r.get("cbench") for r in runs if r.get("cbench")] or [None])[0],
        "best_engine_e2e": statistics.mode([r["best_engine_e2e"] for r in timed]),
    }
    if r0["family"] == "lgn":
        o.update(label=f"lgn_l{r0['l']}_k{r0['k']}_tau{r0['tau']:g}",
                 size=r0["n_gates"], size_unit="gates")
    else:
        o.update(label=f"relu_{r0['arch']}", size=r0["n_parameters"],
                 size_unit="params", footprint_dtype=r0["footprint_dtype"])
    return o


def _ft(s):
    if s < 1e-6:
        return f"{s*1e9:.1f} ns"
    if s < 1e-3:
        return f"{s*1e6:.2f} us"
    if s < 1.0:
        return f"{s*1e3:.2f} ms"
    return f"{s:.2f} s"


def render(agg, cpu_probe=None, env=None):
    lines, by = [], {}
    if env:
        lines.append(f"cpu: {env.get('cpu')}   gpu: {env.get('gpu')}")
        lines.append(f"C benchmark flags: -O3 {env.get('cbench_flags')}"
                     f"{'  [pinned ISA]' if env.get('cbench_isa_pinned') else ''}"
                     f"   threads: {env.get('threads', {}).get('OMP_NUM_THREADS')}")
    for a in agg:
        by.setdefault(a["dataset"], []).append(a)
    for ds in sorted(by):
        rows = by[ds]
        order = {("lgn", r): i for i, r in enumerate(RUNGS)}
        order.update({("relu", r): i + 3 for i, r in enumerate(RUNGS)})
        rows.sort(key=lambda a: order[(a["family"], a["rung"])])
        lines.append(f"\n=== {ds}  (in_dim={rows[0]['in_dim']}, "
                     f"n_test={rows[0]['n_test']}, timed on {rows[0]['n_bench']} rows) ===")
        lines.append(f"{'model':<22}{'size':>13}{'accuracy':>18}{'train':>12}{'dev':>5}"
                     f"{'stream/sample':>14}{'engine':>18}"
                     f"{'C/sample':>11}{'C variant':>13}{'footprint':>11}")
        for a in rows:
            c_ns = a.get("t_infer_c_ns_per_sample")
            c_txt = f"{c_ns:.2f} ns" if c_ns else "-"
            lines.append(
                f"{a['label']:<22}"
                f"{str(a['size'])+' '+a['size_unit'][:5]:>13}"
                f"{a['test_accuracy']['mean']:.4f}+/-{a['test_accuracy']['std']:.4f}"
                f"{a['train_time_s']['mean']:>10.1f}s{a['train_device']:>5}"
                f"{_ft(a['t_infer_raw_per_sample_s']['median']):>14}"
                f"{a['best_engine']:>18}"
                f"{c_txt:>11}"
                f"{(a.get('cbench_best_variant') or '-'):>13}"
                f"{a['footprint_bytes']['mean']/1024:>9.1f}KB")
        if cpu_probe:
            p = [cpu_probe.get(f"{ds}/{r}") for r in RUNGS]
            if all(p):
                lines.append("  LGN training on CPU (estimated): " + "  ".join(
                    f"{r}={q['est_train_time_s_cpu']:.0f}s" for r, q in zip(RUNGS, p)))
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", action="append")
    p.add_argument("--seeds", type=int, default=10, help="seeds for accuracy/training")
    p.add_argument("--timed-seeds", type=int, default=5,
                   help="seeds that also get the full engine sweep; inference time "
                        "is set by architecture, so it needs fewer seeds than accuracy")
    p.add_argument("--out", default="results/benchmark.json")
    p.add_argument("--table", action="store_true")
    p.add_argument("--cbench-seeds", type=int, default=1,
                   help="seeds that also get the compiled-C benchmark. The C "
                        "regime times a hot 64-sample batch, so it depends on "
                        "the architecture and barely on the fitted weights; one "
                        "seed is enough and each variant costs a full C compile")
    p.add_argument("--no-cbench", action="store_true")
    p.add_argument("--cbench-pin-isa", action="store_true",
                   help=f"compile the C benchmarks for a fixed "
                        f"{' '.join(CBENCH_ISA)} instead of this machine's own "
                        f"instruction set. Use when a run must stay comparable "
                        f"with one taken on different hardware; costs the ReLU "
                        f"some vector performance. Default is -march=native.")
    args = p.parse_args(argv)

    # Both families always go through the same wrapper, so their flags cannot
    # drift apart. Default is the pinned ISA; --cbench-march-native opts out
    # and is recorded in the output so a non-portable run is never mistaken
    # for a portable one.
    global CBENCH_CC
    flags = " ".join(CBENCH_ISA) if args.cbench_pin_isa else "-march=native"
    wrap = REPO / "scripts" / "cc-bench"
    wrap.write_text(f'#!/bin/bash\nexec gcc {flags} "$@"\n')
    wrap.chmod(0o755)
    CBENCH_CC = str(wrap)

    out_path = REPO / args.out
    probe = REPO / "results" / "lgn_cpu_train_probe.json"
    cpu_probe = json.loads(probe.read_text()) if probe.is_file() else None

    if args.table:
        if not out_path.is_file():
            print(f"no {out_path}")
            return 1
        _p = json.loads(out_path.read_text())
        print(render(_p["aggregated"], cpu_probe, _p.get("environment")))
        return 0

    sel = {f: json.loads((REPO / "results" / f"selected_{f}.json").read_text())
           for f in ("lgn", "relu")}
    datasets = args.dataset or sorted(sel["lgn"])

    per_seed, agg = [], []
    for ds in datasets:
        for fam in ("lgn", "relu"):
            for rung in RUNGS:
                e = sel[fam][ds][rung]
                cfg = ({"k": e["k"], "l": e["l"], "tau": e["tau"]} if fam == "lgn"
                       else {"arch": e["arch"]})
                runs = []
                for seed in range(args.seeds):
                    r = bench_one(fam, ds, rung, cfg, seed,
                                  time_inference=seed < args.timed_seeds,
                                  run_cbench=(not args.no_cbench
                                              and seed < args.cbench_seeds))
                    if r:
                        runs.append(r)
                timed = [r for r in runs if r.get("engines")]
                if not runs or not timed:
                    print(f"  MISSING {fam}/{ds}/{rung} -- run scripts/retrain_selected.py")
                    continue
                per_seed.extend(runs)
                a = aggregate(runs, timed)
                agg.append(a)
                print(f"  {fam:<5}{ds:<15}{rung:<7}{a['label']:<22}"
                      f"acc {a['test_accuracy']['mean']:.4f}  "
                      f"{_ft(a['t_infer_raw_per_sample_s']['median'])}/sample "
                      f"via {a['best_engine']}")

    payload = {
        "environment": {
            "threads": {k: os.environ.get(k) for k in
                        ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
            "numpy": np.__version__, "torch": torch.__version__,
            "cuda": CUDA, "gpu": torch.cuda.get_device_name(0) if CUDA else None,
            "warmups": WARMUPS, "repeats": REPEATS,
            "estimator": "median (min/mad/max also recorded)",
            "bench_min_samples": BENCH_MIN_SAMPLES,
            "cpu": _cpu_model(), "cpu_count": os.cpu_count(),
            "cbench_cc": CBENCH_CC, "cbench_repeats": CBENCH_REPEATS,
            "cbench_flags": flags, "cbench_isa_pinned": args.cbench_pin_isa,
            "cbench_note": "hot 64-sample batch timed in C; compute-bound "
                           "microbenchmark, not streaming throughput",
        },
        "aggregated": agg, "per_seed": per_seed,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=1))

    # A failed C benchmark used to be invisible: the column rendered as "-" and
    # the job still exited 0. On the cluster that emptied the LGN C column
    # entirely (stock difflogic, no compile_benchmark) and left the table
    # reading "LGN slower than ReLU", because the regime where the LGN wins had
    # not run. Silence is the bug; say it loudly.
    cb_err = {}
    for r in per_seed:
        for k, v in (r.get("cbench") or {}).items():
            if isinstance(v, dict) and "error" in v:
                cb_err.setdefault((r["family"], k), v["error"])
    if cb_err:
        print("\n*** C BENCHMARK FAILED -- the C column is INCOMPLETE ***")
        for (fam, variant), err in sorted(cb_err.items()):
            print(f"    {fam:<5} {variant:<12} {err[:120]}")
        print("    A missing C column is not a missing detail: it is the "
              "regime the LGN inference claim rests on.\n")

    print(f"\nwrote {out_path}")
    print(render(agg, cpu_probe, payload["environment"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
