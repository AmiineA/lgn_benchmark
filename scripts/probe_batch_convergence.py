"""Where does per-sample inference time stop depending on batch size?

Justifies BENCH_MIN_SAMPLES empirically instead of picking a round number.
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import sys, time
import numpy as np, torch
sys.path.insert(0, "src")
from difflogic import CompiledLogicNet
from lgnrob.models.lgn import load_lgn_checkpoint
from lgnrob.datasets.loaders import load_for_lgn, load_for_relu

CK = "results/selected_models/lgn/small/students/lgn_l5_k80_tau18_seed0.pt"
model, meta = load_lgn_checkpoint(CK, device="cpu"); model.eval()
loaders, _, _, C, in_dim = load_for_lgn("students", seed=0, batch_size=512)
Xb = torch.cat([x for x, _ in loaders.test]).numpy().astype(bool)

c = CompiledLogicNet(model, num_bits=64); c.compile(opt_level=3)

def med(fn, reps=15):
    fn(); fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))

print(f"{'batch':>8}{'LGN compiled ns/sample':>26}{'ReLU numpy f32 ns/sample':>28}")

d = "results/selected_models/relu/small/students/relu_4_seed0_weights.npz"
with np.load(d) as z:
    nL = sum(1 for k in z.files if k.startswith("W"))
    W = [np.ascontiguousarray(z[f"W{i}"], np.float32) for i in range(nL)]
    B = [np.ascontiguousarray(z[f"b{i}"], np.float32) for i in range(nL)]
_, _, Xr, _, _, _ = load_for_relu("students", seed=0)

def fwd(A):
    for w, b in zip(W[:-1], B[:-1]):
        A = np.maximum(A @ w + b, 0.0)
    return (A @ W[-1] + B[-1]).ravel()

for n in (128, 512, 2048, 8192, 16384, 32768, 65536, 131072):
    Xt = np.concatenate([Xb] * (-(-n // len(Xb))))[:n]
    n_it = n // 64
    Xp = Xt.reshape(-1).astype(np.bool_)
    buf = np.zeros(n * c.num_classes, dtype=np.int32)
    t_lgn = med(lambda: c.lib_fn(Xp, buf, n_it)) / n

    Xf = np.ascontiguousarray(
        np.concatenate([Xr] * (-(-n // len(Xr))))[:n], np.float32)
    t_relu = med(lambda: fwd(Xf)) / n
    print(f"{n:>8}{t_lgn*1e9:>26.2f}{t_relu*1e9:>28.2f}")
