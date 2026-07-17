#!/usr/bin/env python3
"""
Train LGN on Adult or Breast Cancer for multiple seeds and report
test accuracy + C inference time.

Structurally identical to Petersen et al. experiments/run_adult_seeds.py,
adapted for CPU and extended to support both adult and breast_cancer.

Usage:
    python scripts/run_lgn_seeds.py                          # adult, defaults
    python scripts/run_lgn_seeds.py --dataset breast_cancer
    python scripts/run_lgn_seeds.py --k 256 --l 5 --num-iterations 100000
"""
import math, random, os, subprocess, argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import lgn_benchmark.datasets.adult as adult_mod
import lgn_benchmark.datasets.breast_cancer as bc_mod
from difflogic import LogicLayer, GroupSum, CompiledLogicNet

torch.set_num_threads(1)

# ── config ────────────────────────────────────────────────────────────────────
DATASET        = 'adult'
K              = 100
L              = 3
NUM_ITERATIONS = 10_000
BATCH_SIZE     = 128
LR             = 0.01
TAU            = 10.0
GRAD_FACTOR    = 1.0
CONNECTIONS    = 'unique'
SEEDS          = list(range(10))
NUM_BITS       = 64
NUM_WARMUP     = 500
NUM_REPEATS    = 100_000
# ─────────────────────────────────────────────────────────────────────────────

_DATASET_META = {
    'adult':         {'num_classes': 2},
    'breast_cancer': {'num_classes': 2},
}

# Populated by load_data(); used by build_model and pack_chunk.
IN_DIM = None
NUMERIC_ENCODING = 'thermometer'


def load_data():
    global IN_DIM
    lgn_kwargs = dict(seed=0, batch_size=BATCH_SIZE)
    lgn_kwargs["numeric_encoding"] = NUMERIC_ENCODING
    if DATASET == 'adult':
        loaders, _, _, _, in_dim = adult_mod.load_for_lgn(**lgn_kwargs)
    else:
        loaders, _, _, _, in_dim = bc_mod.load_for_lgn(**lgn_kwargs)
    IN_DIM = in_dim
    # Match Petersen: test loader loads all samples in one batch
    test_loader_all = DataLoader(loaders.test.dataset, batch_size=int(1e6), shuffle=False)
    return loaders.train, test_loader_all


def build_model(seed: int):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    meta   = _DATASET_META[DATASET]
    in_dim = IN_DIM  # set by load_data(); varies with numeric_encoding
    C      = meta['num_classes']

    llkw  = dict(device='cpu', grad_factor=GRAD_FACTOR, connections=CONNECTIONS)
    model = torch.nn.Sequential(
        torch.nn.Flatten(),
        LogicLayer(in_dim=in_dim, out_dim=K, **llkw),
        *[LogicLayer(in_dim=K, out_dim=K, **llkw) for _ in range(L - 1)],
        GroupSum(C, TAU),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn   = torch.nn.CrossEntropyLoss()
    return model, optimizer, loss_fn


def load_n(loader, n):
    i = 0
    while i < n:
        for x in loader:
            yield x
            i += 1
            if i == n:
                break


def eval_accuracy(model, loader):
    with torch.no_grad():
        model.eval()
        acc = float(np.mean([
            (model(x.float().round()).argmax(-1) == y).float().mean().item()
            for x, y in loader
        ]))
        model.train()
    return acc


def train_one_seed(seed, train_loader, test_loader):
    model, optimizer, loss_fn = build_model(seed)

    for x, y in tqdm(load_n(train_loader, NUM_ITERATIONS),
                     total=NUM_ITERATIONS, desc=f'seed {seed:2d}', leave=False):
        x = x.float()
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return model, eval_accuracy(model, test_loader)


def pack_chunk(test_loader):
    """Pack first 64 test samples into one int64 per feature (no packing in hot loop)."""
    x64 = next(iter(DataLoader(
        test_loader.dataset, batch_size=64, shuffle=False)))[0]
    x64    = torch.nn.Flatten()(x64).bool().numpy()   # (64, in_dim)
    in_dim = IN_DIM
    packed = np.zeros(in_dim, dtype=np.uint64)
    for s in range(64):
        packed |= x64[s].astype(np.uint64) << np.uint64(s)
    return packed.view(np.int64)


def benchmark_inference(model, data_path, seed):
    exe_path = os.path.abspath(f'lib/{DATASET}_k{K}_l{L}_seed{seed}_bench')
    cnet = CompiledLogicNet(model=model, num_bits=NUM_BITS, cpu_compiler='gcc')
    cnet.compile_benchmark(
        data_path=data_path,
        num_warmup=NUM_WARMUP,
        num_repeats=NUM_REPEATS,
        save_exe_path=exe_path,
        opt_level=1,
        verbose=False,
    )
    out = subprocess.run([exe_path], capture_output=True, text=True, check=True)
    for line in out.stdout.splitlines():
        if 'Per sample' in line:
            return float(line.split()[-2])
    raise RuntimeError(f'Could not parse benchmark output:\n{out.stdout}')


def main():
    global DATASET, K, L, NUM_ITERATIONS, BATCH_SIZE, LR, TAU, SEEDS, NUMERIC_ENCODING

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default=DATASET, choices=list(_DATASET_META))
    parser.add_argument('--k',               type=int,   default=K)
    parser.add_argument('--l',               type=int,   default=L)
    parser.add_argument('--num-iterations',  type=int,   default=NUM_ITERATIONS)
    parser.add_argument('--batch-size',      type=int,   default=BATCH_SIZE)
    parser.add_argument('--lr',              type=float, default=LR)
    parser.add_argument('--tau',             type=float, default=TAU)
    parser.add_argument('--seeds', type=int, nargs='+',  default=SEEDS)
    parser.add_argument(
        '--numeric-encoding', choices=['onehot', 'thermometer'], default=NUMERIC_ENCODING,
        help="How binned numeric features are encoded for LGN inputs."
    )
    args = parser.parse_args()

    NUMERIC_ENCODING = args.numeric_encoding
    DATASET        = args.dataset
    K              = args.k
    L              = args.l
    NUM_ITERATIONS = args.num_iterations
    BATCH_SIZE     = args.batch_size
    LR             = args.lr
    TAU            = args.tau
    SEEDS          = args.seeds

    os.makedirs('lib', exist_ok=True)
    train_loader, test_loader = load_data()

    data_path = os.path.abspath(f'lib/{DATASET}_bench_input.bin')
    pack_chunk(test_loader).tofile(data_path)

    accs      = []
    inf_times = []

    for seed in SEEDS:
        model, test_acc = train_one_seed(seed, train_loader, test_loader)
        ns = benchmark_inference(model, data_path, seed)
        accs.append(test_acc)
        inf_times.append(ns)
        print(f'seed={seed:2d}  test_acc={test_acc:.4f}  inference={ns:.4f} ns/sample')

    accs      = np.array(accs)
    inf_times = np.array(inf_times)

    print(f'\n{"─"*60}')
    print(f'{DATASET}  k={K}  l={L}  iters={NUM_ITERATIONS}  seeds={SEEDS}')
    print(f'{"─"*60}')
    print(f'{"seed":>6}  {"test_acc":>10}  {"ns/sample":>12}')
    print(f'{"─"*60}')
    for i, (a, t) in enumerate(zip(accs, inf_times)):
        print(f'{i:>6}  {a:>10.4f}  {t:>12.4f}')
    print(f'{"─"*60}')
    print(f'{"mean":>6}  {accs.mean():>10.4f}  {inf_times.mean():>12.4f}')
    print(f'{"std":>6}  {accs.std():>10.4f}  {inf_times.std():>12.4f}')
    print(f'{"min":>6}  {accs.min():>10.4f}  {inf_times.min():>12.4f}')
    print(f'{"max":>6}  {accs.max():>10.4f}  {inf_times.max():>12.4f}')


if __name__ == '__main__':
    main()
