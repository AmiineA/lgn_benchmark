# difflogic, vendored (modified)

Upstream: <https://github.com/Felix-Petersen/difflogic> at `469702c` (2024-03-18),
the artifact for Petersen et al.'s *Deep Differentiable Logic Gate Networks*.
Only the Python package and `setup.py` are vendored; upstream's `experiments/`,
datasets and build outputs are not (they are 5 GB and none of it is used here).

## Why this is in the repository at all

Because a headline number depends on a LOCAL MODIFICATION that was never
committed anywhere. The C benchmark harness this project uses to report LGN
inference cost -- `CompiledLogicNet.compile_benchmark(..., variant=...)` and
its four variants (`gates`, `full_gs`, `packed_cmp`, `scalar`) -- does not
exist upstream. It was written for this project.

That was not merely untidy, it silently broke a result. The benchmark job on
the cluster produced an EMPTY C column for every LGN model:

    AttributeError: 'CompiledLogicNet' object has no attribute 'compile_benchmark'

because the cluster had a stock difflogic while the workstation had an editable
install of a modified working tree. With that column missing, the table read
"LGN 17.5 ns vs ReLU 8.6 ns" on adult -- ReLU's torch/CUDA path winning on an
A100 -- when the C regime, where the LGN wins by roughly an order of magnitude,
had simply failed to run. A reproducibility hole and a wrong headline are the
same bug here.

## What is modified, and by whom

`difflogic.patch` in the parent directory is the exact diff against upstream
`469702c` for the package (528 lines). Two kinds of change:

* **`compiled_model.py` (+277 lines) -- MINE.** `get_c_benchmark_code(...,
  variant=...)` and `compile_benchmark(..., variant=...)`: a self-contained C
  benchmark per variant, each with its own warm-up, its own timed loop and no
  shared state with the others. `packed_cmp` (gates + ripple-carry adder +
  packed comparison, 2-class only, no per-sample unpack) is the variant this
  project reports, because it is the fastest one that still produces a class
  decision. Upstream has a single benchmark with none of this.
* **`difflogic.py` (+78) and `cuda/difflogic_kernel.cu` (+15) -- upkeep.** The
  CUDA change is purely API modernisation for newer PyTorch (`x.type()` ->
  `x.scalar_type()` / `x.is_cuda()`); it is numerically inert, so an extension
  compiled from either revision behaves identically.

## Using it

Put this directory ahead of any installed difflogic on `PYTHONPATH`
(`slurm/benchmark.sh` does so). The compiled CUDA extension `difflogic_cuda` is
NOT vendored -- it is a build artifact and must come from the environment, which
is why `packbitstensor.py`'s `import difflogic_cuda` still resolves against the
installed one. That is sound precisely because the kernel diff is inert.
