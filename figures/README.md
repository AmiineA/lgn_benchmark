# Figures

Every figure and generated table of the reports has a folder here holding:

- `data.json`: the exact numbers drawn, with the source files and the date it was made;
- `plot.py`: the drawing, reading only `data.json`, with every appearance setting
  (colours, sizes, labels, fonts) at the top under "appearance: edit here";
- the output (`.pdf` and `.png`, or `.tex`), also copied to where the report reads it
  when that folder exists.

To restyle a figure, edit its `plot.py` and run it. Nothing else is needed: no
raw results, no rerun. To change a value, edit `data.json` and run `plot.py`
(and say so in the report: the numbers no longer come from the experiments).

To rebuild `data.json` from the raw results (`results/`, not in git):

    PYTHONPATH=src python figures/export_data.py            # all
    PYTHONPATH=src python figures/export_data.py tradeoff   # one

| Folder | In the report | Label | Data from | Hardware of the timings |
|---|---|---|---|---|
| `study_time` | report/study (Figure 1) | `fig:time` | `results/robustness/study/*.json`, 600 s files (`*__t600.json`) replacing the 60 s ones | cluster, EPYC 7532, 1 thread |
| `study_memory` | report/content (Figure 2) | `fig:time` | `results/robustness/study/*__mem_*__t600.json`; equal-memory sizes from `scripts/memory_match.py` | cluster, EPYC 7532, 1 thread |
| `study_mechanisms` | report/content (Figure 3), report/study (Figure 2) | `fig:mech` | `results/robustness/study/*.json`, plus `*__omlt_embed__e3.json` (depth row) | cluster, EPYC 7532 (no timings) |
| `e3_table` | report/content (Table 8, rows), report/study (Table 4, rows) | `tab:e3` | `results/robustness/study/*__e3t600.json` (600 s), else `*__e3.json` | cluster, EPYC 7532, 1 thread |
| `tradeoff` | report/content (Figure 1), report/draft (section 5) | `fig:tradeoff` | `results/robustness_final/{lgn,relu,trees}/*.json` (run with `LGNROB_ROBUSTNESS_DIR=results/robustness_final`) | cluster, EPYC 7532, one thread |
| `bench_tables` | report/content (Tables 2-6 rows `res_<dataset>.tex`, Table 10 rows `clearlgn.tex`) | `tab:res-*`, `tab:clearlgn` | `results/benchmark_final.json`, `results/benchmark_vector_{lgn,trees}.json`, `results/selected_models/trees/`, `results/robustness_final/{lgn,relu,trees}/` (run with `LGNROB_ROBUSTNESS_DIR=results/robustness_final`) | audits and inference: cluster, EPYC 7532, one thread; LGN training: A100 |
| `mnist_table` | report/content (Table 7, rows) | `tab:mnist` | `results/study_models/{lgn,relu}/mnist/`, `results/robustness/images_targeted/bench/`, `results/benchmark_mnist_final.json`, `results/benchmark_vector_lgn_mnist.json` | audits: cluster, EPYC 7532, 1 thread; inference: cluster, EPYC 7532, 1 thread |
| `train_table` | report/content (rows) | `tab:train` | `results/robustness/study/adult__{it2000_,}lgn_l5_k256_*__{milp,clearlgn}.json` | cluster, EPYC 7532, 1 thread |

Not yet covered:

- `report/draft/figs/sat_memory_scaling.pdf` (appendix, `fig:satmem`): no script
  or data has been found anywhere; it cannot be regenerated as it is.
- The per-dataset tables of report/draft section 5 are written into the .tex by
  `scripts/tables_10seeds.py` straight from `results/`; report/content uses the
  `bench_tables` snapshot instead.
- The hand-typed tables of report/study (`tab:pilot`, `tab:train`) have no script;
  its `tab:train` is an older run, replaced in report/content by `train_table`.
