# Vendored third-party sources

## OCEAN (`OCEAN/`)

<https://github.com/vidalt/OCEAN>, pinned at tag **v2.0.7**, commit `b36f306`
(2026-04-20). `.git` removed; the tree is vendored verbatim otherwise, except
for these changes, marked `PATCH (this project)` in the code:

- `ocean/{mip,cp,maxsat}/_model.py`: the distance is ours (0.5 per categorical
  switch, per-feature weights);
- `ocean/__init__.py` imports the MaxSAT backend only when `python-sat` is
  installed (`MaxSATExplainer` is `None` otherwise). Our cluster has no
  usable `python-sat` wheel, and our runs only use the MIP explainer.

Parmentier & Vidal, *Optimal Counterfactual Explanations in Tree Ensembles*,
2021, plus the CP and MaxSAT backends added since. The paradigm study
that motivates the backend choice is Forel et al., *Optimal Counterfactual
Search in Tree Ensembles: A Study Across Modeling and Solution Paradigms*
(arXiv:2605.06561).

**Why vendored rather than pip-installed.** The same reason `datasets/raw/` is:
the version IS the experiment. OCEAN's discrete-feature encoding is what makes
the tree distances commensurable with the LGN's (see `docs/TREES.md`), and a
silent upgrade that changed it would change our numbers without changing our
code. Pinning here means a checkout reproduces the study.

The datasets under `src/lgnrob/datasets/raw/` come from this same project at
tag v1.0.1 and are documented separately in `src/lgnrob/datasets/ocean.py`.

**Not installed by default.** `pyproject.toml` here requires `gurobipy`
(MIP backend), `ortools==9.14.6206` (CP) and `python-sat` (MaxSAT). Only the
backend actually used needs its solver; CP and MaxSAT need no licence.
