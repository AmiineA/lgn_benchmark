"""Public package entry points for OCEAN."""

from . import abc, cp, datasets, feature, mip, tree

# lgn-robustness patch: the MaxSAT backend needs python-sat, which has no
# wheel usable on Alliance clusters (they reject PyPI manylinux wheels). Our
# runs only use the MIP explainer, so MaxSAT is optional when pysat is absent.
try:
    from . import maxsat
except ModuleNotFoundError as e:
    if e.name != "pysat" and not str(e.name).startswith("pysat."):
        raise
    maxsat = None

MixedIntegerProgramExplainer = mip.Explainer
ConstraintProgrammingExplainer = cp.Explainer
MaxSATExplainer = maxsat.Explainer if maxsat is not None else None

__all__ = [
    "ConstraintProgrammingExplainer",
    "MaxSATExplainer",
    "MixedIntegerProgramExplainer",
    "abc",
    "cp",
    "datasets",
    "feature",
    "maxsat",
    "mip",
    "tree",
]
