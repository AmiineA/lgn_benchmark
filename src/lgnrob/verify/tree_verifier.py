"""
Shared tree-side verification infrastructure: AddTree calibration, per-dataset
feature layout, the cached Z3 verifier, and adversarial-example validation.
Consumed by robustness/variant_a.py (weighted-L-infinity, ordinal distance)
and robustness/variant_b.py (L0, feature-block count).

Engine: dtai-veritas's Z3-backed SMTRobustnessSearch/Verifier, NOT the native
fast box-search engine (VeritasRobustnessSearch) -- the latter's one-hot
constraint (Search.add_onehot_constraint) is disabled in the installed
version, so it cannot guarantee one-hot-valid solutions. The Z3 Verifier
exposes arbitrary constraints, so we build the one-hot / reachable-bucket-set
constraints ourselves.

Not used: KantchelianAttack / MilpRobustnessSearch (need a licensed gurobipy
install, not available here).
"""

import math
from functools import reduce

import numpy as np

# Encoding a huge ensemble into Z3 is expensive in itself (independent of the
# solver's own timeout -- that only bounds the solve, not the Python-side
# formula construction), so models above this many total tree nodes/leaves
# are skipped by compute_rob_inf/compute_rob_l0 rather than run for a long
# time with no usable signal. Measured empirically on adult: default
# (unbounded-depth) random_forest has ~920k nodes and takes ~94s to encode a
# SINGLE query; decision_tree/random_forest_tuned/xgboost there (99 / 20k /
# 5.5k nodes) all encode and solve in well under a second.
DEFAULT_MAX_NODES = 50_000

import veritas
from veritas.smt import Verifier, VerifierTimeout
from veritas.z3backend import Z3Backend
from veritas import Interval


# ---------------------------------------------------------------------------
# Work around a JSON-format incompatibility between newer xgboost releases and
# the installed dtai-veritas: base_score is sometimes serialized as a
# bracketed string ("[6.98E-1]") instead of a plain float string, which
# crashes float(...) in xgb_converter.convert(). Veritas already self-corrects
# base_score via try_determine_base_score once it can parse the JSON at all
# (it numerically probes the true value and overrides on mismatch -- see
# xgb_converter.py's "manually detected" check), so this patch only needs to
# stop the crash, not supply the true value.
# ---------------------------------------------------------------------------
import veritas.xgb_converter as _xgb_converter_mod

_orig_get_booster_json = _xgb_converter_mod.get_booster_json


def _patched_get_booster_json(booster):
    booster_json = _orig_get_booster_json(booster)
    param = booster_json["learner"]["learner_model_param"]
    bs = param["base_score"]
    if isinstance(bs, str) and bs.strip().startswith("["):
        param["base_score"] = bs.strip().strip("[]").split(",")[0]
    return booster_json


_xgb_converter_mod.get_booster_json = _patched_get_booster_json


def _and_all(exprs):
    return reduce(lambda a, b: a & b, exprs)


def _or_all(exprs):
    return reduce(lambda a, b: a | b, exprs)


# ---------------------------------------------------------------------------
# AddTree calibration
# ---------------------------------------------------------------------------

def calibrate_addtree(clf, at, X_calib):
    """
    dtai-veritas's converters don't share one decision-boundary convention:
    the RandomForest/XGBoost converters center leaf values so `at.eval(x) > 0`
    means class 1, but the single-DecisionTree converter emits the raw leaf
    probability uncentered (threshold 0.5, not 0). Rather than special-case
    each converter, shift the AddTree's base_score so `at.eval(x) > 0` matches
    `clf.predict(x) == 1` for every model type uniformly. The shift is the
    midpoint of the tightest score gap between the two predicted classes in
    X_calib; correctness is enforced by the agreement check below, not
    assumed from the midpoint construction alone.
    """
    X_calib = np.asarray(X_calib, dtype=np.float64)
    evals = at.eval(X_calib).ravel()
    preds = clf.predict(X_calib)
    if not (np.any(preds == 0) and np.any(preds == 1)):
        raise ValueError("calibration set must contain both classes")
    c = (evals[preds == 0].max() + evals[preds == 1].min()) / 2.0
    at.set_base_score(0, at.get_base_score(0) - c)

    evals2 = at.eval(X_calib).ravel()
    agree = ((evals2 > 0).astype(int) == preds).mean()
    if agree < 0.999:
        raise RuntimeError(
            f"calibration failed to align at.eval with clf.predict (agreement={agree:.4f})"
        )
    return at


def addtree_agreement_mask(clf, X_test, n_classes=2):
    """
    Boolean mask over X_test rows: True where the (calibrated) AddTree
    conversion of clf predicts the same class as clf.predict. The
    robustness CLIs intersect this into their paired point selection up
    front, so cross-model pairing stays exact -- compute_rob_inf and
    compute_rob_l0 apply the same agreement filter internally, and a point
    excluded there but sampled here would silently break the pairing.
    """
    X = np.asarray(X_test, dtype=np.float64)
    preds = clf.predict(X_test)
    if n_classes == 2:
        import veritas as _veritas
        at = _veritas.get_addtree(clf)
        calibrate_addtree(clf, at, X_test)
        at_preds = (at.eval(X).ravel() > 0).astype(int)
    else:
        from lgnrob.verify.multiclass import (
            get_multiclass_addtree, verify_multiclass_addtree,
        )
        at = get_multiclass_addtree(clf)
        verify_multiclass_addtree(clf, at, X_test)
        at_preds = np.argmax(at.eval(X), axis=1)
    return at_preds == preds


# ---------------------------------------------------------------------------
# Feature layout: numeric (bucket-index) columns first, one-hot categorical
# blocks after -- matches datasets.adult.load_for_trees /
# datasets.breast_cancer.load_for_trees column order exactly.
# ---------------------------------------------------------------------------

class NumericFeature:
    def __init__(self, name, index, n_buckets, values=None):
        self.name = name
        self.index = index            # column index in X
        self.n_buckets = n_buckets
        # The valid ordinal bucket codes this feature's column takes, in
        # sorted order. Defaults to 0..n_buckets-1, but not every dataset's
        # codes are 0-indexed -- compas's RecSupervisionLevel is the raw code
        # 1..4, not a 0-indexed bucket, so it needs this to be explicit.
        self.values = values if values is not None else list(range(n_buckets))


class CategoricalBlock:
    def __init__(self, name, start, length, categories=None):
        self.name = name
        self.start = start
        self.length = length
        # The actual observed category strings for this block, in the exact
        # order its one-hot bits are laid out (sklearn OneHotEncoder.categories_
        # order). Used by robustness/lgn_circuit.py's lgn_layout to restrict
        # the LGN attacker's categorical domain options to the SAME
        # tree-observed vocabulary (see that module's docstring on domain
        # alignment) -- without this, LGN's full fixed-vocabulary bit layout
        # would let the attacker select categories the tree side structurally
        # cannot reach, breaking "homogeneous by construction" for Variant B.
        self.categories = list(categories) if categories is not None else None


def _cat_blocks_from_categories(names, categories_list, start):
    blocks = []
    pos = start
    for name, cats in zip(names, categories_list):
        blocks.append(CategoricalBlock(name, pos, len(cats), categories=cats))
        pos += len(cats)
    return blocks


def adult_layout(seed=0):
    """Must stay in sync with datasets.adult.load_for_trees: same TREE_NUM
    bucket functions, same TREE_CAT columns. Consumes
    datasets.adult.fit_tree_cat_encoder directly (the SAME fitted encoder
    load_for_trees itself uses) rather than re-fitting an independent copy,
    so the two can never silently drift apart."""
    from lgnrob.datasets.adult import _BUCKET_FN, _TREE_NUM, _TREE_CAT, fit_tree_cat_encoder

    numeric = []
    for i, name in enumerate(_TREE_NUM):
        _, n_buckets = _BUCKET_FN[name]
        numeric.append(NumericFeature(name, i, n_buckets))

    enc = fit_tree_cat_encoder()
    cat_blocks = _cat_blocks_from_categories(_TREE_CAT, enc.categories_, start=len(_TREE_NUM))

    return numeric, cat_blocks


def breast_cancer_layout(seed=0):
    """Must stay in sync with datasets.breast_cancer.load_for_trees: same
    _ORDERED bucket positions. Consumes
    datasets.breast_cancer.fit_tree_cat_encoder directly (the SAME fitted
    encoder load_for_trees itself uses) rather than re-fitting an
    independent copy, so the two can never silently drift apart."""
    from lgnrob.datasets.breast_cancer import _ATTRIBUTES, _ORDERED, _NOMINAL, fit_tree_cat_encoder

    numeric = [NumericFeature(name, i, len(_ATTRIBUTES[name])) for i, name in enumerate(_ORDERED)]

    enc = fit_tree_cat_encoder()
    cat_blocks = _cat_blocks_from_categories(_NOMINAL, enc.categories_, start=len(_ORDERED))

    return numeric, cat_blocks


def compas_layout(seed=0):
    """
    compas's categorical one-hot encoder is fit on a SEED-DEPENDENT split
    (datasets.compas.load_for_trees uses train_test_split(..., random_state=
    seed), unlike adult's fixed UCI split or breast_cancer's hardcoded
    random_state=0) -- so, unlike those two, this one must be rebuilt per
    seed to guarantee its one-hot block boundaries match the actual X
    returned by load_for_trees(seed=seed). Consumes
    datasets.compas.fit_tree_cat_encoder(seed) directly (the SAME fitted
    encoder load_for_trees itself uses) rather than re-fitting an
    independent copy, so the two can never silently drift apart.
    """
    from lgnrob.datasets.compas import _ORDERED, _NOMINAL, _download, fit_tree_cat_encoder

    df = _download()
    # RecSupervisionLevel's raw integer code (1-4) already IS the correct
    # semantic rank and the raw unit -- no bucketing, identity boundaries,
    # same pattern as breast_cancer's ordered features. Note the valid codes
    # are 1..4, NOT 0-indexed, hence the explicit `values=`.
    values = sorted(float(v) for v in df[_ORDERED].unique())
    numeric = [NumericFeature(_ORDERED, index=0, n_buckets=len(values), values=values)]

    enc = fit_tree_cat_encoder(seed)
    cat_blocks = _cat_blocks_from_categories(_NOMINAL, enc.categories_, start=1)

    return numeric, cat_blocks


def diabetes_layout(seed=0, encoding_size=10):
    """Must stay in sync with datasets.diabetes.load_for_trees: same
    train_test_split(seed), same fit_bin_edges(encoding_size). Uses each
    feature's EFFECTIVE bucket count (datasets.diabetes.get_effective_n_bins),
    not the nominal encoding_size -- some features' quantile edges collapse
    (e.g. Insulin's 0-sentinel), so their real bucket count is smaller (see
    that module's docstring)."""
    from lgnrob.datasets.diabetes import _FEATURES, get_effective_n_bins
    eff = get_effective_n_bins(seed=seed, encoding_size=encoding_size)
    numeric = [NumericFeature(name, i, int(eff[i])) for i, name in enumerate(_FEATURES)]
    return numeric, []  # purely numeric, no categorical blocks


def wdbc_layout(seed=0, encoding_size=10):
    """Must stay in sync with datasets.wdbc.load_for_trees. Uses each
    feature's EFFECTIVE bucket count -- see diabetes_layout's docstring."""
    from sklearn.datasets import load_breast_cancer
    from lgnrob.datasets.wdbc import get_effective_n_bins
    names = load_breast_cancer().feature_names
    eff = get_effective_n_bins(seed=seed, encoding_size=encoding_size)
    numeric = [NumericFeature(str(name), i, int(eff[i])) for i, name in enumerate(names)]
    return numeric, []  # purely numeric, no categorical blocks


_LAYOUTS = {
    "adult": adult_layout,
    "breast_cancer": breast_cancer_layout,
    "compas": compas_layout,
    "diabetes": diabetes_layout,
    "wdbc": wdbc_layout,
}


def get_layout(dataset, seed=0, **kwargs):
    return _LAYOUTS[dataset](seed=seed, **kwargs)


def compute_feature_weights(numeric_features):
    """w_j = 1 / (max(values) - min(values)) per numeric feature, computed
    directly from the feature's own ordinal code range -- a property of the
    layout, not the data (no raw values involved at all). Keyed by feature
    NAME (not column index) so it's directly comparable to
    robustness.lgn_circuit.compute_feature_weights_lgn's dict, which can only
    be keyed by name (LGN features are bit spans, not single columns) --
    same key convention on both sides makes the "same weighting formula"
    claim checkable feature-for-feature. Categorical blocks are always
    pinned (never perturbed) in Variant A, so they never need a weight
    entry at all."""
    w = {}
    for feat in numeric_features:
        span = max(feat.values) - min(feat.values)
        w[feat.name] = 1.0 / span if span > 1e-12 else 0.0
    return w


# ---------------------------------------------------------------------------
# Ordinal distance for numeric bucket-index features
# ---------------------------------------------------------------------------

def bucket_move_cost(current_bucket, target_bucket, feat: NumericFeature):
    """Pure ordinal distance: how many bucket-index levels apart. This is
    exactly the Hamming distance an LGN's thermometer encoding would report
    for the same move (a property of the unary code, not an approximation)."""
    return abs(target_bucket - current_bucket)


def max_bucket_moves(budget_t, weight, tol=1e-9):
    """Largest integer bucket move whose weighted cost fits within budget_t:
    floor((budget_t + tol) / weight). The SINGLE definition of "how far can
    this feature move at this budget", shared by the tree side
    (reachable_buckets below) and the LGN side
    (robustness.variant_a.numeric_budget_constraint), so the two oracles
    admit exactly the same per-query move set feature-for-feature."""
    if weight <= 0:
        return 0
    return int(math.floor((budget_t + tol) / weight))


def reachable_buckets(current_bucket, weight, budget_t, feat: NumericFeature):
    if weight <= 0:
        return [current_bucket]
    m = max_bucket_moves(budget_t, weight)
    return [k for k in feat.values if bucket_move_cost(current_bucket, k, feat) <= m]


def _numeric_feature_constraint(cached_verifier, feat: NumericFeature, budget_t, weight, current):
    buckets = reachable_buckets(current, weight, budget_t, feat)
    xvar = cached_verifier.xvar(feat.index)
    return _or_all([xvar == float(k) for k in buckets])


def _cat_pin_constraint(cached_verifier, block: CategoricalBlock, example):
    xvars = [cached_verifier.xvar(block.start + i) for i in range(block.length)]
    orig = [example[block.start + i] for i in range(block.length)]
    return _and_all([xv == float(o) for xv, o in zip(xvars, orig)])


def cat_domain_constraint(cached_verifier, block: CategoricalBlock, example):
    """
    Or over every valid one-hot assignment of this block, PLUS the all-zero
    assignment IFF the block's ORIGINAL value was itself already all-zero
    (see validate_adversarial_example's docstring on the
    OneHotEncoder(handle_unknown="ignore") artifact) -- needed whenever a
    categorical block is allowed to vary at a fixed switch cost, unlike
    _cat_pin_constraint's always-fixed convention. Used by
    robustness/variant_c.py (L_inf) and robustness/variant_d.py (L_1);
    fix_cat_L_inf (variant_a.py) always pins categoricals instead, and L_0
    (variant_b.py) has its own equivalent (_domain_constraint) built directly
    against raw xvars rather than a CategoricalBlock.

    Unlike lgn_circuit.cat_domain_constraint, there is no
    allowed_positions restriction here: a tree CategoricalBlock's .length
    already IS the observed vocabulary (fit directly from the train split,
    see adult_layout/breast_cancer_layout/compas_layout's
    fit_tree_cat_encoder calls) -- there is no wider fixed-vocabulary
    superset to restrict away, unlike LGN's fixed bit allocation.
    """
    xvars = [cached_verifier.xvar(block.start + i) for i in range(block.length)]
    orig = [float(example[block.start + i]) for i in range(block.length)]
    orig_all_zero = all(abs(v) < 1e-9 for v in orig)
    options = [
        _and_all([xv == (1.0 if i == c else 0.0) for i, xv in enumerate(xvars)])
        for c in range(block.length)
    ]
    if orig_all_zero:
        options.append(_and_all([xv == 0.0 for xv in xvars]))
    return _or_all(options)


# ---------------------------------------------------------------------------
# Cached tree encoding, reused across every sample and every binary-search
# step for a given (model, flip-direction) pair.
# ---------------------------------------------------------------------------

class CachedTreeVerifier:
    """
    Encodes an AddTree's gate/split structure into Z3 exactly ONCE
    (Verifier.add_all_trees(), the expensive part for large ensembles),
    independent of any solver timeout (that only bounds check() itself, not
    building the formula).

    Every subsequent query reuses this same persistent Verifier/solver via
    Verifier.check(*constraints), which passes the per-query constraints to
    Z3 as temporary assumptions -- no push/pop bookkeeping needed (see
    tests/test_veritas_assumptions.py for the regression test covering this
    behavior). This turns what would otherwise be one full re-encoding per
    binary-search step into one encoding shared across every sample and step
    for a given predicted-class direction.

    strict: whether the persistent flip-target constraint is `fvar() > 0`
    (strict) or `fvar() >= 0` (non-strict). This must match the model's own
    tie-breaking convention exactly: `clf.predict` breaks a probability tie
    (predict_proba == [0.5, 0.5]) toward class 0 (numpy argmax's
    lower-index-wins rule), so under the calibrated convention
    "at.eval(x) > 0 means class 1", a score of EXACTLY 0 is a genuine class-0
    outcome -- the direction that searches for "does class 0 overtake class 1"
    (checked via the NEGATED tree, i.e. original score <= 0) must therefore
    use `>= 0`, not `> 0`, or it misses that boundary point as a real flip.
    The direction checking "does class 1 overtake class 0" (the un-negated
    tree, original score > 0) is correctly strict: an exact tie is still
    class 0, not a flip to class 1. See build_verifier_cache.
    """

    def __init__(self, at, n_features, base_timeout=5.0, strict=True):
        # n_features MUST be the true total column count of X, not
        # at.get_maximum_feat_id()+1: any column never used by a tree split
        # (a rare one-hot category, an unused numeric feature) is absent from
        # get_maximum_feat_id()'s range, and Verifier only allocates an xvar
        # for feature ids covered by range(get_maximum_feat_id()+1) or by an
        # explicit prune_box entry -- xvar() on anything else raises KeyError
        # (breast_cancer's xgboost and adult's decision_tree both have unused
        # columns).
        self.n_features = n_features
        full_box = {i: Interval(-1e6, 1e6) for i in range(self.n_features)}
        self.v = Verifier(at, full_box, Z3Backend())
        self.v.set_timeout(base_timeout)
        self.v.add_all_trees()
        if strict:
            self.v.add_constraint(self.v.fvar() > 0.0)
        else:
            self.v.add_constraint(self.v.fvar() >= 0.0)

    def xvar(self, i):
        return self.v.xvar(i)

    def encode(self, constraints):
        """Translates veritas wrapper constraints into raw z3 ASTs, which
        check() then passes through unchanged -- lets a caller keep the
        Python-side translation out of a timed region (the LGN side builds
        raw z3 ASTs up front, so its timers never include translation)."""
        return self.v._backend._enc_constraints(constraints)

    def check(self, constraints, timeout):
        self.v.set_timeout(max(timeout, 1e-3))
        return self.v.check(*constraints)

    def model(self):
        return self.v.model()

    @property
    def ctx(self):
        """The underlying z3.Context this Verifier's variables live in --
        needed by robustness/variant_b.py to build raw z3 expressions
        (z3.Bool, z3.AtMost) that can be mixed into check(*constraints)
        alongside the veritas-wrapped constraints (Z3Backend._enc_bool_expr
        passes any already-raw z3 boolean expression through unchanged)."""
        return self.v._backend._ctx


def build_verifier_cache(at, n_features, base_timeout=5.0):
    """
    Returns {0: CachedTreeVerifier, 1: CachedTreeVerifier} for the two flip
    directions:
      0 -> predicted class 0, checks whether class 1 overtakes it, using
           `at` directly with a STRICT constraint (an exact score tie is
           still class 0 under the calibrated convention, so it is correctly
           NOT counted as a flip to class 1).
      1 -> predicted class 1, checks whether class 0 overtakes it, using
           `at.negate_leaf_values()` with a NON-STRICT constraint (an exact
           score tie means the negated tree's fvar() == 0, i.e. original
           score == 0, which the model's own tie-breaking convention (numpy
           argmax's lower-index-wins rule, matching clf.predict on a genuine
           0.5/0.5 probability tie) resolves to class 0 -- a real flip that
           a strict constraint would silently miss).
    Built once per model and shared across every sample attacked for that model.
    """
    return {
        0: CachedTreeVerifier(at, n_features, base_timeout=base_timeout, strict=True),
        1: CachedTreeVerifier(at.negate_leaf_values(), n_features, base_timeout=base_timeout, strict=False),
    }


# ---------------------------------------------------------------------------
# Automatic adversarial-example validation
# ---------------------------------------------------------------------------

class AdversarialExampleInvalid(Exception):
    """
    Raised by validate_adversarial_example when a solver-reported SAT model
    fails a basic sanity check. This should never trigger if the constraint
    encoding is correct -- it exists to catch encoding bugs loudly rather
    than silently reporting a bogus distance. It is a *cross-check*: the
    class-flip test uses AddTree.eval() directly, an entirely different code
    path from the Z3 encoding that produced xp, so it independently catches
    encoding/calibration mistakes rather than just re-confirming the same
    reasoning that produced xp in the first place.
    """


def extract_xs(cached_verifier):
    """
    Extracts the SAT model's feature assignment from a CachedTreeVerifier as
    a float array of length n_features. veritas's Z3Backend._extract_var
    returns None for any variable absent from the z3 model -- every feature
    is domain-constrained per query here so that should never happen, but if
    it ever does (an encoding regression), raise the same loud
    AdversarialExampleInvalid every other sanity check uses instead of
    letting a None propagate into an object-dtype numpy array and fail later
    with an unrelated TypeError.
    """
    xs = cached_verifier.model()["xs"]
    vals = []
    for i in range(cached_verifier.n_features):
        v = xs[i]
        if v is None:
            raise AdversarialExampleInvalid(
                f"solver SAT model has no assignment for feature {i} -- every "
                f"feature should be pinned by a per-query domain constraint, so "
                f"this indicates an encoding bug"
            )
        vals.append(float(v))
    return np.array(vals)


def validate_adversarial_example(xp, pred_class, predict_fn, numeric_features, cat_blocks,
                                  orig_example, tol=1e-6):
    """
    Run automatically on every solver-reported adversarial example. Checks:
      1. Every numeric feature lands on a valid integer bucket index, in range.
      2. Every categorical block is a valid one-hot vector (bits in {0,1},
         summing to exactly 1) -- EXCEPT a block that sums to exactly 0 AND
         whose ORIGINAL value (orig_example) was already all-zero: this
         happens when the tree's train-fit OneHotEncoder(handle_unknown=
         "ignore") saw a category at test time it never observed during
         fitting, encoding it as all-zero: not a real one-hot category, but a
         legitimate, unavoidable input the tree model can and does receive.
         Pinning/leaving such a block unchanged (Variant A always pins
         categoricals) must not be flagged as invalid. This does NOT relax
         the constraint the OTHER way: a block may not be freshly SET to
         all-zero by the solver if it didn't already start that way (Variant
         B's domain constraint enforces this, see robustness/variant_b.py's
         _domain_constraint).
      3. `predict_fn(xp)` -- an INDEPENDENT class-prediction function, entirely
         separate from whichever (possibly negated, possibly pairwise-decomposed
         for multiclass) tree the Z3 encoding actually searched over -- gives a
         DIFFERENT class than `pred_class`. For binary models this is typically
         `lambda xp: int(at.eval(xp)[0,0] > 0)`; for multiclass, the full
         multiclass AddTree's argmax (see robustness/multiclass.py).
    Raises AdversarialExampleInvalid with a description of every violation
    found (not just the first) if any check fails.
    """
    problems = []

    for feat in numeric_features:
        v = xp[feat.index]
        if abs(v - round(v)) > tol:
            problems.append(f"numeric '{feat.name}': value {v} is not an integer bucket index")
        elif not any(abs(round(v) - val) <= tol for val in feat.values):
            problems.append(f"numeric '{feat.name}': value {v} is not one of the valid "
                             f"bucket values {feat.values}")

    for block in cat_blocks:
        bits = xp[block.start: block.start + block.length]
        orig_bits = orig_example[block.start: block.start + block.length]
        orig_all_zero = np.all(np.abs(orig_bits) < tol)
        if not np.all((np.abs(bits) < tol) | (np.abs(bits - 1) < tol)):
            problems.append(f"categorical '{block.name}': bits not all in {{0,1}}: {bits}")
            continue
        total = bits.sum()
        if orig_all_zero and abs(total) < tol:
            continue  # legitimate: block was already all-zero, left unchanged
        if abs(total - 1.0) > tol:
            problems.append(f"categorical '{block.name}': one-hot bits sum to {total}, expected 1")

    pred_xp = predict_fn(xp)
    if pred_xp == pred_class:
        problems.append(
            f"class did not flip: predict_fn(xp) predicts class {pred_xp}, "
            f"same as the original point's class {pred_class}"
        )

    if problems:
        raise AdversarialExampleInvalid(
            "solver returned an invalid/non-flipping adversarial example:\n  "
            + "\n  ".join(problems) + f"\n  xp={xp.tolist()}"
        )
