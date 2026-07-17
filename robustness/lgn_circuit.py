"""
Shared LGN-side verification infrastructure: gate-circuit encoding, per-dataset
bit layout, domain constraints, and adversarial-example validation. Consumed
by robustness/variant_a.py (weighted thermometer bit-flip budget) and
robustness/variant_b.py (L0, feature-block count).

Encodes the gate circuit directly in Z3: the 16-entry gate truth table below
is small and fully known (verified identical to difflogic's own
functional.py's bin_op), and class comparison reduces to plain popcount
arithmetic over two GroupSum class-chunks (GroupSum itself is just a
contiguous reshape+sum, not a learned layer, so slicing the last LogicLayer's
gate list is the entire "encoding" GroupSum needs). No veritas dependency:
LGNs are attacked with a plain z3.Solver directly (gate constraints added
once, permanently; per-query constraints passed as temporary assumptions to
solver.check(*constraints), native z3 behaviour).
"""

import numpy as np
import torch
import z3

from difflogic import LogicLayer, GroupSum
from lgn_model import build_lgn


# ---------------------------------------------------------------------------
# 16-gate truth table (id -> operator), identical to difflogic/functional.py's
# bin_op.
# ---------------------------------------------------------------------------

def _gate_expr(op_id, A, B):
    if op_id == 0:  return z3.BoolVal(False)
    if op_id == 1:  return z3.And(A, B)
    if op_id == 2:  return z3.And(A, z3.Not(B))
    if op_id == 3:  return A
    if op_id == 4:  return z3.And(z3.Not(A), B)
    if op_id == 5:  return B
    if op_id == 6:  return z3.Xor(A, B)
    if op_id == 7:  return z3.Or(A, B)
    if op_id == 8:  return z3.Not(z3.Or(A, B))
    if op_id == 9:  return z3.Not(z3.Xor(A, B))
    if op_id == 10: return z3.Not(B)
    if op_id == 11: return z3.Or(z3.Not(B), A)
    if op_id == 12: return z3.Not(A)
    if op_id == 13: return z3.Or(z3.Not(A), B)
    if op_id == 14: return z3.Not(z3.And(A, B))
    if op_id == 15: return z3.BoolVal(True)
    raise ValueError(f"invalid gate op_id: {op_id}")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_lgn_checkpoint(path, device="cpu"):
    """Reconstructs a trained LGN via lgn_model.build_lgn + the saved
    state_dict (LogicLayer.selected_inputs round-trips through state_dict()
    as a registered buffer, so no separate connection-restoration step is
    needed)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    meta = ckpt["meta"]
    model = build_lgn(meta["in_dim"], meta["C"], meta["k"], meta["l"], meta["tau"], device=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, meta


# ---------------------------------------------------------------------------
# Gate-circuit encoding
# ---------------------------------------------------------------------------

def encode_lgn_circuit(model, input_vars):
    """
    Walks Sequential(Flatten, LogicLayer, ..., GroupSum). Returns
    (class_chunks, constraints): class_chunks[c] is the list of z3 Bool gate
    variables GroupSum contiguously assigns to class c.
    """
    constraints = []
    prev = input_vars
    C = None
    layer_idx = 0
    for layer in model:
        if isinstance(layer, torch.nn.Flatten):
            continue
        if isinstance(layer, LogicLayer):
            a_idx = layer.selected_inputs[:, 0].cpu().numpy()
            b_idx = layer.selected_inputs[:, 1].cpu().numpy()
            op_ids = layer.weights.argmax(dim=-1).cpu().numpy()
            curr = []
            for g in range(len(a_idx)):
                A = prev[int(a_idx[g])]
                B = prev[int(b_idx[g])]
                gate_var = z3.Bool(f"g{layer_idx}_{g}")
                constraints.append(gate_var == _gate_expr(int(op_ids[g]), A, B))
                curr.append(gate_var)
            prev = curr
            layer_idx += 1
        elif isinstance(layer, GroupSum):
            C = layer.k
    if C is None:
        raise ValueError("model has no GroupSum layer")
    K = len(prev)
    assert K % C == 0, (K, C)
    per_class = K // C
    class_chunks = [prev[c * per_class:(c + 1) * per_class] for c in range(C)]
    return class_chunks, constraints


class CachedLgnCircuit:
    """
    Encodes the gate circuit into a plain z3.Solver exactly ONCE, reused
    across every sample and every query for this model via
    solver.check(*constraints) -- native z3 temporary-assumption semantics.
    One instance serves EVERY class-pair comparison for the whole model
    (GroupSum computes all C classes' outputs from the SAME circuit, so
    there's no per-direction or per-pair rebuild -- only the temporary
    "which two chunks are compared" constraint changes per query).

    numeric_specs (optional): if given, each numeric feature's domain
    constraint (numeric_domain_constraint -- "these bits form a valid
    bucket encoding", a property of the LAYOUT alone, never of any
    particular attacked point) is asserted into the solver PERMANENTLY
    here, once per model, instead of being rebuilt and re-passed as a
    temporary assumption on every single binary-search step/query (Variant
    A) or every attacked point (Variant B) -- see numeric_popcount below and
    robustness/variant_a.py/variant_b.py's per-query constraint lists, which
    no longer need to include it once the circuit was built this way.
    Categorical blocks are NOT similarly hoistable: cat_domain_constraint's
    all-zero-if-original-was-all-zero exception (see that function's
    docstring) genuinely depends on the specific attacked point's original
    bits, not just the layout, so it must stay a per-point constraint.
    """

    def __init__(self, model, input_size, base_timeout_s=5.0, numeric_specs=None):
        self.input_size = input_size
        self.input_vars = [z3.Bool(f"x_{i}") for i in range(input_size)]
        self.class_chunks, gate_constraints = encode_lgn_circuit(model, self.input_vars)
        self.solver = z3.Solver()
        self.solver.set("timeout", max(1, int(base_timeout_s * 1000)))
        self.solver.add(*gate_constraints)

        # Precomputed once: the C per-class popcount expressions (used by
        # every flip_constraint/single query) and, if numeric_specs was
        # given, one popcount expression per numeric feature (used by
        # Variant A's numeric_budget_constraint every search step) -- both
        # are pure functions of the fixed circuit/layout, never of a query.
        self._class_popcounts = [
            z3.Sum([z3.If(g, 1, 0) for g in chunk]) for chunk in self.class_chunks
        ]
        self._numeric_popcounts = {}
        self._numeric_domain_asserted = set()
        if numeric_specs:
            for feat in numeric_specs:
                self.solver.add(numeric_domain_constraint(self, feat))
                self._numeric_domain_asserted.add(feat.name)
                bits = _bits_of(self, feat.start, feat.width)
                self._numeric_popcounts[feat.name] = z3.Sum([z3.If(b, 1, 0) for b in bits])

    def xvar(self, i):
        return self.input_vars[i]

    def popcount(self, class_idx):
        return self._class_popcounts[class_idx]

    def numeric_popcount(self, feat):
        """Cached per-feature popcount expression when this circuit was
        built with numeric_specs (see __init__); otherwise computed fresh
        (safe fallback for a circuit built without a layout)."""
        cached = self._numeric_popcounts.get(feat.name)
        if cached is not None:
            return cached
        bits = _bits_of(self, feat.start, feat.width)
        return z3.Sum([z3.If(b, 1, 0) for b in bits])

    def numeric_domain_already_asserted(self, feat_name):
        return feat_name in self._numeric_domain_asserted

    def check(self, constraints, timeout_s):
        # Z3 interprets a "timeout" param of exactly 0 as UNBOUNDED, not
        # "return immediately" -- a shrinking per-step search budget
        # (max_time - elapsed) / remaining_steps can round to 0ms, which
        # would otherwise silently turn a near-exhausted budget into an
        # unbounded solve. Clamping to >= 1ms keeps every query bounded.
        self.solver.set("timeout", max(1, int(timeout_s * 1000)))
        return self.solver.check(*constraints)

    def model(self):
        return self.solver.model()


def flip_constraint(circuit, pred_class, other_class):
    """
    other_class's popcount must (at least) match pred_class's -- with the
    SAME lower-index-wins tie-break torch.argmax uses: strict `>` when
    other_class is a HIGHER index (a popcount tie stays with the lower
    index, i.e. pred_class -- not a flip), non-strict `>=` when other_class
    is a LOWER index (a tie resolves TO other_class, since argmax picks the
    lower index on a tie -- a real flip that a uniformly-strict constraint
    would silently miss, since popcount ties are not measure-zero in this
    discrete search space).
    """
    if other_class > pred_class:
        return circuit.popcount(other_class) > circuit.popcount(pred_class)
    return circuit.popcount(other_class) >= circuit.popcount(pred_class)


# ---------------------------------------------------------------------------
# Bit layout: numeric (thermometer/one-hot) blocks and categorical (one-hot)
# blocks, with exact bit offsets into the flattened LGN input.
# ---------------------------------------------------------------------------

class NumericBitSpec:
    def __init__(self, name, start, encoding, n_buckets, values=None):
        self.name = name
        self.start = start
        self.encoding = encoding  # "thermometer" or "onehot"
        self.width = (n_buckets - 1) if encoding == "thermometer" else n_buckets
        self.n_buckets = n_buckets
        self.values = values if values is not None else list(range(n_buckets))


class CatBitSpec:
    def __init__(self, name, start, length, allowed_positions=None):
        self.name = name
        self.start = start
        self.length = length
        # Restricts which of the `length` one-hot positions Variant B (L0)
        # is allowed to move this block TO -- the tree-observed vocabulary
        # for this attribute (see lgn_layout's docstring on domain
        # alignment). None means unrestricted (every position is a valid
        # destination) -- used for datasets/blocks with no tree-side
        # counterpart to align against.
        self.allowed_positions = allowed_positions


def _nominal_widths_adult():
    """Fixed per-attribute widths matching datasets/adult.py's
    _NOMINAL_OPTION_LIST exactly: slicing _NOMINAL_OPTION_LIST[0:8] gives
    workclass's 8 categories including 'Never-worked', which does not
    appear in the observed UCI data -- these widths reflect the FIXED
    allocated encoding the checkpoint was actually trained on, not observed
    category counts."""
    from datasets.adult import _NOMINAL_ATTRS, _NOMINAL_OPTION_LIST
    widths = {
        "workclass": 8, "education": 16, "marital-status": 7, "occupation": 14,
        "relationship": 6, "race": 5, "sex": 2, "native-country": 41,
    }
    assert sum(widths[a] for a in _NOMINAL_ATTRS) == len(_NOMINAL_OPTION_LIST), (
        "adult nominal widths no longer match _NOMINAL_OPTION_LIST -- "
        "datasets/adult.py must have changed"
    )
    return widths


def _allowed_positions(full_vocab, tree_categories):
    """tree_categories: the observed category strings for this attribute
    from robustness.tree_verifier.get_layout (a CategoricalBlock.categories
    list), or None if that attribute has no tree-side counterpart. Returns
    the set of bit positions in `full_vocab` those categories occupy, or
    None (unrestricted) if tree_categories is None."""
    if tree_categories is None:
        return None
    vocab_index = {c: i for i, c in enumerate(full_vocab)}
    return {vocab_index[c] for c in tree_categories if c in vocab_index}


def lgn_layout(dataset, numeric_encoding="thermometer", seed=0, encoding_size=10):
    """
    Mirrors robustness/tree_verifier.py's get_layout(), but computes LGN BIT
    offsets instead of bucket-index columns, and reads each dataset's OWN
    LGN-specific encoding logic directly rather than reusing the tree
    layout's bit widths: the tree layouts' categorical blocks are fit from
    an OneHotEncoder on the TRAIN SPLIT ONLY, which can be NARROWER than
    what the LGN checkpoint was trained on if a rare category is absent from
    that split (adult's real UCI data never contains "Never-worked", so a
    train-fit encoder would give workclass width 7, but the LGN's fixed
    encoding allocates 8 -- using the wrong width would misalign every bit
    offset after that block).

    Domain alignment (categorical blocks, adult/breast_cancer/compas only):
    although the BIT WIDTH must stay full (mandatory for offset
    correctness), Variant B (L0) additionally cross-references
    robustness.tree_verifier.get_layout(dataset, seed) to restrict which of
    those bit positions are valid ATTACK destinations
    (CatBitSpec.allowed_positions) to the categories the tree side actually
    observed in its train split -- otherwise the LGN attacker could flip a
    point by selecting a category no tree split has ever seen, which the
    tree attacker structurally cannot do, breaking "homogeneous by
    construction" for Variant B's k values. Variant A never varies
    categorical blocks (always pinned) so this restriction is computed but
    unused there.

    Returns (numeric_specs: list[NumericBitSpec], cat_specs: list[CatBitSpec]).
    """
    if dataset == "adult":
        from datasets.adult import _NOMINAL_ATTRS, _BUCKET_FN, _TREE_NUM, _NOMINAL_OPTION_LIST
        from robustness.tree_verifier import get_layout as get_tree_layout

        widths = _nominal_widths_adult()
        full_vocab = {}
        vpos = 0
        for attr in _NOMINAL_ATTRS:
            full_vocab[attr] = _NOMINAL_OPTION_LIST[vpos:vpos + widths[attr]]
            vpos += widths[attr]

        _, tree_cat_blocks = get_tree_layout("adult", seed=seed)
        tree_cats_by_name = {b.name: b.categories for b in tree_cat_blocks}

        cat_specs = []
        pos = 0
        for attr in _NOMINAL_ATTRS:
            allowed = _allowed_positions(full_vocab[attr], tree_cats_by_name.get(attr))
            cat_specs.append(CatBitSpec(attr, pos, widths[attr], allowed_positions=allowed))
            pos += widths[attr]
        numeric_specs = []
        for name in _TREE_NUM:
            _, n_buckets = _BUCKET_FN[name]
            numeric_specs.append(NumericBitSpec(name, pos, numeric_encoding, n_buckets))
            pos += numeric_specs[-1].width
        return numeric_specs, cat_specs

    elif dataset == "breast_cancer":
        from datasets.breast_cancer import _ATTRIBUTES, _ORDERED, _NOMINAL
        from robustness.tree_verifier import get_layout as get_tree_layout

        _, tree_cat_blocks = get_tree_layout("breast_cancer", seed=seed)
        tree_cats_by_name = {b.name: b.categories for b in tree_cat_blocks}

        cat_specs = []
        pos = 0
        for attr in _NOMINAL:
            n = len(_ATTRIBUTES[attr])
            allowed = _allowed_positions(_ATTRIBUTES[attr], tree_cats_by_name.get(attr))
            cat_specs.append(CatBitSpec(attr, pos, n, allowed_positions=allowed))
            pos += n
        numeric_specs = []
        for attr in _ORDERED:
            n_buckets = len(_ATTRIBUTES[attr])
            numeric_specs.append(NumericBitSpec(attr, pos, numeric_encoding, n_buckets))
            pos += numeric_specs[-1].width
        return numeric_specs, cat_specs

    elif dataset == "compas":
        from datasets.compas import _NOMINAL, _ORDERED, _download, get_lgn_cat_map
        from robustness.tree_verifier import get_layout as get_tree_layout

        df = _download()
        cat_map = get_lgn_cat_map(seed)  # train-only vocabulary -- see that
        # function's docstring: unlike adult/breast_cancer, compas has no
        # externally-fixed option list, so its LGN bit width is unified onto
        # the SAME train-fit vocabulary the tree side uses (this is also
        # datasets.compas.load_for_lgn's own cat_map, so a checkpoint's
        # in_dim and this verification-time layout can never disagree).
        _, tree_cat_blocks = get_tree_layout("compas", seed=seed)
        tree_cats_by_name = {b.name: b.categories for b in tree_cat_blocks}

        cat_specs = []
        pos = 0
        for attr in _NOMINAL:
            vocab = cat_map[attr]
            n = len(vocab)
            # allowed_positions collapses to "every position" here (vocab
            # IS the tree-observed vocabulary now, by construction) -- kept
            # for parity with adult/breast_cancer, not because compas still
            # needs restricting.
            allowed = _allowed_positions(vocab, tree_cats_by_name.get(attr))
            cat_specs.append(CatBitSpec(attr, pos, n, allowed_positions=allowed))
            pos += n
        values = sorted(float(v) for v in df[_ORDERED].unique())
        numeric_specs = [NumericBitSpec(_ORDERED, pos, numeric_encoding, len(values), values=values)]
        return numeric_specs, cat_specs

    elif dataset == "diabetes":
        from datasets.diabetes import _FEATURES, get_effective_n_bins
        eff = get_effective_n_bins(seed=seed, encoding_size=encoding_size)
        numeric_specs = []
        pos = 0
        for i, name in enumerate(_FEATURES):
            numeric_specs.append(NumericBitSpec(name, pos, numeric_encoding, int(eff[i])))
            pos += numeric_specs[-1].width
        return numeric_specs, []

    elif dataset == "wdbc":
        from sklearn.datasets import load_breast_cancer
        from datasets.wdbc import get_effective_n_bins
        names = load_breast_cancer().feature_names
        eff = get_effective_n_bins(seed=seed, encoding_size=encoding_size)
        numeric_specs = []
        pos = 0
        for i, name in enumerate(names):
            numeric_specs.append(NumericBitSpec(str(name), pos, numeric_encoding, int(eff[i])))
            pos += numeric_specs[-1].width
        return numeric_specs, []

    else:
        raise ValueError(f"no LGN layout for dataset {dataset!r}")


def compute_feature_weights_lgn(numeric_specs):
    """w_j = 1/(n_buckets-1) per numeric feature -- identical formula and
    identical bucket counts to robustness.tree_verifier.compute_feature_weights,
    so trees and LGN attacks on the same dataset are commensurable feature
    for feature. Keyed by feature name (bit offsets differ between the two
    representations, bucket counts don't)."""
    w = {}
    for feat in numeric_specs:
        span = max(feat.values) - min(feat.values)
        w[feat.name] = 1.0 / span if span > 1e-12 else 0.0
    return w


# ---------------------------------------------------------------------------
# Domain constraints shared by both variants
# ---------------------------------------------------------------------------

def _bits_of(circuit, start, width):
    return [circuit.xvar(start + i) for i in range(width)]


def numeric_domain_constraint(circuit, feat: NumericBitSpec):
    """Or over the feat.n_buckets valid encodings of this block -- without
    this, Z3 is free to pick a bit pattern that doesn't correspond to any
    real bucket at all (e.g. a non-monotonic thermometer code), which the
    gate circuit would still evaluate (deterministically, on whatever bits
    it's given) but which wouldn't decode back to a real input."""
    bits = _bits_of(circuit, feat.start, feat.width)
    options = []
    if feat.encoding == "thermometer":
        for b in range(feat.n_buckets):
            options.append(z3.And(*[bits[i] if i < b else z3.Not(bits[i])
                                     for i in range(feat.width)]))
    else:  # onehot
        for b in range(feat.n_buckets):
            options.append(z3.And(*[bits[i] == (i == b) for i in range(feat.width)]))
    return z3.Or(*options)


def numeric_popcount(circuit, feat: NumericBitSpec):
    """Module-level wrapper kept for call-site compatibility
    (robustness/variant_a.py); delegates to CachedLgnCircuit's own cached
    per-feature popcount (see that class's docstring) instead of rebuilding
    the z3.Sum expression on every call."""
    return circuit.numeric_popcount(feat)


def cat_pin_constraint(circuit, block: CatBitSpec, example):
    bits = _bits_of(circuit, block.start, block.length)
    orig = [bool(round(float(example[block.start + i]))) for i in range(block.length)]
    return z3.And(*[b == o for b, o in zip(bits, orig)])


def cat_domain_constraint(circuit, block: CatBitSpec, orig=None):
    """Or over the block's valid one-hot patterns, restricted to
    block.allowed_positions if set (see lgn_layout's docstring on domain
    alignment) -- needed whenever a categorical block is allowed to vary
    (Variant B only; Variant A always pins categoricals, so never needs
    this). Also allows the all-zero pattern IFF `orig` (the block's
    original bit values) is itself already all-zero: this LGN encoding uses
    complete vocabularies (see module docstring), so this is not expected to
    trigger in practice, but the same all-zero-original-only relaxation
    used on the tree side (robustness.tree_verifier.validate_adversarial_example)
    is applied here defensively for parity."""
    bits = _bits_of(circuit, block.start, block.length)
    positions = block.allowed_positions if block.allowed_positions is not None else range(block.length)
    options = [z3.And(*[bits[i] == (i == c) for i in range(block.length)]) for c in positions]
    if orig is not None and all(abs(float(v)) < 1e-9 for v in orig):
        options.append(z3.And(*[z3.Not(b) for b in bits]))
    return z3.Or(*options)


# ---------------------------------------------------------------------------
# Automatic adversarial-example validation (mirrors
# robustness.tree_verifier.validate_adversarial_example, independent of the
# Z3 encoding that produced xp -- uses the REAL PyTorch model's forward
# pass, not a re-derivation from the same gate-circuit reasoning that found
# xp).
# ---------------------------------------------------------------------------

class AdversarialExampleInvalid(Exception):
    pass


def validate_adversarial_example_lgn(xp_bits, pred_class, model, in_dim, numeric_specs,
                                      cat_specs, orig_example, tol=1e-6):
    problems = []
    for feat in numeric_specs:
        seg = xp_bits[feat.start:feat.start + feat.width]
        if feat.encoding == "thermometer":
            ok = any(np.allclose(seg, [1.0] * b + [0.0] * (feat.width - b), atol=tol)
                     for b in range(feat.n_buckets))
        else:
            ok = any(np.allclose(seg, [1.0 if i == b else 0.0 for i in range(feat.width)], atol=tol)
                     for b in range(feat.n_buckets))
        if not ok:
            problems.append(f"numeric '{feat.name}': bits {seg} are not a valid "
                             f"{feat.encoding} encoding")
    for block in cat_specs:
        seg = xp_bits[block.start:block.start + block.length]
        orig_seg = orig_example[block.start:block.start + block.length]
        orig_all_zero = np.all(np.abs(orig_seg) < tol)
        is_onehot = any(np.allclose(seg, [1.0 if i == c else 0.0 for i in range(block.length)], atol=tol)
                        for c in range(block.length))
        is_all_zero = np.all(np.abs(seg) < tol)
        if not (is_onehot or (orig_all_zero and is_all_zero)):
            problems.append(f"categorical '{block.name}': bits {seg} are not valid one-hot")

    with torch.no_grad():
        x_t = torch.tensor(xp_bits, dtype=torch.float32).reshape(1, in_dim).round()
        pred_xp = int(model(x_t).argmax(-1).item())
    if pred_xp == pred_class:
        problems.append(f"class did not flip: model predicts class {pred_xp}, "
                         f"same as the original point's class {pred_class}")

    if problems:
        raise AdversarialExampleInvalid(
            "solver returned an invalid/non-flipping adversarial example:\n  "
            + "\n  ".join(problems) + f"\n  xp={xp_bits.tolist()}"
        )
