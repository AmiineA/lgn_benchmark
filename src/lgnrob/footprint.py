"""
Memory footprint of a trained model, measured on a compact encoding of what
its prediction reads.

    memory_footprint(obj) = len(pickle.dumps(obj, protocol=5))

applied to an INFERENCE OBJECT, not to the object the training library returns.
Library objects carry state that prediction never reads (an LGN's 16
real-valued weights per gate, scikit-learn's optimiser state and loss history,
a tree's impurities and sample counts), and that overhead differs between
libraries and even between versions of one library.

The inference object keeps every field that prediction reads, nothing is
pruned or simplified, and each field is stored according to its type only:

    integer   the fewest bits that hold every value the field can take,
              ceil(log2 n) for n possible values
    real      float32 (the standard deployment precision)
    boolean   1 bit

all in one bit stream. Per family:

    LGN       per gate: operator, one of 16 (4 bits), and the indices of its
              two inputs in the previous layer of width w (ceil(log2 w) bits
              each). Class c scores the c-th of C equal groups of the last layer.
    ReLU      weights and biases (float32).
    Trees     per split node: feature (ceil(log2 n_features) bits), threshold
              (float32), left and right child (ceil(log2 n_nodes) bits each)
              and the direction of a missing value (1 bit); per leaf: the
              class (decision tree), the class probabilities (random forest,
              float32 each) or the margin (gradient boosting, float32); plus,
              for gradient boosting, the base margin (float32).

The sizes and bit widths that the decoder needs (layer widths, node counts,
number of classes) are kept as a header of Python integers, counted by the
pickle too. `predict(obj, X)` decodes the object and predicts from it alone;
checking that it agrees with the original model is what shows that nothing was
lost. `payload_bytes(obj)` is the size of the bit stream alone.
"""
from __future__ import annotations

import json
import pickle

import numpy as np

PICKLE_PROTOCOL = 5


# --------------------------------------------------------------------------
# the metric
# --------------------------------------------------------------------------

def memory_footprint(obj: object) -> int:
    """Bytes of the pickled object, with a fixed protocol so that the number
    does not depend on the Python version's default."""
    return len(pickle.dumps(obj, protocol=PICKLE_PROTOCOL))


def payload_bytes(obj: dict) -> int:
    """Bytes of the bit stream of an inference object, without the header."""
    return int(obj["bits"].nbytes)


def bits_for(n_values: int) -> int:
    """Fewest bits that distinguish n_values values (0 for one value)."""
    return max(int(n_values) - 1, 0).bit_length()


class BitWriter:
    """Fields of given widths, appended to one bit stream."""

    def __init__(self):
        self._parts: list[str] = []

    def write(self, value: int, width: int) -> None:
        if width:
            self._parts.append(format(int(value), f"0{width}b"))

    def write_all(self, values, width: int) -> None:
        for v in values:
            self.write(v, width)

    def write_float32(self, values) -> None:
        for v in np.atleast_1d(np.asarray(values, dtype=np.float32)).ravel():
            self.write(int(v.view(np.uint32)), 32)

    def to_array(self) -> np.ndarray:
        bits = "".join(self._parts)
        return np.packbits(np.frombuffer(bits.encode(), dtype=np.uint8) - ord("0"))


class BitReader:
    """Reads back what BitWriter wrote, in the same order and widths."""

    def __init__(self, packed: np.ndarray):
        self._bits = "".join(map(str, np.unpackbits(packed)))
        self._pos = 0

    def read(self, width: int) -> int:
        if not width:
            return 0
        v = int(self._bits[self._pos:self._pos + width], 2)
        self._pos += width
        return v

    def read_all(self, n: int, width: int) -> np.ndarray:
        return np.array([self.read(width) for _ in range(n)], dtype=np.int64)

    def read_float32(self, n: int) -> np.ndarray:
        return np.array([self.read(32) for _ in range(n)], dtype=np.uint32).view(np.float32)


# --------------------------------------------------------------------------
# LGN
# --------------------------------------------------------------------------

def lgn_inference_object(net) -> dict:
    """From a hardened LGN (lgnrob.verify.gatenet.GateNet, whose node ids are
    global: inputs first, then each layer in order)."""
    widths = [net.n_inputs, *net.layer_sizes]
    first = np.cumsum([0, *widths])             # global id of each layer's first node
    w, g = BitWriter(), 0
    for layer, size in enumerate(net.layer_sizes):
        sl = slice(g, g + size)
        index_bits = bits_for(widths[layer])
        w.write_all(net.op_ids[sl], 4)
        w.write_all(net.pred_a[sl] - first[layer], index_bits)
        w.write_all(net.pred_b[sl] - first[layer], index_bits)
        g += size
    return {"family": "lgn",
            "header": (int(net.n_inputs), int(net.n_classes), tuple(net.layer_sizes)),
            "bits": w.to_array()}


def _lgn_predict(obj, X):
    n_inputs, C, sizes = obj["header"]
    r = BitReader(obj["bits"])
    h = (np.asarray(X) > 0.5).astype(np.int64)
    prev = n_inputs
    for size in sizes:
        ops = r.read_all(size, 4)
        a, b = r.read_all(size, bits_for(prev)), r.read_all(size, bits_for(prev))
        # difflogic operator ids are truth tables read MSB first:
        # op(x, y) = bit (3 - 2x - y) of the id
        h = (ops >> (3 - 2 * h[:, a] - h[:, b])) & 1
        prev = size
    return h.reshape(len(h), C, -1).sum(axis=2).argmax(axis=1)


# --------------------------------------------------------------------------
# ReLU network
# --------------------------------------------------------------------------

def relu_inference_object(coefs, intercepts) -> dict:
    """From the weight matrices (inputs x outputs) and bias vectors of an MLP
    with ReLU hidden layers (e.g. scikit-learn's coefs_ and intercepts_)."""
    w = BitWriter()
    for W, v in zip(coefs, intercepts):
        w.write_float32(W)
        w.write_float32(v)
    return {"family": "relu",
            "header": tuple(np.shape(W) for W in coefs),
            "bits": w.to_array()}


def _relu_predict(obj, X):
    r = BitReader(obj["bits"])
    layers = [(r.read_float32(n * m).reshape(n, m), r.read_float32(m))
              for n, m in obj["header"]]
    h = np.asarray(X, dtype=np.float32)
    for W, v in layers[:-1]:
        h = np.maximum(h @ W + v, 0)
    out = h @ layers[-1][0] + layers[-1][1]
    # one output unit = binary logistic output; otherwise one unit per class
    return (out[:, 0] > 0).astype(int) if out.shape[1] == 1 else out.argmax(axis=1)


# --------------------------------------------------------------------------
# tree models
# --------------------------------------------------------------------------
# One tree, as the library numbers its nodes: feature, threshold, left, right
# and default_left (where a missing value goes) per node, left = -1 at a leaf,
# and its leaf values. Split
# nodes are renumbered 0..S-1 and leaves S..S+L-1, so a child index tells
# split from leaf and each kind of node stores only its own fields. A leaf
# value is a class (leaf_bits bits) or real numbers (leaf_bits None: float32).

def _write_tree(w, feature, threshold, left, right, default_left, leaf_value,
                n_features, leaf_bits):
    is_leaf = np.asarray(left) < 0
    splits, leaves = np.flatnonzero(~is_leaf), np.flatnonzero(is_leaf)
    new = np.empty(len(is_leaf), dtype=np.int64)
    new[splits], new[leaves] = np.arange(len(splits)), len(splits) + np.arange(len(leaves))
    child_bits = bits_for(len(is_leaf))
    for s in splits:
        w.write(feature[s], bits_for(n_features))
        w.write_float32(threshold[s])
        w.write(new[left[s]], child_bits)
        w.write(new[right[s]], child_bits)
        w.write(default_left[s], 1)
    for leaf in leaves:
        if leaf_bits is None:
            w.write_float32(leaf_value[leaf])
        else:
            w.write(leaf_value[leaf], leaf_bits)
    return len(splits), len(leaves)


def sklearn_tree_inference_object(model) -> dict:
    """From a fitted scikit-learn DecisionTreeClassifier or
    RandomForestClassifier (one output)."""
    forest = hasattr(model, "estimators_")
    C, n_features = len(model.classes_), int(model.n_features_in_)
    w, shapes = BitWriter(), []
    for est in (model.estimators_ if forest else [model]):
        t = est.tree_
        proba = t.value[:, 0, :] / t.value[:, 0, :].sum(axis=1, keepdims=True)
        # a forest averages its trees' class probabilities; a tree predicts a class
        leaf, leaf_bits = (proba, None) if forest else (proba.argmax(axis=1), bits_for(C))
        shapes.append(_write_tree(w, t.feature, t.threshold, t.children_left,
                                  t.children_right, t.missing_go_to_left, leaf,
                                  n_features, leaf_bits))
    return {"family": "trees",
            "header": ("forest" if forest else "tree", C, n_features, tuple(shapes)),
            "bits": w.to_array()}


def xgboost_inference_object(model) -> dict:
    """From a fitted xgboost XGBClassifier, read from the booster's own JSON
    model (exact float32 thresholds and leaf values)."""
    booster = model.get_booster() if hasattr(model, "get_booster") else model
    learner = json.loads(booster.save_raw(raw_format="json"))["learner"]
    objective = learner["objective"]["name"]
    gbtree = learner["gradient_booster"]["model"]
    n_features = int(learner["learner_model_param"]["num_feature"])
    n_classes = max(2, int(learner["learner_model_param"]["num_class"]))
    w, shapes = BitWriter(), []
    w_class = bits_for(n_classes) if n_classes > 2 else 0
    for t, cls in zip(gbtree["trees"], gbtree["tree_info"]):
        w.write(cls, w_class)                       # the class a tree scores
        cond = np.asarray(t["split_conditions"], dtype=np.float32)   # leaf value at a leaf
        shapes.append(_write_tree(w, t["split_indices"], cond, t["left_children"],
                                  t["right_children"], t["default_left"], cond,
                                  n_features, None))
    base = float(learner["learner_model_param"]["base_score"].strip("[]"))
    if objective == "binary:logistic":
        base = float(np.log(base / (1 - base)))     # stored as a probability
    elif not objective.startswith("multi:"):
        raise ValueError(f"unsupported objective {objective}")
    w.write_float32(base)
    return {"family": "trees",
            "header": ("boosting", n_classes, n_features, tuple(shapes)),
            "bits": w.to_array()}


def _tree_predict(obj, X):
    kind, C, n_features, shapes = obj["header"]
    r = BitReader(obj["bits"])
    X = np.asarray(X, dtype=np.float32)
    rows = np.arange(len(X))
    outputs, classes = [], []
    for n_split, n_leaf in shapes:
        if kind == "boosting":
            classes.append(r.read(bits_for(C) if C > 2 else 0))
        child_bits = bits_for(n_split + n_leaf)
        feat, thr, left, right, default_left = [], [], [], [], []
        for _ in range(n_split):
            feat.append(r.read(bits_for(n_features)))
            thr.append(r.read_float32(1)[0])
            left.append(r.read(child_bits))
            right.append(r.read(child_bits))
            default_left.append(r.read(1))
        if kind == "tree":
            leaf = r.read_all(n_leaf, bits_for(C))
        else:
            leaf = r.read_float32(n_leaf * (C if kind == "forest" else 1)).reshape(n_leaf, -1)
        feat, thr = np.array(feat, dtype=np.int64), np.array(thr, dtype=np.float32)
        left, right = np.array(left, dtype=np.int64), np.array(right, dtype=np.int64)
        default_left = np.array(default_left, dtype=bool)
        node = np.zeros(len(X), dtype=np.int64)     # the root: split 0, or leaf 0 if no split
        active = node < n_split
        while active.any():
            k = node[active]
            x = X[rows[active], feat[k]]
            # xgboost goes left if x < threshold, scikit-learn if x <= threshold;
            # a missing value goes where the split says
            go_left = x < thr[k] if kind == "boosting" else x <= thr[k]
            go_left = np.where(np.isnan(x), default_left[k], go_left)
            node[active] = np.where(go_left, left[k], right[k])
            active = node < n_split
        outputs.append(leaf[node - n_split])
    if kind == "tree":
        return outputs[0]
    if kind == "forest":
        return np.sum([o.astype(np.float64) for o in outputs], axis=0).argmax(axis=1)
    base = r.read_float32(1)[0]
    margins = np.stack([o[:, 0] for o in outputs])
    if C == 2:
        return (margins.sum(axis=0) + base > 0).astype(int)
    # one margin per class, each tree adding to its own class; the base margin
    # is the same for every class, so it does not change the argmax
    cls = np.asarray(classes)
    return np.stack([margins[cls == c].sum(axis=0) for c in range(C)], axis=1).argmax(axis=1)


# --------------------------------------------------------------------------
# one entry point
# --------------------------------------------------------------------------

def inference_object(model) -> dict:
    """The inference object of a hardened LGN (GateNet), a scikit-learn
    MLPClassifier, DecisionTreeClassifier or RandomForestClassifier, or an
    xgboost XGBClassifier."""
    name = type(model).__name__
    if name == "GateNet":
        return lgn_inference_object(model)
    if name == "MLPClassifier":
        return relu_inference_object(model.coefs_, model.intercepts_)
    if name in ("DecisionTreeClassifier", "RandomForestClassifier"):
        return sklearn_tree_inference_object(model)
    if name in ("XGBClassifier", "Booster"):
        return xgboost_inference_object(model)
    raise TypeError(f"no inference object defined for {name}")


def predict(obj: dict, X) -> np.ndarray:
    """Class indices predicted from the inference object alone."""
    return {"lgn": _lgn_predict, "relu": _relu_predict,
            "trees": _tree_predict}[obj["family"]](obj, X)
