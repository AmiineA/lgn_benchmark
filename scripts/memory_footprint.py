#!/usr/bin/env python3
"""
Memory footprint of trained models, from their saved files.

    python scripts/memory_footprint.py MODEL [MODEL ...] [--check X.npy] [--json OUT]

The footprint is len(pickle.dumps(inference object, protocol=5)), where the
inference object stores only what prediction reads, each field in the fewest
bits its type allows (integers: ceil(log2 n) bits for n possible values; real
numbers: float32). The encoding is defined in src/lgnrob/footprint.py.

SUPPORTED MODEL FILES (the type is read from the file extension):

  Logic gate network (difflogic, Petersen et al. 2022)
    .pt / .pth   either a checkpoint of this repository (a dict with "meta",
                 holding in_dim, C, k, l and tau, and "model_state"), or a
                 whole model saved with torch.save(model): a torch.nn.Sequential
                 of difflogic LogicLayer modules followed by a GroupSum.
                 Inputs: an (n, in_dim) array of 0/1.

  ReLU network
    .npz         arrays W0, b0, W1, b1, ... with W_i of shape (inputs, outputs);
                 ReLU after every layer but the last; one output unit means a
                 binary logistic output (class 1 iff the output is > 0),
                 otherwise the class is the argmax of the outputs.
    .joblib / .pkl / .pickle   a scikit-learn MLPClassifier (activation "relu").

  Tree models
    .joblib / .pkl / .pickle   a scikit-learn DecisionTreeClassifier or
                 RandomForestClassifier, or an xgboost XGBClassifier.
    .json / .ubj an xgboost model saved with save_model(...), objective
                 binary:logistic or multi:*.
                 Inputs: the model's own feature matrix (NaN = missing value).

Loading a pickled file (.pkl, .joblib, .pickle, and a .pt saved as a whole
model) runs code stored in it: only load files you trust. Load a pickled
scikit-learn or xgboost model with the library version that saved it.

--check X.npy  checks, on the inputs saved in X.npy, that predicting from the
               inference object gives the model's own prediction. The script
               stops with an error if it does not.
--json OUT     also writes the results to OUT.

Requirements: numpy; torch and difflogic for LGNs; scikit-learn for
scikit-learn models; xgboost for xgboost models.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from lgnrob import footprint as fp  # noqa: E402

PICKLED = (".joblib", ".pkl", ".pickle")


def load_model(path):
    """(inference object, the model as saved, the model's own predict on X)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".pt", ".pth"):
        return _load_lgn(path)
    if suffix == ".npz":
        return _load_relu_npz(path)
    if suffix in (".json", ".ubj"):
        return _load_xgboost(path)
    if suffix in PICKLED:
        import joblib
        model = joblib.load(path)
        classes = model.classes_
        return (fp.inference_object(model), model,
                lambda X: np.searchsorted(classes, model.predict(X)))
    raise ValueError(f"{path}: unsupported model file type {suffix}")


def _load_lgn(path):
    import torch
    from lgnrob.verify.gatenet import GateNet
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(saved, dict) and "model_state" in saved:       # this repository's format
        from lgnrob.models.lgn import load_lgn_checkpoint
        saved, _ = load_lgn_checkpoint(path, device="cpu")
    net = GateNet.from_torch(saved.eval())
    return fp.inference_object(net), saved, net.predict


def _load_relu_npz(path):
    from lgnrob.models.relu import load_relu_npz, relu_classes, relu_forward
    coefs, intercepts = load_relu_npz(path)
    return (fp.relu_inference_object(coefs, intercepts),
            {"coefs": coefs, "intercepts": intercepts},
            lambda X: relu_classes(relu_forward(coefs, intercepts, X)))


def _load_xgboost(path):
    import xgboost as xgb
    booster = xgb.Booster()
    booster.load_model(str(path))

    def booster_predict(X):
        p = booster.predict(xgb.DMatrix(np.asarray(X, dtype=np.float32)))
        return (p > 0.5).astype(int) if p.ndim == 1 else p.argmax(axis=1)

    return fp.inference_object(booster), booster, booster_predict


def measure(path, X=None) -> dict:
    """Footprint of one model file; with X, also checks its predictions."""
    obj, saved, reference = load_model(path)
    row = {"file": str(path), "family": obj["family"],
           "footprint_bytes": fp.memory_footprint(obj),
           "payload_bytes": fp.payload_bytes(obj),
           "library_bytes": len(pickle.dumps(saved, protocol=fp.PICKLE_PROTOCOL))}
    if X is not None:
        agree = float((fp.predict(obj, X) == reference(X)).mean())
        if agree != 1.0:
            raise AssertionError(f"{path}: the inference object agrees with the model "
                                 f"on only {agree:.4%} of the inputs checked")
        row["n_checked"] = int(len(X))
    return row


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="+", type=Path, help="saved model files")
    p.add_argument("--check", type=Path, help="inputs (.npy) to check predictions on")
    p.add_argument("--json", type=Path, help="also write the results here")
    args = p.parse_args(argv)
    X = np.load(args.check) if args.check else None
    rows = [measure(m, X) for m in args.models]
    for r in rows:
        checked = f", checked on {r['n_checked']} inputs" if "n_checked" in r else ""
        print(f"{r['footprint_bytes']:>10,d} B  {r['family']:5s} {r['file']}"
              f"  (pickled as saved: {r['library_bytes']:,d} B{checked})")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
