"""
A warm-up must cost time and change nothing else.

Both trainers run a throwaway fit before the timed one so that BLAS thread-pool
setup, CUDA context creation and first-touch page faults are not billed to the
model being measured. That is only legitimate if the fitted model is bit
identical with and without it: a warm-up that perturbs an RNG stream would
quietly decouple these results from the grid runs they are compared against,
and the corruption would look exactly like ordinary seed noise.

So it is asserted here on real data, per family, rather than argued from how
the libraries are supposed to behave.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"
ENV_SRC = str(REPO / "src")

# german_credit is the smallest dataset of the study (1000 rows), so this stays
# a test rather than a job.
DATASET, SEED = "german_credit", 0


def _run(script: str, args: list[str], out: Path):
    env = {"PYTHONPATH": ENV_SRC, "PATH": __import__("os").environ["PATH"],
           "HOME": __import__("os").environ.get("HOME", "")}
    r = subprocess.run([sys.executable, str(SCRIPTS / script),
                        "--dataset", DATASET, "--seed", str(SEED),
                        "--out", str(out), *args],
                       cwd=REPO, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.fail(f"{script} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r


def test_relu_warmup_does_not_change_the_fit(tmp_path):
    a, b = tmp_path / "warm", tmp_path / "cold"
    _run("train_relu.py", ["--arch", "4"], a)
    _run("train_relu.py", ["--arch", "4", "--no-warmup"], b)

    fa = a / DATASET / f"relu_4_seed{SEED}_weights.npz"
    fb = b / DATASET / f"relu_4_seed{SEED}_weights.npz"
    with np.load(fa) as za, np.load(fb) as zb:
        assert sorted(za.files) == sorted(zb.files)
        for k in za.files:
            np.testing.assert_array_equal(
                za[k], zb[k],
                err_msg=f"ReLU weight {k!r} differs with and without warm-up -- "
                        f"the warm-up is perturbing the fit, not just the clock")

    ra = json.loads((a / DATASET / f"relu_4_seed{SEED}.json").read_text())
    rb = json.loads((b / DATASET / f"relu_4_seed{SEED}.json").read_text())
    assert ra["test_accuracy"] == rb["test_accuracy"]
    assert ra["n_iter"] == rb["n_iter"]


def test_lgn_warmup_does_not_change_the_fit(tmp_path):
    """The LGN warm-up runs BEFORE torch.manual_seed and on synthetic tensors.
    If it ever moves after the seeding, or starts drawing real batches, the
    train DataLoader's shuffle changes and this test fails -- which is the
    entire reason it exists."""
    a, b = tmp_path / "warm", tmp_path / "cold"
    common = ["--k", "80", "--l", "5", "--tau", "18",
              "--num-iterations", "60", "--eval-freq", "0"]
    _run("train_lgn.py", common, a)
    _run("train_lgn.py", [*common, "--no-warmup"], b)

    import torch
    stem = f"lgn_l5_k80_tau18_seed{SEED}"
    ca = torch.load(a / DATASET / f"{stem}.pt", map_location="cpu", weights_only=False)
    cb = torch.load(b / DATASET / f"{stem}.pt", map_location="cpu", weights_only=False)
    assert sorted(ca["model_state"]) == sorted(cb["model_state"])
    for k in ca["model_state"]:
        np.testing.assert_array_equal(
            ca["model_state"][k].numpy(), cb["model_state"][k].numpy(),
            err_msg=f"LGN tensor {k!r} differs with and without warm-up -- the "
                    f"warm-up is advancing an RNG stream the real run depends on")

    ra = json.loads((a / DATASET / f"{stem}.json").read_text())
    rb = json.loads((b / DATASET / f"{stem}.json").read_text())
    assert ra["test_accuracy"] == rb["test_accuracy"]
