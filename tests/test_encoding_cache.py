"""
Regression tests for item 2.5 (.npz caching of encoded datasets):
  - a cache hit returns data byte-identical to a fresh (uncached) call.
  - distinct (seed, encoding, encoding_size, max_train_samples) combinations
    never collide on the same cache entry -- the actual correctness risk of
    adding a cache in the first place.
Uses a temp cache root (monkeypatched) so this test never touches or
depends on the user's real ~/.cache/lgn_benchmark/encoded.
"""

import numpy as np
import pytest

import lgn_benchmark.datasets.encoding as encoding_mod
from lgn_benchmark.datasets.compas import load_for_trees as load_compas_trees, load_for_lgn as load_compas_lgn
from lgn_benchmark.datasets.diabetes import load_for_trees as load_diabetes_trees


@pytest.fixture
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(encoding_mod, "_CACHE_ROOT", str(tmp_path / "encoded"))
    yield tmp_path


def test_cache_hit_matches_fresh_call(isolated_cache):
    fresh = load_compas_trees(seed=0, use_cache=False)
    miss = load_compas_trees(seed=0)  # populates the cache
    hit = load_compas_trees(seed=0)   # must read from the now-populated cache
    for a, b, c in zip(fresh, miss, hit):
        assert np.array_equal(a, b)
        assert np.array_equal(a, c)


def test_different_seeds_do_not_collide(isolated_cache):
    r0 = load_compas_trees(seed=0)
    r1 = load_compas_trees(seed=1)
    assert not np.array_equal(r0[0], r1[0])


def test_different_numeric_encoding_does_not_collide(isolated_cache):
    therm = load_compas_lgn(seed=0, numeric_encoding="thermometer")
    onehot = load_compas_lgn(seed=0, numeric_encoding="onehot")
    assert therm[4] != onehot[4]  # in_dim differs


def test_different_encoding_size_does_not_collide(isolated_cache):
    ten = load_diabetes_trees(seed=0, feature_encoding="ordinal", encoding_size=10)
    five = load_diabetes_trees(seed=0, feature_encoding="ordinal", encoding_size=5)
    assert not np.array_equal(ten[0], five[0])


def test_continuous_vs_ordinal_does_not_collide(isolated_cache):
    cont = load_diabetes_trees(seed=0, feature_encoding="continuous")
    ordinal = load_diabetes_trees(seed=0, feature_encoding="ordinal")
    assert not np.array_equal(cont[0], ordinal[0])


def test_use_cache_false_bypasses_read_and_write(isolated_cache):
    load_compas_trees(seed=0, use_cache=False)
    cache_dir = isolated_cache / "encoded"
    assert not cache_dir.exists() or list(cache_dir.glob("*.npz")) == []
