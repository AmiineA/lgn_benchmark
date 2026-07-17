"""
Encoder round-trip tests: bucket index -> bits -> decode back to bucket
index, for both onehot and thermometer, using datasets/encoding.py's shared
helpers directly. These are the functions every dataset module's LGN
encoding goes through (adult/breast_cancer/compas per-row, diabetes/wdbc
vectorized), so a bug here would affect all five datasets identically.
"""

import numpy as np

from lgn_benchmark.datasets.encoding import thermometer_bits, onehot_bits, fit_bin_edges, bin_indices


def test_thermometer_roundtrip():
    n_bins = 7
    idx = np.arange(n_bins)
    bits = thermometer_bits(idx, n_bins)
    assert bits.shape == (n_bins, n_bins - 1)
    decoded = bits.sum(axis=1).astype(int)  # popcount == bucket index for thermometer
    np.testing.assert_array_equal(decoded, idx)
    # Monotonicity: every bit that's 1 at bucket b stays 1 at every bucket > b.
    for b in range(n_bins - 1):
        assert np.all(bits[b + 1:, :b + 1] >= bits[b, :b + 1])


def test_onehot_roundtrip():
    n_bins = 7
    idx = np.arange(n_bins)
    bits = onehot_bits(idx, n_bins)
    assert bits.shape == (n_bins, n_bins)
    assert np.all(bits.sum(axis=1) == 1.0)
    decoded = bits.argmax(axis=1)
    np.testing.assert_array_equal(decoded, idx)


def test_fit_bin_edges_dedup_reduces_effective_bins():
    # A feature dominated by a repeated value (like diabetes's Insulin
    # 0-sentinel) must yield fewer effective bins than requested.
    X = np.concatenate([np.zeros(600), np.linspace(1, 100, 168)]).reshape(-1, 1)
    edges, effective_n_bins = fit_bin_edges(X, n_bins=10)
    assert effective_n_bins[0] < 10
    assert len(edges[0]) == effective_n_bins[0] - 1


def test_fit_bin_edges_no_dedup_when_well_spread():
    X = np.linspace(0, 100, 1000).reshape(-1, 1)
    edges, effective_n_bins = fit_bin_edges(X, n_bins=10)
    assert effective_n_bins[0] == 10


def test_bin_indices_stay_within_effective_range():
    X_train = np.concatenate([np.zeros(600), np.linspace(1, 100, 168)]).reshape(-1, 1)
    edges, effective_n_bins = fit_bin_edges(X_train, n_bins=10)
    idx = bin_indices(X_train, edges)
    assert idx.min() >= 0
    assert idx.max() <= effective_n_bins[0] - 1
