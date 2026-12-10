"""
Encode/decode round-trip, and agreement between our flattened layout and
lgn_benchmark's own.

The property that matters: our layout is not a reimplementation, it is a
flattening. So the tests here check (a) that the flattening is faithful to
lgn_layout's offsets, (b) that encode/decode is a bijection on the valid
manifold, and (c) that the REAL encoded test data -- the arrays an LGN
checkpoint was actually trained on -- round-trips through our functions
unchanged. (c) is the one that would catch a thermometer polarity or a block
ordering mistake; (a) and (b) would not.
"""

import numpy as np
import pytest

from conftest import ALL_DATASETS, FAST_DATASETS

from common import encoding as enc
from common.datasets import load_test_split


@pytest.mark.parametrize("dataset", ALL_DATASETS)
def test_layout_matches_lgn_benchmark(dataset, seed, encoding_size):
    """Our flattened specs must reproduce lgn_layout's blocks exactly."""
    from lgnrob.verify.lgn_circuit import (
        compute_feature_weights_lgn, lgn_layout)

    numeric_specs, cat_specs = lgn_layout(
        dataset, numeric_encoding="thermometer", seed=seed,
        encoding_size=encoding_size)
    weights = compute_feature_weights_lgn(numeric_specs)
    specs = enc.layout(dataset, seed, encoding_size)

    assert len(specs) == len(numeric_specs) + len(cat_specs)
    by_name = {s.name: s for s in specs}

    for feat in numeric_specs:
        s = by_name[feat.name]
        assert (s.kind, s.encoding) == ("numeric", "thermometer")
        assert (s.start, s.width, s.n_buckets) == (feat.start, feat.width, feat.n_buckets)
        assert s.width == feat.n_buckets - 1          # thermometer drops one bit
        assert s.weight == pytest.approx(weights[feat.name])
        # w_j = 1/(n_buckets-1), the formula compute_feature_weights_lgn uses.
        if feat.n_buckets > 1:
            assert s.weight == pytest.approx(1.0 / (feat.n_buckets - 1))

    for block in cat_specs:
        s = by_name[block.name]
        assert (s.kind, s.encoding) == ("categorical", "onehot")
        assert (s.start, s.width, s.n_buckets) == (block.start, block.length, block.length)
        assert s.weight == 0.0


@pytest.mark.parametrize("dataset", ALL_DATASETS)
def test_blocks_tile_the_bit_vector(dataset, seed, encoding_size):
    specs = enc.layout(dataset, seed, encoding_size)
    covered = np.zeros(enc.in_dim(specs), dtype=int)
    for s in specs:
        covered[s.start:s.stop] += 1
    assert (covered == 1).all(), "blocks must tile with no gap and no overlap"


@pytest.mark.parametrize("dataset", ALL_DATASETS)
def test_encode_decode_bijection_on_every_level(dataset, seed, encoding_size):
    """Every reachable level of every block encodes to a valid code that
    decodes back to itself."""
    specs = enc.layout(dataset, seed, encoding_size)
    for s in specs:
        for level in range(s.n_buckets):
            bits = enc.encode_block(s, level)
            assert len(bits) == s.width
            assert enc.decode_block(s, bits) == level
            if s.encoding == "thermometer":
                # Monotone non-increasing, and popcount == level.
                assert list(bits) == sorted(bits, reverse=True)
                assert int(bits.sum()) == level
            else:
                assert int(bits.sum()) == 1
                assert int(np.argmax(bits)) == level


@pytest.mark.parametrize("dataset", ALL_DATASETS)
def test_random_points_roundtrip(dataset, seed, encoding_size):
    specs = enc.layout(dataset, seed, encoding_size)
    rng = np.random.default_rng(0)
    for _ in range(200):
        levels = np.array([rng.integers(0, s.n_buckets) for s in specs])
        bits = enc.encode(levels, specs)
        assert enc.is_valid(bits, specs), enc.block_problems(bits, specs)
        assert np.array_equal(enc.decode(bits, specs), levels)


@pytest.mark.parametrize("dataset", ALL_DATASETS)
def test_real_encoded_data_roundtrips(dataset, seed, encoding_size):
    """The strongest check: the ACTUAL arrays lgn_benchmark produces must be
    valid under our validity predicate and survive decode->encode unchanged.

    A thermometer polarity flip, an off-by-one in the bit convention, or a
    wrong block order would pass every synthetic test above and fail here.
    """
    X, y, n_classes = load_test_split(dataset, seed, encoding_size)
    specs = enc.layout(dataset, seed, encoding_size)
    assert n_classes == 2
    assert X.shape[1] == enc.in_dim(specs)

    for row in X:
        problems = enc.block_problems(row, specs)
        assert not problems, f"{dataset}: real encoded data is invalid: {problems[:3]}"
        levels = enc.decode(row, specs)
        assert np.array_equal(enc.encode(levels, specs), np.asarray(row, dtype=np.int8))


@pytest.mark.parametrize("dataset", ALL_DATASETS)
def test_invalid_codes_are_rejected(dataset, seed, encoding_size):
    """Validity must actually reject things, or it validates nothing."""
    specs = enc.layout(dataset, seed, encoding_size)
    therm = next((s for s in specs if s.encoding == "thermometer" and s.width >= 2), None)
    if therm is not None:
        bits = enc.encode(np.zeros(len(specs), dtype=int), specs)
        bits[therm.start + 1] = 1          # 0,1,... -> non-monotone
        assert not enc.is_valid(bits, specs)

    cat = next((s for s in specs if s.encoding == "onehot" and s.width >= 2), None)
    if cat is not None:
        bits = enc.encode(np.zeros(len(specs), dtype=int), specs)
        bits[cat.start + 1] = 1            # two hot bits
        assert not enc.is_valid(bits, specs)
        bits = enc.encode(np.zeros(len(specs), dtype=int), specs)
        bits[cat.start] = 0                # all-zero block: rejected, matching
        assert not enc.is_valid(bits, specs)   # milp_lgn's `sum == 1`


@pytest.mark.parametrize("dataset", FAST_DATASETS)
def test_discretization_id_is_stable_and_discriminating(dataset, encoding_size):
    a = enc.discretization_id(dataset, 0, encoding_size)
    assert a == enc.discretization_id(dataset, 0, encoding_size), "must be deterministic"
    assert a != enc.discretization_id(dataset, 0, encoding_size + 2), \
        "a different nominal bucket count must change the id"


def test_discretization_id_tracks_the_split_seed():
    """The id answers "do these two runs share a discrete input space?".

    For a quantile-binned dataset the seed moves the split, hence the bin
    edges, hence the id. For a fixed-split dataset it must NOT: adult's
    partition is the fixed UCI one and breast_cancer's loaders hardcode
    random_state=0, so every seed yields the same encoding, and an id that
    said otherwise would block a legitimate cross-seed comparison. Run
    identity lives in Instance.split_seed and model_id instead.
    """
    for ds in ("wdbc", "diabetes"):
        assert enc.SEED_AFFECTS_DISCRETIZATION[ds]
        assert enc.discretization_id(ds, 0, 10) != enc.discretization_id(ds, 1, 10)
    for ds in ("breast_cancer", "adult"):
        assert not enc.SEED_AFFECTS_DISCRETIZATION[ds]
        assert enc.discretization_id(ds, 0, 10) == enc.discretization_id(ds, 1, 10)


def test_compas_is_not_reachable():
    """compas is the only multiclass dataset and is deliberately excluded."""
    with pytest.raises(ValueError):
        enc.layout("compas", 0, 10)
