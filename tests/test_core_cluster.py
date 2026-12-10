from __future__ import annotations

import pytest

from enum_forge.core.cluster import (
    NATURAL_WIDTHS,
    Clustering,
    ValueCluster,
    cluster_observations,
    fits,
    normalize,
    to_signed,
    width_mask,
)
from enum_forge.core.model import KIND_ASSIGN, KIND_BIT_TEST, KIND_CASE, KIND_EQUAL, Observation


def test_width_helpers():
    assert [width_mask(width) for width in NATURAL_WIDTHS] == [0xFF, 0xFFFF, 0xFFFFFFFF, (1 << 64) - 1]
    assert fits(-128, 1) and fits(255, 1) and not fits(256, 1) and not fits(-129, 1)
    assert not fits(True, 1) and not fits("1", 4)
    assert normalize(-1, 4) == 0xFFFFFFFF and normalize(0xFFFFFFFF, 4) == 0xFFFFFFFF
    assert normalize(1 << 32, 4) is None
    assert to_signed(0xFF, 1) == -1 and to_signed(0x7F, 1) == 127 and to_signed(0x1FF, 1) == -1
    assert to_signed(0x80000000, 4) == -(1 << 31)
    for bad in (0, 3, 16, True, "4"):
        with pytest.raises(ValueError):
            width_mask(bad)


def test_equal_patterns_merge_across_spellings():
    observations = [
        Observation(-1, KIND_EQUAL, 4, 0x20),
        Observation(0xFFFFFFFF, KIND_CASE, 4, 0x10),
        Observation(3, KIND_ASSIGN, 0, None),
        Observation(3, KIND_CASE, 4, 0x30),
        Observation(1 << 40, KIND_EQUAL, 8, 0x40),
    ]
    result = cluster_observations(observations, 4)
    assert isinstance(result, Clustering) and result.width == 4
    assert result.patterns == (3, 0xFFFFFFFF)
    three, minus_one = result.clusters
    assert minus_one.count == 2 and minus_one.kinds == ((KIND_CASE, 1), (KIND_EQUAL, 1))
    assert minus_one.addresses == (0x10, 0x20) and minus_one.sizes == (4,)
    assert three.kinds == ((KIND_CASE, 1), (KIND_ASSIGN, 1)) and three.addresses == (0x30,) and three.sizes == (0, 4)
    assert result.dropped == (observations[-1],)


def test_addresses_are_capped():
    observations = [Observation(1, KIND_EQUAL, 4, 0x1000 + n) for n in range(40)]
    (cluster,) = cluster_observations(observations, 4).clusters
    assert cluster.count == 40 and len(cluster.addresses) == 16 and cluster.addresses[0] == 0x1000


def test_cluster_helpers():
    cluster = ValueCluster(4, 3, ((KIND_BIT_TEST, 2), (KIND_ASSIGN, 1)))
    assert cluster.kind_count(KIND_BIT_TEST) == 2 and cluster.kind_count(KIND_CASE) == 0
    assert cluster.has_any([KIND_ASSIGN]) and not cluster.has_any({KIND_CASE, KIND_EQUAL})


def test_cluster_input_checks():
    with pytest.raises(TypeError):
        cluster_observations([(1, KIND_EQUAL)], 4)
    with pytest.raises(ValueError):
        cluster_observations([], 3)
    assert cluster_observations([], 1).clusters == ()
