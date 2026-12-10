from __future__ import annotations

import pytest

from enum_forge.core.classify import (
    ENUM_KINDS,
    FLAGS,
    SEQUENTIAL,
    Classification,
    classify,
    density,
    is_single_bit,
    is_union_of,
)
from enum_forge.core.cluster import ValueCluster
from enum_forge.core.model import KIND_ASSIGN, KIND_BIT_CLEAR, KIND_BIT_SET, KIND_BIT_TEST, KIND_CASE, KIND_EQUAL


def clusters(*entries):
    """``(pattern, kind, count)`` entries -> clusters (one kind each)."""
    return [ValueCluster(pattern, count, ((kind, count),)) for pattern, kind, count in entries]


def test_helpers():
    assert is_single_bit(1) and is_single_bit(1 << 63) and not is_single_bit(0) and not is_single_bit(6)
    assert not is_single_bit(-4) and not is_single_bit(True)
    assert is_union_of(5, [1, 4]) and is_union_of(0x30, [0x10, 0x20, 0x40])
    assert not is_union_of(3, [1]) and not is_union_of(3, [6]) and not is_union_of(0, [1])
    assert is_union_of(0x30, [0, -1, 0x30])
    assert not is_union_of(-1, [1]) and not is_union_of(True, [1])
    assert density([1, 2, 3]) == 1.0 and density([5]) == 1.0 and density([]) == 1.0
    assert density([1, 4]) == 0.5 and density([1, 1, 2]) == 1.0


def test_classification_validation():
    assert Classification(FLAGS, ("a", "b")).reason == "a; b"
    assert set(ENUM_KINDS) == {FLAGS, SEQUENTIAL}
    with pytest.raises(ValueError):
        Classification("bitfield", ())
    with pytest.raises(TypeError):
        classify([(1, 2)])


def test_only_zero_is_sequential():
    assert classify(clusters((0, KIND_EQUAL, 3))).kind == SEQUENTIAL
    assert classify([]).kind == SEQUENTIAL


def test_bit_masks_make_flags():
    result = classify(clusters((1, KIND_BIT_TEST, 2), (4, KIND_BIT_SET, 1), (8, KIND_BIT_CLEAR, 1)))
    assert result.kind == FLAGS
    assert result.reasons == ("the variable is used with bit masks: 2 bit tests, 1 bit set, 1 bit clear",)


def test_bit_masks_with_combinations_are_flags():
    result = classify(clusters((1, KIND_BIT_TEST, 1), (4, KIND_BIT_TEST, 1), (5, KIND_EQUAL, 3), (0x40, KIND_ASSIGN, 1), (0, KIND_EQUAL, 1)))
    assert result.kind == FLAGS
    assert result.reasons[-1] == "the other values are single bits or combinations of the masks"


def test_switch_cases_outweigh_unrelated_bit_masks():
    result = classify(clusters((1, KIND_BIT_TEST, 1), (3, KIND_CASE, 1), (7, KIND_CASE, 1)))
    assert result.kind == SEQUENTIAL and "2 switch cases outweigh the bit masks" in result.reason


def test_frequent_bit_masks_outweigh_discrete_values():
    result = classify(clusters((1, KIND_BIT_TEST, 3), (6, KIND_EQUAL, 1)))
    assert result.kind == FLAGS and result.reason.startswith("the bit masks outweigh")


def test_frequent_discrete_values_outweigh_bit_masks():
    result = classify(clusters((1, KIND_BIT_TEST, 1), (6, KIND_EQUAL, 2), (7, KIND_EQUAL, 1)))
    assert result.kind == SEQUENTIAL and result.reason.startswith("the discrete values outweigh")


def test_switch_cases_are_sequential():
    result = classify(clusters((1, KIND_CASE, 1), (2, KIND_CASE, 1), (4, KIND_CASE, 1), (8, KIND_CASE, 1), (0x10, KIND_CASE, 1)))
    assert result.kind == SEQUENTIAL and result.reason == "the values are 5 switch cases"
    assert classify(clusters((9, KIND_CASE, 1))).reason == "the values are 1 switch case"


def test_sparse_single_bits_are_flags():
    assert classify(clusters((0x10, KIND_EQUAL, 1), (0x20, KIND_EQUAL, 1), (0x40, KIND_ASSIGN, 1))).kind == FLAGS
    assert classify(clusters((1, KIND_EQUAL, 1), (2, KIND_EQUAL, 1), (4, KIND_EQUAL, 1), (8, KIND_EQUAL, 1))).kind == SEQUENTIAL
    assert classify(clusters((0x10, KIND_EQUAL, 1), (0x20, KIND_EQUAL, 1))).kind == SEQUENTIAL
    assert classify(clusters((0x10, KIND_EQUAL, 1), (0x20, KIND_EQUAL, 1), (0x41, KIND_EQUAL, 1))).kind == SEQUENTIAL


def test_discrete_values_are_sequential():
    result = classify(clusters((7, KIND_EQUAL, 1), (0x51, KIND_ASSIGN, 1), (0x100, KIND_EQUAL, 1)))
    assert result == Classification(SEQUENTIAL, ("the values are used as discrete values",))
