from __future__ import annotations

import pytest

from enum_forge.core.model import (
    BIT_KINDS,
    DISCRETE_KINDS,
    KIND_ASSIGN,
    KIND_BIT_TEST,
    KIND_CASE,
    KIND_EQUAL,
    KIND_LABELS,
    KIND_PLURALS,
    KINDS,
    MAX_ADDRESS,
    MAX_EXPR_SIZE,
    MAX_VALUE,
    MIN_VALUE,
    EnumMember,
    Ignored,
    ILExpr,
    Observation,
    VarRef,
    describe_kinds,
    is_address,
    is_identity,
    is_int,
    is_value,
)


def test_kinds_are_complete_and_labelled():
    assert set(KINDS) == set(KIND_LABELS) == set(KIND_PLURALS)
    assert BIT_KINDS | DISCRETE_KINDS | {KIND_ASSIGN} == set(KINDS)
    assert not BIT_KINDS & DISCRETE_KINDS
    for kind in KINDS:
        assert KIND_PLURALS[kind].startswith(KIND_LABELS[kind])


def test_integer_predicates():
    assert is_int(3) and not is_int(True) and not is_int(3.0) and not is_int("3")
    assert is_value(MIN_VALUE) and is_value(MAX_VALUE) and not is_value(MAX_VALUE + 1) and not is_value(MIN_VALUE - 1)
    assert not is_value(False)
    assert is_address(0) and is_address(MAX_ADDRESS) and not is_address(-1) and not is_address(MAX_ADDRESS + 1)


@pytest.mark.parametrize(
    "value, expected",
    [
        ((1, 0, 10), True),
        ((0, 0, -8), True),
        ((255, MAX_ADDRESS, MAX_VALUE), True),
        ((256, 0, 0), False),
        ((-1, 0, 0), False),
        ((0, -1, 0), False),
        ((0, 0, MAX_VALUE + 1), False),
        ((0, 0), False),
        ([1, 0, 10], False),
        ((1, 0, True), False),
        ("abc", False),
    ],
)
def test_is_identity(value, expected):
    assert is_identity(value) is expected


def test_var_ref_validation():
    assert VarRef((1, 2, 3)).version == -1
    assert VarRef((1, 2, 3), 7).version == 7
    with pytest.raises(ValueError):
        VarRef((1, 2))
    with pytest.raises(ValueError):
        VarRef((1, 2, 3), -2)
    with pytest.raises(ValueError):
        VarRef((1, 2, 3), True)


def test_il_expr_accessors():
    left, right = ILExpr("VAR", size=4), ILExpr("CONST", constant=3)
    node = ILExpr("CMP_E", (("left", left), ("right", right), ("right", left)))
    assert node.first("left") is left
    assert node.first("missing") is None
    assert node.every("right") == (right, left)
    assert node.every("missing") == ()


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"op": 3}, TypeError),
        ({"op": "cmp_e"}, ValueError),
        ({"op": "A" * 65}, ValueError),
        ({"op": ""}, ValueError),
        ({"children": [("left", ILExpr("NOP"))]}, TypeError),
        ({"children": (("left", "not a node"),)}, TypeError),
        ({"children": (("left",),)}, TypeError),
        ({"children": ((3, ILExpr("NOP")),)}, TypeError),
        ({"children": (("", ILExpr("NOP")),)}, ValueError),
        ({"children": (("r" * 65, ILExpr("NOP")),)}, ValueError),
        ({"size": -1}, ValueError),
        ({"size": MAX_EXPR_SIZE + 1}, ValueError),
        ({"size": True}, ValueError),
        ({"address": -1}, ValueError),
        ({"var": (1, 0, 10)}, TypeError),
        ({"constant": MAX_VALUE + 1}, ValueError),
        ({"sources": [VarRef((1, 0, 0))]}, TypeError),
        ({"sources": ((1, 0, 0),)}, TypeError),
        ({"index": -5}, ValueError),
    ],
)
def test_il_expr_validation(kwargs, error):
    arguments = {"op": "NOP"}
    arguments.update(kwargs)
    with pytest.raises(error):
        ILExpr(**arguments)


def test_observation_validation():
    observation = Observation(-1, KIND_EQUAL, 4, 0x401000)
    assert observation.value == -1 and observation.address == 0x401000
    with pytest.raises(ValueError):
        Observation(MAX_VALUE + 1, KIND_EQUAL)
    with pytest.raises(ValueError):
        Observation(1, "unknown")
    with pytest.raises(ValueError):
        Observation(1, KIND_CASE, size=-1)
    with pytest.raises(ValueError):
        Observation(1, KIND_CASE, address=-1)


def test_ignored_validation():
    assert Ignored(0xFF, "truncation").reason == "truncation"
    with pytest.raises(ValueError):
        Ignored(MIN_VALUE - 1, "x")
    with pytest.raises(TypeError):
        Ignored(1, 3)
    with pytest.raises(ValueError):
        Ignored(1, "")
    with pytest.raises(ValueError):
        Ignored(1, "two\nlines")
    with pytest.raises(ValueError):
        Ignored(1, "ok", address=-3)


def test_enum_member_validation():
    member = EnumMember("STATE_0x1", 1, 2, ((KIND_CASE, 2),))
    assert not member.existing
    with pytest.raises(ValueError):
        EnumMember("", 1)
    with pytest.raises(TypeError):
        EnumMember(5, 1)
    with pytest.raises(ValueError):
        EnumMember("X", MAX_VALUE + 1)
    with pytest.raises(ValueError):
        EnumMember("X", 1, -1)
    with pytest.raises(ValueError):
        EnumMember("X", 1, 1, (("bogus", 1),))
    with pytest.raises(ValueError):
        EnumMember("X", 1, 1, ((KIND_CASE,),))
    with pytest.raises(TypeError):
        EnumMember("X", 1, existing=1)


def test_describe_kinds():
    assert describe_kinds(((KIND_CASE, 2), (KIND_EQUAL, 1))) == "switch case x2, comparison"
    assert describe_kinds(((KIND_BIT_TEST, 1),)) == "bit test"
    assert describe_kinds(()) == ""
