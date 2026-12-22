from __future__ import annotations

import pytest

from enum_forge.core.merge import ExistingEnum, MergeResult, merge_members, resolve_implicit_values
from enum_forge.core.model import KIND_ASSIGN, KIND_CASE, KIND_EQUAL, EnumMember


def proposed(*pairs, kinds=((KIND_CASE, 1),)):
    return [EnumMember(name, value, 1, kinds) for name, value in pairs]


def test_existing_enum_validation():
    existing = ExistingEnum("state_t", 4, False, (("IDLE", 0), ("RUN", None)))
    assert existing.names == frozenset({"IDLE", "RUN"})
    for kwargs in (
        {"name": ""},
        {"width": 3},
        {"width": True},
        {"members": (("", 1),)},
        {"members": (("A",),)},
        {"members": ((1, 1),)},
        {"members": (("A", 1 << 64),)},
    ):
        arguments = {"name": "e", "width": 4, "signed": False, "members": ()}
        arguments.update(kwargs)
        with pytest.raises(ValueError):
            ExistingEnum(**arguments)
    with pytest.raises(TypeError):
        ExistingEnum("e", 4, 1)


def test_resolve_implicit_values():
    assert resolve_implicit_values([("A", None), ("B", None), ("C", 10), ("D", None), ("E", -1), ("F", None)]) == (
        ("A", 0),
        ("B", 1),
        ("C", 10),
        ("D", 11),
        ("E", -1),
        ("F", 0),
    )


def test_user_names_are_never_changed():
    existing = ExistingEnum("state_t", 4, False, (("STATE_IDLE", 0), ("STATE_READY", 1)))
    result = merge_members(existing, proposed(("STATE_0x0", 0), ("STATE_0x1", 1), ("STATE_0x2", 2)))
    assert isinstance(result, MergeResult)
    assert [(m.name, m.value, m.existing) for m in result.members] == [
        ("STATE_IDLE", 0, True),
        ("STATE_READY", 1, True),
        ("STATE_0x2", 2, False),
    ]
    assert [m.name for m in result.additions] == ["STATE_0x2"]
    assert result.kept == (("STATE_IDLE", "STATE_0x0"), ("STATE_READY", "STATE_0x1"))
    assert result.members[0].count == 1 and result.members[0].kinds == ((KIND_CASE, 1),)


def test_name_clashes_are_renamed():
    existing = ExistingEnum("e", 4, False, (("E_0x2", 7),))
    result = merge_members(existing, proposed(("E_0x2", 2), ("E_0x3", 3)), taken=frozenset({"E_0x3"}))
    assert [m.name for m in result.additions] == ["E_0x2_2", "E_0x3_2"]
    assert result.renamed == (("E_0x2", "E_0x2_2"), ("E_0x3", "E_0x3_2"))


def test_values_that_do_not_fit_are_skipped():
    existing = ExistingEnum("small", 1, False, (("A", 1),))
    result = merge_members(existing, proposed(("B", 0x100), ("C", -1), ("D", 0x7F)))
    assert [m.name for m in result.skipped] == ["B"]
    assert [(m.name, m.value) for m in result.additions] == [("C", 0xFF), ("D", 0x7F)]


def test_signed_existing_enumerations_read_negative_values():
    existing = ExistingEnum("err", 4, True, (("OK", 0), ("FAIL", 0xFFFFFFFF)))
    result = merge_members(existing, proposed(("ERR_NEG_0x1", -1), ("ERR_NEG_0x2", 0xFFFFFFFE)))
    assert [(m.name, m.value) for m in result.members] == [("OK", 0), ("FAIL", -1), ("ERR_NEG_0x2", -2)]
    assert result.kept == (("FAIL", "ERR_NEG_0x1"),)


def test_implicit_values_are_matched():
    existing = ExistingEnum("e", 2, False, (("A", None), ("B", None), ("C", None)))
    result = merge_members(existing, proposed(("X_0x2", 2), ("X_0x3", 3)))
    assert result.kept == (("C", "X_0x2"),)
    assert [(m.name, m.value) for m in result.additions] == [("X_0x3", 3)]


def test_duplicate_proposals_combine_their_evidence():
    existing = ExistingEnum("e", 4, False, ())
    members = [EnumMember("A", 1, 2, ((KIND_CASE, 2),)), EnumMember("B", 0x100000001 & 0xFFFFFFFF, 1, ((KIND_ASSIGN, 1),))]
    result = merge_members(existing, members)
    assert len(result.additions) == 1
    assert result.additions[0].count == 3 and result.additions[0].kinds == ((KIND_CASE, 2), (KIND_ASSIGN, 1))
    assert result.kept == ()


def test_duplicate_existing_values_keep_the_first_name():
    existing = ExistingEnum("e", 4, False, (("FIRST", 5), ("ALIAS", 5)))
    result = merge_members(existing, proposed(("E_0x5", 5), kinds=((KIND_EQUAL, 1),)))
    assert result.kept == (("FIRST", "E_0x5"),) and result.additions == ()
    assert [m.name for m in result.members] == ["FIRST", "ALIAS"]


def test_type_checks():
    with pytest.raises(TypeError):
        merge_members("e", [])
    with pytest.raises(TypeError):
        merge_members(ExistingEnum("e", 4, False), [("A", 1)])


def test_names_merge_cannot_carry_are_refused_when_the_enumeration_is_built():
    # merge_members turns every existing member into an EnumMember; a name it would reject
    # must fail here, with the documented ValueError, not later inside the merge.
    for kwargs in (
        {"name": "two\nlines"},
        {"name": "x" * 1025},
        {"members": (("A\x00B", 1),)},
        {"members": (("A\rB", 1),)},
        {"members": (("M" * 1025, 1),)},
    ):
        arguments = {"name": "e", "width": 4, "signed": False, "members": ()}
        arguments.update(kwargs)
        with pytest.raises(ValueError):
            ExistingEnum(**arguments)
    with pytest.raises(TypeError):
        ExistingEnum("e", 4, False, [("A", 1)])  # members are a tuple
    with pytest.raises(ValueError):
        ExistingEnum("e", 4.0, False)
    qualified = ExistingEnum("Foo::Color", 4, False, (("Color::Red", 0), ("x" * 1024, 1)))
    result = merge_members(qualified, proposed(("C_0x0", 0), ("C_0x2", 2)))
    assert [m.name for m in result.members] == ["Color::Red", "x" * 1024, "C_0x2"]


def test_user_names_survive_every_kind_of_collision():
    """A realistic second pass over an enumeration the user already curated."""
    existing = ExistingEnum(
        "msg_type_t",
        2,
        True,
        (("MSG_HELLO", 1), ("MSG_BYE", None), ("MSG_ERROR", -1), ("MSG_TYPE_0x5", 9), ("MSG_PING", 0x10)),
    )
    plan = proposed(
        ("MSG_TYPE_0x1", 1),  # same value as MSG_HELLO
        ("MSG_TYPE_0x2", 2),  # the implicit value of MSG_BYE
        ("MSG_TYPE_NEG_0x1", 0xFFFF),  # -1 as a 2-byte pattern: MSG_ERROR
        ("MSG_TYPE_0x5", 5),  # a new value whose generated name the user gave to 9
        ("MSG_PING", 0x20),  # a new value whose generated name is a user name
        ("MSG_TYPE_0x10000", 0x10000),  # does not fit 2 bytes
    )
    result = merge_members(existing, plan, taken=frozenset({"MSG_TYPE_0x5_2"}))
    assert [(m.name, m.value) for m in result.members if m.existing] == [
        ("MSG_HELLO", 1), ("MSG_BYE", 2), ("MSG_ERROR", -1), ("MSG_TYPE_0x5", 9), ("MSG_PING", 0x10)
    ]
    assert [(m.name, m.value) for m in result.additions] == [("MSG_TYPE_0x5_3", 5), ("MSG_PING_2", 0x20)]
    assert result.kept == (("MSG_HELLO", "MSG_TYPE_0x1"), ("MSG_BYE", "MSG_TYPE_0x2"), ("MSG_ERROR", "MSG_TYPE_NEG_0x1"))
    assert result.renamed == (("MSG_TYPE_0x5", "MSG_TYPE_0x5_3"), ("MSG_PING", "MSG_PING_2"))
    assert [m.name for m in result.skipped] == ["MSG_TYPE_0x10000"]
    assert (result.name, result.width, result.signed) == ("msg_type_t", 2, True)


def test_existing_values_that_do_not_fit_the_width_are_never_masked():
    existing = ExistingEnum("small", 1, False, (("MAX", 0xFF), ("PAST", None), ("BIG", 0x1234)))
    result = merge_members(existing, proposed(("Z", 0), ("P", 0x34)))
    assert [(m.name, m.value) for m in result.members[:3]] == [("MAX", 0xFF), ("PAST", 0x100), ("BIG", 0x1234)]
    assert [(m.name, m.value) for m in result.unfit] == [("PAST", 0x100), ("BIG", 0x1234)]
    # neither takes the slot of the value it would mask to: the real 0 and 0x34 are appended
    assert [(m.name, m.value) for m in result.additions] == [("Z", 0), ("P", 0x34)] and result.kept == ()
    signed = merge_members(ExistingEnum("s", 1, True, (("LOW", -0x81),)), proposed(("Q", 0x7F)))
    assert signed.unfit[0].value == -0x81 and [m.value for m in signed.additions] == [0x7F]


def test_an_implicit_value_past_64_bits_wraps_like_a_64_bit_counter():
    existing = ExistingEnum("wide", 8, False, (("TOP", (1 << 64) - 1), ("NEXT", None)))
    result = merge_members(existing, proposed(("Z", 0)))
    assert [(m.name, m.value) for m in result.members] == [("TOP", (1 << 64) - 1), ("NEXT", 0)]
    assert result.unfit == () and result.kept == (("NEXT", "Z"),)
    narrow = merge_members(ExistingEnum("n", 1, False, (("TOP", (1 << 64) - 1), ("NEXT", None))), proposed(("A", 1)))
    assert [m.name for m in narrow.unfit] == ["TOP"] and narrow.members[1].value == 0
