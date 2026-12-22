from __future__ import annotations

import pytest

from enum_forge.core.cenum import parse_c_enum
from enum_forge.core.classify import FLAGS, SEQUENTIAL
from enum_forge.core.errors import ParseError, PlanError
from enum_forge.core.forge import (
    AUTO,
    MODE_APPEND,
    MODE_CREATE,
    MODE_REPLACE,
    Decision,
    ForgeOptions,
    Proposal,
    decision_from_text,
    plan_enum,
    propose,
    summarize_ignored,
)
from enum_forge.core.merge import ExistingEnum
from enum_forge.core.model import (
    KIND_ASSIGN,
    KIND_BIT_CLEAR,
    KIND_BIT_SET,
    KIND_BIT_TEST,
    KIND_CASE,
    KIND_EQUAL,
    Ignored,
    Observation,
)


def obs(*entries, size=4):
    return [Observation(value, kind, size, 0x401000 + n) for n, (value, kind) in enumerate(entries)]


SWITCH = obs((0, KIND_CASE), (1, KIND_CASE), (2, KIND_CASE), (5, KIND_CASE), (2, KIND_EQUAL), (0, KIND_ASSIGN))
FLAG_USES = obs((1, KIND_BIT_TEST), (4, KIND_BIT_TEST), (0x10, KIND_BIT_SET), (0x20, KIND_BIT_CLEAR), (0x30, KIND_BIT_TEST), (0, KIND_EQUAL))
OPTIONS = ForgeOptions(var_name="arg1", function_name="sub_401000", var_width=4)


# ------------------------------------------------------------------ options


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"var_name": 3}, TypeError),
        ({"prefix": None}, TypeError),
        ({"var_width": -1}, ValueError),
        ({"var_width": 1 << 17}, ValueError),
        ({"var_signed": 1}, TypeError),
        ({"auto_named": "yes"}, TypeError),
        ({"include_assignments": 1}, TypeError),
        ({"kind": "bits"}, ValueError),
        ({"register_names": {"rax"}}, TypeError),
        ({"taken_member_names": frozenset({1})}, TypeError),
        ({"signed_votes": -1}, ValueError),
        ({"unsigned_votes": True}, ValueError),
        ({"max_members": 0}, ValueError),
    ],
)
def test_option_validation(kwargs, error):
    with pytest.raises(error):
        ForgeOptions(**kwargs)


# --------------------------------------------------------------------- plan


def test_sequential_plan_from_a_switch():
    plan = plan_enum(SWITCH, OPTIONS)
    assert (plan.name, plan.prefix, plan.width, plan.signed, plan.kind) == (
        "sub_401000_arg1_t",
        "SUB_401000_ARG1",
        4,
        False,
        SEQUENTIAL,
    )
    assert [(m.name, m.value) for m in plan.members] == [
        ("SUB_401000_ARG1_0x0", 0),
        ("SUB_401000_ARG1_0x1", 1),
        ("SUB_401000_ARG1_0x2", 2),
        ("SUB_401000_ARG1_0x5", 5),
    ]
    assert plan.members[0].kinds == ((KIND_CASE, 1), (KIND_ASSIGN, 1))
    assert plan.observation_count == 6
    assert plan.kind_counts == ((KIND_CASE, 4), (KIND_EQUAL, 1), (KIND_ASSIGN, 1))
    assert plan.classification == plan.detected


def test_flags_plan():
    plan = plan_enum(FLAG_USES, ForgeOptions(var_name="flags", var_width=4))
    assert plan.kind == FLAGS and plan.prefix == "FLAGS" and plan.name == "flags_t" and not plan.signed
    assert [m.name for m in plan.members] == ["FLAGS_NONE", "FLAGS_FLAG_0", "FLAGS_FLAG_2", "FLAGS_FLAG_4", "FLAGS_FLAG_5", "FLAGS_MASK_0x30"]


def test_flag_combinations_are_not_members():
    observations = obs((1, KIND_BIT_TEST), (4, KIND_BIT_TEST), (5, KIND_ASSIGN), (5, KIND_EQUAL), (0x30, KIND_BIT_TEST))
    plan = plan_enum(observations, ForgeOptions(var_name="mode"))
    assert plan.kind == FLAGS and [m.name for m in plan.members] == ["MODE_FLAG_0", "MODE_FLAG_2", "MODE_MASK_0x30"]
    assert plan.combinations == ((5, ("MODE_FLAG_0", "MODE_FLAG_2")),) and plan.value_count == 4
    proposal = propose(observations, ForgeOptions(var_name="mode"))
    assert proposal.notes() == ("combinations of flags are not added as members: 0x5 = MODE_FLAG_0 | MODE_FLAG_2",)
    assert proposal.summary()[0] == "Evidence: 5 observations of 4 values (1 comparison, 3 bit tests, 1 assignment)."


def test_combinations_used_as_masks_stay_members():
    plan = plan_enum(obs((1, KIND_BIT_TEST), (4, KIND_BIT_TEST), (5, KIND_BIT_SET)), ForgeOptions(var_name="mode"))
    assert [m.name for m in plan.members] == ["MODE_FLAG_0", "MODE_FLAG_2", "MODE_MASK_0x5"] and plan.combinations == ()
    sequential = plan_enum(obs((1, KIND_CASE), (2, KIND_CASE), (3, KIND_CASE)), ForgeOptions(var_name="v"))
    assert sequential.combinations == () and len(sequential.members) == 3


def test_combination_notes_use_the_merged_names():
    existing = ExistingEnum("mode_t", 4, False, (("MODE_READ", 1), ("MODE_WRITE", 4)))
    observations = obs((1, KIND_BIT_TEST), (4, KIND_BIT_TEST), (5, KIND_EQUAL))
    proposal = propose(observations, ForgeOptions(var_name="mode", enum_name="mode_t"), enums={"mode_t": existing})
    assert "combinations of flags are not added as members: 0x5 = MODE_READ | MODE_WRITE" in proposal.notes()
    narrow = ExistingEnum("small_t", 1, False, (("ONE", 1),))
    wide = obs((1, KIND_BIT_TEST), (0x100, KIND_BIT_TEST), (0x101, KIND_EQUAL), size=2)
    fallback = propose(wide, ForgeOptions(var_name="w", enum_name="small_t"), enums={"small_t": narrow})
    assert "combinations of flags are not added as members: 0x101 = W_FLAG_0 | W_FLAG_8" in fallback.notes()


def test_signed_plan_orders_negative_values_first():
    plan = plan_enum(obs((1, KIND_EQUAL), (-1, KIND_EQUAL), (-2, KIND_ASSIGN)), ForgeOptions(var_name="status"))
    assert plan.signed and [m.value for m in plan.members] == [-2, -1, 1]
    assert plan.members[0].name == "STATUS_NEG_0x2"


def test_assignment_filter_and_empty_input():
    with pytest.raises(PlanError, match="only assigned constants"):
        plan_enum(obs((1, KIND_ASSIGN)), ForgeOptions(include_assignments=False))
    with pytest.raises(PlanError, match="no constant"):
        plan_enum([], OPTIONS)
    plan = plan_enum(SWITCH, ForgeOptions(var_name="x", include_assignments=False))
    assert plan.observation_count == 5


def test_values_that_do_not_fit_the_width():
    plan = plan_enum(obs((1, KIND_EQUAL), (0x1FF, KIND_EQUAL)), ForgeOptions(var_name="b", var_width=1))
    assert [m.value for m in plan.members] == [1] and [o.value for o in plan.dropped] == [0x1FF]
    with pytest.raises(PlanError, match="fits in 1 bytes"):
        plan_enum(obs((0x1FF, KIND_EQUAL)), ForgeOptions(var_width=1))


def test_too_many_values():
    observations = [Observation(n, KIND_EQUAL, 4) for n in range(10)]
    with pytest.raises(PlanError, match="10 distinct values"):
        plan_enum(observations, ForgeOptions(max_members=5))


def test_odd_variable_widths_are_refused():
    with pytest.raises(PlanError, match="16 bytes wide"):
        plan_enum(SWITCH, ForgeOptions(var_width=16))


def test_kind_override():
    forced = plan_enum(SWITCH, ForgeOptions(var_name="x", kind=FLAGS))
    assert forced.kind == FLAGS and forced.detected.kind == SEQUENTIAL
    assert forced.classification.reasons == ("chosen instead of the detected sequential values",)
    assert [m.name for m in forced.members][:2] == ["X_NONE", "X_FLAG_0"]
    same = plan_enum(SWITCH, ForgeOptions(var_name="x", kind=SEQUENTIAL))
    assert same.classification == same.detected


def test_user_names_and_taken_names():
    plan = plan_enum(
        SWITCH,
        ForgeOptions(
            var_name="arg1",
            function_name="f",
            prefix="MSG_",
            enum_name=" message kind ",
            taken_member_names=frozenset({"MSG_0x1"}),
            taken_type_names=frozenset({"message_kind"}),
        ),
    )
    assert plan.name == "message_kind" and plan.prefix == "MSG"
    assert [m.name for m in plan.members] == ["MSG_0x0", "MSG_0x1_2", "MSG_0x2", "MSG_0x5"]
    derived = plan_enum(SWITCH, ForgeOptions(var_name="state", taken_type_names=frozenset({"state_t"})))
    assert derived.name == "state_2_t"


def test_plan_input_checks():
    with pytest.raises(TypeError):
        plan_enum(SWITCH, {"var_name": "x"})
    with pytest.raises(TypeError):
        plan_enum([(1, KIND_EQUAL)], OPTIONS)


# ----------------------------------------------------------------- proposal


def test_new_enumeration_proposal():
    proposal = propose(SWITCH, OPTIONS)
    assert isinstance(proposal, Proposal) and proposal.merge is None
    assert proposal.name == "sub_401000_arg1_t" and proposal.width == 4 and not proposal.signed
    assert proposal.members == proposal.additions == proposal.plan.members
    text = proposal.c_text("hdr")
    assert text.startswith("/* hdr */\nenum sub_401000_arg1_t : uint32_t\n{\n")
    assert "SUB_401000_ARG1_0x2 = 0x2, /* switch case, comparison */" in text
    assert proposal.notes() == ()
    assert proposal.summary() == (
        "Evidence: 6 observations of 4 values (4 switch cases, 1 comparison, 1 assignment).",
        "Kind: sequential (the values are 4 switch cases).",
        "Layout: 4 bytes, unsigned (the variable is 4 bytes wide; no negative values are observed).",
    )
    decision = proposal.decision(retype=False)
    assert decision.mode == MODE_CREATE and not decision.retype and decision.members == decision.additions
    assert decision.members[0] == ("SUB_401000_ARG1_0x0", 0)


def test_merge_proposal():
    existing = ExistingEnum("state_t", 4, False, (("IDLE", 0), ("SUB_401000_ARG1_0x2", 9)))
    proposal = propose(
        SWITCH,
        ForgeOptions(var_name="arg1", function_name="sub_401000", var_width=2, enum_name="state_t",
                     taken_member_names=frozenset({"IDLE", "SUB_401000_ARG1_0x2", "OTHER"})),
        enums={"state_t": existing},
    )
    assert proposal.merge is not None and proposal.name == "state_t" and proposal.width == 4
    assert [m.name for m in proposal.members] == ["IDLE", "SUB_401000_ARG1_0x2", "SUB_401000_ARG1_0x1", "SUB_401000_ARG1_0x2_2", "SUB_401000_ARG1_0x5"]
    assert proposal.additions == proposal.merge.additions
    text = proposal.c_text()
    assert "IDLE = 0x0, " in text and "/* new: switch case */" in text and "/* new: switch case, comparison */" in text
    notes = proposal.notes()
    assert notes[0] == "state_t already exists with 2 members: 3 new members are appended and no existing member is renamed"
    assert notes[1] == "values that already have members keep their names: IDLE"
    assert notes[2] == "renamed because the name is taken: SUB_401000_ARG1_0x2 -> SUB_401000_ARG1_0x2_2"
    assert notes[3] == "state_t is 4 bytes wide and the variable 2"
    decision = proposal.decision()
    assert decision.mode == MODE_APPEND and len(decision.additions) == 3 and len(decision.members) == 5


def test_merge_notes_for_skipped_and_dropped_values():
    existing = ExistingEnum("tiny", 1, False, (("ONE", 1),))
    observations = obs((1, KIND_EQUAL), (0x1FF, KIND_EQUAL), (0x2FF, KIND_EQUAL), size=2)
    proposal = propose(observations, ForgeOptions(var_name="v", enum_name="tiny"), enums={"tiny": existing})
    notes = proposal.notes()
    assert notes[0].startswith("tiny already exists with 1 member: 0 new members are appended")
    assert "left out because they do not fit in 1 bytes: 0x1ff, 0x2ff" in notes
    dropped = propose(obs((1, KIND_EQUAL), (0x1FF, KIND_EQUAL)), ForgeOptions(var_name="v", var_width=1))
    assert dropped.notes() == ("left out because they do not fit in 1 bytes: 0x1ff",)
    assert dropped.summary()[-1] == "Note: left out because they do not fit in 1 bytes: 0x1ff."


def test_merge_note_with_one_addition_and_long_lists():
    existing = ExistingEnum("e", 4, False, tuple((f"K{n}", n) for n in range(12)))
    values = [(n, KIND_EQUAL) for n in range(13)]
    proposal = propose(obs(*values), ForgeOptions(var_name="v", enum_name="e"), enums={"e": existing})
    notes = proposal.notes()
    assert "1 new member is appended" in notes[0]
    assert notes[1].endswith("K7 and 4 more")


def test_merge_note_with_renames_but_nothing_kept():
    existing = ExistingEnum("e", 4, False, (("V_0x1", 7),))
    proposal = propose(obs((1, KIND_EQUAL)), ForgeOptions(var_name="v", enum_name="e"), enums={"e": existing})
    assert proposal.notes() == (
        "e already exists with 1 member: 1 new member is appended and no existing member is renamed",
        "renamed because the name is taken: V_0x1 -> V_0x1_2",
    )


def test_proposals_refuse_other_types():
    with pytest.raises(PlanError, match="not an enumeration"):
        propose(SWITCH, ForgeOptions(var_name="x", enum_name="HANDLE"), other_types=frozenset({"HANDLE"}))


# ---------------------------------------------------------------- decisions


def test_decision_validation():
    with pytest.raises(ValueError):
        Decision("merge", "e", 4, False, ())
    with pytest.raises(ValueError):
        Decision(MODE_CREATE, "bad name", 4, False, ())
    with pytest.raises(ValueError):
        Decision(MODE_CREATE, "e", 3, False, ())
    with pytest.raises(TypeError):
        Decision(MODE_CREATE, "e", 4, 0, ())
    with pytest.raises(TypeError):
        Decision(MODE_CREATE, "e", 4, False, (), retype="yes")


def test_decision_from_edited_text():
    text = "enum renamed_t : int8_t { READY = 1, LATE, FAILED = 0xff };"
    decision = decision_from_text(text, fallback_name="x_t", width=4, signed=False, var_width=4)
    assert decision.mode == MODE_CREATE and decision.name == "renamed_t" and decision.width == 1 and decision.signed
    assert decision.members == (("READY", 1), ("LATE", 2), ("FAILED", -1))
    assert decision.notes == ("renamed_t is 1 bytes wide and the variable 4",)


def test_decision_from_text_replaces_an_existing_enumeration():
    existing = {"state_t": ExistingEnum("state_t", 4, False, (("A", 0),))}
    decision = decision_from_text("enum state_t { A, B = -1 };", fallback_name="x", width=4, signed=False, enums=existing)
    assert decision.mode == MODE_REPLACE and decision.members == (("A", 0), ("B", 0xFFFFFFFF))
    assert decision.notes == ("state_t already exists; it is replaced by the edited text",)


def test_decision_from_anonymous_text_uses_the_fallback_name():
    decision = decision_from_text("enum { A = 3 };", fallback_name="kept_t", width=2, signed=True, retype=False)
    assert (decision.name, decision.width, decision.signed, decision.retype) == ("kept_t", 2, True, False)
    with pytest.raises(ParseError, match="not a valid enumeration name"):
        decision_from_text("enum { A };", fallback_name="bad name", width=4, signed=False)
    with pytest.raises(PlanError, match="not an enumeration"):
        decision_from_text("enum HANDLE { A };", fallback_name="x", width=4, signed=False, other_types=frozenset({"HANDLE"}))
    with pytest.raises(ParseError):
        decision_from_text("enum e { A = 0x100 };", fallback_name="x", width=1, signed=False)


def test_summarize_ignored():
    ignored = [Ignored(0xFF, "truncation"), Ignored(0xFF, "truncation"), Ignored(0, "zero"), Ignored(1, "a")]
    assert summarize_ignored(ignored) == ("truncation (x2)", "a", "zero")
    assert summarize_ignored(ignored, limit=1) == ("truncation (x2)",)
    assert summarize_ignored([]) == ()


def test_auto_kind_constant():
    assert AUTO == "auto"


# ------------------------------------------------------- realistic evidence


FLAG_SET = (1, 2, 4, 8, 0x10)


@pytest.mark.parametrize(
    "kinds",
    [
        (KIND_BIT_TEST,) * 5,  # if (flags & 4) ...
        (KIND_BIT_SET, KIND_BIT_SET, KIND_BIT_CLEAR, KIND_BIT_TEST, KIND_BIT_TEST),  # flags |= 1; flags &= ~4
        (KIND_EQUAL,) * 5,  # if (flags == 0x10) ...: distinct single bits, sparse
        (KIND_EQUAL, KIND_ASSIGN, KIND_EQUAL, KIND_BIT_TEST, KIND_EQUAL),
    ],
)
def test_a_flag_set_from_1_to_0x10_is_bit_flags(kinds):
    observations = obs(*zip(FLAG_SET, kinds))
    plan = plan_enum(observations, ForgeOptions(var_name="flags", var_width=4, var_signed=True))
    assert plan.kind == FLAGS and plan.detected.kind == FLAGS
    assert not plan.signed and plan.width == 4  # bit flags are unsigned whatever the variable is
    assert [(m.name, m.value) for m in plan.members] == [(f"FLAGS_FLAG_{bit}", 1 << bit) for bit in range(5)]
    spec = parse_c_enum(propose(observations, ForgeOptions(var_name="flags", var_width=4)).c_text())
    assert spec.members == tuple((f"FLAGS_FLAG_{bit}", 1 << bit) for bit in range(5)) and spec.width == 4


def test_a_switch_over_single_bits_stays_sequential():
    # A switch picks one value: switch (size) { case 1: case 2: case 4: case 8: case 0x10: } is a
    # size, not a flag word. The preview can still make it bit flags.
    plan = plan_enum(obs(*((value, KIND_CASE) for value in FLAG_SET)), ForgeOptions(var_name="size", var_width=4))
    assert plan.kind == SEQUENTIAL and [m.name for m in plan.members][-1] == "SIZE_0x10"
    forced = plan_enum(obs(*((value, KIND_CASE) for value in FLAG_SET)), ForgeOptions(var_name="size", kind=FLAGS))
    assert forced.kind == FLAGS and [m.name for m in forced.members][-1] == "SIZE_FLAG_4"


@pytest.mark.parametrize("var_signed, signed", [(None, False), (False, False), (True, True)])
def test_a_dense_switch_from_0_to_7_is_sequential(var_signed, signed):
    observations = obs(*((value, KIND_CASE) for value in range(8)), (3, KIND_EQUAL), (0, KIND_ASSIGN))
    plan = plan_enum(observations, ForgeOptions(var_name="state", var_width=4, var_signed=var_signed))
    assert plan.kind == SEQUENTIAL and plan.classification.reason == "the values are 8 switch cases"
    assert plan.signed is signed and plan.width == 4
    assert [(m.name, m.value) for m in plan.members] == [(f"STATE_0x{value:X}", value) for value in range(8)]
    assert plan.members[3].kinds == ((KIND_CASE, 1), (KIND_EQUAL, 1))


HR_CASES = (0x80004005, 0x80070001, 0x80070002, 0x80070003, 0x8007000E, 0x80070057, 0x80070070, 0x8007007A)


def test_hresults_in_a_signed_variable_keep_recognisable_names():
    """``HrToNtStatus(int32_t arg1)`` from wil, as Binary Ninja decompiles it (with its mangled name)."""
    observations = obs(
        *((value, KIND_CASE) for value in HR_CASES),
        (0x8007050C, KIND_EQUAL),
        (0, KIND_EQUAL),
        (0x10000000, KIND_BIT_TEST),  # test_bit(arg1, 0x1c)
        (0x10000000, KIND_BIT_CLEAR),  # arg1 & 0xefffffff
        (0xC0070000, KIND_BIT_SET),  # arg1 | 0xc0070000
    )
    options = ForgeOptions(var_name="arg1", function_name="?HrToNtStatus@details@wil@@YAJJ@Z", var_width=4, var_signed=True)
    plan = plan_enum(observations, options)
    assert plan.kind == SEQUENTIAL and plan.signed and plan.name == "hr_to_nt_status_arg1_t"
    names = {m.value: m.name for m in plan.members}
    assert names[-0x7FFFBFFB] == "HR_TO_NT_STATUS_ARG1_0x80004005"  # E_FAIL, as HLIL prints it
    assert names[-0x3FF90000] == "HR_TO_NT_STATUS_ARG1_0xC0070000"
    assert names[0x10000000] == "HR_TO_NT_STATUS_ARG1_0x10000000" and names[0] == "HR_TO_NT_STATUS_ARG1_0x0"
    text = propose(observations, options).c_text()
    assert "HR_TO_NT_STATUS_ARG1_0x80004005 = -0x7fffbffb," in text
    assert parse_c_enum(text).members == tuple((m.name, m.value) for m in plan.members)


def test_small_negative_names_are_unchanged_in_signed_enumerations():
    plan = plan_enum(obs((-1, KIND_EQUAL), (-22, KIND_EQUAL), (0, KIND_EQUAL)), ForgeOptions(var_name="rc", var_width=4))
    assert [m.name for m in plan.members] == ["RC_NEG_0x16", "RC_NEG_0x1", "RC_0x0"]


@pytest.mark.parametrize("extra", [(), (0x90,)])
def test_a_uint8_opcode_switch_stays_unsigned(extra):
    values = (0x01, 0x02, 0x10, 0xC3, 0xE8, 0xFF) + extra
    plan = plan_enum(obs(*((value, KIND_CASE) for value in values), size=1), ForgeOptions(var_name="op", var_width=1, var_signed=False))
    assert not plan.signed and plan.layout.sign_reason == "keeps the variable's unsigned type"
    assert [m.name for m in plan.members] == [f"OP_0x{value:X}" for value in sorted(values)]


def test_width_follows_the_variable_then_the_operands():
    observations = obs((1, KIND_EQUAL), (0x1FF, KIND_EQUAL), size=2)
    assert plan_enum(observations, ForgeOptions(var_name="v", var_width=2)).width == 2
    assert plan_enum(observations, ForgeOptions(var_name="v")).width == 2  # the operand size
    wide = plan_enum(obs((1, KIND_EQUAL), (1 << 40, KIND_EQUAL), size=0), ForgeOptions(var_name="v"))
    assert wide.width == 8 and wide.layout.width_reason == "no operand size is known and a value needs 8 bytes"
    narrow = plan_enum(observations, ForgeOptions(var_name="v", var_width=1))
    assert [m.value for m in narrow.members] == [1] and [o.value for o in narrow.dropped] == [0x1FF]


# ------------------------------------------------- qualified existing names


COLOR = ExistingEnum("Foo::Color", 4, False, (("RED", 0), ("GREEN", 1)))


def test_a_qualified_enumeration_named_exactly_is_merged_into():
    """The enumeration a variable already has may be namespaced (C++ types from a PDB)."""
    options = ForgeOptions(var_name="color", var_width=4, enum_name="Foo::Color")
    proposal = propose(obs((0, KIND_CASE), (1, KIND_CASE), (2, KIND_CASE)), options, enums={"Foo::Color": COLOR})
    assert proposal.merge is not None and proposal.name == "Foo::Color"
    assert [(m.name, m.value, m.existing) for m in proposal.members] == [
        ("RED", 0, True), ("GREEN", 1, True), ("COLOR_0x2", 2, False)
    ]
    text = proposal.c_text()
    assert text.startswith("enum Foo::Color : uint32_t\n")
    assert parse_c_enum(text).name == "Foo::Color"
    decision = proposal.decision()
    assert decision.mode == MODE_APPEND and decision.name == "Foo::Color" and decision.additions == (("COLOR_0x2", 2),)
    edited = decision_from_text(text.replace("COLOR_0x2", "BLUE"), fallback_name="x", width=4, signed=False, enums={"Foo::Color": COLOR})
    assert edited.mode == MODE_REPLACE and edited.name == "Foo::Color" and edited.members[-1] == ("BLUE", 2)


def test_a_new_enumeration_needs_a_plain_name():
    plan = propose(obs((0, KIND_CASE)), ForgeOptions(var_name="v", enum_name="Foo::Other"), enums={"Foo::Color": COLOR})
    assert plan.merge is None and plan.name == "Foo__Other"
    with pytest.raises(ParseError, match="a new enumeration needs a C identifier"):
        decision_from_text("enum Foo::Other { A };", fallback_name="x", width=4, signed=False, enums={"Foo::Color": COLOR})


def test_a_merge_with_nothing_that_fits_is_refused():
    tiny = ExistingEnum("tiny_t", 1, False, ())
    wide = obs((0x100, KIND_CASE), (0x200, KIND_CASE), size=2)
    with pytest.raises(PlanError, match="none of the observed values fits in 1 byte, the width of tiny_t"):
        propose(wide, ForgeOptions(var_name="v", enum_name="tiny_t"), enums={"tiny_t": tiny})
    filled = ExistingEnum("short_t", 2, False, (("A", 1),))
    with pytest.raises(PlanError, match="fits in 2 bytes, the width of short_t"):
        propose(obs((0x10000, KIND_CASE), size=4), ForgeOptions(var_name="v", enum_name="short_t"), enums={"short_t": filled})
    # One value that fits (here an existing one) is enough to merge.
    kept = propose(obs((1, KIND_CASE), (0x10000, KIND_CASE), size=4), ForgeOptions(var_name="v", enum_name="short_t"), enums={"short_t": filled})
    assert kept.merge.kept == (("A", "V_0x1"),) and kept.merge.additions == ()


def test_malformed_existing_enumerations_are_type_errors():
    with pytest.raises(TypeError, match="ExistingEnum"):
        propose(obs((0, KIND_CASE)), ForgeOptions(var_name="v", enum_name="e_t"), enums={"e_t": ("junk",)})


def test_decision_names_and_fields():
    assert Decision(MODE_APPEND, "Foo::Color", 4, False, (("RED", 0),)).name == "Foo::Color"
    assert Decision(MODE_REPLACE, "ns::e<int>", 4, False, ()).mode == MODE_REPLACE
    for mode, name in ((MODE_CREATE, "Foo::Color"), (MODE_APPEND, "two\nlines"), (MODE_REPLACE, "")):
        with pytest.raises(ValueError, match="not a valid enumeration name"):
            Decision(mode, name, 4, False, ())
    with pytest.raises(ValueError, match="width"):
        Decision(MODE_CREATE, "e", True, False, ())
    for members in ([("A", 1)], (("A", 1 << 64),), (("", 1),), (("A",),)):
        with pytest.raises(ValueError, match="members"):
            Decision(MODE_CREATE, "e", 4, False, members)
    with pytest.raises(ValueError, match="additions"):
        Decision(MODE_CREATE, "e", 4, False, (), (("A", True),))


def test_summarize_ignored_checks_its_input():
    with pytest.raises(TypeError):
        summarize_ignored([object()])
    with pytest.raises(ValueError):
        summarize_ignored([], limit=-1)


def test_decision_from_text_rejects_odd_defaults():
    with pytest.raises(ParseError, match="default width"):
        decision_from_text("enum a { A };", fallback_name="x", width=True, signed=False)
    with pytest.raises(ParseError, match="default signedness"):
        decision_from_text("enum a { A };", fallback_name="x", width=4, signed=1)


# ------------------------------------------------- truncation and unfit members


def test_a_truncated_reading_prints_lower_bounds():
    full = propose(SWITCH, OPTIONS)
    assert not full.truncated
    assert full.summary()[0] == "Evidence: 6 observations of 4 values (4 switch cases, 1 comparison, 1 assignment)."
    partial = propose(SWITCH, OPTIONS, truncated=True)
    assert partial.truncated
    assert partial.summary()[0] == (
        "Evidence: at least 6 observations of at least 4 values (4 switch cases, 1 comparison, 1 assignment)."
    )
    existing = ExistingEnum("sub_401000_arg1_t", 4, False, (("IDLE", 0),))
    merged = propose(SWITCH, OPTIONS, enums={existing.name: existing}, truncated=True)
    assert merged.merge is not None and merged.truncated and merged.summary()[0].startswith("Evidence: at least 6 ")
    with pytest.raises(TypeError):
        propose(SWITCH, OPTIONS, truncated=1)


def test_summarize_ignored_marks_lower_bounds_when_the_list_was_cut():
    ignored = [Ignored(1, "truncation"), Ignored(2, "truncation"), Ignored(3, "a")]
    assert summarize_ignored(ignored, truncated=True) == ("truncation (at least x2)", "a (at least x1)")
    assert summarize_ignored(ignored) == ("truncation (x2)", "a")


def test_existing_members_that_do_not_fit_keep_their_values_and_block_nothing():
    # 0xFF then an implicit 0x100 in a one-byte enumeration: 0x100 was masked to 0 and hid a real 0
    existing = ExistingEnum("small_t", 1, False, (("MAX", 0xFF), ("PAST", None)))
    observations = obs((0, KIND_CASE), (1, KIND_CASE), size=1)
    proposal = propose(observations, ForgeOptions(var_name="v", enum_name="small_t"), enums={"small_t": existing})
    decision = proposal.decision()
    assert decision.members[:2] == (("MAX", 0xFF), ("PAST", 0x100))
    assert [value for _, value in decision.additions] == [0, 1]
    assert proposal.merge.kept == () and [m.name for m in proposal.merge.unfit] == ["PAST"]
    assert (
        "existing members whose values do not fit in 1 bytes are kept unchanged and matched with no observed value: "
        "PAST = 0x100"
    ) in proposal.notes()
    assert "PAST = 0x100," in proposal.c_text()


def test_an_unfit_existing_member_names_no_bit_of_a_combination():
    # 0x101 in one byte would mask to bit 0; the combination must use the member that really is bit 0
    existing = ExistingEnum("bits_t", 1, False, (("WIDE", 0x101),))
    observations = obs((1, KIND_BIT_TEST), (2, KIND_BIT_TEST), (3, KIND_EQUAL), size=1)
    proposal = propose(observations, ForgeOptions(var_name="b", enum_name="bits_t"), enums={"bits_t": existing})
    texts = [note for note in proposal.notes() if note.startswith("combinations of flags")]
    assert texts and "WIDE" not in texts[0] and "0x3 = B_FLAG_0 | B_FLAG_1" in texts[0]
