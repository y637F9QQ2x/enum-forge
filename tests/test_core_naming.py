from __future__ import annotations

import os
import random
import re
import time

import pytest

from enum_forge.core import naming
from enum_forge.core.classify import FLAGS, SEQUENTIAL
from enum_forge.core.errors import PlanError
from enum_forge.core.naming import (
    C_KEYWORDS,
    MAX_PREFIX,
    NEG_NAME_LIMIT,
    assign_member_names,
    derive_base,
    derive_enum_name,
    derive_prefix,
    function_stem,
    is_auto_name,
    is_identifier,
    member_suffix,
    normalize_prefix,
    sanitize_identifier,
    to_lower_snake,
    to_upper_snake,
    unique_name,
    unique_type_name,
)


def test_is_identifier():
    assert is_identifier("STATE_0x10") and is_identifier("_x") and is_identifier("a" * 255)
    assert not is_identifier("a" * 256) and not is_identifier("1abc") and not is_identifier("a-b")
    assert not is_identifier("int") and not is_identifier("") and not is_identifier(None)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("msg type", "msg_type"),
        ("std::vector<int>", "std__vector_int"),
        ("__flags__", "flags"),
        ("9lives", "E_9lives"),
        ("int", "int_"),
        ("", "value"),
        ("___", "value"),
        (None, "value"),
        ("a" * 300, "a" * 255),
    ],
)
def test_sanitize_identifier(text, expected):
    assert sanitize_identifier(text) == expected


def test_sanitize_identifier_fallback_and_cut():
    assert sanitize_identifier("", "ENUM") == "ENUM"
    assert sanitize_identifier("a" * 254 + "_b") == "a" * 254  # the cut never leaves a trailing underscore


@pytest.mark.parametrize(
    "text, upper",
    [
        ("msgType", "MSG_TYPE"),
        ("HTTPServer", "HTTP_SERVER"),
        ("parseHTTP2Packet", "PARSE_HTTP2_PACKET"),
        ("var_18", "VAR_18"),
        ("cond:0", "COND_0"),
        ("--x--", "X"),
    ],
)
def test_snake_cases(text, upper):
    assert to_upper_snake(text) == upper
    assert to_lower_snake(text) == upper.lower()


@pytest.mark.parametrize(
    "name",
    [
        "arg1", "arg12", "arg_8", "arg_10", "arg_c", "arg_8_1", "var_18", "var_1c_1", "__saved_rbx", "__return_addr", "cond:0", "cond:0_1", "i", "j_2",
        "result", "result_1", "rax", "eax_1", "al", "rsi", "dil", "rip", "r8d", "r15", "x8", "w0_3", "x30", "lr",
        "sp", "r0", "v0", "a3", "t9", "$s0", "s11", "ra",
    ],
)
def test_automatic_names(name):
    assert is_auto_name(name)


@pytest.mark.parametrize(
    "name", ["state", "msgType", "opcode", "flags", "x", "mode_1x", "varName", "argc", "arg_count", "arg_8x", "arg_", "args_8"]
)
def test_names_the_user_chose(name):
    assert not is_auto_name(name)


def test_register_names_and_empty_names_count_as_automatic():
    assert is_auto_name("ebp_7", frozenset({"ebp"})) and is_auto_name("xmm0", frozenset({"xmm0"}))
    assert not is_auto_name("xmm0") and not is_auto_name("ebp7", frozenset({"ebp"}))
    assert is_auto_name("") and is_auto_name(None)


def test_derive_base():
    assert derive_base("msgType", "parse_packet") == "msgType"
    assert derive_base("arg2", "parse_packet") == "parse_packet_arg2"
    assert derive_base("rax_1", "sub_401000") == "sub_401000_rax_1"
    assert derive_base("arg_8", "parse_packet") == "parse_packet_arg_8"  # a positive stack offset is automatic
    assert derive_base("opcode", "sub_401000", auto_named=True) == "sub_401000_opcode"
    assert derive_base("arg1", "", auto_named=None) == "arg1"
    assert derive_base("", "dispatch") == "dispatch"
    assert derive_base("", "") == "value"
    assert derive_base(None, None) == "value"
    assert derive_base("::", "f", auto_named=True) == "f"
    long = derive_base("arg1", "SomeNamespace::VeryLongClassName::AndAnEvenLongerMethodName")
    assert long.endswith("_arg1") and len(long) <= MAX_PREFIX


def test_derived_prefix_and_enum_name():
    assert derive_prefix("msgType") == "MSG_TYPE"
    assert derive_prefix("parse_packet_arg2") == "PARSE_PACKET_ARG2"
    assert derive_prefix(derive_base("arg_8", "parse_packet")) == "PARSE_PACKET_ARG_8"
    assert derive_enum_name(derive_base("arg_10", "parse_packet")) == "parse_packet_arg_10_t"
    assert derive_prefix(derive_base("var_1c", "parse_packet")) == "PARSE_PACKET_VAR_1C"
    assert derive_prefix("::") == "ENUM"
    assert len(derive_prefix("x" * 200)) == MAX_PREFIX
    assert derive_enum_name("msgType") == "msg_type_t"
    assert derive_enum_name("::") == "forged_t"


def test_normalize_prefix():
    assert normalize_prefix(" MSG_ ") == "MSG"
    assert normalize_prefix("my prefix") == "my_prefix"
    assert normalize_prefix("___") == ""
    assert normalize_prefix("") == "" and normalize_prefix(None) == ""
    assert normalize_prefix("int") == "int_"
    assert len(normalize_prefix("P" * 100)) == MAX_PREFIX


@pytest.mark.parametrize(
    "pattern, kind, width, signed, suffix",
    [
        (0x10, SEQUENTIAL, 4, False, "0x10"),
        (0x1F, SEQUENTIAL, 4, False, "0x1F"),
        (0xFFFFFFFF, SEQUENTIAL, 4, True, "NEG_0x1"),
        (0xFFFFFFFF, SEQUENTIAL, 4, False, "0xFFFFFFFF"),
        (0, FLAGS, 4, False, "NONE"),
        (0x10, FLAGS, 4, False, "FLAG_4"),
        (1 << 63, FLAGS, 8, False, "FLAG_63"),
        (0x30, FLAGS, 4, False, "MASK_0x30"),
    ],
)
def test_member_suffix(pattern, kind, width, signed, suffix):
    assert member_suffix(pattern, kind=kind, width=width, signed=signed) == suffix


def test_unique_name():
    assert unique_name("A", set()) == "A"
    assert unique_name("A", {"A"}) == "A_2"
    assert unique_name("A", {"A", "A_2"}, frozenset({"A_3"})) == "A_4"


def test_unique_name_gives_up(monkeypatch):
    monkeypatch.setattr(naming, "_MAX_SUFFIX", 4)
    with pytest.raises(PlanError):
        unique_name("A", {"A", "A_2", "A_3"})
    with pytest.raises(PlanError):
        unique_type_name("t_t", frozenset({"t_t", "t_2_t", "t_3_t"}))


def test_assign_member_names_avoids_taken_and_reserved_names():
    names = assign_member_names(
        [0, 1, 2],
        kind=SEQUENTIAL,
        prefix="S",
        width=4,
        signed=False,
        taken=frozenset({"S_0x1"}),
        reserved=["S_0x2"],
    )
    assert names == ("S_0x0", "S_0x1_2", "S_0x2_2")
    flags = assign_member_names([0, 1, 6], kind=FLAGS, prefix="F", width=1, signed=False)
    assert flags == ("F_NONE", "F_FLAG_0", "F_MASK_0x6")


def test_unique_type_name():
    assert unique_type_name("state_t", frozenset()) == "state_t"
    assert unique_type_name("state_t", frozenset({"state_t"})) == "state_2_t"
    assert unique_type_name("STATE", frozenset({"STATE", "STATE_2"})) == "STATE_3"
    assert unique_type_name("_t", frozenset({"_t"})) == "_t_2"


def test_keywords_cover_c():
    assert {"int", "enum", "struct", "unsigned", "while", "_Bool"} <= C_KEYWORDS


# ------------------------------------------------- signed names far from zero


@pytest.mark.parametrize(
    "pattern, width, suffix",
    [
        (0x80004005, 4, "0x80004005"),  # E_FAIL read as an int32_t: named the way HLIL prints it
        (0xC0000005, 4, "0xC0000005"),
        (0x80000000, 4, "0x80000000"),
        (0xFFFF0000, 4, "NEG_0x10000"),  # -0x10000 is still close to zero
        (0xFFFEFFFF, 4, "0xFFFEFFFF"),  # -0x10001 is not
        (0xFFFFFFFE, 4, "NEG_0x2"),
        (0x80, 1, "NEG_0x80"),  # every negative byte or short is close to zero
        (0x8000, 2, "NEG_0x8000"),
        (0xFFFFFFFFFFFFFFFF, 8, "NEG_0x1"),
        (0x8000000000000000, 8, "0x8000000000000000"),
        (0x7FFFFFFF, 4, "0x7FFFFFFF"),
    ],
)
def test_signed_member_names(pattern, width, suffix):
    assert member_suffix(pattern, kind=SEQUENTIAL, width=width, signed=True) == suffix
    assert NEG_NAME_LIMIT == 0x10000


def test_member_suffix_masks_the_pattern_to_the_width():
    assert member_suffix(-1, kind=SEQUENTIAL, width=4, signed=False) == "0xFFFFFFFF"
    assert member_suffix(-1, kind=SEQUENTIAL, width=4, signed=True) == "NEG_0x1"
    assert member_suffix(-4, kind=FLAGS, width=1, signed=False) == "MASK_0xFC"  # never "MASK_0x-4"
    assert member_suffix(1 << 8, kind=FLAGS, width=1, signed=False) == "NONE"
    with pytest.raises(ValueError):
        member_suffix(1, kind=FLAGS, width=3, signed=False)


# -------------------------------------------------------------- function names


@pytest.mark.parametrize(
    "name, stem",
    [
        ("parse_packet", "parse_packet"),
        ("sub_401000", "sub_401000"),
        ("wil::details::HrToNtStatus", "HrToNtStatus"),
        ("long wil::details::HrToNtStatus(long)", "HrToNtStatus"),
        ("std::vector<int, std::allocator<int>>::push_back", "push_back"),
        ("Foo<A::B>::bar", "bar"),
        ("`anonymous namespace'::helper", "helper"),
        ("?HrToNtStatus@details@wil@@YAJJ@Z", "HrToNtStatus"),
        ("??0Widget@@QEAA@XZ", "Widget"),  # constructor
        ("??_GWidget@@UEAAPEAXI@Z", "Widget"),  # scalar deleting destructor
        ("??$convert@H@@YAHH@Z", "$convert"),  # template function: the words are still 'convert'
        ("_ZN3wil7details12HrToNtStatusEl", "HrToNtStatus"),
        ("_ZNK6Widget4drawEv", "draw"),
        ("_Z6decodei", "decode"),
        ("_ZN12_GLOBAL__N_14funcEv", "func"),
        ("_ZN3Foo999E", "Foo"),  # a length past the end stops the scan
        ("_ZN4core3fmt5write17h0123456789abcdefE", "write"),  # Rust legacy mangling: the hash is skipped
        ("_ZN17h0123456789abcdefE", "h0123456789abcdef"),  # nothing before the hash: kept
        ("_Z²abc", "_Z²abc"),  # '²' is a digit to str.isdigit, but no length: never int('²')
        ("_ZN3ab²cE", "ab²"),
        ("??²Foo@@", "²Foo"),
        ("_ZNSt6vectorIiE9push_backEv", "_ZNSt6vectorIiE9push_backEv"),  # substitutions: kept as given
        ("???", "???"),
        ("  padded  ", "padded"),
        ("", ""),
        (None, ""),
        (42, ""),
    ],
)
def test_function_stem(name, stem):
    assert function_stem(name) == stem


def test_derived_names_use_the_unqualified_function_name():
    assert derive_base("arg1", "?HrToNtStatus@details@wil@@YAJJ@Z") == "Hr_To_Nt_Status_arg1"
    assert derive_prefix(derive_base("arg1", "?HrToNtStatus@details@wil@@YAJJ@Z")) == "HR_TO_NT_STATUS_ARG1"
    assert derive_enum_name(derive_base("rax_1", "wil::details::HrToNtStatus")) == "hr_to_nt_status_rax_1_t"
    assert derive_prefix(derive_base("arg2", "_ZN6parser5parseEPKc")) == "PARSE_ARG2"
    assert derive_base("msgType", "?HrToNtStatus@details@wil@@YAJJ@Z") == "msgType"  # a chosen name stands alone


# ------------------------------------------- linear-time word and suffix scans


def _old_words(text):
    """The original implementation (quadratic on long upper-case runs), kept to prove equivalence."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", text)
    text = re.sub(r"[^A-Za-z0-9]+", "_", text)
    return text.strip("_")


def _old_stem(name):
    return re.sub(r"(?:_\d+)+\Z", "", name)


def test_word_splitting_matches_the_original_rules():
    r = random.Random(4242)
    alphabet = "AaBbXyZ019_:- <>é١"
    for _ in range(3000):
        text = "".join(r.choice(alphabet) for _ in range(r.randrange(0, 24)))
        assert naming._words(text) == _old_words(text), text
    for text in ("HTTPServer", "parseHTTP2Packet", "ABCdEFg", "AAa", "HTTPSServerXMLParser", "x" * 50 + "Y"):
        assert naming._words(text) == _old_words(text)


def test_number_suffix_stripping_matches_the_original_rule():
    r = random.Random(77)
    for _ in range(3000):
        text = "".join(r.choice("a_19١") for _ in range(r.randrange(0, 16)))
        assert naming._strip_number_suffixes(text) == _old_stem(text), text


def test_names_are_split_in_linear_time():
    # The original patterns backtracked quadratically: 100k characters took about a minute.
    started = time.perf_counter()
    assert to_upper_snake("A" * 100_000) == "A" * 100_000
    assert not is_auto_name("_1" * 100_000 + "x")
    assert not is_auto_name("__saved_" + "_1" * 100_000 + "!")
    assert derive_prefix(derive_base("Q" * 100_000, "f"))
    if os.environ.get("ENUM_FORGE_PERF"):  # wall-clock budgets are opt-in: shared CI runners are slow
        assert time.perf_counter() - started < 30  # only catches an algorithmic regression


def test_long_names_are_never_automatic():
    assert is_auto_name("rax" + "_1" * 60)  # 123 characters: still a register name with suffixes
    assert not is_auto_name("rax" + "_1" * 70)
