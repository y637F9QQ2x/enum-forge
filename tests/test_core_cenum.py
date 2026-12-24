from __future__ import annotations

import pytest

from enum_forge.core import cenum
from enum_forge.core.cenum import (
    MAX_MEMBERS,
    MAX_TEXT,
    EnumSpec,
    c_type_name,
    comment_text,
    evidence_notes,
    format_value,
    parse_c_enum,
    render_c_enum,
)
from enum_forge.core.errors import ParseError
from enum_forge.core.model import KIND_CASE, KIND_EQUAL, EnumMember


def test_small_helpers():
    assert c_type_name(4, False) == "uint32_t" and c_type_name(1, True) == "int8_t"
    with pytest.raises(ValueError):
        c_type_name(3, False)
    assert format_value(16) == "0x10" and format_value(-1) == "-0x1" and format_value(0) == "0x0"
    assert comment_text("a */ b /* c\nd\x00") == "a * / b / * c d"


def test_render():
    text = render_c_enum(
        "state_t",
        4,
        True,
        [("STATE_NEG_0x1", -1), ("STATE_0x10", 16)],
        header="Forged from x */ in f",
        notes={"STATE_0x10": "switch case x2"},
    )
    assert text == (
        "/* Forged from x * / in f */\n"
        "enum state_t : int32_t\n"
        "{\n"
        "    STATE_NEG_0x1 = -0x1,\n"
        "    STATE_0x10 = 0x10,    /* switch case x2 */\n"
        "};\n"
    )
    assert render_c_enum("e", 1, False, []) == "enum e : uint8_t\n{\n};\n"


def test_evidence_notes():
    members = [EnumMember("A", 1, 2, ((KIND_CASE, 2),)), EnumMember("B", 2), object()]
    assert evidence_notes(members) == {"A": "switch case x2"}
    assert evidence_notes([EnumMember("C", 3, 1, ((KIND_EQUAL, 1),))]) == {"C": "comparison"}


def test_rendered_text_parses_back():
    members = [("F_NONE", 0), ("F_FLAG_0", 1), ("F_MASK_0x30", 0x30)]
    text = render_c_enum("flags_t", 2, False, members, header="h", notes={"F_NONE": "comparison"})
    assert parse_c_enum(text) == EnumSpec("flags_t", 2, False, tuple(members))


def test_declaration_forms():
    assert parse_c_enum("enum e { A, B };").members == (("A", 0), ("B", 1))
    assert parse_c_enum("enum { A }").name == ""
    assert parse_c_enum("typedef enum { A = 1 } alias_t;").name == "alias_t"
    assert parse_c_enum("typedef enum tag : uint8_t { A } alias_t;").name == "tag"
    assert parse_c_enum("enum class scoped : uint16_t { A = 2, B, };") == EnumSpec("scoped", 2, False, (("A", 2), ("B", 3)))
    assert parse_c_enum("enum struct s { A };").name == "s"


def test_defaults_apply_without_an_underlying_type():
    spec = parse_c_enum("enum e { A = -1 };", default_width=1, default_signed=True)
    assert (spec.width, spec.signed) == (1, True)
    assert parse_c_enum("enum e { A };").width is None


@pytest.mark.parametrize(
    "expression, value",
    [
        ("0x10", 0x10),
        ("0X1f", 0x1F),
        ("0b101", 5),
        ("0o17", 15),
        ("017", 15),
        ("0", 0),
        ("42u", 42),
        ("42UL", 42),
        ("7ull", 7),
        ("1'000", 1000),
        ("1 << 4", 16),
        ("A | 0x100", 0x101),
        ("~0 & 0xff", 0xFF),
        ("(A + 2) * 3", 9),
        ("-(1)", -1),
        ("+5", 5),
        ("0x30 ^ 0x10", 0x20),
        ("100 / 7", 14),
        ("-100 / 7", -14),
        ("100 % 7", 2),
        ("-100 % 7", -2),
        ("256 >> 4", 16),
        ("10 - 3 - 2", 5),
        ("-0x8000000000000000", -(1 << 63)),
        ("0xffffffffffffffff", (1 << 64) - 1),
    ],
)
def test_values(expression, value):
    spec = parse_c_enum(f"enum e {{ A = 1, B = {expression} }};")
    assert spec.members[1] == ("B", value)


@pytest.mark.parametrize(
    "words, layout",
    [
        ("uint8_t", (1, False)),
        ("int16_t", (2, True)),
        ("unsigned char", (1, False)),
        ("signed char", (1, True)),
        ("short int", (2, True)),
        ("unsigned short", (2, False)),
        ("int", (4, True)),
        ("unsigned", (4, False)),
        ("unsigned long long", (8, False)),
        ("long long", (8, True)),
        ("unsigned __int64", (8, False)),
        ("__int32", (4, True)),
        ("BYTE", (1, False)),
        ("WORD", (2, False)),
        ("DWORD", (4, False)),
        ("QWORD", (8, False)),
        ("LONG", (4, True)),
    ],
)
def test_underlying_types(words, layout):
    spec = parse_c_enum(f"enum e : {words} {{ A }};")
    assert (spec.width, spec.signed) == layout


def test_comments_and_line_numbers():
    text = "// heading\nenum e /* multi\nline */ {\n  A = 1, // one\n  B = 2 /* two */,\n};\n"
    assert parse_c_enum(text).members == (("A", 1), ("B", 2))
    with pytest.raises(ParseError) as caught:
        parse_c_enum("enum e {\n  A,\n  /* x\n */ A\n};")
    assert caught.value.line == 4 and caught.value.reason == "A is defined twice"
    assert str(caught.value) == "line 4: A is defined twice"


@pytest.mark.parametrize(
    "text, message",
    [
        ("enum e { A /* open", "unterminated /* comment"),
        ("enum e { A = @ };", "unexpected character '@'"),
        ("enum e { A = 08 };", "is not a valid number"),
        ("enum e { A = 0x };", "unexpected character '0'"),
        ("enum e { A = 0x1'' };", "unexpected character '0'"),
        ("enum e { A = 1'2' };", "unexpected character '1'"),
        ("enum e { A = 0x10000000000000000 };", "does not fit in 64 bits"),
        ("struct s { int a; };", "expected 'enum'"),
        ("enum e A };", "expected '{'"),
        ("enum e { A B };", "expected ',' or '}'"),
        ("enum e { int };", "expected a member name"),
        ("enum int { A };", "expected the enumeration name, found 'int'"),
        ("enum e { A = B };", "B is not an earlier member"),
        ("enum e { A = 1 << 65 };", "shift count 65 is out of range"),
        ("enum e { A = 1 << -1 };", "out of range"),
        ("enum e { A = 1 / 0 };", "division by zero"),
        ("enum e { A = 1 % 0 };", "division by zero"),
        ("enum e { A = 0xffffffffffffffff + 1 };", "does not fit in 64 bits"),
        ("enum e { A = -0xffffffffffffffff };", "does not fit in 64 bits"),
        ("enum e { A = ~0xffffffffffffffff - 0x8000000000000001 };", "does not fit in 64 bits"),
        ("enum e { A = 0xffffffffffffffff, B };", "the value of B does not fit in 64 bits"),
        ("enum e { A = };", "expected a value"),
        ("enum e { A = (1 };", "expected ')'"),
        ("enum e { };", "the enumeration has no members"),
        ("enum e { A } x;", "unexpected 'x' after the enumeration"),
        ("enum e { A }; enum f { B };", "unexpected 'enum' after the enumeration"),
        ("enum e : long { A };", "'long' has a different width"),
        ("enum e : unsigned long { A };", "'long' has a different width"),
        ("enum e : float { A };", "unknown underlying type 'float'"),
        ("enum e : { A };", "expected the underlying type"),
        ("enum e : uint8_t { A = 256 };", "the value of A (0x100) does not fit in 1 bytes"),
        ("enum e : int8_t { A = -129 };", "does not fit in 1 bytes"),
        ("", "expected 'enum', found the end of the text"),
        ("enum e { A,", "expected a member name or '}', found the end of the text"),
    ],
)
def test_errors(text, message):
    with pytest.raises(ParseError) as caught:
        parse_c_enum(text)
    if message is not None:
        assert message in str(caught.value)


def test_nesting_and_size_limits(monkeypatch):
    deep = "enum e { A = " + "(" * 70 + "1" + ")" * 70 + " };"
    with pytest.raises(ParseError, match="nested more than"):
        parse_c_enum(deep)
    unary = "enum e { A = " + "-" * 70 + "1 };"
    with pytest.raises(ParseError, match="nested more than"):
        parse_c_enum(unary)
    assert parse_c_enum("enum e { A = " + "(" * 20 + "1" + ")" * 20 + " };").members == (("A", 1),)
    with pytest.raises(ParseError, match="longer than"):
        parse_c_enum("enum e { A };" + " " * MAX_TEXT)
    too_many = "enum e { " + ", ".join(f"M{n}" for n in range(MAX_MEMBERS + 1)) + " };"
    with pytest.raises(ParseError, match="more than 4096 members"):
        parse_c_enum(too_many)
    monkeypatch.setattr(cenum, "MAX_TOKENS", 10)
    with pytest.raises(ParseError, match="more than 10 tokens"):
        parse_c_enum("enum e { A, B, C, D, E };")


def test_the_parser_never_moves_past_the_end():
    parser = cenum._Parser([cenum._Token("end", "", 3)])
    assert parser.advance().kind == "end" and parser.advance().kind == "end"
    assert parser.position == 0


def test_argument_checks():
    with pytest.raises(ParseError):
        parse_c_enum(b"enum e { A };")
    with pytest.raises(ParseError, match="default width"):
        parse_c_enum("enum e { A };", default_width=3)


def test_default_layout_arguments_must_be_real_widths_and_bools():
    for width in (True, 1.0, "4", [4]):
        with pytest.raises(ParseError, match="default width"):
            parse_c_enum("enum e { A };", default_width=width)
    for signed in (1, "yes"):
        with pytest.raises(ParseError, match="default signedness"):
            parse_c_enum("enum e { A };", default_signed=signed)
    with pytest.raises(ValueError):
        c_type_name(True, False)


def test_any_whitespace_but_newlines_separates_tokens():
    # Text pasted into the preview may carry no-break or other Unicode spaces.
    spec = parse_c_enum("enum\u00a0e\u3000{\tA\u2009=\u00a01,\r\n B\x0b};")
    assert spec.members == (("A", 1), ("B", 2))
    with pytest.raises(ParseError) as caught:
        parse_c_enum("enum e\n{\u00a0A,\n B = ?\n};")
    assert caught.value.line == 3  # only newlines count as line breaks


def test_qualified_enumeration_names():
    spec = parse_c_enum("enum Foo::Bar::Color : uint8_t { RED, GREEN = 4 };")
    assert spec == EnumSpec("Foo::Bar::Color", 1, False, (("RED", 0), ("GREEN", 4)))
    assert parse_c_enum("typedef enum ns::e { A } alias_t;").name == "ns::e"
    for text, message in (
        ("enum Foo:: { A };", "expected a name after '::', found '{'"),
        ("enum Foo::int { A };", "expected a name after '::', found 'int'"),
        ("typedef enum { A } x::y;", "unexpected '::' after the enumeration"),  # an alias is never qualified
    ):
        with pytest.raises(ParseError, match=message):
            parse_c_enum(text)


def test_identifiers_are_at_most_255_characters():
    assert parse_c_enum("enum e { " + "A" * 255 + " };").members == (("A" * 255, 0),)
    with pytest.raises(ParseError, match="longer than 255 characters"):
        parse_c_enum("enum e { " + "A" * 256 + " };")


def test_number_length_is_checked_before_conversion():
    # A literal with more than 64 significant digits cannot fit in 64 bits in any base, so it
    # is refused before int() converts it (which is slow for huge decimal literals).
    with pytest.raises(ParseError, match="does not fit in 64 bits"):
        parse_c_enum("enum e { A = " + "9" * 100_000 + " };")
    assert parse_c_enum("enum e { A = 0x" + "0" * 500 + "1 };").members == (("A", 1),)
    assert parse_c_enum("enum e { A = " + "0" * 500 + "7 };").members == (("A", 7),)  # C octal
    assert parse_c_enum("enum e { A = 0b" + "1" * 64 + " };").members == (("A", (1 << 64) - 1),)
    with pytest.raises(ParseError, match="does not fit in 64 bits"):
        parse_c_enum("enum e { A = 0b1" + "0" * 64 + " };")
    assert parse_c_enum("enum e { A = " + "1" * 20 + " };").members == (("A", int("1" * 20)),)
    with pytest.raises(ParseError, match="does not fit in 64 bits"):
        parse_c_enum("enum e { A = 18446744073709551616 };")


def test_error_messages_quote_at_most_a_short_piece_of_the_text():
    for text in (
        "enum e { A = " + "9" * 5000 + " };",
        "enum e { A = 0x" + "f" * 100_000 + " };",
        "enum e { A = " + "B" * 200 + " };",
        "enum e : " + "T" * 300 + " { A };",
        "enum e { A } " + "x" * 5000,
    ):
        with pytest.raises(ParseError) as caught:
            parse_c_enum(text)
        assert len(str(caught.value)) < 120, str(caught.value)[:200]
