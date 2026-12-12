"""C ``enum`` text: rendering, and a bounded parser for text the user edited.

:func:`render_c_enum` writes the declaration shown in the preview::

    /* Forged from arg1 in sub_401000: 5 switch cases, 2 comparisons */
    enum sub_401000_arg1_t : uint32_t
    {
        SUB_401000_ARG1_0x0 = 0x0,    /* switch case, comparison */
        SUB_401000_ARG1_0x1 = 0x1,    /* switch case */
    };

:func:`parse_c_enum` reads such a declaration back after the user renamed members or
changed values.  It accepts ``enum NAME [: TYPE] { ... };`` and ``typedef enum [NAME]
[: TYPE] { ... } NAME;`` (``NAME`` after ``enum`` may be qualified, ``Foo::Color``, as
the names of enumerations imported from C++ are), ``//`` and ``/* */`` comments, implicit values (the previous
value plus one, starting at 0), and constant expressions made of integer literals
(decimal, ``0x``, ``0b``, ``0o`` and C octal, with ``u``/``l`` suffixes), earlier member
names, parentheses and the operators ``| ^ & << >> + - * / % ~``.  The underlying type
may be a fixed-width C type (``uint8_t``, ``int32_t``), a plain C type (``unsigned
char``, ``short``, ``int``, ``long long``) or a Windows name (``BYTE``, ``WORD``,
``DWORD``, ``QWORD``).

The parser is iterative where input controls the depth, bounds the text length, token
count, member count and expression nesting, and raises only
:class:`~.errors.ParseError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .cluster import NATURAL_WIDTHS, fits
from .errors import ParseError
from .model import MAX_VALUE, MIN_VALUE, describe_kinds, is_int
from .naming import C_KEYWORDS, MAX_IDENTIFIER

__all__ = (
    "MAX_MEMBERS",
    "MAX_TEXT",
    "EnumSpec",
    "c_type_name",
    "comment_text",
    "evidence_notes",
    "format_value",
    "parse_c_enum",
    "render_c_enum",
)

MAX_TEXT = 512 * 1024
"""Longest text :func:`parse_c_enum` reads, in characters."""
MAX_MEMBERS = 4096
MAX_TOKENS = 200_000
MAX_DEPTH = 64
"""Deepest nesting of parentheses and unary operators in one value."""
_MAX_SHIFT = 64
_MAX_ECHO = 40
"""Longest piece of the input quoted in an error message."""

_TYPES: Mapping[Tuple[str, ...], Tuple[int, bool]] = MappingProxyType(
    {
        ("int8_t",): (1, True),
        ("uint8_t",): (1, False),
        ("int16_t",): (2, True),
        ("uint16_t",): (2, False),
        ("int32_t",): (4, True),
        ("uint32_t",): (4, False),
        ("int64_t",): (8, True),
        ("uint64_t",): (8, False),
        ("char",): (1, True),
        ("signed", "char"): (1, True),
        ("unsigned", "char"): (1, False),
        ("short",): (2, True),
        ("short", "int"): (2, True),
        ("signed", "short"): (2, True),
        ("signed", "short", "int"): (2, True),
        ("unsigned", "short"): (2, False),
        ("unsigned", "short", "int"): (2, False),
        ("int",): (4, True),
        ("signed",): (4, True),
        ("signed", "int"): (4, True),
        ("unsigned",): (4, False),
        ("unsigned", "int"): (4, False),
        ("long", "long"): (8, True),
        ("long", "long", "int"): (8, True),
        ("signed", "long", "long"): (8, True),
        ("unsigned", "long", "long"): (8, False),
        ("unsigned", "long", "long", "int"): (8, False),
        ("__int8",): (1, True),
        ("__int16",): (2, True),
        ("__int32",): (4, True),
        ("__int64",): (8, True),
        ("unsigned", "__int8"): (1, False),
        ("unsigned", "__int16"): (2, False),
        ("unsigned", "__int32"): (4, False),
        ("unsigned", "__int64"): (8, False),
        ("BYTE",): (1, False),
        ("UCHAR",): (1, False),
        ("CHAR",): (1, True),
        ("WORD",): (2, False),
        ("USHORT",): (2, False),
        ("SHORT",): (2, True),
        ("DWORD",): (4, False),
        ("UINT",): (4, False),
        ("INT",): (4, True),
        ("ULONG",): (4, False),
        ("LONG",): (4, True),
        ("QWORD",): (8, False),
        ("ULONGLONG",): (8, False),
        ("LONGLONG",): (8, True),
    }
)


# ------------------------------------------------------------------ render


def c_type_name(width: int, signed: bool) -> str:
    """``uint32_t`` and friends."""
    if not is_int(width) or width not in NATURAL_WIDTHS:
        raise ValueError("width must be 1, 2, 4 or 8 bytes")
    return f"{'int' if signed else 'uint'}{8 * width}_t"


def format_value(value: int) -> str:
    """``0x10``, ``-0x1``: how values are written in rendered text."""
    return f"-{-value:#x}" if value < 0 else f"{value:#x}"


def comment_text(text: str) -> str:
    """``text`` made safe inside ``/* */``: no ``*/``, no line breaks, no control characters."""
    cleaned = "".join(ch if ch.isprintable() else " " for ch in text)
    return cleaned.replace("*/", "* /").replace("/*", "/ *").strip()


def render_c_enum(
    name: str,
    width: int,
    signed: bool,
    members: Sequence[Tuple[str, int]],
    *,
    header: str = "",
    notes: Optional[Mapping[str, str]] = None,
) -> str:
    """The C declaration of an enumeration.

    ``members`` are ``(name, value)`` pairs; ``header`` becomes a comment line above
    the declaration and ``notes`` maps member names to end-of-line comments.
    """
    notes = notes or {}
    lines = []
    if header:
        lines.append(f"/* {comment_text(header)} */")
    lines.append(f"enum {name} : {c_type_name(width, signed)}")
    lines.append("{")
    entries = [f"    {member} = {format_value(value)}," for member, value in members]
    column = max((len(entry) for entry in entries), default=0) + 1
    for (member, _), entry in zip(members, entries):
        note = notes.get(member, "")
        lines.append(f"{entry.ljust(column)}/* {comment_text(note)} */" if note else entry)
    lines.append("};")
    return "\n".join(lines) + "\n"


def evidence_notes(members: Sequence[object]) -> Dict[str, str]:
    """End-of-line comments summarising each member's evidence (``switch case x2, comparison``)."""
    notes: Dict[str, str] = {}
    for member in members:
        kinds = getattr(member, "kinds", ())
        name = getattr(member, "name", "")
        if kinds and name:
            notes[name] = describe_kinds(kinds)
    return notes


# ------------------------------------------------------------------- parse


@dataclass(frozen=True)
class EnumSpec:
    """An enumeration read from C text.

    ``width`` and ``signed`` come from the declared underlying type, or from the
    defaults passed to :func:`parse_c_enum` (None when neither gave one).
    """

    name: str
    width: Optional[int]
    signed: Optional[bool]
    members: Tuple[Tuple[str, int], ...]


_TOKEN_RE = re.compile(
    r"""
    (?P<space>[^\S\n]+)
  | (?P<newline>\n)
  | (?P<line_comment>//[^\n]*)
  | (?P<block_comment>/\*)
  | (?P<number>0[xX][0-9A-Fa-f]+(?:'[0-9A-Fa-f]+)*|0[bB][01]+(?:'[01]+)*|0[oO][0-7]+(?:'[0-7]+)*|[0-9]+(?:'[0-9]+)*)
    (?P<suffix>[uUlL]{0,3})(?![A-Za-z0-9_'])
  | (?P<name>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<op><<|>>|::|[{}()\[\],;:=|^&+\-*/%~])
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str
    line: int
    value: int = 0


def _shorten(text: str) -> str:
    """``text`` for an error message: at most ``_MAX_ECHO`` characters."""
    return text if len(text) <= _MAX_ECHO else text[: _MAX_ECHO - 3] + "..."


_MAX_SIGNIFICANT_DIGITS = 64
"""More significant digits than this do not fit in 64 bits in any base (2 or more)."""


def _number_parts(digits: str) -> Tuple[str, int]:
    """``(digits without the base prefix, base)`` of a number literal."""
    if digits[:2] in ("0x", "0X"):
        return digits[2:], 16
    if digits[:2] in ("0b", "0B"):
        return digits[2:], 2
    if digits[:2] in ("0o", "0O"):
        return digits[2:], 8
    if len(digits) > 1 and digits[0] == "0":
        return digits[1:], 8
    return digits, 10


def _parse_number(text: str, line: int) -> int:
    body, base = _number_parts(text.replace("'", ""))
    # Checked before converting: int() of a huge decimal literal takes quadratic time.
    if len(body.lstrip("0")) > _MAX_SIGNIFICANT_DIGITS:
        raise ParseError(f"{_shorten(text)} does not fit in 64 bits", line)
    try:
        value = int(body, base)
    except ValueError:
        raise ParseError(f"{_shorten(text)!r} is not a valid number", line) from None
    if value > MAX_VALUE:
        raise ParseError(f"{_shorten(text)} does not fit in 64 bits", line)
    return value


def _tokenize(text: str) -> List[_Token]:
    tokens: List[_Token] = []
    position = 0
    line = 1
    length = len(text)
    while position < length:
        match = _TOKEN_RE.match(text, position)
        if match is None:
            raise ParseError(f"unexpected character {text[position]!r}", line)
        kind = match.lastgroup
        if kind == "suffix":  # the number group is the meaningful one
            kind = "number"
        token = match.group(0)
        if kind == "block_comment":
            end = text.find("*/", match.end())
            if end < 0:
                raise ParseError("unterminated /* comment", line)
            line += text.count("\n", position, end)
            position = end + 2
            continue
        position = match.end()
        if kind == "newline":
            line += 1
            continue
        if kind in ("space", "line_comment"):
            continue
        if len(tokens) >= MAX_TOKENS:
            raise ParseError(f"the text has more than {MAX_TOKENS} tokens", line)
        if kind == "number":
            tokens.append(_Token("number", token, line, _parse_number(match.group("number"), line)))
        else:
            tokens.append(_Token(kind or "op", token, line))
    tokens.append(_Token("end", "", line))
    return tokens


class _Parser:
    def __init__(self, tokens: List[_Token]) -> None:
        self.tokens = tokens
        self.position = 0

    @property
    def current(self) -> _Token:
        return self.tokens[self.position]

    def advance(self) -> _Token:
        token = self.tokens[self.position]
        if token.kind != "end":
            self.position += 1
        return token

    def accept(self, text: str) -> bool:
        token = self.current
        if token.kind in ("op", "name") and token.text == text:
            self.advance()
            return True
        return False

    def expect(self, text: str, what: str) -> None:
        if not self.accept(text):
            raise ParseError(f"expected {what}, found {self._describe(self.current)}", self.current.line)

    @staticmethod
    def _describe(token: _Token) -> str:
        return "the end of the text" if token.kind == "end" else repr(_shorten(token.text))

    def identifier(self, what: str) -> str:
        token = self.current
        if token.kind != "name" or token.text in C_KEYWORDS:
            raise ParseError(f"expected {what}, found {self._describe(token)}", token.line)
        if len(token.text) > MAX_IDENTIFIER:
            raise ParseError(f"{_shorten(token.text)} is longer than {MAX_IDENTIFIER} characters", token.line)
        self.advance()
        return token.text

    # -- expressions ---------------------------------------------------------

    _BINARY: Tuple[Tuple[str, ...], ...] = (("|",), ("^",), ("&",), ("<<", ">>"), ("+", "-"), ("*", "/", "%"))

    def expression(self, names: Dict[str, int]) -> int:
        return self._binary(0, names, 0)

    def _binary(self, level: int, names: Dict[str, int], depth: int) -> int:
        if level == len(self._BINARY):
            return self._unary(names, depth)
        value = self._binary(level + 1, names, depth)
        while self.current.kind == "op" and self.current.text in self._BINARY[level]:
            token = self.advance()
            right = self._binary(level + 1, names, depth)
            value = self._apply(token, value, right)
        return value

    def _apply(self, token: _Token, left: int, right: int) -> int:
        op = token.text
        if op in ("<<", ">>"):
            if not 0 <= right <= _MAX_SHIFT:
                raise ParseError(f"shift count {right} is out of range", token.line)
            result = left << right if op == "<<" else left >> right
        elif op in ("/", "%"):
            if right == 0:
                raise ParseError("division by zero", token.line)
            quotient = abs(left) // abs(right)
            quotient = quotient if (left >= 0) == (right >= 0) else -quotient
            result = quotient if op == "/" else left - quotient * right
        elif op == "|":
            result = left | right
        elif op == "^":
            result = left ^ right
        elif op == "&":
            result = left & right
        elif op == "+":
            result = left + right
        elif op == "-":
            result = left - right
        else:
            result = left * right
        if not MIN_VALUE <= result <= MAX_VALUE:
            raise ParseError("the value does not fit in 64 bits", token.line)
        return result

    def _unary(self, names: Dict[str, int], depth: int) -> int:
        # Unary operators and parentheses nest; count the nesting instead of recursing without bound.
        if depth > MAX_DEPTH:
            raise ParseError(f"the value is nested more than {MAX_DEPTH} levels deep", self.current.line)
        token = self.current
        if token.kind == "op" and token.text in ("-", "+", "~"):
            self.advance()
            operand = self._unary(names, depth + 1)
            if token.text == "-":
                operand = -operand
            elif token.text == "~":
                operand = ~operand
            if not MIN_VALUE <= operand <= MAX_VALUE:
                raise ParseError("the value does not fit in 64 bits", token.line)
            return operand
        if token.kind == "op" and token.text == "(":
            self.advance()
            value = self._binary(0, names, depth + 1)
            self.expect(")", "')'")
            return value
        if token.kind == "number":
            self.advance()
            return token.value
        if token.kind == "name":
            if token.text not in names:
                raise ParseError(f"{_shorten(token.text)} is not an earlier member of this enumeration", token.line)
            self.advance()
            return names[token.text]
        raise ParseError(f"expected a value, found {self._describe(token)}", token.line)

    # -- declaration ---------------------------------------------------------

    def underlying_type(self) -> Tuple[int, bool]:
        start = self.current
        words: List[str] = []
        while self.current.kind == "name" and len(words) < 4:
            words.append(self.advance().text)
        if not words:
            raise ParseError(f"expected the underlying type, found {self._describe(self.current)}", start.line)
        key = tuple(words)
        if key in (("long",), ("unsigned", "long"), ("signed", "long"), ("long", "int"), ("unsigned", "long", "int")):
            raise ParseError("'long' has a different width on different platforms; use int32_t or int64_t", start.line)
        if key not in _TYPES:
            raise ParseError(f"unknown underlying type {_shorten(' '.join(words))!r}", start.line)
        return _TYPES[key]

    def declaration(self) -> Tuple[str, Optional[Tuple[int, bool]], List[Tuple[str, int, int]]]:
        typedef = self.accept("typedef")
        self.expect("enum", "'enum'")
        if self.current.kind == "name" and self.current.text in ("class", "struct"):
            self.advance()
        name = ""
        if self.current.kind == "name":
            name = self.identifier("the enumeration name")
            while self.accept("::"):
                name += "::" + self.identifier("a name after '::'")
        layout: Optional[Tuple[int, bool]] = None
        if self.accept(":"):
            layout = self.underlying_type()
        self.expect("{", "'{'")
        members: List[Tuple[str, int, int]] = []
        names: Dict[str, int] = {}
        following = 0
        while not self.accept("}"):
            if len(members) >= MAX_MEMBERS:
                raise ParseError(f"the enumeration has more than {MAX_MEMBERS} members", self.current.line)
            token = self.current
            member = self.identifier("a member name or '}'")
            if member in names:
                raise ParseError(f"{member} is defined twice", token.line)
            value = self.expression(names) if self.accept("=") else following
            if not MIN_VALUE <= value <= MAX_VALUE:
                raise ParseError(f"the value of {member} does not fit in 64 bits", token.line)
            names[member] = value
            members.append((member, value, token.line))
            following = value + 1
            if not self.accept(","):
                self.expect("}", "',' or '}'")
                break
        if typedef and self.current.kind == "name":
            alias = self.identifier("the type name")
            name = name or alias
        self.accept(";")
        if self.current.kind != "end":
            raise ParseError(f"unexpected {self._describe(self.current)} after the enumeration", self.current.line)
        return name, layout, members


def parse_c_enum(
    text: str, *, default_width: Optional[int] = None, default_signed: Optional[bool] = None
) -> EnumSpec:
    """Read one C ``enum`` declaration (see the module documentation).

    Values must fit the width (as signed or unsigned numbers) when a width is known;
    the enumeration must have at least one member.
    """
    if not isinstance(text, str):
        raise ParseError("the enumeration text must be a str")
    if len(text) > MAX_TEXT:
        raise ParseError(f"the text is longer than {MAX_TEXT} characters")
    if default_width is not None and (not is_int(default_width) or default_width not in NATURAL_WIDTHS):
        raise ParseError("the default width must be 1, 2, 4 or 8 bytes")
    if default_signed is not None and not isinstance(default_signed, bool):
        raise ParseError("the default signedness must be a bool")
    tokens = _tokenize(text)
    name, layout, members = _Parser(tokens).declaration()
    width, signed = layout if layout is not None else (default_width, default_signed)
    if not members:
        raise ParseError("the enumeration has no members")
    if width is not None:
        for member, value, line in members:
            if not fits(value, width):
                raise ParseError(f"the value of {member} ({format_value(value)}) does not fit in {width} bytes", line)
    return EnumSpec(name, width, signed, tuple((member, value) for member, value, _ in members))
