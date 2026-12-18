"""Enumeration and member names.

Members are named after a prefix and their value:

=====================  =======================  ===========================
kind                   value                    name
=====================  =======================  ===========================
sequential             ``0x10``                 ``PREFIX_0x10``
sequential, signed     ``-1``                   ``PREFIX_NEG_0x1``
flags                  ``0``                    ``PREFIX_NONE``
flags                  ``0x10`` (bit 4)         ``PREFIX_FLAG_4``
flags                  ``0x30`` (several bits)  ``PREFIX_MASK_0x30``
=====================  =======================  ===========================

In a signed enumeration only negative values close to zero (down to ``-0x10000``) are
named after their magnitude; others, such as ``0x80004005`` read as an ``int32_t``,
are named after their bit pattern (``PREFIX_0x80004005``), the way the decompiler
writes them.

The prefix is the one the user gives, or is derived from the variable: a name the user
chose (``msgType``) gives ``MSG_TYPE``; an automatic name (``arg2``, ``arg_8``,
``var_1c``, ``rax_1``) is combined with the unqualified function name (``PARSE_PACKET_ARG2``; see
:func:`function_stem` for C++ and mangled names).  The enumeration is named the same way
in lower case with a ``_t`` suffix (``msg_type_t``).

A name that is already used (by another member of the enumeration, or by a member of
another enumeration in the file when the caller passes those names as ``taken``) gets
the first free ``_2``, ``_3``, ... suffix.
"""

from __future__ import annotations

import re
from typing import AbstractSet, Iterable, List, Optional, Sequence, Tuple

from .classify import FLAGS, is_single_bit
from .cluster import to_signed, width_mask
from .errors import PlanError

__all__ = (
    "C_KEYWORDS",
    "MAX_ENUM_NAME",
    "MAX_IDENTIFIER",
    "MAX_PREFIX",
    "NEG_NAME_LIMIT",
    "assign_member_names",
    "derive_base",
    "derive_enum_name",
    "derive_prefix",
    "function_stem",
    "is_auto_name",
    "is_identifier",
    "member_suffix",
    "normalize_prefix",
    "sanitize_identifier",
    "to_lower_snake",
    "to_upper_snake",
    "unique_name",
    "unique_type_name",
)

C_KEYWORDS = frozenset(
    "auto break case char const continue default do double else enum extern float for goto if inline int long "
    "register restrict return short signed sizeof static struct switch typedef union unsigned void volatile while "
    "_Alignas _Alignof _Atomic _Bool _Complex _Generic _Imaginary _Noreturn _Static_assert _Thread_local "
    "bool true false class namespace template typename this new delete operator".split()
)
MAX_PREFIX = 48
"""Longest derived prefix (longer function names are cut)."""
MAX_ENUM_NAME = 96
MAX_IDENTIFIER = 255
NEG_NAME_LIMIT = 1 << 16
"""In a signed enumeration, negative values down to ``-NEG_NAME_LIMIT`` are named ``NEG_0x...``."""
_MAX_SUFFIX = 100_000
_MAX_AUTO_NAME = 128
"""Generated variable names are short: a longer name is never automatic (and is not matched)."""
_MAX_FUNCTION_NAME = 1024
_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
# Word boundaries: every pattern does constant work per position, so splitting is linear.
_LOWER_UPPER_RE = re.compile(r"([a-z0-9])([A-Z])")
_ACRONYM_RE = re.compile(r"([A-Z])(?=[A-Z][a-z])")
_SEPARATOR_RE = re.compile(r"[^A-Za-z0-9]+")
_RUST_HASH_RE = re.compile(r"h[0-9a-f]{16}\Z")
_AUTO_NAME_RE = re.compile(
    r"(?:"
    r"arg(?:\d+|_[0-9a-f]+)|var_[0-9a-f]+|__saved_[A-Za-z0-9_]+|__return_addr|cond:\d+|[ijk]|result"
    r"|[re]?[abcd]x|[abcd][lh]|[re]?(?:si|di|bp|sp)l?|[re]ip|r(?:[89]|1[0-5])[dwb]?"
    r"|[xw](?:[12]?[0-9]|30)|[xw]zr|lr|fp|sp|pc|r[0-9]"
    r"|\$?(?:zero|at|v[01]|a[0-7]|t[0-9]|s[0-9]|s1[01]|k[01]|gp|ra|tp)"
    r")(?:_\d+)*\Z"
)


def is_identifier(text: object) -> bool:
    """True for a C identifier that is not a keyword (and at most 255 characters)."""
    return (
        isinstance(text, str)
        and len(text) <= MAX_IDENTIFIER
        and bool(_IDENTIFIER_RE.match(text))
        and text not in C_KEYWORDS
    )


def _words(text: str) -> str:
    """``text`` with word boundaries (camelCase, punctuation) turned into single underscores."""
    text = _LOWER_UPPER_RE.sub(r"\1_\2", text)
    text = _ACRONYM_RE.sub(r"\1_", text)
    text = _SEPARATOR_RE.sub("_", text)
    return text.strip("_")


def sanitize_identifier(text: object, fallback: str = "value") -> str:
    """A C identifier made from ``text``: invalid characters become ``_``.

    A leading digit gets an ``E_`` in front, a keyword gets a trailing ``_``, an empty
    result becomes ``fallback``, and the result is cut to 255 characters.
    """
    raw = text if isinstance(text, str) else ""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", raw).strip("_") or fallback
    if cleaned[0].isdigit():
        cleaned = "E_" + cleaned
    cleaned = cleaned[:MAX_IDENTIFIER].rstrip("_") or fallback
    if cleaned in C_KEYWORDS:
        cleaned += "_"
    return cleaned


def to_upper_snake(text: str) -> str:
    """``msgType`` -> ``MSG_TYPE``, ``HTTPServer`` -> ``HTTP_SERVER``, ``var_18`` -> ``VAR_18``."""
    return _words(text).upper()


def to_lower_snake(text: str) -> str:
    """``msgType`` -> ``msg_type``."""
    return _words(text).lower()


def is_auto_name(name: str, register_names: AbstractSet[str] = frozenset()) -> bool:
    """True for a name Binary Ninja generates (``arg1``, ``arg_8``, ``var_18``, ``rax_1``, ``x8``, ``cond:0``).

    ``register_names`` adds the register names of the function's architecture (a
    register name alone or with ``_N`` suffixes counts as automatic).
    """
    if not isinstance(name, str) or not name:
        return True
    if len(name) > _MAX_AUTO_NAME:
        return False
    if _AUTO_NAME_RE.match(name):
        return True
    return _strip_number_suffixes(name) in register_names


def _strip_number_suffixes(name: str) -> str:
    """``name`` without its trailing ``_1``, ``_2_3``, ... groups (scanned from the end, in linear time)."""
    end = len(name)
    while True:
        digits = end
        while digits > 0 and name[digits - 1].isdecimal():
            digits -= 1
        if digits == end or digits == 0 or name[digits - 1] != "_":
            return name[:end]
        end = digits - 1


def _cut(text: str, limit: int) -> str:
    return text[:limit].rstrip("_")


def _flatten(text: str) -> str:
    """``text`` without template arguments and parameter lists (``<...>``, ``(...)``)."""
    kept = []
    depth = 0
    for ch in text:
        if ch in "<(":
            depth += 1
        elif ch in ">)":
            depth = max(0, depth - 1)
        elif depth == 0:
            kept.append(ch)
    return "".join(kept)


def _is_ascii_digit(text: str) -> bool:
    """True for one of ``0`` to ``9`` (``str.isdigit`` also accepts ``²``, which ``int`` rejects)."""
    return len(text) == 1 and "0" <= text <= "9"


def _msvc_stem(text: str) -> str:
    """The function name in an MSVC decorated name (``?HrToNtStatus@details@wil@@YAJJ@Z``)."""
    body = text.lstrip("?")
    if _is_ascii_digit(body[:1]):  # ??0 constructor, ??1 destructor, ??2 operator new, ...
        body = body[1:]
    elif body[:1] == "_":  # ??_G, ??_E deleting destructors, ...
        body = body[2:]
    return body.split("@", 1)[0]


def _itanium_stem(text: str) -> str:
    """The last source name of an Itanium mangled name (``_ZN3wil7details12HrToNtStatusEl``), or ``""``.

    Rust's legacy mangling has the same shape with a hash as the last component
    (``_ZN4core3fmt5write17h0123456789abcdefE``); the name before the hash is used.
    """
    position = 2
    if text[position:position + 1] == "N":
        position += 1
        while text[position:position + 1] in ("r", "V", "K"):
            position += 1
    names: List[str] = []
    while position < len(text) and _is_ascii_digit(text[position]):
        start = position
        while position < len(text) and _is_ascii_digit(text[position]):
            position += 1
        length = int(text[start:position])
        if length <= 0 or position + length > len(text):
            break
        names.append(text[position:position + length])
        position += length
    if len(names) > 1 and _RUST_HASH_RE.match(names[-1]):
        names.pop()
    return names[-1] if names else ""


def function_stem(name: object) -> str:
    """The unqualified name of a function, for derived names.

    ``wil::details::HrToNtStatus``, ``long wil::details::HrToNtStatus(long)``, the MSVC
    decorated ``?HrToNtStatus@details@wil@@YAJJ@Z`` and the Itanium mangled
    ``_ZN3wil7details12HrToNtStatusEl`` all give ``HrToNtStatus``; template arguments and
    parameter lists are dropped.  A name that yields nothing usable is returned as given.
    """
    text = name.strip()[:_MAX_FUNCTION_NAME] if isinstance(name, str) else ""
    if text.startswith("?"):
        stem = _msvc_stem(text)
    elif text.startswith("_Z"):
        stem = _itanium_stem(text)
    else:
        stem = _flatten(text).rsplit("::", 1)[-1].strip()
    return stem if _words(stem) else text


def derive_base(
    var_name: str,
    function_name: str = "",
    *,
    auto_named: Optional[bool] = None,
    register_names: AbstractSet[str] = frozenset(),
) -> str:
    """The words a derived prefix and enumeration name are made of.

    A name the user chose stands alone; an automatic one (see :func:`is_auto_name`, or
    ``auto_named`` when the caller knows) is put after the unqualified function name
    (see :func:`function_stem`).
    """
    name = var_name.strip() if isinstance(var_name, str) else ""
    function = function_stem(function_name)
    automatic = auto_named if auto_named is not None else is_auto_name(name, register_names)
    if automatic and function:
        function_words = _cut(_words(function), MAX_PREFIX - 8)
        return f"{function_words}_{_words(name)}" if _words(name) else function_words
    return name or function or "value"


def derive_prefix(base: str) -> str:
    """The member prefix for ``base`` (see :func:`derive_base`): upper snake case, at most 48 characters."""
    prefix = _cut(to_upper_snake(base), MAX_PREFIX)
    return sanitize_identifier(prefix, "ENUM")


def derive_enum_name(base: str) -> str:
    """The enumeration name for ``base``: lower snake case with a ``_t`` suffix."""
    stem = _cut(to_lower_snake(base), MAX_ENUM_NAME - 2) or "forged"
    return sanitize_identifier(stem + "_t", "forged_t")


def normalize_prefix(text: object) -> str:
    """A user-supplied prefix as an identifier, without trailing underscores; ``""`` when it is empty."""
    raw = text.strip() if isinstance(text, str) else ""
    raw = raw.rstrip("_")
    if not raw:
        return ""
    return sanitize_identifier(raw[:MAX_PREFIX], "ENUM")


def member_suffix(pattern: int, *, kind: str, width: int, signed: bool) -> str:
    """The value part of a member name (``0x10``, ``NEG_0x1``, ``NONE``, ``FLAG_4``, ``MASK_0x30``).

    ``pattern`` is the unsigned bit pattern at ``width`` bytes.  In a signed enumeration
    a negative value is ``NEG_0x...`` only down to ``-NEG_NAME_LIMIT``; below that the bit
    pattern names it (``0x80004005``), as the decompiler shows such constants.
    """
    bits = pattern & width_mask(width)
    if kind == FLAGS:
        if bits == 0:
            return "NONE"
        if is_single_bit(bits):
            return f"FLAG_{bits.bit_length() - 1}"
        return f"MASK_0x{bits:X}"
    value = to_signed(bits, width) if signed else bits
    if value < 0 and -value <= NEG_NAME_LIMIT:
        return f"NEG_0x{-value:X}"
    return f"0x{bits:X}"


def unique_name(base: str, used: AbstractSet[str], taken: AbstractSet[str] = frozenset()) -> str:
    """``base``, or ``base_2``, ``base_3``, ... : the first name in neither ``used`` nor ``taken``."""
    if base not in used and base not in taken:
        return base
    for number in range(2, _MAX_SUFFIX):
        candidate = f"{base}_{number}"
        if candidate not in used and candidate not in taken:
            return candidate
    raise PlanError(f"no free name is left for {base}")


def assign_member_names(
    patterns: Sequence[int],
    *,
    kind: str,
    prefix: str,
    width: int,
    signed: bool,
    taken: AbstractSet[str] = frozenset(),
    reserved: Iterable[str] = (),
) -> Tuple[str, ...]:
    """One unique member name per pattern, in order.

    ``reserved`` names are already in the enumeration (existing members); ``taken``
    names are used elsewhere in the file.  Neither is handed out again.
    """
    used = set(reserved)
    names = []
    for pattern in patterns:
        name = unique_name(f"{prefix}_{member_suffix(pattern, kind=kind, width=width, signed=signed)}", used, taken)
        used.add(name)
        names.append(name)
    return tuple(names)


def unique_type_name(name: str, taken: AbstractSet[str]) -> str:
    """``name``, or the first free ``stem_2_t``, ``stem_3_t``, ... (``name_2``, ... without a ``_t`` suffix)."""
    if name not in taken:
        return name
    stem, suffix = (name[:-2], "_t") if name.endswith("_t") and len(name) > 2 else (name, "")
    for number in range(2, _MAX_SUFFIX):
        candidate = f"{stem}_{number}{suffix}"
        if candidate not in taken:
            return candidate
    raise PlanError(f"no free type name is left for {name}")
