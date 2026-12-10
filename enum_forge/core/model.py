"""Plain data the core works on: IL expression trees, variable references and observations.

The adapter turns Binary Ninja's High Level IL into :class:`ILExpr` trees (see
:mod:`.iltree`); everything else in the core reads only the classes of this module,
so the whole pipeline runs, and is tested, without Binary Ninja.

Every class validates its fields on construction: a value outside the documented
range raises ``TypeError`` (wrong type) or ``ValueError`` (out of range).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Optional, Tuple

__all__ = (
    "BIT_KINDS",
    "DISCRETE_KINDS",
    "KINDS",
    "KIND_ASSIGN",
    "KIND_BIT_CLEAR",
    "KIND_BIT_SET",
    "KIND_BIT_TEST",
    "KIND_CASE",
    "KIND_EQUAL",
    "KIND_LABELS",
    "KIND_PLURALS",
    "MAX_ADDRESS",
    "MAX_EXPR_SIZE",
    "MAX_NAME_LENGTH",
    "MAX_VALUE",
    "MIN_VALUE",
    "EnumMember",
    "ILExpr",
    "Ignored",
    "Observation",
    "VarIdentity",
    "VarRef",
    "describe_kinds",
    "is_address",
    "is_identity",
    "is_int",
    "is_name",
    "is_value",
)

KIND_CASE = "case"
"""A ``case`` label of a ``switch`` on the variable."""
KIND_EQUAL = "equal"
"""``x == K`` or ``x != K``."""
KIND_BIT_TEST = "bit_test"
"""``x & K`` (a mask that keeps a few bits), ``TEST_BIT(x, n)``, or ``(x & M) == K``."""
KIND_BIT_SET = "bit_set"
"""``x | K``."""
KIND_BIT_CLEAR = "bit_clear"
"""``x & ~K`` (a mask that keeps most bits): the value is the bits it clears."""
KIND_ASSIGN = "assign"
"""``x = K``."""

KINDS: Tuple[str, ...] = (KIND_CASE, KIND_EQUAL, KIND_BIT_TEST, KIND_BIT_SET, KIND_BIT_CLEAR, KIND_ASSIGN)
BIT_KINDS = frozenset({KIND_BIT_TEST, KIND_BIT_SET, KIND_BIT_CLEAR})
DISCRETE_KINDS = frozenset({KIND_CASE, KIND_EQUAL})

KIND_LABELS: Mapping[str, str] = MappingProxyType(
    {
        KIND_CASE: "switch case",
        KIND_EQUAL: "comparison",
        KIND_BIT_TEST: "bit test",
        KIND_BIT_SET: "bit set",
        KIND_BIT_CLEAR: "bit clear",
        KIND_ASSIGN: "assignment",
    }
)
KIND_PLURALS: Mapping[str, str] = MappingProxyType(
    {
        KIND_CASE: "switch cases",
        KIND_EQUAL: "comparisons",
        KIND_BIT_TEST: "bit tests",
        KIND_BIT_SET: "bit sets",
        KIND_BIT_CLEAR: "bit clears",
        KIND_ASSIGN: "assignments",
    }
)

MIN_VALUE = -(1 << 63)
MAX_VALUE = (1 << 64) - 1
"""Constants are 64-bit: anything from ``-2**63`` (signed) to ``2**64 - 1`` (unsigned)."""
MAX_ADDRESS = (1 << 64) - 1
MAX_EXPR_SIZE = 1 << 16
"""Largest expression size in bytes a tree may carry."""
MAX_NAME_LENGTH = 1024
"""Longest member or enumeration name accepted from outside (generated names are shorter)."""
_MAX_LABEL = 64
_OP_RE = re.compile(r"[A-Z][A-Z0-9_]*\Z")

VarIdentity = Tuple[int, int, int]
"""``(source type, index, storage)``: how Binary Ninja tells the variables of a function apart."""


def is_int(value: object) -> bool:
    """True for ``int`` values that are not ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_value(value: object) -> bool:
    """True for an integer constant Enum Forge accepts: ``-2**63`` to ``2**64 - 1``."""
    return is_int(value) and MIN_VALUE <= value <= MAX_VALUE  # type: ignore[operator]


def is_address(value: object) -> bool:
    return is_int(value) and 0 <= value <= MAX_ADDRESS  # type: ignore[operator]


def is_name(value: object) -> bool:
    """True for a name accepted from outside: a single line of 1 to :data:`MAX_NAME_LENGTH` characters."""
    return (
        isinstance(value, str)
        and 0 < len(value) <= MAX_NAME_LENGTH
        and not any(ch in value for ch in "\x00\r\n")
    )


def is_identity(value: object) -> bool:
    """True for a ``(source type, index, storage)`` triple of integers in range."""
    if not (isinstance(value, tuple) and len(value) == 3 and all(is_int(item) for item in value)):
        return False
    source, index, storage = value
    return 0 <= source <= 0xFF and 0 <= index <= MAX_ADDRESS and MIN_VALUE <= storage <= MAX_VALUE


def _check_label(value: object, what: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a str")
    if not value or len(value) > _MAX_LABEL:
        raise ValueError(f"{what} must have 1 to {_MAX_LABEL} characters")


def _check_name(value: object, what: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a str")
    if not is_name(value):
        raise ValueError(f"{what} must be a single line of 1 to {MAX_NAME_LENGTH} characters")


def _check_optional_address(value: object, what: str) -> None:
    if value is not None and not is_address(value):
        raise ValueError(f"{what} must be None or an address")


def _check_size(value: object) -> None:
    if not is_int(value) or not 0 <= value <= MAX_EXPR_SIZE:  # type: ignore[operator]
        raise ValueError(f"size must be an integer from 0 to {MAX_EXPR_SIZE}")


@dataclass(frozen=True)
class VarRef:
    """A variable of a function, optionally one SSA version of it (``version`` -1: no SSA)."""

    identity: VarIdentity
    version: int = -1

    def __post_init__(self) -> None:
        if not is_identity(self.identity):
            raise ValueError("identity must be a (source type, index, storage) triple of integers")
        if not is_int(self.version) or not -1 <= self.version <= MAX_ADDRESS:
            raise ValueError("version must be -1 or a non-negative integer")


@dataclass(frozen=True)
class ILExpr:
    """One IL expression or statement.

    ``op`` is the operation name without the ``HLIL_`` prefix (``"SWITCH"``,
    ``"CMP_E"``, ``"VAR_SSA"``).  ``children`` holds ``(role, child)`` pairs in operand
    order (a list operand such as the cases of a switch contributes one pair per
    element, all with the same role).  ``var`` is the variable of a ``VAR``/``VAR_SSA``
    read and the destination of ``VAR_INIT``/``VAR_INIT_SSA``/``VAR_PHI``; ``sources``
    are the inputs of a ``VAR_PHI``; ``constant`` is the value of a ``CONST`` or
    ``CONST_PTR``.  ``size`` is the width in bytes (0 when unknown), ``address`` the
    address the expression came from and ``index`` its expression index, when known.
    """

    op: str
    children: Tuple[Tuple[str, "ILExpr"], ...] = ()
    size: int = 0
    address: Optional[int] = None
    var: Optional[VarRef] = None
    constant: Optional[int] = None
    sources: Tuple[VarRef, ...] = ()
    index: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.op, str):
            raise TypeError("op must be a str")
        if len(self.op) > _MAX_LABEL or not _OP_RE.match(self.op):
            raise ValueError(f"not an operation name: {self.op!r}")
        if not isinstance(self.children, tuple):
            raise TypeError("children must be a tuple")
        for entry in self.children:
            if not (isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[1], ILExpr)):
                raise TypeError("children must be (role, ILExpr) pairs")
            _check_label(entry[0], "a role")
        _check_size(self.size)
        _check_optional_address(self.address, "address")
        if self.var is not None and not isinstance(self.var, VarRef):
            raise TypeError("var must be a VarRef or None")
        if self.constant is not None and not is_value(self.constant):
            raise ValueError("constant must be None or a 64-bit integer")
        if not isinstance(self.sources, tuple) or not all(isinstance(item, VarRef) for item in self.sources):
            raise TypeError("sources must be a tuple of VarRef")
        _check_optional_address(self.index, "index")

    def first(self, role: str) -> Optional["ILExpr"]:
        """The first child with ``role``, or None."""
        for name, child in self.children:
            if name == role:
                return child
        return None

    def every(self, role: str) -> Tuple["ILExpr", ...]:
        """All children with ``role``, in operand order."""
        return tuple(child for name, child in self.children if name == role)


@dataclass(frozen=True)
class Observation:
    """One constant seen with the variable: its value, how it was used, its size and address."""

    value: int
    kind: str
    size: int = 0
    address: Optional[int] = None

    def __post_init__(self) -> None:
        if not is_value(self.value):
            raise ValueError("value must be a 64-bit integer")
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}")
        _check_size(self.size)
        _check_optional_address(self.address, "address")


@dataclass(frozen=True)
class Ignored:
    """A constant seen with the variable that is deliberately not used, and why."""

    value: int
    reason: str
    address: Optional[int] = None

    def __post_init__(self) -> None:
        if not is_value(self.value):
            raise ValueError("value must be a 64-bit integer")
        _check_name(self.reason, "reason")
        _check_optional_address(self.address, "address")


@dataclass(frozen=True)
class EnumMember:
    """A member of a planned enumeration.

    ``value`` is read the way the enumeration reads it (negative only in a signed one).
    ``count`` and ``kinds`` summarise the evidence; ``existing`` marks a member that an
    existing enumeration already had (its name is never changed).
    """

    name: str
    value: int
    count: int = 0
    kinds: Tuple[Tuple[str, int], ...] = ()
    existing: bool = False

    def __post_init__(self) -> None:
        _check_name(self.name, "name")
        if not is_value(self.value):
            raise ValueError("value must be a 64-bit integer")
        if not is_int(self.count) or self.count < 0:
            raise ValueError("count must be a non-negative integer")
        for entry in self.kinds:
            if not (isinstance(entry, tuple) and len(entry) == 2 and entry[0] in KINDS and is_int(entry[1])):
                raise ValueError("kinds must be (kind, count) pairs")
        if not isinstance(self.existing, bool):
            raise TypeError("existing must be a bool")


def describe_kinds(kinds: Tuple[Tuple[str, int], ...]) -> str:
    """``"switch case x2, comparison"``: a short summary of ``(kind, count)`` pairs."""
    parts = []
    for kind, count in kinds:
        label = KIND_LABELS.get(kind, kind)
        parts.append(f"{label} x{count}" if count > 1 else label)
    return ", ".join(parts)
