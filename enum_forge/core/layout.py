"""Enumeration width and signedness.

The width follows the variable: retyping a 4-byte variable with a 1-byte enumeration
would change what the decompiler shows, so a known variable width (1, 2, 4 or 8 bytes)
always wins.  Without one, the most common operand size of the observations is used,
and without that, 4 bytes (a C ``int``) unless a value needs 8.

Bit flags are unsigned.  Sequential values are signed when they include small negative
numbers (``-1``, ``-2``: the top bit set and the value close to zero when read signed);
large patterns with the top bit set (``0x80000000``, ``0xdeadbeef``) read better
unsigned unless the variable itself is signed.  A 1- or 2-byte variable of an unsigned
type stays unsigned even then: there "close to zero" covers a quarter of the range, and
bytes such as ``0xc3``, ``0xe8`` or ``0xff`` (opcodes, markers) are not negative
numbers.  Without negative values the variable's own signedness is kept, then
relational comparisons vote, then unsigned is chosen.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

from .classify import FLAGS
from .cluster import NATURAL_WIDTHS, fits, to_signed
from .errors import PlanError
from .model import is_int

__all__ = ("DEFAULT_WIDTH", "Layout", "choose_signedness", "choose_width", "is_small_negative")

DEFAULT_WIDTH = 4


@dataclass(frozen=True)
class Layout:
    """Width in bytes and signedness, with the reasons for both."""

    width: int
    signed: bool
    width_reason: str
    sign_reason: str

    @property
    def c_type(self) -> str:
        return f"{'int' if self.signed else 'uint'}{8 * self.width}_t"


def choose_width(var_width: int, sizes: Iterable[int], values: Sequence[int]) -> Tuple[int, str]:
    """``(width, reason)`` for the enumeration.

    Raises :class:`~.errors.PlanError` for a variable wider than 8 bytes or of an odd
    width, which no enumeration can replace.
    """
    if is_int(var_width) and var_width > 0:
        if var_width not in NATURAL_WIDTHS:
            raise PlanError(f"the variable is {var_width} bytes wide; an enumeration must be 1, 2, 4 or 8 bytes")
        return var_width, f"the variable is {var_width} byte{'s' if var_width != 1 else ''} wide"
    counted = Counter(size for size in sizes if is_int(size) and size in NATURAL_WIDTHS)
    if counted:
        size = max(counted.items(), key=lambda item: (item[1], item[0]))[0]
        return size, f"the constants are {size}-byte operands"
    if all(fits(value, DEFAULT_WIDTH) for value in values):
        return DEFAULT_WIDTH, "no operand size is known; 4 bytes like a C int"
    return 8, "no operand size is known and a value needs 8 bytes"


def is_small_negative(pattern: int, width: int) -> bool:
    """True when ``pattern`` read signed is a negative number close to zero (``-1``, ``-2``, ``-100``)."""
    bits = 8 * width
    value = to_signed(pattern, width)
    return value < 0 and value >= -(1 << min(16, bits - 2))


def choose_signedness(
    patterns: Sequence[int],
    width: int,
    *,
    kind: str,
    var_signed: Optional[bool] = None,
    signed_votes: int = 0,
    unsigned_votes: int = 0,
) -> Tuple[bool, str]:
    """``(signed, reason)`` for the enumeration (see the module documentation)."""
    if kind == FLAGS:
        return False, "bit flags are unsigned"
    high = [pattern for pattern in patterns if pattern >> (8 * width - 1)]
    if high:
        if var_signed is False and width <= 2:
            return False, "keeps the variable's unsigned type"
        if all(is_small_negative(pattern, width) for pattern in high):
            return True, "negative values such as -1 are observed"
        if var_signed is True:
            return True, "the variable is signed"
        return False, "values with the top bit set read best unsigned"
    if var_signed is not None:
        return bool(var_signed), f"keeps the variable's {'signed' if var_signed else 'unsigned'} type"
    if signed_votes > unsigned_votes:
        return True, "the variable is compared as a signed number"
    if unsigned_votes > signed_votes:
        return False, "the variable is compared as an unsigned number"
    return False, "no negative values are observed"
