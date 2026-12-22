"""Adding observed values to an existing enumeration without renaming its members.

The existing enumeration is authoritative: its width, its signedness and every one of
its members stay exactly as they are, including members whose names the user chose.
A proposed member whose value (as a bit pattern at the existing width) already has a
member is dropped in favour of that member; the others are appended, renamed with a
``_2``, ``_3``, ... suffix when their name is taken.  Values that do not fit the
existing width are skipped and reported.  An existing member whose own value does not
fit the existing width keeps that value as it is, matches no proposed value, and is
reported in :attr:`MergeResult.unfit`.

Binary Ninja reports members declared without a value (C's implicit numbering) with
the value None; :func:`resolve_implicit_values` numbers them the way C does.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import AbstractSet, Dict, List, Optional, Sequence, Tuple

from .cluster import NATURAL_WIDTHS, normalize, to_signed
from .model import KINDS, MAX_NAME_LENGTH, MAX_VALUE, EnumMember, is_int, is_name, is_value
from .naming import unique_name

__all__ = ("ExistingEnum", "MergeResult", "merge_members", "resolve_implicit_values")


@dataclass(frozen=True)
class ExistingEnum:
    """An enumeration that already exists: name, width, signedness and ``(name, value or None)`` members.

    The name may be qualified (``Foo::Color``): it is the name the file already uses.
    Names (of the enumeration and of its members) must be single lines of 1 to
    :data:`~.model.MAX_NAME_LENGTH` characters, as everywhere else in the core.
    """

    name: str
    width: int
    signed: bool
    members: Tuple[Tuple[str, Optional[int]], ...] = ()

    def __post_init__(self) -> None:
        if not is_name(self.name):
            raise ValueError(f"name must be a single line of 1 to {MAX_NAME_LENGTH} characters")
        if not is_int(self.width) or self.width not in NATURAL_WIDTHS:
            raise ValueError("width must be 1, 2, 4 or 8 bytes")
        if not isinstance(self.signed, bool):
            raise TypeError("signed must be a bool")
        if not isinstance(self.members, tuple):
            raise TypeError("members must be a tuple of (name, value) pairs")
        for entry in self.members:
            if not (isinstance(entry, tuple) and len(entry) == 2 and is_name(entry[0])):
                raise ValueError(f"members must be (name, value) pairs whose names are single lines of 1 to {MAX_NAME_LENGTH} characters")
            if entry[1] is not None and not is_value(entry[1]):
                raise ValueError("member values must be None or 64-bit integers")

    @property
    def names(self) -> frozenset:
        return frozenset(name for name, _ in self.members)


def resolve_implicit_values(members: Sequence[Tuple[str, Optional[int]]]) -> Tuple[Tuple[str, int], ...]:
    """``members`` with every None value replaced by the previous value plus one (0 first), as in C."""
    resolved: List[Tuple[str, int]] = []
    following = 0
    for name, value in members:
        actual = following if value is None else value
        resolved.append((name, actual))
        following = actual + 1
    return tuple(resolved)


@dataclass(frozen=True)
class MergeResult:
    """The enumeration after the merge and what happened to every proposed member."""

    name: str
    width: int
    signed: bool
    members: Tuple[EnumMember, ...]
    """The existing members (unchanged, ``existing=True``) followed by the additions."""
    additions: Tuple[EnumMember, ...]
    kept: Tuple[Tuple[str, str], ...] = ()
    """``(existing name, proposed name)`` for values that already had a member."""
    skipped: Tuple[EnumMember, ...] = ()
    """Proposed members whose values do not fit the existing width."""
    renamed: Tuple[Tuple[str, str], ...] = ()
    """``(proposed name, name used)`` for additions whose name was taken."""
    unfit: Tuple[EnumMember, ...] = ()
    """Existing members whose own values do not fit the existing width (unchanged, matched with nothing)."""


def _merge_kinds(a: Tuple[Tuple[str, int], ...], b: Tuple[Tuple[str, int], ...]) -> Tuple[Tuple[str, int], ...]:
    counts: Dict[str, int] = {}
    for kind, count in a + b:
        counts[kind] = counts.get(kind, 0) + count
    return tuple((kind, counts[kind]) for kind in KINDS if kind in counts)


def merge_members(
    existing: ExistingEnum, proposed: Sequence[EnumMember], *, taken: AbstractSet[str] = frozenset()
) -> MergeResult:
    """Merge ``proposed`` members into ``existing`` (see the module documentation).

    ``taken`` are names used elsewhere (members of other enumerations) that additions
    must avoid as well.  The evidence of a proposed member that matches an existing one
    is added to that member, so a preview can show it.
    """
    if not isinstance(existing, ExistingEnum):
        raise TypeError("existing must be an ExistingEnum")
    current: List[EnumMember] = []
    by_pattern: Dict[int, int] = {}
    used = set()
    unfit: List[EnumMember] = []
    for name, value in resolve_implicit_values(existing.members):
        if not is_value(value):
            value &= MAX_VALUE  # an implicit value past the 64-bit range wraps, as a 64-bit counter does
        pattern = normalize(value, existing.width)
        used.add(name)
        if pattern is None:
            # Never masked into another value: shown as it is and never matched with a proposal.
            member = EnumMember(name, value, existing=True)
            unfit.append(member)
            current.append(member)
            continue
        shown = to_signed(pattern, existing.width) if existing.signed else pattern
        by_pattern.setdefault(pattern, len(current))
        current.append(EnumMember(name, shown, existing=True))
    kept: List[Tuple[str, str]] = []
    skipped: List[EnumMember] = []
    renamed: List[Tuple[str, str]] = []
    for member in proposed:
        if not isinstance(member, EnumMember):
            raise TypeError("proposed members must be EnumMember objects")
        pattern = normalize(member.value, existing.width)
        if pattern is None:
            skipped.append(member)
            continue
        if pattern in by_pattern:
            index = by_pattern[pattern]
            match = current[index]
            current[index] = replace(match, count=match.count + member.count, kinds=_merge_kinds(match.kinds, member.kinds))
            if match.existing:
                kept.append((match.name, member.name))
            continue
        name = unique_name(member.name, used, taken)
        if name != member.name:
            renamed.append((member.name, name))
        shown = to_signed(pattern, existing.width) if existing.signed else pattern
        used.add(name)
        by_pattern[pattern] = len(current)
        current.append(EnumMember(name, shown, member.count, member.kinds))
    return MergeResult(
        existing.name,
        existing.width,
        existing.signed,
        tuple(current),
        tuple(member for member in current if not member.existing),
        tuple(kept),
        tuple(skipped),
        tuple(renamed),
        tuple(unfit),
    )
