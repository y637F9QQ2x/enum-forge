"""Bit flags or sequential values?

The decision reads the clustered evidence (:class:`~.cluster.ValueCluster`):

* Bit tests, sets and clears (``x & K``, ``x | K``, ``x & ~K``) make the values bit
  flags, as long as every other observed value is a single bit or a union of tested
  masks (``x == 5`` next to ``x & 1`` and ``x & 4``).  When unrelated discrete values
  appear too, the more frequent kind of evidence wins, and switch cases count first.
* Otherwise switch cases make the values sequential: a switch picks one value.
* Values compared or assigned one by one are flags only when they are at least three
  distinct single bits spread sparsely (``0x10``, ``0x20``, ``0x40``); dense or
  arbitrary values (``1``, ``2``, ``3`` or ``7``, ``0x51``, ``0x100``) are sequential.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

from .cluster import ValueCluster
from .model import BIT_KINDS, KIND_CASE, KIND_EQUAL, KIND_LABELS, KIND_PLURALS, KINDS, is_int

__all__ = (
    "ENUM_KINDS",
    "FLAGS",
    "SEQUENTIAL",
    "Classification",
    "classify",
    "density",
    "is_single_bit",
    "is_union_of",
)

FLAGS = "flags"
SEQUENTIAL = "sequential"
ENUM_KINDS = (SEQUENTIAL, FLAGS)
_SPARSE = 0.5


@dataclass(frozen=True)
class Classification:
    """The kind of enumeration and the reasons for it, in plain words."""

    kind: str
    reasons: Tuple[str, ...]

    def __post_init__(self) -> None:
        if self.kind not in ENUM_KINDS:
            raise ValueError(f"kind must be one of {', '.join(ENUM_KINDS)}")

    @property
    def reason(self) -> str:
        return "; ".join(self.reasons)


def is_single_bit(value: int) -> bool:
    """True for positive powers of two."""
    return is_int(value) and value > 0 and value & (value - 1) == 0


def is_union_of(value: int, atoms: Sequence[int]) -> bool:
    """True when ``value`` is a non-empty union of whole ``atoms``.

    Every atom is either entirely inside ``value`` or entirely outside it, and the atoms
    inside cover all of ``value``'s bits.
    """
    if not is_int(value) or value <= 0:
        return False
    covered = 0
    for atom in atoms:
        if atom <= 0:
            continue
        inside = value & atom
        if inside == atom:
            covered |= atom
        elif inside:
            return False
    return covered == value


def density(values: Sequence[int]) -> float:
    """``len(values) / (max - min + 1)`` for distinct values; 1.0 for fewer than two."""
    distinct = sorted(set(values))
    if len(distinct) < 2:
        return 1.0
    return len(distinct) / (distinct[-1] - distinct[0] + 1)


def _count(clusters: Sequence[ValueCluster], kinds: Sequence[str]) -> int:
    return sum(cluster.kind_count(kind) for cluster in clusters for kind in kinds)


def _plural(count: int, kind: str) -> str:
    return f"{count} {KIND_PLURALS[kind] if count != 1 else KIND_LABELS[kind]}"


def _evidence(clusters: Sequence[ValueCluster], kinds: Sequence[str]) -> str:
    parts = [_plural(_count(clusters, [kind]), kind) for kind in kinds if _count(clusters, [kind])]
    return ", ".join(parts)


def classify(clusters: Sequence[ValueCluster]) -> Classification:
    """Decide between :data:`FLAGS` and :data:`SEQUENTIAL` for the clustered evidence."""
    for cluster in clusters:
        if not isinstance(cluster, ValueCluster):
            raise TypeError("clusters must be ValueCluster objects")
    nonzero = [cluster for cluster in clusters if cluster.pattern]
    if not nonzero:
        return Classification(SEQUENTIAL, ("only the value 0 was observed",))
    bit_kinds = [kind for kind in KINDS if kind in BIT_KINDS]
    bits = _count(clusters, bit_kinds)
    discrete = _count(clusters, [KIND_CASE, KIND_EQUAL])
    cases = _count(clusters, [KIND_CASE])
    if bits:
        atoms = [cluster.pattern for cluster in nonzero if cluster.has_any(BIT_KINDS)]
        others = [cluster.pattern for cluster in nonzero if not cluster.has_any(BIT_KINDS)]
        evidence = _evidence(clusters, bit_kinds)
        if all(is_single_bit(value) or is_union_of(value, atoms) for value in others):
            reasons = [f"the variable is used with bit masks: {evidence}"]
            if others:
                reasons.append("the other values are single bits or combinations of the masks")
            return Classification(FLAGS, tuple(reasons))
        if cases and cases >= bits:
            return Classification(SEQUENTIAL, (f"{_plural(cases, KIND_CASE)} outweigh the bit masks: {evidence}",))
        if bits >= discrete:
            return Classification(FLAGS, (f"the bit masks outweigh the discrete values: {evidence}",))
        return Classification(SEQUENTIAL, (f"the discrete values outweigh the bit masks: {evidence}",))
    if cases:
        return Classification(SEQUENTIAL, (f"the values are {_plural(cases, KIND_CASE)}",))
    patterns = [cluster.pattern for cluster in nonzero]
    if len(patterns) >= 3 and all(is_single_bit(value) for value in patterns) and density(patterns) < _SPARSE:
        return Classification(FLAGS, ("the values are distinct single bits",))
    return Classification(SEQUENTIAL, ("the values are used as discrete values",))
