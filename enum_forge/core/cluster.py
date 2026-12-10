"""Observations grouped by bit pattern at the enumeration's width.

The same constant can reach Enum Forge in several spellings: ``-1`` from a signed
comparison and ``0xffffffff`` from an unsigned one are the same 4-byte pattern.
:func:`cluster_observations` reduces every observation to its unsigned bit pattern at
the chosen width and merges the evidence of equal patterns.  Values that fit the width
neither as signed nor as unsigned numbers are dropped (and returned, so the caller can
say so).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .model import KINDS, Observation, is_int

__all__ = (
    "NATURAL_WIDTHS",
    "Clustering",
    "ValueCluster",
    "cluster_observations",
    "fits",
    "normalize",
    "to_signed",
    "width_mask",
)

NATURAL_WIDTHS = (1, 2, 4, 8)
_MAX_ADDRESSES = 16


def _check_width(width: int) -> int:
    if not is_int(width) or width not in NATURAL_WIDTHS:
        raise ValueError("width must be 1, 2, 4 or 8 bytes")
    return width


def width_mask(width: int) -> int:
    """``0xff`` for 1 byte, ``0xffff`` for 2, and so on."""
    return (1 << (8 * _check_width(width))) - 1


def fits(value: int, width: int) -> bool:
    """True when ``value`` is representable in ``width`` bytes as a signed or an unsigned number."""
    bits = 8 * _check_width(width)
    return is_int(value) and -(1 << (bits - 1)) <= value <= (1 << bits) - 1


def normalize(value: int, width: int) -> Optional[int]:
    """The unsigned bit pattern of ``value`` at ``width`` bytes, or None when it does not fit."""
    if not fits(value, width):
        return None
    return value & width_mask(width)


def to_signed(pattern: int, width: int) -> int:
    """``pattern`` (an unsigned ``width``-byte pattern) read as a two's complement number."""
    bits = 8 * _check_width(width)
    pattern &= (1 << bits) - 1
    return pattern - (1 << bits) if pattern >> (bits - 1) else pattern


@dataclass(frozen=True)
class ValueCluster:
    """Every observation of one bit pattern."""

    pattern: int
    count: int
    kinds: Tuple[Tuple[str, int], ...]
    """``(kind, count)`` pairs in :data:`~.model.KINDS` order."""
    addresses: Tuple[int, ...] = ()
    """Up to 16 addresses where the pattern was seen, ascending."""
    sizes: Tuple[int, ...] = ()
    """The operand sizes it was seen with, ascending (0 = unknown)."""

    def kind_count(self, kind: str) -> int:
        for name, count in self.kinds:
            if name == kind:
                return count
        return 0

    def has_any(self, kinds: Iterable[str]) -> bool:
        wanted = set(kinds)
        return any(name in wanted for name, _ in self.kinds)


@dataclass(frozen=True)
class Clustering:
    """Clusters ordered by pattern, and the observations that did not fit the width."""

    width: int
    clusters: Tuple[ValueCluster, ...]
    dropped: Tuple[Observation, ...] = ()

    @property
    def patterns(self) -> Tuple[int, ...]:
        return tuple(cluster.pattern for cluster in self.clusters)


def cluster_observations(observations: Sequence[Observation], width: int) -> Clustering:
    """Group ``observations`` by their bit pattern at ``width`` bytes."""
    _check_width(width)
    counts: Dict[int, Dict[str, int]] = {}
    addresses: Dict[int, set] = {}
    sizes: Dict[int, set] = {}
    dropped: List[Observation] = []
    for observation in observations:
        if not isinstance(observation, Observation):
            raise TypeError("observations must be Observation objects")
        pattern = normalize(observation.value, width)
        if pattern is None:
            dropped.append(observation)
            continue
        kinds = counts.setdefault(pattern, {})
        kinds[observation.kind] = kinds.get(observation.kind, 0) + 1
        if observation.address is not None:
            addresses.setdefault(pattern, set()).add(observation.address)
        sizes.setdefault(pattern, set()).add(observation.size)
    clusters = []
    for pattern in sorted(counts):
        kinds = counts[pattern]
        clusters.append(
            ValueCluster(
                pattern,
                sum(kinds.values()),
                tuple((kind, kinds[kind]) for kind in KINDS if kind in kinds),
                tuple(sorted(addresses.get(pattern, ())))[:_MAX_ADDRESSES],
                tuple(sorted(sizes.get(pattern, ()))),
            )
        )
    return Clustering(width, tuple(clusters), tuple(dropped))
