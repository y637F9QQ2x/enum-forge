"""The constants a variable is switched on, compared with, bit-tested against or assigned.

Everything here reads :class:`~.model.ILExpr` trees (High Level IL converted by the
adapter, normally its SSA form) and yields plain :class:`~.model.Observation` values:

=========================  ====================================================
IL shape                   observation
=========================  ====================================================
``switch (x)`` / ``case``  every case value (``case``)
``x == K``, ``x != K``     ``K`` (``equal``)
``x & K``                  ``K`` (``bit_test``) when ``K`` keeps at most half of
                           the bits or is a low run of ones (``0x1ffff``);
                           ``~K`` (``bit_clear``) when it keeps more
``(x & M) == K``           ``K`` (``bit_test``) besides ``M`` itself; with a
                           truncation mask (``(x & 0xff) == K``, the same as
                           ``x.b == K``) ``K`` (``equal``)
``TEST_BIT(x, n)``         ``1 << n`` (``bit_test``)
``x | K``                  ``K`` (``bit_set``)
``x = K``                  ``K`` (``assign``)
=========================  ====================================================

Zero-extensions, sign-extensions and low-part casts around ``x`` or ``K`` are looked
through.  ``x & 0xff``-style truncation masks (and masks of zero or all ones) are
reported as ignored instead of being counted as bit tests.

Copies are followed: with SSA trees, the SSA versions connected to the variable by
copies (``y#1 = x#0``) and phi functions count as the variable; without SSA, whole
variables connected by copies do.  Relational comparisons (``x < 5``) contribute no
values but vote on signedness.

Every walk is iterative and bounded.  A caller that runs in a cancellable task passes
``should_stop``: it is polled every :data:`~.iltree.POLL_INTERVAL` nodes, and the walk
ends early (the result is then marked ``truncated`` where it has that flag) once it
returns True.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, Iterable, Iterator, List, Optional, Set, Tuple

from .iltree import POLL_INTERVAL
from .model import (
    KIND_ASSIGN,
    KIND_BIT_CLEAR,
    KIND_BIT_SET,
    KIND_BIT_TEST,
    KIND_CASE,
    KIND_EQUAL,
    KINDS,
    ILExpr,
    Ignored,
    Observation,
    VarIdentity,
    VarRef,
    is_identity,
    is_int,
)

__all__ = (
    "CAST_OPS",
    "CONST_OPS",
    "MAX_ALIASES",
    "MAX_OBSERVATIONS",
    "NESTED_ROLES",
    "TRUNCATION_MASKS",
    "VAR_OPS",
    "Candidate",
    "Collection",
    "Site",
    "aliases_of",
    "collect_observations",
    "constant_of",
    "copy_edges",
    "enclosing_switch",
    "line_candidates",
    "rank_candidates",
    "sites",
    "strip_casts",
    "var_of",
    "variables_in",
    "walk",
)

CAST_OPS = frozenset({"ZX", "SX", "LOW_PART"})
CONST_OPS = frozenset({"CONST", "CONST_PTR"})
VAR_OPS = frozenset({"VAR", "VAR_SSA"})
EQUALITY_OPS = frozenset({"CMP_E", "CMP_NE"})
SIGNED_OPS = frozenset({"CMP_SLT", "CMP_SLE", "CMP_SGE", "CMP_SGT"})
UNSIGNED_OPS = frozenset({"CMP_ULT", "CMP_ULE", "CMP_UGE", "CMP_UGT"})
INIT_OPS = frozenset({"VAR_INIT", "VAR_INIT_SSA"})
NESTED_ROLES = frozenset({"body", "true", "false", "default", "cases"})
"""Roles holding nested statements, which a line (shallow) walk does not enter."""
TRUNCATION_MASKS = frozenset({0xFF, 0xFFFF, 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF})
MAX_ALIASES = 256
"""Most SSA versions (or variables) followed through copies."""
MAX_OBSERVATIONS = 100_000
"""Most observations collected for one variable."""
_MAX_CAST_DEPTH = 32
_MAX_WALK = 10_000_000
"""Most nodes one :func:`walk` visits: the largest tree :class:`~.iltree.TreeLimits` allows.

A walk this cap ends early marks the :class:`_StopCheck` it was given as capped (not as
stopped, so later walks still read up to their own cap), and the result of
:func:`aliases_of` or :func:`collect_observations` is marked ``truncated``."""
_HINT_SIGNED = "signed"
_HINT_UNSIGNED = "unsigned"
_ShouldStop = Optional[Callable[[], Any]]
"""``should_stop()`` returns True once a walk should end (a cancelled task)."""


# ------------------------------------------------------------------ helpers


def _stop_requested(should_stop: Callable[[], Any]) -> bool:
    """What ``should_stop()`` says; a callback that raises counts as a request to stop."""
    try:
        return bool(should_stop())
    except Exception:
        return True


class _StopCheck:
    """``should_stop`` for several walks in a row: remembers a request to stop, so every later walk ends too.

    ``capped`` is set separately when :data:`_MAX_WALK` ended a walk: that is no request
    to stop, so it does not end the later walks, but the result was still cut short.
    """

    __slots__ = ("_should_stop", "stopped", "capped")

    def __init__(self, should_stop: _ShouldStop) -> None:
        self._should_stop = should_stop
        self.stopped = False
        self.capped = False

    @property
    def cut_short(self) -> bool:
        """A request to stop or a walk cap ended at least one walk."""
        return self.stopped or self.capped

    def __call__(self) -> bool:
        if not self.stopped and self._should_stop is not None:
            self.stopped = _stop_requested(self._should_stop)
        return self.stopped


def strip_casts(expr: Optional[ILExpr]) -> Optional[ILExpr]:
    """``expr`` without the zero/sign-extensions and low-part casts around it (None for anything but an ILExpr)."""
    for _ in range(_MAX_CAST_DEPTH):
        if not isinstance(expr, ILExpr):
            return None
        if expr.op not in CAST_OPS:
            return expr
        expr = expr.first("src")
    return expr


def constant_of(expr: Optional[ILExpr]) -> Optional[int]:
    """The value of a (cast) ``CONST``/``CONST_PTR`` expression, or None."""
    expr = strip_casts(expr)
    if expr is None or expr.op not in CONST_OPS:
        return None
    return expr.constant


def var_of(expr: Optional[ILExpr]) -> Optional[VarRef]:
    """The variable a (cast) ``VAR``/``VAR_SSA`` expression reads, or None."""
    expr = strip_casts(expr)
    if expr is None or expr.op not in VAR_OPS:
        return None
    return expr.var


def _direct_var(expr: Optional[ILExpr]) -> Optional[VarRef]:
    """The variable of an assignment destination (no casts there)."""
    if expr is None or expr.op not in VAR_OPS:
        return None
    return expr.var


def _size(*exprs: Optional[ILExpr]) -> int:
    for expr in exprs:
        if expr is not None and expr.size:
            return expr.size
    return 0


def _bits_for(size: int, constant: int) -> int:
    """The bit width a mask is read at: the operand size, else the natural width of the constant."""
    if 1 <= size <= 8:
        return 8 * size
    if constant < 0:
        return 64
    for bits in (8, 16, 32):
        if constant < (1 << bits):
            return bits
    return 64


def walk(
    root: ILExpr, *, shallow: bool = False, should_stop: _ShouldStop = None
) -> Iterator[Tuple[ILExpr, Optional[int]]]:
    """Every node of ``root`` in pre-order, with the nearest known address.

    With ``shallow`` the nested statements of control statements (bodies, branches and
    cases) are not entered: the walk covers one line.  ``should_stop`` (when given) is
    called after every :data:`~.iltree.POLL_INTERVAL` nodes; the walk ends as soon as
    it returns True (or raises).  At most :data:`_MAX_WALK` nodes are visited; when that
    cap ends the walk and ``should_stop`` is a :class:`_StopCheck`, it is marked capped
    so the caller's result says that part of ``root`` was not read.
    """
    if not isinstance(root, ILExpr):
        raise TypeError("root must be an ILExpr")
    stack: List[Tuple[ILExpr, Optional[int]]] = [(root, root.address)]
    count = 0
    while stack:
        if count >= _MAX_WALK:
            if isinstance(should_stop, _StopCheck):
                should_stop.capped = True
            return
        if should_stop is not None and count and count % POLL_INTERVAL == 0 and _stop_requested(should_stop):
            return
        node, inherited = stack.pop()
        here = node.address if node.address is not None else inherited
        count += 1
        yield node, here
        for role, child in reversed(node.children):
            if shallow and role in NESTED_ROLES:
                continue
            stack.append((child, here))


# -------------------------------------------------------------------- sites


@dataclass(frozen=True)
class Site:
    """One piece of evidence about the variable ``var``.

    Exactly one of ``observation`` (a constant), ``hint`` (``"signed"`` or
    ``"unsigned"``, from a relational comparison) and ``ignored`` is set.
    """

    var: VarRef
    observation: Optional[Observation] = None
    hint: str = ""
    ignored: Optional[Ignored] = None


def _var_and_constant(node: ILExpr) -> Optional[Tuple[VarRef, int, int]]:
    """``(variable, constant, size)`` of a binary node with a variable on one side and a constant on the other."""
    left, right = node.first("left"), node.first("right")
    for a, b in ((left, right), (right, left)):
        ref, constant = var_of(a), constant_of(b)
        if ref is not None and constant is not None:
            return ref, constant, _size(node, strip_casts(a), a)
    return None


def _switch_sites(node: ILExpr, address: Optional[int]) -> Iterator[Site]:
    condition = node.first("condition")
    ref = var_of(condition)
    if ref is None:
        return
    size = _size(strip_casts(condition), condition)
    for case in node.every("cases"):
        if case.op != "CASE":
            continue
        where = case.address if case.address is not None else address
        for value in case.every("values"):
            constant = constant_of(value)
            if constant is not None:
                at = value.address if value.address is not None else where
                yield Site(ref, Observation(constant, KIND_CASE, _size(strip_casts(value)) or size, at))


def _equality_sites(node: ILExpr, address: Optional[int]) -> Iterator[Site]:
    left, right = node.first("left"), node.first("right")
    for a, b in ((left, right), (right, left)):
        ref, constant = var_of(a), constant_of(b)
        if ref is not None and constant is not None:
            yield Site(ref, Observation(constant, KIND_EQUAL, _size(strip_casts(b), strip_casts(a), a), address))
            return
    for a, b in ((left, right), (right, left)):
        masked = strip_casts(a)
        constant = constant_of(b)
        if masked is None or masked.op != "AND" or constant is None:
            continue
        parts = _var_and_constant(masked)
        if parts is None:
            continue
        ref, mask, size = parts
        full = (1 << _bits_for(size, mask)) - 1
        mask &= full
        value = constant & full
        if mask == full or mask in TRUNCATION_MASKS:
            # (x & 0xff) == K compares the low part of x, like x.b == K: K is a discrete
            # value (the AND site reports the truncation mask as ignored).
            if not value & ~mask:
                yield Site(ref, Observation(value, KIND_EQUAL, size, address))
            return
        # (x & M) == K names the pattern K inside the field M; M itself is an AND site.
        if value not in (0, mask) and not value & ~mask:
            yield Site(ref, Observation(value, KIND_BIT_TEST, size, address))
        return


def _relational_sites(node: ILExpr, hint: str) -> Iterator[Site]:
    for side in (node.first("left"), node.first("right")):
        ref = var_of(side)
        if ref is not None:
            yield Site(ref, hint=hint)


def _and_sites(node: ILExpr, address: Optional[int]) -> Iterator[Site]:
    parts = _var_and_constant(node)
    if parts is None:
        return
    ref, constant, size = parts
    bits = _bits_for(size, constant)
    full = (1 << bits) - 1
    mask = constant & full
    if mask == 0:
        yield Site(ref, ignored=Ignored(mask, "AND with 0 clears every bit", address))
    elif mask == full or mask in TRUNCATION_MASKS:
        yield Site(ref, ignored=Ignored(mask, f"{mask:#x} is a truncation mask, not a bit test", address))
    elif bin(mask).count("1") * 2 > bits and mask & (mask + 1):
        # Keeps most bits: it clears the others.  (A low run of ones such as 0x1ffff keeps
        # a field instead, and is a mask in its own right.)
        yield Site(ref, Observation(~mask & full, KIND_BIT_CLEAR, size, address))
    else:
        yield Site(ref, Observation(mask, KIND_BIT_TEST, size, address))


def _or_sites(node: ILExpr, address: Optional[int]) -> Iterator[Site]:
    parts = _var_and_constant(node)
    if parts is None:
        return
    ref, constant, size = parts
    full = (1 << _bits_for(size, constant)) - 1
    mask = constant & full
    if mask in (0, full):
        yield Site(ref, ignored=Ignored(mask, f"OR with {mask:#x} sets no individual flag", address))
    else:
        yield Site(ref, Observation(mask, KIND_BIT_SET, size, address))


def _test_bit_sites(node: ILExpr, address: Optional[int]) -> Iterator[Site]:
    ref = var_of(node.first("left"))
    bit = constant_of(node.first("right"))
    if ref is None or bit is None:
        return
    size = _size(strip_casts(node.first("left")))
    limit = 8 * size if 1 <= size <= 8 else 64
    if 0 <= bit < limit:
        yield Site(ref, Observation(1 << bit, KIND_BIT_TEST, size, address))
    else:
        yield Site(ref, ignored=Ignored(bit, f"bit index {bit} is out of range", address))


def _assign_sites(node: ILExpr, address: Optional[int]) -> Iterator[Site]:
    src = node.first("src")
    ref = node.var if node.op in INIT_OPS else _direct_var(node.first("dest"))
    constant = constant_of(src)
    if ref is not None and constant is not None:
        yield Site(ref, Observation(constant, KIND_ASSIGN, _size(strip_casts(src), src, node.first("dest")), address))


def _node_sites(node: ILExpr, address: Optional[int]) -> Iterator[Site]:
    op = node.op
    if op == "SWITCH":
        yield from _switch_sites(node, address)
    elif op in EQUALITY_OPS:
        yield from _equality_sites(node, address)
    elif op in SIGNED_OPS:
        yield from _relational_sites(node, _HINT_SIGNED)
    elif op in UNSIGNED_OPS:
        yield from _relational_sites(node, _HINT_UNSIGNED)
    elif op == "AND":
        yield from _and_sites(node, address)
    elif op == "OR":
        yield from _or_sites(node, address)
    elif op == "TEST_BIT":
        yield from _test_bit_sites(node, address)
    elif op == "ASSIGN" or op in INIT_OPS:
        yield from _assign_sites(node, address)


def sites(root: ILExpr, *, shallow: bool = False, should_stop: _ShouldStop = None) -> Iterator[Site]:
    """Every piece of evidence in ``root``, for any variable, in walk order (see :func:`walk` for ``should_stop``)."""
    for node, address in walk(root, shallow=shallow, should_stop=should_stop):
        yield from _node_sites(node, address)


# ------------------------------------------------------------------- copies


def copy_edges(root: ILExpr, *, should_stop: _ShouldStop = None) -> Iterator[Tuple[VarRef, VarRef]]:
    """``(destination, source)`` of every copy: ``y = x``, ``y#1 = x#0``, ``y#2 = phi(x#0, y#1)``."""
    for node, _ in walk(root, should_stop=should_stop):
        if node.op in INIT_OPS:
            source = var_of(node.first("src"))
            if node.var is not None and source is not None:
                yield node.var, source
        elif node.op == "ASSIGN":
            dest, source = _direct_var(node.first("dest")), var_of(node.first("src"))
            if dest is not None and source is not None:
                yield dest, source
        elif node.op == "VAR_PHI" and node.var is not None:
            for source in node.sources:
                yield node.var, source


def variables_in(root: ILExpr, *, shallow: bool = False, should_stop: _ShouldStop = None) -> Tuple[VarRef, ...]:
    """Every variable reference in ``root`` (reads, initialisations, phi functions), first seen first."""
    seen: Dict[VarRef, None] = {}
    for node, _ in walk(root, shallow=shallow, should_stop=should_stop):
        if node.var is not None:
            seen.setdefault(node.var, None)
        for source in node.sources:
            seen.setdefault(source, None)
    return tuple(seen)


def aliases_of(
    root: ILExpr,
    target: VarIdentity,
    *,
    follow_copies: bool = True,
    limit: int = MAX_ALIASES,
    should_stop: _ShouldStop = None,
) -> Tuple[frozenset, bool]:
    """``(references, truncated)``: the references that stand for ``target``.

    These are every reference with the target's identity (any SSA version) plus, with
    ``follow_copies``, everything connected to them by copies, found breadth-first.  At
    most ``limit`` references are added through copies (the target's own references do
    not count towards it); ``truncated`` says whether the limit, or a request to stop
    (see :func:`walk`), cut the search short.
    """
    if not is_identity(target):
        raise ValueError("target must be a (source type, index, storage) triple of integers")
    found, truncated, _ = _follow_aliases(root, target, follow_copies, limit, _StopCheck(should_stop))
    return found, truncated


def _follow_aliases(
    root: ILExpr, target: VarIdentity, follow_copies: bool, limit: int, stop: _StopCheck
) -> Tuple[frozenset, bool, bool]:
    """``(references, truncated, limit_hit)`` for :func:`aliases_of`.

    ``stop`` is used for every walk, so a walk cap or a request to stop marks it (and the
    caller sees it); ``limit_hit`` is set only when ``limit`` cut the copies short.
    """
    seeds = [ref for ref in variables_in(root, should_stop=stop) if ref.identity == target]
    seeds.append(VarRef(target))
    found: Dict[VarRef, None] = dict.fromkeys(seeds)
    if not follow_copies:
        return frozenset(found), stop.cut_short, False
    graph: Dict[VarRef, List[VarRef]] = {}
    for dest, source in copy_edges(root, should_stop=stop):
        graph.setdefault(dest, []).append(source)
        graph.setdefault(source, []).append(dest)
    queue: Deque[VarRef] = deque(found)
    added = 0
    limit_hit = False
    while queue:
        current = queue.popleft()
        for neighbour in graph.get(current, ()):
            if neighbour in found:
                continue
            if added >= limit:
                limit_hit = True
                queue.clear()
                break
            found[neighbour] = None
            added += 1
            queue.append(neighbour)
    return frozenset(found), limit_hit or stop.cut_short, limit_hit


# --------------------------------------------------------------- collection


@dataclass(frozen=True)
class Collection:
    """What :func:`collect_observations` found for one variable."""

    target: VarIdentity
    observations: Tuple[Observation, ...]
    copies: frozenset
    """Identities of the other variables followed through copies."""
    signed_votes: int = 0
    unsigned_votes: int = 0
    ignored: Tuple[Ignored, ...] = ()
    truncated: bool = False
    ignored_truncated: bool = False
    """More constants were ignored than ``ignored`` holds (its counts are lower bounds)."""
    aliases_capped: bool = False
    """The copies followed reached :data:`MAX_ALIASES`; copies beyond it were not read (sets ``truncated``)."""
    observations_capped: bool = False
    """The observations reached ``max_observations``; later ones were not kept (sets ``truncated``)."""

    def kind_counts(self) -> Tuple[Tuple[str, int], ...]:
        """``(kind, count)`` for every kind observed, in :data:`~.model.KINDS` order."""
        counts = {kind: 0 for kind in KINDS}
        for observation in self.observations:
            counts[observation.kind] += 1
        return tuple((kind, count) for kind, count in counts.items() if count)


def collect_observations(
    root: Optional[ILExpr],
    target: VarIdentity,
    *,
    follow_copies: bool = True,
    max_observations: int = MAX_OBSERVATIONS,
    should_stop: _ShouldStop = None,
) -> Collection:
    """The observations about ``target`` (and its copies) anywhere in ``root``.

    ``should_stop`` (see :func:`walk`) can end the walks early; the collection then
    holds what was found so far and is marked ``truncated``.
    """
    if not is_identity(target):
        raise ValueError("target must be a (source type, index, storage) triple of integers")
    if not is_int(max_observations) or max_observations < 0:
        raise ValueError("max_observations must be a non-negative integer")
    if root is None:
        return Collection(target, (), frozenset())
    stop = _StopCheck(should_stop)
    # The same stop for every walk: a walk cap or a stop in the alias search marks it too.
    references, truncated, aliases_capped = _follow_aliases(root, target, follow_copies, MAX_ALIASES, stop)
    observations: List[Observation] = []
    ignored: List[Ignored] = []
    ignored_truncated = False
    observations_capped = False
    signed = unsigned = 0
    for site in sites(root, should_stop=stop):
        if site.var not in references:
            continue
        if site.observation is not None:
            if len(observations) >= max_observations:
                truncated = observations_capped = True
                break
            observations.append(site.observation)
        elif site.ignored is not None:
            if len(ignored) < max_observations:
                ignored.append(site.ignored)
            else:
                ignored_truncated = True
        elif site.hint == _HINT_SIGNED:
            signed += 1
        else:
            unsigned += 1
    copies = frozenset(ref.identity for ref in references) - {target}
    truncated = truncated or stop.cut_short
    return Collection(
        target,
        tuple(observations),
        copies,
        signed,
        unsigned,
        tuple(ignored),
        truncated,
        ignored_truncated,
        aliases_capped,
        observations_capped,
    )


@dataclass(frozen=True)
class Candidate:
    """A variable with evidence, for choosing which one to forge an enumeration from."""

    identity: VarIdentity
    observations: int
    values: int
    """Distinct constants, assignments not counted."""
    kinds: Tuple[Tuple[str, int], ...]


def rank_candidates(root: Optional[ILExpr], *, should_stop: _ShouldStop = None) -> Tuple[Candidate, ...]:
    """The variables of ``root`` that have evidence, the most promising first.

    Variables are ordered by the number of distinct constants they are compared with
    (assignments do not count), then by the number of observations.  Copies are not
    followed here.  ``should_stop`` (see :func:`walk`) can end the walk early; the
    ranking then covers the part of ``root`` that was read.
    """
    if root is None:
        return ()
    counts: Dict[VarIdentity, Dict[str, int]] = {}
    values: Dict[VarIdentity, Set[int]] = {}
    for site in sites(root, should_stop=should_stop):
        if site.observation is None:
            continue
        identity = site.var.identity
        kinds = counts.setdefault(identity, {})
        kinds[site.observation.kind] = kinds.get(site.observation.kind, 0) + 1
        bucket = values.setdefault(identity, set())
        if site.observation.kind != KIND_ASSIGN:
            bucket.add(site.observation.value)
    ranked = [
        Candidate(
            identity,
            sum(kinds.values()),
            len(values[identity]),
            tuple((kind, kinds[kind]) for kind in KINDS if kind in kinds),
        )
        for identity, kinds in counts.items()
    ]
    ranked.sort(key=lambda item: (-item.values, -item.observations, item.identity))
    return tuple(ranked)


def enclosing_switch(root: Optional[ILExpr], case: ILExpr) -> Optional[ILExpr]:
    """The ``SWITCH`` of ``root`` that has ``case`` among its cases (matched by expression index or identity)."""
    if not isinstance(case, ILExpr):
        raise TypeError("case must be an ILExpr")
    if root is None:
        return None
    for node, _ in walk(root):
        if node.op != "SWITCH":
            continue
        for item in node.every("cases"):
            if item is case or (case.index is not None and item.index == case.index):
                return node
    return None


def _unique(identities: Iterable[VarIdentity]) -> Tuple[VarIdentity, ...]:
    return tuple(dict.fromkeys(identities))


def line_candidates(line: ILExpr, root: Optional[ILExpr] = None) -> Tuple[VarIdentity, ...]:
    """The variables a line is about, the most likely first.

    For a ``case`` line, the variable of the switch it belongs to (looked up in
    ``root``, the function's tree in the same IL form).  Otherwise the variables with
    evidence on the line itself (nested statements excluded), and failing that every
    variable the line uses.
    """
    if not isinstance(line, ILExpr):
        raise TypeError("line must be an ILExpr")
    ordered: List[VarIdentity] = []
    if line.op == "CASE":
        switch = enclosing_switch(root, line)
        ref = var_of(switch.first("condition")) if switch is not None else None
        if ref is not None:
            ordered.append(ref.identity)
    ordered.extend(site.var.identity for site in sites(line, shallow=True) if site.observation is not None)
    if not ordered:
        ordered.extend(ref.identity for ref in variables_in(line, shallow=True))
    return _unique(ordered)
