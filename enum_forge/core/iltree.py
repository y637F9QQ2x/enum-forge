"""Bounded, iterative conversion of IL objects into :class:`~.model.ILExpr` trees.

The adapter passes the root IL object of a function (or of one line) and a *describe*
callback that reads one IL object and returns a :class:`NodeInfo`: its operation, its
operand sub-expressions as ``(role, object)`` pairs and its scalar fields.
:func:`build_tree` walks the objects with an explicit stack, so deeply nested IL cannot
exhaust Python's recursion limit, and stops at the limits of :class:`TreeLimits`.

Whatever a describe callback returns (or raises) is sanitized: a field of the wrong
type or out of range is dropped, an object that cannot be described becomes an
``UNKNOWN`` node, and the result is marked ``truncated`` whenever information was lost
(including when the describe callback reports that it cut an object short).

A caller that runs in a cancellable task passes ``should_stop``: it is polled every
:data:`POLL_INTERVAL` described objects, and the walk ends (marked ``truncated``) once
it returns True.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

from .model import MAX_EXPR_SIZE, ILExpr, VarRef, is_address, is_int, is_value

__all__ = ("DEFAULT_LIMITS", "POLL_INTERVAL", "UNKNOWN_OP", "BuiltTree", "NodeInfo", "TreeLimits", "build_tree")

UNKNOWN_OP = "UNKNOWN"
POLL_INTERVAL = 1024
"""How many objects :func:`build_tree` describes between two calls of ``should_stop``."""
_OP_RE = re.compile(r"[A-Z][A-Z0-9_]{0,63}\Z")
_ROLE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}\Z")
_MAX_SOURCES = 1024


@dataclass(frozen=True)
class NodeInfo:
    """What a describe callback reports about one IL object.

    ``children`` are ``(role, object)`` pairs that :func:`build_tree` describes in
    turn.  The other fields are copied into the :class:`~.model.ILExpr` when they are
    valid and dropped otherwise.  ``truncated`` is True when the callback could not
    report everything about the object (an operand list it cut short, say); it marks
    the tree ``truncated`` (any other value is ignored).
    """

    op: Any
    children: Any = ()
    size: Any = 0
    address: Any = None
    var: Any = None
    constant: Any = None
    sources: Any = ()
    index: Any = None
    truncated: Any = False


@dataclass(frozen=True)
class TreeLimits:
    """Hard caps for one tree."""

    max_nodes: int = 250_000
    max_depth: int = 1024
    max_children: int = 8192

    def __post_init__(self) -> None:
        for name in ("max_nodes", "max_depth", "max_children"):
            value = getattr(self, name)
            if not is_int(value) or not 1 <= value <= 10_000_000:
                raise ValueError(f"{name} must be an integer from 1 to 10000000")


DEFAULT_LIMITS = TreeLimits()


@dataclass(frozen=True)
class BuiltTree:
    """The converted tree (None when the root could not be read at all)."""

    root: Optional[ILExpr]
    nodes: int
    truncated: bool


_Fields = Tuple[str, int, Optional[int], Optional[VarRef], Optional[int], Tuple[VarRef, ...], Optional[int]]


def _sanitize(info: Any) -> Tuple[_Fields, List[Tuple[str, Any]], bool]:
    """``(fields, children, lossy)`` of a describe result; ``lossy`` when anything was dropped."""
    if not isinstance(info, NodeInfo):
        return (UNKNOWN_OP, 0, None, None, None, (), None), [], True
    lossy = info.truncated is True
    op = info.op if isinstance(info.op, str) and _OP_RE.match(info.op) else UNKNOWN_OP
    lossy |= op != info.op
    size = info.size if is_int(info.size) and 0 <= info.size <= MAX_EXPR_SIZE else 0
    address = info.address if is_address(info.address) else None
    var = info.var if isinstance(info.var, VarRef) else None
    lossy |= info.var is not None and var is None
    constant = info.constant if is_value(info.constant) else None
    lossy |= info.constant is not None and constant is None
    sources: Tuple[VarRef, ...] = ()
    if isinstance(info.sources, (tuple, list)):
        picked = [item for item in info.sources[:_MAX_SOURCES] if isinstance(item, VarRef)]
        lossy |= len(picked) != len(info.sources)
        sources = tuple(picked)
    elif info.sources is not None:
        lossy = True
    index = info.index if is_address(info.index) else None
    children: List[Tuple[str, Any]] = []
    raw = info.children
    if isinstance(raw, (tuple, list)):
        for entry in raw:
            if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], str) and _ROLE_RE.match(entry[0]):
                children.append(entry)
            else:
                lossy = True
    elif raw is not None:
        lossy = True
    return (op, size, address, var, constant, sources, index), children, lossy


def _stop_requested(should_stop: Callable[[], Any]) -> bool:
    """What ``should_stop()`` says; a callback that raises counts as a request to stop."""
    try:
        return bool(should_stop())
    except Exception:
        return True


def build_tree(
    root: Any,
    describe: Callable[[Any], Any],
    limits: TreeLimits = DEFAULT_LIMITS,
    *,
    should_stop: Optional[Callable[[], Any]] = None,
) -> BuiltTree:
    """Convert the IL object ``root`` (and everything below it) into an :class:`ILExpr` tree.

    ``describe(obj)`` returns a :class:`NodeInfo` for an IL object, or None when the
    object is not IL (it then becomes an ``UNKNOWN`` leaf).  Exceptions raised by
    ``describe`` are caught the same way.  At most ``limits.max_nodes`` objects are
    described, nodes deeper than ``limits.max_depth`` lose their children, and a node
    keeps at most ``limits.max_children`` children; each of these cuts sets
    ``truncated``.

    ``should_stop`` (when given) is called after every :data:`POLL_INTERVAL` described
    objects; when it returns True (or raises), the walk ends and ``truncated`` is set.
    The root is always described first, so a stopped walk still has a root when the
    root is readable.  Deciding whether the caller was cancelled is up to the caller.
    """
    if not isinstance(limits, TreeLimits):
        raise TypeError("limits must be a TreeLimits")
    entries: List[Tuple[_Fields, List[int], str]] = []
    truncated = False
    root_unreadable = False
    stack: List[Tuple[Any, int, str, int]] = [(root, -1, "", 0)]
    while stack:
        if len(entries) >= limits.max_nodes:
            truncated = True
            break
        if (
            should_stop is not None
            and entries
            and len(entries) % POLL_INTERVAL == 0
            and _stop_requested(should_stop)
        ):
            truncated = True
            break
        obj, parent, role, depth = stack.pop()
        try:
            info = describe(obj)
        except Exception:
            info = None
        fields, children, lossy = _sanitize(info)
        truncated |= lossy
        if parent < 0 and not isinstance(info, NodeInfo):
            root_unreadable = True
        index = len(entries)
        entries.append((fields, [], role))
        if parent >= 0:
            entries[parent][1].append(index)
        if len(children) > limits.max_children:
            children = children[: limits.max_children]
            truncated = True
        if children and depth + 1 > limits.max_depth:
            children = []
            truncated = True
        for child_role, child in reversed(children):
            stack.append((child, index, child_role, depth + 1))
    if root_unreadable:
        return BuiltTree(None, len(entries), True)
    built: List[Optional[ILExpr]] = [None] * len(entries)
    for index in range(len(entries) - 1, -1, -1):
        fields, kids, _ = entries[index]
        op, size, address, var, constant, sources, expr_index = fields
        children_tuple = tuple((entries[kid][2], built[kid]) for kid in kids)
        built[index] = ILExpr(op, children_tuple, size, address, var, constant, sources, expr_index)  # type: ignore[arg-type]
        for kid in kids:
            built[kid] = None  # the parent owns its children now; free the slot
    return BuiltTree(built[0], len(entries), truncated)
