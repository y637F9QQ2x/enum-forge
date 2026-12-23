"""Bridge between Binary Ninja objects and the pure-Python core.

Everything that touches the Binary Ninja API lives here:

* reading High Level IL (normally its SSA form) into the core's
  :class:`~.core.model.ILExpr` trees (:func:`describe_hlil`, :func:`function_tree`);
* finding the variable to work on: the one under the cursor, the ones a line is about
  (:func:`line_target`) or the function's variables ranked by evidence
  (:func:`function_target`);
* reading the variable's type and the enumerations of the file
  (:func:`variable_info`, :func:`view_types`);
* applying a :class:`~.core.forge.Decision`: defining (or extending) the enumeration
  and retyping the variable in one undo step (:func:`apply_decision`).

Prompts are passed in as callbacks, so the module runs against the fake API in
``tests/``; without a callback, a needed prompt is handed back as a :class:`Choice` to
ask later (on the main thread).  The readings that can take long (whole-function trees,
the ranking of candidates, the evidence for the variable, the file's types) take a
``should_stop`` callback, which a cancellable background task passes.  Every read of a Binary Ninja object is guarded: an object that does not
behave as expected is skipped rather than allowed to break the command.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from itertools import islice
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import binaryninja as bn

from .core.errors import EnumForgeError
from .core.extract import (
    MAX_ALIASES,
    MAX_OBSERVATIONS,
    Candidate,
    Collection,
    collect_observations,
    line_candidates,
    rank_candidates,
)
from .core.forge import (
    AUTO,
    MODE_APPEND,
    MODE_CREATE,
    MODE_REPLACE,
    Decision,
    ForgeOptions,
    Proposal,
    decision_from_text,
    propose,
    summarize_ignored,
)
from .core.iltree import POLL_INTERVAL, BuiltTree, NodeInfo, TreeLimits, build_tree
from .core.merge import ExistingEnum, merge_members
from .core.model import MAX_NAME_LENGTH, EnumMember, VarIdentity, VarRef, describe_kinds, is_identity, is_int, is_value
from .core.naming import is_auto_name

__all__ = [
    "LOGGER_NAME",
    "MAX_CHOICES",
    "ActionError",
    "ApplyResult",
    "Cancelled",
    "Choice",
    "ForgeSession",
    "VariableInfo",
    "ViewTypes",
    "apply_decision",
    "build_il_tree",
    "describe_hlil",
    "existing_enum",
    "find_variable",
    "function_name",
    "function_target",
    "function_tree",
    "function_variables",
    "hlil_available",
    "hlil_of",
    "line_target",
    "register_names",
    "start_session",
    "undo_group",
    "var_identity",
    "var_ref",
    "variable_info",
    "variable_name",
    "view_types",
]

LOGGER_NAME = "Enum Forge"
MAX_OPERANDS = 64
"""Most operands read from one IL object."""
MAX_LIST_OPERAND = 8192
"""Most elements read from one list operand (the cases of a switch, the statements of a block)."""
MAX_VARIABLES = 65_536
"""Most variables (and, separately, parameters) of a function kept.

The cap applies after the API has built its list: ``Function.vars`` has no lazy form.
"""
MAX_TYPES = 100_000
"""Most types of a file read when looking for enumerations and taken names."""
MAX_ENUM_MEMBERS = 65_536
"""Most members of an existing enumeration kept.

The cap applies after the API has built its list: ``EnumerationType.members`` has no
lazy form.
"""
MAX_REGISTERS = 4096
_MAX_PARENT_STEPS = 64
"""Most ``parent`` links followed from a ``case`` line to its switch."""
_UNREADABLE = object()
"""Marks an enumeration member whose value cannot be read."""
MAX_CHOICES = 256
"""Most variables offered in a list."""
TREE_LIMITS = TreeLimits()
_U64 = (1 << 64) - 1

Chooser = Callable[[str, Sequence[str]], Optional[int]]
"""``choose(prompt, labels)`` returns the index of the picked label, or None."""


class ActionError(EnumForgeError):
    """The command cannot be carried out here; the message says why."""


class Cancelled(Exception):
    """The user dismissed a prompt."""


def log_info(text: str) -> None:
    bn.log_info(text, LOGGER_NAME)


def log_warn(text: str) -> None:
    bn.log_warn(text, LOGGER_NAME)


def log_error(text: str) -> None:
    bn.log_error(text, LOGGER_NAME)


def _safe(func: Callable[[], Any], default: Any = None) -> Any:
    try:
        return func()
    except Exception:
        return default


StopCheck = Optional[Callable[[], Any]]
"""``should_stop()`` returns True once a long reading should end (the task was cancelled)."""


def _stop_requested(should_stop: StopCheck) -> bool:
    """True when ``should_stop`` asks to stop; a callback that raises counts as a request to stop."""
    return should_stop is not None and _safe(lambda: bool(should_stop()), True)


def _enum_name(value: Any) -> str:
    """The member name of a Binary Ninja enum value (``""`` for anything else)."""
    name = getattr(value, "name", None)
    return name if isinstance(name, str) else ""


def _text(value: Any, limit: int = MAX_NAME_LENGTH) -> str:
    """``str(value)``, or ``""`` when it fails or is longer than ``limit`` (names are never cut)."""
    text = _safe(lambda: str(value), "") if value is not None else ""
    return text if isinstance(text, str) and len(text) <= limit else ""


def _display(value: Any, limit: int) -> str:
    """``str(value)`` for messages and lists, shortened with ``...`` beyond ``limit`` characters."""
    text = _safe(lambda: str(value), "") if value is not None else ""
    return text if len(text) <= limit else text[: limit - 3] + "..."


# ------------------------------------------------------------- IL conversion


def _is_il(value: Any) -> bool:
    cls = type(value)
    return hasattr(cls, "operation") and hasattr(cls, "detailed_operands")


def var_identity(var: Any) -> Optional[VarIdentity]:
    """``(source type, index, storage)`` of a ``Variable`` or ``CoreVariable``, or None."""
    if var is None:
        return None
    try:
        identity = (int(var.source_type), int(var.index), int(var.storage))
    except Exception:
        return None
    return identity if is_identity(identity) else None


def var_ref(value: Any) -> Optional[VarRef]:
    """A :class:`~.core.model.VarRef` for a ``Variable`` or an ``SSAVariable``, or None."""
    version = _safe(lambda: value.version)
    inner = _safe(lambda: value.var)
    if is_int(version) and inner is not None:
        identity = var_identity(inner)
        return VarRef(identity, version) if identity is not None and 0 <= version <= _U64 else None
    identity = var_identity(value)
    return VarRef(identity) if identity is not None else None


def describe_hlil(obj: Any) -> Optional[NodeInfo]:
    """Describe one High Level IL instruction for :func:`~.core.iltree.build_tree`.

    The operands come from ``detailed_operands``: sub-expressions (and lists of them)
    become children under their operand name, the ``var``/``dest`` variable of a
    variable read or initialisation becomes ``var``, the inputs of a phi function
    become ``sources`` and the ``constant`` of a constant becomes ``constant``.

    More than :data:`MAX_OPERANDS` operands, or more than :data:`MAX_LIST_OPERAND`
    elements in a list operand (the statements of a very large block), are cut and the
    node is marked ``truncated``, so the tree says that part of it was not read.
    """
    if not _is_il(obj):
        return None
    operation = _enum_name(_safe(lambda: obj.operation))
    if not operation.startswith("HLIL_"):
        return None
    op = operation[5:]
    children: List[Tuple[str, Any]] = []
    sources: List[VarRef] = []
    var: Optional[VarRef] = None
    constant: Optional[int] = None
    truncated = False
    operands = _safe(lambda: list(islice(obj.detailed_operands, MAX_OPERANDS + 1)), []) or []
    if len(operands) > MAX_OPERANDS:
        truncated = True
        operands = operands[:MAX_OPERANDS]
    for entry in operands:
        if not isinstance(entry, (tuple, list)) or len(entry) < 2 or not isinstance(entry[0], str):
            continue
        role, value = entry[0], entry[1]
        if _is_il(value):
            children.append((role, value))
        elif isinstance(value, (list, tuple)):
            if len(value) > MAX_LIST_OPERAND:
                truncated = True
            for item in value[:MAX_LIST_OPERAND]:
                if _is_il(item):
                    children.append((role, item))
                elif op == "VAR_PHI" and role == "src":
                    ref = var_ref(item)
                    if ref is not None:
                        sources.append(ref)
        elif is_int(value):
            if role == "constant" and is_value(value):
                constant = value
        elif var is None and role in ("var", "dest"):
            var = var_ref(value)
    return NodeInfo(
        op,
        tuple(children),
        _safe(lambda: obj.size, 0),
        _safe(lambda: obj.address),
        var,
        constant,
        tuple(sources),
        _safe(lambda: obj.expr_index),
        truncated=truncated,
    )


def build_il_tree(root: Any, limits: TreeLimits = TREE_LIMITS, *, should_stop: StopCheck = None) -> BuiltTree:
    """The core tree of an HLIL instruction (and everything below it); ``should_stop`` can end it early."""
    return build_tree(root, describe_hlil, limits, should_stop=should_stop)


def function_name(func: Any) -> str:
    """The function's name for messages and derived names: the demangled short name when there is one.

    ``Function.name`` is the symbol's raw name, which is mangled in C++ binaries
    (``?HrToNtStatus@details@wil@@YAJJ@Z``); the symbol's short name is what the UI shows
    (``wil::details::HrToNtStatus``).
    """
    for read in (lambda: func.symbol.short_name, lambda: func.name):
        name = _text(_safe(read), 512)
        if name:
            return name
    start = _safe(lambda: func.start)
    return f"sub_{start:x}" if is_int(start) and start >= 0 else "the function"


def hlil_available(func: Any) -> bool:
    return _safe(lambda: func.hlil_if_available) is not None


def hlil_of(func: Any, *, generate: bool = True) -> Any:
    """The function's High Level IL; generated when needed (and ``generate``), else None."""
    hlil = _safe(lambda: func.hlil_if_available)
    if hlil is None and generate:
        hlil = _safe(lambda: func.hlil)
    return hlil


def function_tree(func: Any, hlil: Any = None, *, should_stop: StopCheck = None) -> BuiltTree:
    """The core tree of a whole function: its HLIL SSA form, or its HLIL when SSA is unavailable."""
    hlil = hlil if hlil is not None else hlil_of(func)
    if hlil is None:
        raise ActionError(f"the High Level IL of {function_name(func)} is not available")
    for form in (_safe(lambda: hlil.ssa_form), hlil):
        root = _safe(lambda: form.root) if form is not None else None
        if root is None:
            continue
        tree = build_il_tree(root, should_stop=should_stop)
        if tree.root is not None:
            return tree
    raise ActionError(f"the High Level IL of {function_name(func)} cannot be read")


# --------------------------------------------------------------- variables


def variable_name(var: Any) -> str:
    """The variable's name for messages (shortened when very long); never used to rename it."""
    return _display(_safe(lambda: var.name), 256) or "the variable"


def function_variables(func: Any) -> List[Any]:
    """The function's variables and parameters, each once."""
    found: List[Any] = []
    seen = set()
    candidates = _safe(lambda: list(islice(func.vars, MAX_VARIABLES)), [])
    candidates += _safe(lambda: list(islice(func.parameter_vars, MAX_VARIABLES)), [])
    for var in candidates:
        identity = var_identity(var)
        if identity is None or identity in seen:
            continue
        seen.add(identity)
        found.append(var)
    return found


def find_variable(func: Any, identity: Optional[VarIdentity]) -> Any:
    """The function's variable with ``identity``, or None."""
    if identity is None:
        return None
    for var in function_variables(func):
        if var_identity(var) == identity:
            return var
    return None


def register_names(func: Any) -> frozenset:
    """The register names of the function's architecture (to recognise automatic variable names)."""
    regs = _safe(lambda: func.arch.regs)
    names = _safe(lambda: list(islice(regs, MAX_REGISTERS)), []) if regs is not None else []
    return frozenset(name for name in names or [] if isinstance(name, str))


def _type_class(type_obj: Any) -> str:
    return _enum_name(_safe(lambda: type_obj.type_class))


def _resolve_named(bv: Any, type_obj: Any) -> Any:
    """The type a named type reference points to (or the type itself)."""
    for _ in range(16):
        if _type_class(type_obj) != "NamedTypeReferenceClass":
            return type_obj
        target = _safe(lambda: type_obj.target(bv))
        if target is None:
            target = _safe(lambda: bv.get_type_by_name(type_obj.name))
        if target is None:
            return None
        type_obj = target
    return None


def _signedness(type_obj: Any) -> Optional[bool]:
    if _type_class(type_obj) not in ("IntegerTypeClass", "EnumerationTypeClass"):
        return None
    signed = _safe(lambda: type_obj.signed)
    if signed is None:
        return None
    try:
        value = getattr(signed, "value", signed)  # BoolWithConfidence, or a plain bool
    except Exception:
        return None
    return bool(value) if isinstance(value, (bool, int)) else None


@dataclass(frozen=True)
class VariableInfo:
    """What the core needs to know about the variable."""

    var: Any
    name: str
    identity: VarIdentity
    width: int
    """Bytes; 0 when the variable has no type yet."""
    signed: Optional[bool]
    type_text: str
    enum_name: str
    """The name of the enumeration the variable already has, or ``""``.

    For a variable typed with a typedef of an enumeration (``FILE_INFORMATION_CLASS``
    for ``enum _FILE_INFORMATION_CLASS``) this is the enumeration itself, so new values
    are added to it and the variable keeps its typedef.
    """
    auto_named: bool


def _registered_name(type_obj: Any) -> str:
    """The name a type is registered under in the view, or ``""``."""
    registered = _safe(lambda: type_obj.registered_name)
    return _text(_safe(lambda: registered.name)) if registered is not None else ""


def variable_info(bv: Any, func: Any, var: Any) -> VariableInfo:
    identity = var_identity(var)
    if identity is None:
        raise ActionError("the variable cannot be identified")
    name = variable_name(var)
    type_obj = _safe(lambda: var.type)
    width = _safe(lambda: int(type_obj.width), 0) if type_obj is not None else 0
    resolved = type_obj
    enum_name = ""
    kind = _type_class(type_obj)
    if kind == "NamedTypeReferenceClass":
        resolved = _resolve_named(bv, type_obj)
        if _type_class(resolved) == "EnumerationTypeClass":
            enum_name = _registered_name(resolved) or _text(_safe(lambda: type_obj.name))
            width = width or _safe(lambda: int(resolved.width), 0)
    elif kind == "EnumerationTypeClass":
        enum_name = _registered_name(type_obj)
    return VariableInfo(
        var,
        name,
        identity,
        width if is_int(width) and width >= 0 else 0,
        _signedness(resolved),
        _display(type_obj, 128) or "no type",
        enum_name,
        is_auto_name(name, register_names(func)),
    )


# ------------------------------------------------------------ view's types


def existing_enum(name: str, type_obj: Any) -> Optional[ExistingEnum]:
    """An :class:`~.core.merge.ExistingEnum` for a Binary Ninja enumeration type, or None.

    Binary Ninja reports a member declared without a value as None and numbers it as
    the previous value plus one.  The numbering is resolved over every member before
    members whose names cannot be used are dropped, so dropping one never shifts the
    values of the members after it.  An enumeration with a member whose value cannot
    be read is not used (the numbering after it is unknown).
    """
    if _type_class(type_obj) != "EnumerationTypeClass":
        return None
    width = _safe(lambda: int(type_obj.width), 0)
    if width not in (1, 2, 4, 8):
        return None
    signed = bool(_signedness(type_obj))
    raw = _safe(lambda: list(islice(type_obj.members, MAX_ENUM_MEMBERS)))
    if raw is None:
        return None  # members that cannot be read: not an enumeration values can be merged into
    members: List[Tuple[str, Optional[int]]] = []
    following = 0
    for member in raw:
        value = _safe(lambda: member.value, _UNREADABLE)
        if value is None:
            actual = following  # default-numbered: the previous value plus one, as Binary Ninja numbers it
        elif is_value(value):
            actual = value
        else:
            return None  # the numbering after an unreadable value is unknown: never merged into
        following = actual + 1
        member_name = _text(_safe(lambda: member.name))
        if not member_name or any(ch in member_name for ch in "\x00\r\n"):
            continue
        members.append((member_name, actual))
    try:
        return ExistingEnum(name, width, signed, tuple(members))
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class ViewTypes:
    """The file's enumerations (for merging) and the names already in use."""

    enums: Mapping[str, ExistingEnum]
    other_types: frozenset
    """Names of types that are not (usable) enumerations."""
    member_names: frozenset
    """Names of the members of every enumeration."""
    truncated: bool = False
    qualified: Mapping[str, Any] = field(default_factory=dict)
    """The ``QualifiedName`` Binary Ninja keys each enumeration by, for its text name.

    ``str()`` joins the components of a qualified name (``Foo::Color``), but a ``str``
    handed back to the API becomes a one-component name that matches nothing, so the
    original object is kept for looking the type up, redefining it and referring to it.
    """

    def type_name(self, name: str) -> Any:
        """What to hand Binary Ninja for the type called ``name``: its original qualified name when known."""
        return self.qualified.get(name, name)


def _type_items(mapping: Any) -> Iterator[Tuple[Any, Any]]:
    """``(name, type)`` pairs of ``bv.types``, read one at a time.

    ``TypeMapping.items()`` (like ``keys()`` and ``len()``) builds a Python ``Type``
    object for every type of the file before returning, so a cap on the pairs kept
    would not cap the work.  Iterating a fresh ``TypeMapping`` yields the pairs one at
    a time instead; a plain mapping yields its keys, whose types are looked up.
    """
    for item in mapping:
        if isinstance(item, tuple) and len(item) == 2:
            yield item
        else:
            yield item, mapping[item]


def view_types(bv: Any, limit: int = MAX_TYPES, should_stop: StopCheck = None) -> ViewTypes:
    """The file's enumerations and type names: at most ``limit`` types, fewer when ``should_stop`` says so.

    Either cut marks the result ``truncated``; ``should_stop`` is polled every
    :data:`~.core.iltree.POLL_INTERVAL` types.
    """
    enums: Dict[str, ExistingEnum] = {}
    qualified: Dict[str, Any] = {}
    others = set()
    members = set()
    mapping = _safe(lambda: bv.types)
    items = _safe(lambda: iter(_type_items(mapping))) if mapping is not None else None
    count = 0
    truncated = False
    if items is not None:
        while True:
            try:
                qualified_name, type_obj = next(items)
            except StopIteration:
                break
            except Exception:
                truncated = True
                break
            count += 1
            if count > limit:
                truncated = True
                break
            if count % POLL_INTERVAL == 0 and _stop_requested(should_stop):
                truncated = True
                break
            name = _text(qualified_name)
            if not name:
                continue
            found = existing_enum(name, type_obj)
            if found is None:
                others.add(name)
            else:
                enums[name] = found
                qualified[name] = qualified_name
                members.update(found.names)
    return ViewTypes(enums, frozenset(others), frozenset(members), truncated, qualified)


# ----------------------------------------------------------------- targets


def _instruction_function(instr: Any) -> Any:
    return _safe(lambda: instr.function.source_function)


def _candidate_label(var: Any, candidate: Optional[Candidate], lower_bound: bool = False) -> str:
    """``name (type): N values; kinds``; with ``lower_bound`` (part of the function was not read) ``at least N values``."""
    name = variable_name(var)
    type_text = _display(_safe(lambda: var.type), 64)
    head = f"{name} ({type_text})" if type_text else name
    if candidate is None:
        return head
    least = "at least " if lower_bound else ""
    values = f"{least}{candidate.values} value{'s' if candidate.values != 1 else ''}"
    return f"{head}: {values}; {describe_kinds(candidate.kinds)}"


def _cap_choices(items: Sequence[Any], prompt: str) -> Tuple[List[Any], str]:
    """The first :data:`MAX_CHOICES` of ``items`` and the prompt; a cut is logged at warn level and named in the prompt."""
    total = len(items)
    if total <= MAX_CHOICES:
        return list(items), prompt
    log_warn(f"{prompt} The list was cut: showing {MAX_CHOICES} of {total} variables.")
    return list(items[:MAX_CHOICES]), f"{prompt} (showing {MAX_CHOICES} of {total})"


@dataclass(frozen=True)
class Choice:
    """A choice between variables that is still to be made.

    :func:`line_target` and :func:`function_target` return one instead of a variable
    when they are called without a ``choose`` callback and a prompt is needed: a
    background task finds the candidates, and :meth:`pick` asks later, on the main
    thread.
    """

    variables: Tuple[Any, ...]
    labels: Tuple[str, ...]
    prompt: str

    def pick(self, choose: Chooser) -> Any:
        """The variable picked with ``choose``; :class:`Cancelled` when the prompt is dismissed."""
        return _ask(self.variables, self.labels, choose, self.prompt)


def _ask(variables: Sequence[Any], labels: Sequence[str], choose: Chooser, prompt: str) -> Any:
    index = choose(prompt, list(labels))
    if index is None:
        raise Cancelled()
    if not is_int(index) or not 0 <= index < len(variables):
        raise ActionError("the choice is out of range")
    return variables[index]


def _pick(variables: Sequence[Any], labels: Sequence[str], choose: Optional[Chooser], prompt: str) -> Any:
    """The variable picked with ``choose``, or a :class:`Choice` to ask later when ``choose`` is None."""
    if choose is None:
        return Choice(tuple(variables), tuple(labels), prompt)
    return _ask(variables, labels, choose, prompt)


def _switch_of(instr: Any) -> Any:
    """The ``HLIL_SWITCH`` instruction a ``case`` line belongs to, found through ``parent`` (None when not found)."""
    current = instr
    for _ in range(_MAX_PARENT_STEPS):
        current = _safe(lambda node=current: node.parent)
        if current is None:
            return None
        if _enum_name(_safe(lambda node=current: node.operation)) == "HLIL_SWITCH":
            return current
    return None


def line_target(
    instr: Any, choose: Optional[Chooser], cursor_var: Any = None, *, should_stop: StopCheck = None
) -> Tuple[Any, Any, BuiltTree]:
    """``(function, variable, function tree)`` for the HLIL line ``instr``.

    The variable under the cursor wins when the UI reports one of this function's
    variables; otherwise the variables the line is about (see
    :func:`~.core.extract.line_candidates`) are used, with a prompt when there are
    several.  Without ``choose`` (None), the variable is then a :class:`Choice` to ask
    later.  ``should_stop`` can end the reading of the function early.

    For a ``case`` line, the switch it belongs to is found through ``parent``; only
    when that fails is the whole function read again (in the line's IL form).
    """
    func = _instruction_function(instr)
    if func is None:
        raise ActionError("the line does not belong to a function")
    variables = function_variables(func)
    by_identity = {var_identity(var): var for var in variables}
    tree = function_tree(func, should_stop=should_stop)
    cursor = by_identity.get(var_identity(cursor_var)) if cursor_var is not None else None
    if cursor is not None:
        return func, cursor, tree
    line = build_il_tree(instr, should_stop=should_stop)
    if line.root is None:
        raise ActionError("the line cannot be read")
    context = None
    if line.root.op == "CASE":
        switch = _switch_of(instr)
        if switch is not None:
            context = build_il_tree(switch, should_stop=should_stop).root
        else:
            same_form = _safe(lambda: instr.function.root)
            context = build_il_tree(same_form, should_stop=should_stop).root if same_form is not None else None
    identities = line_candidates(line.root, context)
    found = [by_identity[identity] for identity in identities if identity in by_identity]
    if not found:
        where = _safe(lambda: instr.address)
        at = f" at {where:#x}" if is_int(where) else ""
        raise ActionError(f"no variable is used on the line{at}")
    if len(found) == 1:
        return func, found[0], tree
    ranks = {candidate.identity: candidate for candidate in rank_candidates(tree.root, should_stop=should_stop)}
    found, prompt = _cap_choices(found, "Forge an enumeration from which variable on this line?")
    labels = [_candidate_label(var, ranks.get(var_identity(var)), tree.truncated) for var in found]
    return func, _pick(found, labels, choose, prompt), tree


def function_target(
    func: Any, choose: Optional[Chooser], cursor_var: Any = None, *, should_stop: StopCheck = None
) -> Tuple[Any, BuiltTree]:
    """``(variable, function tree)``: the variable under the cursor, or one picked from the ranked candidates.

    Without ``choose`` (None), a needed prompt is returned as a :class:`Choice` to ask
    later.  ``should_stop`` can end the reading of the function early.
    """
    tree = function_tree(func, should_stop=should_stop)
    variables = function_variables(func)
    by_identity = {var_identity(var): var for var in variables}
    cursor = by_identity.get(var_identity(cursor_var)) if cursor_var is not None else None
    if cursor is not None:
        return cursor, tree
    ranked = rank_candidates(tree.root, should_stop=should_stop)
    candidates = [candidate for candidate in ranked if candidate.identity in by_identity]
    if not candidates:
        raise ActionError(
            f"no variable of {function_name(func)} is switched on, compared with, bit-tested against or assigned "
            "a constant"
        )
    candidates, prompt = _cap_choices(candidates, f"Forge an enumeration from which variable of {function_name(func)}?")
    found = [by_identity[candidate.identity] for candidate in candidates]
    labels = [_candidate_label(var, candidate, tree.truncated) for var, candidate in zip(found, candidates)]
    return _pick(found, labels, choose, prompt), tree


# ----------------------------------------------------------------- session


@dataclass
class ForgeSession:
    """Everything one Forge Enum command works with."""

    bv: Any
    func: Any
    info: VariableInfo
    collection: Collection
    types: ViewTypes
    function: str
    tree_truncated: bool = False

    def header(self) -> str:
        return f"Forged by Enum Forge from {self.info.name} in {self.function}"

    def default_enum_name(self) -> str:
        """The enumeration the variable already has (so new values are merged into it), else ``""``."""
        return self.info.enum_name if self.info.enum_name in self.types.enums else ""

    def options(
        self, *, enum_name: str = "", prefix: str = "", kind: str = AUTO, include_assignments: bool = True
    ) -> ForgeOptions:
        return ForgeOptions(
            var_name=self.info.name,
            function_name=self.function,
            var_width=min(self.info.width, 1 << 16),
            var_signed=self.info.signed,
            auto_named=self.info.auto_named,
            prefix=prefix,
            enum_name=enum_name,
            kind=kind,
            include_assignments=include_assignments,
            taken_member_names=self.types.member_names,
            taken_type_names=self.types.other_types | frozenset(self.types.enums),
            signed_votes=self.collection.signed_votes,
            unsigned_votes=self.collection.unsigned_votes,
        )

    def propose(
        self, *, enum_name: str = "", prefix: str = "", kind: str = AUTO, include_assignments: bool = True
    ) -> Proposal:
        options = self.options(enum_name=enum_name, prefix=prefix, kind=kind, include_assignments=include_assignments)
        return propose(
            self.collection.observations,
            options,
            enums=self.types.enums,
            other_types=self.types.other_types,
            truncated=self.tree_truncated or self.collection.truncated,
        )

    def decision_from_text(self, text: str, *, fallback_name: str, width: int, signed: bool, retype: bool) -> Decision:
        return decision_from_text(
            text,
            fallback_name=fallback_name,
            width=width,
            signed=signed,
            enums=self.types.enums,
            other_types=self.types.other_types,
            var_width=self.info.width,
            retype=retype,
        )

    def context_notes(self) -> Tuple[str, ...]:
        """Lines about the evidence itself: copies followed, ignored constants, truncation."""
        notes: List[str] = []
        if self.collection.copies:
            count = len(self.collection.copies)
            bound = "at least " if self.collection.aliases_capped else ""
            notes.append(f"Copies followed: {bound}{count} other variable{'s' if count != 1 else ''}.")
        for reason in summarize_ignored(self.collection.ignored, truncated=self.collection.ignored_truncated):
            notes.append(f"Ignored: {reason}.")
        notes.extend(self.truncation_notes())
        return tuple(notes)

    def truncation_notes(self) -> Tuple[str, ...]:
        """The lines of :meth:`context_notes` that say part of the data was not read (logged at warn level)."""
        notes: List[str] = []
        collection = self.collection
        capped = collection.aliases_capped or collection.observations_capped
        if self.tree_truncated or (collection.truncated and not capped):
            notes.append("Note: the function is very large; only part of it was read.")
        if collection.aliases_capped:
            notes.append(
                f"Note: copies followed: at least {MAX_ALIASES}, the limit; "
                "values reaching the variable through further copies were not read."
            )
        if collection.observations_capped:
            notes.append(f"Note: observations: at least {MAX_OBSERVATIONS:,}, the limit; later ones were not read.")
        if self.collection.ignored_truncated:
            notes.append("Note: more constants were ignored than are listed; their counts are lower bounds.")
        if self.types.truncated:
            notes.append("Note: the file has very many types; only some were checked for name clashes.")
        return tuple(notes)


def start_session(
    bv: Any,
    func: Any,
    var: Any,
    tree: BuiltTree,
    *,
    follow_copies: bool = True,
    types: Optional[ViewTypes] = None,
    should_stop: StopCheck = None,
) -> ForgeSession:
    """Collect the evidence for ``var`` from ``tree``, and read the file's types unless ``types`` were read already.

    The evidence is a walk of the whole function: a cancellable task passes
    ``should_stop``, which can end it early (the collection is then marked truncated).
    """
    info = variable_info(bv, func, var)
    name = function_name(func)
    collection = collect_observations(tree.root, info.identity, follow_copies=follow_copies, should_stop=should_stop)
    if not collection.observations:
        raise ActionError(
            f"no constant is switched on, compared with, bit-tested against or assigned to {info.name} in {name}"
        )
    if types is None:
        types = view_types(bv, should_stop=should_stop)
    return ForgeSession(bv, func, info, collection, types, name, tree.truncated)


# ------------------------------------------------------------------- apply


@dataclass(frozen=True)
class ApplyResult:
    name: str
    mode: str
    members: int
    added: int
    retyped: bool
    variable: str


@contextlib.contextmanager
def undo_group(bv: Any) -> Iterator[None]:
    """One undo step for the changes made inside; changes are reverted when an exception escapes."""
    transaction = getattr(bv, "undoable_transaction", None)
    if callable(transaction):
        with transaction():
            yield
        return
    begin = getattr(bv, "begin_undo_actions", None)
    if not callable(begin):
        yield
        return
    state = begin()
    try:
        yield
    except BaseException:
        bv.revert_undo_actions(state)
        raise
    bv.commit_undo_actions(state)


def _core_value(value: int) -> int:
    """How a member value is handed to Binary Ninja: 64-bit two's complement for negative values."""
    return value & _U64


def _fresh_additions(session: ForgeSession, decision: Decision, current: Any) -> Tuple[Tuple[str, int], ...]:
    """``decision.additions`` merged again into the enumeration as it is now.

    The additions were merged into a snapshot of the enumeration; members added since
    (by another preview applied meanwhile, or a script) are not appended a second time,
    and an addition whose name was taken meanwhile is renamed.
    """
    fresh = existing_enum(decision.name, current)
    if fresh is None:
        raise ActionError(f"the members of {decision.name} can no longer be read")
    proposed = [EnumMember(name, value) for name, value in decision.additions]
    taken = frozenset(session.types.member_names) - fresh.names
    merged = merge_members(fresh, proposed, taken=taken)
    return tuple((member.name, member.value) for member in merged.additions)


def apply_decision(session: ForgeSession, decision: Decision) -> ApplyResult:
    """Define (or extend) the enumeration and retype the variable, as one undo step.

    The type is looked up again first: the names checked when the proposal was made
    come from a snapshot of the file's types, which may be incomplete (a file with very
    many types) or out of date (types added while the preview was open).  A new
    enumeration never replaces an existing type, and only an enumeration is replaced
    or extended.
    """
    bv, func, info = session.bv, session.func, session.info
    retype = decision.retype and info.enum_name != decision.name
    type_name = session.types.type_name(decision.name)
    added = len(decision.additions)
    try:
        with undo_group(bv):
            if decision.mode == MODE_APPEND:
                if decision.additions:
                    current = bv.get_type_by_name(type_name)
                    if _type_class(current) != "EnumerationTypeClass":
                        raise ActionError(f"{decision.name} is no longer an enumeration")
                    additions = _fresh_additions(session, decision, current)
                    added = len(additions)
                    if additions:
                        builder = current.mutable_copy()
                        for name, value in additions:
                            builder.append(name, _core_value(value))
                        bv.define_user_type(type_name, builder)
            else:
                current = bv.get_type_by_name(type_name)
                if decision.mode == MODE_CREATE and current is not None:
                    raise ActionError(f"a type named {decision.name} already exists; choose another name")
                if decision.mode == MODE_REPLACE and _type_class(current) != "EnumerationTypeClass":
                    raise ActionError(f"{decision.name} is no longer an enumeration")
                members = [(name, _core_value(value)) for name, value in decision.members]
                enumeration = bn.Type.enumeration(members=members, width=decision.width, sign=decision.signed)
                bv.define_user_type(type_name, enumeration)
            if retype:
                # create_user_var sets the name too: hand back the exact current name (info.name
                # is for display and may be shortened), so retyping never renames the variable.
                current = _safe(lambda: info.var.name)
                if not isinstance(current, str):
                    raise ActionError(f"the name of {info.name} cannot be read, so it cannot be retyped safely")
                named = bn.Type.named_type_from_registered_type(bv, type_name)
                func.create_user_var(info.var, named, current)
    except ActionError:
        raise
    except Exception as exc:
        raise ActionError(f"applying {decision.name} failed: {exc}") from None
    _safe(lambda: bv.update_analysis())
    return ApplyResult(
        decision.name,
        decision.mode,
        len(decision.members),
        added,
        retype,
        info.name,
    )
