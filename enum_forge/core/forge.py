"""The pipeline: observations -> plan -> proposal -> decision.

:func:`plan_enum` turns the observations of one variable into an :class:`EnumPlan`:
it picks the width, clusters the values, decides between flags and sequential values,
picks the signedness and names the members.  :func:`propose` adds the file's context:
when the chosen name belongs to an existing enumeration, the plan is merged into it
(see :mod:`.merge`); when it belongs to another kind of type, it is refused.  A
:class:`Decision` is what the adapter applies: create an enumeration, append members
to an existing one, or (for text the user edited) define it exactly as written.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import AbstractSet, Dict, List, Mapping, Optional, Sequence, Tuple

from .cenum import evidence_notes, format_value, parse_c_enum, render_c_enum
from .classify import FLAGS, SEQUENTIAL, Classification, classify, is_single_bit, is_union_of
from .cluster import NATURAL_WIDTHS, Clustering, ValueCluster, cluster_observations, normalize, to_signed, width_mask
from .errors import ParseError, PlanError
from .layout import Layout, choose_signedness, choose_width
from .merge import ExistingEnum, MergeResult, merge_members
from .model import (
    BIT_KINDS,
    KIND_ASSIGN,
    KIND_LABELS,
    KIND_PLURALS,
    KINDS,
    EnumMember,
    Ignored,
    Observation,
    is_int,
    is_name,
    is_value,
)
from .naming import (
    assign_member_names,
    derive_base,
    derive_enum_name,
    derive_prefix,
    is_identifier,
    normalize_prefix,
    sanitize_identifier,
    unique_type_name,
)

__all__ = (
    "AUTO",
    "DEFAULT_MAX_MEMBERS",
    "KIND_CHOICES",
    "MODES",
    "MODE_APPEND",
    "MODE_CREATE",
    "MODE_REPLACE",
    "Decision",
    "EnumPlan",
    "ForgeOptions",
    "Proposal",
    "decision_from_text",
    "plan_enum",
    "propose",
    "summarize_ignored",
)

AUTO = "auto"
KIND_CHOICES = (AUTO, SEQUENTIAL, FLAGS)
DEFAULT_MAX_MEMBERS = 1024
"""More distinct values than this do not look like an enumeration."""
MODE_CREATE = "create"
"""Define a new enumeration."""
MODE_APPEND = "append"
"""Append members to an existing enumeration; its members are left exactly as they are."""
MODE_REPLACE = "replace"
"""Define an existing enumeration anew, exactly as the user wrote it."""
MODES = (MODE_CREATE, MODE_APPEND, MODE_REPLACE)
_MAX_LISTED = 8


def _check_bool(value: object, name: str) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")


def _check_names(value: object, name: str) -> None:
    if not isinstance(value, frozenset) or not all(isinstance(item, str) for item in value):
        raise TypeError(f"{name} must be a frozenset of str")


@dataclass(frozen=True)
class ForgeOptions:
    """What :func:`plan_enum` needs to know besides the observations.

    ``var_width`` (bytes, 0 = unknown) and ``var_signed`` (None = unknown) describe the
    variable's current type.  ``auto_named`` says whether its name was generated
    (None: guess from the name and ``register_names``).  ``prefix`` and ``enum_name``
    override the derived names; ``kind`` overrides the detection.  ``taken_member_names``
    and ``taken_type_names`` are names already used in the file.
    """

    var_name: str = ""
    function_name: str = ""
    var_width: int = 0
    var_signed: Optional[bool] = None
    auto_named: Optional[bool] = None
    register_names: frozenset = frozenset()
    prefix: str = ""
    enum_name: str = ""
    kind: str = AUTO
    include_assignments: bool = True
    taken_member_names: frozenset = frozenset()
    taken_type_names: frozenset = frozenset()
    signed_votes: int = 0
    unsigned_votes: int = 0
    max_members: int = DEFAULT_MAX_MEMBERS

    def __post_init__(self) -> None:
        for name in ("var_name", "function_name", "prefix", "enum_name"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be a str")
        if not is_int(self.var_width) or not 0 <= self.var_width <= 1 << 16:
            raise ValueError("var_width must be an integer from 0 to 65536")
        if self.var_signed is not None:
            _check_bool(self.var_signed, "var_signed")
        if self.auto_named is not None:
            _check_bool(self.auto_named, "auto_named")
        _check_bool(self.include_assignments, "include_assignments")
        if self.kind not in KIND_CHOICES:
            raise ValueError(f"kind must be one of {', '.join(KIND_CHOICES)}")
        for name in ("register_names", "taken_member_names", "taken_type_names"):
            _check_names(getattr(self, name), name)
        for name in ("signed_votes", "unsigned_votes"):
            if not is_int(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if not is_int(self.max_members) or not 1 <= self.max_members <= 65536:
            raise ValueError("max_members must be an integer from 1 to 65536")


@dataclass(frozen=True)
class EnumPlan:
    """A new enumeration planned from observations."""

    name: str
    prefix: str
    width: int
    signed: bool
    kind: str
    members: Tuple[EnumMember, ...]
    classification: Classification
    detected: Classification
    """What detection decided (differs from ``classification`` when the kind was chosen)."""
    layout: Layout
    dropped: Tuple[Observation, ...] = ()
    """Observations whose values do not fit the width."""
    observation_count: int = 0
    kind_counts: Tuple[Tuple[str, int], ...] = ()
    value_count: int = 0
    """Distinct values observed (members plus combinations)."""
    combinations: Tuple[Tuple[int, Tuple[str, ...]], ...] = ()
    """Flag values that are unions of single-bit members, with those members' names; not members themselves."""


def _combinations(clusters: Sequence[ValueCluster]) -> List[ValueCluster]:
    """Values seen only as values (never as masks) that are unions of at least two single-bit values."""
    singles = sorted(cluster.pattern for cluster in clusters if is_single_bit(cluster.pattern))
    return [
        cluster
        for cluster in clusters
        if cluster.pattern
        and not is_single_bit(cluster.pattern)
        and not cluster.has_any(BIT_KINDS)
        and is_union_of(cluster.pattern, singles)
    ]


def _order(clusters: Sequence[ValueCluster], kind: str, width: int, signed: bool) -> List[ValueCluster]:
    if kind == FLAGS:
        return sorted(clusters, key=lambda c: (0 if c.pattern == 0 else 1 if is_single_bit(c.pattern) else 2, c.pattern))
    return sorted(clusters, key=lambda c: to_signed(c.pattern, width) if signed else c.pattern)


def _kind_counts(observations: Sequence[Observation]) -> Tuple[Tuple[str, int], ...]:
    counts: Dict[str, int] = {}
    for observation in observations:
        counts[observation.kind] = counts.get(observation.kind, 0) + 1
    return tuple((kind, counts[kind]) for kind in KINDS if kind in counts)


def plan_enum(observations: Sequence[Observation], options: ForgeOptions) -> EnumPlan:
    """Plan an enumeration for ``observations`` (see the module documentation).

    Raises :class:`~.errors.PlanError` when nothing is left to make an enumeration of
    (no observations, none that fit the width, or more distinct values than
    ``options.max_members``).
    """
    if not isinstance(options, ForgeOptions):
        raise TypeError("options must be ForgeOptions")
    for observation in observations:
        if not isinstance(observation, Observation):
            raise TypeError("observations must be Observation objects")
    used = [item for item in observations if options.include_assignments or item.kind != KIND_ASSIGN]
    if not used:
        if observations:
            raise PlanError("the variable is only assigned constants; count assignments to use them")
        raise PlanError("no constant is switched on, compared with, bit-tested against or assigned to the variable")
    width, width_reason = choose_width(options.var_width, (item.size for item in used), [item.value for item in used])
    clustering: Clustering = cluster_observations(used, width)
    if not clustering.clusters:
        raise PlanError(f"none of the observed values fits in {width} bytes")
    if len(clustering.clusters) > options.max_members:
        raise PlanError(
            f"the variable is used with {len(clustering.clusters)} distinct values; "
            f"more than {options.max_members} do not look like an enumeration"
        )
    detected = classify(clustering.clusters)
    if options.kind == AUTO or options.kind == detected.kind:
        classification = detected
    else:
        classification = Classification(options.kind, (f"chosen instead of the detected {detected.kind} values",))
    kind = classification.kind
    signed, sign_reason = choose_signedness(
        clustering.patterns,
        width,
        kind=kind,
        var_signed=options.var_signed,
        signed_votes=options.signed_votes,
        unsigned_votes=options.unsigned_votes,
    )
    combined = _combinations(clustering.clusters) if kind == FLAGS else []
    combined_patterns = {cluster.pattern for cluster in combined}
    ordered = _order([c for c in clustering.clusters if c.pattern not in combined_patterns], kind, width, signed)
    base = derive_base(
        options.var_name, options.function_name, auto_named=options.auto_named, register_names=options.register_names
    )
    prefix = normalize_prefix(options.prefix) or derive_prefix(base)
    names = assign_member_names(
        [cluster.pattern for cluster in ordered],
        kind=kind,
        prefix=prefix,
        width=width,
        signed=signed,
        taken=options.taken_member_names,
    )
    members = tuple(
        EnumMember(name, to_signed(cluster.pattern, width) if signed else cluster.pattern, cluster.count, cluster.kinds)
        for name, cluster in zip(names, ordered)
    )
    by_pattern = {cluster.pattern: name for name, cluster in zip(names, ordered)}
    combinations = tuple(
        (cluster.pattern, tuple(by_pattern[bit] for bit in sorted(by_pattern) if is_single_bit(bit) and cluster.pattern & bit))
        for cluster in combined
    )
    requested = options.enum_name.strip()
    derived = derive_enum_name(base)
    if requested:
        enum_name = sanitize_identifier(requested, derived)
    else:
        enum_name = unique_type_name(derived, options.taken_type_names)
    layout = Layout(width, signed, width_reason, sign_reason)
    return EnumPlan(
        enum_name,
        prefix,
        width,
        signed,
        kind,
        members,
        classification,
        detected,
        layout,
        clustering.dropped,
        len(used),
        _kind_counts(used),
        len(clustering.clusters),
        combinations,
    )


def _check_pairs(value: object, name: str) -> None:
    if not isinstance(value, tuple) or not all(
        isinstance(entry, tuple) and len(entry) == 2 and is_name(entry[0]) and is_value(entry[1]) for entry in value
    ):
        raise ValueError(f"{name} must be a tuple of (name, 64-bit value) pairs")


@dataclass(frozen=True)
class Decision:
    """What the adapter applies.

    ``members`` is the complete enumeration after the change (``(name, value)``, values
    read the way the enumeration reads them); ``additions`` are the members to append
    in :data:`MODE_APPEND` (and all members otherwise).  ``retype`` says whether the
    variable gets the enumeration as its type.

    A new enumeration (:data:`MODE_CREATE`) is named with a C identifier.  Appending to
    or replacing an existing one uses the name the file already has, which may be
    qualified (``Foo::Color``): any single line of 1 to
    :data:`~.model.MAX_NAME_LENGTH` characters.
    """

    mode: str
    name: str
    width: int
    signed: bool
    members: Tuple[Tuple[str, int], ...]
    additions: Tuple[Tuple[str, int], ...] = ()
    notes: Tuple[str, ...] = ()
    retype: bool = True

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        valid_name = is_identifier(self.name) if self.mode == MODE_CREATE else is_name(self.name)
        if not valid_name:
            raise ValueError(f"{self.name!r} is not a valid enumeration name")
        if not is_int(self.width) or self.width not in NATURAL_WIDTHS:
            raise ValueError("width must be 1, 2, 4 or 8 bytes")
        _check_bool(self.signed, "signed")
        _check_bool(self.retype, "retype")
        _check_pairs(self.members, "members")
        _check_pairs(self.additions, "additions")


def _pairs(members: Sequence[EnumMember]) -> Tuple[Tuple[str, int], ...]:
    return tuple((member.name, member.value) for member in members)


def _listed(items: Sequence[str]) -> str:
    shown = list(items[:_MAX_LISTED])
    more = len(items) - len(shown)
    return ", ".join(shown) + (f" and {more} more" if more > 0 else "")


@dataclass(frozen=True)
class Proposal:
    """A plan placed in the file: a new enumeration, or a merge into an existing one."""

    plan: EnumPlan
    merge: Optional[MergeResult] = None
    width_note: str = ""
    truncated: bool = False
    """The evidence was only partly read: the counts in :meth:`summary` are lower bounds."""

    @property
    def name(self) -> str:
        return self.merge.name if self.merge is not None else self.plan.name

    @property
    def width(self) -> int:
        return self.merge.width if self.merge is not None else self.plan.width

    @property
    def signed(self) -> bool:
        return self.merge.signed if self.merge is not None else self.plan.signed

    @property
    def members(self) -> Tuple[EnumMember, ...]:
        return self.merge.members if self.merge is not None else self.plan.members

    @property
    def additions(self) -> Tuple[EnumMember, ...]:
        return self.merge.additions if self.merge is not None else self.plan.members

    def c_text(self, header: str = "") -> str:
        """The declaration shown in the preview, with the evidence of each member as a comment."""
        notes = evidence_notes(self.members)
        if self.merge is not None:
            for member in self.merge.additions:
                notes[member.name] = f"new: {notes[member.name]}" if member.name in notes else "new"
        return render_c_enum(self.name, self.width, self.signed, _pairs(self.members), header=header, notes=notes)

    def notes(self) -> Tuple[str, ...]:
        """What the user should know before applying (merges, skipped values, width differences)."""
        notes: List[str] = []
        if self.merge is not None:
            merge = self.merge
            existing = sum(1 for member in merge.members if member.existing)
            notes.append(
                f"{merge.name} already exists with {existing} member{'s' if existing != 1 else ''}: "
                f"{len(merge.additions)} new member{'s are' if len(merge.additions) != 1 else ' is'} appended "
                "and no existing member is renamed"
            )
            if merge.kept:
                notes.append(f"values that already have members keep their names: {_listed([name for name, _ in merge.kept])}")
            if merge.renamed:
                notes.append(f"renamed because the name is taken: {_listed([f'{old} -> {new}' for old, new in merge.renamed])}")
            if merge.skipped:
                values = [format_value(member.value) for member in merge.skipped]
                notes.append(f"left out because they do not fit in {merge.width} bytes: {_listed(values)}")
            if merge.unfit:
                texts = [f"{member.name} = {format_value(member.value)}" for member in merge.unfit]
                notes.append(
                    f"existing members whose values do not fit in {merge.width} bytes are kept unchanged "
                    f"and matched with no observed value: {_listed(texts)}"
                )
        if self.plan.dropped:
            values = sorted({format_value(item.value) for item in self.plan.dropped})
            notes.append(f"left out because they do not fit in {self.plan.width} bytes: {_listed(values)}")
        if self.plan.combinations:
            notes.append(f"combinations of flags are not added as members: {_listed(self._combination_texts())}")
        if self.width_note:
            notes.append(self.width_note)
        return tuple(notes)

    def _combination_texts(self) -> List[str]:
        """``0x5 = FLAGS_FLAG_0 | FLAGS_FLAG_2``: in the final member names (after a merge), else the planned ones."""
        final: Dict[int, str] = {}
        for member in self.members:
            pattern = normalize(member.value, self.width)  # an existing member that does not fit names no bit
            if pattern is not None and is_single_bit(pattern):
                final.setdefault(pattern, member.name)
        texts = []
        for value, names in self.plan.combinations:
            bits = [bit for bit in sorted(final) if value & bit]
            parts = [final[bit] for bit in bits] if sum(bits) == value else list(names)
            texts.append(f"{format_value(value)} = {' | '.join(parts)}")
        return texts

    def summary(self) -> Tuple[str, ...]:
        """Lines describing the evidence and the decisions, for the preview and the log."""
        plan = self.plan
        values = plan.value_count
        evidence = ", ".join(
            f"{count} {KIND_PLURALS[kind] if count != 1 else KIND_LABELS[kind]}" for kind, count in plan.kind_counts
        )
        least = "at least " if self.truncated else ""
        lines = [
            f"Evidence: {least}{plan.observation_count} observation{'s' if plan.observation_count != 1 else ''} of "
            f"{least}{values} value{'s' if values != 1 else ''} ({evidence}).",
            f"Kind: {plan.kind} ({plan.classification.reason}).",
            f"Layout: {plan.width} byte{'s' if plan.width != 1 else ''}, {'signed' if plan.signed else 'unsigned'} "
            f"({plan.layout.width_reason}; {plan.layout.sign_reason}).",
        ]
        lines.extend(f"Note: {note}." for note in self.notes())
        return tuple(lines)

    def decision(self, *, retype: bool = True) -> Decision:
        notes = self.notes()
        if self.merge is not None:
            return Decision(
                MODE_APPEND,
                self.name,
                self.width,
                self.signed,
                _pairs(self.merge.members),
                _pairs(self.merge.additions),
                notes,
                retype,
            )
        members = _pairs(self.plan.members)
        return Decision(MODE_CREATE, self.name, self.width, self.signed, members, members, notes, retype)


def propose(
    observations: Sequence[Observation],
    options: ForgeOptions,
    *,
    enums: Optional[Mapping[str, ExistingEnum]] = None,
    other_types: AbstractSet[str] = frozenset(),
    truncated: bool = False,
) -> Proposal:
    """Plan an enumeration and place it among the file's types.

    ``enums`` maps the names of existing enumerations to their contents.  The plan is
    merged into the one ``options.enum_name`` names exactly (a qualified name such as
    ``Foo::Color`` included, which a new enumeration could not be given), or else into
    the one its own name matches.  ``other_types`` are the names of existing types that
    are not enumerations; a plan named like one of them is refused.  ``truncated``
    says that ``observations`` were only partly read (see :attr:`Proposal.truncated`).
    """
    if not isinstance(truncated, bool):
        raise TypeError("truncated must be a bool")
    enums = enums or {}
    plan = plan_enum(observations, options)
    requested = options.enum_name.strip()
    target = requested if requested and requested in enums else plan.name if plan.name in enums else None
    if target is not None:
        existing = enums[target]
        if not isinstance(existing, ExistingEnum):
            raise TypeError("enums must map names to ExistingEnum objects")
        # Plan again without the existing members' names: the merge keeps those members
        # and reports every proposed name it has to change because of them.
        taken = options.taken_member_names - existing.names
        plan = plan_enum(observations, replace(options, enum_name=plan.name, taken_member_names=taken))
        merge = merge_members(existing, plan.members, taken=taken)
        if not merge.kept and not merge.additions:
            # Every planned member was skipped: nothing observed can be a value of this enumeration.
            raise PlanError(
                f"none of the observed values fits in {existing.width} byte{'s' if existing.width != 1 else ''}, "
                f"the width of {existing.name}"
            )
        note = ""
        if options.var_width and existing.width != options.var_width:
            note = f"{existing.name} is {existing.width} bytes wide and the variable {options.var_width}"
        return Proposal(plan, merge, note, truncated)
    if plan.name in other_types:
        raise PlanError(f"a type named {plan.name} already exists and is not an enumeration; choose another name")
    return Proposal(plan, truncated=truncated)


def decision_from_text(
    text: str,
    *,
    fallback_name: str,
    width: int,
    signed: bool,
    enums: Optional[Mapping[str, ExistingEnum]] = None,
    other_types: AbstractSet[str] = frozenset(),
    var_width: int = 0,
    retype: bool = True,
) -> Decision:
    """A :class:`Decision` for C text the user edited in the preview.

    The text is applied exactly as written: an enumeration that already exists is
    defined anew (:data:`MODE_REPLACE`), otherwise a new one is created.  A declaration
    without a name gets ``fallback_name``; one without an underlying type gets ``width``
    and ``signed``.  The name must be a C identifier, or the (possibly qualified) name
    of an existing enumeration.  Raises :class:`~.errors.ParseError` for text that
    cannot be read and :class:`~.errors.PlanError` for a name that belongs to another
    kind of type.
    """
    enums = enums or {}
    spec = parse_c_enum(text, default_width=width, default_signed=signed)
    name = spec.name or fallback_name
    if not (is_identifier(name) or (is_name(name) and name in enums)):
        shown = name if not isinstance(name, str) or len(name) <= 64 else name[:61] + "..."
        raise ParseError(f"{shown!r} is not a valid enumeration name (a new enumeration needs a C identifier)")
    if name in other_types:
        raise PlanError(f"a type named {name} already exists and is not an enumeration; choose another name")
    final_width = spec.width if spec.width is not None else width
    final_signed = bool(spec.signed) if spec.signed is not None else signed
    members = []
    for member, value in spec.members:
        pattern = value & width_mask(final_width)  # parse_c_enum checked that the value fits the width
        members.append((member, to_signed(pattern, final_width) if final_signed else pattern))
    notes: List[str] = []
    mode = MODE_REPLACE if name in enums else MODE_CREATE
    if mode == MODE_REPLACE:
        notes.append(f"{name} already exists; it is replaced by the edited text")
    if var_width and final_width != var_width:
        notes.append(f"{name} is {final_width} bytes wide and the variable {var_width}")
    pairs = tuple(members)
    return Decision(mode, name, final_width, final_signed, pairs, pairs, tuple(notes), retype)


def summarize_ignored(
    ignored: Sequence[Ignored], limit: int = _MAX_LISTED, *, truncated: bool = False
) -> Tuple[str, ...]:
    """Distinct reasons constants were ignored, at most ``limit`` of them, most frequent first.

    ``truncated`` says that more constants were ignored than ``ignored`` holds: every
    count is then a lower bound and is shown as ``(at least xN)``.
    """
    if not is_int(limit) or limit < 0:
        raise ValueError("limit must be a non-negative integer")
    counts: Dict[str, int] = {}
    for item in ignored:
        if not isinstance(item, Ignored):
            raise TypeError("ignored must be Ignored objects")
        counts[item.reason] = counts.get(item.reason, 0) + 1
    ordered = sorted(counts.items(), key=lambda entry: (-entry[1], entry[0]))
    if truncated:
        return tuple(f"{reason} (at least x{count})" for reason, count in ordered[:limit])
    return tuple(f"{reason} (x{count})" if count > 1 else reason for reason, count in ordered[:limit])
