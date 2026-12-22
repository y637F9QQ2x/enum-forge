"""Seeded fuzzing of the core.

Each test runs at least 2000 iterations from a fixed seed, so failures are reproducible
(the cancelled walks, each over a thousand nodes or more so that the walk is polled,
run 500).  Malformed input may only raise the core's own errors; results must satisfy
the stated invariants.
"""

from __future__ import annotations

import random
import string

import pytest

from enum_forge.core.cenum import parse_c_enum, render_c_enum
from enum_forge.core.cluster import fits, normalize
from enum_forge.core.errors import EnumForgeError, ParseError, PlanError
from enum_forge.core.extract import collect_observations, line_candidates, rank_candidates
from enum_forge.core.forge import KIND_CHOICES, ForgeOptions, plan_enum, propose
from enum_forge.core.iltree import NodeInfo, TreeLimits, build_tree
from enum_forge.core.merge import ExistingEnum, merge_members, resolve_implicit_values
from enum_forge.core.model import KINDS, EnumMember, ILExpr, Observation, VarRef
from enum_forge.core.naming import is_identifier

ITERATIONS = 2000
STOP_SCENARIOS = 500
SEED = 1337
WIDTHS = (1, 2, 4, 8)
IDENTITIES = ((1, 0, 10), (1, 0, 11), (0, 0, -8), (1, 1, 10))


def random_value(r: random.Random) -> int:
    choice = r.randrange(6)
    if choice == 0:
        return r.randint(-300, 300)
    if choice == 1:
        return 1 << r.randrange(64)
    if choice == 2:
        bits = r.choice((8, 16, 32, 64))
        return (1 << bits) - 1 - r.randrange(4)
    if choice == 3:
        return -(1 << r.randrange(63))
    if choice == 4:
        return r.randrange(1 << 64)
    return r.randint(-(1 << 63), (1 << 64) - 1)


def random_observations(r: random.Random, count: int) -> list:
    return [
        Observation(random_value(r), r.choice(KINDS), r.choice((0, 1, 2, 4, 8, 3)), r.choice((None, r.randrange(1 << 32))))
        for _ in range(count)
    ]


def test_fuzz_plan_enum_invariants():
    r = random.Random(SEED)
    for _ in range(ITERATIONS):
        observations = random_observations(r, r.randrange(0, 12))
        options = ForgeOptions(
            var_name=r.choice(("arg1", "state", "", "rax_1", "msgType", "x y")),
            function_name=r.choice(("", "sub_401000", "Ns::Cls::method")),
            var_width=r.choice((0, 1, 2, 4, 8)),
            var_signed=r.choice((None, True, False)),
            kind=r.choice(KIND_CHOICES),
            include_assignments=r.random() < 0.7,
            prefix=r.choice(("", "P", "my prefix", "9x", "int")),
            taken_member_names=frozenset(r.sample(["P_0x1", "STATE_0x0", "ARG1_FLAG_0"], r.randrange(3))),
        )
        try:
            plan = plan_enum(observations, options)
        except PlanError:
            continue
        names = [member.name for member in plan.members]
        assert len(set(names)) == len(names)
        assert all(is_identifier(name) for name in names)
        assert not set(names) & options.taken_member_names
        assert is_identifier(plan.name)
        values = [member.value for member in plan.members]
        assert all(fits(value, plan.width) for value in values)
        patterns = [normalize(value, plan.width) for value in values]
        assert len(set(patterns)) == len(patterns)
        if not plan.signed:
            assert all(value >= 0 for value in values)
        text = render_c_enum(plan.name, plan.width, plan.signed, [(m.name, m.value) for m in plan.members])
        spec = parse_c_enum(text)
        assert spec.members == tuple((m.name, m.value) for m in plan.members)


def _mutate(r: random.Random, text: str) -> str:
    chars = list(text)
    for _ in range(r.randrange(1, 4)):
        operation = r.randrange(4)
        position = r.randrange(len(chars) + 1)
        if operation == 0 and chars:
            del chars[min(position, len(chars) - 1)]
        elif operation == 1:
            chars.insert(position, r.choice(string.printable + "€"))
        elif operation == 2 and chars:
            chars[min(position, len(chars) - 1)] = r.choice("{}=,;:()<>|&^~-+*/%'0x9AZ_ \n")
        else:
            chars.insert(position, r.choice(("/*", "*/", "//", "<<", "0x", "enum ", "typedef ", "uint8_t ", "~")))
    return "".join(chars)


def test_fuzz_parse_c_enum_raises_only_parse_errors():
    r = random.Random(SEED + 1)
    base = render_c_enum("e_t", 4, True, [("A", -1), ("B", 0), ("C", 0x10)], header="hdr", notes={"A": "x"})
    seeds = [base, "typedef enum { A = 1 << 3, B = A | 4, C } t;", "enum class k : uint8_t { X = 0b1, Y = 0o7 };"]
    accepted = 0
    for _ in range(ITERATIONS):
        text = _mutate(r, r.choice(seeds))
        try:
            spec = parse_c_enum(text, default_width=r.choice((None, 1, 2, 4, 8)), default_signed=r.choice((None, True)))
        except ParseError:
            continue
        accepted += 1
        names = [name for name, _ in spec.members]
        assert len(names) == len(set(names)) and spec.members
        assert all(is_identifier(name) for name in names)
        if spec.width is not None:
            assert all(fits(value, spec.width) for _, value in spec.members)
    assert accepted > 50


def random_tree(r: random.Random, depth: int = 0) -> ILExpr:
    leaf = depth > 4 or r.random() < 0.3
    if leaf:
        choice = r.randrange(3)
        if choice == 0:
            identity = r.choice(IDENTITIES)
            version = r.choice((-1, -1, 0, 1, 2))
            return ILExpr("VAR_SSA" if version >= 0 else "VAR", size=r.choice((0, 1, 4, 8)), var=VarRef(identity, version))
        if choice == 1:
            return ILExpr(r.choice(("CONST", "CONST_PTR")), size=r.choice((0, 1, 2, 4, 8)), constant=random_value(r))
        return ILExpr("NOP")
    op = r.choice(
        ("SWITCH", "CASE", "CMP_E", "CMP_NE", "CMP_SLT", "CMP_UGE", "AND", "OR", "TEST_BIT", "ASSIGN", "VAR_INIT",
         "VAR_INIT_SSA", "VAR_PHI", "BLOCK", "IF", "ZX", "SX", "LOW_PART", "ADD")
    )
    roles = {
        "SWITCH": ("condition", "cases", "cases", "default"),
        "CASE": ("values", "values", "body"),
        "IF": ("condition", "true", "false"),
        "BLOCK": ("body", "body", "body"),
        "ZX": ("src",),
        "SX": ("src",),
        "LOW_PART": ("src",),
        "ASSIGN": ("dest", "src"),
        "VAR_INIT": ("src",),
        "VAR_INIT_SSA": ("src",),
        "VAR_PHI": (),
    }.get(op, ("left", "right"))
    children = tuple((role, random_tree(r, depth + 1)) for role in roles)
    var = VarRef(r.choice(IDENTITIES), r.choice((-1, 0, 3))) if op in ("VAR_INIT", "VAR_INIT_SSA", "VAR_PHI") else None
    sources = tuple(VarRef(r.choice(IDENTITIES), r.randrange(4)) for _ in range(r.randrange(3))) if op == "VAR_PHI" else ()
    return ILExpr(op, children, size=r.choice((0, 1, 4, 8)), address=r.choice((None, 0x401000)), var=var, sources=sources, index=r.randrange(1000))


def test_fuzz_extraction_and_planning_end_to_end():
    r = random.Random(SEED + 2)
    for _ in range(ITERATIONS):
        root = random_tree(r)
        target = r.choice(IDENTITIES)
        collection = collect_observations(root, target, follow_copies=r.random() < 0.8)
        assert all(isinstance(item, Observation) for item in collection.observations)
        assert target not in collection.copies
        ranked = rank_candidates(root)
        assert [c.identity for c in ranked] == sorted({c.identity for c in ranked}, key=[c.identity for c in ranked].index)
        line_candidates(root, root)
        try:
            proposal = propose(collection.observations, ForgeOptions(var_name="v", var_width=r.choice((0, 4))))
        except PlanError:
            continue
        assert proposal.c_text().startswith("enum ")


def _is_subsequence(part, whole) -> bool:
    remaining = iter(whole)
    return all(any(item == candidate for candidate in remaining) for item in part)


def test_fuzz_stopped_walks_return_part_of_the_evidence():
    """A cancel at any poll, by any kind of answer, never raises and only ever drops evidence.

    Each random function (a block of statements drawn from a few random trees, mostly
    large enough for the walks to be polled) is stopped in four different ways.
    """
    r = random.Random(SEED + 8)
    scenarios = 0
    stops = 0
    while scenarios < STOP_SCENARIOS:
        pool = [random_tree(r) for _ in range(r.randrange(1, 6))]
        root = ILExpr("BLOCK", tuple(("body", r.choice(pool)) for _ in range(r.randrange(30, 120))))
        target = r.choice(IDENTITIES)
        follow = r.random() < 0.8
        full = collect_observations(root, target, follow_copies=follow)
        for _ in range(4):
            scenarios += 1
            stop_at = r.choice((0, 0, 1, 2))
            answer = r.choice((True, 1, "yes", RuntimeError("core")))
            polls = []

            def should_stop():
                polls.append(None)
                if len(polls) <= stop_at:
                    return r.choice((False, 0, None, ""))
                if isinstance(answer, Exception):
                    raise answer
                return answer

            stopped = collect_observations(root, target, follow_copies=follow, should_stop=should_stop)
            requested = len(polls) > stop_at
            stops += requested
            assert len(polls) <= stop_at + 1  # once asked to stop, the walks never ask again
            assert stopped.truncated == (full.truncated or requested)
            assert _is_subsequence(stopped.observations, full.observations)
            assert stopped.copies <= full.copies
            if not requested:
                assert stopped == full
        ranked = rank_candidates(root, should_stop=lambda: r.random() < 0.5)
        assert all(candidate.observations >= 1 for candidate in ranked)
    assert stops >= STOP_SCENARIOS // 4  # the random functions are large enough to be stopped often


def test_fuzz_merge_preserves_existing_members():
    r = random.Random(SEED + 3)
    for _ in range(ITERATIONS):
        width = r.choice(WIDTHS)
        signed = r.random() < 0.5
        existing_members = []
        for index in range(r.randrange(0, 6)):
            value = r.choice((None, normalize(random_value(r) & ((1 << (8 * width)) - 1), width)))
            existing_members.append((f"E{index}", value))
        existing = ExistingEnum("e", width, signed, tuple(existing_members))
        proposed = [
            EnumMember(r.choice(("E0", "E1", "N", "N_2", "M")), random_value(r), r.randrange(3)) for _ in range(r.randrange(0, 6))
        ]
        result = merge_members(existing, proposed, taken=frozenset({"M"}))
        kept_names = [member.name for member in result.members if member.existing]
        assert kept_names == [name for name, _ in existing_members]
        names = [member.name for member in result.members]
        additions = [member.name for member in result.additions]
        assert len(set(additions)) == len(additions)
        assert not set(additions) & set(kept_names) and "M" not in additions
        assert len(names) == len(existing_members) + len(additions)
        patterns = [normalize(m.value, width) for m in result.additions]
        existing_patterns = {normalize(m.value, width) for m in result.members if m.existing}
        assert not set(patterns) & existing_patterns and len(set(patterns)) == len(patterns)


class _Obj:
    def __init__(self, info, children):
        self.info = info
        self.children = children


def test_fuzz_build_tree_never_raises():
    r = random.Random(SEED + 4)
    junk = (None, 3, "x", -1, 1 << 80, VarRef((1, 0, 1)), (1, 2), [VarRef((1, 0, 1)), 4], ("a", "b"), 2.5)

    def describe(obj):
        if isinstance(obj, _Obj):
            if obj.info == "raise":
                raise RuntimeError("core")
            return obj.info
        return None

    for _ in range(ITERATIONS):
        nodes = []
        for _ in range(r.randrange(1, 12)):
            info = r.choice(
                (
                    "raise",
                    None,
                    NodeInfo(r.choice(("CONST", "VAR", "bad op", 7, "SWITCH")), (), r.choice(junk), r.choice(junk),
                             r.choice(junk), r.choice(junk), r.choice(junk), r.choice(junk)),
                )
            )
            nodes.append(_Obj(info, []))
        for index, node in enumerate(nodes[1:], 1):
            parent = nodes[r.randrange(index)]
            if isinstance(parent.info, NodeInfo):
                parent.info = NodeInfo(
                    parent.info.op,
                    tuple(parent.info.children) + ((r.choice(("left", "cases", "bad role", 3)), node),),
                    parent.info.size,
                    parent.info.address,
                    parent.info.var,
                    parent.info.constant,
                    parent.info.sources,
                    parent.info.index,
                )
        tree = build_tree(nodes[0], describe, TreeLimits(max_nodes=r.randrange(1, 20), max_depth=r.randrange(1, 6)))
        assert tree.nodes >= 1
        if tree.root is not None:
            assert isinstance(tree.root, ILExpr)


def test_fuzz_errors_are_enum_forge_errors():
    r = random.Random(SEED + 5)
    for _ in range(ITERATIONS):
        try:
            plan_enum(random_observations(r, r.randrange(0, 3)), ForgeOptions(var_width=r.choice((0, 3, 4, 16))))
        except EnumForgeError as exc:
            assert str(exc)


def test_fuzz_naming_of_hostile_names():
    from enum_forge.core.naming import derive_base, derive_enum_name, derive_prefix, function_stem, is_auto_name

    r = random.Random(SEED + 6)
    pieces = ("?", "??0", "??_G", "@", "@@", "_Z", "N", "K", "3abc", "12", "E", "::", "<", ">", "(", ")", "`", "'",
              "arg", "1", "_", "var_", "rax", " ", "é", "١", "²", "A", "b", "$", "~", "operator", "\n")
    for _ in range(ITERATIONS):
        function = "".join(r.choice(pieces) for _ in range(r.randrange(0, 12)))
        name = "".join(r.choice(pieces) for _ in range(r.randrange(0, 8)))
        stem = function_stem(function)
        assert isinstance(stem, str) and len(stem) <= 1024
        base = derive_base(name, function, auto_named=r.choice((None, True, False)))
        assert is_identifier(derive_prefix(base)) and is_identifier(derive_enum_name(base))
        assert isinstance(is_auto_name(name), bool)


def test_fuzz_merges_never_rename_existing_members():
    r = random.Random(SEED + 7)
    names = ("state_t", "Foo::Color", "ns::Kind", "plain")
    merged = parsed = unfits = 0
    for _ in range(ITERATIONS):
        width = r.choice(WIDTHS)
        target = r.choice(names)
        members = []
        for index in range(r.randrange(0, 6)):
            label = r.choice(("RED", "V_0x1", "Ns::Odd", f"USER_{index}", "V_FLAG_0", "V_NEG_0x1"))
            if label not in [name for name, _ in members]:
                value = r.choice((None, r.randrange(-3, 70), (1 << (8 * width)) - 1))
                members.append((label, value if value is None or fits(value, width) else None))
        existing = ExistingEnum(target, width, r.random() < 0.5, tuple(members))
        observations = random_observations(r, r.randrange(1, 10))
        options = ForgeOptions(
            var_name="v", var_width=r.choice((0, width)), enum_name=r.choice((target, "", "other_t")), kind=r.choice(KIND_CHOICES)
        )
        try:
            proposal = propose(observations, options, enums={target: existing})
        except PlanError:
            continue
        decision = proposal.decision(retype=r.random() < 0.5)
        if proposal.merge is None:
            assert decision.mode == "create" and is_identifier(decision.name)
            continue
        assert decision.mode == "append" and decision.name == target
        merged += 1
        kept = [name for name, _ in decision.members[: len(members)]]
        assert kept == [name for name, _ in members]  # every existing name, in order, untouched
        added = [name for name, _ in decision.additions]
        assert not set(added) & set(kept) and len(set(added)) == len(added)
        # (an implicit value past the 64-bit range wraps, as a 64-bit counter does)
        resolved = [(name, value if value < 1 << 64 else value - (1 << 64)) for name, value in resolve_implicit_values(members)]
        unfit = [(name, value) for name, value in resolved if normalize(value, width) is None]
        # An implicit value past the width (0xFF then 0x100 in one byte) is never masked into another value.
        assert [(m.name, m.value) for m in proposal.merge.unfit] == unfit
        for (name, value), (shown_name, shown) in zip(resolved, decision.members[: len(members)]):
            pattern = normalize(value, width)
            assert shown_name == name and (shown == value if pattern is None else normalize(shown, width) == pattern)
        if all(is_identifier(name) for name, _ in members):
            if unfit:
                unfits += 1
                with pytest.raises(ParseError):  # the preview shows the true value, which the width cannot hold
                    parse_c_enum(proposal.c_text())
                continue
            parsed += 1
            spec = parse_c_enum(proposal.c_text())
            assert spec.name == target and [name for name, _ in spec.members] == [name for name, _ in decision.members]
    assert merged > 200 and parsed > 100 and unfits > 0  # the merge path is really exercised
