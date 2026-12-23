from __future__ import annotations

import pytest

from enum_forge.core import extract
from enum_forge.core.extract import (
    MAX_ALIASES,
    Collection,
    aliases_of,
    collect_observations,
    constant_of,
    copy_edges,
    enclosing_switch,
    line_candidates,
    rank_candidates,
    sites,
    strip_casts,
    var_of,
    variables_in,
    walk,
)
from enum_forge.core.iltree import POLL_INTERVAL, TreeLimits
from enum_forge.core.model import (
    KIND_ASSIGN,
    KIND_BIT_CLEAR,
    KIND_BIT_SET,
    KIND_BIT_TEST,
    KIND_CASE,
    KIND_EQUAL,
    ILExpr,
    Observation,
    VarRef,
)
from il import (
    X,
    Y,
    Z,
    and_,
    assign,
    binary,
    block,
    case,
    cast,
    cmp_e,
    cmp_ne,
    const,
    if_,
    or_,
    phi,
    ref,
    switch,
    var,
    var_init,
)


def observed(root, target=X, **kw):
    return [(o.value, o.kind) for o in collect_observations(root, target, **kw).observations]


# ------------------------------------------------------------------ helpers


def test_strip_casts_and_leaf_readers():
    wrapped = cast("ZX", cast("SX", cast("LOW_PART", var())))
    assert strip_casts(wrapped).op == "VAR"
    assert var_of(wrapped) == ref()
    assert constant_of(cast("ZX", const(7))) == 7
    assert constant_of(const(0x401000, op="CONST_PTR")) == 0x401000
    assert constant_of(var()) is None and var_of(const(1)) is None
    assert strip_casts(None) is None and var_of(None) is None and constant_of(None) is None
    assert strip_casts(ILExpr("ZX")) is None  # a cast without an operand


def test_cast_chains_are_bounded():
    node = var()
    for _ in range(40):
        node = cast("ZX", node)
    assert strip_casts(node).op == "ZX"  # gave up after the bound; never loops forever


def test_walk_orders_and_inherits_addresses():
    root = block(if_(cmp_e(var(), const(1)), true=block(assign(var(), const(2)))), address=0x1000)
    seen = [(node.op, address) for node, address in walk(root)]
    assert seen[0] == ("BLOCK", 0x1000)
    assert [op for op, _ in seen] == ["BLOCK", "IF", "CMP_E", "VAR", "CONST", "BLOCK", "ASSIGN", "VAR", "CONST"]
    assert all(address == 0x1000 for _, address in seen)
    shallow = [node.op for node, _ in walk(if_(cmp_e(var(), const(1)), true=block(assign(var(), const(2)))), shallow=True)]
    assert shallow == ["IF", "CMP_E", "VAR", "CONST"]


# ------------------------------------------------------- stopping (cancel)


def comparisons(count, target=X, start=0):
    """``count`` comparisons of ``target`` with ``start``, ``start + 1``, ... (three nodes each)."""
    return [cmp_e(var(target), const(start + n)) for n in range(count)]


def test_walk_can_be_stopped():
    root = block(*comparisons(2000))  # 6001 nodes
    asked = []

    def stop():
        asked.append(True)
        return True

    assert len(list(walk(root, should_stop=stop))) == POLL_INTERVAL and asked == [True]
    polls = []
    assert len(list(walk(root, should_stop=lambda: polls.append(1)))) == 6001  # a falsy answer goes on
    assert len(polls) == 6001 // POLL_INTERVAL

    def broken():
        raise RuntimeError("core")

    assert len(list(walk(root, should_stop=broken))) == POLL_INTERVAL  # a failing check counts as a stop
    assert len(list(walk(block(), should_stop=stop))) == 1 and asked == [True]  # never asked before a full interval
    assert [node.op for node, _ in walk(root, shallow=True, should_stop=stop)] == ["BLOCK"]


def test_collect_observations_can_be_stopped():
    root = block(var_init(Y, var(X)), *comparisons(3000, Y))
    nodes = len(list(walk(root)))
    full = collect_observations(root, X)
    assert len(full.observations) == 3000 and not full.truncated and full.copies == frozenset({Y})
    polls = []
    assert collect_observations(root, X, should_stop=lambda: polls.append(1)) == full
    assert len(polls) == 3 * (nodes // POLL_INTERVAL)  # the alias, copy and evidence walks all poll
    asked = []

    def stop():
        asked.append(True)
        return True

    stopped = collect_observations(root, X, should_stop=stop)
    assert stopped.truncated and 0 < len(stopped.observations) < POLL_INTERVAL
    assert stopped.observations == full.observations[: len(stopped.observations)]
    assert stopped.copies == frozenset({Y}) and asked == [True]  # a stop is remembered: asked once
    lone = collect_observations(root, Y, follow_copies=False, should_stop=stop)
    assert lone.truncated and len(lone.observations) < POLL_INTERVAL


def test_aliases_of_can_be_stopped():
    root = block(*comparisons(2000, Y), var_init(Y, var(X)))  # the copy comes last
    assert aliases_of(root, X) == (frozenset({ref(X), ref(Y)}), False)
    assert aliases_of(root, X, should_stop=lambda: False) == (frozenset({ref(X), ref(Y)}), False)
    assert aliases_of(root, X, should_stop=lambda: True) == (frozenset({ref(X)}), True)
    assert aliases_of(root, X, follow_copies=False, should_stop=lambda: True) == (frozenset({ref(X)}), True)
    assert aliases_of(root, X, follow_copies=False, should_stop=lambda: False) == (frozenset({ref(X)}), False)


def test_rank_candidates_can_be_stopped():
    root = block(*comparisons(2000), *comparisons(3, Y))
    assert [candidate.identity for candidate in rank_candidates(root)] == [X, Y]
    assert rank_candidates(root, should_stop=lambda: False) == rank_candidates(root)
    stopped = rank_candidates(root, should_stop=lambda: True)
    assert [candidate.identity for candidate in stopped] == [X] and stopped[0].values < POLL_INTERVAL


# -------------------------------------------------------------------- sites


def test_switch_cases():
    root = switch(var(size=2), case(0, 1), case(5, address=0x2000), ILExpr("NOP"), address=0x1000)
    found = collect_observations(root, X).observations
    assert [(o.value, o.kind, o.size) for o in found] == [(0, KIND_CASE, 4), (1, KIND_CASE, 4), (5, KIND_CASE, 4)]
    assert [o.address for o in found] == [0x1000, 0x1000, 0x2000]
    sized = switch(var(size=2), ILExpr("CASE", (("values", ILExpr("CONST", constant=3)),)))
    assert collect_observations(sized, X).observations[0].size == 2  # unsized constant: the condition's size


def test_switch_on_something_else_or_odd_case_values_is_ignored():
    assert observed(switch(binary("ADD", var(), const(1)), case(1))) == []
    odd = switch(var(), ILExpr("CASE", (("values", var()),)))
    assert observed(odd) == []


def test_equality_comparisons_either_way_round():
    root = block(cmp_e(var(), const(3)), cmp_ne(const(-1), cast("SX", var())), cmp_e(var(), var(Y)))
    assert observed(root) == [(3, KIND_EQUAL), (-1, KIND_EQUAL)]


def test_masked_comparisons_name_patterns_inside_the_mask():
    field = cmp_e(and_(var(), const(0xF0)), const(0x30))
    assert sorted(observed(field)) == [(0x30, KIND_BIT_TEST), (0xF0, KIND_BIT_TEST)]
    # (x & 4) != 0 and (x & 4) == 4 add nothing beyond the mask
    assert observed(cmp_ne(and_(var(), const(4)), const(0))) == [(4, KIND_BIT_TEST)]
    assert observed(cmp_e(const(4), and_(var(), const(4)))) == [(4, KIND_BIT_TEST)]
    # a pattern outside the mask is impossible and ignored
    assert observed(cmp_e(and_(var(), const(0xF0)), const(0x31))) == [(0xF0, KIND_BIT_TEST)]
    # neither side has the variable
    assert observed(cmp_e(and_(var(Y), const(4)), const(4))) == []
    assert observed(cmp_e(binary("ADD", var(), const(1)), const(4))) == []


def test_relational_comparisons_vote_on_signedness():
    root = block(
        binary("CMP_SLT", var(), const(0)),
        binary("CMP_SGE", const(9), var()),
        binary("CMP_ULT", var(), const(4)),
        binary("CMP_UGT", var(Y), const(4)),
    )
    collection = collect_observations(root, X)
    assert (collection.signed_votes, collection.unsigned_votes) == (2, 1)
    assert collection.observations == ()


@pytest.mark.parametrize(
    "mask, size, expected",
    [
        (0x10, 4, (0x10, KIND_BIT_TEST)),
        (0x30, 4, (0x30, KIND_BIT_TEST)),
        (0xFFFFFFFB, 4, (0x4, KIND_BIT_CLEAR)),
        (-5, 4, (0x4, KIND_BIT_CLEAR)),
        (0xFFFF00FF, 4, (0xFF00, KIND_BIT_CLEAR)),
        (0xF7, 1, (0x08, KIND_BIT_CLEAR)),
        (0x7F, 1, (0x7F, KIND_BIT_TEST)),
        (0x7FFFFFFF, 4, (0x7FFFFFFF, KIND_BIT_TEST)),
        (0x10, 0, (0x10, KIND_BIT_TEST)),
        (0xFFFFFFFFFFFFFFFE, 0, (0x1, KIND_BIT_CLEAR)),
        (-2, 0, (0x1, KIND_BIT_CLEAR)),
        (0x1FFFF, 0, (0x1FFFF, KIND_BIT_TEST)),
    ],
)
def test_and_masks(mask, size, expected):
    root = and_(var(size=size), const(mask, size=size), size=size)
    assert observed(root) == [expected]


@pytest.mark.parametrize("mask, size", [(0xFF, 4), (0xFFFF, 4), (0xFFFFFFFF, 4), (0xFF, 1), (0xFF, 0), (0, 4)])
def test_truncation_and_zero_masks_are_ignored(mask, size):
    collection = collect_observations(and_(var(size=size), const(mask, size=size), size=size), X)
    assert collection.observations == ()
    assert len(collection.ignored) == 1 and collection.ignored[0].value == mask


def test_or_sets_flags():
    assert observed(assign(var(), or_(var(), const(0x20)))) == [(0x20, KIND_BIT_SET)]
    for value in (0, 0xFFFFFFFF, -1):
        collection = collect_observations(or_(var(), const(value)), X)
        assert collection.observations == () and len(collection.ignored) == 1
    assert observed(or_(var(Y), const(4))) == []


def test_test_bit():
    assert observed(binary("TEST_BIT", var(), const(3))) == [(8, KIND_BIT_TEST)]
    assert observed(binary("TEST_BIT", var(size=1), const(9))) == []
    assert observed(binary("TEST_BIT", var(size=0), const(63))) == [(1 << 63, KIND_BIT_TEST)]
    assert observed(binary("TEST_BIT", var(), var(Y))) == []
    ignored = collect_observations(binary("TEST_BIT", var(size=1), const(9)), X).ignored
    assert ignored and "out of range" in ignored[0].reason


def test_assignments():
    root = block(
        assign(var(), const(4)),
        var_init(X, cast("ZX", const(5))),
        var_init(X, const(6), version=2),
        assign(ILExpr("STRUCT_FIELD", (("src", var()),)), const(9)),
        assign(var(), binary("ADD", var(), const(1))),
    )
    assert observed(root) == [(4, KIND_ASSIGN), (5, KIND_ASSIGN), (6, KIND_ASSIGN)]


def test_sites_report_every_variable():
    root = block(cmp_e(var(Y), const(1)), cmp_e(var(), const(2)))
    assert [(site.var.identity, site.observation.value) for site in sites(root)] == [(Y, 1), (X, 2)]


# ------------------------------------------------------------------- copies


def test_copy_edges():
    root = block(
        var_init(Y, var()),
        assign(var(Z), cast("ZX", var(Y))),
        assign(ILExpr("DEREF"), var()),
        phi(ref(Y, 3), ref(Y, 1), ref(X, 2)),
        ILExpr("VAR_PHI", sources=(ref(X, 1),)),
        var_init(Z, const(1)),
    )
    edges = [(dest.identity, source.identity) for dest, source in copy_edges(root)]
    assert edges == [(Y, X), (Z, Y), (Y, Y), (Y, X)]


def test_non_ssa_copies_are_followed_by_variable():
    root = block(var_init(Y, var()), switch(var(Y), case(1, 2)), cmp_e(var(Z), const(9)))
    collection = collect_observations(root, X)
    assert [(o.value, o.kind) for o in collection.observations] == [(1, KIND_CASE), (2, KIND_CASE)]
    assert collection.copies == frozenset({Y})
    assert observed(root, follow_copies=False) == []


def test_ssa_copies_are_followed_by_version_only():
    root = block(
        var_init(Y, var(X, 0), version=1),
        switch(var(Y, 1), case(1, 2)),
        var_init(Y, const(7), version=2),
        cmp_e(var(Y, 2), const(99)),
        phi(ref(Z, 3), ref(Y, 1), ref(Z, 1)),
        cmp_e(var(Z, 3), const(5)),
    )
    values = observed(root)
    assert (99, KIND_EQUAL) not in values and (7, KIND_ASSIGN) not in values
    assert values == [(1, KIND_CASE), (2, KIND_CASE), (5, KIND_EQUAL)]


def test_every_version_of_the_target_counts():
    # Unlike a copy, the target itself is never followed by version only: X#4 (a later,
    # unrelated use of X) still counts, and Y, copied into it, joins the collection.
    root = block(
        var_init(X, const(1), version=1),
        cmp_e(var(X, 1), const(3)),
        var_init(X, var(Y, 2), version=4),
        cmp_e(var(X, 4), const(9)),
    )
    collection = collect_observations(root, X)
    values = [(o.value, o.kind) for o in collection.observations]
    assert (3, KIND_EQUAL) in values and (9, KIND_EQUAL) in values
    assert values == [(1, KIND_ASSIGN), (3, KIND_EQUAL), (9, KIND_EQUAL)]
    assert collection.copies == frozenset({Y})


def test_aliases_of_is_bounded():
    chain = [var_init((1, 0, 100 + n), var((1, 0, 99 + n))) for n in range(1, 20)]
    root = block(var_init((1, 0, 100), var(X)), *chain)
    found, truncated = aliases_of(root, X, limit=5)
    assert truncated and len(found) == 1 + 5  # the target itself plus 5 copies
    found, truncated = aliases_of(root, X)
    assert not truncated and len(found) == 21
    assert aliases_of(root, X, follow_copies=False) == (frozenset({ref(X)}), False)
    with pytest.raises(ValueError):
        aliases_of(root, (1, 2))


def test_variables_in():
    root = block(cmp_e(var(Y, 1), const(1)), phi(ref(Z, 2), ref(X, 1)), if_(var(), true=assign(var(Z), const(1))))
    assert variables_in(root) == (ref(Y, 1), ref(Z, 2), ref(X, 1), ref(X), ref(Z))
    assert variables_in(root, shallow=True) == ()  # a block's statements are nested
    line = if_(cmp_e(var(Y, 1), const(1)), true=assign(var(Z), const(1)))
    assert variables_in(line, shallow=True) == (ref(Y, 1),)


# --------------------------------------------------------------- collection


def test_collect_observations_details():
    root = block(and_(var(), const(0xFF)), cmp_e(var(), const(1)), cmp_e(var(), const(2)))
    collection = collect_observations(root, X)
    assert isinstance(collection, Collection)
    assert collection.kind_counts() == ((KIND_EQUAL, 2),)
    assert len(collection.ignored) == 1 and not collection.truncated
    limited = collect_observations(root, X, max_observations=1)
    assert limited.truncated and len(limited.observations) == 1
    assert collect_observations(None, X) == Collection(X, (), frozenset())
    with pytest.raises(ValueError):
        collect_observations(root, "x")


def test_collect_observations_ignored_list_is_bounded():
    root = block(*[and_(var(), const(0xFF)) for _ in range(5)], cmp_e(var(), const(1)))
    collection = collect_observations(root, X, max_observations=3)
    assert len(collection.ignored) == 3 and len(collection.observations) == 1
    # the cap is recorded (the counts are lower bounds), not dropped silently;
    # the observations themselves were all read
    assert collection.ignored_truncated and not collection.truncated
    exact = collect_observations(root, X, max_observations=5)
    assert len(exact.ignored) == 5 and not exact.ignored_truncated


def test_collection_names_the_cap_that_was_reached():
    root = block(and_(var(), const(0xFF)), cmp_e(var(), const(1)), cmp_e(var(), const(2)))
    plain = collect_observations(root, X)
    assert not plain.aliases_capped and not plain.observations_capped
    limited = collect_observations(root, X, max_observations=1)
    assert limited.truncated and limited.observations_capped and not limited.aliases_capped
    # a long chain of copies in a small function: the alias limit, not the size, cuts it
    chain = [var_init((1, 0, 100 + n), var((1, 0, 99 + n))) for n in range(1, MAX_ALIASES + 10)]
    copied = block(var_init((1, 0, 100), var(X)), *chain, cmp_e(var(X), const(3)))
    capped = collect_observations(copied, X)
    assert capped.truncated and capped.aliases_capped and not capped.observations_capped
    assert len(capped.copies) == MAX_ALIASES  # the limit counts copies, not the target
    assert [o.value for o in capped.observations] == [3]
    # a stop is not a cap, even when the stop also cut the copies short
    slow = block(*comparisons(2 * POLL_INTERVAL, Z), *copied.every("body"))  # the stop is polled before the copies
    stopped = collect_observations(slow, X, should_stop=lambda: True)
    assert stopped.truncated and not stopped.aliases_capped and not stopped.observations_capped
    unfollowed = collect_observations(copied, X, follow_copies=False)
    assert not unfollowed.truncated and not unfollowed.aliases_capped


def test_the_walk_cap_marks_the_collection_truncated(monkeypatch):
    root = block(*comparisons(20, X))
    nodes = len(list(walk(root)))
    full = collect_observations(root, X)
    assert not full.truncated and len(full.observations) == 20
    monkeypatch.setattr(extract, "_MAX_WALK", nodes // 2)
    assert len(list(walk(root))) == nodes // 2  # a bare walk just ends at the cap
    cut = collect_observations(root, X)
    assert cut.truncated and 0 < len(cut.observations) < 20
    assert not cut.aliases_capped and not cut.observations_capped  # the generic "only part was read"
    found, truncated = aliases_of(root, X)
    assert truncated and found == frozenset({ref(X)})
    monkeypatch.setattr(extract, "_MAX_WALK", nodes)
    assert not collect_observations(root, X).truncated  # exactly at the cap: everything was read


def test_a_walk_cap_in_one_walk_does_not_cut_the_later_walks_short(monkeypatch):
    # The alias search, the copy search and the site search each read up to their own cap;
    # the cap of the first walk is not a request to stop the others.
    root = block(*comparisons(1000, Z), var_init(Y, var(X)), cmp_e(var(Y), const(5000)), *comparisons(1000, X))
    nodes = len(list(walk(root)))
    monkeypatch.setattr(extract, "_MAX_WALK", nodes - 10)  # only the last comparisons are past the cap
    cut = collect_observations(root, X)
    assert cut.truncated and not cut.aliases_capped and not cut.observations_capped
    assert cut.copies == frozenset({Y})  # the copy after the first poll interval is still found
    values = [o.value for o in cut.observations]
    assert 5000 in values
    assert 1000 - 10 <= len(values) - 1 < 1000  # every comparison before the cap was read
    found, truncated = aliases_of(root, X)
    assert truncated and found == frozenset({ref(X), ref(Y)})


def test_the_walk_cap_covers_the_largest_tree_the_limits_allow():
    assert extract._MAX_WALK >= TreeLimits.__dataclass_fields__["max_nodes"].default
    with pytest.raises(ValueError):
        TreeLimits(max_nodes=extract._MAX_WALK + 1)
    TreeLimits(max_nodes=extract._MAX_WALK)


def test_a_walk_cap_inside_the_alias_search_is_not_reported_as_the_alias_limit(monkeypatch):
    # MAX_ALIASES - 1 copies: every copy fits under the limit, so only the walk cap cuts the
    # collection (in the comparisons after the copies); that is the generic "only part was read".
    chain = [var_init((1, 0, 100 + n), var((1, 0, 99 + n))) for n in range(1, MAX_ALIASES - 1)]
    copies = [var_init((1, 0, 100), var(X)), *chain]
    root = block(*copies, *comparisons(20, X))
    nodes = len(list(walk(root)))
    full = collect_observations(root, X)
    assert not full.truncated and len(full.copies) == MAX_ALIASES - 1 and len(full.observations) == 20
    monkeypatch.setattr(extract, "_MAX_WALK", nodes - 30)  # the copies are read, the last comparisons are not
    cut = collect_observations(root, X)
    assert cut.truncated and len(cut.copies) == MAX_ALIASES - 1 and 0 < len(cut.observations) < 20
    assert not cut.aliases_capped and not cut.observations_capped
    found, truncated = aliases_of(root, X)
    assert truncated and len(found) == MAX_ALIASES


def test_the_alias_limit_counts_copies_not_the_versions_of_the_variable():
    # 2 * MAX_ALIASES SSA versions of the target itself must not use up the limit on copies
    versions = [cmp_e(var(X, version), const(1)) for version in range(2 * MAX_ALIASES)]
    root = block(*versions, var_init(Y, var(X, 0)), cmp_e(var(Y), const(7)))
    collection = collect_observations(root, X)
    assert collection.copies == frozenset({Y}) and 7 in [o.value for o in collection.observations]
    assert not collection.truncated and not collection.aliases_capped
    found, truncated = aliases_of(root, X, limit=1)
    assert not truncated and ref(Y) in found
    found, truncated = aliases_of(root, X, limit=0)
    assert truncated and ref(Y) not in found


def test_rank_candidates():
    root = block(
        switch(var(Y), case(1, 2, 3)),
        cmp_e(var(), const(1)),
        assign(var(), const(9)),
        assign(var(), const(10)),
        assign(var(Z), const(0)),
        assign(var(Z), const(1)),
        binary("CMP_SLT", var(Z), const(5)),
    )
    ranked = rank_candidates(root)
    assert [candidate.identity for candidate in ranked] == [Y, X, Z]
    assert ranked[0].values == 3 and ranked[0].observations == 3 and ranked[0].kinds == ((KIND_CASE, 3),)
    assert ranked[1].values == 1 and ranked[1].observations == 3
    assert ranked[2].values == 0
    assert rank_candidates(None) == ()


def test_enclosing_switch():
    target = case(2, index=41)
    inner = switch(var(Y), case(7, index=50))
    root = block(switch(var(), case(1, index=40), target, default=inner))
    assert enclosing_switch(root, target).first("condition").var == ref(X)
    lookalike = case(2, index=41)
    assert enclosing_switch(root, lookalike).first("condition").var == ref(X)
    assert enclosing_switch(root, case(7, index=50)).first("condition").var == ref(Y)
    assert enclosing_switch(root, case(9)) is None
    assert enclosing_switch(None, target) is None


def test_line_candidates():
    switch_line = switch(var(Y), case(1, body=block(cmp_e(var(), const(1)))))
    assert line_candidates(switch_line) == (Y,)
    target = case(1, index=7)
    root = block(switch(var(Z), target))
    assert line_candidates(target, root) == (Z,)
    assert line_candidates(target) == ()
    condition = if_(ILExpr("AND_LOGICAL", (("a", cmp_e(var(), const(1))), ("b", cmp_e(var(Y), const(2))), ("c", cmp_e(var(), const(3))))))
    assert line_candidates(condition) == (X, Y)
    call = ILExpr("CALL", (("params", var(Z)), ("params", var()), ("params", var(Z))))
    assert line_candidates(call) == (Z, X)


def test_observations_are_plain_values():
    found = collect_observations(cmp_e(var(), const(1)), X).observations
    assert found == (Observation(1, KIND_EQUAL, 4, None),)
    assert VarRef(X) == ref()


# ------------------------------------------- comparisons through truncations


@pytest.mark.parametrize(
    "mask, size, constant, expected",
    [
        (0xFF, 4, 0x41, (0x41, KIND_EQUAL)),  # (x & 0xff) == 'A' is x.b == 'A'
        (0xFFFF, 4, 5, (5, KIND_EQUAL)),  # HRESULT_CODE(hr) == ERROR_ACCESS_DENIED
        (0xFFFFFFFF, 4, 7, (7, KIND_EQUAL)),
        (0xFFFFFFFF, 0, 7, (7, KIND_EQUAL)),
        (0xFF, 1, 0xFF, (0xFF, KIND_EQUAL)),  # the whole operand
        (0xFF, 4, 0, (0, KIND_EQUAL)),
        (0xFF, 4, 0xFF, (0xFF, KIND_EQUAL)),
    ],
)
def test_comparisons_through_a_truncation_mask_are_discrete_values(mask, size, constant, expected):
    root = cmp_e(and_(var(size=size), const(mask, size=size), size=size), const(constant, size=size))
    collection = collect_observations(root, X)
    assert [(o.value, o.kind) for o in collection.observations] == [expected]
    assert [item.value for item in collection.ignored] == [mask]  # the AND itself is still a truncation


def test_a_truncated_value_that_cannot_match_is_ignored():
    assert observed(cmp_e(and_(var(), const(0xFF)), const(0x100))) == []


def test_truncated_comparisons_classify_like_low_part_comparisons():
    """``(x & 0xff) == 1, 2, 3`` was read as bit tests (flags); it is the same as ``x.b == 1, 2, 3``."""
    from enum_forge.core.forge import ForgeOptions, plan_enum

    masked = block(*[cmp_e(and_(var(), const(0xFF)), const(value)) for value in (1, 2, 3)])
    low = block(*[cmp_e(cast("LOW_PART", var(), size=1), const(value, size=1)) for value in (1, 2, 3)])
    plans = [plan_enum(collect_observations(root, X).observations, ForgeOptions(var_name="x", var_width=4)) for root in (masked, low)]
    assert [plan.kind for plan in plans] == ["sequential", "sequential"]
    assert [m.name for m in plans[0].members] == [m.name for m in plans[1].members] == ["X_0x1", "X_0x2", "X_0x3"]


def test_field_masks_still_name_patterns():
    assert sorted(observed(cmp_e(and_(var(), const(0x30)), const(0x10)))) == [(0x10, KIND_BIT_TEST), (0x30, KIND_BIT_TEST)]


# ------------------------------------------------------------- input types


def test_entry_points_reject_what_is_not_a_tree():
    for call in (
        lambda: list(walk("tree")),
        lambda: list(sites(3)),
        lambda: collect_observations([], X),
        lambda: rank_candidates("x"),
        lambda: line_candidates(None),
        lambda: enclosing_switch(block(), "case"),
        lambda: enclosing_switch(object(), case(1)),
    ):
        with pytest.raises(TypeError):
            call()
    assert strip_casts("junk") is None and var_of(42) is None and constant_of(object()) is None
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError):
            collect_observations(None, X, max_observations=bad)
