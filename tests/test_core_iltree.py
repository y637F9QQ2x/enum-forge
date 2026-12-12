from __future__ import annotations

import pytest

from enum_forge.core.iltree import DEFAULT_LIMITS, POLL_INTERVAL, UNKNOWN_OP, NodeInfo, TreeLimits, build_tree
from enum_forge.core.model import VarRef


class Obj:
    """A stand-in IL object: an operation and children."""

    def __init__(self, op, *children, **fields):
        self.op = op
        self.children = list(children)
        self.fields = fields


def describe(obj):
    if not isinstance(obj, Obj):
        return None
    return NodeInfo(obj.op, tuple(obj.children), **obj.fields)


def test_children_keep_their_order_and_roles():
    tree = build_tree(
        Obj("SWITCH", ("condition", Obj("VAR")), ("cases", Obj("CASE")), ("cases", Obj("CASE", ("values", Obj("CONST"))))),
        describe,
    )
    assert not tree.truncated and tree.nodes == 5
    root = tree.root
    assert root.op == "SWITCH"
    assert [role for role, _ in root.children] == ["condition", "cases", "cases"]
    assert root.every("cases")[1].first("values").op == "CONST"


def test_scalar_fields_are_copied():
    ref = VarRef((1, 0, 5), 2)
    tree = build_tree(
        Obj("VAR_PHI", size=4, address=0x10, var=ref, constant=-3, sources=[ref], index=9), describe
    )
    node = tree.root
    assert (node.size, node.address, node.var, node.constant, node.sources, node.index) == (4, 0x10, ref, -3, (ref,), 9)
    assert not tree.truncated


@pytest.mark.parametrize(
    "fields",
    [
        {"size": -1},
        {"size": "4"},
        {"address": -1},
        {"var": (1, 0, 5)},
        {"constant": 1 << 70},
        {"sources": [VarRef((1, 0, 5)), "bad"]},
        {"sources": 5},
        {"index": -1},
    ],
)
def test_invalid_fields_are_dropped(fields):
    tree = build_tree(Obj("CONST", **fields), describe)
    node = tree.root
    assert node.op == "CONST"
    assert node.size == 0 and node.address is None and node.var is None and node.constant is None
    assert node.index is None
    if "var" in fields or "constant" in fields or "sources" in fields:
        assert tree.truncated


def test_invalid_operation_names_become_unknown():
    tree = build_tree(Obj("cmp_e"), describe)
    assert tree.root.op == UNKNOWN_OP and tree.truncated


def test_invalid_children_entries_are_skipped():
    tree = build_tree(Obj("BLOCK", ("body", Obj("NOP")), ("bad role!", Obj("NOP")), "junk", ("x",)), describe)
    assert [role for role, _ in tree.root.children] == ["body"]
    assert tree.truncated

    class Weird:
        pass

    def odd(obj):
        if isinstance(obj, Weird):
            return NodeInfo("BLOCK", children=7)
        return None

    weird = build_tree(Weird(), odd)
    assert weird.root.children == () and weird.truncated
    assert not build_tree(Weird(), lambda obj: NodeInfo("NOP", children=None)).truncated


def test_unreadable_children_become_unknown_leaves():
    def flaky(obj):
        if isinstance(obj, Obj) and obj.op == "BOOM":
            raise RuntimeError("core error")
        return describe(obj)

    tree = build_tree(Obj("BLOCK", ("body", Obj("BOOM")), ("body", "not il"), ("body", Obj("NOP"))), flaky)
    assert [child.op for _, child in tree.root.children] == [UNKNOWN_OP, UNKNOWN_OP, "NOP"]
    assert tree.truncated


def test_an_unreadable_root_gives_no_tree():
    tree = build_tree("not il", describe)
    assert tree.root is None and tree.truncated

    def boom(obj):
        raise RuntimeError("no")

    assert build_tree(Obj("NOP"), boom).root is None


def test_node_limit():
    root = Obj("BLOCK", *[("body", Obj("NOP")) for _ in range(10)])
    tree = build_tree(root, describe, TreeLimits(max_nodes=4))
    assert tree.truncated and tree.nodes == 4
    assert len(tree.root.children) == 3


def test_child_limit():
    root = Obj("BLOCK", *[("body", Obj("NOP")) for _ in range(10)])
    tree = build_tree(root, describe, TreeLimits(max_children=3))
    assert tree.truncated and len(tree.root.children) == 3


def test_depth_limit_cuts_children():
    node = Obj("NOP")
    for _ in range(10):
        node = Obj("NEG", ("src", node))
    tree = build_tree(node, describe, TreeLimits(max_depth=3))
    assert tree.truncated
    depth = 0
    current = tree.root
    while current.children:
        current = current.children[0][1]
        depth += 1
    assert depth == 3


def test_very_deep_trees_do_not_recurse():
    node = Obj("NOP")
    for _ in range(5000):
        node = Obj("NEG", ("src", node))
    tree = build_tree(node, describe, TreeLimits(max_depth=10_000))
    assert tree.nodes == 5001 and not tree.truncated


def test_a_node_the_describe_callback_cut_short_marks_the_tree():
    tree = build_tree(Obj("BLOCK", ("body", Obj("NOP")), truncated=True), describe)
    assert tree.truncated and [child.op for _, child in tree.root.children] == ["NOP"]
    for value in ("yes", 1, None, False):  # only True counts; anything else is ignored without failing
        tree = build_tree(Obj("BLOCK", ("body", Obj("NOP")), truncated=value), describe)
        assert not tree.truncated and tree.nodes == 2


def _wide(count):
    return Obj("BLOCK", *[("body", Obj("NOP")) for _ in range(count)])


def test_should_stop_ends_the_walk():
    described = []

    def counting(obj):
        described.append(obj)
        return describe(obj)

    asked = []

    def stop():
        asked.append(len(described))
        return True

    tree = build_tree(_wide(5000), counting, should_stop=stop)
    assert POLL_INTERVAL == 1024
    assert tree.truncated and tree.root.op == "BLOCK"
    assert tree.nodes == len(described) <= POLL_INTERVAL and asked == [POLL_INTERVAL]


def test_should_stop_is_polled_and_a_failing_callback_stops():
    calls = []

    def keep_going():
        calls.append(True)
        return False

    tree = build_tree(_wide(3000), describe, should_stop=keep_going)
    assert not tree.truncated and tree.nodes == 3001 and len(calls) == 3001 // POLL_INTERVAL

    def broken():
        raise RuntimeError("cancelled?")

    tree = build_tree(_wide(3000), describe, should_stop=broken)
    assert tree.truncated and tree.nodes == POLL_INTERVAL
    small = build_tree(_wide(10), describe, should_stop=broken)  # never polled: fewer nodes than the interval
    assert not small.truncated and small.nodes == 11


def test_limits_validation():
    assert DEFAULT_LIMITS.max_nodes > 0
    for name in ("max_nodes", "max_depth", "max_children"):
        with pytest.raises(ValueError):
            TreeLimits(**{name: 0})
        with pytest.raises(ValueError):
            TreeLimits(**{name: True})
    with pytest.raises(TypeError):
        build_tree(Obj("NOP"), describe, limits={"max_nodes": 3})
