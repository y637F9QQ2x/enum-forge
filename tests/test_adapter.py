from __future__ import annotations

import dataclasses
import enum

import binaryninja as bn
import pytest
from hlil_builder import HLIL
from scenarios import DISPATCH, dispatch

from enum_forge import bn_adapter as adapter
from enum_forge.core.forge import MODE_APPEND, MODE_CREATE, MODE_REPLACE, Decision
from enum_forge.core.iltree import POLL_INTERVAL, TreeLimits
from enum_forge.core.merge import merge_members
from enum_forge.core.model import KIND_BIT_CLEAR, KIND_BIT_SET, KIND_BIT_TEST, KIND_CASE, KIND_EQUAL, EnumMember, VarRef


def never(prompt, labels):
    raise AssertionError(f"unexpected prompt: {prompt} {labels}")


class Chooser:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.asked = []

    def __call__(self, prompt, labels):
        self.asked.append((prompt, list(labels)))
        return self.answers.pop(0)


# --------------------------------------------------------------- conversion


def test_var_identity_and_refs():
    program = dispatch()
    assert adapter.var_identity(program.cmd) == (1, 0, 1)
    assert adapter.var_identity(program.count) == (0, 0, -0x14)
    assert adapter.var_identity(bn.CoreVariable(1, 0, 1)) == (1, 0, 1)
    assert adapter.var_identity(None) is None and adapter.var_identity(object()) is None
    assert adapter.var_identity(bn.CoreVariable(1, -1, 1)) is None
    assert adapter.var_ref(program.cmd) == VarRef((1, 0, 1))
    assert adapter.var_ref(bn.SSAVariable(program.cmd, 3)) == VarRef((1, 0, 1), 3)
    assert adapter.var_ref(bn.SSAVariable(program.cmd, -1)) is None
    assert adapter.var_ref(bn.SSAVariable(object(), 3)) is None
    assert adapter.var_ref("x") is None


def test_describe_hlil_reads_operands():
    program = dispatch()
    h = HLIL(program.func)
    node = h.switch(h.var(program.cmd), [h.case([h.const(3)])])
    info = adapter.describe_hlil(node)
    assert info.op == "SWITCH"
    assert [role for role, _ in info.children] == ["condition", "default", "cases"]
    assert adapter.describe_hlil(h.var(program.cmd)).var == VarRef((1, 0, 1))
    assert adapter.describe_hlil(h.var_init(program.copy, h.const(1))).var == VarRef((1, 0, 2))
    assert adapter.describe_hlil(h.var_ssa(program.copy, 4)).var == VarRef((1, 0, 2), 4)
    phi = adapter.describe_hlil(h.phi(program.copy, 3, [(program.copy, 1), (program.cmd, 0)]))
    assert phi.var == VarRef((1, 0, 2), 3) and phi.sources == (VarRef((1, 0, 2), 1), VarRef((1, 0, 1), 0))
    constant = adapter.describe_hlil(h.const(-1, 4))
    assert (constant.constant, constant.size, constant.address) == (-1, 4, 0)
    assert adapter.describe_hlil(h.float_const(1.5)).constant is None
    assert adapter.describe_hlil(h.const(1 << 70)).constant is None
    call = adapter.describe_hlil(h.call(h.const_ptr(0x402000), h.var(program.cmd), "junk"))
    assert [role for role, _ in call.children] == ["dest", "params"]


def test_describe_hlil_rejects_what_is_not_hlil():
    class MediumOp(enum.IntEnum):
        MLIL_VAR = 1

    class Medium:
        operation = property(lambda self: MediumOp.MLIL_VAR)
        detailed_operands = property(lambda self: [])

    assert adapter.describe_hlil(Medium()) is None
    assert adapter.describe_hlil(object()) is None
    broken = HLIL(dispatch().func).const(1)
    broken.broken = True
    assert adapter.describe_hlil(broken) is None


def test_describe_hlil_skips_malformed_operands():
    node = bn.FakeHLILInstruction(
        bn.HighLevelILOperation.HLIL_CMP_E, [("left",), (3, "x", "int"), "junk", ("right", True, "bool"), ("offset", 5, "int")], 1, 0
    )
    info = adapter.describe_hlil(node)
    assert info.children == () and info.constant is None and not info.truncated


def test_a_cut_list_operand_marks_the_tree_truncated(monkeypatch):
    monkeypatch.setattr(adapter, "MAX_LIST_OPERAND", 4)
    program = dispatch()
    h = HLIL(program.func)
    four = h.block(*[h.cmp_e(h.var(program.cmd), h.const(n)) for n in range(4)])
    assert not adapter.describe_hlil(four).truncated and not adapter.build_il_tree(four).truncated
    h.install(h.block(*[h.cmp_e(h.var(program.cmd), h.const(n)) for n in range(5)]))
    block = program.func.hlil.root
    info = adapter.describe_hlil(block)
    assert info.truncated and len(info.children) == 4  # the fifth statement is not read
    tree = adapter.function_tree(program.func)
    assert tree.truncated and len(tree.root.children) == 4
    session = adapter.start_session(program.bv, program.func, program.cmd, tree)
    assert "Note: the function is very large; only part of it was read." in session.context_notes()
    assert [o.value for o in session.collection.observations] == [0, 1, 2, 3]


def test_a_cut_operand_list_marks_the_node_truncated(monkeypatch):
    monkeypatch.setattr(adapter, "MAX_OPERANDS", 1)
    program = dispatch()
    h = HLIL(program.func)
    info = adapter.describe_hlil(h.cmp_e(h.var(program.cmd), h.const(1)))
    assert info.truncated and [role for role, _ in info.children] == ["left"]
    assert not adapter.describe_hlil(h.const(1)).truncated


def test_function_tree_prefers_ssa():
    program = dispatch()
    tree = adapter.function_tree(program.func)
    assert tree.root.op == "BLOCK" and not tree.truncated
    assert any(node.op == "VAR_SSA" for node in _walk(tree.root))
    plain = adapter.function_tree(dispatch(ssa=False).func)
    assert not any(node.op == "VAR_SSA" for node in _walk(plain.root))


def test_function_tree_falls_back_to_non_ssa():
    program = dispatch()
    program.hlil.ssa_error = RuntimeError("no ssa")
    assert not any(node.op == "VAR_SSA" for node in _walk(adapter.function_tree(program.func).root))
    other = dispatch()
    other.hlil.ssa_form._root = object()  # an SSA root that cannot be read
    assert not any(node.op == "VAR_SSA" for node in _walk(adapter.function_tree(other.func).root))


def test_function_tree_errors():
    program = dispatch()
    program.func.set_hlil(None)
    with pytest.raises(adapter.ActionError, match="not available"):
        adapter.function_tree(program.func)
    unreadable = bn.FakeHLILFunction(program.func, object())
    with pytest.raises(adapter.ActionError, match="cannot be read"):
        adapter.function_tree(program.func, unreadable)


def test_hlil_access():
    program = dispatch(ready=False)
    assert not adapter.hlil_available(program.func)
    assert adapter.hlil_of(program.func, generate=False) is None
    assert adapter.hlil_of(program.func) is program.hlil and adapter.hlil_available(program.func)
    assert adapter.build_il_tree(program.statements[0], TreeLimits(max_nodes=2)).truncated


def test_function_names():
    program = dispatch()
    assert adapter.function_name(program.func) == "dispatch"
    program.func.name = ""
    assert adapter.function_name(program.func) == "sub_401000"
    assert adapter.function_name(object()) == "the function"


# ---------------------------------------------------------------- variables


def test_function_variables_are_unique():
    program = dispatch()
    names = [adapter.variable_name(var) for var in adapter.function_variables(program.func)]
    assert names == ["rax_1", "count", "flags", "arg1"]
    assert adapter.find_variable(program.func, (1, 0, 2)) == program.copy
    assert adapter.find_variable(program.func, (9, 9, 9)) is None and adapter.find_variable(program.func, None) is None
    assert adapter.variable_name(object()) == "the variable"


def test_register_names():
    program = dispatch()
    assert "rax" in adapter.register_names(program.func)
    program.func.arch = object()
    assert adapter.register_names(program.func) == frozenset()


def test_variable_info_for_integers_and_pointers():
    program = dispatch()
    info = adapter.variable_info(program.bv, program.func, program.cmd)
    assert (info.name, info.identity, info.width, info.signed, info.type_text, info.enum_name, info.auto_named) == (
        "arg1", (1, 0, 1), 4, False, "uint32_t", "", True
    )
    pointer = program.func.add_variable("buffer", bn.Type.pointer(None, bn.Type.int(1), width=8))
    info = adapter.variable_info(program.bv, program.func, pointer)
    assert info.width == 8 and info.signed is None and info.type_text == "int8_t*" and not info.auto_named
    untyped = program.func.add_variable("state", None)
    info = adapter.variable_info(program.bv, program.func, untyped)
    assert info.width == 0 and info.type_text == "no type"
    with pytest.raises(adapter.ActionError):
        adapter.variable_info(program.bv, program.func, object())


def test_variable_info_for_enumerations():
    program = dispatch()
    program.bv.define_user_type("cmd_t", bn.Type.enumeration(members=[("A", 0)], width=4))
    named = bn.Type.named_type_from_registered_type(program.bv, "cmd_t")
    program.func.create_user_var(program.cmd, named, "arg1")
    info = adapter.variable_info(program.bv, program.func, program.cmd)
    assert info.enum_name == "cmd_t" and info.width == 4 and info.signed is False
    registered = program.bv.get_type_by_name("cmd_t")
    program.func.create_user_var(program.copy, registered, "rax_1")
    assert adapter.variable_info(program.bv, program.func, program.copy).enum_name == "cmd_t"
    program.func.create_user_var(program.count, bn.Type.enumeration(members=[("B", 1)], width=2, sign=True), "count")
    anonymous = adapter.variable_info(program.bv, program.func, program.count)
    assert anonymous.enum_name == "" and anonymous.signed is True
    dangling = bn.NamedTypeReferenceType("gone_t")
    program.func.create_user_var(program.flags, dangling, "flags")
    assert adapter.variable_info(program.bv, program.func, program.flags).enum_name == ""


def test_named_references_chain_and_cycles():
    program = dispatch()
    program.bv.define_user_type("inner_t", bn.Type.enumeration(members=[("A", 0)], width=1))
    program.bv.define_user_type("outer_t", bn.NamedTypeReferenceType("inner_t", program.bv.get_type_by_name("inner_t")))
    program.func.create_user_var(program.cmd, bn.NamedTypeReferenceType("outer_t"), "arg1")
    info = adapter.variable_info(program.bv, program.func, program.cmd)
    assert info.enum_name == "inner_t" and info.width == 1  # the enumeration behind the typedef

    class Loop(bn.NamedTypeReferenceType):
        def target(self, bv):
            return self

    program.func.create_user_var(program.copy, Loop("loop_t"), "rax_1")
    assert adapter.variable_info(program.bv, program.func, program.copy).enum_name == ""

    class Lost(bn.NamedTypeReferenceType):
        def target(self, bv):
            raise RuntimeError("no target")

    program.bv.define_user_type("found_t", bn.Type.enumeration(members=[("A", 0)], width=2))
    program.func.create_user_var(program.count, Lost("found_t"), "count")
    assert adapter.variable_info(program.bv, program.func, program.count).enum_name == "found_t"


# -------------------------------------------------------------------- types


def test_existing_enum():
    enumeration = bn.Type.enumeration(members=[("A", None), ("B", 5), ("C", None), ("", 9), ("D\nE", 1)], width=2, sign=True)
    existing = adapter.existing_enum("e", enumeration)
    # The implicit values are resolved as Binary Ninja numbers them (the same enumeration).
    assert existing.width == 2 and existing.signed and existing.members == (("A", 0), ("B", 5), ("C", 6))
    assert adapter.existing_enum("i", bn.Type.int(4)) is None
    odd = bn.Type.enumeration(members=[("A", 1)], width=3)
    assert adapter.existing_enum("odd", odd) is None


def test_skipped_members_keep_the_implicit_numbering():
    enumeration = bn.Type.enumeration(members=[("A", None), ("bad\nname", None), ("B", None)], width=4)
    existing = adapter.existing_enum("e", enumeration)
    assert existing.members == (("A", 0), ("B", 2))  # B is 2, as in Binary Ninja, not 1
    merged = merge_members(existing, [EnumMember("E_0x1", 1, 1), EnumMember("E_0x2", 2, 1)])
    assert merged.kept == (("B", "E_0x2"),)
    assert [(m.name, m.value) for m in merged.additions] == [("E_0x1", 1)]


def test_an_unreadable_member_value_rules_the_enumeration_out():
    class Unreadable:
        name = "X"
        value = _Raises()

    class Odd(bn.EnumerationType):
        members = property(lambda self: [bn.EnumerationMember("A", 1), Unreadable(), bn.EnumerationMember("B", None)])

    assert adapter.existing_enum("e", Odd([], 4)) is None

    class NotANumber(bn.EnumerationType):
        members = property(lambda self: [bn.EnumerationMember("A", "1")])

    assert adapter.existing_enum("e", NotANumber([], 4)) is None

    class Overflowing(bn.EnumerationType):
        members = property(lambda self: [bn.EnumerationMember("A", (1 << 64) - 1), bn.EnumerationMember("B", None)])

    assert adapter.existing_enum("e", Overflowing([], 8)) is None  # B would be 2**64


def test_view_types():
    program = dispatch()
    bv = program.bv
    bv.define_user_type("state_t", bn.Type.enumeration(members=[("IDLE", 0), ("RUN", 1)], width=4))
    bv.define_user_type("HANDLE", bn.Type.int(8))
    bv.define_user_type("odd_t", bn.Type.enumeration(members=[("X", 1)], width=3))
    types = adapter.view_types(bv)
    assert set(types.enums) == {"state_t"} and types.other_types == frozenset({"HANDLE", "odd_t"})
    assert types.member_names == frozenset({"IDLE", "RUN"}) and not types.truncated
    assert adapter.view_types(bv, limit=1).truncated
    bv.types_error = RuntimeError("no types")
    empty = adapter.view_types(bv)
    assert empty.enums == {} and empty.other_types == frozenset()


def test_view_types_survives_a_failing_iteration():
    class Failing:
        def __iter__(self):  # like the real TypeMapping: (name, type) pairs, one at a time
            yield "A_t", bn.Type.int(4)
            raise RuntimeError("core")

        def items(self):
            def generate():
                yield "A_t", bn.Type.int(4)
                raise RuntimeError("core")

            return generate()

    class View:
        types = Failing()

    result = adapter.view_types(View())
    assert result.other_types == frozenset({"A_t"}) and result.truncated

    class Unnamed:
        types = {"": bn.Type.int(4)}

    assert adapter.view_types(Unnamed()).other_types == frozenset()


def test_view_types_reads_the_types_one_at_a_time():
    program = dispatch()
    for n in range(10):
        program.bv.define_user_type(f"T{n}_t", bn.Type.int(4))
    program.bv.type_objects_built = 0
    limited = adapter.view_types(program.bv, limit=3)
    assert limited.truncated and len(limited.other_types) == 3
    assert program.bv.type_objects_built <= 4  # not every type of the file
    program.bv.type_objects_built = 0
    complete = adapter.view_types(program.bv)
    assert not complete.truncated and len(complete.other_types) == 10 and program.bv.type_objects_built == 10
    assert len(program.bv.types) == 10 and "T0_t" in program.bv.types and "nothing" not in program.bv.types
    assert [str(name) for name in program.bv.types.keys()][:2] == ["T0_t", "T1_t"]


def test_view_types_stops_when_asked():
    program = dispatch()
    for n in range(POLL_INTERVAL + 5):
        program.bv.define_user_type(f"T{n}_t", bn.Type.int(4))
    asked = []

    def stop():
        asked.append(True)
        return True

    stopped = adapter.view_types(program.bv, should_stop=stop)
    assert stopped.truncated and len(stopped.other_types) == POLL_INTERVAL - 1 and asked == [True]
    assert not adapter.view_types(program.bv, should_stop=lambda: False).truncated

    def broken():
        raise RuntimeError("cancelled?")

    assert adapter.view_types(program.bv, should_stop=broken).truncated  # a failing check counts as a stop


# ------------------------------------------------------------------ targets


def test_line_target_uses_the_switch_variable():
    program = dispatch()
    func, var, tree = adapter.line_target(program.statements[0], never)
    assert func is program.func and var == program.cmd and tree.root.op == "BLOCK"


def test_line_target_prefers_the_cursor_variable():
    program = dispatch()
    _, var, _ = adapter.line_target(program.statements[2], never, bn.CoreVariable(1, 0, 1))
    assert var == program.cmd
    _, var, _ = adapter.line_target(program.statements[0], never, bn.CoreVariable(9, 9, 9))
    assert var == program.cmd  # an unknown cursor variable is ignored


def test_line_target_for_a_case_line():
    program = dispatch()
    case = program.statements[0].cases[1]
    _, var, _ = adapter.line_target(case, never)
    assert var == program.cmd


def test_line_target_asks_when_a_line_has_several_variables():
    program = dispatch()
    statement = program.statements[2]  # rax_1 = arg1: no evidence on the line, two variables
    chooser = Chooser(1)
    _, var, _ = adapter.line_target(statement, chooser)
    prompt, labels = chooser.asked[0]
    assert prompt == "Forge an enumeration from which variable on this line?"
    assert labels == ["rax_1 (int32_t): 1 value; comparison", "arg1 (uint32_t): 5 values; switch case x4, comparison"]
    assert var == program.cmd
    with pytest.raises(adapter.Cancelled):
        adapter.line_target(statement, Chooser(None))
    with pytest.raises(adapter.ActionError, match="out of range"):
        adapter.line_target(statement, Chooser(7))


def test_line_target_errors():
    program = dispatch()
    h = HLIL(program.func)
    lonely = h.at(0x401100, h.ret(h.const(1)))
    lonely.function = program.hlil
    with pytest.raises(adapter.ActionError, match="no variable is used on the line at 0x401100"):
        adapter.line_target(lonely, never)
    lonely._address = None
    with pytest.raises(adapter.ActionError, match="no variable is used on the line$"):
        adapter.line_target(lonely, never)
    with pytest.raises(adapter.ActionError, match="does not belong to a function"):
        adapter.line_target(h.ret(), never)
    broken = h.ret()
    broken.function = program.hlil
    broken.broken = True
    with pytest.raises(adapter.ActionError, match="cannot be read"):
        adapter.line_target(broken, never)
    case = h.case([h.const(1)])
    case.function = program.hlil
    with pytest.raises(adapter.ActionError, match="no variable"):
        adapter.line_target(case, never)


def test_line_target_for_a_case_line_without_a_function_root():
    program = dispatch()
    case = program.statements[0].cases[0]
    case.parent = None  # no switch found through parent: the function's root is the fallback
    program.hlil._root = None
    with pytest.raises(adapter.ActionError, match="no variable"):
        adapter.line_target(case, never)


def test_a_case_line_finds_its_switch_through_parent():
    program = dispatch()
    switch = program.statements[0]
    case = switch.cases[1]
    assert case.parent is switch and switch.parent is program.hlil.root
    program.hlil.root_reads = 0
    _, var, _ = adapter.line_target(case, never)
    assert var == program.cmd and program.hlil.root_reads == 0  # the whole function is not read a second time
    program.hlil._root = None  # not needed either
    assert adapter.line_target(case, never)[1] == program.cmd


def test_a_case_line_with_an_odd_parent_chain_falls_back_to_the_function_root():
    program = dispatch()
    case = program.statements[0].cases[1]
    h = HLIL(program.func)
    looping = h.nop()
    looping.parent = looping  # never reaches a switch: the walk stops after a bounded number of steps
    case.parent = looping
    program.hlil.root_reads = 0
    assert adapter.line_target(case, never)[1] == program.cmd and program.hlil.root_reads == 1


def test_targets_without_a_chooser_return_the_choice():
    program = dispatch()
    _, choice, _ = adapter.line_target(program.statements[2], None)
    assert isinstance(choice, adapter.Choice) and choice.prompt == "Forge an enumeration from which variable on this line?"
    assert choice.labels == ("rax_1 (int32_t): 1 value; comparison", "arg1 (uint32_t): 5 values; switch case x4, comparison")
    assert choice.pick(Chooser(1)) == program.cmd
    with pytest.raises(adapter.Cancelled):
        choice.pick(Chooser(None))
    picked, _ = adapter.function_target(program.func, None)
    assert isinstance(picked, adapter.Choice) and picked.variables[0] == program.cmd
    assert picked.pick(Chooser(0)) == program.cmd
    _, decided, _ = adapter.line_target(program.statements[0], None)
    assert decided == program.cmd  # no prompt needed: the variable itself


def test_reading_a_function_can_be_stopped():
    program = dispatch()
    h = HLIL(program.func)
    h.install(h.block(*[h.cmp_e(h.var(program.cmd), h.const(n)) for n in range(POLL_INTERVAL)]))
    stopped = adapter.function_tree(program.func, should_stop=lambda: True)
    assert stopped.truncated and stopped.root.op == "BLOCK" and stopped.nodes == POLL_INTERVAL
    assert not adapter.function_tree(program.func, should_stop=lambda: False).truncated
    var, tree = adapter.function_target(program.func, never, bn.CoreVariable(1, 0, 1), should_stop=lambda: True)
    assert var == program.cmd and tree.truncated


def test_reading_the_line_can_be_stopped(monkeypatch):
    program = dispatch()
    h = HLIL(program.func)
    body = h.block(*[h.cmp_e(h.var(program.flags), h.const(n)) for n in range(4 * POLL_INTERVAL)])
    line = h.if_(h.cmp_e(h.var(program.cmd), h.const(7)), body)
    h.install(h.block(line))
    built = []
    build = adapter.build_tree

    def recording(root, *args, **kwargs):
        tree = build(root, *args, **kwargs)
        built.append((root, tree))
        return tree

    monkeypatch.setattr(adapter, "build_tree", recording)
    _, var, _ = adapter.line_target(line, never, should_stop=lambda: True)
    (line_tree,) = [tree for root, tree in built if root is line]
    assert var == program.cmd
    assert line_tree.truncated and line_tree.nodes <= POLL_INTERVAL  # the cancel also ends the reading of the line


def test_function_target():
    program = dispatch()
    var, tree = adapter.function_target(program.func, never, bn.CoreVariable(0, 0, -0x18))
    assert var == program.flags and tree.root is not None
    chooser = Chooser(1)
    var, _ = adapter.function_target(program.func, chooser)
    prompt, labels = chooser.asked[0]
    assert prompt == "Forge an enumeration from which variable of dispatch?"
    assert labels[0].startswith("arg1 (uint32_t): 5 values") and labels[1].startswith("flags (uint32_t): 3 values")
    assert labels[-1] == "count (int32_t): 0 values; assignment"
    assert var == program.flags


def test_function_target_without_candidates():
    program = dispatch()
    h = HLIL(program.func)
    h.install(h.block(h.ret(h.var(program.cmd))))
    with pytest.raises(adapter.ActionError, match="no variable of dispatch"):
        adapter.function_target(program.func, never)


def test_a_cut_variable_list_is_logged_and_named_in_the_prompt(monkeypatch):
    program = dispatch()
    full = Chooser(0)
    adapter.function_target(program.func, full)
    total = len(full.asked[0][1])
    assert total > 1 and not bn.logs("warn", "The list was cut")
    monkeypatch.setattr(adapter, "MAX_CHOICES", 1)
    chooser = Chooser(0)
    var, _ = adapter.function_target(program.func, chooser)
    prompt, labels = chooser.asked[0]
    assert prompt == f"Forge an enumeration from which variable of dispatch? (showing 1 of {total})"
    assert labels == full.asked[0][1][:1] and var == program.cmd
    assert bn.logs("warn", f"The list was cut: showing 1 of {total} variables.")
    line = Chooser(0)
    adapter.line_target(program.statements[2], line)  # two variables on the line
    assert line.asked[0][0] == "Forge an enumeration from which variable on this line? (showing 1 of 2)"
    assert len(line.asked[0][1]) == 1
    assert len(bn.logs("warn", "The list was cut")) == 2


def test_variable_list_counts_are_lower_bounds_when_the_function_was_cut(monkeypatch):
    program = dispatch()
    read = adapter.function_tree
    monkeypatch.setattr(adapter, "function_tree", lambda *a, **kw: dataclasses.replace(read(*a, **kw), truncated=True))
    chooser = Chooser(0)
    _, tree = adapter.function_target(program.func, chooser)
    assert tree.truncated
    labels = chooser.asked[0][1]
    assert labels and all(": at least " in label for label in labels)
    line = Chooser(0)
    adapter.line_target(program.statements[2], line)
    assert line.asked[0][1] == ["rax_1 (int32_t): at least 1 value; comparison", "arg1 (uint32_t): at least 5 values; switch case x4, comparison"]
    assert adapter._candidate_label(program.cmd, adapter.Candidate((1, 0, 1), 2, 1, ((KIND_EQUAL, 2),)), True) == (
        "arg1 (uint32_t): at least 1 value; comparison x2"
    )


# ------------------------------------------------------------------ session


def test_session_follows_copies():
    program = dispatch()
    session = adapter.start_session(program.bv, program.func, program.cmd, adapter.function_tree(program.func))
    values = [(o.value, o.kind) for o in session.collection.observations]
    assert values == [(0, KIND_CASE), (1, KIND_CASE), (2, KIND_CASE), (5, KIND_CASE), (7, KIND_EQUAL), (9, KIND_EQUAL)]
    assert session.function == "dispatch" and session.header() == "Forged by Enum Forge from arg1 in dispatch"
    assert session.default_enum_name() == ""
    assert session.context_notes() == ("Copies followed: 1 other variable.",)
    lone = adapter.start_session(program.bv, program.func, program.cmd, adapter.function_tree(program.func), follow_copies=False)
    assert (9, KIND_EQUAL) not in [(o.value, o.kind) for o in lone.collection.observations]


def test_session_options_and_proposal():
    program = dispatch()
    program.bv.define_user_type("HANDLE", bn.Type.int(8))
    program.bv.define_user_type("other_t", bn.Type.enumeration(members=[("DISPATCH_ARG1_0x0", 3)], width=4))
    session = adapter.start_session(program.bv, program.func, program.cmd, adapter.function_tree(program.func))
    options = session.options(prefix="CMD")
    assert options.var_width == 4 and options.var_signed is False and options.auto_named is True
    assert options.taken_type_names == frozenset({"HANDLE", "other_t"})
    assert options.taken_member_names == frozenset({"DISPATCH_ARG1_0x0"})
    proposal = session.propose()
    assert proposal.name == "dispatch_arg1_t" and proposal.members[0].name == "DISPATCH_ARG1_0x0_2"


def test_session_notes_for_ignored_constants_and_truncation():
    program = dispatch()
    h = HLIL(program.func)
    h.install(h.block(h.and_(h.var(program.cmd), h.const(0xFF)), h.and_(h.var(program.cmd), h.const(0xFF)), h.cmp_e(h.var(program.cmd), h.const(1))))
    tree = adapter.function_tree(program.func)
    session = adapter.start_session(program.bv, program.func, program.cmd, tree)
    session.tree_truncated = True
    program.bv.types_error = None
    notes = session.context_notes()
    assert "Ignored: 0xff is a truncation mask, not a bit test (x2)." in notes
    assert "Note: the function is very large; only part of it was read." in notes
    truncated = adapter.ViewTypes({}, frozenset(), frozenset(), True)
    session.types = truncated
    assert session.context_notes()[-1].startswith("Note: the file has very many types")


def test_session_truncation_notes_and_lower_bounds():
    program = dispatch()
    h = HLIL(program.func)
    h.install(h.block(h.and_(h.var(program.cmd), h.const(0xFF)), h.cmp_e(h.var(program.cmd), h.const(1))))
    session = adapter.start_session(program.bv, program.func, program.cmd, adapter.function_tree(program.func))
    assert session.truncation_notes() == () and not session.propose().truncated
    session.tree_truncated = True
    assert session.truncation_notes() == ("Note: the function is very large; only part of it was read.",)
    assert session.propose().summary()[0].startswith("Evidence: at least 1 observation of at least 1 value")
    session.tree_truncated = False
    session.collection = dataclasses.replace(session.collection, truncated=True, ignored_truncated=True)
    session.types = adapter.ViewTypes({}, frozenset(), frozenset(), True)
    notes = session.truncation_notes()
    assert len(notes) == 3 and all(note in session.context_notes() for note in notes)
    assert "more constants were ignored" in notes[1] and session.propose().truncated
    assert "Ignored: 0xff is a truncation mask, not a bit test (at least x1)." in session.context_notes()


ALIAS_NOTE = (
    "Note: copies followed: at least 256, the limit; values reaching the variable through further copies were not read."
)
OBSERVATION_NOTE = "Note: observations: at least 100,000, the limit; later ones were not read."
LARGE_NOTE = "Note: the function is very large; only part of it was read."


def test_session_truncation_notes_name_the_limit_that_was_reached():
    program = dispatch()
    h = HLIL(program.func)
    h.install(h.block(h.cmp_e(h.var(program.cmd), h.const(1))))
    session = adapter.start_session(program.bv, program.func, program.cmd, adapter.function_tree(program.func))
    base = session.collection
    session.collection = dataclasses.replace(base, truncated=True, aliases_capped=True)
    assert session.truncation_notes() == (ALIAS_NOTE,)  # a small function: not "very large"
    assert ALIAS_NOTE in session.context_notes() and session.propose().truncated
    session.collection = dataclasses.replace(base, truncated=True, observations_capped=True)
    assert session.truncation_notes() == (OBSERVATION_NOTE,)
    session.collection = dataclasses.replace(base, truncated=True, aliases_capped=True, observations_capped=True)
    assert session.truncation_notes() == (ALIAS_NOTE, OBSERVATION_NOTE)
    session.tree_truncated = True  # a cut tree is still reported as such, beside the limits
    assert session.truncation_notes() == (LARGE_NOTE, ALIAS_NOTE, OBSERVATION_NOTE)


def test_a_long_copy_chain_is_reported_with_the_alias_limit():
    program = dispatch()
    h = HLIL(program.func)
    links = [program.func.add_variable(f"copy{n}", bn.Type.int(4)) for n in range(adapter.MAX_ALIASES + 4)]
    chain = [h.var_init(links[0], h.var(program.cmd))]
    chain += [h.var_init(links[n], h.var(links[n - 1])) for n in range(1, len(links))]
    h.install(h.block(*chain, h.cmp_e(h.var(program.cmd), h.const(7))))
    tree = adapter.function_tree(program.func)
    session = adapter.start_session(program.bv, program.func, program.cmd, tree)
    assert not tree.truncated and session.collection.aliases_capped
    assert session.truncation_notes() == (ALIAS_NOTE,)
    assert LARGE_NOTE not in session.context_notes()


def test_the_copies_followed_line_is_a_lower_bound_at_the_alias_limit():
    program = dispatch()
    h = HLIL(program.func)
    links = [program.func.add_variable(f"copy{n}", bn.Type.int(4)) for n in range(adapter.MAX_ALIASES + 4)]
    chain = [h.var_init(links[0], h.var(program.cmd))]
    chain += [h.var_init(links[n], h.var(links[n - 1])) for n in range(1, len(links))]
    h.install(h.block(*chain, h.cmp_e(h.var(program.cmd), h.const(7))))
    session = adapter.start_session(program.bv, program.func, program.cmd, adapter.function_tree(program.func))
    # one unit in both lines: the limit is reached after MAX_ALIASES copied variables
    assert len(session.collection.copies) == adapter.MAX_ALIASES
    notes = session.context_notes()
    assert notes[0] == f"Copies followed: at least {adapter.MAX_ALIASES} other variables."
    assert ALIAS_NOTE in notes


def test_session_without_evidence():
    program = dispatch()
    unused = program.func.add_variable("unused", bn.Type.int(4))
    with pytest.raises(
        adapter.ActionError, match="no constant is switched on, compared with, bit-tested against or assigned to unused in dispatch"
    ):
        adapter.start_session(program.bv, program.func, unused, adapter.function_tree(program.func))


def test_collecting_the_evidence_can_be_stopped():
    program = dispatch()
    h = HLIL(program.func)
    h.install(h.block(*[h.cmp_e(h.var(program.cmd), h.const(n)) for n in range(4 * POLL_INTERVAL)]))
    tree = adapter.function_tree(program.func)
    full = adapter.start_session(program.bv, program.func, program.cmd, tree)
    assert len(full.collection.observations) == 4 * POLL_INTERVAL and not full.collection.truncated
    asked = []

    def stop():
        asked.append(True)
        return True

    stopped = adapter.start_session(program.bv, program.func, program.cmd, tree, should_stop=stop)
    assert stopped.collection.truncated and 0 < len(stopped.collection.observations) < POLL_INTERVAL
    assert stopped.collection.observations == full.collection.observations[: len(stopped.collection.observations)]
    assert "Note: the function is very large; only part of it was read." in stopped.context_notes()
    assert asked == [True]  # the stop is remembered across the walks
    kept = adapter.start_session(program.bv, program.func, program.cmd, tree, should_stop=lambda: False)
    assert kept.collection == full.collection


def test_a_stopped_session_also_stops_reading_the_types():
    program = dispatch()
    for n in range(POLL_INTERVAL + 5):
        program.bv.define_user_type(f"T{n}_t", bn.Type.int(4))
    tree = adapter.function_tree(program.func)
    stopped = adapter.start_session(program.bv, program.func, program.cmd, tree, should_stop=lambda: True)
    assert stopped.types.truncated and len(stopped.types.other_types) == POLL_INTERVAL - 1
    assert not adapter.start_session(program.bv, program.func, program.cmd, tree).types.truncated


def test_ranking_the_candidates_can_be_stopped(monkeypatch):
    program = dispatch()
    asked = []
    rank = adapter.rank_candidates

    def ranking(root, **kwargs):
        asked.append(kwargs.get("should_stop"))
        return rank(root, **kwargs)

    monkeypatch.setattr(adapter, "rank_candidates", ranking)

    def stop():
        return False

    adapter.function_target(program.func, Chooser(0), should_stop=stop)
    adapter.line_target(program.statements[2], Chooser(0), should_stop=stop)  # rax_1 = arg1: two variables
    assert len(asked) == 2 and all(check is stop for check in asked)


def test_flags_session():
    program = dispatch()
    session = adapter.start_session(program.bv, program.func, program.flags, adapter.function_tree(program.func))
    kinds = [o.kind for o in session.collection.observations]
    assert kinds == [KIND_BIT_TEST, KIND_BIT_SET, KIND_BIT_CLEAR]
    assert [m.name for m in session.propose().members] == ["FLAGS_FLAG_0", "FLAGS_FLAG_2", "FLAGS_FLAG_4"]


# -------------------------------------------------------------------- apply


def _session(program, var=None):
    return adapter.start_session(program.bv, program.func, var or program.cmd, adapter.function_tree(program.func))


def test_apply_creates_the_enumeration_and_retypes_in_one_undo_step():
    program = dispatch()
    session = _session(program)
    decision = session.propose().decision()
    result = adapter.apply_decision(session, decision)
    assert result == adapter.ApplyResult("dispatch_arg1_t", MODE_CREATE, 6, 6, True, "arg1")
    enumeration = program.bv.get_type_by_name("dispatch_arg1_t")
    assert [(m.name, m.value) for m in enumeration.members][:2] == [("DISPATCH_ARG1_0x0", 0), ("DISPATCH_ARG1_0x1", 1)]
    assert enumeration.width == 4 and not enumeration.signed
    assert str(program.cmd.type) == "enum dispatch_arg1_t" and program.cmd.name == "arg1"
    assert program.func.is_var_user_defined(program.cmd)
    assert program.bv.undo_depth == 1 and program.bv.analysis_updates == 1
    program.bv.undo()
    assert program.bv.get_type_by_name("dispatch_arg1_t") is None and str(program.cmd.type) == "uint32_t"
    assert not program.func.is_var_user_defined(program.cmd)
    program.bv.redo()
    assert str(program.cmd.type) == "enum dispatch_arg1_t"


def test_apply_without_retyping():
    program = dispatch()
    session = _session(program)
    result = adapter.apply_decision(session, session.propose().decision(retype=False))
    assert not result.retyped and str(program.cmd.type) == "uint32_t"
    assert program.bv.get_type_by_name("dispatch_arg1_t") is not None


def test_negative_members_round_trip_through_the_core_representation():
    program = dispatch(cmd_type=bn.Type.int(4, True))
    session = _session(program)
    decision = Decision(MODE_CREATE, "status_t", 4, True, (("ERR", -1), ("OK", 0)), (("ERR", -1), ("OK", 0)))
    adapter.apply_decision(session, decision)
    enumeration = program.bv.get_type_by_name("status_t")
    assert enumeration._members == [("ERR", (1 << 64) - 1), ("OK", 0)]
    assert [(m.name, m.value) for m in enumeration.members] == [("ERR", -1), ("OK", 0)]


def test_append_keeps_existing_members_exactly():
    program = dispatch()
    program.bv.define_user_type("cmd_t", bn.Type.enumeration(members=[("CMD_IDLE", None), ("CMD_GO", 5)], width=4))
    program.func.create_user_var(program.cmd, bn.Type.named_type_from_registered_type(program.bv, "cmd_t"), "arg1")
    depth = program.bv.undo_depth
    session = _session(program)
    assert session.default_enum_name() == "cmd_t"
    proposal = session.propose(enum_name=session.default_enum_name())
    decision = proposal.decision()
    assert decision.mode == MODE_APPEND
    result = adapter.apply_decision(session, decision)
    assert result.mode == MODE_APPEND and not result.retyped  # already of that type
    members = program.bv.get_type_by_name("cmd_t")._members
    assert members[:2] == [("CMD_IDLE", None), ("CMD_GO", 5)]
    assert [name for name, _ in members[2:]] == ["DISPATCH_ARG1_0x1", "DISPATCH_ARG1_0x2", "DISPATCH_ARG1_0x7", "DISPATCH_ARG1_0x9"]
    assert program.bv.undo_depth == depth + 1


def test_append_with_nothing_new_still_retypes():
    program = dispatch()
    program.bv.define_user_type("all_t", bn.Type.enumeration(members=[(f"V{n}", n) for n in (0, 1, 2, 5, 7, 9)], width=4))
    session = _session(program)
    decision = session.propose(enum_name="all_t").decision()
    assert decision.mode == MODE_APPEND and decision.additions == ()
    result = adapter.apply_decision(session, decision)
    assert result.retyped and result.added == 0 and str(program.cmd.type) == "enum all_t"


def test_append_merges_again_into_the_enumeration_as_it_is_now():
    program = dispatch()
    program.bv.define_user_type("cmd_t", bn.Type.enumeration(members=[("OLD", 0)], width=4))
    first, second = _session(program), _session(program)  # two previews of the same snapshot
    earlier = first.propose(enum_name="cmd_t").decision()
    later = second.propose(enum_name="cmd_t").decision()
    assert later.mode == MODE_APPEND and later.additions == earlier.additions
    adapter.apply_decision(first, earlier)
    expected = list(program.bv.get_type_by_name("cmd_t")._members)
    depth = program.bv.undo_depth
    result = adapter.apply_decision(second, later)
    assert program.bv.get_type_by_name("cmd_t")._members == expected  # nothing appended twice
    assert result.added == 0 and program.bv.undo_depth == depth + 1


def test_append_renames_an_addition_whose_name_was_taken_meanwhile():
    program = dispatch()
    program.bv.define_user_type("cmd_t", bn.Type.enumeration(members=[("OLD", 0)], width=4))
    session = _session(program)
    decision = session.propose(enum_name="cmd_t").decision()
    (name, value), *_ = decision.additions
    program.bv.define_user_type("cmd_t", bn.Type.enumeration(members=[("OLD", 0), (name, 0x55)], width=4))
    result = adapter.apply_decision(session, decision)
    members = program.bv.get_type_by_name("cmd_t")._members
    names = [n for n, _ in members]
    assert len(names) == len(set(names)) and (name, 0x55) in members
    assert len([v for _, v in members if v == value]) == 1 and result.added == len(decision.additions)


def test_append_refuses_an_enumeration_whose_members_can_no_longer_be_read(monkeypatch):
    program = dispatch()
    program.bv.define_user_type("cmd_t", bn.Type.enumeration(members=[("OLD", 0)], width=4))
    session = _session(program)
    decision = session.propose(enum_name="cmd_t").decision()

    class Unreadable(bn.EnumerationType):
        members = property(lambda self: [bn.EnumerationMember("A", "1")])

    monkeypatch.setattr(program.bv, "get_type_by_name", lambda name: Unreadable([], 4))
    with pytest.raises(adapter.ActionError, match="members of cmd_t can no longer be read"):
        adapter.apply_decision(session, decision)


def test_replace_defines_the_edited_enumeration():
    program = dispatch()
    program.bv.define_user_type("cmd_t", bn.Type.enumeration(members=[("OLD", 0)], width=4))
    session = _session(program)
    decision = session.decision_from_text("enum cmd_t : uint8_t { NEW = 1 };", fallback_name="x", width=4, signed=False, retype=True)
    assert decision.mode == MODE_REPLACE
    adapter.apply_decision(session, decision)
    replaced = program.bv.get_type_by_name("cmd_t")
    assert replaced.width == 1 and [(m.name, m.value) for m in replaced.members] == [("NEW", 1)]


def test_failures_are_reverted():
    program = dispatch()
    session = _session(program)
    program.func.create_user_var_error = RuntimeError("core refused")
    with pytest.raises(adapter.ActionError, match="applying dispatch_arg1_t failed: core refused"):
        adapter.apply_decision(session, session.propose().decision())
    assert program.bv.get_type_by_name("dispatch_arg1_t") is None and program.bv.undo_depth == 0


def test_retyping_keeps_the_exact_name_of_a_very_long_variable():
    program = dispatch()
    long_name = "status_" + "x" * 400
    program.func._var_names[program.cmd._identity] = long_name
    session = _session(program)
    assert session.info.name.endswith("...") and len(session.info.name) == 256
    adapter.apply_decision(session, session.propose().decision())
    assert program.cmd.name == long_name and str(program.cmd.type).startswith("enum status_x")


def test_a_variable_whose_name_cannot_be_read_is_not_retyped():
    program = dispatch()
    session = _session(program)

    class Nameless:
        source_type, index, storage = program.cmd.source_type, program.cmd.index, program.cmd.storage

        @property
        def name(self):
            raise RuntimeError("core")

    session.info = adapter.VariableInfo(Nameless(), "arg1", (1, 0, 1), 4, False, "uint32_t", "", True)
    with pytest.raises(adapter.ActionError, match="cannot be retyped safely"):
        adapter.apply_decision(session, session.propose().decision())
    assert program.bv.get_type_by_name("dispatch_arg1_t") is None and program.bv.undo_depth == 0


def test_append_to_a_type_that_changed_meanwhile():
    program = dispatch()
    program.bv.define_user_type("cmd_t", bn.Type.enumeration(members=[("OLD", 0)], width=4))
    session = _session(program)
    decision = session.propose(enum_name="cmd_t").decision()
    program.bv.define_user_type("cmd_t", bn.Type.int(4))
    with pytest.raises(adapter.ActionError, match="no longer an enumeration"):
        adapter.apply_decision(session, decision)


def test_create_never_replaces_a_type_the_snapshot_missed():
    program = dispatch()
    program.bv.define_user_type("HANDLE", bn.Type.int(8))
    session = _session(program)
    session.types = adapter.ViewTypes({}, frozenset(), frozenset(), True)  # a truncated snapshot without HANDLE
    depth = program.bv.undo_depth
    decision = Decision(MODE_CREATE, "HANDLE", 4, False, (("A", 0),), (("A", 0),))
    with pytest.raises(adapter.ActionError, match="a type named HANDLE already exists; choose another name"):
        adapter.apply_decision(session, decision)
    handle = program.bv.get_type_by_name("HANDLE")
    assert handle.type_class == bn.TypeClass.IntegerTypeClass and handle.width == 8
    assert str(program.cmd.type) == "uint32_t" and program.bv.undo_depth == depth
    assert program.bv.analysis_updates == 0


def test_replace_of_a_type_that_is_no_longer_an_enumeration():
    program = dispatch()
    program.bv.define_user_type("cmd_t", bn.Type.enumeration(members=[("OLD", 0)], width=4))
    session = _session(program)
    decision = session.decision_from_text("enum cmd_t : uint8_t { NEW = 1 };", fallback_name="x", width=4, signed=False, retype=True)
    assert decision.mode == MODE_REPLACE
    program.bv.define_user_type("cmd_t", bn.Type.int(4))
    depth = program.bv.undo_depth
    with pytest.raises(adapter.ActionError, match="cmd_t is no longer an enumeration"):
        adapter.apply_decision(session, decision)
    current = program.bv.get_type_by_name("cmd_t")
    assert current.type_class == bn.TypeClass.IntegerTypeClass and current.width == 4
    assert str(program.cmd.type) == "uint32_t" and program.bv.undo_depth == depth
    program.bv.undefine_user_type("cmd_t")  # gone altogether: not replaced either
    with pytest.raises(adapter.ActionError, match="cmd_t is no longer an enumeration"):
        adapter.apply_decision(session, decision)
    assert program.bv.get_type_by_name("cmd_t") is None


def test_undo_group_fallbacks():
    calls = []

    class Manual:
        def begin_undo_actions(self):
            calls.append("begin")
            return "state"

        def commit_undo_actions(self, state):
            calls.append(("commit", state))

        def revert_undo_actions(self, state):
            calls.append(("revert", state))

    with adapter.undo_group(Manual()):
        pass
    with pytest.raises(KeyError):
        with adapter.undo_group(Manual()):
            raise KeyError("x")
    assert calls == ["begin", ("commit", "state"), "begin", ("revert", "state")]
    with adapter.undo_group(object()):
        pass


def test_logging_helpers():
    adapter.log_info("i")
    adapter.log_warn("w")
    adapter.log_error("e")
    assert bn.log_messages == [("info", "Enum Forge", "i"), ("warn", "Enum Forge", "w"), ("error", "Enum Forge", "e")]


def _walk(root):
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(child for _, child in node.children)


def test_dispatch_scenario_addresses():
    program = dispatch()
    assert program.statements[1].address == 0x401020 and program.statements[0].cases[2].address == 0x401016
    assert program.hlil.root.address == DISPATCH


# ------------------------------------------------------ C++ names (mangled, qualified)


def test_function_names_prefer_the_demangled_short_name():
    program = dispatch()
    program.func.name = "?HrToNtStatus@details@wil@@YAJJ@Z"  # Function.name is the raw symbol name
    assert adapter.function_name(program.func) == "?HrToNtStatus@details@wil@@YAJJ@Z"
    program.func.short_name = "wil::details::HrToNtStatus"
    assert adapter.function_name(program.func) == "wil::details::HrToNtStatus"
    session = _session(program)
    assert session.header() == "Forged by Enum Forge from arg1 in wil::details::HrToNtStatus"
    proposal = session.propose()
    assert proposal.name == "hr_to_nt_status_arg1_t" and proposal.plan.prefix == "HR_TO_NT_STATUS_ARG1"

    class NoSymbol:
        name = "plain_name"

        @property
        def symbol(self):
            raise RuntimeError("core")

    assert adapter.function_name(NoSymbol()) == "plain_name"


def test_a_mangled_name_alone_still_gives_a_readable_prefix():
    program = dispatch()
    program.func.name = "?HrToNtStatus@details@wil@@YAJJ@Z"
    assert _session(program).propose().plan.prefix == "HR_TO_NT_STATUS_ARG1"


COLOR_NAME = ["Foo", "Color"]


def _namespaced(program, members=(("RED", 0), ("GREEN", 1))):
    """A namespaced enumeration, keyed by two components as a C++ type from a PDB is."""
    program.bv.define_user_type(bn.QualifiedName(COLOR_NAME), bn.Type.enumeration(members=list(members), width=4))
    return program.bv.get_type_by_name(bn.QualifiedName(COLOR_NAME))


def test_view_types_keep_the_original_qualified_names():
    program = dispatch()
    _namespaced(program)
    types = adapter.view_types(program.bv)
    assert set(types.enums) == {"Foo::Color"} and types.enums["Foo::Color"].names == frozenset({"RED", "GREEN"})
    assert types.type_name("Foo::Color") == bn.QualifiedName(COLOR_NAME)
    assert types.type_name("Foo::Color").name == COLOR_NAME
    assert types.type_name("new_t") == "new_t"
    # Why the original name is kept: a str is ONE component and finds nothing.
    assert program.bv.get_type_by_name("Foo::Color") is None
    assert adapter.ViewTypes({}, frozenset(), frozenset()).type_name("x") == "x"


def test_merging_into_the_namespaced_enumeration_the_variable_has():
    program = dispatch()
    _namespaced(program)
    program.func.create_user_var(program.cmd, bn.Type.named_type_from_registered_type(program.bv, bn.QualifiedName(COLOR_NAME)), "arg1")
    session = _session(program)
    assert session.info.enum_name == "Foo::Color" and session.default_enum_name() == "Foo::Color"
    proposal = session.propose(enum_name=session.default_enum_name())
    assert proposal.merge is not None and proposal.name == "Foo::Color"
    decision = proposal.decision()
    assert decision.mode == MODE_APPEND and decision.name == "Foo::Color"
    result = adapter.apply_decision(session, decision)
    assert result.mode == MODE_APPEND and not result.retyped  # already of that type
    members = [(m.name, m.value) for m in program.bv.get_type_by_name(bn.QualifiedName(COLOR_NAME)).members]
    assert members[:2] == [("RED", 0), ("GREEN", 1)] and [name for name, _ in members[2:]] == [
        "DISPATCH_ARG1_0x2", "DISPATCH_ARG1_0x5", "DISPATCH_ARG1_0x7", "DISPATCH_ARG1_0x9"
    ]
    assert len(program.bv.types) == 1  # no sanitized copy (Foo__Color) and no one-component "Foo::Color"


def test_merging_into_a_namespaced_enumeration_by_name_retypes_with_a_live_reference():
    program = dispatch()
    _namespaced(program)
    session = _session(program)
    decision = session.propose(enum_name="Foo::Color").decision()
    adapter.apply_decision(session, decision)
    retyped = program.cmd.type
    assert str(retyped) == "enum Foo::Color" and retyped.width == 4  # resolves: not a dangling reference
    assert retyped.target(program.bv) is program.bv.get_type_by_name(bn.QualifiedName(COLOR_NAME))
    assert len(program.bv.types) == 1


def test_replacing_a_namespaced_enumeration_with_edited_text():
    program = dispatch()
    _namespaced(program)
    session = _session(program)
    decision = session.decision_from_text("enum Foo::Color : uint8_t { BLUE = 7 };", fallback_name="x", width=4, signed=False, retype=True)
    assert decision.mode == MODE_REPLACE and decision.name == "Foo::Color"
    adapter.apply_decision(session, decision)
    replaced = program.bv.get_type_by_name(bn.QualifiedName(COLOR_NAME))
    assert replaced.width == 1 and [(m.name, m.value) for m in replaced.members] == [("BLUE", 7)]
    assert len(program.bv.types) == 1 and str(program.cmd.type) == "enum Foo::Color"


def test_a_typedef_of_an_enumeration_is_extended_and_kept():
    """``FILE_INFORMATION_CLASS`` is a typedef of ``enum _FILE_INFORMATION_CLASS`` in Windows type libraries."""
    program = dispatch()
    program.bv.define_user_type("_CMD", bn.Type.enumeration(members=[("CmdIdle", 0), ("CmdGo", 5)], width=4))
    program.bv.define_user_type("CMD", bn.NamedTypeReferenceType("_CMD", program.bv.get_type_by_name("_CMD")))
    program.func.create_user_var(program.cmd, bn.Type.named_type_from_registered_type(program.bv, "CMD"), "arg1")
    session = _session(program)
    assert session.info.enum_name == "_CMD" and session.default_enum_name() == "_CMD"
    assert "CMD" in session.types.other_types  # the typedef itself is not merged into (that would replace it)
    decision = session.propose(enum_name=session.default_enum_name()).decision()
    assert decision.mode == MODE_APPEND and decision.name == "_CMD"
    result = adapter.apply_decision(session, decision)
    assert not result.retyped and str(program.cmd.type) == "CMD"  # the variable keeps its typedef
    names = [m.name for m in program.bv.get_type_by_name("_CMD").members]
    assert names[:2] == ["CmdIdle", "CmdGo"] and len(names) == 6
    assert str(program.bv.get_type_by_name("CMD")) == "enum _CMD"  # the typedef still refers to the enumeration


class _Raises:
    """A descriptor that raises like a property whose core call fails."""

    def __get__(self, obj, owner):
        raise RuntimeError("core")


def test_reads_of_odd_objects_degrade_instead_of_raising():
    class NotIterable(bn.EnumerationType):
        members = property(lambda self: 5)

    class FailsMidway(bn.EnumerationType):
        @property
        def members(self):
            yield bn.EnumerationMember("A", 1)
            raise RuntimeError("core")

    class BadMember:
        name = _Raises()
        value = 1

    class BadMembers(bn.EnumerationType):
        members = property(lambda self: [BadMember(), bn.EnumerationMember("OK", 2)])

    assert adapter.existing_enum("e", NotIterable([], 4)) is None  # unreadable members: never merged into
    assert adapter.existing_enum("e", FailsMidway([], 4)) is None
    assert adapter.existing_enum("e", BadMembers([], 4)).members == (("OK", 2),)

    class Func:
        vars = property(lambda self: 7)
        parameter_vars = _Raises()

    assert adapter.function_variables(Func()) == []

    class Version:
        version = _Raises()

    assert adapter.var_ref(Version()) is None

    class Signed:
        value = _Raises()

    class OddInteger(bn.IntegerType):
        signed = property(lambda self: Signed())

    assert adapter._signedness(OddInteger(4)) is None
    assert adapter._signedness(bn.Type.int(4, False)) is False and adapter._signedness(bn.Type.int(2, True)) is True


def test_remaining_odd_inputs():
    program = dispatch()
    phi = bn.FakeHLILInstruction(
        bn.HighLevelILOperation.HLIL_VAR_PHI,
        [("dest", bn.SSAVariable(program.copy, 3), "SSAVariable"), ("src", [bn.SSAVariable(program.cmd, 1), "junk"], "List[SSAVariable]")],
    )
    assert adapter.describe_hlil(phi).sources == (VarRef((1, 0, 1), 1),)

    class Unsigned(bn.IntegerType):
        signed = property(lambda self: None)

    assert adapter._signedness(Unsigned(4)) is None
    assert adapter.existing_enum("two\nlines", bn.Type.enumeration(members=[("A", 1)], width=4)) is None
    assert adapter._candidate_label(program.cmd, None) == "arg1 (uint32_t)"
