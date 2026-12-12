"""Builders for the fake High Level IL of ``tests/fake_binaryninja``."""

from __future__ import annotations

from typing import Any, List, Sequence, Tuple

import binaryninja as bn

Op = bn.HighLevelILOperation
_EXPR = "HighLevelILInstruction"
_LIST = "List[HighLevelILInstruction]"


class HLIL:
    """Builds fake HLIL instructions for one function; :meth:`install` attaches them to it.

    Nodes are created without an address (0); :meth:`at` stamps an address on every
    node of a finished subtree that has none yet, so nested statements keep their own.
    """

    def __init__(self, func: Any) -> None:
        self.func = func

    def _node(self, op: Op, operands: List[Tuple[str, Any, str]], size: int = 0) -> Any:
        return bn.FakeHLILInstruction(op, operands, size, 0)

    def at(self, address: int, node: Any) -> Any:
        """Give ``address`` to every node of ``node``'s subtree that has no address yet."""
        stack = [node]
        while stack:
            current = stack.pop()
            if current._address == 0:
                current._address = address
            stack.extend(_children(current))
        return node

    # -- leaves -------------------------------------------------------------------

    def nop(self) -> Any:
        return self._node(Op.HLIL_NOP, [])

    def var(self, v: Any, size: int = 4) -> Any:
        return self._node(Op.HLIL_VAR, [("var", v, "Variable")], size)

    def var_ssa(self, v: Any, version: int, size: int = 4) -> Any:
        return self._node(Op.HLIL_VAR_SSA, [("var", bn.SSAVariable(v, version), "SSAVariable")], size)

    def const(self, value: int, size: int = 4) -> Any:
        return self._node(Op.HLIL_CONST, [("constant", value, "int")], size)

    def const_ptr(self, value: int, size: int = 8) -> Any:
        return self._node(Op.HLIL_CONST_PTR, [("constant", value, "int")], size)

    def float_const(self, value: float, size: int = 8) -> Any:
        return self._node(Op.HLIL_FLOAT_CONST, [("constant", value, "float")], size)

    # -- expressions ----------------------------------------------------------------

    def binary(self, op: Op, left: Any, right: Any, size: int = 4) -> Any:
        return self._node(op, [("left", left, _EXPR), ("right", right, _EXPR)], size)

    def cmp_e(self, left: Any, right: Any, size: int = 1) -> Any:
        return self.binary(Op.HLIL_CMP_E, left, right, size)

    def cmp_ne(self, left: Any, right: Any, size: int = 1) -> Any:
        return self.binary(Op.HLIL_CMP_NE, left, right, size)

    def cmp_slt(self, left: Any, right: Any, size: int = 1) -> Any:
        return self.binary(Op.HLIL_CMP_SLT, left, right, size)

    def and_(self, left: Any, right: Any, size: int = 4) -> Any:
        return self.binary(Op.HLIL_AND, left, right, size)

    def or_(self, left: Any, right: Any, size: int = 4) -> Any:
        return self.binary(Op.HLIL_OR, left, right, size)

    def test_bit(self, left: Any, right: Any, size: int = 1) -> Any:
        return self.binary(Op.HLIL_TEST_BIT, left, right, size)

    def zx(self, src: Any, size: int = 8) -> Any:
        return self._node(Op.HLIL_ZX, [("src", src, _EXPR)], size)

    def call(self, dest: Any, *params: Any) -> Any:
        return self._node(Op.HLIL_CALL, [("dest", dest, _EXPR), ("params", list(params), _LIST)], 8)

    # -- statements -------------------------------------------------------------------

    def block(self, *statements: Any) -> Any:
        return self._node(Op.HLIL_BLOCK, [("body", list(statements), _LIST)])

    def if_(self, condition: Any, true: Any = None, false: Any = None) -> Any:
        return self._node(
            Op.HLIL_IF,
            [("condition", condition, _EXPR), ("true", true or self.nop(), _EXPR), ("false", false or self.nop(), _EXPR)],
        )

    def case(self, values: Sequence[Any], body: Any = None) -> Any:
        return self._node(Op.HLIL_CASE, [("values", list(values), _LIST), ("body", body or self.nop(), _EXPR)])

    def switch(self, condition: Any, cases: Sequence[Any], default: Any = None) -> Any:
        return self._node(
            Op.HLIL_SWITCH,
            [("condition", condition, _EXPR), ("default", default or self.nop(), _EXPR), ("cases", list(cases), _LIST)],
        )

    def assign(self, dest: Any, src: Any) -> Any:
        return self._node(Op.HLIL_ASSIGN, [("dest", dest, _EXPR), ("src", src, _EXPR)])

    def var_init(self, v: Any, src: Any) -> Any:
        return self._node(Op.HLIL_VAR_INIT, [("dest", v, "Variable"), ("src", src, _EXPR)])

    def var_init_ssa(self, v: Any, version: int, src: Any) -> Any:
        return self._node(Op.HLIL_VAR_INIT_SSA, [("dest", bn.SSAVariable(v, version), "SSAVariable"), ("src", src, _EXPR)])

    def phi(self, v: Any, version: int, sources: Sequence[Tuple[Any, int]]) -> Any:
        return self._node(
            Op.HLIL_VAR_PHI,
            [
                ("dest", bn.SSAVariable(v, version), "SSAVariable"),
                ("src", [bn.SSAVariable(var, ver) for var, ver in sources], "List[SSAVariable]"),
            ],
        )

    def ret(self, *values: Any) -> Any:
        return self._node(Op.HLIL_RET, [("src", list(values), _LIST)])

    # -- installation -------------------------------------------------------------------

    def install(self, root: Any, ssa_root: Any = None, *, ready: bool = True) -> Any:
        """Attach ``root`` (and ``ssa_root``, its SSA form) to the function and return its HLIL."""
        hlil = bn.FakeHLILFunction(self.func, root, _statements(root))
        _attach(root, hlil)
        if ssa_root is not None:
            ssa = bn.FakeHLILFunction(self.func, ssa_root, _statements(ssa_root))
            _attach(ssa_root, ssa)
            hlil._ssa = ssa
            ssa._ssa = ssa
            ssa._non_ssa = hlil
        self.func.set_hlil(hlil, ready=ready)
        return hlil


def _children(node: Any) -> List[Any]:
    found = []
    for _, value, _ in node.detailed_operands:
        if isinstance(value, bn.FakeHLILInstruction):
            found.append(value)
        elif isinstance(value, list):
            found.extend(item for item in value if isinstance(item, bn.FakeHLILInstruction))
    return found


def _statements(root: Any) -> List[Any]:
    if root is not None and root.operation == Op.HLIL_BLOCK:
        return list(root.body)
    return [root] if root is not None else []


def _attach(root: Any, hlil: Any) -> None:
    """Give every node of ``root`` its function, its parent and an expression index; statements get instruction indices."""
    root.parent = None
    stack = [root]
    index = 0
    while stack:
        node = stack.pop()
        node.function = hlil
        node.expr_index = index
        index += 1
        children = _children(node)
        for child in children:
            child.parent = node
        stack.extend(reversed(children))
    for number, statement in enumerate(_statements(root)):
        statement.instr_index = number
