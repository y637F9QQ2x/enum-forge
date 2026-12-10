"""Fake programs shared by the adapter and plugin tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import binaryninja as bn
from hlil_builder import HLIL

DISPATCH = 0x401000


@dataclass
class Program:
    bv: Any
    func: Any
    cmd: Any
    """``arg1``: switched on, compared with 7, copied into ``rax_1``."""
    copy: Any
    """``rax_1 = arg1``; compared with 9."""
    count: Any
    """Assigned 0, compared with ``<``."""
    flags: Any
    """Bit-tested, OR-ed and AND-ed."""
    hlil: Any
    statements: Any


def _build(h: HLIL, read: Callable[[Any, int], Any], init: Callable[[Any, int, Any], Any], p: "Program") -> Any:
    return h.at(
        DISPATCH,
        h.block(
            h.at(
                0x401010,
                h.switch(
                    read(p.cmd, 0),
                    [
                        h.at(0x401012, h.case([h.const(0)], h.ret())),
                        h.at(0x401014, h.case([h.const(1), h.const(2)], h.ret())),
                        h.at(0x401016, h.case([h.const(5)], h.ret())),
                    ],
                ),
            ),
            h.at(0x401020, h.if_(h.cmp_e(read(p.cmd, 0), h.const(7)))),
            h.at(0x401030, init(p.copy, 1, read(p.cmd, 0))),
            h.at(0x401038, h.if_(h.cmp_ne(read(p.copy, 1), h.const(9)))),
            h.at(0x401040, h.assign(read(p.count, 1), h.const(0))),
            h.at(0x401048, h.if_(h.cmp_slt(read(p.count, 1), h.const(10)))),
            h.at(0x401050, h.if_(h.cmp_ne(h.and_(read(p.flags, 0), h.const(4)), h.const(0)))),
            h.at(0x401058, h.assign(read(p.flags, 1), h.or_(read(p.flags, 0), h.const(0x10)))),
            h.at(0x401060, h.assign(read(p.flags, 2), h.and_(read(p.flags, 1), h.const(0xFFFFFFFE)))),
        ),
    )


def dispatch(*, ssa: bool = True, ready: bool = True, cmd_type: Any = None) -> Program:
    """``dispatch(arg1)``: a switch on ``arg1``, a copy of it, a counter and a flags word.

    Non-SSA HLIL (statement addresses in brackets)::

        [0x401010] switch (arg1) { case 0: ...  case 1: case 2: ...  case 5: ... }
        [0x401020] if (arg1 == 7) ...
        [0x401030] int32_t rax_1 = arg1
        [0x401038] if (rax_1 != 9) ...
        [0x401040] count = 0
        [0x401048] if (count < 10) ...
        [0x401050] if ((flags & 4) != 0) ...
        [0x401058] flags = flags | 0x10
        [0x401060] flags = flags & 0xfffffffe

    The SSA form has the same statements with versioned variables.
    """
    bv = bn.FakeBinaryView()
    func = bv.add_function(DISPATCH, name="dispatch")
    stack = bn.VariableSourceType.StackVariableSourceType
    program = Program(
        bv,
        func,
        func.add_variable("arg1", cmd_type if cmd_type is not None else bn.Type.int(4, False), parameter=True, storage=1),
        func.add_variable("rax_1", bn.Type.int(4, True), storage=2),
        func.add_variable("count", bn.Type.int(4, True), source_type=stack, storage=-0x14),
        func.add_variable("flags", bn.Type.int(4, False), source_type=stack, storage=-0x18),
        None,
        None,
    )
    h = HLIL(func)
    root = _build(h, lambda var, version: h.var(var), lambda var, version, src: h.var_init(var, src), program)
    ssa_root = None
    if ssa:
        ssa_root = _build(
            h, lambda var, version: h.var_ssa(var, version), lambda var, version, src: h.var_init_ssa(var, version, src), program
        )
    program.hlil = h.install(root, ssa_root, ready=ready)
    program.statements = list(root.body)
    return program
