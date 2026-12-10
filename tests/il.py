"""Concise builders for core :class:`ILExpr` trees (no Binary Ninja involved)."""

from __future__ import annotations

from typing import Optional, Tuple

from enum_forge.core.model import ILExpr, VarRef

X = (1, 0, 10)
"""A register variable."""
Y = (1, 0, 11)
Z = (0, 0, -8)
"""A stack variable."""


def ref(identity: Tuple[int, int, int] = X, version: int = -1) -> VarRef:
    return VarRef(identity, version)


def var(identity: Tuple[int, int, int] = X, version: int = -1, size: int = 4, address: Optional[int] = None) -> ILExpr:
    return ILExpr("VAR_SSA" if version >= 0 else "VAR", size=size, var=VarRef(identity, version), address=address)


def const(value: int, size: int = 4, op: str = "CONST") -> ILExpr:
    return ILExpr(op, size=size, constant=value)


def binary(op: str, left: ILExpr, right: ILExpr, size: int = 4, address: Optional[int] = None) -> ILExpr:
    return ILExpr(op, (("left", left), ("right", right)), size=size, address=address)


def cmp_e(left: ILExpr, right: ILExpr, **kw) -> ILExpr:
    return binary("CMP_E", left, right, **kw)


def cmp_ne(left: ILExpr, right: ILExpr, **kw) -> ILExpr:
    return binary("CMP_NE", left, right, **kw)


def and_(left: ILExpr, right: ILExpr, **kw) -> ILExpr:
    return binary("AND", left, right, **kw)


def or_(left: ILExpr, right: ILExpr, **kw) -> ILExpr:
    return binary("OR", left, right, **kw)


def cast(op: str, src: ILExpr, size: int = 8) -> ILExpr:
    return ILExpr(op, (("src", src),), size=size)


def case(*values: int, body: Optional[ILExpr] = None, index: Optional[int] = None, address: Optional[int] = None) -> ILExpr:
    children = tuple(("values", const(value)) for value in values)
    if body is not None:
        children += (("body", body),)
    return ILExpr("CASE", children, index=index, address=address)


def switch(condition: ILExpr, *cases: ILExpr, default: Optional[ILExpr] = None, address: Optional[int] = None) -> ILExpr:
    children: Tuple[Tuple[str, ILExpr], ...] = (("condition", condition),)
    if default is not None:
        children += (("default", default),)
    children += tuple(("cases", item) for item in cases)
    return ILExpr("SWITCH", children, address=address)


def block(*statements: ILExpr, address: Optional[int] = None) -> ILExpr:
    return ILExpr("BLOCK", tuple(("body", item) for item in statements), address=address)


def if_(condition: ILExpr, true: Optional[ILExpr] = None, false: Optional[ILExpr] = None, address: Optional[int] = None) -> ILExpr:
    children: Tuple[Tuple[str, ILExpr], ...] = (("condition", condition),)
    if true is not None:
        children += (("true", true),)
    if false is not None:
        children += (("false", false),)
    return ILExpr("IF", children, address=address)


def assign(dest: ILExpr, src: ILExpr, address: Optional[int] = None) -> ILExpr:
    return ILExpr("ASSIGN", (("dest", dest), ("src", src)), address=address)


def var_init(identity: Tuple[int, int, int], src: ILExpr, version: int = -1, address: Optional[int] = None) -> ILExpr:
    op = "VAR_INIT_SSA" if version >= 0 else "VAR_INIT"
    return ILExpr(op, (("src", src),), var=VarRef(identity, version), address=address)


def phi(dest: VarRef, *sources: VarRef) -> ILExpr:
    return ILExpr("VAR_PHI", var=dest, sources=tuple(sources))
