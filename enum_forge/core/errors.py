"""Exceptions the core raises on purpose."""

from __future__ import annotations

from typing import Optional

__all__ = ("EnumForgeError", "ParseError", "PlanError")


class EnumForgeError(Exception):
    """Base class of every error Enum Forge raises on purpose."""


class ParseError(EnumForgeError, ValueError):
    """Malformed input text.

    ``line`` is the 1-based line of the problem when it is known; ``reason`` is the
    message without the line prefix.
    """

    def __init__(self, message: str, line: Optional[int] = None) -> None:
        super().__init__(message if line is None else f"line {line}: {message}")
        self.reason = message
        self.line = line


class PlanError(EnumForgeError):
    """No enumeration can be made (or applied) from the input; the message says why."""
