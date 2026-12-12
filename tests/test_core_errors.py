from __future__ import annotations

from enum_forge.core.errors import EnumForgeError, ParseError, PlanError


def test_the_error_hierarchy():
    assert issubclass(ParseError, EnumForgeError) and issubclass(ParseError, ValueError)
    assert issubclass(PlanError, EnumForgeError) and not issubclass(PlanError, ValueError)
    assert issubclass(EnumForgeError, Exception)


def test_a_parse_error_with_a_line():
    error = ParseError("bad", 3)
    assert str(error) == "line 3: bad"
    assert error.reason == "bad" and error.line == 3


def test_a_parse_error_without_a_line():
    error = ParseError("bad")
    assert str(error) == "bad"
    assert error.reason == "bad" and error.line is None


def test_a_plan_error_keeps_its_message():
    assert str(PlanError("no values")) == "no values"
