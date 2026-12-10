from __future__ import annotations

import pytest

from enum_forge.core.classify import FLAGS, SEQUENTIAL
from enum_forge.core.errors import PlanError
from enum_forge.core.layout import DEFAULT_WIDTH, Layout, choose_signedness, choose_width, is_small_negative


def test_the_variable_width_wins():
    assert choose_width(2, [4, 4, 4], [1, 2]) == (2, "the variable is 2 bytes wide")
    assert choose_width(1, [], [5]) == (1, "the variable is 1 byte wide")


@pytest.mark.parametrize("width", [3, 5, 16, 32])
def test_widths_no_enumeration_can_have(width):
    with pytest.raises(PlanError, match=f"{width} bytes wide"):
        choose_width(width, [], [1])


def test_operand_sizes_decide_without_a_variable_width():
    assert choose_width(0, [1, 1, 4], [1]) == (1, "the constants are 1-byte operands")
    assert choose_width(0, [2, 8], [1])[0] == 8  # a tie goes to the larger size
    assert choose_width(0, [0, 3, True, 16, 2], [1])[0] == 2
    assert choose_width(True, [2], [1])[0] == 2


def test_default_width():
    assert choose_width(0, [], [1, -1, 0xFFFFFFFF]) == (DEFAULT_WIDTH, "no operand size is known; 4 bytes like a C int")
    assert choose_width(0, [0], [1 << 40]) == (8, "no operand size is known and a value needs 8 bytes")


def test_small_negatives():
    assert is_small_negative(0xFFFFFFFF, 4) and is_small_negative(0xFFFF0000, 4)
    assert not is_small_negative(0xFFFEFFFF, 4) and not is_small_negative(0x80000000, 4)
    assert not is_small_negative(5, 4)
    assert is_small_negative(0xC0, 1) and not is_small_negative(0xBF, 1)


def test_flags_are_unsigned():
    assert choose_signedness([0x80000000, 1], 4, kind=FLAGS, var_signed=True) == (False, "bit flags are unsigned")


def test_negative_values_make_a_signed_enumeration():
    assert choose_signedness([0, 1, 0xFFFFFFFF], 4, kind=SEQUENTIAL, var_signed=False)[0] is True


def test_large_top_bit_values():
    assert choose_signedness([0x80000000], 4, kind=SEQUENTIAL) == (False, "values with the top bit set read best unsigned")
    assert choose_signedness([0xDEADBEEF], 4, kind=SEQUENTIAL, var_signed=True) == (True, "the variable is signed")


def test_without_negative_values():
    assert choose_signedness([1, 2], 4, kind=SEQUENTIAL, var_signed=True) == (True, "keeps the variable's signed type")
    assert choose_signedness([1, 2], 4, kind=SEQUENTIAL, var_signed=False) == (False, "keeps the variable's unsigned type")
    assert choose_signedness([1], 4, kind=SEQUENTIAL, signed_votes=2, unsigned_votes=1)[0] is True
    assert choose_signedness([1], 4, kind=SEQUENTIAL, signed_votes=1, unsigned_votes=2)[0] is False
    assert choose_signedness([1], 4, kind=SEQUENTIAL) == (False, "no negative values are observed")


def test_layout_type_names():
    assert Layout(4, True, "a", "b").c_type == "int32_t"
    assert Layout(1, False, "a", "b").c_type == "uint8_t"


def test_narrow_unsigned_variables_stay_unsigned():
    # A uint8_t opcode: 0xc3, 0xe8 and 0xff are not -61, -24 and -1, whether or not a value
    # between 0x80 and 0xbf happens to be seen too.
    expected = (False, "keeps the variable's unsigned type")
    assert choose_signedness([0x01, 0xC3, 0xE8, 0xFF], 1, kind=SEQUENTIAL, var_signed=False) == expected
    assert choose_signedness([0x01, 0x90, 0xC3, 0xFF], 1, kind=SEQUENTIAL, var_signed=False) == expected
    assert choose_signedness([0x0001, 0xFFFF], 2, kind=SEQUENTIAL, var_signed=False) == expected
    # A signed or untyped narrow variable still reads small negatives as such.
    assert choose_signedness([0x01, 0xFF], 1, kind=SEQUENTIAL, var_signed=True)[0] is True
    assert choose_signedness([0x01, 0xFF], 1, kind=SEQUENTIAL)[0] is True
    assert choose_signedness([0x01, 0xFFFE], 2, kind=SEQUENTIAL, signed_votes=0)[0] is True
    # From 4 bytes on, -1 and -2 make the enumeration signed even for an unsigned variable.
    assert choose_signedness([0, 0xFFFFFFFF], 4, kind=SEQUENTIAL, var_signed=False)[0] is True
