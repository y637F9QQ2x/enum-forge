from __future__ import annotations

import pytest

from enum_forge.core.classify import FLAGS, SEQUENTIAL
from enum_forge.core.forge import AUTO
from enum_forge.core.review import (
    STEP_APPLY,
    STEP_REFRESH,
    STEP_TEXT,
    STEPS,
    ReviewOptions,
    kind_choice_index,
    kind_choice_labels,
    kind_from_choice,
    normalize_text,
    review_step,
    text_edited,
    text_of,
)

TEXT = "enum e : uint32_t\n{\n    A = 0x0,\n};\n"


def test_options_validation():
    options = ReviewOptions(" e ", " P ", FLAGS, False)
    assert options.normalized() == ("e", "P", FLAGS, False)
    with pytest.raises(TypeError):
        ReviewOptions(None, "")
    with pytest.raises(ValueError):
        ReviewOptions("e", "", "bits")
    with pytest.raises(TypeError):
        ReviewOptions("e", "", AUTO, 1)


def test_text_of():
    assert text_of(None) == "" and text_of("x") == "x" and text_of(b"caf\xc3\xa9") == "café"
    assert text_of(bytearray(b"ab")) == "ab" and text_of(b"\xff") == "�" and text_of(12) == "12"


def test_text_comparison_ignores_line_endings_and_trailing_space():
    assert normalize_text("\n\nA  \r\nB\rC\n\n") == "A\nB\nC"
    assert not text_edited(TEXT, TEXT.replace("\n", "\r\n") + "  \n")
    assert text_edited(TEXT, TEXT.replace("A = 0x0", "READY = 0x0"))


def test_review_steps():
    shown = ReviewOptions("e", "P")
    assert set(STEPS) == {STEP_APPLY, STEP_REFRESH, STEP_TEXT}
    assert review_step(shown, TEXT, ReviewOptions("e ", " P"), TEXT) == STEP_APPLY
    assert review_step(shown, TEXT, ReviewOptions("other", "P"), TEXT) == STEP_REFRESH
    assert review_step(shown, TEXT, ReviewOptions("e", "P", FLAGS), TEXT) == STEP_REFRESH
    assert review_step(shown, TEXT, ReviewOptions("e", "P", AUTO, False), TEXT) == STEP_REFRESH
    edited = TEXT.replace("A", "B")
    assert review_step(shown, TEXT, ReviewOptions("other", "P"), edited) == STEP_TEXT


def test_kind_choices():
    assert kind_choice_labels(SEQUENTIAL) == ("Detect automatically (sequential values)", "Sequential values", "Bit flags")
    assert kind_choice_labels(FLAGS)[0] == "Detect automatically (bit flags)"
    assert kind_choice_labels("odd")[0] == "Detect automatically (odd)"
    assert [kind_choice_index(kind) for kind in (AUTO, SEQUENTIAL, FLAGS, "odd")] == [0, 1, 2, 0]
    assert [kind_from_choice(index) for index in (0, 1, 2, 3, -1, None, True)] == [AUTO, SEQUENTIAL, FLAGS, AUTO, AUTO, AUTO, AUTO]


def test_form_results_that_cannot_become_text():
    class Exploding:
        def __str__(self):
            raise RuntimeError("core")

    class NotText:
        def __str__(self):
            return 5

    assert text_of(Exploding()) == "" and text_of(NotText()) == ""
    with pytest.raises(TypeError):
        text_edited("a", None)
    with pytest.raises(TypeError):
        normalize_text(b"a")
