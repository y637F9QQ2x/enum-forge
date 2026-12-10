"""Reconciling the preview form with the proposal it showed.

The preview shows the options (enumeration name, member prefix, kind, whether
assignments count) next to the C text of the proposal made with them.  When the form
comes back:

* if the user edited the C text, the text is applied as written (:data:`STEP_TEXT`);
* otherwise, if an option changed, the proposal is made again and shown again
  (:data:`STEP_REFRESH`), so nothing is applied that the user has not seen;
* otherwise the proposal is applied (:data:`STEP_APPLY`).

Text counts as edited only when it differs in more than line endings and trailing
whitespace (form widgets may convert either).
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Tuple

from .classify import FLAGS, SEQUENTIAL
from .forge import AUTO, KIND_CHOICES

__all__ = (
    "STEPS",
    "STEP_APPLY",
    "STEP_REFRESH",
    "STEP_TEXT",
    "ReviewOptions",
    "kind_choice_index",
    "kind_choice_labels",
    "kind_from_choice",
    "normalize_text",
    "review_step",
    "text_edited",
    "text_of",
)

STEP_APPLY = "apply"
STEP_REFRESH = "refresh"
STEP_TEXT = "text"
STEPS = (STEP_APPLY, STEP_REFRESH, STEP_TEXT)
_KIND_LABELS = MappingProxyType({SEQUENTIAL: "sequential values", FLAGS: "bit flags"})


@dataclass(frozen=True)
class ReviewOptions:
    """The options of the preview form."""

    enum_name: str
    prefix: str
    kind: str = AUTO
    include_assignments: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.enum_name, str) or not isinstance(self.prefix, str):
            raise TypeError("enum_name and prefix must be str")
        if self.kind not in KIND_CHOICES:
            raise ValueError(f"kind must be one of {', '.join(KIND_CHOICES)}")
        if not isinstance(self.include_assignments, bool):
            raise TypeError("include_assignments must be a bool")

    def normalized(self) -> Tuple[str, str, str, bool]:
        return (self.enum_name.strip(), self.prefix.strip(), self.kind, self.include_assignments)


def text_of(raw: Any) -> str:
    """A form result as text: bytes are decoded as UTF-8 (undecodable bytes replaced), None is ``""``.

    Anything that cannot be turned into text counts as ``""``.
    """
    if raw is None:
        return ""
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw).decode("utf-8", errors="replace")
    try:
        return str(raw)
    except Exception:  # a __str__ that raises (or returns something other than a str)
        return ""


def normalize_text(text: str) -> str:
    """``text`` with ``\\n`` line endings, no trailing whitespace and no blank lines around it."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "\n".join(line.rstrip() for line in lines).strip("\n")


def text_edited(shown: str, returned: str) -> bool:
    """True when ``returned`` differs from ``shown`` in more than line endings and trailing whitespace."""
    return normalize_text(shown) != normalize_text(returned)


def review_step(shown_options: ReviewOptions, shown_text: str, options: ReviewOptions, text: str) -> str:
    """What to do with a submitted preview form (see the module documentation)."""
    if text_edited(shown_text, text):
        return STEP_TEXT
    if shown_options.normalized() != options.normalized():
        return STEP_REFRESH
    return STEP_APPLY


def kind_choice_labels(detected: str) -> Tuple[str, str, str]:
    """The labels of the kind choice, in :data:`~.forge.KIND_CHOICES` order."""
    found = _KIND_LABELS.get(detected, detected)
    return (f"Detect automatically ({found})", "Sequential values", "Bit flags")


def kind_choice_index(kind: str) -> int:
    return KIND_CHOICES.index(kind) if kind in KIND_CHOICES else 0


def kind_from_choice(index: Any) -> str:
    """The kind for a choice index; anything out of range means automatic detection."""
    if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(KIND_CHOICES):
        return KIND_CHOICES[index]
    return AUTO
