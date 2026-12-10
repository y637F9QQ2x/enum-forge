"""A small stand-in for the parts of ``binaryninjaui`` that Enum Forge reads.

Tests describe what the UI shows with :func:`show`; ``UIContext.activeContext()`` then
returns a context whose action context reports the view, the function and the token
under the cursor.  Status-bar messages are recorded.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

FAKE = True

status_messages: List[Tuple[str, int]] = []


class HighlightTokenState:
    def __init__(self, token: Any = None, local_var: Any = None) -> None:
        self.valid = token is not None or local_var is not None
        self.token = token
        self.localVarValid = local_var is not None
        self.localVar = local_var


class UIActionContext:
    def __init__(self, bv: Any, address: int, function: Any, token: HighlightTokenState) -> None:
        self.binaryView = bv
        self.address = address
        self.function = function
        self.token = token


class _Handler:
    def __init__(self, context: UIActionContext) -> None:
        self.context = context

    def actionContext(self) -> UIActionContext:
        return self.context


class _StatusBar:
    def showMessage(self, text: str, timeout: int = 0) -> None:
        status_messages.append((text, timeout))


class _MainWindow:
    def statusBar(self) -> _StatusBar:
        return _StatusBar()


class UIContext:
    _active: Optional["UIContext"] = None

    def __init__(self, action: UIActionContext) -> None:
        self.action = action

    @staticmethod
    def activeContext() -> Optional["UIContext"]:
        return UIContext._active

    def contentActionHandler(self) -> _Handler:
        return _Handler(self.action)

    def mainWindow(self) -> _MainWindow:
        return _MainWindow()


def show(bv: Any, *, address: int = 0, function: Any = None, local_var: Any = None, token: Any = None) -> UIContext:
    """Make the active UI show ``bv`` with ``local_var`` (and ``token``) under the cursor."""
    UIContext._active = UIContext(UIActionContext(bv, address, function, HighlightTokenState(token, local_var)))
    return UIContext._active


def reset() -> None:
    UIContext._active = None
    status_messages.clear()
