"""What the Binary Ninja UI shows at the cursor, and status-bar messages.

The commands are ordinary plugin commands, so they also run from the command palette
and from scripts.  When Binary Ninja runs with its UI, a command first asks the UI
which variable token is under the cursor: right-clicking ``arg1`` and choosing Forge
Enum then works on ``arg1`` directly, without asking.

``binaryninjaui`` is imported only when ``core_ui_enabled()`` says a UI exists, and every
call into it is guarded: a missing or different UI degrades to the behaviour without UI.
"""

from __future__ import annotations

from typing import Any, Optional

import binaryninja as bn

__all__ = ["STATUS_TIMEOUT_MS", "cursor_variable", "show_status", "ui_module"]

STATUS_TIMEOUT_MS = 8000
"""How long a status-bar message stays visible."""


def ui_module() -> Any:
    """The ``binaryninjaui`` module, or None without a UI."""
    try:
        if not bn.core_ui_enabled():
            return None
        import binaryninjaui
    except Exception:
        return None
    return binaryninjaui


def _contexts() -> tuple:
    """(UIContext, UIActionContext) of the active window, or (None, None)."""
    ui = ui_module()
    if ui is None:
        return None, None
    try:
        context = ui.UIContext.activeContext()
        handler = context.contentActionHandler() if context is not None else None
        action = handler.actionContext() if handler is not None else None
    except Exception:
        return None, None
    return context, action


def _same_view(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return False
    if a is b:
        return True
    try:
        return bool(a == b)
    except Exception:
        return False


def cursor_variable(bv: Any, func: Any = None) -> Optional[Any]:
    """The variable of the token under the cursor in the active view of ``bv``, or None.

    With ``func``, a cursor in another function is ignored (variables are told apart
    by source, index and storage, which can repeat across functions).  The result is
    whatever the UI reports (a ``CoreVariable`` or ``Variable``); the caller matches it
    against the variables of the function it works on.
    """
    _, action = _contexts()
    if action is None:
        return None
    try:
        if not _same_view(getattr(action, "binaryView", None), bv):
            return None
        shown = getattr(action, "function", None)
        if func is not None and shown is not None and not _same_view(shown, func):
            return None
        state = getattr(action, "token", None)
        if state is None or not getattr(state, "localVarValid", False):
            return None
        return getattr(state, "localVar", None)
    except Exception:
        return None


def _show_status_now(text: str, timeout_ms: int) -> bool:
    context, _ = _contexts()
    if context is None:
        return False
    try:
        context.mainWindow().statusBar().showMessage(f"Enum Forge: {text}", timeout_ms)
    except Exception:
        return False
    return True


def show_status(text: str, timeout_ms: int = STATUS_TIMEOUT_MS) -> bool:
    """Show ``text`` in the main window's status bar; False without a UI.

    Qt may only be used from the main thread, so a call from a background task is
    queued there (and reports True once queued).
    """
    if ui_module() is None:
        return False
    try:
        on_main_thread = bool(bn.is_main_thread())
    except Exception:
        on_main_thread = True
    if on_main_thread:
        return _show_status_now(text, timeout_ms)
    try:
        bn.execute_on_main_thread(lambda: _show_status_now(text, timeout_ms))
    except Exception:
        return False
    return True
