from __future__ import annotations

import sys

import binaryninja as bn
import binaryninjaui as ui
import pytest

from enum_forge import ui_bridge


def test_ui_module_follows_core_ui_enabled(monkeypatch):
    assert ui_bridge.ui_module() is ui
    bn.set_ui_enabled(False)
    assert ui_bridge.ui_module() is None
    bn.set_ui_enabled(True)
    monkeypatch.setitem(sys.modules, "binaryninjaui", None)
    assert ui_bridge.ui_module() is None


def test_cursor_variable():
    view = object()
    var = bn.CoreVariable(1, 0, 1)
    assert ui_bridge.cursor_variable(view) is None  # no window
    ui.show(view, local_var=var)
    assert ui_bridge.cursor_variable(view) == var
    assert ui_bridge.cursor_variable(object()) is None  # another view
    ui.show(view, token="0x10")
    assert ui_bridge.cursor_variable(view) is None  # a token that is not a variable
    ui.UIContext._active.action.token = None
    assert ui_bridge.cursor_variable(view) is None


def test_a_cursor_in_another_function_is_ignored():
    view, shown, other = object(), object(), object()
    var = bn.CoreVariable(1, 0, 1)
    ui.show(view, function=shown, local_var=var)
    assert ui_bridge.cursor_variable(view, shown) == var
    assert ui_bridge.cursor_variable(view, other) is None
    assert ui_bridge.cursor_variable(view) == var  # no function to compare with
    ui.show(view, local_var=var)  # the UI reports no function
    assert ui_bridge.cursor_variable(view, other) == var


def test_cursor_variable_survives_a_broken_ui(monkeypatch):
    view = object()
    context = ui.show(view, local_var=bn.CoreVariable(1, 0, 1))

    class Exploding:
        @property
        def binaryView(self):
            raise RuntimeError("stale")

    context.action = Exploding()
    assert ui_bridge.cursor_variable(view) is None

    def broken():
        raise RuntimeError("no window")

    monkeypatch.setattr(ui.UIContext, "activeContext", staticmethod(broken))
    assert ui_bridge.cursor_variable(view) is None


def test_views_compare_by_equality():
    class View:
        def __init__(self, handle):
            self.handle = handle

        def __eq__(self, other):
            if isinstance(other, str):
                raise TypeError("no")
            return isinstance(other, View) and other.handle == self.handle

        __hash__ = object.__hash__

    assert ui_bridge._same_view(View(1), View(1)) and not ui_bridge._same_view(View(1), View(2))
    assert not ui_bridge._same_view(View(1), "x") and not ui_bridge._same_view(None, View(1))


def test_status_messages(monkeypatch):
    assert ui_bridge.show_status("hello") is False  # no window
    ui.show(object())
    assert ui_bridge.show_status("hello", 100) is True
    assert ui.status_messages == [("Enum Forge: hello", 100)]
    monkeypatch.setattr(bn, "is_main_thread", lambda: False)
    assert ui_bridge.show_status("queued") is True
    assert ui.status_messages[-1][0] == "Enum Forge: queued" and bn.main_thread_calls


def test_status_messages_survive_failures(monkeypatch):
    ui.show(object())

    def broken():
        raise RuntimeError("core")

    monkeypatch.setattr(bn, "is_main_thread", broken)
    assert ui_bridge.show_status("main thread unknown") is True
    monkeypatch.setattr(bn, "is_main_thread", lambda: False)
    monkeypatch.setattr(bn, "execute_on_main_thread", lambda func: broken())
    assert ui_bridge.show_status("cannot queue") is False
    monkeypatch.setattr(bn, "is_main_thread", lambda: True)

    class NoStatusBar:
        def statusBar(self):
            raise RuntimeError("closing")

    monkeypatch.setattr(ui.UIContext, "mainWindow", lambda self: NoStatusBar())
    assert ui_bridge.show_status("closing") is False
    bn.set_ui_enabled(False)
    assert ui_bridge.show_status("headless") is False


@pytest.mark.parametrize("enabled", [True, False])
def test_ui_module_never_raises(enabled, monkeypatch):
    def broken():
        raise RuntimeError("core")

    if not enabled:
        monkeypatch.setattr(bn, "core_ui_enabled", broken)
        assert ui_bridge.ui_module() is None
    else:
        assert ui_bridge.ui_module() is not None
