"""The plugin entry point must work under whatever folder name Binary Ninja chooses."""

from __future__ import annotations

import importlib.util
import os
import sys
import uuid

import binaryninja as bn
import pytest
from scenarios import dispatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPECTED = [
    ("hlil_instruction", "Enum Forge\\Forge Enum from Variable..."),
    ("function", "Enum Forge\\Forge Enum for Variable..."),
]


def _load_root(name: str):
    """Import the repository root as a package called ``name``, like Binary Ninja does."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "__init__.py"), submodule_search_locations=[ROOT])
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def package_name():
    name = "installed_" + uuid.uuid4().hex[:12]
    yield name
    for key in [key for key in sys.modules if key == name or key.startswith(name + ".")]:
        del sys.modules[key]


def _plugin(package_name: str):
    return sys.modules[f"{package_name}.enum_forge.plugin"]


def test_registers_under_a_random_package_name(package_name):
    _load_root(package_name)
    assert [(entry["kind"], entry["name"]) for entry in bn.PluginCommand.registered] == EXPECTED
    assert _plugin(package_name)._REGISTERED is True
    assert bn.Settings.groups == {"enum_forge": "Enum Forge"}
    assert set(bn.Settings.schema) == {
        "enum_forge.showPreview",
        "enum_forge.memberPrefix",
        "enum_forge.followCopies",
        "enum_forge.includeAssignments",
        "enum_forge.retypeVariable",
    }
    assert not bn.logs("warn") and not bn.logs("error")
    for module in ("enum_forge", "enum_forge.plugin", "enum_forge.bn_adapter", "enum_forge.core.forge", "enum_forge.ui_bridge"):
        assert f"{package_name}.{module}" in sys.modules


def test_settings_have_their_documented_defaults(package_name):
    _load_root(package_name)
    settings = bn.Settings()
    assert settings.get_bool("enum_forge.showPreview") is True
    assert settings.get_string("enum_forge.memberPrefix") == ""
    assert settings.get_bool("enum_forge.followCopies") is True
    assert settings.get_bool("enum_forge.includeAssignments") is True
    assert settings.get_bool("enum_forge.retypeVariable") is True
    for properties in bn.Settings.schema.values():
        assert properties["ignore"] == ["SettingsProjectScope", "SettingsResourceScope"]


def test_a_second_register_call_is_a_no_op(package_name):
    _load_root(package_name)
    plugin = _plugin(package_name)
    registered = list(bn.PluginCommand.registered)
    assert plugin.register() is False
    assert bn.PluginCommand.registered == registered


def test_a_rejected_setting_is_logged(package_name, monkeypatch):
    monkeypatch.setattr(bn.Settings, "register_setting", lambda self, key, properties: False)
    _load_root(package_name)
    assert len(bn.logs("warn", "could not register the setting")) == 5
    assert len(bn.PluginCommand.registered) == 2


def test_a_missing_binaryninja_module_is_tolerated(package_name, monkeypatch):
    monkeypatch.setitem(sys.modules, "binaryninja", None)
    _load_root(package_name)
    assert bn.PluginCommand.registered == []
    assert f"{package_name}.enum_forge.plugin" not in sys.modules


def test_import_errors_inside_the_plugin_are_not_hidden(package_name, monkeypatch):
    monkeypatch.setitem(sys.modules, f"{package_name}.enum_forge.core.cenum", None)
    with pytest.raises(ImportError, match="core.cenum"):
        _load_root(package_name)
    assert bn.PluginCommand.registered == []


def test_the_entry_point_imported_as_a_plain_module_is_silent():
    spec = importlib.util.spec_from_file_location("__init__", os.path.join(ROOT, "__init__.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    assert not module.__package__
    spec.loader.exec_module(module)
    assert bn.PluginCommand.registered == []


def test_registered_commands_work_end_to_end(package_name):
    _load_root(package_name)
    program = dispatch()
    bn.queue_answers("get_form_input", True)
    line = bn.PluginCommand.find("Enum Forge\\Forge Enum from Variable...")
    assert line["is_valid"](program.bv, program.statements[0]) is True
    assert bn.PluginCommand.invoke("Enum Forge\\Forge Enum from Variable...", program.bv, program.statements[0])
    assert str(program.cmd.type) == "enum dispatch_arg1_t"
    function = bn.PluginCommand.find("Enum Forge\\Forge Enum for Variable...")
    assert function["is_valid"](program.bv, program.func) is True


def test_registered_callbacks_never_raise(package_name):
    _load_root(package_name)
    broken = object()
    for entry in bn.PluginCommand.registered:
        assert hasattr(entry["action"], "__wrapped__"), entry["name"]
        assert entry["is_valid"](broken, broken) is False
        entry["action"](broken, broken)  # reported, never raised
    assert len(bn.message_boxes) == 2
