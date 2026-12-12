"""Compare the fake API, and the plugin's use of it, with the real Binary Ninja API.

The real ``binaryninja`` package is never imported (it needs the licensed native core);
its Python sources are parsed with ``ast``.  The module is skipped when no installation
is found.  Set ``BN_API_PATH`` to the directory that contains the ``binaryninja`` package
to check a specific installation.
"""

from __future__ import annotations

import ast
import inspect
import os
from typing import Any, Dict, List, Optional, Set

import binaryninja as fake
import pytest

from enum_forge.core import extract

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _candidates():
    configured = os.environ.get("BN_API_PATH")
    if configured:
        yield configured
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield os.path.join(local, "Programs", "Vector35", "BinaryNinja", "python")
    yield os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "Vector35", "BinaryNinja", "python")
    yield "/Applications/Binary Ninja.app/Contents/Resources/python"
    yield os.path.expanduser("~/binaryninja/python")
    yield "/opt/binaryninja/python"


def _find_api() -> Optional[str]:
    for base in _candidates():
        package = os.path.join(base, "binaryninja")
        if os.path.isfile(os.path.join(package, "highlevelil.py")) and os.path.isfile(os.path.join(package, "enums.py")):
            return package
    return None


API = _find_api()
pytestmark = pytest.mark.skipif(API is None, reason="the Binary Ninja Python API sources were not found")

_TREES: Dict[str, ast.Module] = {}


def _module(name: str) -> ast.Module:
    if name not in _TREES:
        assert API is not None
        with open(os.path.join(API, name + ".py"), encoding="utf-8") as handle:
            _TREES[name] = ast.parse(handle.read())
    return _TREES[name]


def _definition(module: str, qualname: str) -> ast.AST:
    scope: List[ast.stmt] = _module(module).body
    node: Optional[ast.AST] = None
    for part in qualname.split("."):
        matches = [n for n in scope if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == part]
        assert matches, f"{module}.{qualname} does not exist in the real API"
        node = matches[0]
        scope = node.body  # type: ignore[attr-defined]
    assert node is not None
    return node


def _real_parameters(module: str, qualname: str) -> List[str]:
    func = _definition(module, qualname)
    assert isinstance(func, ast.FunctionDef)
    args = func.args
    names = [arg.arg for arg in args.posonlyargs + args.args]
    if names and names[0] in ("self", "cls"):
        names = names[1:]
    return [name for name in names + [arg.arg for arg in args.kwonlyargs] if name != "handle"]


def _is_property(node: ast.AST) -> bool:
    return isinstance(node, ast.FunctionDef) and any(
        isinstance(decorator, ast.Name) and decorator.id == "property" for decorator in node.decorator_list
    )


# (real module, qualified name, fake object) for every API function the plugin or its tests call.
FUNCTIONS: List[tuple] = [
    ("plugin", "PluginCommand.register_for_function", fake.PluginCommand.register_for_function),
    ("plugin", "PluginCommand.register_for_high_level_il_instruction", fake.PluginCommand.register_for_high_level_il_instruction),
    ("plugin", "PluginCommand.register", fake.PluginCommand.register),
    ("plugin", "PluginCommand.register_for_address", fake.PluginCommand.register_for_address),
    ("plugin", "BackgroundTask.__init__", fake.BackgroundTask.__init__),
    ("plugin", "BackgroundTask.finish", fake.BackgroundTask.finish),
    ("plugin", "BackgroundTask.cancel", fake.BackgroundTask.cancel),
    ("plugin", "BackgroundTaskThread.__init__", fake.BackgroundTaskThread.__init__),
    ("plugin", "BackgroundTaskThread.run", fake.BackgroundTaskThread.run),
    ("plugin", "BackgroundTaskThread.start", fake.BackgroundTaskThread.start),
    ("plugin", "BackgroundTaskThread.join", fake.BackgroundTaskThread.join),
    ("settings", "Settings.__init__", fake.Settings.__init__),
    ("settings", "Settings.register_group", fake.Settings.register_group),
    ("settings", "Settings.register_setting", fake.Settings.register_setting),
    ("settings", "Settings.contains", fake.Settings.contains),
    ("settings", "Settings.get_bool", fake.Settings.get_bool),
    ("settings", "Settings.get_string", fake.Settings.get_string),
    ("settings", "Settings.set_bool", fake.Settings.set_bool),
    ("settings", "Settings.set_string", fake.Settings.set_string),
    ("interaction", "get_choice_input", fake.get_choice_input),
    ("interaction", "get_form_input", fake.get_form_input),
    ("interaction", "show_message_box", fake.show_message_box),
    ("interaction", "LabelField.__init__", fake.LabelField.__init__),
    ("interaction", "TextLineField.__init__", fake.TextLineField.__init__),
    ("interaction", "MultilineTextField.__init__", fake.MultilineTextField.__init__),
    ("interaction", "ChoiceField.__init__", fake.ChoiceField.__init__),
    ("interaction", "CheckboxField.__init__", fake.CheckboxField.__init__),
    ("mainthread", "execute_on_main_thread", fake.execute_on_main_thread),
    ("mainthread", "execute_on_main_thread_and_wait", fake.execute_on_main_thread_and_wait),
    ("mainthread", "is_main_thread", fake.is_main_thread),
    ("log", "log_debug", fake.log_debug),
    ("log", "log_info", fake.log_info),
    ("log", "log_warn", fake.log_warn),
    ("log", "log_error", fake.log_error),
    ("log", "log_alert", fake.log_alert),
    ("__init__", "core_ui_enabled", fake.core_ui_enabled),
    ("binaryview", "BinaryView.define_user_type", fake.FakeBinaryView.define_user_type),
    ("binaryview", "BinaryView.undefine_user_type", fake.FakeBinaryView.undefine_user_type),
    ("binaryview", "BinaryView.get_type_by_name", fake.FakeBinaryView.get_type_by_name),
    ("binaryview", "BinaryView.undoable_transaction", fake.FakeBinaryView.undoable_transaction),
    ("binaryview", "BinaryView.begin_undo_actions", fake.FakeBinaryView.begin_undo_actions),
    ("binaryview", "BinaryView.commit_undo_actions", fake.FakeBinaryView.commit_undo_actions),
    ("binaryview", "BinaryView.revert_undo_actions", fake.FakeBinaryView.revert_undo_actions),
    ("binaryview", "BinaryView.undo", fake.FakeBinaryView.undo),
    ("binaryview", "BinaryView.redo", fake.FakeBinaryView.redo),
    ("binaryview", "BinaryView.update_analysis", fake.FakeBinaryView.update_analysis),
    ("binaryview", "BinaryView.update_analysis_and_wait", fake.FakeBinaryView.update_analysis_and_wait),
    ("binaryview", "BinaryView.add_function", fake.FakeBinaryView.add_function),
    ("binaryview", "BinaryView.get_function_at", fake.FakeBinaryView.get_function_at),
    ("function", "Function.create_user_var", fake.FakeFunction.create_user_var),
    ("function", "Function.is_var_user_defined", fake.FakeFunction.is_var_user_defined),
    ("function", "Function.get_variable_by_name", fake.FakeFunction.get_variable_by_name),
    ("types", "Type.enumeration", fake.Type.enumeration),
    ("types", "Type.int", fake.Type.int),
    ("types", "Type.pointer", fake.Type.pointer),
    ("types", "Type.named_type_from_registered_type", fake.Type.named_type_from_registered_type),
    ("types", "EnumerationBuilder.append", fake.EnumerationBuilder.append),
    ("types", "EnumerationBuilder.remove", fake.EnumerationBuilder.remove),
    ("types", "EnumerationBuilder.replace", fake.EnumerationBuilder.replace),
    ("types", "EnumerationType.mutable_copy", fake.EnumerationType.mutable_copy),
    ("types", "NamedTypeReferenceType.target", fake.NamedTypeReferenceType.target),
    ("types", "QualifiedName.__init__", fake.QualifiedName.__init__),
    ("variable", "Variable.__init__", fake.Variable.__init__),
    ("variable", "Variable.from_core_variable", fake.Variable.from_core_variable),
]


@pytest.mark.parametrize("module, qualname, fake_object", FUNCTIONS, ids=[f"{m}.{q}" for m, q, _ in FUNCTIONS])
def test_fake_signatures_match_the_real_api(module, qualname, fake_object):
    real = _real_parameters(module, qualname)
    parameters = list(inspect.signature(fake_object).parameters.values())
    if parameters and parameters[0].name in ("self", "cls"):
        parameters = parameters[1:]
    parameters = [p for p in parameters if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) and p.name != "handle"]
    names = [p.name for p in parameters]
    assert names[: len(real)] == real, f"fake {qualname}{names} differs from the real {real}"
    extra = parameters[len(real):]
    assert all(p.default is not p.empty for p in extra), f"fake-only parameters of {qualname} need defaults"


PROPERTIES = [
    ("binaryview", "BinaryView", ["types", "functions", "file"]),
    (
        "function",
        "Function",
        ["name", "symbol", "view", "arch", "start", "vars", "parameter_vars", "hlil", "hlil_if_available", "high_level_il"],
    ),
    ("types", "CoreSymbol", ["name", "short_name", "full_name", "raw_name"]),
    ("types", "QualifiedName", ["name", "join"]),
    ("highlevelil", "HighLevelILFunction", ["root", "ssa_form", "non_ssa_form", "source_function", "instructions"]),
    ("highlevelil", "HighLevelILInstruction", ["operation", "size", "address", "detailed_operands", "parent"]),
    ("variable", "Variable", ["name", "type", "function"]),
    ("variable", "CoreVariable", ["source_type"]),
    ("mediumlevelil", "SSAVariable", ["name"]),
    ("types", "Type", ["type_class", "width", "registered_name"]),
    ("types", "IntegerType", ["signed"]),
    ("types", "EnumerationType", ["members"]),
    ("types", "EnumerationBuilder", ["members"]),
    ("types", "NamedTypeReferenceType", ["name"]),
    ("interaction", "TextLineField", ["result"]),
    ("interaction", "MultilineTextField", ["result"]),
    ("interaction", "ChoiceField", ["result"]),
    ("interaction", "CheckboxField", ["result"]),
    ("plugin", "BackgroundTask", ["progress", "can_cancel", "cancelled", "finished"]),
]


@pytest.mark.parametrize("module, cls, names", PROPERTIES, ids=[f"{m}.{c}" for m, c, _ in PROPERTIES])
def test_used_properties_exist_in_the_real_api(module, cls, names):
    body = _definition(module, cls).body  # type: ignore[attr-defined]
    properties = {node.name for node in body if _is_property(node)}
    assert not sorted(set(names) - properties), f"{cls} lacks properties {sorted(set(names) - properties)}"


def _class_attributes(module: str, cls: str) -> List[str]:
    body = _definition(module, cls).body  # type: ignore[attr-defined]
    names = []
    for node in body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.append(node.target.id)
        elif isinstance(node, ast.Assign):
            names.extend(target.id for target in node.targets if isinstance(target, ast.Name))
    return names


def test_instruction_fields_used_by_the_adapter_exist():
    assert {"function", "expr_index", "instr_index"} <= set(_class_attributes("highlevelil", "HighLevelILInstruction"))
    assert {"index", "storage"} <= set(_class_attributes("variable", "CoreVariable"))


DATACLASSES = [
    ("types", "EnumerationMember", fake.EnumerationMember),
    ("types", "BoolWithConfidence", fake.BoolWithConfidence),
    ("mediumlevelil", "SSAVariable", fake.SSAVariable),
    ("variable", "CoreVariable", fake.CoreVariable),
]


@pytest.mark.parametrize("module, cls, fake_class", DATACLASSES, ids=[c for _, c, _ in DATACLASSES])
def test_dataclass_fields_match(module, cls, fake_class):
    real = [name for name in _class_attributes(module, cls) if not name.startswith("__")]
    assert list(fake_class.__dataclass_fields__) == real


ENUMS = [
    "HighLevelILOperation",
    "TypeClass",
    "VariableSourceType",
    "NamedTypeReferenceClass",
    "FunctionGraphType",
    "MessageBoxButtonSet",
    "MessageBoxIcon",
    "MessageBoxButtonResult",
    "SettingsScope",
    "PluginCommandType",
]


@pytest.mark.parametrize("name", ENUMS)
def test_enum_values_match_the_real_api(name):
    node = _definition("enums", name)
    real = {
        target.id: ast.literal_eval(statement.value)
        for statement in node.body  # type: ignore[attr-defined]
        if isinstance(statement, ast.Assign)
        for target in statement.targets
        if isinstance(target, ast.Name)
    }
    enum_class = getattr(fake, name)
    assert {key: member.value for key, member in enum_class.__members__.items()} == real


# ------------------------------------------------------- HLIL operand roles


def _operation_classes() -> Dict[str, str]:
    """``{"HLIL_CMP_E": "HighLevelILCmpE", ...}`` from the real ``ILInstruction`` table."""
    for node in _module("highlevelil").body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ILInstruction" for t in node.targets):
            assert isinstance(node.value, ast.Dict)
            return {key.attr: value.id for key, value in zip(node.value.keys, node.value.values)}  # type: ignore[union-attr]
    raise AssertionError("highlevelil.ILInstruction was not found")


def _roles(cls: str) -> List[str]:
    """The operand names a real HLIL class's ``detailed_operands`` returns (inherited when not defined)."""
    seen: Set[str] = set()
    pending = [cls]
    while pending:
        name = pending.pop(0)
        if name in seen:
            continue
        seen.add(name)
        node = _definition("highlevelil", name)
        assert isinstance(node, ast.ClassDef)
        for item in node.body:
            if _is_property(item) and item.name == "detailed_operands":  # type: ignore[union-attr]
                tuples = [n for n in ast.walk(item) if isinstance(n, ast.Tuple) and n.elts and isinstance(n.elts[0], ast.Constant)]
                return [t.elts[0].value for t in tuples]  # type: ignore[union-attr]
        pending.extend(base.id for base in node.bases if isinstance(base, ast.Name) and base.id.startswith("HighLevelIL"))
    return []


ROLES = {
    "HLIL_SWITCH": ["condition", "default", "cases"],
    "HLIL_CASE": ["values", "body"],
    "HLIL_BLOCK": ["body"],
    "HLIL_IF": ["condition", "true", "false"],
    "HLIL_CMP_E": ["left", "right"],
    "HLIL_CMP_NE": ["left", "right"],
    "HLIL_CMP_SLT": ["left", "right"],
    "HLIL_CMP_UGE": ["left", "right"],
    "HLIL_TEST_BIT": ["left", "right"],
    "HLIL_AND": ["left", "right"],
    "HLIL_OR": ["left", "right"],
    "HLIL_ZX": ["src"],
    "HLIL_SX": ["src"],
    "HLIL_LOW_PART": ["src"],
    "HLIL_VAR": ["var"],
    "HLIL_VAR_SSA": ["var"],
    "HLIL_VAR_INIT": ["dest", "src"],
    "HLIL_VAR_INIT_SSA": ["dest", "src"],
    "HLIL_ASSIGN": ["dest", "src"],
    "HLIL_VAR_PHI": ["dest", "src"],
    "HLIL_CONST": ["constant"],
    "HLIL_CONST_PTR": ["constant"],
}
"""The operands the adapter and the core read, per operation."""


@pytest.mark.parametrize("operation, roles", sorted(ROLES.items()))
def test_operand_roles_match_the_real_hlil_classes(operation, roles):
    assert _roles(_operation_classes()[operation]) == roles


def test_nested_statement_roles_match_the_real_traverse():
    """A line walk skips exactly the operands Binary Ninja's own shallow traverse skips."""
    method = _definition("highlevelil", "HighLevelILInstruction.traverse")
    sets = [n for n in ast.walk(method) if isinstance(n, ast.Set)]
    assert sets, "traverse no longer lists the nested statement operands"
    assert {ast.literal_eval(element) for element in sets[0].elts} == extract.NESTED_ROLES


def test_every_operation_the_core_names_exists():
    names = set(fake.HighLevelILOperation.__members__)
    used = (
        extract.CAST_OPS | extract.CONST_OPS | extract.VAR_OPS | extract.EQUALITY_OPS | extract.SIGNED_OPS
        | extract.UNSIGNED_OPS | extract.INIT_OPS | {"SWITCH", "CASE", "AND", "OR", "TEST_BIT", "ASSIGN", "VAR_PHI"}
    )
    assert not {f"HLIL_{op}" for op in used} - names


def test_variable_identity_comes_from_these_fields():
    # var_identity reads source_type, index and storage, and the real Variable stores exactly those.
    source = inspect.getsource(fake)
    assert "_source_type" in source
    assert _real_parameters("variable", "Variable.__init__") == ["func", "source_type", "index", "storage"]


# ------------------------------------------------------------ plugin usage


def _top_level_names() -> Set[str]:
    """Names reachable as ``binaryninja.<name>`` in the real package."""
    names: Set[str] = set()
    star_modules = []
    for node in _module("__init__").body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            if node.names[0].name == "*":
                star_modules.append(node.module)
            else:
                names.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
    for module in star_modules:
        if not os.path.isfile(os.path.join(API, module + ".py")):  # type: ignore[arg-type]
            continue
        for node in _module(module).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                names.update(target.id for target in node.targets if isinstance(target, ast.Name))
    return {name for name in names if not name.startswith("_")}


BN_MODULES = ("plugin.py", "bn_adapter.py", "ui_bridge.py")


def _plugin_trees() -> List[ast.Module]:
    trees = []
    for name in BN_MODULES:
        with open(os.path.join(ROOT, "enum_forge", name), encoding="utf-8") as handle:
            trees.append(ast.parse(handle.read()))
    return trees


def test_every_bn_name_used_by_the_plugin_exists():
    available = _top_level_names()
    used = {
        node.attr
        for tree in _plugin_trees()
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "bn"
    }
    assert used, "the plugin does not use the API at all?"
    assert not sorted(used - available), f"missing in the real API: {sorted(used - available)}"
    for name in used:
        assert hasattr(fake, name), f"the fake lacks {name}"


# bn.<callable> -> (real module, qualified name), or None when the call is an enum or class lookup.
_CALLS: Dict[str, Any] = {
    "log_info": ("log", "log_info"),
    "log_warn": ("log", "log_warn"),
    "log_error": ("log", "log_error"),
    "core_ui_enabled": ("__init__", "core_ui_enabled"),
    "is_main_thread": ("mainthread", "is_main_thread"),
    "execute_on_main_thread": ("mainthread", "execute_on_main_thread"),
    "execute_on_main_thread_and_wait": ("mainthread", "execute_on_main_thread_and_wait"),
    "show_message_box": ("interaction", "show_message_box"),
    "get_choice_input": ("interaction", "get_choice_input"),
    "get_form_input": ("interaction", "get_form_input"),
    "TextLineField": ("interaction", "TextLineField.__init__"),
    "MultilineTextField": ("interaction", "MultilineTextField.__init__"),
    "ChoiceField": ("interaction", "ChoiceField.__init__"),
    "CheckboxField": ("interaction", "CheckboxField.__init__"),
    "Settings": ("settings", "Settings.__init__"),
    "Type.enumeration": ("types", "Type.enumeration"),
    "Type.named_type_from_registered_type": ("types", "Type.named_type_from_registered_type"),
}


def _call_name(call: ast.Call) -> Optional[str]:
    func = call.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "bn":
        return func.attr
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Attribute)
        and isinstance(func.value.value, ast.Name)
        and func.value.value.id == "bn"
    ):
        return f"{func.value.attr}.{func.attr}"
    return None


def test_plugin_call_sites_fit_the_real_signatures():
    seen = set()
    for tree in _plugin_trees():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            called = _call_name(node)
            if called is None:
                continue
            assert called in _CALLS, f"bn.{called} is called but not checked against the real API"
            seen.add(called)
            target = _CALLS[called]
            if target is None:
                continue
            real = _real_parameters(*target)
            assert len(node.args) <= len(real), f"bn.{called} gets {len(node.args)} positional arguments, the API takes {real}"
            for keyword in node.keywords:
                assert keyword.arg in real, f"bn.{called} has no parameter {keyword.arg!r}"
    assert {"get_form_input", "MultilineTextField", "Type.enumeration", "Type.named_type_from_registered_type"} <= seen


def test_registration_uses_real_plugin_command_methods():
    from enum_forge import plugin

    for method in plugin._REGISTRARS.values():
        assert _real_parameters("plugin", f"PluginCommand.{method}") == ["name", "description", "action", "is_valid"]


def test_hlil_instruction_commands_receive_the_line_instruction():
    """Why the line command reads ``instr.function.source_function``: the action gets ``func_obj[instr]``."""
    method = _definition("plugin", "PluginCommand._high_level_il_instruction_action")
    assert "action(view_obj, func_obj[instr])" in ast.unparse(method)


def test_create_user_var_and_enumeration_signatures():
    assert _real_parameters("function", "Function.create_user_var") == ["var", "var_type", "name", "ignore_disjoint_uses"]
    assert _real_parameters("types", "Type.enumeration") == ["arch", "members", "width", "sign"]
    assert _real_parameters("binaryview", "BinaryView.define_user_type") == ["name", "type_obj"]


def test_choice_labels_are_encoded_with_charmap():
    """Why the plugin makes choice labels Latin-1 safe (form prompts and texts are UTF-8)."""
    for qualname in ("get_choice_input", "ChoiceField._fill_core_struct"):
        node = _definition("interaction", qualname)
        constants = {n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        assert "charmap" in constants, qualname


def test_text_field_results_come_from_the_core_struct():
    for qualname in ("TextLineField._get_result", "MultilineTextField._get_result"):
        assert "stringResult" in ast.unparse(_definition("interaction", qualname))


def test_enumeration_members_are_converted_like_the_fake_does():
    method = _definition("types", "EnumerationType.members")
    source = ast.unparse(method)
    assert "convert_integer" in source and "isDefault" in source


# ----------------------------------------------------------------- binaryninjaui

UI_NAMES = ["UIContext", "activeContext", "contentActionHandler", "actionContext", "binaryView", "localVarValid", "localVar", "mainWindow"]
"""Names ui_bridge.py uses from binaryninjaui (statusBar and showMessage are Qt methods)."""


def _ui_binary() -> Optional[str]:
    assert API is not None
    folder = os.path.join(os.path.dirname(API), "binaryninjaui")
    if not os.path.isdir(folder):
        return None
    for name in sorted(os.listdir(folder)):
        if name.startswith("binaryninjaui") and name.endswith((".pyd", ".so")):
            return os.path.join(folder, name)
    return None


def test_ui_names_used_by_the_bridge_exist_in_binaryninjaui():
    path = _ui_binary()
    if path is None:
        pytest.skip("binaryninjaui is not installed next to the API sources")
    with open(path, "rb") as handle:
        data = handle.read()
    missing = [name for name in UI_NAMES if name.encode() not in data]
    assert not missing, f"binaryninjaui lacks {missing}"


def test_ui_names_are_the_ones_the_bridge_uses():
    import binaryninjaui as fake_ui

    with open(os.path.join(ROOT, "enum_forge", "ui_bridge.py"), encoding="utf-8") as handle:
        source = handle.read()
    for name in UI_NAMES:
        assert name in source, name
    context = fake_ui.show(object())
    for name in ("activeContext", "contentActionHandler", "mainWindow"):
        assert hasattr(context, name), name


def test_function_name_is_the_raw_symbol_name():
    """Why the adapter reads ``symbol.short_name``: ``Function.name`` is the raw (mangled) name."""
    assert "self.symbol.name" in ast.unparse(_definition("function", "Function.name"))
    assert "BNGetSymbolRawName" in ast.unparse(_definition("types", "CoreSymbol.name"))
    assert "BNGetSymbolShortName" in ast.unparse(_definition("types", "CoreSymbol.short_name"))


def test_type_mapping_iteration_yields_pairs_one_at_a_time():
    """Why view_types iterates ``bv.types`` instead of calling ``items()``, which builds every Type first."""
    method = _definition("binaryview", "TypeMapping.__iter__")
    pairs = [
        node
        for node in ast.walk(method)
        if isinstance(node, ast.Yield) and isinstance(node.value, ast.Tuple) and len(node.value.elts) == 2
    ]
    assert pairs, "TypeMapping.__iter__ no longer yields (name, type) pairs"
    assert "_build_type_cache" in ast.unparse(_definition("binaryview", "TypeMapping.items"))
    assert "TypeMapping(self)" in ast.unparse(_definition("binaryview", "BinaryView.types"))  # a fresh one per access


def test_a_str_type_name_is_one_component():
    """Why the adapter keeps the QualifiedName keys of ``bv.types``: ``str`` names become one component."""
    source = ast.unparse(_definition("types", "QualifiedName.__init__"))
    assert "self._name = [name]" in source
    assert "_types.QualifiedName(name)._to_core_struct()" in ast.unparse(_definition("binaryview", "BinaryView.get_type_by_name"))
    assert fake.QualifiedName("Foo::Color") != fake.QualifiedName(["Foo", "Color"])
    assert str(fake.QualifiedName(["Foo", "Color"])) == "Foo::Color"


# ------------------------------------------------------------------ provenance

MIN_COPIED_TEXT = 24
"""Shortest text (with at least one space) counted as copied when it appears verbatim in the real API."""


def _texts(path: str) -> List[str]:
    """The string constants (and the literal parts of f-strings) of a Python file, whitespace-normalized."""
    with open(path, encoding="utf-8") as handle:
        tree = ast.parse(handle.read())
    texts = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = " ".join(node.value.split())
            if len(text) >= MIN_COPIED_TEXT and " " in text:
                texts.append(text)
    return texts


def test_no_text_is_copied_from_the_real_api():
    """The plugin and the stand-ins share names and signatures with the real API, never its messages or docs."""
    assert API is not None
    corpus = []
    for folder, _, names in os.walk(API):
        for name in sorted(names):
            if name.endswith(".py"):
                with open(os.path.join(folder, name), encoding="utf-8", errors="replace") as handle:
                    corpus.append(" ".join(handle.read().split()))
    real = "\n".join(corpus)
    ours = [os.path.join(ROOT, "tests", "fake_binaryninja", package, "__init__.py") for package in ("binaryninja", "binaryninjaui")]
    for folder, _, names in os.walk(os.path.join(ROOT, "enum_forge")):
        ours.extend(os.path.join(folder, name) for name in sorted(names) if name.endswith(".py"))
    copied = [(os.path.relpath(path, ROOT), text) for path in ours for text in _texts(path) if text in real]
    assert not copied, f"text found verbatim in the Binary Ninja API sources: {copied}"
