"""Static checks of the repository's engineering rules (no plugin code is executed)."""

from __future__ import annotations

import ast
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(ROOT, "enum_forge")


def _python_files(base: str) -> list:
    found = []
    for directory, subdirectories, files in os.walk(base):
        subdirectories[:] = sorted(name for name in subdirectories if name not in ("__pycache__", ".pytest_cache"))
        found.extend(os.path.join(directory, name) for name in sorted(files) if name.endswith(".py"))
    return found


PACKAGE_FILES = [os.path.join(ROOT, "__init__.py")] + _python_files(PACKAGE)
CORE_FILES = _python_files(os.path.join(PACKAGE, "core"))
TEST_FILES = _python_files(os.path.join(ROOT, "tests"))
BN_FILES = {os.path.join(PACKAGE, name) for name in ("bn_adapter.py", "plugin.py", "ui_bridge.py")}
UI_FILES = {os.path.join(PACKAGE, "ui_bridge.py")}
"""The only module that may import binaryninjaui, and only inside a function (never at import time)."""


def _rel(path: str) -> str:
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def _tree(path: str) -> ast.Module:
    with open(path, encoding="utf-8") as handle:
        return ast.parse(handle.read(), filename=path)


def _imports(tree: ast.AST) -> list:
    """``(level, module, imported names)`` of every import statement."""
    result = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            result.extend((0, alias.name, []) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            result.append((node.level, node.module or "", [alias.name for alias in node.names]))
    return result


def test_the_required_layout_exists():
    names = {_rel(path) for path in PACKAGE_FILES}
    assert {
        "__init__.py",
        "enum_forge/__init__.py",
        "enum_forge/bn_adapter.py",
        "enum_forge/plugin.py",
        "enum_forge/ui_bridge.py",
        "enum_forge/core/__init__.py",
        "enum_forge/core/errors.py",
        "enum_forge/core/model.py",
        "enum_forge/core/iltree.py",
        "enum_forge/core/extract.py",
        "enum_forge/core/cluster.py",
        "enum_forge/core/classify.py",
        "enum_forge/core/layout.py",
        "enum_forge/core/naming.py",
        "enum_forge/core/cenum.py",
        "enum_forge/core/merge.py",
        "enum_forge/core/forge.py",
        "enum_forge/core/review.py",
    } <= names
    tests = {_rel(path) for path in TEST_FILES}
    assert {
        "tests/conftest.py",
        "tests/fake_binaryninja/binaryninja/__init__.py",
        "tests/fake_binaryninja/binaryninjaui/__init__.py",
        "tests/test_adapter.py",
        "tests/test_plugin.py",
        "tests/test_manifest.py",
        "tests/test_registration.py",
        "tests/test_core_fuzz.py",
    } <= tests
    for module in (
        "errors", "model", "iltree", "extract", "cluster", "classify", "layout", "naming", "cenum", "merge", "forge", "review"
    ):
        assert f"tests/test_core_{module}.py" in tests, module


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_imports_only_the_standard_library(path):
    for level, module, _ in _imports(_tree(path)):
        if level:
            continue
        top = module.split(".")[0]
        assert top != "binaryninja", f"{_rel(path)} imports binaryninja"
        assert top in sys.stdlib_module_names, f"{_rel(path)} imports the non-stdlib module {module}"


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_never_mentions_binaryninja_imports(path):
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    assert "import binaryninja" not in source and "from binaryninja" not in source


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=_rel)
def test_package_imports_are_relative(path):
    for level, module, _ in _imports(_tree(path)):
        if level:
            continue
        top = module.split(".")[0]
        assert top != "enum_forge", f"{_rel(path)} imports its own package absolutely"
        if top == "binaryninja":
            assert path in BN_FILES, f"{_rel(path)} must not import binaryninja"
        elif top == "binaryninjaui":
            assert path in UI_FILES, f"{_rel(path)} must not import binaryninjaui"
        else:
            assert top in sys.stdlib_module_names, f"{_rel(path)} imports {module}"


@pytest.mark.parametrize("path", sorted(UI_FILES), ids=_rel)
def test_binaryninjaui_is_imported_lazily(path):
    """Headless Binary Ninja raises on ``import binaryninjaui``: it may only happen inside a function."""
    tree = _tree(path)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for _, module, _ in _imports(node):
            assert module.split(".")[0] != "binaryninjaui", f"{_rel(path)} imports binaryninjaui at module level"
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    assert any(module == "binaryninjaui" for function in functions for _, module, _ in _imports(function))


def test_entry_point_has_the_required_shape():
    tree = _tree(os.path.join(ROOT, "__init__.py"))
    (handler,) = [node for node in tree.body if isinstance(node, ast.Try)]
    first = handler.body[0]
    assert isinstance(first, ast.ImportFrom) and first.level == 1
    assert first.module == "enum_forge.plugin"
    assert [(alias.name, alias.asname) for alias in first.names] == [("register", "_r")]
    call = handler.body[1]
    assert isinstance(call, ast.Expr) and isinstance(call.value, ast.Call) and call.value.func.id == "_r"
    (except_handler,) = handler.handlers
    assert isinstance(except_handler.type, ast.Name) and except_handler.type.id == "ImportError"


DANGEROUS_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint", "input"}
DANGEROUS_MODULES = {
    "subprocess", "socket", "ssl", "urllib", "http", "ftplib", "smtplib", "telnetlib", "xmlrpc", "requests",
    "pickle", "marshal", "shelve", "ctypes", "multiprocessing", "webbrowser", "asyncio",
}
DANGEROUS_OS = {"system", "popen", "startfile", "fork", "forkpty", "remove", "unlink"}
"""``os`` functions plugin code must not call, besides every ``spawn*``, ``exec*`` and ``posix_spawn*``."""


def _dangerous_os(name: str) -> bool:
    return name in DANGEROUS_OS or name.startswith(("spawn", "exec", "posix_spawn"))


def _forbidden_os_uses(tree: ast.AST) -> list:
    """Calls of forbidden ``os`` functions, through ``os``, an ``import os as`` alias or ``from os import``."""
    aliases = {"os"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases.update(alias.asname for alias in node.names if alias.name == "os" and alias.asname)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and not node.level and node.module == "os":
            found.extend(
                f"line {node.lineno}: from os import {alias.name}"
                for alias in node.names
                if alias.name == "*" or _dangerous_os(alias.name)
            )
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id in aliases:
                if _dangerous_os(func.attr):
                    found.append(f"line {node.lineno}: {func.value.id}.{func.attr}()")
    return found


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=_rel)
def test_no_dynamic_code_processes_network_or_telemetry(path):
    tree = _tree(path)
    for level, module, _ in _imports(tree):
        assert level or module.split(".")[0] not in DANGEROUS_MODULES, f"{_rel(path)} imports {module}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                assert func.id not in DANGEROUS_CALLS, f"{_rel(path)}:{node.lineno} calls {func.id}"
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                if func.value.id == "importlib":
                    assert func.attr != "import_module", f"{_rel(path)}:{node.lineno}"
    assert not _forbidden_os_uses(tree), f"{_rel(path)}: {_forbidden_os_uses(tree)}"


def test_the_os_check_catches_every_form():
    for source in (
        "from os import execvp",
        "from os import path, system as run",
        "from os import *",
        "import os as o\no.system('x')",
        "import os\nos.posix_spawnp('x', ['x'], {})",
        "import os\nos.spawnlpe(0, 'x', 'x', {})",
        "import os\nos.execvpe('x', ['x'], {})",
        "import os\nos.forkpty()",
        "import os\nos.unlink('x')",
    ):
        assert _forbidden_os_uses(ast.parse(source)), source
    harmless = "import os\nos.path.join('a', 'b')\nos.environ.get('X')\nfrom os import path, sep\nimport os.path as p\np.exists('x')"
    assert _forbidden_os_uses(ast.parse(harmless)) == []


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_has_no_module_level_mutable_state(path):
    """Module-level names in the core are bound once to immutable values (or functions/classes)."""
    tree = _tree(path)
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        assert not isinstance(value, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)), (
            f"{_rel(path)}:{node.lineno} binds a mutable container at module level"
        )
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            assert value.func.id not in {"list", "dict", "set", "bytearray", "defaultdict"}, f"{_rel(path)}:{node.lineno}"
        for target in targets:
            assert isinstance(target, ast.Name), f"{_rel(path)}:{node.lineno}"
    for node in ast.walk(tree):
        assert not isinstance(node, (ast.Global, ast.Nonlocal)), f"{_rel(path)}:{node.lineno} uses global state"


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_raises_only_its_own_errors_or_argument_errors(path):
    allowed = {"ParseError", "PlanError", "EnumForgeError", "TypeError", "ValueError"}
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Raise) and node.exc is not None:
            target = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            name = target.id if isinstance(target, ast.Name) else getattr(target, "attr", "")
            assert name in allowed, f"{_rel(path)}:{node.lineno} raises {name}"


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_sources_parse_with_the_python_310_grammar(path):
    with open(path, encoding="utf-8") as handle:
        ast.parse(handle.read(), filename=path, feature_version=(3, 10))


NEWER_NAMES = {
    ("typing", "Self"), ("typing", "override"), ("typing", "Never"), ("typing", "LiteralString"),
    ("typing", "assert_never"), ("typing", "reveal_type"), ("typing", "TypeVarTuple"), ("typing", "Unpack"),
    ("typing", "TypeAliasType"), ("datetime", "UTC"), ("itertools", "batched"), ("enum", "StrEnum"),
    ("contextlib", "chdir"), ("hashlib", "file_digest"), ("asyncio", "TaskGroup"),
}


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_no_apis_newer_than_python_310(path):
    tree = _tree(path)
    for _, module, names in _imports(tree):
        assert module.split(".")[0] != "tomllib", f"{_rel(path)} imports tomllib"
        for name in names:
            assert (module, name) not in NEWER_NAMES, f"{_rel(path)} imports {module}.{name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            assert (node.value.id, node.attr) not in NEWER_NAMES, f"{_rel(path)}:{node.lineno}"
        if isinstance(node, ast.Name):
            assert node.id not in {"ExceptionGroup", "BaseExceptionGroup"}, f"{_rel(path)}:{node.lineno}"
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            assert not getattr(node, "type_params", None), f"{_rel(path)}:{node.lineno} uses PEP 695 generics"
        assert type(node).__name__ not in {"TypeAlias", "TryStar"}, f"{_rel(path)}:{node.lineno}"


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_modules_with_code_postpone_annotations(path):
    tree = _tree(path)
    if not any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) for node in tree.body):
        return
    assert any(
        isinstance(node, ast.ImportFrom) and node.module == "__future__" and any(a.name == "annotations" for a in node.names)
        for node in tree.body
    ), f"{_rel(path)} lacks 'from __future__ import annotations'"


def test_text_files_are_utf8_lf_without_bom():
    for directory, subdirectories, files in os.walk(ROOT):
        subdirectories[:] = [name for name in subdirectories if name not in ("__pycache__", ".pytest_cache", ".git")]
        for name in files:
            if name.endswith((".py", ".md", ".json", ".toml", ".yml")) or name in ("LICENSE", ".gitignore", ".gitattributes"):
                with open(os.path.join(directory, name), "rb") as handle:
                    raw = handle.read()
                assert not raw.startswith(b"\xef\xbb\xbf"), name
                assert b"\r" not in raw, f"{name} has CR line endings"
                raw.decode("utf-8")


PERF_VARIABLE = "ENUM_FORGE_PERF"
"""The opt-in for wall-clock budgets: shared CI runners are several times slower than a workstation."""
CLOCKS = {
    "perf_counter", "perf_counter_ns", "monotonic", "monotonic_ns", "process_time", "process_time_ns", "thread_time",
    "thread_time_ns", "time", "time_ns",
}


def _ungated_timing_asserts(tree: ast.AST) -> list:
    """Lines of assertions that compare a clock reading (directly or through a variable) outside a PERF gate.

    A gate is an ``if`` whose test mentions ``ENUM_FORGE_PERF`` (``if os.environ.get("ENUM_FORGE_PERF"):``);
    only its body is gated.  ``if <clock comparison>: pytest.fail(...)`` (or ``raise``) counts as an assertion.
    """
    imported = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "time"
        for alias in node.names
        if alias.name in CLOCKS
    }

    def reads_clock(expr: ast.AST, derived: set) -> bool:
        for node in ast.walk(expr):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "time":
                    if func.attr in CLOCKS:
                        return True
                if isinstance(func, ast.Name) and func.id in imported:
                    return True
            if isinstance(node, ast.Name) and node.id in derived:
                return True
        return False

    derived: set = set()
    changed = True
    while changed:  # names bound to a clock reading, or to anything computed from one
        changed = False
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and node.value is not None:
                if reads_clock(node.value, derived):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for name in (n for target in targets for n in ast.walk(target) if isinstance(n, ast.Name)):
                        if name.id not in derived:
                            derived.add(name.id)
                            changed = True

    def clock_comparison(expr: ast.AST) -> bool:
        return any(isinstance(node, ast.Compare) and reads_clock(node, derived) for node in ast.walk(expr))

    def fails(statements: list) -> bool:
        for node in (n for statement in statements for n in ast.walk(statement)):
            if isinstance(node, ast.Raise):
                return True
            if isinstance(node, ast.Call):
                func = node.func
                if (isinstance(func, ast.Attribute) and func.attr == "fail") or (isinstance(func, ast.Name) and func.id == "fail"):
                    return True
        return False

    found = []

    def visit(node: ast.AST, gated: bool) -> None:
        if isinstance(node, ast.If):
            gate = any(isinstance(n, ast.Constant) and n.value == PERF_VARIABLE for n in ast.walk(node.test))
            if not gated and not gate and clock_comparison(node.test) and fails(node.body):
                found.append(node.lineno)
            for child in node.body:
                visit(child, gated or gate)
            for child in node.orelse:
                visit(child, gated)
            return
        if isinstance(node, ast.Assert) and not gated and clock_comparison(node):
            found.append(node.lineno)
        for child in ast.iter_child_nodes(node):
            visit(child, gated)

    visit(tree, False)
    return found


@pytest.mark.parametrize("path", TEST_FILES, ids=_rel)
def test_no_wall_clock_budget_runs_by_default(path):
    """Every elapsed-time assertion is opt-in (ENUM_FORGE_PERF); the work and its functional checks still run."""
    assert not _ungated_timing_asserts(_tree(path)), f"{_rel(path)}: lines {_ungated_timing_asserts(_tree(path))}"


def test_the_timing_check_catches_every_form():
    for source in (
        "import time\nstarted = time.perf_counter()\nassert time.perf_counter() - started < 30",
        "import time\nstarted = time.monotonic()\nelapsed = time.monotonic() - started\nassert elapsed < 30",
        "from time import perf_counter as clock\nstarted = clock()\nassert clock() - started <= 1",
        "import time, pytest\nstarted = time.process_time()\nif time.process_time() - started > 5:\n    pytest.fail('slow')",
        "import os, time\nstarted = time.perf_counter()\nif os.environ.get('ENUM_FORGE_PERF'):\n    pass\n"
        "else:\n    assert time.perf_counter() - started < 30",
        "import os, time\ndef test():\n    started = time.time()\n    if os.environ.get('OTHER_PERF'):\n"
        "        assert time.time() - started < 30",
    ):
        assert _ungated_timing_asserts(ast.parse(source)), source
    for source in (
        "import os, time\nstarted = time.perf_counter()\nif os.environ.get('ENUM_FORGE_PERF'):\n"
        "    assert time.perf_counter() - started < 30",
        "import os, time\ndef test():\n    started = time.perf_counter()\n    assert len('abc') == 3\n"
        "    if os.environ.get('ENUM_FORGE_PERF'):\n        assert time.perf_counter() - started < 30",
        "import time\nstarted = time.perf_counter()\nassert isinstance(started, float)",
        "assert 1 < 2",
    ):
        assert _ungated_timing_asserts(ast.parse(source)) == [], source
    flagged = _ungated_timing_asserts(ast.parse("import time\nstarted = time.perf_counter()\nassert started == started"))
    assert flagged == [3]  # conservative: any comparison of a clock reading needs the gate


ATTRIBUTION_PHRASES = ("co-authored" + "-by", "generated " + "with cl" + "aude", "anthro" + "pic")
"""Spelled in pieces so that this file does not match itself."""


def test_no_ai_attribution_in_sources():
    for path in PACKAGE_FILES + TEST_FILES + [os.path.join(ROOT, name) for name in ("README.md", "plugin.json", "pyproject.toml")]:
        with open(path, encoding="utf-8") as handle:
            lowered = handle.read().lower()
        for phrase in ATTRIBUTION_PHRASES:
            assert phrase not in lowered, f"{_rel(path)} mentions {phrase!r}"


def test_the_fake_api_is_the_one_under_test():
    import binaryninja

    assert getattr(binaryninja, "FAKE", False)
    assert os.path.abspath(binaryninja.__file__).startswith(os.path.join(ROOT, "tests", "fake_binaryninja"))
