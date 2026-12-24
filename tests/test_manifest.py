"""plugin.json and the repository files must satisfy the Binary Ninja extension rules."""

from __future__ import annotations

import json
import os
import re

import pytest

from enum_forge import __version__

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REQUIRED = {
    "pluginmetadataversion": int,
    "name": str,
    "type": list,
    "api": list,
    "description": str,
    "longdescription": str,
    "license": dict,
    "platforms": list,
    "installinstructions": dict,
    "dependencies": dict,
    "version": str,
    "author": str,
    "minimumbinaryninjaversion": int,
}
VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
ALLOWED_TYPES = {"core", "ui", "architecture", "binaryview", "helper", "sync"}
FORBIDDEN_NAME_WORDS = ("binary ninja", "binaryninja", "binja", "plugin", "extension")
PLATFORMS = ["Darwin", "Linux", "Windows"]
INSTALL = "Install via the Extension Manager (Plugins > Manage Extensions)."


@pytest.fixture(scope="module")
def manifest() -> dict:
    with open(os.path.join(ROOT, "plugin.json"), encoding="utf-8") as handle:
        return json.load(handle)


def _read(name: str) -> str:
    with open(os.path.join(ROOT, name), encoding="utf-8", newline="") as handle:
        return handle.read()


def test_required_keys_and_types(manifest):
    for key, kind in REQUIRED.items():
        assert key in manifest, f"missing key {key}"
        value = manifest[key]
        assert isinstance(value, kind) and not isinstance(value, bool), f"{key} has type {type(value).__name__}"
    assert set(manifest) == set(REQUIRED), "unexpected keys in plugin.json"


def test_metadata_version_api_and_type(manifest):
    assert manifest["pluginmetadataversion"] == 2
    assert manifest["api"] == ["python3"]
    assert manifest["type"] == ["helper"] and set(manifest["type"]) <= ALLOWED_TYPES


def test_version(manifest):
    assert VERSION_RE.fullmatch(manifest["version"])
    assert manifest["version"] == "1.0.6" == __version__


def test_name(manifest):
    name = manifest["name"]
    assert name == "Enum Forge"
    assert 0 < len(name) <= 64 and name.strip() == name
    for word in FORBIDDEN_NAME_WORDS:
        assert word not in name.lower(), f"the name must not contain {word!r}"


def test_descriptions(manifest):
    description = manifest["description"]
    assert description == "Create an enum from the constants a variable is switched on or compared with"
    assert 0 < len(description) <= 80 and "\n" not in description
    long = manifest["longdescription"]
    for phrase in (
        "Forge Enum from Variable...",
        "Forge Enum for Variable...",
        "`PREFIX_0x10`",
        "`PREFIX_FLAG_4`",
        "one undo step",
        "preview",
        "never renaming",
    ):
        assert phrase in long, phrase
    # Shown by the Extension Manager instead of the README: Markdown with these sections,
    # and no relative links (they would not resolve there).
    assert len(long) >= 100 and "\n## Features\n" in long and "\n## Usage\n" in long
    for target in re.findall(r"\]\(([^)]+)\)", long):
        assert target.startswith("https://"), target
    from enum_forge import plugin

    assert len(plugin.COMMANDS) == 2  # both commands are described above


def test_platforms_and_install_instructions(manifest):
    assert manifest["platforms"] == PLATFORMS
    instructions = manifest["installinstructions"]
    assert sorted(instructions) == PLATFORMS
    assert all(isinstance(text, str) and text.strip() for text in instructions.values())
    assert all(text == INSTALL for text in instructions.values())


def test_author_dependencies_and_minimum_version(manifest):
    assert manifest["author"] == "Kazuma Matsumoto"
    assert manifest["dependencies"] == {}
    assert manifest["minimumbinaryninjaversion"] == 10601
    assert not os.path.exists(os.path.join(ROOT, "requirements.txt"))


def test_license_matches_the_license_file(manifest):
    assert set(manifest["license"]) == {"name", "text"}
    assert manifest["license"]["name"] == "MIT"
    on_disk = _read("LICENSE")
    assert "\r" not in on_disk, "LICENSE must use LF line endings"
    assert manifest["license"]["text"] == on_disk
    assert on_disk.startswith("MIT License\n\nCopyright (c) 2026 Kazuma Matsumoto\n\nPermission is hereby granted")
    assert on_disk.rstrip().endswith("OTHER DEALINGS IN THE\nSOFTWARE.")


def test_manifest_file_encoding():
    raw = _read("plugin.json")
    assert not raw.startswith("\ufeff") and raw.endswith("\n") and "\r" not in raw
    json.loads(raw)


def test_repository_layout():
    for name in (
        "plugin.json", "LICENSE", "README.md", "__init__.py", ".gitignore", ".gitattributes", "pyproject.toml",
        ".github/workflows/ci.yml", ".github/workflows/release.yml",
    ):
        assert os.path.isfile(os.path.join(ROOT, name)), name
    for name in ("__init__.py", "plugin.py", "bn_adapter.py", "ui_bridge.py", "core/__init__.py"):
        assert os.path.isfile(os.path.join(ROOT, "enum_forge", name)), name


def test_line_endings_are_normalized_by_git():
    assert _read(".gitattributes").split() == ["*", "text=auto", "eol=lf"]


def test_gitignore_entries():
    entries = set(_read(".gitignore").split())
    assert {"__pycache__/", "*.pyc", ".pytest_cache/", "*.bndb", "dist/", "*.egg-info/", ".coverage"} <= entries


def test_tool_configuration():
    text = _read("pyproject.toml")
    assert "[tool.pytest.ini_options]" in text
    assert 'testpaths = ["tests"]' in text
    assert 'addopts = "--import-mode=importlib -q"' in text
    assert 'include = ["enum_forge/core/*"]' in text and "fail_under = 90" in text and "branch = true" in text


def test_workflows():
    ci = _read(".github/workflows/ci.yml")
    assert "python -m coverage run -m pytest tests/" in ci and "python -m coverage report" in ci
    for version in ("3.10", "3.11", "3.12", "3.13"):
        assert f'"{version}"' in ci
    assert "os: [ubuntu-latest, windows-latest]" in ci
    assert 'python-version: ["3.10", "3.11", "3.12", "3.13"]' in ci
    # macOS runners are scarce: a cancelled macOS job fails the whole run, so no job may run there.
    assert "macos" not in ci.lower() and "include:" not in ci
    release = _read(".github/workflows/release.yml")
    assert "uses: Vector35/plugin_actions@v1" in release and "workflow_dispatch:" in release


def test_readme_documents_commands_settings_and_naming():
    readme = _read("README.md")
    from enum_forge import plugin

    for _, name, *_ in plugin.COMMANDS:
        assert name.split("\\", 1)[1] in readme, name
    for key, properties in plugin.SETTINGS:
        assert f"`{key}`" in readme and properties["title"] in readme, key
    for pattern in ("PREFIX_0x10", "PREFIX_NEG_0x1", "PREFIX_NONE", "PREFIX_FLAG_4", "PREFIX_MASK_0x30"):
        assert pattern in readme, pattern
    assert "3497" in readme and "ida_enums_helper" in readme
    assert "\n## Prior art\n" in readme
    prior_art = readme.split("\n## Prior art\n", 1)[1].split("\n## ", 1)[0]
    assert "ida_enums_helper" in prior_art and "3497" in prior_art and "(MIT)" in prior_art
    assert "auto-enum" in prior_art and "milankovo" in prior_art and "junron" in prior_art
    assert "No code from" in readme and "not affiliated with or endorsed by" in prior_art
    license_section = readme.split("\n## License\n", 1)[1]
    assert "Vector35/sample_plugin" in license_section and "Vector35/binaryninja-api" in license_section
    assert readme.endswith("\nMIT, see [LICENSE](LICENSE).\n")
    assert "`BN_API_PATH`" in readme and "`ENUM_FORGE_PERF`" in readme
    for target in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme):
        assert target.startswith("https://"), target


NOTICES = {
    ".github/PROVENANCE.md": "Copyright (c) <year> <copyright holders>",
    "tests/fake_binaryninja/PROVENANCE.md": "Copyright (c) 2015-2026 Vector 35 Inc",
}
"""Third-party material in the repository: where its notice is, and the copyright line it reproduces."""


def test_third_party_material_is_credited_with_its_notice():
    readme = _read("README.md")
    license_section = readme.split("\n## License\n", 1)[1]
    for name, copyright_line in NOTICES.items():
        text = _read(name)
        assert copyright_line in text and "Permission is hereby granted, free of charge" in text, name
        assert "not affiliated with or endorsed by Vector 35" in text, name
        assert f"`{name}`" in license_section, name
    assert "uses: Vector35/plugin_actions@v1" in _read(".github/workflows/release.yml")


PERSONAL_PATH = re.compile(r"[A-Za-z]:[\\/]+(?:Us" + r"ers|To" + r"ols)[\\/]|/ho" + r"me/\w|/Us" + r"ers/\w|App" + r"Data[\\/]")
"""Machine or home paths that no shipped file may contain (spelled in pieces so this file does not match)."""


def test_no_personal_paths_in_shipped_files():
    for directory, subdirectories, files in os.walk(ROOT):
        subdirectories[:] = [name for name in subdirectories if name not in ("__pycache__", ".pytest_cache", ".git")]
        for name in files:
            if name.endswith((".py", ".md", ".json", ".toml", ".yml")) or name in ("LICENSE", ".gitignore", ".gitattributes"):
                with open(os.path.join(directory, name), encoding="utf-8") as handle:
                    found = PERSONAL_PATH.search(handle.read())
                assert found is None, f"{os.path.relpath(os.path.join(directory, name), ROOT)}: {found.group(0) if found else ''}"


def test_no_author_byline_in_the_readme():
    readme = _read("README.md")
    assert "Kazuma " + "Matsumoto" not in readme  # the name belongs in LICENSE and plugin.json only
    lowered = readme.lower()
    for phrase in ("co-authored" + "-by", "generated " + "with", "anthro" + "pic", "clau" + "de"):
        assert phrase not in lowered, phrase
