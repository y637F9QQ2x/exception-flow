"""plugin.json must satisfy the Binary Ninja extension repository rules."""

from __future__ import annotations

import json
import os
import re

import pytest

from exception_flow import __version__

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
FORBIDDEN_NAME_WORDS = ("binary ninja", "binja", "plugin", "extension")
PLATFORMS = ["Darwin", "Linux", "Windows"]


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


def test_metadata_version_and_api(manifest):
    assert manifest["pluginmetadataversion"] == 2
    assert manifest["api"] == ["python3"]


def test_version(manifest):
    assert VERSION_RE.fullmatch(manifest["version"])
    assert manifest["version"] == "1.1.5" == __version__


def test_types(manifest):
    types = manifest["type"]
    assert types and set(types) <= ALLOWED_TYPES and len(types) == len(set(types))
    assert types == ["helper"]


def test_platforms_and_install_instructions(manifest):
    assert manifest["platforms"] == PLATFORMS
    assert sorted(manifest["installinstructions"]) == PLATFORMS
    assert all(isinstance(text, str) and text.strip() for text in manifest["installinstructions"].values())


def test_name(manifest):
    name = manifest["name"]
    assert name == "Exception Flow" and name.strip() == name
    for word in FORBIDDEN_NAME_WORDS:
        assert word not in name.lower(), f"name must not contain {word!r}"


def test_descriptions(manifest):
    description = manifest["description"]
    assert description == "Recover SEH, MSVC C++ EH and DWARF/LSDA exception handlers (x86, x64, ARM)"
    assert 0 < len(description) <= 80 and "\n" not in description
    long = manifest["longdescription"]  # what the Extension Manager shows
    assert long.strip() and "Plugins > Exception Flow > Recover Exception Handlers" in long
    for command in ("Report Only", "Show Handlers for This Function", "Show Exception Metadata for This Function",
                    "Parse Here", "Export Regions", "Remove Annotations"):  # fmt: skip
        assert command in long, command


def test_license_matches_license_file(manifest):
    assert set(manifest["license"]) == {"name", "text"} and manifest["license"]["name"] == "MIT"
    on_disk = _read("LICENSE").replace("\r\n", "\n")
    assert manifest["license"]["text"].replace("\r\n", "\n") == on_disk
    assert on_disk.startswith("MIT License\n\nCopyright (c) 2026 Kazuma Matsumoto\n\nPermission is hereby granted")
    assert on_disk.rstrip().endswith("OTHER DEALINGS IN THE\nSOFTWARE.")


def test_author_dependencies_and_minimum_version(manifest):
    assert manifest["author"] == "Kazuma Matsumoto"
    assert manifest["dependencies"] == {}
    assert manifest["minimumbinaryninjaversion"] == 10601
    assert not os.path.exists(os.path.join(ROOT, "requirements.txt"))


def test_manifest_file_encoding():
    raw = _read("plugin.json")
    assert not raw.startswith("\ufeff") and raw.endswith("\n")
    json.loads(raw)


def test_repository_layout():
    for name in ("plugin.json", "LICENSE", "README.md", "__init__.py", ".gitignore", "pyproject.toml"):
        assert os.path.isfile(os.path.join(ROOT, name)), name
    for name in ("__init__.py", "plugin.py", "bn_adapter.py", "core/__init__.py", "core/reader.py", "core/unwind_x64.py",
                 "core/seh_x86.py", "core/cxx_eh.py", "core/eh_frame.py", "core/models.py"):  # fmt: skip
        assert os.path.isfile(os.path.join(ROOT, "exception_flow", name)), name
    assert os.path.isfile(os.path.join(ROOT, "tests", "fake_binaryninja", "binaryninja", "__init__.py"))


def test_readme_mentions_only_real_commands():
    readme = _read("README.md")
    from exception_flow import plugin

    for label, _, _ in plugin._PARSE_COMMANDS:
        assert label in readme, label
    for name in (plugin.RECOVER, plugin.RECOVER_PREVIEW, "Show Last Report", "Export Regions...", "Remove Annotations...",
                 "Show Handlers for This Function", "Show Exception Metadata for This Function"):  # fmt: skip
        assert name in readme, name
    for key, properties in plugin.SETTINGS:
        assert f"`{key}`" in readme, key
        assert properties["title"] in readme, properties["title"]  # the title the Settings UI shows
    assert "## Quick start" in readme and "## Reading the report" in readme
    for target in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme):
        assert target.startswith("https://"), target


def test_readme_credits_prior_art():
    readme = _read("README.md")
    positions = [readme.index(heading) for heading in ("## Installation", "## Prior art", "## Development", "## License")]
    assert positions == sorted(positions)
    prior = " ".join(readme[readme.index("## Prior art") : readme.index("## Development")].split())  # unwrapped
    for credit in ("IDA Pro", "Ghidra", "llvm-readobj", "angr", "dumpbin", "Itanium C++ ABI", "LLVM Project"):
        assert credit in prior, credit
    for license_name in ("proprietary", "Apache-2.0", "Apache-2.0 with LLVM exceptions", "BSD-2-Clause"):
        assert license_name in prior, license_name
    assert "No code from these projects is used" in prior and "not affiliated with or endorsed by" in prior
    for claim in (" first ", " only tool", " best ", " better ", " faster "):  # credit, never comparison
        assert claim not in f" {prior.lower()} ", claim


def test_readme_license_section_and_fixture_provenance():
    readme = _read("README.md")
    section = readme[readme.index("## License") :]
    assert readme.rstrip().endswith("MIT, see [LICENSE](LICENSE).")
    assert "no third-party code or data" in section and "tests/PROVENANCE.md" in section
    provenance = _read(os.path.join("tests", "PROVENANCE.md"))
    for source in ("ef_vectors.py", "ef_synthetic.py", "ef_hostile.py", "ef_views.py", "fake_binaryninja/"):
        assert f"`{source}`" in provenance, source


def test_readme_has_no_attribution_or_byline():
    lowered = _read("README.md").lower()
    for phrase in ("clau" + "de", "anthro" + "pic", "generated " + "with", "chat" + "gpt"):
        assert phrase not in lowered, phrase
    for byline in ("by kazuma", "author:", "created by"):
        assert byline not in lowered, byline


def test_install_instructions_use_the_standard_sentence(manifest):
    assert set(manifest["installinstructions"].values()) == {"Install via the Extension Manager (Plugins > Manage Extensions)."}


def test_repository_tooling_files():
    assert _read(".gitattributes") == "* text=auto eol=lf\n"
    ci = _read(os.path.join(".github", "workflows", "ci.yml"))
    for needle in ("ubuntu-latest", "windows-latest", '"3.10"', '"3.11"', '"3.12"', '"3.13"'):
        assert needle in ci, needle
    assert "macos" not in ci  # macOS runners are scarce; a cancelled macOS job fails the whole run
    assert "Vector35/plugin_actions@v1" in _read(os.path.join(".github", "workflows", "release.yml"))
    assert "fail_under = 90" in _read("pyproject.toml")


def test_gitignore_entries():
    entries = set(_read(".gitignore").split())
    assert {"__pycache__/", "*.pyc", ".pytest_cache/", "*.bndb", "dist/", "*.egg-info/", ".coverage"} <= entries


def test_pytest_configuration():
    text = _read("pyproject.toml")
    assert "[tool.pytest.ini_options]" in text
    assert 'testpaths = ["tests"]' in text
    assert 'addopts = "--import-mode=importlib -q"' in text
