"""The entry point must work under whatever folder name Binary Ninja chooses."""

from __future__ import annotations

import importlib.util
import os
import sys
import uuid

import binaryninja as bn
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPECTED_COMMANDS = 17


def _load_root(name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "__init__.py"), submodule_search_locations=[ROOT])
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def package_name():
    name = "ext_" + uuid.uuid4().hex[:12]
    yield name
    for key in [key for key in sys.modules if key == name or key.startswith(name + ".")]:
        del sys.modules[key]


def test_registers_under_a_random_package_name(package_name):
    _load_root(package_name)
    names = bn.PluginCommand.names()
    assert len(names) == len(set(names)) == EXPECTED_COMMANDS
    assert "Exception Flow\\Recover Exception Handlers" in names
    assert "Exception Flow\\Parse Here\\MSVC FuncInfo4 (FH4)" in names
    assert {entry["kind"] for entry in bn.PluginCommand.registered} == {"global", "function", "address"}
    plugin = sys.modules[f"{package_name}.exception_flow.plugin"]
    assert plugin._REGISTERED is True
    assert bn.Settings.groups == {"exception_flow": "Exception Flow"}
    assert len(bn.Settings.schema) == len(plugin.SETTINGS) == 8
    assert not bn.log.find("warn")
    # The modules live under the random name: nothing was hardcoded.
    for module in ("bn_adapter", "core.unwind_x64", "core.seh_x86", "core.cxx_eh", "core.eh_frame", "core.models"):
        assert f"{package_name}.exception_flow.{module}" in sys.modules


def test_second_register_call_is_a_no_op(package_name):
    _load_root(package_name)
    plugin = sys.modules[f"{package_name}.exception_flow.plugin"]
    registered = list(bn.PluginCommand.registered)
    schema = dict(bn.Settings.schema)
    assert plugin.register() is False
    assert plugin.register() is False
    assert bn.PluginCommand.registered == registered and bn.Settings.schema == schema


def test_two_installs_register_independently(package_name):
    _load_root(package_name)
    other = package_name + "_b"
    try:
        _load_root(other)
        assert len(bn.PluginCommand.registered) == 2 * EXPECTED_COMMANDS
        assert bn.log.find("warn", "could not register setting")  # the second copy's settings already exist
    finally:
        for key in [key for key in sys.modules if key == other or key.startswith(other + ".")]:
            del sys.modules[key]


def test_missing_binaryninja_is_tolerated(package_name, monkeypatch):
    monkeypatch.setitem(sys.modules, "binaryninja", None)
    _load_root(package_name)  # the ImportError is swallowed by the entry point
    assert bn.PluginCommand.registered == []


def test_import_errors_inside_the_plugin_are_not_hidden(package_name, monkeypatch):
    # Inside Binary Ninja a broken plugin module must show up in the log, not silently drop the commands.
    monkeypatch.setitem(sys.modules, f"{package_name}.exception_flow.bn_adapter", None)
    with pytest.raises(ImportError, match="bn_adapter"):
        _load_root(package_name)
    assert bn.PluginCommand.registered == []


def test_entry_point_imported_as_a_plain_module_is_silent():
    # pytest (--import-mode=importlib) may import the repository's __init__.py as a top-level module
    # without a parent package, so the relative import cannot work there.
    spec = importlib.util.spec_from_file_location("__init__", os.path.join(ROOT, "__init__.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    assert not module.__package__
    spec.loader.exec_module(module)
    assert bn.PluginCommand.registered == []


def test_core_imports_without_binaryninja(package_name, monkeypatch):
    monkeypatch.setitem(sys.modules, "binaryninja", None)
    _load_root(package_name)
    core = importlib.import_module(f"{package_name}.exception_flow.core.eh_frame")
    assert core.parse_eh_frame(b"", 0) == []
