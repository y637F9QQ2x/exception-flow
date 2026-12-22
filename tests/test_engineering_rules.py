"""Static checks of the repository's engineering rules (no plugin code is executed)."""

from __future__ import annotations

import ast
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(ROOT, "exception_flow")


def _python_files(base: str) -> list[str]:
    found = []
    for directory, subdirectories, files in os.walk(base):
        subdirectories[:] = [name for name in subdirectories if name != "__pycache__"]
        found.extend(os.path.join(directory, name) for name in files if name.endswith(".py"))
    return sorted(found)


PACKAGE_FILES = [os.path.join(ROOT, "__init__.py")] + _python_files(PACKAGE)
CORE_FILES = _python_files(os.path.join(PACKAGE, "core"))
TEST_FILES = _python_files(os.path.join(ROOT, "tests"))
BN_FILES = {os.path.join(PACKAGE, "bn_adapter.py"), os.path.join(PACKAGE, "plugin.py")}


def _rel(path: str) -> str:
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def _tree(path: str) -> ast.Module:
    with open(path, encoding="utf-8") as handle:
        return ast.parse(handle.read(), filename=path)


def _imports(tree: ast.AST) -> list[tuple[int, str, list[str]]]:
    result = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            result.extend((0, alias.name, []) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            result.append((node.level, node.module or "", [alias.name for alias in node.names]))
    return result


def test_file_lists_are_complete():
    names = {_rel(path) for path in CORE_FILES}
    assert {f"exception_flow/core/{name}.py" for name in ("reader", "unwind_x64", "seh_x86", "cxx_eh", "eh_frame", "models")} <= names
    assert TEST_FILES


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_imports_only_the_standard_library(path):
    for level, module, _ in _imports(_tree(path)):
        if level:
            continue
        top = module.split(".")[0]
        assert top != "binaryninja", f"{_rel(path)} imports binaryninja"
        assert top in sys.stdlib_module_names, f"{_rel(path)} imports non-stdlib {module}"


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=_rel)
def test_package_imports_are_relative(path):
    for level, module, _ in _imports(_tree(path)):
        if level:
            continue
        top = module.split(".")[0]
        assert top != "exception_flow", f"{_rel(path)} uses an absolute import of the package"
        if top == "binaryninja":
            assert path in BN_FILES, f"{_rel(path)} must not import binaryninja"
        else:
            assert top in sys.stdlib_module_names, f"{_rel(path)} imports {module}"


def test_entry_point_matches_the_required_shape():
    tree = _tree(os.path.join(ROOT, "__init__.py"))
    (handler,) = [node for node in tree.body if isinstance(node, ast.Try)]
    first = handler.body[0]
    assert isinstance(first, ast.ImportFrom) and first.level == 1
    assert first.module == "exception_flow.plugin" and [(a.name, a.asname) for a in first.names] == [("register", "_r")]
    call = handler.body[1]
    assert isinstance(call, ast.Expr) and isinstance(call.value, ast.Call) and call.value.func.id == "_r"
    (except_handler,) = handler.handlers
    assert isinstance(except_handler.type, ast.Name) and except_handler.type.id == "ImportError"
    # Only a missing Binary Ninja (or a load without a parent package) is tolerated: everything else re-raises.
    assert except_handler.name == "_exc"
    (guard,) = except_handler.body
    assert isinstance(guard, ast.If) and len(guard.body) == 1
    assert isinstance(guard.body[0], ast.Raise) and guard.body[0].exc is None and not guard.orelse


DANGEROUS_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint", "input"}
DANGEROUS_MODULES = {"subprocess", "socket", "ssl", "urllib", "http", "ftplib", "smtplib", "telnetlib", "requests",
                     "pickle", "marshal", "shelve", "ctypes", "multiprocessing", "webbrowser", "asyncio"}  # fmt: skip
DANGEROUS_OS = {"system", "popen", "startfile", "fork", "forkpty", "remove", "unlink", "removedirs", "rmdir"}
DANGEROUS_OS_PREFIXES = ("spawn", "exec")


def _dangerous_os_name(name: str) -> bool:
    return name in DANGEROUS_OS or name.startswith(DANGEROUS_OS_PREFIXES)


def test_dangerous_os_names_cover_every_variant():
    for name in ("system", "remove", "unlink", "rmdir", "removedirs", "execve", "execvpe", "spawnlp", "spawnve", "forkpty"):
        assert _dangerous_os_name(name), name
    assert not _dangerous_os_name("path") and not _dangerous_os_name("environ")


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=_rel)
def test_no_dynamic_code_processes_or_network(path):
    tree = _tree(path)
    for level, module, names in _imports(tree):
        assert level or module.split(".")[0] not in DANGEROUS_MODULES, f"{_rel(path)} imports {module}"
        if not level and module == "os":
            forbidden = [name for name in names if _dangerous_os_name(name)]
            assert not forbidden, f"{_rel(path)} imports {forbidden} from os"
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                assert func.id not in DANGEROUS_CALLS, f"{_rel(path)}:{node.lineno} calls {func.id}"
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "os":
                assert not _dangerous_os_name(func.attr), f"{_rel(path)}:{node.lineno} calls os.{func.attr}"


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_has_no_mutable_module_state(path):
    """Module-level names in core are immutable (tuples, frozen mappings, compiled patterns, ...)."""
    for node in _tree(path).body:
        targets: list[ast.expr] = []
        value = None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        if value is None:
            continue
        names = [t.id for t in targets if isinstance(t, ast.Name)]
        if names == ["__all__"]:
            continue
        mutable = (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)
        assert not isinstance(value, mutable), f"{_rel(path)}:{node.lineno} binds a mutable {type(value).__name__}"
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            assert value.func.id not in {"list", "dict", "set", "bytearray"}, f"{_rel(path)}:{node.lineno}"
        assert not any(isinstance(n, ast.Global) for n in ast.walk(node)), f"{_rel(path)}:{node.lineno}"
    for node in ast.walk(_tree(path)):
        assert not isinstance(node, ast.Global), f"{_rel(path)}:{node.lineno} uses 'global'"


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_sources_parse_with_python_310_grammar(path):
    with open(path, encoding="utf-8") as handle:
        ast.parse(handle.read(), filename=path, feature_version=(3, 10))


NEWER_NAMES = {
    ("typing", "Self"),
    ("typing", "override"),
    ("typing", "Never"),
    ("typing", "LiteralString"),
    ("typing", "assert_never"),
    ("typing", "reveal_type"),
    ("typing", "TypeVarTuple"),
    ("typing", "Unpack"),
    ("datetime", "UTC"),
    ("itertools", "batched"),
    ("enum", "StrEnum"),
    ("contextlib", "chdir"),
    ("hashlib", "file_digest"),
}


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_no_apis_newer_than_python_310(path):
    tree = _tree(path)
    for level, module, names in _imports(tree):
        assert module.split(".")[0] != "tomllib", f"{_rel(path)} imports tomllib"
        for name in names:
            assert (module, name) not in NEWER_NAMES, f"{_rel(path)} imports {module}.{name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            assert (node.value.id, node.attr) not in NEWER_NAMES, f"{_rel(path)}:{node.lineno} uses {node.value.id}.{node.attr}"
        if isinstance(node, ast.Name):
            assert node.id not in {"ExceptionGroup", "BaseExceptionGroup"}, f"{_rel(path)}:{node.lineno}"
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            assert not getattr(node, "type_params", None), f"{_rel(path)}:{node.lineno} uses PEP 695 generics"
        assert type(node).__name__ not in {"TypeAlias", "TryStar"}, f"{_rel(path)}:{node.lineno}"


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_modules_with_code_use_postponed_annotations(path):
    tree = _tree(path)
    if not any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) for node in tree.body):
        return
    assert any(
        isinstance(node, ast.ImportFrom) and node.module == "__future__" and any(a.name == "annotations" for a in node.names)
        for node in tree.body
    ), f"{_rel(path)} lacks 'from __future__ import annotations'"


def test_the_fake_api_is_the_one_under_test():
    import binaryninja

    assert getattr(binaryninja, "FAKE", False)
    assert os.path.abspath(binaryninja.__file__).startswith(os.path.join(ROOT, "tests", "fake_binaryninja"))


FILE_IO_CALLS = {"open"}
FILE_IO_MODULES = {"pathlib", "shutil", "tempfile", "glob", "fileinput"}  # io is allowed for in-memory StringIO only


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_does_no_file_io(path):
    tree = _tree(path)
    for level, module, _ in _imports(tree):
        assert level or module.split(".")[0] not in FILE_IO_MODULES, f"{_rel(path)} imports {module}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in FILE_IO_CALLS, f"{_rel(path)}:{node.lineno} calls {node.func.id}"
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "os":
            assert node.attr not in {"open", "fdopen", "listdir", "scandir", "walk", "remove", "unlink"}, _rel(path)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "io":
            assert node.attr not in {"open", "open_code", "FileIO"}, f"{_rel(path)}:{node.lineno} uses io.{node.attr}"


# Names of vendor runtime sources and routines that must not be referenced as the origin of any code
# (the implementation follows public documentation only; see README "Prior art").  Split so that this
# file does not match itself.
VENDOR_SOURCE_MARKERS = tuple(
    "".join(parts)
    for parts in (("ehdata", "4_export"), ("ehdata", ".h"), ("chandler", "4.c"), ("getNET", "encoded"),
                  ("ReadUn", "signed"), ("ValidateLocal", "Cookies"), ("read_encoded_value", "_with_base"),
                  ("transcri", "ption"))
)  # fmt: skip


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_no_code_is_attributed_to_vendor_runtime_sources(path):
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    for marker in VENDOR_SOURCE_MARKERS:
        assert marker not in text, f"{_rel(path)} mentions {marker!r}"


def test_parsers_raise_only_parse_error_by_contract():
    """Core modules never raise IndexError/struct.error themselves and catch nothing broadly."""
    for path in CORE_FILES:
        for node in ast.walk(_tree(path)):
            if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and isinstance(node.exc.func, ast.Name):
                assert node.exc.func.id not in {"IndexError", "KeyError", "RecursionError", "MemoryError"}, _rel(path)
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"{_rel(path)}:{node.lineno} has a bare except"
                assert not (isinstance(node.type, ast.Name) and node.type.id in {"Exception", "BaseException"}), (
                    f"{_rel(path)}:{node.lineno} catches everything"
                )


_CLOCKS = {"monotonic", "process_time", "perf_counter", "time", "monotonic_ns", "process_time_ns", "perf_counter_ns"}


def _unguarded_clock_asserts(tree: ast.AST) -> list[int]:
    """Lines of asserts that read a clock outside an ``if`` on ``EXCEPTION_FLOW_PERF``."""
    found: list[int] = []

    def reads_clock(node: ast.AST) -> bool:
        return any(isinstance(sub, ast.Attribute) and sub.attr in _CLOCKS and isinstance(sub.value, ast.Name)
                   and sub.value.id == "time" for sub in ast.walk(node))  # fmt: skip

    def visit(node: ast.AST, guarded: bool) -> None:
        if isinstance(node, ast.Assert) and not guarded and reads_clock(node):
            found.append(node.lineno)
        if isinstance(node, ast.If) and "EXCEPTION_FLOW_PERF" in ast.dump(node.test):
            for child in node.body:
                visit(child, True)
            for child in node.orelse:
                visit(child, guarded)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, guarded)

    visit(tree, False)
    return found


def test_the_guard_check_finds_clock_asserts():
    bare = ast.parse("import time\nstarted = time.monotonic()\nassert time.monotonic() - started < 30\n")
    gated = ast.parse('import os, time\nif os.environ.get("EXCEPTION_FLOW_PERF"):\n    assert time.process_time() < 30\n')
    assert _unguarded_clock_asserts(bare) == [3] and _unguarded_clock_asserts(gated) == []


@pytest.mark.parametrize("path", TEST_FILES, ids=_rel)
def test_no_elapsed_time_assert_runs_by_default(path):
    # Shared CI runners under coverage are several times slower: timing checks are opt-in (EXCEPTION_FLOW_PERF).
    assert _unguarded_clock_asserts(_tree(path)) == [], _rel(path)
