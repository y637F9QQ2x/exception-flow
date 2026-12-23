"""plugin.py: settings, commands, the background task and the report flow."""

from __future__ import annotations

import copy
import csv
import io
import json

import binaryninja as bn
import pytest

import ef_views
from ef_vectors import FH4_KAT_CXX, FH4_KAT_SEH, IMAGE_BASE_X64, X86_KAT_SEH
from exception_flow import bn_adapter as adapter
from exception_flow import plugin

B = IMAGE_BASE_X64
RECOVER = "Exception Flow\\Recover Exception Handlers"
PREVIEW = "Exception Flow\\Recover Exception Handlers (Report Only)"
SHOW = "Exception Flow\\Show Last Report"
EXPORT = "Exception Flow\\Export Regions..."
REMOVE = "Exception Flow\\Remove Annotations..."
FUNCTION = "Exception Flow\\Show Handlers for This Function"
METADATA = "Exception Flow\\Show Exception Metadata for This Function"


@pytest.fixture
def commands(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    plugin._RUNNING.clear()
    plugin._PREVIEWS.clear()
    assert plugin.register() is True
    return {entry["name"]: entry for entry in bn.PluginCommand.registered}


def parse_command(label: str) -> str:
    return "Exception Flow\\Parse Here\\" + label


def test_registration_contents(commands):
    assert set(commands) == {RECOVER, PREVIEW, SHOW, EXPORT, REMOVE, FUNCTION, METADATA} | {
        parse_command(c[0]) for c in plugin._PARSE_COMMANDS
    }
    assert commands[FUNCTION]["kind"] == commands[METADATA]["kind"] == "function"
    assert {commands[parse_command(c[0])]["kind"] for c in plugin._PARSE_COMMANDS} == {"address"}
    assert all("cursor" in c[2] for c in plugin._PARSE_COMMANDS)  # every Parse Here command says where to put it
    assert bn.Settings.groups == {"exception_flow": "Exception Flow"}
    assert set(bn.Settings.schema) == {key for key, _ in plugin.SETTINGS}
    for key, properties in plugin.SETTINGS:
        assert bn.Settings.schema[key]["default"] == properties["default"]
    assert plugin.register() is False


def test_recover_command_end_to_end(commands):
    view = ef_views.pe_x64_fh4()
    assert commands[RECOVER]["is_valid"](view) is True
    task = commands[RECOVER]["action"](view)
    assert isinstance(task, plugin.RecoverTask) and task.finished and task.result is not None
    assert task.applied == {"comments": 9, "tags": 9, "functions": 4, "names": 4, "code refs": 6, "stale comments removed": 0}
    (report,) = bn.reports
    assert report["title"] == "Exception Flow report" and report["view"] is view  # the view's own report pane
    contents = report["contents"]
    assert "Found **4** protected region(s) in **2** function(s)." in contents
    assert "| Functions | 4 |" in contents and "### Applied" in contents
    assert "### kat\\_seh ([0x14000122c](binaryninja://?expr=0x14000122c))" in contents
    assert bn.log.find("info", "4 region(s) in 2 function(s); added 9 comment(s) and 9 tag(s), created 4 function(s); 0 problem(s)")
    assert adapter.METADATA_REGIONS in view.metadata_store
    assert plugin._RUNNING == set()


def test_report_only_changes_nothing(commands):
    view = ef_views.pe_x64_fh4()
    bn.Settings().set_bool(plugin.SETTING_SHOW_REPORT, False)  # the preview always shows its report
    task = commands[PREVIEW]["action"](view)
    assert task.result is not None and task.applied == {}
    assert view.comments == {} and view.metadata_store == {} and view.created_functions == [] and view.data_tags == []
    (report,) = bn.reports
    assert report["title"] == "Exception Flow report (preview, nothing applied)"
    assert "Found **4** protected region(s)" in report["contents"]
    assert bn.log.find("info", "(report only; nothing was changed)")


def test_settings_change_the_run(commands):
    settings = bn.Settings()
    for key in (plugin.SETTING_ADD_COMMENTS, plugin.SETTING_DEFINE_FUNCTIONS, plugin.SETTING_SHOW_REPORT,
                plugin.SETTING_ADD_TAGS, plugin.SETTING_LINK_HANDLERS):  # fmt: skip
        settings.set_bool(key, False)
    settings.set_bool(plugin.SETTING_INCLUDE_CLEANUPS, True)
    view = ef_views.elf_x64()
    task = commands[RECOVER]["action"](view)
    assert task.applied == {"comments": 0, "tags": 0, "functions": 0, "names": 0, "code refs": 0, "stale comments removed": 0}
    assert bn.reports == []
    assert [r.state for r in task.result.regions] == [1, 2, 3]  # cleanup call site included
    settings.set_integer(plugin.SETTING_MAX_IMAGE_MB, 1)
    big = ef_views.pe_x64_fh4()
    big._segments.append(bn.FakeSegment(B + 0x200000, 0x1000))  # the image now spans more than 1 MiB
    task = commands[RECOVER]["action"](big)
    assert task.result.errors[0] == ("x86_64 unwind data: the image is 2 MiB, above the 1 MiB limit "
                                     "(Settings > Exception Flow > Maximum Image Size)")  # fmt: skip
    settings.set_integer(plugin.SETTING_MAX_IMAGE_MB, -5)  # nonsense falls back to the default
    assert plugin._options(None).max_image_bytes == 256 * 1024 * 1024
    settings.set_bool(plugin.SETTING_ANALYSE_CODE, False)
    assert plugin._options(None).analyse_code is False


def test_settings_fall_back_when_unavailable(monkeypatch):
    class Broken:
        def get_bool(self, key, resource=None):
            raise RuntimeError

        def get_integer(self, key, resource=None):
            raise RuntimeError

    monkeypatch.setattr(bn, "Settings", Broken)
    options = plugin._options(None)
    assert options.define_functions and options.add_comments and not options.include_cleanups
    assert options.add_tags and options.link_handlers and options.analyse_code
    assert options.max_image_bytes == 256 * 1024 * 1024


def test_recover_without_ui_logs_the_text_report(commands):
    bn.set_ui_enabled(False)
    commands[RECOVER]["action"](ef_views.pe_x64_fh4())
    assert bn.reports == [] and bn.log.find("info", "Exception Flow report\n=====")


def test_recover_cancelled(commands):
    bn.BackgroundTaskThread.cancel_after_updates = 1
    view = ef_views.pe_x64_fh4()
    task = commands[RECOVER]["action"](view)
    assert task.result is None and view.metadata_store == {} and view.comments == {}
    assert bn.log.find("warn", "recovery cancelled; nothing was changed")


def test_cancel_while_applying_rolls_back(commands, monkeypatch):
    monkeypatch.setattr(adapter, "APPLY_PROGRESS_EVERY", 1)
    bn.BackgroundTaskThread.cancel_after_updates = 3  # collect reports twice, the first apply step cancels
    view = ef_views.pe_x64_fh4()
    task = commands[RECOVER]["action"](view)
    assert task.result is None and task.applied == {"cancelled": 1}
    assert view.comments == {} and view.metadata_store == {} and view.data_tags == []
    assert bn.log.find("warn", "cancelled while annotating; the changes were rolled back")


def test_limit_notes_are_logged_as_warnings(commands, monkeypatch):
    monkeypatch.setattr(adapter, "MAX_CODE_REFS", 1)
    view = ef_views.pe_x64_fh4()
    task = commands[RECOVER]["action"](view)
    assert task.applied["code refs"] == 1
    assert bn.log.find("warn", "Exception Flow: Only the first 1 code references were examined (limit).")
    assert not bn.log.find("info", "Only the first 1 code references")


def test_lsda_handler_limit_note_is_logged_as_a_warning(commands, monkeypatch):
    from exception_flow.core import recover

    regions_from_lsda = recover.regions_from_lsda
    monkeypatch.setattr(recover, "MAX_LSDA_HANDLERS", 1)
    monkeypatch.setattr(recover, "regions_from_lsda", lambda lsda, **kwargs: regions_from_lsda(lsda, max_handlers=1, **kwargs))
    task = commands[PREVIEW]["action"](ef_views.elf_x64())
    note = "Only the first 1 handlers of each LSDA were examined (limit)."
    assert note in task.result.notes and task.result.is_warning(note)
    assert bn.log.find("warn", f"Exception Flow: {note}") and not bn.log.find("info", note)


def test_second_run_is_refused_while_one_is_running(commands, monkeypatch):
    view = ef_views.pe_x64_fh4()
    plugin._RUNNING.add(plugin._view_key(view))
    assert commands[RECOVER]["is_valid"](view) is False and commands[PREVIEW]["is_valid"](view) is False
    assert commands[RECOVER]["action"](view) is None
    assert bn.log.find("warn", "a recovery is already running for this view")
    plugin._RUNNING.clear()

    def explode(*args, **kwargs):
        raise RuntimeError("cannot start")

    monkeypatch.setattr(plugin.RecoverTask, "start", explode)
    commands[RECOVER]["action"](view)  # the failure is logged and the view is not left marked as running
    assert plugin._RUNNING == set() and bn.log.find("error", "cannot start")


def test_recover_failure_is_logged(commands, monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(adapter, "collect", explode)
    task = commands[RECOVER]["action"](ef_views.pe_x64_fh4())
    assert task.finished and task.result is None
    assert bn.log.find("error", "recovery failed") and bn.log.find("error", "RuntimeError: boom")


def test_notes_are_logged(commands):
    commands[RECOVER]["action"](ef_views.pe_x86())
    assert bn.log.find("info", "x86 region(s) cover their whole function")


def test_show_last_report(commands):
    view = ef_views.pe_x64_fh4()
    assert commands[SHOW]["is_valid"](view) is False and commands[REMOVE]["is_valid"](view) is False
    commands[SHOW]["action"](view)
    assert bn.log.find("info", "no stored result; run 'Exception Flow\\Recover Exception Handlers' first")
    commands[RECOVER]["action"](view)
    bn.reports.clear()
    assert commands[SHOW]["is_valid"](view) is True and commands[EXPORT]["is_valid"](view) is True
    commands[SHOW]["action"](view)
    assert bn.reports[-1]["title"] == "Exception Flow report" and "### Applied" in bn.reports[-1]["contents"]
    view.store_metadata(adapter.METADATA_REGIONS, "garbage")
    commands[SHOW]["action"](view)
    commands[EXPORT]["action"](view)
    assert len(bn.log.find("error", "the stored result is unreadable")) == 2


def test_remove_annotations_asks_about_functions(commands):
    view = ef_views.pe_x64_fh4()
    view.set_comment_at(B + 0x123D, "user note")
    commands[RECOVER]["action"](view)
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.CancelButton)
    assert commands[REMOVE]["action"](view) is None and view.get_comment_at(B + 0x123D) != "user note"
    assert "created 4 function(s)" in bn.message_boxes[-1]["text"]
    assert bn.message_boxes[-1]["buttons"] == bn.MessageBoxButtonSet.YesNoCancelButtonSet
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.NoButton)
    removed = commands[REMOVE]["action"](view)
    assert removed["comments"] == 9 and removed["functions"] == 0 and view.comments == {B + 0x123D: "user note"}
    assert view.get_function_at(B + 0x184FE) is not None and bn.log.find("info", "kept the 4 created function(s)")
    assert all(not f.address_tags and not f.user_code_refs for f in view.functions)
    stored = adapter.load_recovery(view)
    assert "applied comments" not in stored.stats and stored.notes[-1].startswith("The annotations of this run were removed")
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.YesButton)
    removed = commands[REMOVE]["action"](view)
    assert removed["functions"] == 4 and removed["names"] == 4 and view.get_function_at(B + 0x184FE) is None
    assert view.get_symbol_at(B + 0x184FE) is None
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.NoButton)
    assert commands[REMOVE]["action"](view) is None  # nothing created any more: a plain yes/no question
    assert bn.message_boxes[-1]["buttons"] == bn.MessageBoxButtonSet.YesNoButtonSet


def test_remove_annotations_without_ui_keeps_functions(commands):
    view = ef_views.pe_x64_fh4()
    commands[RECOVER]["action"](view)
    bn.set_ui_enabled(False)
    removed = commands[REMOVE]["action"](view)
    assert removed["comments"] == 9 and removed["functions"] == 0 and bn.message_boxes == []


def test_remove_annotations_can_be_cancelled_while_it_runs(commands, monkeypatch):
    view = ef_views.pe_x64_fh4()
    commands[RECOVER]["action"](view)
    comments, stored = dict(view.comments), copy.deepcopy(view.metadata_store)
    monkeypatch.setattr(adapter, "APPLY_PROGRESS_EVERY", 1)
    bn.set_ui_enabled(False)
    bn.BackgroundTaskThread.cancel_after_updates = 1  # the first progress update cancels
    try:
        assert commands[REMOVE]["action"](view) == {"cancelled": 1}
    finally:
        bn.BackgroundTaskThread.cancel_after_updates = None
    task = bn.BackgroundTaskThread.started[-1]
    assert type(task).__name__ == "_RemoveTask" and task.progress_history[1:] == ["Exception Flow: removing comments..."]
    assert bn.log.find("warn", "removal cancelled; the changes were rolled back")
    assert view.comments == comments and view.metadata_store == stored and plugin._RUNNING == set()
    assert commands[REMOVE]["action"](view)["comments"] == 9  # a later removal runs to the end


def test_export_regions(commands, tmp_path):
    view = ef_views.pe_x64_fh4()
    commands[RECOVER]["action"](view)
    target = tmp_path / "out"
    bn.queue_answers("get_save_filename_input", str(target))
    path = commands[EXPORT]["action"](view)
    assert path == str(target) + ".json" and bn.save_prompts[-1]["default_name"] == "sample.exception-flow.json"
    exported = json.loads(open(path, encoding="utf-8").read())
    assert len(exported["regions"]) == 4 and exported["summary"]["problems"] == 0
    bn.queue_answers("get_save_filename_input", str(tmp_path / "out.csv").encode())
    path = commands[EXPORT]["action"](view)
    rows = list(csv.reader(io.StringIO(open(path, encoding="utf-8").read())))
    assert rows[0][0] == "function" and len(rows) == 1 + 6 and rows[1][1] == "kat_cxx"
    assert bn.log.find("info", f"exported 4 region(s) to {path}")
    bn.queue_answers("get_save_filename_input", None)
    assert commands[EXPORT]["action"](view) is None  # cancelled
    bn.queue_answers("get_save_filename_input", str(tmp_path / "missing" / "dir" / "x.json"))
    assert commands[EXPORT]["action"](view) is None and bn.log.find("error", "could not write")
    bn.set_ui_enabled(False)
    assert commands[EXPORT]["action"](view) is None and bn.log.find("error", "Export Regions needs the user interface")


def test_export_prompt_failures(commands, monkeypatch):
    view = ef_views.pe_x64_fh4()
    commands[RECOVER]["action"](view)

    def explode(*args):
        raise RuntimeError("no dialog")

    monkeypatch.setattr(bn, "get_save_filename_input", explode)
    view.file = None  # no file name: a generic default is offered
    assert commands[EXPORT]["action"](view) is None and bn.log.find("error", "could not ask for a file name: no dialog")


def test_function_command(commands):
    view = ef_views.pe_x64_fh4()
    function = view.get_function_at(B + FH4_KAT_SEH)
    assert commands[FUNCTION]["is_valid"](view, function) is False
    commands[FUNCTION]["action"](view, function)
    assert bn.reports == []
    commands[RECOVER]["action"](view)
    bn.reports.clear()
    commands[FUNCTION]["action"](view, function)
    (report,) = bn.reports
    assert report["title"] == "Exception Flow: kat_seh @ 0x14000122c"
    assert "**3** protected region(s) in kat_seh." in report["contents"]
    funclet = view.get_function_at(B + 0x184FE)  # the __finally funclet created by the run
    commands[FUNCTION]["action"](view, funclet)
    contents = bn.reports[-1]["contents"]
    assert "**0** protected region(s) in __finally@kat_seh; it handles **1** region(s) of other functions." in contents
    assert "## Handlers in this function" in contents
    loner = view.define_function(B + 0x5000, B + 0x5010, "loner")
    commands[FUNCTION]["action"](view, loner)
    assert "No recovered regions protect or are handled by this function." in bn.reports[-1]["contents"]


def test_function_metadata_command(commands):
    view = ef_views.pe_x64_fh4()
    function = view.get_function_at(B + FH4_KAT_CXX)
    assert commands[METADATA]["is_valid"](view, function) is True
    commands[METADATA]["action"](view, function)
    report = bn.reports[-1]
    assert report["title"] == "Exception metadata of kat_cxx @ 0x140001150"
    assert "FuncInfo4 at 0x140022074" in report["contents"] and "RUNTIME_FUNCTION at 0x140026030" in report["contents"]
    raw = bn.FakeBinaryView(bytes(16))
    assert commands[METADATA]["is_valid"](raw, None) is False
    small = ef_views.pe_x64_fh4()
    bn.Settings().set_integer(plugin.SETTING_MAX_IMAGE_MB, 1)
    small._segments.append(bn.FakeSegment(B + 0x200000, 0x1000))
    commands[METADATA]["action"](small, small.get_function_at(B + FH4_KAT_CXX))
    assert bn.log.find("error", "could not read the exception metadata of kat_cxx: the image is 2 MiB")


@pytest.mark.parametrize(
    "label,factory,addr,heading",
    [
        ("x64 UNWIND_INFO", ef_views.pe_x64_fh4, B + 0x22060, "UNWIND_INFO at 0x140022060"),
        ("x64/ARM64 C Scope Table", ef_views.pe_x64_fh4, B + 0x22024, "C scope table at 0x140022024"),
        ("MSVC FuncInfo4 (FH4)", ef_views.pe_x64_fh4, B + 0x22074, "FuncInfo4 at 0x140022074"),
        ("MSVC FuncInfo (FH3)", ef_views.pe_x64_fh3, B + 0x17310, "FuncInfo at 0x140017310"),
        ("x86 EH4 Scope Table", ef_views.pe_x86, 0x41B098, "EH4 scope table at 0x41b098"),
        ("DWARF LSDA", ef_views.elf_x64, ef_views.EXCEPT_TABLE, "LSDA at 0x402100"),
        ("ARM64 .xdata", ef_views.pe_arm64, ef_views.ARM64_XDATA_VA, f"ARM64 .xdata at {ef_views.ARM64_XDATA_VA:#x}"),
        ("ARM .ARM.exidx Entry", ef_views.elf_arm, ef_views.ARM_EXIDX, f".ARM.exidx entry at {ef_views.ARM_EXIDX:#x}"),
    ],
)
def test_parse_here_commands(commands, label, factory, addr, heading):
    view = factory()
    entry = commands[parse_command(label)]
    assert entry["is_valid"](view, addr) is True
    entry["action"](view, addr)
    (report,) = bn.reports
    assert report["title"] == heading and report["contents"].startswith(f"# {heading}\n\n```\n")


def test_parse_here_validity(commands):
    views = (ef_views.pe_x64_fh4(), ef_views.pe_x86(), ef_views.elf_x64(), ef_views.pe_arm64(), ef_views.elf_arm(),
             bn.FakeBinaryView(bytes(8)))  # fmt: skip
    expected = {
        "x64 UNWIND_INFO": (True, False, False, False, False),
        "ARM64 .xdata": (False, False, False, True, False),
        "x64/ARM64 C Scope Table": (True, False, False, True, False),
        "x86 EH3 Scope Table": (False, True, False, False, False),
        "x86 EH4 Scope Table": (False, True, False, False, False),
        "MSVC FuncInfo (FH3)": (True, True, False, True, False),
        "MSVC FuncInfo4 (FH4)": (True, False, False, True, False),
        "DWARF FDE": (False, False, True, False, True),
        "DWARF LSDA": (False, False, True, False, True),
        "ARM .ARM.exidx Entry": (False, False, False, False, True),
    }
    for label, flags in expected.items():
        valid = commands[parse_command(label)]["is_valid"]
        assert tuple(valid(view, 0) for view in views) == flags + (False,), label


def test_parse_here_reports_bad_data(commands):
    view = ef_views.elf_x64()
    commands[parse_command("DWARF LSDA")]["action"](view, ef_views.BAD_LSDA)
    assert bn.reports == [] and bn.message_boxes[0]["icon"] == bn.MessageBoxIcon.ErrorIcon
    assert bn.log.find("warn", "no valid DWARF LSDA at 0x402180: the call-site encoding cannot be omit (at 0x402180)")
    bn.set_ui_enabled(False)
    commands[parse_command("DWARF FDE")]["action"](view, ef_views.EH_FRAME)  # a CIE, not an FDE
    assert len(bn.message_boxes) == 1 and bn.log.find("warn", "no valid DWARF FDE at 0x402000")
    commands[parse_command("x86 EH3 Scope Table")]["action"](view, ef_views.TEXT)
    assert bn.log.find("info", "EH3 scope table at 0x401000\n0 try level(s)")


def test_parse_here_distinguishes_the_size_limit(commands):
    view = ef_views.pe_x64_fh4()
    bn.Settings().set_integer(plugin.SETTING_MAX_IMAGE_MB, 1)
    view._segments.append(bn.FakeSegment(B + 0x200000, 0x1000))
    commands[parse_command("x64 UNWIND_INFO")]["action"](view, B + 0x22060)
    assert bn.log.find("warn", "cannot decode the x64 UNWIND_INFO at 0x140022060: the image is 2 MiB, above the 1 MiB limit")
    assert not bn.log.find("warn", "no valid x64 UNWIND_INFO")


def test_reports_fall_back_to_the_global_pane():
    class Viewless(bn.FakeBinaryView):
        def show_markdown_report(self, title, contents, plaintext=""):
            raise RuntimeError("no pane")

    plugin._show(Viewless(b""), "T", "md", "text")
    plugin._show(object(), "U", "md", "text")
    assert [report["title"] for report in bn.reports] == ["T", "U"] and "view" not in bn.reports[0]


def test_commands_never_raise(commands):
    broken = object()

    def args_for(entry):
        return (broken, 0) if entry["kind"] in ("address", "function") else (broken,)

    for name, entry in commands.items():  # validity first: a Report Only run below keeps its (empty) result
        assert entry["is_valid"](*args_for(entry)) is False, name
    for name, entry in commands.items():
        entry["action"](*args_for(entry))  # errors are logged, never raised into Binary Ninja
        assert hasattr(entry["action"], "__wrapped__"), name
    assert bn.log.find("error", "failed")


def test_recover_task_progress_and_options():
    view = ef_views.pe_x64_fh4()
    task = plugin.RecoverTask(view, adapter.Options(add_comments=False), show_report=False)
    task.start()
    assert task.progress_history[1:3] == ["Exception Flow: reading the image...", "Exception Flow: unwind info 0/2"]
    assert task.applied["comments"] == 0
    assert json.loads(view.query_metadata(adapter.METADATA_SUMMARY))["stats"]["regions"] == 4


# ------------------------------------------- one view, many Python wrappers


class _CoreView(bn.FakeBinaryView):
    """Like binaryninja.BinaryView: every command call gets a new wrapper, equal and hashed by its core object."""

    core = 0

    def __hash__(self):
        return hash(self.core)

    def __eq__(self, other):
        return isinstance(other, _CoreView) and self.core == other.core


class _Session:
    def __init__(self, filename, session_id):
        self.filename = filename
        self.session_id = session_id


def _wrappers(view, core=0x7FF0_1234_5000, session_id=1, count=2):
    view.__class__ = _CoreView
    view.core = core
    view.file = _Session("sample.exe", session_id)
    return [view] + [copy.copy(view) for _ in range(count - 1)]


def test_a_second_recover_through_a_new_wrapper_is_refused(commands, monkeypatch):
    first, second = _wrappers(ef_views.pe_x64_fh4())
    assert first is not second and id(first) != id(second) and plugin._view_key(first) == plugin._view_key(second)
    collect = adapter.collect
    seen = {}

    def collect_while_another_command_arrives(bv, *args):
        # Binary Ninja calls the next command with a fresh wrapper of the same view while this task runs
        seen["valid"] = (commands[RECOVER]["is_valid"](second), commands[PREVIEW]["is_valid"](second))
        seen["second"] = commands[RECOVER]["action"](second)
        seen["preview"] = commands[PREVIEW]["action"](second)
        return collect(bv, *args)

    monkeypatch.setattr(adapter, "collect", collect_while_another_command_arrives)
    task = commands[RECOVER]["action"](first)
    assert task.result is not None and len(task.result.regions) == 4
    assert seen == {"valid": (False, False), "second": None, "preview": None}
    assert len(bn.log.find("warn", "a recovery is already running for this view")) == 2
    assert plugin._RUNNING == set() and commands[RECOVER]["is_valid"](second) is True  # free again afterwards
    assert sum(1 for line in second.comments.values() if "[exception-flow]" in line) == 9  # one run's annotations


def test_other_views_are_not_blocked_by_a_running_recover(commands):
    view, = _wrappers(ef_views.pe_x64_fh4(), count=1)
    other, = _wrappers(ef_views.pe_x64_fh4(), core=0x7FF0_9999_0000, count=1)
    reopened, = _wrappers(ef_views.pe_x64_fh4(), session_id=2, count=1)  # a freed address reused by a new file
    plugin._RUNNING.add(plugin._view_key(view))
    assert commands[RECOVER]["is_valid"](view) is False
    assert commands[RECOVER]["is_valid"](other) is True and commands[RECOVER]["is_valid"](reopened) is True
    assert plugin._view_key(view) != plugin._view_key(reopened)


def test_view_keys_tolerate_odd_objects():
    class Unhashable:
        __hash__ = None

    odd = Unhashable()
    assert plugin._view_key(odd) == ("object", id(odd), None)
    plain = ef_views.pe_x64_fh4()  # the fake has no session id: the key still separates two views
    assert plugin._view_key(plain) == ("view", hash(plain), None) != plugin._view_key(ef_views.pe_x64_fh4())
    assert plugin._fingerprint(object()) == (None, None, None, None)


# ------------------------------------------------- Report Only results


def test_report_only_result_is_kept_for_show_and_export(commands, tmp_path):
    view, again = _wrappers(ef_views.pe_x64_fh4())
    assert commands[SHOW]["is_valid"](view) is False and commands[EXPORT]["is_valid"](view) is False
    commands[PREVIEW]["action"](view)
    assert view.metadata_store == {} and view.comments == {}  # still nothing changed in the view
    assert commands[SHOW]["is_valid"](again) is True and commands[EXPORT]["is_valid"](again) is True
    assert commands[REMOVE]["is_valid"](again) is False  # nothing was applied, so nothing to remove
    bn.reports.clear()
    commands[SHOW]["action"](again)
    (report,) = bn.reports
    assert report["title"] == "Exception Flow report (preview, nothing applied)"
    assert "Found **4** protected region(s)" in report["contents"] and "### Applied" not in report["contents"]
    bn.queue_answers("get_save_filename_input", str(tmp_path / "preview.json"))
    path = commands[EXPORT]["action"](again)
    exported = json.loads(open(path, encoding="utf-8").read())
    assert len(exported["regions"]) == 4 and exported["summary"]["applied"] is False
    assert bn.log.find("info", f"exported 4 region(s) of the Report Only preview to {path}")
    commands[FUNCTION]["action"](again, again.get_function_at(B + FH4_KAT_SEH))
    assert "(From the Report Only preview: nothing was applied.)" in bn.reports[-1]["contents"]


def test_the_newest_result_wins(commands, tmp_path, monkeypatch):
    view, = _wrappers(ef_views.pe_x64_fh4(), count=1)
    commands[PREVIEW]["action"](view)
    commands[RECOVER]["action"](view)  # applying makes the stored result the newest: the preview is dropped
    assert plugin._preview(view) is None
    bn.reports.clear()
    commands[SHOW]["action"](view)
    assert bn.reports[-1]["title"] == "Exception Flow report" and "### Applied" in bn.reports[-1]["contents"]
    bn.queue_answers("get_save_filename_input", str(tmp_path / "applied.json"))
    exported = json.loads(open(commands[EXPORT]["action"](view), encoding="utf-8").read())
    assert exported["summary"]["applied"] is True
    monkeypatch.setattr(adapter, "collect", lambda bv, *args: adapter.Recovery(notes=["a newer preview"]))
    commands[PREVIEW]["action"](view)  # a later preview is newer than the stored run
    bn.reports.clear()
    commands[SHOW]["action"](view)
    assert bn.reports[-1]["title"] == "Exception Flow report (preview, nothing applied)"
    assert "a newer preview" in bn.reports[-1]["contents"]
    assert adapter.load_recovery(view).regions  # the stored, applied run is untouched


def test_kept_previews_are_bounded_and_checked(commands, monkeypatch):
    views = [_wrappers(ef_views.pe_x64_fh4(), core=0x1000 * (index + 1), count=1)[0] for index in range(plugin.MAX_PREVIEWS + 1)]
    for view in views:
        commands[PREVIEW]["action"](view)
    assert len(plugin._PREVIEWS) == plugin.MAX_PREVIEWS
    assert plugin._preview(views[0]) is None and plugin._preview(views[-1]) is not None  # the oldest went first
    commands[PREVIEW]["action"](views[1])  # previewing again moves a view to the end
    assert list(plugin._PREVIEWS)[-1] == plugin._view_key(views[1])
    impostor, = _wrappers(ef_views.pe_x64_fh4(), core=0x1000 * 2, count=1)  # same key, different view
    impostor._segments.append(bn.FakeSegment(B + 0x100000, 0x1000))
    assert plugin._preview(impostor) is None and plugin._view_key(impostor) not in plugin._PREVIEWS
    assert commands[SHOW]["is_valid"](impostor) is False


def test_parse_here_unwind_in_leaf_code_says_so(commands):
    view = ef_views.pe_x64_fh4()
    commands[parse_command("x64 UNWIND_INFO")]["action"](view, B + 0x1000)
    assert bn.reports == [] and bn.log.find(
        "warn", "no valid x64 UNWIND_INFO at 0x140001000: no .pdata entry covers the code at 0x140001000: it is a leaf function"
    )


# --------------------------------------------- background work for every heavy command


def test_decoding_and_removal_run_as_cancellable_tasks(commands):
    view = ef_views.pe_x64_fh4()
    parse = commands[parse_command("x64 UNWIND_INFO")]["action"](view, B + 0x22060)
    metadata = commands[METADATA]["action"](view, view.get_function_at(B + FH4_KAT_CXX))
    commands[RECOVER]["action"](view)
    bn.set_ui_enabled(False)
    assert commands[REMOVE]["action"](view)["comments"] == 9
    started = bn.BackgroundTaskThread.started
    assert [type(task).__name__ for task in started] == ["_ReportTask", "_ReportTask", "RecoverTask", "_RemoveTask"]
    assert all(task.can_cancel and task.finished for task in started)
    assert started[:2] == [parse, metadata] and parse.heading == "UNWIND_INFO at 0x140022060"
    assert metadata.heading == "Exception metadata of kat_cxx @ 0x140001150"
    assert bn.log.find("info", "removed comments at 9 address(es)")


def test_stored_result_commands_run_as_cancellable_tasks(commands, tmp_path, monkeypatch):
    """Show Last Report, Export Regions and Show Handlers load and render a stored result off the UI thread."""
    view = ef_views.pe_x64_fh4()
    commands[RECOVER]["action"](view)
    bn.reports.clear()
    first = len(bn.BackgroundTaskThread.started)
    commands[SHOW]["action"](view)
    bn.queue_answers("get_save_filename_input", str(tmp_path / "out.json"))
    path = commands[EXPORT]["action"](view)
    commands[FUNCTION]["action"](view, view.get_function_at(B + FH4_KAT_SEH))
    started = bn.BackgroundTaskThread.started[first:]
    assert [type(task).__name__ for task in started] == ["_ResultTask"] * 3
    assert all(task.can_cancel and task.finished for task in started) and started[1].value == path
    assert len(bn.reports) == 2 and len(json.loads(open(path, encoding="utf-8").read())["regions"]) == 4
    real_latest = plugin._latest

    def cancel_then_load(bv):  # Cancel pressed while the result loads: nothing is shown or written
        bn.BackgroundTaskThread.started[-1].cancelled = True
        return real_latest(bv)

    monkeypatch.setattr(plugin, "_latest", cancel_then_load)
    bn.reports.clear()
    commands[SHOW]["action"](view)
    commands[FUNCTION]["action"](view, view.get_function_at(B + FH4_KAT_SEH))
    bn.queue_answers("get_save_filename_input", str(tmp_path / "cancelled.json"))
    assert commands[EXPORT]["action"](view) is None and not (tmp_path / "cancelled.json").exists()
    assert bn.reports == []
    monkeypatch.setattr(plugin, "_latest", lambda bv: (_ for _ in ()).throw(RuntimeError("boom")))
    commands[SHOW]["action"](view)
    assert bn.log.find("error", "_show_last failed") and bn.log.find("error", "RuntimeError: boom")


def test_decoding_errors_are_reported_from_the_task(commands):
    view = ef_views.elf_x64()
    task = commands[parse_command("DWARF LSDA")]["action"](view, ef_views.BAD_LSDA)
    assert isinstance(task, plugin._ReportTask) and task.finished and task.heading is None and bn.reports == []
    assert bn.message_boxes[-1]["icon"] == bn.MessageBoxIcon.ErrorIcon
    assert bn.log.find("warn", "no valid DWARF LSDA at 0x402180: the call-site encoding cannot be omit (at 0x402180)")
    small = ef_views.pe_x64_fh4()
    bn.Settings().set_integer(plugin.SETTING_MAX_IMAGE_MB, 1)
    small._segments.append(bn.FakeSegment(B + 0x200000, 0x1000))
    task = commands[METADATA]["action"](small, small.get_function_at(B + FH4_KAT_CXX))
    assert task.finished and task.heading is None
    assert bn.log.find("error", "could not read the exception metadata of kat_cxx: the image is 2 MiB")


def test_cancelled_metadata_command_shows_nothing(commands):
    view = ef_views.pe_x86()
    bn.BackgroundTaskThread.cancel_after_updates = 1  # the first code-segment progress update cancels
    task = commands[METADATA]["action"](view, view.get_function_at(X86_KAT_SEH))
    assert task.cancelled and task.heading is None and bn.reports == []
    assert bn.log.find("warn", "decoding cancelled")
    bn.BackgroundTaskThread.cancel_after_updates = None
    commands[METADATA]["action"](view, view.get_function_at(X86_KAT_SEH))
    assert "eh4 table 0x41b098 used at 0x4011ff" in bn.reports[-1]["contents"]


def test_removal_waits_for_a_running_recovery(commands, monkeypatch):
    view = ef_views.pe_x64_fh4()
    commands[RECOVER]["action"](view)
    key = plugin._view_key(view)
    plugin._RUNNING.add(key)  # a recovery holds the view
    real_removal = adapter.remove_annotations

    def must_not_run(*args, **kwargs):
        raise AssertionError("annotations were removed during a recovery")

    monkeypatch.setattr(adapter, "remove_annotations", must_not_run)
    assert commands[REMOVE]["is_valid"](view) is False
    assert commands[REMOVE]["action"](view) is None and bn.message_boxes == []
    assert bn.log.find("warn", "a recovery or removal is running for this view; wait for it to finish")
    assert plugin._RUNNING == {key}  # the recovery keeps its slot
    plugin._RUNNING.clear()
    seen = {}

    def remove_while_checking(bv, **kwargs):
        seen["recover"], seen["remove"] = commands[RECOVER]["is_valid"](view), commands[REMOVE]["is_valid"](view)
        return real_removal(bv, **kwargs)

    monkeypatch.setattr(adapter, "remove_annotations", remove_while_checking)
    bn.set_ui_enabled(False)
    assert commands[REMOVE]["action"](view)["comments"] == 9
    assert seen == {"recover": False, "remove": False}  # neither runs while a removal holds the view
    assert plugin._RUNNING == set() and commands[RECOVER]["is_valid"](view) is True


def test_menu_checks_do_not_read_the_stored_regions(commands):
    view = ef_views.pe_x64_fh4()
    asked: list[str] = []

    class Recording(bn.FakeBinaryView):
        def query_metadata(self, key):
            asked.append(key)
            return super().query_metadata(key)

    view.__class__ = Recording
    assert plugin._has_stored(view) is False and plugin._has_result(view) is False
    commands[RECOVER]["action"](view)
    asked.clear()
    function = view.get_function_at(B + FH4_KAT_SEH)
    assert commands[SHOW]["is_valid"](view) and commands[EXPORT]["is_valid"](view) and commands[REMOVE]["is_valid"](view)
    assert commands[FUNCTION]["is_valid"](view, function)
    assert asked and adapter.METADATA_REGIONS not in asked
    legacy = ef_views.pe_x64_fh4()  # stored before the state and summary keys existed: the regions answer
    legacy.store_metadata(adapter.METADATA_REGIONS, "[]")
    assert plugin._has_stored(legacy) is True


def test_newer_stored_state_is_refused_with_a_clear_message(commands):
    view = ef_views.pe_x64_fh4()
    commands[RECOVER]["action"](view)
    view.store_metadata(adapter.METADATA_STATE, json.dumps({"version": 99}))
    commands[SHOW]["action"](view)
    assert bn.log.find("error", "the stored result is unreadable (stored by a newer version of Exception Flow; run Recover again)")


def test_export_default_name_splits_windows_paths(commands):
    view = ef_views.pe_x64_fh4()
    commands[RECOVER]["action"](view)
    for filename, default in (("C:\\work\\sample.exe", "sample.exception-flow.json"),
                              ("/srv/build/app.bin", "app.exception-flow.json"),
                              ("C:\\work\\", "regions.exception-flow.json")):  # fmt: skip
        view.file.filename = filename
        bn.queue_answers("get_save_filename_input", None)
        assert commands[EXPORT]["action"](view) is None  # the dialog was cancelled
        assert bn.save_prompts[-1]["default_name"] == default, filename


def test_parse_here_hands_its_progress_to_the_decoder(commands, monkeypatch):
    seen: list[adapter.Progress | None] = []
    describe_at = adapter.describe_at

    def recording(bv, addr, kind, options=None, progress=None):
        seen.append(progress)
        return describe_at(bv, addr, kind, options, progress)

    monkeypatch.setattr(adapter, "describe_at", recording)
    view = ef_views.pe_x64_fh4()
    command = commands[parse_command("MSVC FuncInfo4 (FH4)")]["action"]
    task = command(view, B + 0x22074)
    assert task.heading == f"FuncInfo4 at {B + 0x22074:#x}" and len(bn.reports) == 1
    assert isinstance(seen[0], adapter.Progress) and not seen[0].cancelled
    monkeypatch.setattr(bn.BackgroundTask, "cancelled", property(lambda self: True))  # Cancel pressed
    task = command(view, B + 0x22074)
    assert task.heading is None and len(bn.reports) == 1 and seen[1].cancelled  # the decoder saw the cancel
    assert bn.log.find("warn", "decoding cancelled")


def test_cancelled_metadata_of_a_hostile_unwind_table_shows_nothing(commands, monkeypatch):
    from ef_hostile import shared_page_unwind_info

    base = ef_views.MACHO_BASE
    info = shared_page_unwind_info(61, 4096, lsdas=40)
    memory = bytearray(0x10000) + info
    view = bn.FakeBinaryView(bytes(memory), start=base, segments=[bn.FakeSegment(base, len(memory))], view_type="Mach-O",
                             sections=[bn.FakeSection("__unwind_info", base + 0x10000, len(info))], arch=ef_views.X64,
                             image_base=base)  # fmt: skip
    function = view.define_function(base + 0x1000, base + 0x1100, "_listed_many_times")
    task = commands[METADATA]["action"](view, function)
    assert task.heading == f"Exception metadata of _listed_many_times @ {base + 0x1000:#x}"
    assert "more LSDA index rows for this function were not decoded (limit)" in bn.reports[-1]["contents"]
    shown = len(bn.reports)
    monkeypatch.setattr(bn.BackgroundTask, "cancelled", property(lambda self: True))
    task = commands[METADATA]["action"](view, function)
    assert task.heading is None and len(bn.reports) == shown
    assert bn.log.find("warn", "decoding cancelled")
