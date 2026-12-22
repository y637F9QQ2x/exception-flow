"""Binary Ninja registration for Exception Flow: settings, commands and the background task."""

from __future__ import annotations

import collections
import functools
import json
import os
import threading
import traceback
from typing import Any, Callable

import binaryninja as bn

from . import bn_adapter as adapter
from .core.errors import ParseError
from .core.report import render_csv, render_json, render_markdown, render_structure, render_text

__all__ = ["RecoverTask", "SETTINGS", "register"]

TITLE = "Exception Flow"
MENU = "Exception Flow\\"
RECOVER = "Recover Exception Handlers"
RECOVER_PREVIEW = "Recover Exception Handlers (Report Only)"
PREVIEW_TITLE = "Exception Flow report (preview, nothing applied)"
SETTINGS_GROUP = "exception_flow"
SETTING_DEFINE_FUNCTIONS = "exception_flow.defineFunctions"
SETTING_ADD_COMMENTS = "exception_flow.addComments"
SETTING_ADD_TAGS = "exception_flow.addTags"
SETTING_LINK_HANDLERS = "exception_flow.linkHandlers"
SETTING_INCLUDE_CLEANUPS = "exception_flow.includeCleanups"
SETTING_ANALYSE_CODE = "exception_flow.analyseCode"
SETTING_SHOW_REPORT = "exception_flow.showReport"
SETTING_MAX_IMAGE_MB = "exception_flow.maxImageMegabytes"

_SCOPES = ["SettingsProjectScope"]

SETTINGS: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        SETTING_DEFINE_FUNCTIONS,
        {
            "title": "Create Funclet Functions",
            "type": "boolean",
            "default": True,
            "description": "Create (and name) functions at x64/ARM64 SEH filter and __finally funclets, MSVC C++ catch "
            "blocks and MSVC unwind funclets that Binary Ninja has not discovered.",
            "ignore": _SCOPES,
        },
    ),
    (
        SETTING_ADD_COMMENTS,
        {
            "title": "Annotate With Comments",
            "type": "boolean",
            "default": True,
            "description": "Add comments (prefixed with [exception-flow]) at protected ranges, handlers and filters. "
            "A new run replaces the comments of the previous one.",
            "ignore": _SCOPES,
        },
    ),
    (
        SETTING_ADD_TAGS,
        {
            "title": "Add Tags",
            "type": "boolean",
            "default": True,
            "description": "Tag protected ranges (EH Try), handlers (EH Handler) and SEH filters (EH Filter) so they "
            "can be browsed in the Tags sidebar.",
            "ignore": _SCOPES,
        },
    ),
    (
        SETTING_LINK_HANDLERS,
        {
            "title": "Make Handlers Reachable",
            "type": "boolean",
            "default": True,
            "description": "Handler code that nothing branches to (x64 __except blocks, x86 SEH blocks, DWARF landing "
            "pads) becomes a named function when it is not part of one, and each protected range gets a code "
            "reference to its handlers.",
            "ignore": _SCOPES,
        },
    ),
    (
        SETTING_INCLUDE_CLEANUPS,
        {
            "title": "Include Cleanups",
            "type": "boolean",
            "default": False,
            "description": "Also report cleanup code: DWARF call sites whose landing pad only runs destructors and "
            "MSVC C++ unwind actions (destructor and unwind funclets).",
            "ignore": _SCOPES,
        },
    ),
    (
        SETTING_ANALYSE_CODE,
        {
            "title": "Analyse Code for Ranges and Catch Blocks",
            "type": "boolean",
            "default": True,
            "description": "Follow x86 try-level and C++ state stores to find exact protected ranges, and follow the "
            "selector in DWARF landing pads to find each catch block.",
            "ignore": _SCOPES,
        },
    ),
    (
        SETTING_SHOW_REPORT,
        {
            "title": "Show Report After Recovery",
            "type": "boolean",
            "default": True,
            "description": "Open a Markdown report when recovery finishes (the result is always logged).",
            "ignore": _SCOPES,
        },
    ),
    (
        SETTING_MAX_IMAGE_MB,
        {
            "title": "Maximum Image Size (MiB)",
            "type": "number",
            "default": 256,
            "minValue": 1,
            "maxValue": 4096,
            "description": "PE images larger than this are not loaded, and neither are DWARF (.eh_frame, "
            ".eh_frame_hdr), Mach-O __unwind_info and ARM .ARM.exidx sections, both for recovery and for the Parse "
            "Here and per-function commands.",
            "ignore": _SCOPES,
        },
    ),
)

_PARSE_COMMANDS = (
    ("x64 UNWIND_INFO", "unwind",
     "Decode x64 unwind info: put the cursor on a .pdata entry, in a function's code, or on an UNWIND_INFO"),
    ("ARM64 .xdata", "arm64_xdata",
     "Decode ARM64 unwind data: put the cursor on an .xdata record (where a .pdata UnwindData points) or in a function's code"),
    ("x64/ARM64 C Scope Table", "c_scope",
     "Decode the __C_specific_handler scope table at the cursor (the handler data after the handler RVA)"),
    ("x86 EH3 Scope Table", "eh3", "Decode the _except_handler3 scope table at the cursor (the address the code pushes)"),
    ("x86 EH4 Scope Table", "eh4", "Decode the _except_handler4 scope table at the cursor (the address the code pushes)"),
    ("MSVC FuncInfo (FH3)", "funcinfo",
     "Decode the __CxxFrameHandler3 FuncInfo at the cursor (the structure itself, not the RVA pointing to it)"),
    ("MSVC FuncInfo4 (FH4)", "funcinfo4",
     "Decode the __CxxFrameHandler4 FuncInfo4 at the cursor (the structure itself, not the RVA pointing to it)"),
    ("DWARF FDE", "fde", "Decode the .eh_frame FDE whose length field is at the cursor"),
    ("DWARF LSDA", "lsda", "Decode the GCC LSDA at the cursor (in .gcc_except_table or __gcc_except_tab)"),
    ("ARM .ARM.exidx Entry", "exidx", "Decode the .ARM.exidx entry at the cursor with its .ARM.extab entry and LSDA"),
)  # fmt: skip

_REGISTERED = False
ViewKey = tuple[str, int, "int | None"]
_RUNNING: set[ViewKey] = set()
_RUNNING_LOCK = threading.Lock()
MAX_PREVIEWS = 4
_PREVIEWS: collections.OrderedDict[ViewKey, tuple[tuple[Any, ...], adapter.Recovery]] = collections.OrderedDict()
"""The last Report Only result of the most recently previewed views (kept in memory: a preview changes nothing)."""


# ------------------------------------------------------------------ helpers


def _view_key(bv: Any) -> ViewKey:
    """Identify the view behind ``bv``.

    Binary Ninja builds a new ``BinaryView`` wrapper for every command call, so
    ``id(bv)`` differs between two calls on the same view.  ``BinaryView``
    hashes (and compares) by the address of the core object its handle points
    to, which every wrapper of one view shares; the file's session id keeps a
    later view that reuses a freed address from matching an old entry.
    """
    try:
        session: int | None = int(bv.file.session_id)
    except Exception:
        session = None
    try:
        return ("view", hash(bv), session)
    except TypeError:
        return ("object", id(bv), session)


def _fingerprint(bv: Any) -> tuple[Any, ...]:
    """What a kept preview must still match: the view's type, extent and file."""
    parts: list[Any] = []
    for read in (lambda: bv.view_type, lambda: bv.start, lambda: bv.length, lambda: bv.file.filename):
        try:
            parts.append(str(read()))
        except Exception:
            parts.append(None)
    return tuple(parts)


def _remember_preview(bv: Any, key: ViewKey, result: adapter.Recovery) -> None:
    fingerprint = _fingerprint(bv)
    with _RUNNING_LOCK:
        _PREVIEWS.pop(key, None)
        _PREVIEWS[key] = (fingerprint, result)
        while len(_PREVIEWS) > MAX_PREVIEWS:
            _PREVIEWS.popitem(last=False)


def _forget_preview(key: ViewKey) -> None:
    with _RUNNING_LOCK:
        _PREVIEWS.pop(key, None)


def _preview(bv: Any) -> adapter.Recovery | None:
    key = _view_key(bv)
    with _RUNNING_LOCK:
        kept = _PREVIEWS.get(key)
    if kept is None:
        return None
    if kept[0] != _fingerprint(bv):  # another view now has this key: the preview is not its
        _forget_preview(key)
        return None
    return kept[1]


def _log_error(message: str) -> None:
    bn.log_error(f"{TITLE}: {message}")


def _guarded(func: Callable[..., Any]) -> Callable[..., Any]:
    """Command actions never let an exception escape into Binary Ninja."""

    @functools.wraps(func)
    def wrapper(*args: Any) -> Any:
        try:
            return func(*args)
        except Exception:
            _log_error(f"{func.__name__} failed:\n{traceback.format_exc()}")
            return None

    return wrapper


def _guarded_valid(func: Callable[..., bool]) -> Callable[..., bool]:
    @functools.wraps(func)
    def wrapper(*args: Any) -> bool:
        try:
            return bool(func(*args))
        except Exception:
            return False

    return wrapper


def _ui_enabled() -> bool:
    try:
        return bool(bn.core_ui_enabled())
    except Exception:
        return False


def _setting_bool(key: str, default: bool, bv: Any = None) -> bool:
    try:
        return bool(bn.Settings().get_bool(key, bv))
    except Exception:
        return default


def _setting_int(key: str, default: int, bv: Any = None) -> int:
    try:
        value = int(bn.Settings().get_integer(key, bv))
    except Exception:
        return default
    return value if value > 0 else default


def _options(bv: Any) -> adapter.Options:
    return adapter.Options(
        define_functions=_setting_bool(SETTING_DEFINE_FUNCTIONS, True, bv),
        add_comments=_setting_bool(SETTING_ADD_COMMENTS, True, bv),
        add_tags=_setting_bool(SETTING_ADD_TAGS, True, bv),
        link_handlers=_setting_bool(SETTING_LINK_HANDLERS, True, bv),
        include_cleanups=_setting_bool(SETTING_INCLUDE_CLEANUPS, False, bv),
        analyse_code=_setting_bool(SETTING_ANALYSE_CODE, True, bv),
        max_image_bytes=min(_setting_int(SETTING_MAX_IMAGE_MB, 256, bv), 4096) * 1024 * 1024,
    )


def _show(bv: Any, title: str, markdown: str, plaintext: str) -> None:
    if not _ui_enabled():
        bn.log_info(plaintext)
        return
    shower = getattr(bv, "show_markdown_report", None)
    if callable(shower):
        try:
            shower(title, markdown, plaintext)
            return
        except Exception:
            pass
    bn.show_markdown_report(title, markdown, plaintext)


def _names(bv: Any) -> Callable[[int], str | None]:
    cache: dict[int, str | None] = {}

    def name_of(addr: int) -> str | None:
        if addr not in cache:
            cache[addr] = adapter.function_name(bv, addr)
        return cache[addr]

    return name_of


def _show_result(bv: Any, result: adapter.Recovery, title: str, summary: str | None = None) -> None:
    name_of = _names(bv)
    common: dict[str, Any] = {
        "title": title, "stats": result.stats, "errors": result.errors, "notes": result.notes, "name_of": name_of,
        "problem_count": result.problem_count, "summary": summary,
    }  # fmt: skip
    _show(bv, title, render_markdown(result.regions, **common), render_text(result.regions, **common))


def _functions_in(result: adapter.Recovery) -> int:
    return len({region.function_addr for region in result.regions if region.function_addr is not None})


# ------------------------------------------------------------------ the task


class RecoverTask(bn.BackgroundTaskThread):
    """Collects, applies (unless ``apply`` is false) and reports in the background (cancellable)."""

    def __init__(self, bv: Any, options: adapter.Options, show_report: bool, apply: bool = True) -> None:
        bn.BackgroundTaskThread.__init__(self, f"{TITLE}: recovering exception handlers...", True)
        self.bv = bv
        self.options = options
        self.show_report = show_report
        self.apply = apply
        self.result: adapter.Recovery | None = None
        self.applied: dict[str, int] = {}
        self.key = _view_key(bv)

    def _set_progress(self, text: str) -> None:
        self.progress = text

    def run(self) -> None:
        try:
            progress = adapter.Progress(self._set_progress, lambda: bool(self.cancelled))
            result = adapter.collect(self.bv, self.options, progress)
            if result.cancelled:
                bn.log_warn(f"{TITLE}: recovery cancelled; nothing was changed")
                return
            if self.apply:
                self.applied = adapter.apply_recovery(self.bv, result, self.options, progress)
                if self.applied.get("cancelled"):
                    bn.log_warn(f"{TITLE}: recovery cancelled while annotating; the changes were rolled back")
                    return
            self.result = result
            if self.apply:
                _forget_preview(self.key)  # the stored result is now the latest one
            else:
                _remember_preview(self.bv, self.key, result)  # for Show Last Report and Export Regions
            found = f"{len(result.regions)} region(s) in {_functions_in(result)} function(s)"
            if self.apply:
                applied = self.applied
                bn.log_info(
                    f"{TITLE}: {found}; added {applied['comments']} comment(s) and {applied['tags']} tag(s), "
                    f"created {applied['functions']} function(s); {result.problem_count} problem(s)"
                )
            else:
                bn.log_info(f"{TITLE}: {found}, {result.problem_count} problem(s) (report only; nothing was changed)")
            for note in result.notes:  # a limit that cut the work or dropped data is a warning
                (bn.log_warn if result.is_warning(note) else bn.log_info)(f"{TITLE}: {note}")
            if self.show_report:
                title = f"{TITLE} report" if self.apply else PREVIEW_TITLE
                _show_result(self.bv, result, title)
        except Exception:  # the thread wrapper calls finish() afterwards
            _log_error(f"recovery failed:\n{traceback.format_exc()}")
        finally:
            with _RUNNING_LOCK:
                _RUNNING.discard(self.key)


class _ReportTask(bn.BackgroundTaskThread):
    """Decodes structures in the background (cancellable) and shows them as a report.

    ``work(progress)`` returns ``(heading, lines)``; a :class:`ParseError` is
    handed to ``failed``, which reports it as the command always has.
    """

    def __init__(
        self,
        bv: Any,
        text: str,
        work: Callable[[adapter.Progress], tuple[str, list[str]]],
        failed: Callable[[ParseError], None],
    ) -> None:
        bn.BackgroundTaskThread.__init__(self, f"{TITLE}: {text}", True)
        self.bv = bv
        self.work = work
        self.failed = failed
        self.heading: str | None = None

    def _set_progress(self, text: str) -> None:
        self.progress = text

    def run(self) -> None:
        try:
            progress = adapter.Progress(self._set_progress, lambda: bool(self.cancelled))
            try:
                heading, lines = self.work(progress)
            except ParseError as exc:
                self.failed(exc)
                return
            if self.cancelled:
                bn.log_warn(f"{TITLE}: decoding cancelled")
                return
            _show(self.bv, heading, render_structure(heading, lines), "\n".join([heading] + lines))
            self.heading = heading
        except Exception:  # the thread wrapper calls finish() afterwards
            _log_error(f"decoding failed:\n{traceback.format_exc()}")


class _ResultTask(bn.BackgroundTaskThread):
    """Loads, renders and shows or writes a result off the UI thread (a stored result can hold 200k regions).

    ``work(task)`` does the job and may poll ``task.cancelled`` between its
    steps; what it returns is kept in ``value``.
    """

    def __init__(self, text: str, name: str, work: Callable[[_ResultTask], Any]) -> None:
        bn.BackgroundTaskThread.__init__(self, f"{TITLE}: {text}", True)
        self.name = name
        self.work = work
        self.value: Any = None

    def run(self) -> None:
        try:
            self.value = self.work(self)
        except Exception:  # the thread wrapper calls finish() afterwards
            _log_error(f"{self.name} failed:\n{traceback.format_exc()}")


def _in_background(text: str, name: str, work: Callable[[_ResultTask], Any]) -> Any:
    """Run ``work`` in a :class:`_ResultTask`; its value when it has already finished, else ``None``."""
    task = _ResultTask(text, name, work)
    task.start()
    return task.value


class _RemoveTask(bn.BackgroundTaskThread):
    """Removes the annotations in the background, holding the view's slot so no Recover runs meanwhile."""

    def __init__(self, bv: Any, key: ViewKey, delete_functions: bool, created: int) -> None:
        bn.BackgroundTaskThread.__init__(self, f"{TITLE}: removing annotations...", True)
        self.bv = bv
        self.key = key
        self.delete_functions = delete_functions
        self.created = created
        self.removed: dict[str, int] | None = None

    def _set_progress(self, text: str) -> None:
        self.progress = text

    def run(self) -> None:
        try:
            if self.cancelled:  # cancelled before it started
                bn.log_warn(f"{TITLE}: removal cancelled; nothing was changed")
                return
            progress = adapter.Progress(self._set_progress, lambda: bool(self.cancelled))
            removed = adapter.remove_annotations(self.bv, delete_functions=self.delete_functions, progress=progress)
            self.removed = removed
            if removed.get("cancelled"):  # the removal is one undo step, rolled back as a whole
                bn.log_warn(f"{TITLE}: removal cancelled; the changes were rolled back")
                return
            kept = "" if self.delete_functions or not self.created else f"; kept the {self.created} created function(s)"
            bn.log_info(
                f"{TITLE}: removed comments at {removed['comments']} address(es), {removed['tags']} tag(s), "
                f"{removed['code refs']} code reference(s) and {removed['functions']} function(s){kept}"
            )
        except Exception:  # the thread wrapper calls finish() afterwards
            _log_error(f"removing the annotations failed:\n{traceback.format_exc()}")
        finally:
            with _RUNNING_LOCK:
                _RUNNING.discard(self.key)


# --------------------------------------------------------------- the commands


def _start(bv: Any, apply: bool) -> RecoverTask | None:
    key = _view_key(bv)
    with _RUNNING_LOCK:
        if key in _RUNNING:
            bn.log_warn(f"{TITLE}: a recovery is already running for this view; wait for it to finish")
            return None
        _RUNNING.add(key)
    try:
        task = RecoverTask(bv, _options(bv), _setting_bool(SETTING_SHOW_REPORT, True, bv) or not apply, apply)
        task.start()
    except BaseException:
        with _RUNNING_LOCK:
            _RUNNING.discard(key)
        raise
    return task


def _recover(bv: Any) -> RecoverTask | None:
    return _start(bv, True)


def _recover_preview(bv: Any) -> RecoverTask | None:
    return _start(bv, False)


def _can_recover(bv: Any) -> bool:
    key = _view_key(bv)
    with _RUNNING_LOCK:
        running = key in _RUNNING
    return not running and adapter.supported(bv)


def _can_remove(bv: Any) -> bool:
    key = _view_key(bv)
    with _RUNNING_LOCK:
        running = key in _RUNNING
    return not running and _has_stored(bv)


def _stored(bv: Any) -> adapter.Recovery | None:
    try:
        result = adapter.load_recovery(bv)
    except ParseError as exc:
        _log_error(f"the stored result is unreadable ({exc}); run '{MENU}{RECOVER}' again")
        return None
    if result is None:
        bn.log_info(f"{TITLE}: no stored result; run '{MENU}{RECOVER}' first")
    return result


def _latest(bv: Any) -> tuple[adapter.Recovery | None, bool]:
    """The newest result for ``bv`` and whether it is a Report Only preview (not applied, not stored)."""
    preview = _preview(bv)
    if preview is not None:
        return preview, True
    return _stored(bv), False


def _show_last(bv: Any) -> None:
    def work(task: _ResultTask) -> None:
        result, preview = _latest(bv)
        if result is not None and not task.cancelled:
            _show_result(bv, result, PREVIEW_TITLE if preview else f"{TITLE} report")

    _in_background("rendering the last report...", "_show_last", work)


def _ask_export_path(bv: Any) -> str | None:
    try:  # the last path segment, also for a Windows path on Linux or macOS
        filename = str(bv.file.filename).replace("\\", "/").rsplit("/", 1)[-1] or "regions"
    except Exception:
        filename = "regions"
    default = os.path.splitext(filename)[0] + ".exception-flow.json"
    try:
        answer = bn.get_save_filename_input("Export Exception Flow regions", "JSON (*.json);;CSV (*.csv)", default)
    except Exception as exc:
        _log_error(f"could not ask for a file name: {exc}")
        return None
    if isinstance(answer, bytes):
        answer = answer.decode("utf-8", "replace")
    if not isinstance(answer, str) or not answer.strip():
        return None
    path = answer.strip()
    if not os.path.splitext(path)[1]:
        path += ".json"
    return path


def _export(bv: Any) -> str | None:
    """Export Regions, in the background; the path written when the task has already finished."""
    value = _in_background("exporting the regions...", "_export", lambda task: _export_now(bv, task))
    return value if isinstance(value, str) else None


def _export_now(bv: Any, task: _ResultTask) -> str | None:
    result, preview = _latest(bv)
    if result is None:
        return None
    if not _ui_enabled():
        _log_error("Export Regions needs the user interface; from a script use bn_adapter.load_recovery and core.report")
        return None
    path = _ask_export_path(bv)
    if path is None or task.cancelled:
        return None
    if path.lower().endswith(".csv"):
        text = render_csv(result.regions, _names(bv))
    else:
        summary = {"stats": result.stats, "notes": result.notes, "errors": result.errors, "problems": result.problem_count,
                   "applied": not preview}  # fmt: skip
        text = render_json(result.regions, summary)
    if task.cancelled:
        return None
    try:
        with open(path, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
    except OSError as exc:
        _log_error(f"could not write {path}: {exc}")
        return None
    what = " of the Report Only preview" if preview else ""
    bn.log_info(f"{TITLE}: exported {len(result.regions)} region(s){what} to {path}")
    return path


def _ask_removal(bv: Any, created: int) -> bool | None:
    """Whether to delete the created functions too; ``None`` when the user changes nothing."""
    if not _ui_enabled():
        return False
    if created:
        answer = bn.show_message_box(
            TITLE,
            "Remove the comments, tags and code references that Exception Flow added?\n\n"
            f"Exception Flow also created {created} function(s). Delete those as well?\n\n"
            "Yes: remove everything.  No: keep the functions.  Cancel: change nothing.",
            bn.MessageBoxButtonSet.YesNoCancelButtonSet,
            bn.MessageBoxIcon.QuestionIcon,
        )
        if answer == bn.MessageBoxButtonResult.CancelButton:
            return None
        return answer == bn.MessageBoxButtonResult.YesButton
    answer = bn.show_message_box(
        TITLE,
        "Remove the comments, tags and code references that Exception Flow added?",
        bn.MessageBoxButtonSet.YesNoButtonSet,
        bn.MessageBoxIcon.QuestionIcon,
    )
    return False if answer == bn.MessageBoxButtonResult.YesButton else None


def _remove_annotations(bv: Any) -> dict[str, int] | None:
    """Ask (here, on the UI thread), then remove in the background while holding the view's slot.

    Returns the counts when the removal has already finished (the task can
    run synchronously), otherwise ``None``.
    """
    key = _view_key(bv)
    with _RUNNING_LOCK:
        if key in _RUNNING:
            bn.log_warn(f"{TITLE}: a recovery or removal is running for this view; wait for it to finish")
            return None
        _RUNNING.add(key)
    try:
        created = adapter.created_function_count(bv)
        delete_functions = _ask_removal(bv, created)
        if delete_functions is None:
            with _RUNNING_LOCK:
                _RUNNING.discard(key)
            return None
        task = _RemoveTask(bv, key, delete_functions, created)
        task.start()  # the task releases the slot when it ends
    except BaseException:
        with _RUNNING_LOCK:
            _RUNNING.discard(key)
        raise
    return task.removed


def _function_handlers(bv: Any, function: Any) -> None:
    _in_background("finding the handlers of this function...", "_function_handlers",
                   lambda task: _function_handlers_now(bv, function, task))  # fmt: skip


def _function_handlers_now(bv: Any, function: Any, task: _ResultTask) -> None:
    result, preview = _latest(bv)
    if result is None or task.cancelled:
        return
    protecting = adapter.regions_for_function(result.regions, function)
    handled = adapter.regions_handled_by(result.regions, function)
    name = getattr(function, "name", "") or f"sub_{int(function.start):x}"
    title = f"{TITLE}: {name} @ {int(function.start):#x}"
    if not protecting and not handled:
        summary = "No recovered regions protect or are handled by this function."
    else:
        summary = f"**{len(protecting)}** protected region(s) in {name}"
        summary += f"; it handles **{len(handled)}** region(s) of other functions." if handled else "."
    if preview:
        summary += " (From the Report Only preview: nothing was applied.)"
    name_of = _names(bv)
    markdown = render_markdown(protecting, title=title, summary=summary, name_of=name_of, handled=handled)
    text = render_text(protecting + handled, title=title, summary=summary.replace("**", ""), name_of=name_of)
    if not task.cancelled:
        _show(bv, title, markdown, text)


def _function_metadata(bv: Any, function: Any) -> _ReportTask:
    name = getattr(function, "name", "") or f"sub_{int(function.start):x}"
    start = int(function.start)
    options = _options(bv)

    def work(progress: adapter.Progress) -> tuple[str, list[str]]:
        title, lines = adapter.describe_function(bv, function, options, progress)
        return f"{title} of {name} @ {start:#x}", lines

    def failed(exc: ParseError) -> None:
        _log_error(f"could not read the exception metadata of {name}: {exc}")

    task = _ReportTask(bv, f"decoding the exception metadata of {name}...", work, failed)
    task.start()
    return task


def _has_stored(bv: Any) -> bool:
    """Whether a result is stored; the small keys are asked first (menus ask this on every build)."""
    for key in (adapter.METADATA_STATE, adapter.METADATA_SUMMARY, adapter.METADATA_REGIONS):
        try:
            bv.query_metadata(key)
        except KeyError:
            continue
        return True
    return False


def _has_result(bv: Any) -> bool:
    return _preview(bv) is not None or _has_stored(bv)


def _parse_action(kind: str, label: str) -> Callable[[Any, int], _ReportTask]:
    def action(bv: Any, addr: int) -> _ReportTask:
        options = _options(bv)

        def work(progress: adapter.Progress) -> tuple[str, list[str]]:
            title, lines = adapter.describe_at(bv, addr, kind, options, progress)
            return f"{title} at {addr:#x}", lines

        def failed(exc: ParseError) -> None:
            if isinstance(exc, adapter.ImageTooLarge):
                message = f"cannot decode the {label} at {addr:#x}: {exc}"
            else:
                message = f"no valid {label} at {addr:#x}: {exc}"
            bn.log_warn(f"{TITLE}: {message}")
            if _ui_enabled():
                bn.show_message_box(TITLE, message, bn.MessageBoxButtonSet.OKButtonSet, bn.MessageBoxIcon.ErrorIcon)

        task = _ReportTask(bv, f"decoding the {label} at {addr:#x}...", work, failed)
        task.start()
        return task

    action.__name__ = f"parse_{kind}"
    return action


def _parse_valid(kind: str) -> Callable[[Any, int], bool]:
    def valid(bv: Any, addr: int) -> bool:
        arch = bv.arch.name
        if kind == "unwind":
            return adapter.is_pe(bv) and arch == "x86_64"
        if kind == "arm64_xdata":
            return adapter.is_pe(bv) and arch == "aarch64"
        if kind in ("c_scope", "funcinfo4"):
            return adapter.is_pe(bv) and arch in ("x86_64", "aarch64")
        if kind in ("eh3", "eh4"):
            return adapter.is_pe(bv) and arch == "x86"
        if kind == "funcinfo":
            return adapter.is_pe(bv) and arch in ("x86", "x86_64", "aarch64")
        if kind == "exidx":
            return arch in adapter._ARM32 and adapter.has_eh_frame(bv)
        return adapter.has_eh_frame(bv)

    valid.__name__ = f"valid_{kind}"
    return valid


def _register_settings() -> None:
    settings = bn.Settings()
    settings.register_group(SETTINGS_GROUP, TITLE)
    for key, properties in SETTINGS:
        if not settings.register_setting(key, json.dumps(properties)):
            bn.log_warn(f"{TITLE}: could not register setting {key}")


def register() -> bool:
    """Register settings and commands once; later calls do nothing and return ``False``."""
    global _REGISTERED
    if _REGISTERED:
        return False
    _REGISTERED = True
    _register_settings()
    bn.PluginCommand.register(
        MENU + RECOVER,
        "Recover SEH, MSVC C++ and DWARF/LSDA exception handlers and annotate them (one undo step)",
        _guarded(_recover),
        _guarded_valid(_can_recover),
    )
    bn.PluginCommand.register(
        MENU + RECOVER_PREVIEW,
        "Recover exception handlers and show the report without changing the view",
        _guarded(_recover_preview),
        _guarded_valid(_can_recover),
    )
    bn.PluginCommand.register(
        MENU + "Show Last Report",
        "Show the result of the last recovery (or of a newer Report Only preview)",
        _guarded(_show_last),
        _guarded_valid(_has_result),
    )
    bn.PluginCommand.register(
        MENU + "Export Regions...",
        "Save the regions of the last recovery (or of a newer Report Only preview) as JSON or CSV",
        _guarded(_export),
        _guarded_valid(_has_result),
    )
    bn.PluginCommand.register(
        MENU + "Remove Annotations...",
        "Remove the comments, tags and code references added by Exception Flow (optionally its functions)",
        _guarded(_remove_annotations),
        _guarded_valid(_can_remove),
    )
    bn.PluginCommand.register_for_function(
        MENU + "Show Handlers for This Function",
        "List the recovered regions that protect this function's code or whose handlers are in it",
        _guarded(_function_handlers),
        _guarded_valid(lambda bv, function: _has_result(bv)),
    )
    bn.PluginCommand.register_for_function(
        MENU + "Show Exception Metadata for This Function",
        "Decode this function's unwind entry and follow it to its scope table, FuncInfo or LSDA",
        _guarded(_function_metadata),
        _guarded_valid(lambda bv, function: adapter.supported(bv)),
    )
    for label, kind, description in _PARSE_COMMANDS:
        bn.PluginCommand.register_for_address(
            MENU + "Parse Here\\" + label,
            description,
            _guarded(_parse_action(kind, label)),
            _guarded_valid(_parse_valid(kind)),
        )
    return True
