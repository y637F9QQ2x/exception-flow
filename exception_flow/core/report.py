"""Markdown, plain-text, CSV and JSON rendering of recovery results."""

from __future__ import annotations

import csv
import io
import json
import re
from typing import Any, Callable, Iterable, Mapping, Sequence

from .models import SOURCE_LABELS, TryRegion, state_label

__all__ = [
    "DEFAULT_MAX_ROWS",
    "address_link",
    "render_csv",
    "render_json",
    "render_markdown",
    "render_structure",
    "render_text",
]

DEFAULT_MAX_ROWS = 2000
NameOf = Callable[[int], "str | None"]

_STAT_ORDER = (
    "runtime functions",
    "functions with handlers",
    "handler routines",
    "handler routines identified by name",
    "handler routines identified by callee",
    "handler routines identified by structure",
    "unrecognised handler routines",
    "unrecognised handlers",
    "GS-only handlers",
    "x86 handler routines",
    "x86 SafeSEH handlers",
    "x86 functions with state ranges",
    "unattributed scope tables",
    "FDEs",
    "FDEs from .eh_frame_hdr",
    "LSDAs",
    "compact unwind entries",
    "compact unwind LSDAs",
    ".ARM.exidx entries",
    "EHABI LSDAs",
    "EHABI compact model tables",
    "LSDAs with an incompatible personality",
    "catch blocks located",
)
_COLUMNS = (
    "**Range** is the protected address range; *whole function* marks x86 levels whose code could not be analysed "
    "(the tables store no ranges) and *table used at* marks tables no function owns.",
    "**Scope** says what the number is: *scope #N* is the __C_specific_handler scope record, *level N* the x86 try "
    "level, *state N* the MSVC C++ EH state (a try block's lowest state, or the state an unwind action belongs to) "
    "and *call site N* the LSDA call-site index.",
)
_ESCAPES = re.compile(r"([\\|*_`\[\]<])")


def _escape(text: str) -> str:
    """Make ``text`` safe as Markdown table-cell or heading text."""
    flat = text.replace("\r", " ").replace("\n", " ")
    return _ESCAPES.sub(lambda match: "&lt;" if match.group(1) == "<" else "\\" + match.group(1), flat)


def address_link(address: int) -> str:
    """A Markdown link that navigates Binary Ninja to ``address``."""
    return f"[{address:#x}](binaryninja://?expr={address:#x})"


def _plain(address: int) -> str:
    return f"{address:#x}"


def _linked(render: Callable[[Callable[[int], str]], str], links: bool) -> str:
    """Escape the text ``render`` produces, then put links (or plain hex) where its addresses were."""
    marker = "\x00"
    while True:
        addresses: list[int] = []

        def token(address: int, marker: str = marker, addresses: list[int] = addresses) -> str:
            addresses.append(address)
            return f"{marker}{len(addresses) - 1}{marker}"

        text = _escape(render(token))
        if len(marker) > 1 or text.count("\x00") == 2 * len(addresses):
            break
        # The rendered names hold NUL characters of their own: use a marker longer than any run of them.
        marker = "\x00" * (max(len(run) for run in re.findall("\x00+", text)) + 1)
    linked = re.sub(f"{marker}(\\d+){marker}", lambda m: (address_link if links else _plain)(addresses[int(m.group(1))]), text)
    return linked.replace("\x00", "")  # NUL characters from the names themselves


def _label(source: str) -> str:
    return SOURCE_LABELS.get(source, source or "unknown")


def _group(regions: Sequence[TryRegion]) -> list[tuple[int | None, list[TryRegion]]]:
    groups: dict[int | None, list[TryRegion]] = {}
    for region in regions:
        groups.setdefault(region.function_addr, []).append(region)
    return sorted(groups.items(), key=lambda item: (item[0] is None, item[0] or 0))


def _stat_rows(stats: Mapping[str, int]) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    found = {key: value for key, value in stats.items() if not key.startswith("applied ") and key not in ("regions", "problems")}
    applied = {key[len("applied ") :]: value for key, value in stats.items() if key.startswith("applied ")}

    def order(items: dict[str, int]) -> list[tuple[str, int]]:
        known = [(key, items[key]) for key in _STAT_ORDER if key in items]
        return known + sorted((key, value) for key, value in items.items() if key not in _STAT_ORDER)

    return order(found), order(applied)


def _function_heading(function: int | None, name_of: NameOf | None, links: bool) -> str:
    if function is None:
        return "No owning function"
    name = name_of(function) if name_of is not None else None
    where = address_link(function) if links else f"{function:#x}"
    return f"{_escape(name)} ({where})" if name else where


def _counts(regions: Sequence[TryRegion]) -> list[tuple[str, int, int, int]]:
    counts: dict[str, list[int]] = {}
    for region in regions:
        row = counts.setdefault(region.source, [0, 0, 0])
        row[0] += 1
        row[1] += region.approximate
        row[2] += region.unattributed
    return sorted((source, *values) for source, values in counts.items())  # type: ignore[misc]


def _region_sections(regions: Sequence[TryRegion], max_rows: int, name_of: NameOf | None, links: bool) -> list[str]:
    lines: list[str] = []
    shown = 0
    for function, members in _group(regions):
        if shown >= max_rows:
            break
        lines += ["", f"### {_function_heading(function, name_of, links)}", ""]
        lines += ["| Range | Source | Scope | Handlers |", "|---|---|---|---|"]
        for region in members:
            if shown >= max_rows:
                break
            shown += 1
            span = _linked(region.span, links)
            handlers = "<br>".join(_linked(handler.describe, links) for handler in region.handlers)
            extras = [flag for flag in region.flags if flag in ("ehs", "noexcept")]
            if region.personality:
                extras.append(f"personality {region.personality}")
            if extras:
                handlers += f"<br>*{_escape(', '.join(extras))}*"
            scope = _escape(state_label(region.source, region.state, region.enclosing))
            lines.append(f"| {span} | {_escape(_label(region.source))} | {scope} | {handlers} |")
    if len(regions) > shown:
        lines += ["", f"*{len(regions) - shown} more region(s) not shown; use Exception Flow > Export Regions to save all of them.*"]
    return lines


def render_markdown(
    regions: Sequence[TryRegion],
    *,
    title: str = "Exception Flow",
    stats: Mapping[str, int] | None = None,
    errors: Iterable[str] = (),
    max_rows: int = DEFAULT_MAX_ROWS,
    notes: Iterable[str] = (),
    name_of: NameOf | None = None,
    links: bool = True,
    problem_count: int | None = None,
    summary: str | None = None,
    columns: bool = True,
    handled: Sequence[TryRegion] = (),
) -> str:
    """The report: summary, notes, sources, statistics, regions grouped by function and problems.

    ``handled`` adds a section for regions whose handlers lie in the function a
    per-function report is about.
    """
    errors = list(errors)
    notes = list(notes)
    groups = _group(regions)
    functions = sum(1 for function, _ in groups if function is not None)
    lines = [f"# {_escape(title)}", ""]
    lines.append(summary or f"Found **{len(regions)}** protected region(s) in **{functions}** function(s).")
    if notes:
        lines += ["", "## Notes", ""] + [f"- {_escape(note)}" for note in notes]
    counts = _counts(regions)
    if counts:
        lines += ["", "## Sources", "", "| Source | Regions | Whole function | Unattributed |", "|---|---:|---:|---:|"]
        lines += [f"| {_escape(_label(source))} | {total} | {approx} | {loose} |" for source, total, approx, loose in counts]
    if stats:
        found, applied = _stat_rows(stats)
        if found or applied:
            lines += ["", "## Statistics"]
        for heading, rows in (("Found", found), ("Applied", applied)):
            if rows:
                lines += ["", f"### {heading}", "", "| | Count |", "|---|---:|"]
                lines += [f"| {_escape(key[:1].upper() + key[1:])} | {value} |" for key, value in rows]
    if regions:
        lines += ["", "## Regions by function"]
        lines += _region_sections(regions, max_rows, name_of, links)
    if handled:
        lines += ["", "## Handlers in this function", "", "Regions of other functions whose handler, filter or landing pad is here."]
        lines += _region_sections(handled, max_rows, name_of, links)
    if columns and (regions or handled):
        lines += ["", "## Columns", ""] + [f"- {text}" for text in _COLUMNS]
    total = problem_count if problem_count is not None else len(errors)
    if errors or total:
        shown = min(len(errors), max_rows)
        heading = f"## Problems ({total})" if total <= shown else f"## Problems ({total}, showing the first {shown})"
        lines += ["", heading, ""]
        lines += [f"- {_escape(error)}" for error in errors[:max_rows]]
        if len(errors) > max_rows:
            lines.append(f"- ... {len(errors) - max_rows} more")
    return "\n".join(lines) + "\n"


def render_text(
    regions: Sequence[TryRegion],
    *,
    title: str = "Exception Flow",
    stats: Mapping[str, int] | None = None,
    errors: Iterable[str] = (),
    max_rows: int = DEFAULT_MAX_ROWS,
    notes: Iterable[str] = (),
    name_of: NameOf | None = None,
    problem_count: int | None = None,
    summary: str | None = None,
) -> str:
    errors = list(errors)
    groups = _group(regions)
    functions = sum(1 for function, _ in groups if function is not None)
    lines = [title, "=" * len(title)]
    lines.append(summary or f"{len(regions)} protected region(s) in {functions} function(s)")
    lines += [f"note: {note}" for note in notes]
    lines += [f"  {_label(source)}: {total}" for source, total, _, _ in _counts(regions)]
    if stats:
        found, applied = _stat_rows(stats)
        lines += [f"  {key}: {value}" for key, value in found]
        lines += [f"  applied {key}: {value}" for key, value in applied]
    shown = 0
    for function, members in groups:
        if shown >= max_rows:
            break
        name = name_of(function) if name_of is not None and function is not None else None
        lines.append("no owning function:" if function is None else f"{name or 'function'} @ {function:#x}:")
        for region in members:
            if shown >= max_rows:
                break
            shown += 1
            lines.append(f"  {_label(region.source)}: {region.describe()}")
    if len(regions) > shown:
        lines.append(f"... {len(regions) - shown} more region(s)")
    total = problem_count if problem_count is not None else len(errors)
    if errors or total:
        shown = min(len(errors), max_rows)
        lines.append(f"{total} problem(s)" + (f", showing the first {shown}:" if total > shown else ":"))
        lines += [f"  {error}" for error in errors[:max_rows]]
        if len(errors) > max_rows:
            lines.append(f"  ... {len(errors) - max_rows} more")
    return "\n".join(lines) + "\n"


def render_structure(title: str, body: Iterable[str]) -> str:
    """Markdown page for a single parsed structure (one fenced block)."""
    text = "\n".join(line.replace("```", "'''") for line in body)
    return f"# {title}\n\n```\n{text}\n```\n"


_CSV_FIELDS = ("function", "function_name", "start", "end", "source", "scope", "flags", "handler_kind", "handler",
               "type", "filter", "landing_pad", "description")  # fmt: skip


class _RowWriter:
    """``csv.writer`` that always quotes a row holding a carriage return or line feed.

    With ``lineterminator="\\n"``, Python 3.10's minimal quoting only quotes the
    line terminator's own characters, so a bare ``\\r`` in a field (names come
    from the binary) is written unquoted and the CSV no longer reads back.
    Python 3.11+ quotes it; quoting such rows in full gives the same, valid CSV
    on every version.
    """

    def __init__(self, stream: io.StringIO) -> None:
        self._minimal = csv.writer(stream, lineterminator="\n")
        self._quoted = csv.writer(stream, lineterminator="\n", quoting=csv.QUOTE_ALL)

    def writerow(self, row: Sequence[object]) -> None:
        breaks = any("\r" in text or "\n" in text for text in map(str, row))
        (self._quoted if breaks else self._minimal).writerow(row)


_FORMULA_LEADS = ("=", "+", "-", "@", "\t", "\r")


def _cell(text: str) -> str:
    """A name taken from the binary, made inert for spreadsheets (CSV/formula injection).

    A cell starting with ``=``, ``+``, ``-``, ``@``, a tab or a carriage return is
    evaluated as a formula by spreadsheet programs; a leading ``'`` keeps it text.
    """
    return "'" + text if text.startswith(_FORMULA_LEADS) else text


def render_csv(regions: Sequence[TryRegion], name_of: NameOf | None = None) -> str:
    """One row per handler (a region without handlers gets one row).

    Cells holding text from the binary (function and type names, descriptions)
    are neutralised against formula injection with :func:`_cell`.
    """
    out = io.StringIO()
    writer = _RowWriter(out)
    writer.writerow(_CSV_FIELDS)
    for region in regions:
        function = "" if region.function_addr is None else f"{region.function_addr:#x}"
        name = (name_of(region.function_addr) if name_of is not None and region.function_addr is not None else None) or ""
        head = [function, _cell(name), f"{region.start_addr:#x}", f"{region.end_addr:#x}", region.source,
                state_label(region.source, region.state, region.enclosing), " ".join(region.flags)]  # fmt: skip
        if not region.handlers:
            writer.writerow(head + ["", "", "", "", "", _cell(region.describe())])
        for handler in region.handlers:
            writer.writerow(head + [
                handler.kind,
                f"{handler.addr:#x}",
                _cell(handler.type_name or ""),
                "" if handler.filter_addr is None else f"{handler.filter_addr:#x}",
                "" if handler.landing_pad is None else f"{handler.landing_pad:#x}",
                _cell(handler.describe()),
            ])  # fmt: skip
    return out.getvalue()


def render_json(regions: Sequence[TryRegion], summary: Mapping[str, Any] | None = None) -> str:
    """``{"summary": ..., "regions": [...]}`` with the same region dictionaries the plugin stores."""
    return json.dumps({"summary": dict(summary or {}), "regions": [region.to_dict() for region in regions]}, indent=1, sort_keys=True) + "\n"
