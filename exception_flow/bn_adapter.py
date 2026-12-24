"""Binary Ninja glue: read exception metadata out of a ``BinaryView`` and apply results.

All parsing lives in :mod:`.core`; this module only moves bytes, symbols, IL
and annotations between Binary Ninja and the core parsers.
"""

from __future__ import annotations

import bisect
import contextlib
import heapq
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import binaryninja as bn

from .core import arm64_unwind, arm_ehabi, compact_unwind, cxx_eh, eh_frame, elf, flow, infer, pe, recover, seh_x86, unwind_x64
from .core.demangle import itanium_type_name, msvc_type_name
from .core.describe import (
    describe_arm64_xdata,
    describe_c_scope_table,
    describe_exidx,
    describe_fde,
    describe_funcinfo,
    describe_lsda,
    describe_runtime_function,
    describe_scope_entries,
    describe_unwind_chain,
)
from .core.errors import ParseError
from .core.models import TryRegion, regions_from_json, regions_to_json, sort_regions, state_label
from .core.reader import ByteReader

__all__ = [
    "COMMENT_PREFIX",
    "ImageTooLarge",
    "MAX_COLLECTED_HANDLERS",
    "MAX_COLLECTED_REGIONS",
    "METADATA_APPLIED",
    "METADATA_REGIONS",
    "METADATA_STATE",
    "METADATA_SUMMARY",
    "Options",
    "Progress",
    "Recovery",
    "TAG_FILTER",
    "TAG_HANDLER",
    "TAG_TRY",
    "apply_recovery",
    "collect",
    "describe_at",
    "describe_function",
    "function_name",
    "has_eh_frame",
    "is_pe",
    "load_recovery",
    "regions_for_function",
    "regions_handled_by",
    "remove_annotations",
    "remove_comments",
    "supported",
]

METADATA_REGIONS = "exception_flow.regions"
METADATA_SUMMARY = "exception_flow.summary"
METADATA_APPLIED = "exception_flow.applied"
METADATA_STATE = "exception_flow.state"
STATE_FORMAT = "exception-flow-state"
STATE_VERSION = 1
"""Layout of the stored result; a view stored by a newer layout is refused, one without a state is version 0."""
COMMENT_PREFIX = "[exception-flow] "
TAG_TRY = "EH Try"
TAG_HANDLER = "EH Handler"
TAG_FILTER = "EH Filter"
_TAG_ICONS = ((TAG_TRY, "\U0001f6e1"), (TAG_HANDLER, "\u26a1"), (TAG_FILTER, "\U0001f50e"))
MAX_ERRORS = 200
MAX_NOTES = 40
MAX_COMMENT_ADDRESSES = 100_000
MAX_TAGS = 100_000
MAX_CODE_REFS = 50_000
MAX_LINES_PER_COMMENT = 16
MAX_LOCATED_PADS = 4096  # landing pads of one LSDA whose catch blocks are searched for
MAX_STORED_REGIONS = 200_000
MAX_COLLECTED_REGIONS = 500_000
"""Most regions one run collects (``models.MAX_STORED_REGIONS``); the rest are dropped with a note."""
MAX_COLLECTED_HANDLERS = 2_000_000
"""Most handlers, plus their exception-specification and continuation entries, one run collects.

About four per region at :data:`MAX_COLLECTED_REGIONS`, so real binaries reach the region limit first;
tables whose regions repeat thousands of handlers stop here instead, with a note.
"""
MAX_COLLECTED_TEXT = 64 * 1024 * 1024
"""Most characters of type names, exception-specification types and personality names one run collects.

Names are shared in memory but copied for every handler that refers to them in sorting, reports, comments
and the stored result, so a few long names repeated by many handlers are bounded here, with a note.
"""
MAX_FUNCTION_LSDAS = 16
"""Most ``__unwind_info`` LSDA index rows decoded for one function by Show Exception Metadata."""
MAX_REPORT_LINES = 20_000
"""Show Exception Metadata decodes no further structure once its report holds this many lines."""
MAX_FH4_STARTS_DESCRIBED = 4
"""Parse Here > FuncInfo4 decodes the table for at most this many of the functions that use it."""
MAX_STARTS_LISTED = 64
MAX_UNRECOGNISED_LISTED = 16
DEFAULT_MAX_IMAGE = 256 * 1024 * 1024
LSDA_WINDOW = 0x10000
DYNAMIC_READ = 0x10000
"""Bytes of ``PT_DYNAMIC`` read to find ``DT_PLTGOT`` (the entries before ``DT_NULL`` are all that is needed)."""
SCOPE_WINDOW = 16 + 12 * seh_x86.MAX_SCOPE_ENTRIES
APPLY_PROGRESS_EVERY = 2000
STATE_BLOCK_POLL = 256
"""The x86 try-level analysis polls for a cancel once per this many basic blocks of a function."""
_PARSE_KINDS = ("unwind", "arm64_xdata", "c_scope", "eh3", "eh4", "funcinfo", "funcinfo4", "fde", "lsda", "exidx")
_ARM32 = ("armv7", "thumb2", "armv7eb", "thumb2eb", "arm", "armv6", "armv5")
_SELECTOR = {"x86_64": "rdx", "x86": "edx", "aarch64": "x1"}
_CALLER_SAVED = {
    "x86_64": ("rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11"),
    "x86": ("eax", "ecx", "edx"),
    "aarch64": tuple(f"x{index}" for index in range(19)),
    "arm": ("r0", "r1", "r2", "r3", "r12", "lr"),
}
_BEGIN_CATCH = ("cxa_begin_catch", "objc_begin_catch")
_SETTING_HINT = "Settings > Exception Flow > Maximum Image Size"


class ImageTooLarge(ParseError):
    """The mapped image is larger than the configured limit."""


_MORE_NOTES = re.compile(r"([0-9]+) further note\(s\) not shown\.")


def _more_notes(count: int) -> str:
    return f"{count} further note(s) not shown."


class _Cancelled(Exception):
    """The background task was cancelled while annotations were being applied."""


@dataclass
class Options:
    define_functions: bool = True
    add_comments: bool = True
    add_tags: bool = True
    link_handlers: bool = True
    include_cleanups: bool = False
    analyse_code: bool = True
    max_image_bytes: int = DEFAULT_MAX_IMAGE
    max_entries: int = 500_000


@dataclass
class Recovery:
    regions: list[TryRegion] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    cancelled: bool = False
    unrecognised: list[int] = field(default_factory=list)
    explained: bool = False
    """A note already says why the result is empty or thin."""
    full: bool = False
    """:data:`MAX_COLLECTED_REGIONS` regions (or :data:`MAX_COLLECTED_HANDLERS` handlers) were collected; later ones are dropped."""
    handlers: int = 0
    """Handler entries collected so far (see :func:`_handler_weight`)."""
    text: int = 0
    """Characters of names collected so far (see :func:`_text_weight`)."""
    warnings: set[str] = field(default_factory=set)
    """The notes that say a limit cut the work or data was dropped (in memory only; not stored)."""
    notes_dropped: int = 0
    """Notes that did not fit (see :meth:`note`)."""
    _dropped: set[str] = field(default_factory=set, repr=False, compare=False)
    """The distinct notes counted in :attr:`notes_dropped` (in memory only; not stored)."""

    def bump(self, key: str, count: int = 1) -> None:
        self.stats[key] = self.stats.get(key, 0) + count

    def error(self, text: str) -> None:
        self.bump("problems")
        if len(self.errors) < MAX_ERRORS:
            self.errors.append(text)

    def note(self, text: str, *, explains: bool = False, warn: bool = False) -> None:
        """Keep ``text`` (once) in :attr:`notes`.

        At most :data:`MAX_NOTES` ordinary notes are kept, and ``warn`` notes
        (a limit cut the work or data was dropped) have :data:`MAX_NOTES`
        places of their own, so neither kind is hidden behind the other.  Notes
        that do not fit are counted once each in a last "N further note(s) not
        shown." line.
        """
        self.explained = self.explained or explains
        if warn:
            self.warnings.add(text)
        if text in self.notes or text in self._dropped:
            return
        trailer = _more_notes(self.notes_dropped) if self.notes_dropped else None
        kept = len(self.notes) - (1 if trailer is not None else 0)
        same_kind = sum(1 for kept_note in self.notes[:kept] if (kept_note in self.warnings) == warn)
        if same_kind < MAX_NOTES and kept < 2 * MAX_NOTES:
            if trailer is None:
                self.notes.append(text)
            else:
                self.notes.insert(kept, text)
            return
        self._dropped.add(text)
        self.notes_dropped += 1
        if trailer is not None:
            self.notes.pop()
        self.notes.append(_more_notes(self.notes_dropped))

    def is_warning(self, text: str) -> bool:
        """Whether note ``text`` says that a limit cut the work or that data was dropped (logged at warn level)."""
        return text in self.warnings or _MORE_NOTES.fullmatch(text) is not None

    def add(self, regions: list[TryRegion]) -> None:
        """Collect ``regions``, in order, while there are at most :data:`MAX_COLLECTED_REGIONS` regions and
        :data:`MAX_COLLECTED_HANDLERS` handler entries and :data:`MAX_COLLECTED_TEXT` characters of names in
        all (the rest are counted and dropped)."""
        room = max(0, MAX_COLLECTED_REGIONS - len(self.regions))
        taken = 0
        by_handlers = by_text = False
        for region in regions:
            if taken >= room:
                break
            weight = _handler_weight(region)
            if self.handlers + weight > MAX_COLLECTED_HANDLERS:
                by_handlers = True
                break
            text = _text_weight(region)
            if self.text + text > MAX_COLLECTED_TEXT:
                by_text = True
                break
            self.handlers += weight
            self.text += text
            taken += 1
        self.regions += regions if taken == len(regions) else regions[:taken]
        if taken == len(regions):
            return
        self.bump("regions dropped", len(regions) - taken)
        if not self.full:
            self.full = True
            if by_handlers:
                self.note(f"Only the first {MAX_COLLECTED_HANDLERS} handlers were collected; the rest were dropped.", warn=True)
            elif by_text:
                self.note(f"Only the first {MAX_COLLECTED_TEXT} characters of type and personality names were "
                          "collected; the rest were dropped.", warn=True)  # fmt: skip
            else:
                self.note(f"Only the first {MAX_COLLECTED_REGIONS} regions were collected; the rest were dropped.", warn=True)

    def capped(self, what: str, cap: int, total: int | None = None) -> None:
        """Say that a limit of ``cap`` cut the work on ``what`` (``total`` of them, when known)."""
        if total is None:
            self.note(f"Only the first {cap} {what} were examined (limit).", warn=True)
            self.bump(f"{what} limit reached")
        else:
            self.note(f"Only the first {cap} {what} of {total} were examined (limit).", warn=True)
            self.bump(f"{what} skipped", total - cap)

    @property
    def problem_count(self) -> int:
        return max(self.stats.get("problems", 0), len(self.errors))


def _handler_weight(region: TryRegion) -> int:
    """What a region's handlers hold: one entry each, plus their exception-specification types and continuations."""
    return sum(1 + len(handler.spec_types) + len(handler.continuations) for handler in region.handlers)


def _text_weight(region: TryRegion) -> int:
    """Characters of the names a region refers to, counted once per reference (as they are written out)."""
    size = len(region.personality or "")
    for handler in region.handlers:
        size += len(handler.type_name or "") + sum(len(name) for name in handler.spec_types)
    return size


class Progress:
    """Progress sink; the plugin passes its background task's callbacks."""

    def __init__(
        self, update: Callable[[str], None] | None = None, cancelled: Callable[[], bool] | None = None
    ) -> None:
        self._update = update
        self._cancelled = cancelled

    def update(self, text: str) -> None:
        if self._update is not None:
            self._update(text)

    @property
    def cancelled(self) -> bool:
        return bool(self._cancelled()) if self._cancelled is not None else False


# ------------------------------------------------------------------ view info


def _arch_name(bv: Any) -> str:
    try:
        return str(bv.arch.name)
    except Exception:
        return ""


def _view_type(bv: Any) -> str:
    try:
        return str(bv.view_type or "")
    except Exception:
        return ""


def is_pe(bv: Any) -> bool:
    return _view_type(bv) == "PE"


def _is_x64(bv: Any) -> bool:
    return _arch_name(bv) == "x86_64"


def _is_x86(bv: Any) -> bool:
    return _arch_name(bv) == "x86"


def _is_arm64(bv: Any) -> bool:
    return _arch_name(bv) == "aarch64"


def _is_arm32(bv: Any) -> bool:
    return _arch_name(bv) in _ARM32


def _address_size(bv: Any) -> int:
    for getter in (lambda: bv.address_size, lambda: bv.arch.address_size):
        try:
            size = int(getter())
        except Exception:
            continue
        if size in (4, 8):
            return size
    return 8


def _big_endian(bv: Any) -> bool:
    try:
        return bv.endianness == bn.Endianness.BigEndian
    except Exception:
        return False


def _image_base(bv: Any) -> int:
    try:
        base = bv.image_base
        if isinstance(base, int):
            return base
    except Exception:
        pass
    return int(bv.start)


def _sections(bv: Any) -> dict[str, Any]:
    try:
        return dict(bv.sections)
    except Exception:
        return {}


def _section_key(name: str) -> str:
    return name.lower().replace(",", ".").split(".")[-1].lstrip("_")


def _find_section(bv: Any, *names: str) -> Any | None:
    sections = _sections(bv)
    for name in names:
        if name in sections:
            return sections[name]
    keys = {_section_key(name) for name in names}
    for name in sorted(sections):
        if _section_key(name) in keys:
            return sections[name]
    return None


def _read(bv: Any, addr: int, length: int) -> bytes:
    if addr < 0 or length <= 0:
        return b""
    try:
        data = bv.read(addr, length)
    except Exception:
        return b""
    return bytes(data or b"")


def _read_capped(bv: Any, addr: int, length: int, limit: int, what: str, result: Recovery | None = None) -> bytes | None:
    """``length`` bytes at ``addr``, or ``None`` (an error in ``result``) when that is more than ``limit``.

    The sizes come from the file, so a section or segment can claim gigabytes;
    without ``result`` (the decoding commands) the limit raises :class:`ImageTooLarge`.
    """
    if length > limit:
        message = f"{what} at {addr:#x} is {_mib(length)}, above the {_mib(limit)} limit ({_SETTING_HINT})"
        if result is None:
            raise ImageTooLarge(message)
        result.error(message)
        return None
    return _read(bv, addr, length)


def _elf_header(bv: Any) -> elf.ElfHeader | None:
    """The ELF program headers, from the raw file (or the mapped header)."""
    if _view_type(bv) != "ELF":
        return None
    sources = []
    try:
        parent = bv.parent_view
        if parent is not None:
            sources.append(lambda: parent.read(0, 0x4000))
    except Exception:
        pass
    sources.append(lambda: bv.read(int(bv.start), 0x4000))
    for source in sources:
        try:
            data = bytes(source() or b"")
            return elf.parse_elf_header(data)
        except Exception:
            continue
    return None


def _eh_frame_section(bv: Any) -> Any | None:
    return _find_section(bv, ".eh_frame", "__eh_frame")


def _has_dwarf(bv: Any) -> bool:
    if _eh_frame_section(bv) is not None or _find_section(bv, ".eh_frame_hdr") is not None:
        return True
    if _find_section(bv, "__unwind_info") is not None or _find_section(bv, ".ARM.exidx") is not None:
        return True
    header = _elf_header(bv)
    return header is not None and any(header.find(kind) for kind in (elf.PT_GNU_EH_FRAME, elf.PT_ARM_EXIDX))


def has_eh_frame(bv: Any) -> bool:
    """Whether ``bv`` has DWARF-style unwind data (``.eh_frame``, ``__unwind_info`` or ``.ARM.exidx``)."""
    try:
        return _has_dwarf(bv)
    except Exception:
        return False


def supported(bv: Any) -> bool:
    """Whether "Recover" has anything to look at in ``bv``."""
    try:
        if is_pe(bv) and (_is_x64(bv) or _is_x86(bv) or _is_arm64(bv)):
            return True
        return _has_dwarf(bv)
    except Exception:
        return False


def _is_code(bv: Any, addr: int) -> bool:
    try:
        segment = bv.get_segment_at(addr)
    except Exception:
        return False
    return bool(segment is not None and getattr(segment, "executable", False))


def _symbol_name(symbol: Any) -> str:
    for attribute in ("full_name", "name", "short_name"):
        value = getattr(symbol, attribute, None)
        if isinstance(value, str) and value:
            return value
    return ""


def _name_at(bv: Any, addr: int) -> str | None:
    try:
        symbol = bv.get_symbol_at(addr)
    except Exception:
        return None
    return _symbol_name(symbol) if symbol is not None else None


def _all_symbols(bv: Any) -> list[Any]:
    try:
        return list(bv.get_symbols())
    except Exception:
        pass
    try:
        return [symbol for group in bv.symbols.values() for symbol in group]
    except Exception:
        return []


def _function_range(function: Any) -> tuple[int, int]:
    try:
        ranges = list(function.address_ranges)
    except Exception:
        ranges = []
    if ranges:
        return min(r.start for r in ranges), max(r.end for r in ranges)
    start = int(function.start)
    return start, start


def _functions_containing(bv: Any, addr: int) -> list[Any]:
    try:
        return sorted(bv.get_functions_containing(addr), key=lambda f: int(f.start))
    except Exception:
        return []


def _containing_function(bv: Any, addr: int) -> Any | None:
    functions = _functions_containing(bv, addr)
    return functions[0] if functions else None


def function_name(bv: Any, addr: int | None) -> str | None:
    """The name of the function at ``addr`` (or of its symbol), for reports."""
    if addr is None:
        return None
    try:
        function = bv.get_function_at(addr)
    except Exception:
        function = None
    if function is not None:
        name = getattr(function, "name", None)
        if isinstance(name, str) and name:
            return name
    return _name_at(bv, addr)


def _mib(size: int) -> str:
    return f"{size / (1024 * 1024):.0f} MiB" if size >= 1024 * 1024 else f"{size:#x} bytes"


def _image_bytes(bv: Any, base: int, limit: int) -> bytearray:
    """The image mapped by RVA (gaps zero-filled)."""
    try:
        segments = list(bv.segments)
    except Exception:
        segments = []
    if not segments:
        raise ParseError("the view has no segments")
    end = max(int(segment.end) for segment in segments)
    size = end - base
    if size <= 0:
        raise ParseError("the view's segments lie below its image base")
    if size > limit:
        raise ImageTooLarge(f"the image is {_mib(size)}, above the {_mib(limit)} limit ({_SETTING_HINT})")
    image = bytearray(size)
    for segment in segments:
        start = max(int(segment.start), base)
        chunk = _read(bv, start, int(segment.end) - start)
        image[start - base : start - base + len(chunk)] = chunk
    return image


def _where(exc: ParseError, base: int | None) -> str:
    """The error text with its offset turned into an address (``base`` + offset)."""
    if exc.offset is None or base is None:
        return exc.message if exc.offset is None else str(exc)
    return f"{exc.message} (at {base + exc.offset:#x})"


def _relocated(exc: ParseError, base: int | None) -> ParseError:
    error_type = type(exc) if isinstance(exc, ImageTooLarge) else ParseError
    return error_type(_where(exc, base))


# -------------------------------------------------------- handler identification


class _HandlerNames:
    """Classify handler routines by symbol name, looking through import thunks."""

    def __init__(self, bv: Any, arch: str) -> None:
        self.bv = bv
        self.arch = arch
        self.cache: dict[int, str] = {}

    def _branch(self, addr: int) -> tuple[str, int] | None:
        if self.arch == "aarch64":
            return recover.branch_target_arm64(_read(self.bv, addr, 12), addr)
        return recover.branch_target(_read(self.bv, addr, 7), addr, self.arch == "x86_64")

    def kind(self, addr: int) -> str:
        if addr not in self.cache:
            self.cache[addr] = self._lookup(addr)
        return self.cache[addr]

    def _lookup(self, addr: int) -> str:
        current = addr
        for _ in range(4):
            kind = recover.classify_handler_name(_name_at(self.bv, current))
            if kind != "unknown":
                return kind
            branch = self._branch(current)
            if branch is None:
                return "unknown"
            how, target = branch
            if how == "slot":
                kind = recover.classify_handler_name(_name_at(self.bv, target))
                if kind != "unknown":
                    return kind
                size = 4 if self.arch == "x86" else 8
                pointer = _read(self.bv, target, size)
                if len(pointer) != size:
                    return "unknown"
                target = int.from_bytes(pointer, "little")
            current = target
        return "unknown"


_X64_CALLS = re.compile(rb"(?=(\xe8|\xe9)(.{4})|\xff(\x15|\x25)(.{4})|\x48\xff\x25(.{4}))", re.DOTALL)


def _callee_kind(bv: Any, addr: int, names: _HandlerNames, window: int = 0x80) -> str:
    """The kind of the first classified routine that the handler at ``addr`` calls or jumps to."""
    code = _read(bv, addr, window)
    targets: list[tuple[str, int]] = []
    if names.arch == "aarch64":
        for offset in range(0, len(code) - 3, 4):
            word = int.from_bytes(code[offset : offset + 4], "little")
            if word & 0x7C000000 == 0x14000000:  # b / bl imm26
                imm = word & 0x3FFFFFF
                imm = imm - (1 << 26) if imm & (1 << 25) else imm
                targets.append(("jump", (addr + offset + 4 * imm) & 0xFFFFFFFFFFFFFFFF))
    else:
        for match in _X64_CALLS.finditer(code):
            start = addr + match.start()
            if match.group(1) is not None:
                targets.append(("jump", (start + 5 + int.from_bytes(match.group(2), "little", signed=True)) & 0xFFFFFFFFFFFFFFFF))
            elif match.group(4) is not None:
                targets.append(("slot", (start + 6 + int.from_bytes(match.group(4), "little", signed=True)) & 0xFFFFFFFFFFFFFFFF))
            else:
                targets.append(("slot", (start + 7 + int.from_bytes(match.group(5), "little", signed=True)) & 0xFFFFFFFFFFFFFFFF))
    for how, target in targets:
        if target == addr:
            continue
        if how == "slot":
            kind = recover.classify_handler_name(_name_at(bv, target))
            if kind == "unknown":
                pointer = _read(bv, target, 8)
                if len(pointer) == 8:
                    kind = names.kind(int.from_bytes(pointer, "little"))
        else:
            kind = names.kind(target)
        if kind in ("seh", "cxx3", "cxx4", "gnu-seh"):
            return kind
    return "unknown"


def _msvc_type_namer(bv: Any) -> Callable[[str | None], str | None]:
    cache: dict[str, str | None] = {}

    def namer(raw: str | None) -> str | None:
        if raw is None:
            return None
        if raw not in cache:
            cache[raw] = msvc_type_name(raw) or _bn_demangle_ms(bv, raw) or raw
        return cache[raw]

    return namer


def _bn_demangle_ms(bv: Any, raw: str) -> str | None:
    demangle = getattr(bn, "demangle_ms", None)
    if demangle is None or not raw.startswith("."):
        return None
    marker = "`RTTI Type Descriptor'"
    try:
        result = demangle(bv.arch, "??_R0" + raw[1:] + "@8")
        name = result[1] if isinstance(result, tuple) else getattr(result, "name", None)
        text = "::".join(str(part) for part in name) if isinstance(name, (list, tuple)) else str(name or "")
    except Exception:
        return None
    if marker not in text:
        return None
    return text.replace(marker, "").strip() or None


# -------------------------------------------------------------- PE (.pdata)


@dataclass(frozen=True)
class _Use:
    begin: int
    primary: int
    end: int
    handler_rva: int
    handler_data: int


class _Pdata:
    """``.pdata`` ranges (RVAs) with the function that owns each."""

    def __init__(self, ranges: list[tuple[int, int, int]]) -> None:
        self.entries = sorted(ranges)
        self.begins = [entry[0] for entry in self.entries]

    def find(self, rva: int) -> tuple[int, int, int] | None:
        index = bisect.bisect_right(self.begins, rva) - 1
        if index >= 0 and self.entries[index][0] <= rva < self.entries[index][1]:
            return self.entries[index]
        return None

    def owner(self, rva: int) -> int | None:
        entry = self.find(rva)
        return entry[2] if entry is not None else None

    def chunk_end(self, rva: int) -> int | None:
        entry = self.find(rva)
        return entry[1] if entry is not None else None


def _pe_headers(image: bytearray) -> pe.PeHeaders | None:
    try:
        return pe.parse_pe_headers(image)
    except ParseError:
        return None


def _exception_directory(bv: Any, image: bytearray, base: int) -> tuple[int, int, str] | None:
    """``(rva, size, where)`` of the exception table: the data directory first, then ``.pdata``."""
    headers = _pe_headers(image)
    if headers is not None:
        directory = headers.directory(pe.IMAGE_DIRECTORY_ENTRY_EXCEPTION)
        if directory is not None and directory.rva + directory.size <= len(image):
            return directory.rva, directory.size, "the exception data directory"
    section = _find_section(bv, ".pdata")
    if section is not None:
        start = int(section.start) - base
        if start >= 0:
            return start, int(section.length), "the .pdata section"
    return None


def _primary_begin(image: bytearray, entry: unwind_x64.RuntimeFunction) -> int:
    """Begin RVA of the function owning ``entry`` (following chained unwind info)."""
    try:
        chain = unwind_x64.resolve_chain(image, unwind_x64.resolve_runtime_function(image, entry).unwind_rva)
    except ParseError:
        return entry.begin
    if len(chain) > 1 and chain[-2].chained is not None:
        return chain[-2].chained.begin
    return entry.begin


def _pdata_x64(
    image: bytearray, table: memoryview, start: int, options: Options, result: Recovery, progress: Progress, base: int
) -> tuple[_Pdata, list[_Use]] | None:
    entries = unwind_x64.parse_pdata(table, start)
    result.bump("runtime functions", len(entries))
    ranges = []
    for index, entry in enumerate(entries):  # follows every chain: poll, but leave the progress text alone
        if index % 2048 == 0 and progress.cancelled:
            return None
        ranges.append((entry.begin, entry.end, _primary_begin(image, entry)))
    if len(entries) > options.max_entries:
        result.capped("runtime functions", options.max_entries, len(entries))
    uses = []
    for index, entry in enumerate(entries[: options.max_entries]):
        if index % 2048 == 0:
            progress.update(f"Exception Flow: unwind info {index}/{len(entries)}")
            if progress.cancelled:
                return None
        try:
            target = unwind_x64.resolve_runtime_function(image, entry)
            chain = unwind_x64.resolve_chain(image, target.unwind_rva)
        except ParseError as exc:
            result.error(f"RUNTIME_FUNCTION {base + entry.begin:#x}: {_where(exc, base)}")
            continue
        primary = chain[-1]
        if primary.handler_rva is None or primary.handler_data is None:
            continue
        owner = chain[-2].chained.begin if len(chain) > 1 and chain[-2].chained else target.begin
        uses.append(_Use(target.begin, owner, target.end, primary.handler_rva, primary.handler_data))
    return _Pdata(ranges), uses


def _xdata_length(image: bytearray, rva: int) -> int:
    try:
        return (ByteReader(image, rva).u32() & 0x3FFFF) * 4
    except ParseError:
        return 0


def _pdata_arm64(
    image: bytearray, table: memoryview, start: int, options: Options, result: Recovery, progress: Progress, base: int
) -> tuple[_Pdata, list[_Use]] | None:
    entries = arm64_unwind.parse_arm64_pdata(table, start)
    result.bump("runtime functions", len(entries))
    ranges = []
    for entry in entries:
        length = entry.packed_length if entry.xdata_rva is None else _xdata_length(image, entry.xdata_rva)
        if length:
            ranges.append((entry.begin, entry.begin + length, entry.begin))
    if len(entries) > options.max_entries:
        result.capped("runtime functions", options.max_entries, len(entries))
    uses = []
    for index, entry in enumerate(entries[: options.max_entries]):
        if index % 2048 == 0:
            progress.update(f"Exception Flow: unwind info {index}/{len(entries)}")
            if progress.cancelled:
                return None
        if entry.xdata_rva is None:
            continue
        try:
            xdata = arm64_unwind.parse_arm64_xdata(image, entry.xdata_rva)
        except ParseError as exc:
            result.error(f"RUNTIME_FUNCTION {base + entry.begin:#x}: {_where(exc, base)}")
            continue
        if xdata.handler_rva is None or xdata.handler_data is None:
            continue
        uses.append(_Use(entry.begin, entry.begin, entry.begin + xdata.function_length, xdata.handler_rva, xdata.handler_data))
    return _Pdata(ranges), uses


def _use_groups(uses: list[_Use]) -> dict[int, list[_Use]]:
    groups: dict[int, list[_Use]] = {}
    for use in uses:
        groups.setdefault(use.handler_rva, []).append(use)
    return groups


def _classify_handler(
    bv: Any, image: bytearray, base: int, pdata: _Pdata, handler_rva: int, group: list[_Use], arch: str,
    names: _HandlerNames, progress: Progress | None = None,
) -> tuple[str, str]:  # fmt: skip
    """``(kind, how)`` of one handler routine: by name, then by what it calls, then by the tables ``group`` holds."""
    addr = base + handler_rva
    kind = names.kind(addr)
    if kind != "unknown":
        return kind, "name"
    kind = _callee_kind(bv, addr, names)
    if kind != "unknown":
        return kind, "callee"
    if not group:
        return "unknown", "structure"
    samples = [infer.HandlerUse(u.begin, u.primary, u.end, u.handler_data) for u in group]
    gs_code = arch == "x86_64" and infer.looks_like_gs_handler_check(_read(bv, addr, 0x40))
    inference = infer.infer_handler_kind(
        image, samples, owner=pdata.owner, is_code=lambda rva: _is_code(bv, base + rva), gs_code=gs_code,
        cancelled=None if progress is None else (lambda: progress.cancelled),
    )  # fmt: skip
    return inference.kind, "structure"


class _PdataKinds:
    """Handler kinds for the Parse Here and per-function commands, inferred exactly as Recover infers them.

    The ``.pdata`` table is read once, on the first question; each handler
    routine is then classified (and cached) from the entries that use it.
    """

    def __init__(
        self, bv: Any, image: bytearray, base: int, arch: str, options: Options, progress: Progress | None = None
    ) -> None:
        self.bv, self.image, self.base, self.arch, self.options = bv, image, base, arch, options
        self.progress = progress or Progress()
        self.names = _HandlerNames(bv, arch)
        self.cache: dict[int, tuple[str, str]] = {}
        self._table: tuple[_Pdata, dict[int, list[_Use]]] | None = None

    def _load(self) -> tuple[_Pdata, dict[int, list[_Use]]]:
        if self._table is None:
            pdata, uses = _Pdata([]), []
            location = _exception_directory(self.bv, self.image, self.base)
            if location is not None:
                start, size, _ = location
                reader = _pdata_arm64 if self.arch == "aarch64" else _pdata_x64
                table = memoryview(self.image)[start : start + size]
                try:
                    found = reader(self.image, table, start, self.options, Recovery(), Progress(), self.base)
                except ParseError:
                    found = None
                if found is not None:
                    pdata, uses = found
            self._table = (pdata, _use_groups(uses))
        return self._table

    def kind(self, handler_rva: int) -> tuple[str, str]:
        """``(kind, how)``; ``how`` is ``name``, ``callee`` or ``structure``."""
        if handler_rva not in self.cache:
            pdata, groups = self._load()
            self.cache[handler_rva] = _classify_handler(
                self.bv, self.image, self.base, pdata, handler_rva, groups.get(handler_rva, []), self.arch, self.names,
                self.progress,
            )  # fmt: skip
        return self.cache[handler_rva]


def _handler_kinds(
    bv: Any, image: bytearray, base: int, pdata: _Pdata, uses: list[_Use], arch: str, result: Recovery,
    progress: Progress | None = None,
) -> dict[int, str]:  # fmt: skip
    """Kind of every handler routine: by name, then by what it calls, then by the tables its users hold.

    A cancel sets ``result.cancelled`` and returns the kinds found so far.
    """
    names = _HandlerNames(bv, arch)
    groups = _use_groups(uses)
    kinds: dict[int, str] = {}
    result.bump("handler routines", len(groups))
    for handler_rva in sorted(groups):
        if progress is not None and progress.cancelled:  # each one may decode up to 32 tables
            result.cancelled = True
            return kinds
        addr = base + handler_rva
        kind, how = _classify_handler(bv, image, base, pdata, handler_rva, groups[handler_rva], arch, names, progress)
        if kind == "unknown":
            result.bump("unrecognised handler routines")
            result.bump("unrecognised handlers", len(groups[handler_rva]))
            result.unrecognised.append(addr)
        else:
            result.bump(f"handler routines identified by {how}")
        kinds[handler_rva] = kind
    return kinds


def _collect_pe_pdata(bv: Any, options: Options, result: Recovery, progress: Progress) -> None:
    arch = _arch_name(bv)
    base = _image_base(bv)
    progress.update("Exception Flow: reading the image...")
    image = _image_bytes(bv, base, options.max_image_bytes)
    location = _exception_directory(bv, image, base)
    if location is None:
        result.note(
            f"This {arch} PE has no exception directory and no .pdata section, so no function registers an "
            "exception handler (or the headers and section table were stripped).",
            explains=True,
        )
        return
    start, size, where = location
    if where != "the .pdata section":
        result.note(f"Unwind data read from {where} at {base + start:#x}.")
    table = memoryview(image)[start : start + size]
    reader = _pdata_arm64 if arch == "aarch64" else _pdata_x64
    found = reader(image, table, start, options, result, progress, base)
    if found is None:
        result.cancelled = True
        return
    pdata, uses = found
    result.bump("functions with handlers", len(uses))
    kinds = _handler_kinds(bv, image, base, pdata, uses, arch, result, progress)
    if result.cancelled:
        return
    seh_source = "arm64-seh" if arch == "aarch64" else "x64-seh"
    namer = _type_namer(bv)
    msvc_namer = _msvc_type_namer(bv)
    seen: set[tuple[str, int, int]] = set()

    def owner(rva: int) -> int | None:
        value = pdata.owner(rva)
        return None if value is None else base + value

    for use in uses:
        if progress.cancelled:  # one table can take long to decode: poll on every one
            result.cancelled = True
            return
        if result.full:
            break
        kind = kinds[use.handler_rva]
        try:
            if kind == "seh":
                key = (kind, use.handler_data, 0)
                if key in seen:
                    continue
                seen.add(key)
                records = unwind_x64.parse_c_scope_table(image, use.handler_data)
                result.add(recover.regions_from_c_scope_table(records, base, base + use.primary, seh_source))
            elif kind in ("cxx3", "cxx4"):
                info_rva = ByteReader(image, use.handler_data).u32()
                key = (kind, info_rva, use.begin if kind == "cxx4" else 0)
                if key in seen:
                    continue
                seen.add(key)
                if kind == "cxx4":
                    info = cxx_eh.parse_funcinfo4(image, info_rva, function_start=use.begin)
                else:
                    info = cxx_eh.parse_funcinfo(image, info_rva, x64=True)
                regions = recover.regions_from_funcinfo(info, image_base=base, chunk_end=pdata.chunk_end, type_namer=msvc_namer)
                if options.include_cleanups:
                    regions += recover.regions_from_unwind_map(info, image_base=base, chunk_end=pdata.chunk_end)
                for region in regions:
                    region.function_addr = owner(region.start_addr - base)
                result.add(regions)
            elif kind == "gnu-seh":
                key = (kind, use.handler_data, 0)
                if key in seen:
                    continue
                seen.add(key)
                ctx = eh_frame.EncodingContext(address_size=8, data_addr=base, func_base=base + use.begin)
                lsda = eh_frame.parse_lsda(image, use.handler_data, ctx)
                result.bump("LSDAs")
                personality = _name_at(bv, base + use.handler_rva)
                result.add(recover.regions_from_lsda(
                    lsda, function_addr=base + use.primary, include_cleanups=options.include_cleanups, type_name=namer,
                    source="gnu-seh-lsda", personality=personality, truncated=lambda: _note_lsda_cut(result),
                ))  # fmt: skip
            elif kind == "gs":
                result.bump("GS-only handlers")
        except ParseError as exc:
            result.error(f"handler data of {base + use.begin:#x}: {_where(exc, base)}")
    if result.unrecognised:
        listed = ", ".join(f"{addr:#x}" for addr in result.unrecognised[:MAX_UNRECOGNISED_LISTED])
        more = "" if len(result.unrecognised) <= MAX_UNRECOGNISED_LISTED else f" and {len(result.unrecognised) - MAX_UNRECOGNISED_LISTED} more"
        result.note(
            f"{len(result.unrecognised)} handler routine(s) could not be identified by name, by what they call or by "
            f"their tables: {listed}{more}. If one is __C_specific_handler, __CxxFrameHandler3/4 or a "
            "__GSHandlerCheck_* routine, name it (or load the PDB) and run Recover again.",
            explains=True,
        )


# ----------------------------------------------------------------- x86 PE (SEH)


def _x86_targets(bv: Any) -> dict[int, str]:
    """Handler routines and helpers by name: their addresses, thunks and import slots."""
    targets: dict[int, str] = {}
    import_types = {
        getattr(bn.SymbolType, "ImportAddressSymbol", None),
        getattr(bn.SymbolType, "ImportedFunctionSymbol", None),
    }
    for symbol in _all_symbols(bv):
        kind = recover.classify_x86_handler_name(_symbol_name(symbol))
        if kind == "unknown":
            continue
        address = int(symbol.address)
        is_import = getattr(symbol, "type", None) in import_types
        try:
            refs = list(bv.get_code_refs(address)) if is_import or kind == "eh4_common" else []
        except Exception:
            refs = []
        if kind == "eh4_common":
            # The registered routine is the local _except_handler4 stub that calls this one.
            for ref in refs:
                function = _containing_function(bv, int(ref.address))
                start = int(function.start) if function is not None else None
                if start is None:
                    window = _read(bv, int(ref.address) - 0x40, 0x40)
                    start = infer.stub_start(window, int(ref.address) - 0x40, int(ref.address) - 1)
                if start is not None:
                    targets.setdefault(start, "eh4")
            continue
        targets[address] = kind
        for ref in refs:
            branch = recover.branch_target(_read(bv, ref.address, 6), ref.address, False)
            if branch == ("slot", address):
                targets[int(ref.address)] = kind
    return targets


def _code_ranges(bv: Any) -> list[tuple[int, int]]:
    ranges = []
    try:
        segments = list(bv.segments)
    except Exception:
        segments = []
    for segment in segments:
        if getattr(segment, "executable", False):
            ranges.append((int(segment.start), int(segment.end)))
    return sorted(ranges)


_PUSH_CALL = re.compile(rb"(?=\x68.{4}\xe8(.{4}))", re.DOTALL)
_PUSH_CALL_REACH = 9  # the longest match (10 bytes) minus one: see recover.windowed_matches
MAX_PROLOG_CALLEES = 1 << 18  # distinct push/call targets counted before the least-called half is dropped
MAX_PROLOG_CANDIDATES = 4096  # most-called targets checked for the helper's code


def _push_call_counts(codes: list[tuple[int, bytes]], cancelled: Callable[[], bool] | None = None) -> dict[int, int] | None:
    """How often each ``push imm32; call rel32`` target is called (``None`` on a cancel).

    A helper is called by every function that uses it: when more than
    :data:`MAX_PROLOG_CALLEES` distinct targets are counted, those called no
    more often than the median are dropped (at least half of them), so code
    made of such pairs cannot grow the table with its size.
    """
    callees: dict[int, int] = {}
    for start, code in codes:
        for match in recover.windowed_matches(_PUSH_CALL, code, _PUSH_CALL_REACH, cancelled=cancelled):
            target = (start + match.start() + 10 + int.from_bytes(match.group(1), "little", signed=True)) & 0xFFFFFFFF
            callees[target] = callees.get(target, 0) + 1
            if len(callees) > MAX_PROLOG_CALLEES:
                floor = sorted(callees.values())[len(callees) // 2]
                callees = {value: count for value, count in callees.items() if count > floor}
        if cancelled is not None and cancelled():
            return None
    return callees


def _prolog_helpers(
    bv: Any, codes: list[tuple[int, bytes]], targets: dict[int, str], cancelled: Callable[[], bool] | None = None
) -> set[int]:
    """Unnamed ``__SEH_prolog4``-style helpers (and the handlers they push), found by their code."""
    callees = _push_call_counts(codes, cancelled)
    if callees is None:
        return set()
    found: set[int] = set()
    # nlargest is sorted(..., reverse=True)[:n] (ties keep their first-seen order) without sorting every target
    for callee in heapq.nlargest(MAX_PROLOG_CANDIDATES, callees, key=callees.__getitem__):
        if callee in targets:
            continue
        handler = infer.seh_prolog_handler(_read(bv, callee, 12))
        if handler is not None and _is_code(bv, handler):
            found.update((callee, handler))
    return found


def _safeseh_candidates(bv: Any, image: bytearray, base: int, result: Recovery) -> set[int]:
    headers = _pe_headers(image)
    if headers is None:
        return set()
    try:
        handlers = pe.parse_safeseh_table(image, headers, image_base=base)
    except ParseError as exc:
        result.error(f"SafeSEH table: {_where(exc, base)}")
        return set()
    if not handlers:
        return set()
    result.bump("x86 SafeSEH handlers", len(handlers))
    return {base + rva for rva in handlers}


def _decoded_lengths(block: Any, code: bytes, arch: Any) -> list[tuple[int, int]] | None:
    """``(address, length)`` of a block's instructions from ``arch.get_instruction_info`` over ``code``.

    ``code`` holds the block's bytes from its start.  The bytes are decoded as
    the block's own iteration decodes them (at most ``max_instr_length`` bytes,
    never past the block's end) but no disassembly text is rendered.  ``None``
    when the architecture has no such method or any instruction cannot be
    decoded (the caller then iterates the block).
    """
    info_of = getattr(arch, "get_instruction_info", None)
    if not callable(info_of):
        return None
    try:
        start, end = int(block.start), int(block.end)
        limit = int(getattr(arch, "max_instr_length", 16) or 16)
    except Exception:
        return None
    limit = limit if limit > 0 else 16
    out: list[tuple[int, int]] = []
    address = start
    while address < end:
        offset = address - start
        data = bytes(code[offset : offset + min(limit, end - address)])
        if not data:
            return None
        try:
            info = info_of(data, address)
        except Exception:
            return None
        length = getattr(info, "length", None) if info is not None else None
        if not isinstance(length, int) or isinstance(length, bool) or length <= 0:
            return None
        out.append((address, length))
        address += length
    return out


def _block_arch(bv: Any, function: Any, block: Any) -> Any:
    for owner in (block, function, bv):
        try:
            arch = owner.arch
        except Exception:
            continue
        if arch is not None:
            return arch
    return None


def _instructions(block: Any, code: bytes | None = None, arch: Any = None) -> Iterator[tuple[int, int]]:
    """``(address, length)`` of the instructions of a disassembly basic block.

    With the block's bytes and its architecture the lengths come from
    :func:`_decoded_lengths`; otherwise (or when that fails) from iterating the
    block, which renders the disassembly text of every instruction.
    """
    if code is not None and arch is not None:
        decoded = _decoded_lengths(block, code, arch)
        if decoded is not None:
            yield from decoded
            return
    address = int(block.start)
    try:
        items = list(block)
    except Exception:
        items = []
    for item in items:
        try:
            length = int(item[1])
        except Exception:
            return
        if length <= 0:
            return
        yield address, length
        address += length


def _register_constant(function: Any, addr: int, register: str) -> int | None:
    try:
        value = function.get_reg_value_at(addr, register)
    except Exception:
        return None
    kind = getattr(getattr(value, "type", None), "name", str(getattr(value, "type", "")))
    if "ConstantValue" not in str(kind) and "ConstantPointerValue" not in str(kind):
        return None
    try:
        number = int(value.value)
    except Exception:
        return None
    return number - (1 << 32) if number & 0x80000000 and number < (1 << 32) else number


def _x86_state_runs(
    bv: Any, function: Any, initial: int, cancelled: Callable[[], bool] | None = None
) -> list[tuple[int, int, int]]:
    """Runs of the EH state at ``[ebp-4]`` across ``function``'s basic blocks (empty when unknown).

    ``cancelled`` is polled every :data:`STATE_BLOCK_POLL` blocks; a cancel returns ``[]``.
    """
    try:
        blocks = list(function.basic_blocks)
    except Exception:
        return []
    if not blocks or len(blocks) > flow.MAX_BLOCKS:
        return []
    abstract = []
    any_store = False
    for index, block in enumerate(blocks):
        if cancelled is not None and index % STATE_BLOCK_POLL == 0 and cancelled():
            return []
        stores = []
        start = int(block.start)
        code = _read(bv, start, int(block.end) - start)
        for addr, length in _instructions(block, code, _block_arch(bv, function, block)):
            decoded = flow.decode_state_store(code[addr - start : addr - start + length])
            if decoded is None:
                continue
            how, value = decoded
            if how == "reg":
                value = _register_constant(function, addr, str(value))
                if value is None:
                    continue
            stores.append(flow.StateStore(addr, length, int(value)))
        any_store = any_store or bool(stores)
        try:
            successors = tuple(int(edge.target.start) for edge in block.outgoing_edges)
        except Exception:
            successors = ()
        abstract.append(flow.Block(int(block.start), int(block.end), successors, tuple(stores)))
    if not any_store:
        return []
    return flow.propagate_states(abstract, int(function.start), initial)


def _trim_to_levels(entries: list[seh_x86.ScopeEntry], runs: list[tuple[int, int, int]], image: bytearray, position: int,
                    kind: str, is_code: Callable[[int], bool]) -> list[seh_x86.ScopeEntry]:  # fmt: skip
    """Use the highest try level the code stores to settle the scope table's length."""
    levels = [state for _, _, state in runs if state >= 0]
    if not levels:
        return entries
    count = max(levels) + 1
    if count <= len(entries):
        return entries[:count]
    try:
        if kind == "eh4":
            return seh_x86.parse_eh4_scopetable(image, position, count=count, is_code=is_code).entries
        return seh_x86.parse_scopetable3(image, position, count=count, is_code=is_code)
    except ParseError:
        return entries


def _funcinfo_at(image: bytearray, base: int) -> Callable[[int], bool]:
    def check(address: int) -> bool:
        position = address - base
        if not 0 <= position <= len(image) - 4:
            return False
        return int.from_bytes(image[position : position + 4], "little") & 0x1FFFFFFF in (
            cxx_eh.EH_MAGIC_NUMBER1, cxx_eh.EH_MAGIC_NUMBER2, cxx_eh.EH_MAGIC_NUMBER3,
        )  # fmt: skip

    return check


def _x86_sites(bv: Any, image: bytearray, base: int, result: Recovery, progress: Progress) -> tuple[list[recover.X86Site], list[tuple[int, bytes]]] | None:
    targets = _x86_targets(bv)
    result.bump("x86 handler routines", len(targets))
    codes = []
    for start, end in _code_ranges(bv):
        code = bytes(image[start - base : end - base]) if start >= base else _read(bv, start, end - start)
        codes.append((start, code))
    candidates = _safeseh_candidates(bv, image, base, result) - set(targets)
    cancelled = lambda: progress.cancelled  # noqa: E731
    candidates |= _prolog_helpers(bv, codes, targets, cancelled)
    if progress.cancelled:
        return None
    funcinfo_at = _funcinfo_at(image, base)
    sites: list[recover.X86Site] = []
    cap = recover.MAX_X86_SITES
    for index, (start, code) in enumerate(codes):
        progress.update(f"Exception Flow: scanning code segment {index + 1}/{len(codes)}")
        if progress.cancelled:
            return None
        room = cap - len(sites)
        found = recover.scan_x86_sites(code, start, targets, max_sites=room, candidates=candidates, funcinfo_at=funcinfo_at,
                                       cancelled=cancelled)  # fmt: skip
        if progress.cancelled:
            return None
        sites += found
        if len(found) >= room:  # the limit holds for all segments together
            result.capped("x86 EH table registrations", cap)
            break
    if not targets and not candidates and not sites:
        result.note(
            "No _except_handler3/4, __SEH_prolog4 or __CxxFrameHandler3 routine was found by name, no SafeSEH table "
            "lists one and no code registers one; this x86 image may use no SEH or C++ EH. If it does, name the "
            "handler routine (or load the PDB) and run Recover again.",
            explains=True,
        )
    return sites, codes


def _stub_owners(
    sites: list[recover.X86Site], codes: list[tuple[int, bytes]], cancelled: Callable[[], bool] | None = None
) -> dict[int, int]:
    """For each C++ site (the ``mov eax, FuncInfo`` of an ``__ehhandler$`` stub), where the stub is registered.

    An x86 C++ function only pushes the address of its stub; the stub loads
    the FuncInfo.  The value is the address of the instruction that pushes the
    stub, which lies in the function the FuncInfo belongs to.  A stub starts at
    most 96 bytes before its ``mov``; a cancel returns what was found so far.
    """
    cxx = sorted({site.site for site in sites if site.kind == "cxx3"})
    if not cxx:
        return {}

    def near_stub(value: int) -> bool:  # some C++ site lies 0-96 bytes after value
        index = bisect.bisect_left(cxx, value)
        return index < len(cxx) and cxx[index] - value <= 96

    stub_refs: dict[int, list[int]] = {}
    for start, code in codes:
        if cancelled is not None and cancelled():
            break
        for value, users in recover.immediate_sites(code, start, accept=near_stub, cancelled=cancelled, stub_reach=96).items():
            stub_refs.setdefault(value, []).extend(users)
    owners: dict[int, int] = {}
    for site in sites:
        if site.kind == "cxx3":
            owner = recover.stub_owner(stub_refs, site.site)
            if owner is not None:
                owners[site.site] = owner
    return owners


def _collect_pe_x86(bv: Any, options: Options, result: Recovery, progress: Progress) -> None:
    base = _image_base(bv)
    progress.update("Exception Flow: reading the image...")
    image = _image_bytes(bv, base, options.max_image_bytes)
    found = _x86_sites(bv, image, base, result, progress)
    if found is None:
        result.cancelled = True
        return
    sites, codes = found
    owners = _stub_owners(sites, codes, lambda: progress.cancelled)
    if progress.cancelled:
        result.cancelled = True
        return
    if len(sites) > options.max_entries:
        result.capped("x86 EH table registrations", options.max_entries, len(sites))
    seen: set[tuple[str, int]] = set()
    is_code = lambda address: _is_code(bv, address)  # noqa: E731
    namer = _msvc_type_namer(bv)
    runs_cache: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    cancelled = lambda: progress.cancelled  # noqa: E731

    def runs_of(function: Any, initial: int) -> list[tuple[int, int, int]]:
        key = (int(function.start), initial)
        if key not in runs_cache:
            runs = _x86_state_runs(bv, function, initial, cancelled) if options.analyse_code else []
            if progress.cancelled:  # the runs of a cancelled analysis may be partial: never use them
                raise _Cancelled
            runs_cache[key] = runs
            if runs_cache[key]:
                result.bump("x86 functions with state ranges")
        return runs_cache[key]

    unmatched: list[int] = []
    try:  # a cancel inside the state analysis of one function stops the whole loop
        for count, site in enumerate(sites[: options.max_entries]):
            if count % 512 == 0:
                progress.update(f"Exception Flow: x86 tables {count}/{len(sites)}")
                if progress.cancelled:
                    result.cancelled = True
                    return
            if result.full:
                break
            if (site.kind, site.table) in seen:
                continue
            seen.add((site.kind, site.table))
            try:
                if site.kind == "cxx3":
                    info = cxx_eh.parse_funcinfo(image, site.table - base, x64=False, base=base)
                    owner_site = owners.get(site.site)
                    function = _containing_function(bv, owner_site) if owner_site is not None else None
                    if function is None:
                        result.error(f"FuncInfo {site.table:#x}: no function registers the handler stub at {site.site:#x}")
                        continue
                    bounds = _function_range(function)
                    runs = runs_of(function, -1)
                    result.add(recover.regions_from_funcinfo(
                        info, image_base=0, function_addr=int(function.start), function_range=bounds, state_runs=runs,
                        type_namer=namer,
                    ))  # fmt: skip
                    if options.include_cleanups:
                        result.add(recover.regions_from_unwind_map(
                            info, image_base=0, function_addr=int(function.start), function_range=bounds, state_runs=runs
                        ))  # fmt: skip
                    continue
                kind = site.kind
                if kind == "seh":
                    guessed = seh_x86.guess_scope_table_kind(image, site.table - base, is_code=is_code)
                    if guessed is None:  # the pattern matched, but what it pushes is no scope table
                        result.bump("x86 registrations without a scope table")
                        unmatched.append(site.site)
                        continue
                    kind = guessed
                if kind == "eh4":
                    entries = seh_x86.parse_eh4_scopetable(image, site.table - base, is_code=is_code).entries
                else:
                    entries = seh_x86.parse_scopetable3(image, site.table - base, is_code=is_code)
                source = "x86-eh4" if kind == "eh4" else "x86-eh3"
                if not entries:
                    result.error(f"scope table {site.table:#x}: no plausible entries")
                    continue
                function = _containing_function(bv, site.site)
                if function is None:
                    result.bump("unattributed scope tables")
                    result.add(recover.regions_from_scope_entries(entries, site.site, site.site, source, unattributed=True))
                    continue
                bounds = _function_range(function)
                runs = runs_of(function, -2 if kind == "eh4" else -1)
                entries = _trim_to_levels(entries, runs, image, site.table - base, kind, is_code)
                result.add(recover.regions_from_scope_entries(
                    entries, bounds[0], bounds[1], source, runs=runs, function_addr=int(function.start)
                ))  # fmt: skip
            except ParseError as exc:
                result.error(f"{site.kind} table {site.table:#x} (used at {site.site:#x}): {_where(exc, base)}")
    except _Cancelled:
        result.cancelled = True
        return
    if unmatched:
        listed = ", ".join(f"{addr:#x}" for addr in unmatched[:MAX_UNRECOGNISED_LISTED])
        result.note(
            f"{len(unmatched)} SEH registration(s) push something that is neither an EH3 nor an EH4 scope table "
            f"(at {listed}); they were skipped.",
            warn=True,
        )
    approximate = sum(1 for region in result.regions if region.approximate)
    if approximate:
        result.note(
            f"{approximate} x86 region(s) cover their whole function: the tables store no ranges and the try-level "
            "stores in the code could not be followed (let analysis finish, then run Recover again)."
        )


# ------------------------------------------------------------- DWARF (.eh_frame)


def _symbol_address(bv: Any, name: str) -> int | None:
    try:
        symbols = list(bv.get_symbols_by_name(name))
    except Exception:
        symbols = []
    return int(symbols[0].address) if symbols else None


def _data_base(bv: Any) -> tuple[int | None, str]:
    """The ``DW_EH_PE_datarel`` base: the GOT the runtime uses (``_GLOBAL_OFFSET_TABLE_``/``DT_PLTGOT``)."""
    address = _symbol_address(bv, "_GLOBAL_OFFSET_TABLE_")
    if address is not None:
        return address, "_GLOBAL_OFFSET_TABLE_"
    header = _elf_header(bv)
    dynamic = header.find(elf.PT_DYNAMIC) if header is not None else None
    if dynamic is not None and header is not None:
        try:
            raw = _read(bv, dynamic.vaddr, min(dynamic.memsz, DYNAMIC_READ))  # memsz comes from the file
            entries = elf.parse_dynamic(raw, is64=header.is64, big_endian=header.big_endian)
        except ParseError:
            entries = []
        value = next((value for tag, value in entries if tag == elf.DT_PLTGOT), None)
        if value:
            return value, "DT_PLTGOT"
    for name in (".got.plt", ".got", "__got"):
        section = _find_section(bv, name) if name != ".got.plt" else _sections(bv).get(".got.plt")
        if section is not None:
            return int(section.start), name
    return None, "none"


def _encoding_context(bv: Any, data_addr: int, func_base: int | None = None) -> eh_frame.EncodingContext:
    text = _find_section(bv, ".text", "__text")
    data_base, _ = _data_base(bv)
    return eh_frame.EncodingContext(
        address_size=_address_size(bv),
        big_endian=_big_endian(bv),
        data_addr=data_addr,
        text_base=int(text.start) if text is not None else None,
        data_base=data_base,
        func_base=func_base,
    )


def _note_bases(bv: Any, result: Recovery) -> None:
    text = _find_section(bv, ".text", "__text")
    data_base, how = _data_base(bv)
    text_part = f"{int(text.start):#x} (.text)" if text is not None else "unknown"
    data_part = f"{data_base:#x} ({how})" if data_base is not None else "unknown"
    result.note(f"DWARF pointer bases: textrel {text_part}, datarel {data_part}.")


SECTION_CACHE_BUDGET = 2
"""The sections one :class:`_SectionCache` keeps hold at most this many times its per-section limit."""


class _SectionCache:
    """Reads (once) the section that holds an LSDA or ``.ARM.extab`` entry.

    A section larger than ``limit`` (its size comes from the file) is not read
    whole: a bounded window at the address is read instead, every time.  The
    sections kept hold at most :data:`SECTION_CACHE_BUDGET` times ``limit``
    bytes in all: the least recently used ones are dropped (and read again when
    needed), so many large sections cannot pile up in memory, while two large
    sections used in turn are still read only once.
    """

    def __init__(self, bv: Any, limit: int = DEFAULT_MAX_IMAGE) -> None:
        self.bv = bv
        self.limit = limit
        self.budget = SECTION_CACHE_BUDGET * limit
        self.cache: dict[int, tuple[int, bytes]] = {}  # least recently used first
        self.held = 0

    def _section(self, addr: int) -> Any | None:
        try:
            sections = list(self.bv.get_sections_at(addr))
        except Exception:
            sections = []
        return min(sections, key=lambda s: int(s.start)) if sections else None

    def start_of(self, addr: int) -> int:
        """Where the data :meth:`window` returns for ``addr`` starts (nothing is read)."""
        section = self._section(addr)
        if section is None or int(section.length) > self.limit:
            return addr
        return int(section.start)

    def window(self, addr: int) -> tuple[int, bytes]:
        """``(start, data)`` of the section holding ``addr`` (or a bounded window)."""
        section = self._section(addr)
        if section is None:
            return addr, _read(self.bv, addr, LSDA_WINDOW)
        if int(section.length) > self.limit:
            return addr, _read(self.bv, addr, min(16 * LSDA_WINDOW, self.limit))
        start = int(section.start)
        entry = self.cache.pop(start, None)
        if entry is None:
            entry = (start, _read(self.bv, start, int(section.length)))
            self.held += len(entry[1])
            while self.cache and self.held > self.budget:
                self.held -= len(self.cache.pop(next(iter(self.cache)))[1])
        self.cache[start] = entry
        return entry


def _demangle_type(bv: Any, mangled: str) -> str | None:
    """``N3foo3BarE`` -> ``foo::Bar``, with Binary Ninja's demangler when it is there."""
    demangle = getattr(bn, "demangle_gnu3", None)
    if demangle is not None:
        try:
            result = demangle(bv.arch, "_ZTS" + mangled.lstrip("*"))
            name = result[1] if isinstance(result, tuple) else getattr(result, "name", None)
            text = "::".join(str(part) for part in name) if isinstance(name, (list, tuple)) else str(name or "")
            for prefix in ("typeinfo name for ", "typeinfo for "):
                if text.startswith(prefix):
                    return text[len(prefix) :]
        except Exception:
            pass
    return itanium_type_name(mangled)


def _type_namer(bv: Any) -> Callable[[int, bool], str | None]:
    size = _address_size(bv)
    order = "big" if _big_endian(bv) else "little"
    cache: dict[tuple[int, bool], str | None] = {}

    def clean(name: str | None) -> str | None:
        if not name:
            return None
        for prefix in ("typeinfo for ", "DW.ref.", ".refptr.", "__imp_"):
            if name.startswith(prefix):
                name = name[len(prefix) :]
        if name.startswith("__ZTI"):  # Mach-O symbols carry an extra leading underscore
            name = name[1:]
        if name.startswith("_ZTI"):
            return _demangle_type(bv, name[4:]) or name
        return name or None

    def pointer(addr: int) -> int:
        raw = _read(bv, addr, size)
        return int.from_bytes(raw, order) if len(raw) == size else 0

    def type_info_name(addr: int) -> str | None:
        """Name from the object: ``std::type_info::__name`` is the second word."""
        text_addr = pointer(addr + size)
        if not text_addr:
            return None
        raw = _read(bv, text_addr, 512)
        end = raw.find(b"\x00")
        if end <= 0:
            return None
        try:
            mangled = raw[:end].decode("ascii")
        except UnicodeDecodeError:
            return None
        return _demangle_type(bv, mangled) or mangled.lstrip("*")

    def relocation_name(addr: int) -> str | None:
        try:
            relocations = list(bv.relocations_at(addr))
        except Exception:
            return None
        for relocation in relocations:
            symbol = getattr(relocation, "symbol", None)
            if symbol is not None:
                return clean(_symbol_name(symbol))
        return None

    def lookup(value: int, indirect: bool) -> str | None:
        if indirect:
            target = pointer(value)
            if target:
                name = clean(_name_at(bv, target)) or type_info_name(target)
                if name:
                    return name
            else:
                name = relocation_name(value)
                if name:
                    return name
        return clean(_name_at(bv, value)) or (type_info_name(value) if not indirect else None)

    def namer(value: int, indirect: bool) -> str | None:
        key = (value, indirect)
        if key not in cache:
            cache[key] = lookup(value, indirect)
        return cache[key]

    return namer


def _personality_name(bv: Any, value: int | None, indirect: bool) -> str | None:
    if value is None:
        return None
    if indirect:
        raw = _read(bv, value, _address_size(bv))
        target = int.from_bytes(raw, "big" if _big_endian(bv) else "little") if raw else 0
        name = _name_at(bv, target) if target else None
        if name:
            return name
        name = _name_at(bv, value)
        return name[len("DW.ref.") :] if name and name.startswith("DW.ref.") else name
    return _name_at(bv, value)


def _arch_family(bv: Any) -> str:
    name = _arch_name(bv)
    if name in _ARM32:
        return "arm"
    return name


def _full_register(bv: Any, name: str) -> str:
    try:
        return str(bv.arch.regs[name].full_width_reg)
    except Exception:
        return name


def _operation(instruction: Any) -> str:
    operation = getattr(instruction, "operation", None)
    return str(getattr(operation, "name", operation) or "")


def _pad_blocks(bv: Any, function: Any) -> list[flow.PadBlock]:
    """The function's LLIL as :class:`~.core.flow.PadBlock` values."""
    try:
        il = function.llil
    except Exception:
        il = None
    if il is None:
        return []
    family = _arch_family(bv)
    clobbered = tuple(_full_register(bv, name) for name in _CALLER_SAVED.get(family, ()))

    def address_of(index: int) -> int | None:
        try:
            return int(il[index].address)
        except Exception:
            return None

    blocks = []
    try:
        il_blocks = list(il.basic_blocks)
    except Exception:
        return []
    for block in il_blocks[: flow.MAX_BLOCKS]:
        try:
            instructions = list(block)
        except Exception:
            continue
        if not instructions:
            continue
        ops: list[tuple] = []
        branch = None
        for instruction in instructions:
            operation = _operation(instruction)
            try:
                if operation == "LLIL_SET_REG":
                    dest = _full_register(bv, str(instruction.dest))
                    source = instruction.src
                    if _operation(source) == "LLIL_REG":
                        ops.append(("copy", dest, _full_register(bv, str(source.src))))
                    else:
                        ops.append(("clobber", dest))
                elif operation in ("LLIL_CALL", "LLIL_TAILCALL", "LLIL_CALL_STACK_ADJUST"):
                    target = instruction.dest
                    if _operation(target) in ("LLIL_CONST_PTR", "LLIL_CONST", "LLIL_EXTERN_PTR"):
                        ops.append(("call", int(target.constant)))
                    ops += [("clobber", name) for name in clobbered]
                elif operation == "LLIL_IF":
                    condition = instruction.condition
                    kind = _operation(condition)
                    if kind in ("LLIL_CMP_E", "LLIL_CMP_NE"):
                        left, right = condition.left, condition.right
                        if _operation(right) == "LLIL_REG" and _operation(left) in ("LLIL_CONST", "LLIL_CONST_PTR"):
                            left, right = right, left
                        if _operation(left) == "LLIL_REG" and _operation(right) in ("LLIL_CONST", "LLIL_CONST_PTR"):
                            when_true, when_false = address_of(instruction.true), address_of(instruction.false)
                            if when_true is not None and when_false is not None:
                                branch = (_full_register(bv, str(left.src)), int(right.constant), kind == "LLIL_CMP_E",
                                          when_true, when_false)  # fmt: skip
            except Exception:
                continue
        successors: list[int] = []
        try:
            for edge in block.outgoing_edges:
                target = address_of(int(edge.target.start))
                if target is not None:
                    successors.append(target)
        except Exception:
            pass
        blocks.append(flow.PadBlock(int(instructions[0].address), tuple(ops), tuple(successors), branch))
    return blocks


class _CatchLocator:
    """Finds the catch block behind each DWARF landing pad, per function (cached)."""

    def __init__(self, bv: Any, enabled: bool, progress: Progress | None = None) -> None:
        self.bv = bv
        self.enabled = enabled and _arch_family(bv) in ("x86_64", "x86", "aarch64", "arm")
        self.progress = progress or Progress()
        self.blocks: dict[int, dict[int, flow.PadBlock]] = {}  # function start -> {block start: block}, built once
        self.names: dict[int, bool] = {}
        family = _arch_family(bv)
        self.selector = _full_register(bv, _SELECTOR.get(family, "r1"))
        self.missing = 0

    def is_begin_catch(self, addr: int) -> bool:
        if addr not in self.names:
            self.names[addr] = recover.normalize_symbol_name(_name_at(self.bv, addr)) in _BEGIN_CATCH
        return self.names[addr]

    def locate(self, filters: set[int], site_pad: int) -> dict[int, int]:
        """Catch block of each type filter (``filters``: those of the call sites that land at ``site_pad``)."""
        if not self.enabled or not filters:
            return {}
        functions = _functions_containing(self.bv, site_pad)
        if not functions:
            self.missing += 1
            return {}
        for function in functions:
            start = int(function.start)
            if start not in self.blocks:
                self.blocks[start] = flow.index_pad_blocks(_pad_blocks(self.bv, function))
            found = flow.locate_catch_blocks(self.blocks[start], site_pad, self.selector, filters, self.is_begin_catch)
            if found:
                return found
        return {}


def _lsda_regions(
    bv: Any,
    lsda: eh_frame.LSDA,
    function_addr: int,
    options: Options,
    result: Recovery,
    namer: Callable[[int, bool], str | None],
    locator: _CatchLocator,
    source: str,
    personality: str | None,
) -> None:
    blocks: dict[tuple[int, int] | int, int] = {}  # (landing pad, type filter) -> catch block: pads differ per call site
    filters_by_pad: dict[int, set[int]] = {}
    if locator.enabled:
        for site in lsda.call_sites:  # one pass: the type filters of the call sites landing at each pad
            if site.landing_pad_addr is None:
                continue
            filters = filters_by_pad.setdefault(site.landing_pad_addr, set())
            filters.update(action.type_filter for action in lsda.actions_for(site) if action.type_filter > 0)
    pads = sorted(filters_by_pad)
    if len(pads) > MAX_LOCATED_PADS:
        result.capped("landing pads of an LSDA searched for catch blocks", MAX_LOCATED_PADS, len(pads))
    for index, pad in enumerate(pads[:MAX_LOCATED_PADS]):
        if index % 64 == 0 and locator.progress.cancelled:  # one LSDA can list many pads: poll inside it
            result.cancelled = True
            return
        for type_filter, address in locator.locate(filters_by_pad[pad], pad).items():
            if address != pad:
                blocks[(pad, type_filter)] = address
                result.bump("catch blocks located")
    regions = recover.regions_from_lsda(
        lsda, function_addr=function_addr, include_cleanups=options.include_cleanups, type_name=namer, source=source,
        personality=personality, catch_blocks=blocks or None, truncated=lambda: _note_lsda_cut(result),
    )  # fmt: skip
    result.add(regions)


def _note_lsda_cut(result: Recovery) -> None:
    result.bump("LSDAs cut at the handler limit")
    result.note(f"Only the first {recover.MAX_LSDA_HANDLERS} handlers of each LSDA were examined (limit).", warn=True)


def _personality_ok(name: str | None, where: str, result: Recovery) -> bool:
    if recover.classify_personality(name) == "incompatible":
        result.bump("LSDAs with an incompatible personality")
        result.note(f"LSDAs interpreted by {name} use a different layout and were skipped (first at {where}).", explains=True)
        return False
    return True


def _eh_frame_data(
    bv: Any, result: Recovery | None, options: Options
) -> tuple[int, bytes, eh_frame.EhFrameHdr | None] | None:
    """``(address, bytes, header)`` of ``.eh_frame``, found by section or through ``.eh_frame_hdr``.

    Sizes above ``options.max_image_bytes`` are not read: an error in
    ``result``, or :class:`ImageTooLarge` without one.
    """
    sink = result if result is not None else Recovery()
    limit = options.max_image_bytes
    hdr = None
    hdr_addr = None
    hdr_section = _find_section(bv, ".eh_frame_hdr")
    if hdr_section is not None:
        hdr_addr, hdr_size = int(hdr_section.start), int(hdr_section.length)
    else:
        header = _elf_header(bv)
        segment = header.find(elf.PT_GNU_EH_FRAME) if header is not None else None
        if segment is not None:
            hdr_addr, hdr_size = segment.vaddr, segment.memsz
    if hdr_addr is not None:
        raw = _read_capped(bv, hdr_addr, hdr_size, limit, ".eh_frame_hdr", result)
        if raw is not None:
            try:
                hdr = eh_frame.parse_eh_frame_hdr(raw, _encoding_context(bv, hdr_addr))
            except ParseError as exc:
                sink.error(f".eh_frame_hdr at {hdr_addr:#x}: {_where(exc, hdr_addr)}")
    section = _eh_frame_section(bv)
    if section is not None:
        data = _read_capped(bv, int(section.start), int(section.length), limit, ".eh_frame", result)
        return None if data is None else (int(section.start), data, hdr)
    if hdr is None:
        return None
    try:
        segment = bv.get_segment_at(hdr.eh_frame_ptr)
        end = int(segment.end) if segment is not None else hdr.eh_frame_ptr + LSDA_WINDOW
    except Exception:
        end = hdr.eh_frame_ptr + LSDA_WINDOW
    data = _read_capped(bv, hdr.eh_frame_ptr, end - hdr.eh_frame_ptr, limit, ".eh_frame", result)
    if data is None:
        return None
    sink.note(f".eh_frame located through .eh_frame_hdr at {hdr.eh_frame_ptr:#x} (the file has no section headers).")
    return hdr.eh_frame_ptr, data, hdr


class _Problems:
    """The first :data:`MAX_ERRORS` problems of one parse and how many there were, in bounded memory."""

    def __init__(self) -> None:
        self.kept: list[str] = []
        self.count = 0

    def add(self, text: str) -> None:
        self.count += 1
        if len(self.kept) < MAX_ERRORS:
            self.kept.append(text)

    def report(self, result: Recovery) -> None:
        for text in self.kept:
            result.error(text)
        if self.count > len(self.kept):
            result.bump("problems", self.count - len(self.kept))


def _collect_eh_frame(bv: Any, options: Options, result: Recovery, progress: Progress, seen: set[int]) -> None:
    located = _eh_frame_data(bv, result, options)
    if located is None:
        return
    start, data, hdr = located
    ctx = _encoding_context(bv, start)
    _note_bases(bv, result)
    stop = lambda: progress.cancelled  # noqa: E731
    # Problems go to a bounded sink: a section of a million bad records must not keep a million errors.
    problems = _Problems()
    parsed = eh_frame.parse_eh_frame_section(
        data, start, address_size=ctx.address_size, big_endian=ctx.big_endian, text_base=ctx.text_base,
        data_base=ctx.data_base, should_stop=stop, max_records=eh_frame.MAX_RECORDS, cap_records=True,
        on_error=lambda problem: problems.add(f".eh_frame record at {start + problem.offset:#x}: {problem.message}"),
    )  # fmt: skip
    if parsed.cancelled:
        result.cancelled = True
        return
    fdes = list(parsed.fdes)
    problems.report(result)
    if parsed.capped:
        result.capped(".eh_frame records", eh_frame.MAX_RECORDS)
    if hdr is not None:
        known = {start + fde.offset for fde in fdes}
        offsets = [fde_addr - start for _, fde_addr in hdr.table
                   if fde_addr not in known and 0 <= fde_addr - start < len(data)]  # fmt: skip
        problems = _Problems()
        listed, _ = eh_frame.parse_fdes(
            data, offsets, ctx, should_stop=stop,
            on_error=lambda offset, exc: problems.add(f"FDE {start + offset:#x} (listed in .eh_frame_hdr): {_where(exc, start)}"),
        )  # fmt: skip
        if progress.cancelled:
            result.cancelled = True
            return
        fdes += listed
        if listed:
            result.bump("FDEs from .eh_frame_hdr", len(listed))
        problems.report(result)
    result.bump("FDEs", len(fdes))
    if len(fdes) > options.max_entries:
        result.capped("FDEs", options.max_entries, len(fdes))
    windows = _SectionCache(bv, options.max_image_bytes)
    namer = _type_namer(bv)
    locator = _CatchLocator(bv, options.analyse_code, progress)
    for index, fde in enumerate(fdes[: options.max_entries]):
        if index % 2048 == 0:
            progress.update(f"Exception Flow: FDE {index}/{len(fdes)}")
        if progress.cancelled:  # one LSDA can take long: poll on every one
            result.cancelled = True
            return
        if result.full:
            break
        if fde.lsda_ptr is None or fde.lsda_ptr in seen:
            continue
        seen.add(fde.lsda_ptr)
        result.bump("LSDAs")
        personality = _personality_name(bv, fde.cie.personality, bool(fde.cie.personality_encoding & 0x80))
        if not _personality_ok(personality, f"{fde.lsda_ptr:#x}", result):
            continue
        window_start, window = windows.window(fde.lsda_ptr)
        try:
            lsda = eh_frame.parse_lsda(
                window, fde.lsda_ptr - window_start, ctx.replace(data_addr=window_start, func_base=fde.initial_loc)
            )
            _lsda_regions(bv, lsda, fde.initial_loc, options, result, namer, locator, "dwarf-lsda", personality)
        except ParseError as exc:
            result.error(f"LSDA {fde.lsda_ptr:#x} of {fde.initial_loc:#x}: {_where(exc, window_start)}")
            continue
    _note_locator(locator, result)


def _note_locator(locator: _CatchLocator, result: Recovery) -> None:
    if locator.missing:
        result.note(
            f"{locator.missing} landing pad(s) are not inside any analysed function, so their catch blocks were not "
            "located; with 'Make Handlers Reachable' on they become functions, so run Recover again afterwards."
        )


def _collect_compact_unwind(bv: Any, options: Options, result: Recovery, progress: Progress, seen: set[int]) -> None:
    section = _find_section(bv, "__unwind_info")
    if section is None:
        return
    base = _image_base(bv)
    start = int(section.start)
    raw = _read_capped(bv, start, int(section.length), options.max_image_bytes, "__unwind_info", result)
    if raw is None:
        return
    try:
        info = compact_unwind.parse_unwind_info(raw, cancelled=lambda: progress.cancelled)
    except ParseError as exc:
        result.error(f"__unwind_info: {_where(exc, start)}")
        return
    if progress.cancelled:
        result.cancelled = True
        return
    result.bump("compact unwind entries", len(info.entries))
    if len(info.lsdas) > options.max_entries:
        result.capped("compact unwind LSDAs", options.max_entries, len(info.lsdas))
    ctx = _encoding_context(bv, start)
    windows = _SectionCache(bv, options.max_image_bytes)
    namer = _type_namer(bv)
    locator = _CatchLocator(bv, options.analyse_code, progress)
    for index, entry in enumerate(info.lsdas[: options.max_entries]):
        if index % 2048 == 0:
            progress.update(f"Exception Flow: compact unwind LSDA {index}/{len(info.lsdas)}")
        if progress.cancelled:  # one LSDA can take long: poll on every one
            result.cancelled = True
            return
        if result.full:
            break
        lsda_addr = base + entry.lsda_offset
        function = base + entry.function_offset
        if lsda_addr in seen:
            continue
        seen.add(lsda_addr)
        result.bump("compact unwind LSDAs")
        personality = (
            _personality_name(bv, base + entry.personality_offset, True) if entry.personality_offset is not None else None
        )
        if not _personality_ok(personality, f"{lsda_addr:#x}", result):
            continue
        window_start, window = windows.window(lsda_addr)
        try:
            lsda = eh_frame.parse_lsda(window, lsda_addr - window_start, ctx.replace(data_addr=window_start, func_base=function))
            _lsda_regions(bv, lsda, function, options, result, namer, locator, "compact-unwind-lsda", personality)
        except ParseError as exc:
            result.error(f"LSDA {lsda_addr:#x} of {function:#x} (__unwind_info): {_where(exc, window_start)}")
            continue
    _note_locator(locator, result)


def _target2_mode(bv: Any) -> str:
    """How ``R_ARM_TARGET2`` type-table words are resolved: GOT-relative on hosted systems, absolute on bare metal."""
    try:
        platform = str(bv.platform.name).lower()
    except Exception:
        platform = ""
    if not platform or any(name in platform for name in ("linux", "android", "bsd", "qnx", "fuchsia")):
        return "rel"
    return "abs"


def _collect_arm_ehabi(bv: Any, options: Options, result: Recovery, progress: Progress, seen: set[int]) -> None:
    section = _find_section(bv, ".ARM.exidx")
    if section is not None:
        start, size = int(section.start), int(section.length)
    else:
        header = _elf_header(bv)
        segment = header.find(elf.PT_ARM_EXIDX) if header is not None else None
        if segment is None:
            return
        start, size = segment.vaddr, segment.memsz
        result.note(f".ARM.exidx located through PT_ARM_EXIDX at {start:#x}.")
    big = _big_endian(bv)
    raw = _read_capped(bv, start, size, options.max_image_bytes, ".ARM.exidx", result)
    if raw is None:
        return
    try:
        entries = arm_ehabi.parse_exidx(raw, start, big_endian=big)
    except ParseError as exc:
        result.error(f".ARM.exidx: {_where(exc, start)}")
        return
    result.bump(".ARM.exidx entries", len(entries))
    if len(entries) > options.max_entries:
        result.capped(".ARM.exidx entries", options.max_entries, len(entries))
    ctx = _encoding_context(bv, start)
    windows = _SectionCache(bv, options.max_image_bytes)
    namer = _type_namer(bv)
    locator = _CatchLocator(bv, options.analyse_code, progress)
    mode = _target2_mode(bv)
    compact = 0
    for index, entry in enumerate(entries[: options.max_entries]):
        if index % 2048 == 0:
            progress.update(f"Exception Flow: .ARM.exidx {index}/{len(entries)}")
        if progress.cancelled:  # one LSDA can take long: poll on every one
            result.cancelled = True
            return
        if result.full:
            break
        if entry.extab_addr is None:
            continue
        window_start, window = windows.window(entry.extab_addr)
        try:
            extab = arm_ehabi.parse_extab_entry(window, entry.extab_addr - window_start, window_start, big_endian=big)
        except ParseError as exc:
            result.error(f".ARM.extab entry {entry.extab_addr:#x} of {entry.function:#x}: {_where(exc, window_start)}")
            continue
        if extab.model == "compact":
            compact += 1
            continue
        if extab.lsda_addr in seen:
            continue
        personality = _name_at(bv, extab.personality & ~1) if extab.personality is not None else None
        if not _personality_ok(personality, f"{extab.lsda_addr:#x}", result):
            continue
        seen.add(extab.lsda_addr)
        result.bump("EHABI LSDAs")
        try:
            lsda = eh_frame.parse_lsda(
                window, extab.lsda_addr - window_start, ctx.replace(data_addr=window_start, func_base=entry.function),
                ttype_target2=mode,
            )  # fmt: skip
            _lsda_regions(bv, lsda, entry.function, options, result, namer, locator, "arm-ehabi-lsda", personality)
        except ParseError as exc:
            result.error(f"LSDA {extab.lsda_addr:#x} of {entry.function:#x} (.ARM.extab): {_where(exc, window_start)}")
            continue
    if compact:
        result.bump("EHABI compact model tables", compact)
        result.note(
            f"{compact} .ARM.extab entr(ies) use the compact model (__aeabi_unwind_cpp_pr1/pr2), whose ARM-defined "
            "descriptors (ARM Compiler 5) are not decoded; GCC and Clang tables are."
        )
    _note_locator(locator, result)


def _collect_dwarf(bv: Any, options: Options, result: Recovery, progress: Progress) -> None:
    seen: set[int] = set()
    for label, collector in ((".eh_frame", _collect_eh_frame), ("__unwind_info", _collect_compact_unwind),
                             (".ARM.exidx", _collect_arm_ehabi)):  # fmt: skip
        try:  # one bad table must not keep the other collectors from running
            collector(bv, options, result, progress, seen)
        except ParseError as exc:
            result.error(f"{label}: {exc}")
        if result.cancelled:
            return


# --------------------------------------------------------------------- collect


def collect(bv: Any, options: Options | None = None, progress: Progress | None = None) -> Recovery:
    """Run every collector that applies to ``bv``; never raises for bad metadata."""
    options = options or Options()
    progress = progress or Progress()
    result = Recovery()
    collectors: list[tuple[str, Callable[[Any, Options, Recovery, Progress], None]]] = []
    if is_pe(bv) and (_is_x64(bv) or _is_arm64(bv)):
        collectors.append((f"{_arch_name(bv)} unwind data", _collect_pe_pdata))
    elif is_pe(bv) and _is_x86(bv):
        collectors.append(("x86 SEH/C++ tables", _collect_pe_x86))
    if has_eh_frame(bv):
        collectors.append(("DWARF unwind data", _collect_dwarf))
    if not collectors:
        result.error(f"nothing to recover in a {_view_type(bv) or 'unknown'} view for {_arch_name(bv) or 'no'} architecture")
    for label, collector in collectors:
        try:
            collector(bv, options, result, progress)
        except ParseError as exc:
            result.error(f"{label}: {exc}")
        if result.cancelled:
            break
    result.regions = sort_regions(result.regions)
    result.stats["regions"] = len(result.regions)
    if not result.regions and not result.cancelled and collectors and not result.explained:
        if result.errors:
            result.note("No protected regions were recovered; the problems below say which tables could not be read.")
        else:
            result.note("No protected regions were found: the binary's exception tables describe no try blocks or handlers.")
    return result


# ----------------------------------------------------------------------- apply


@contextlib.contextmanager
def _undo_group(bv: Any) -> Iterator[None]:
    transaction = getattr(bv, "undoable_transaction", None)
    if callable(transaction):
        with transaction():
            yield
    else:
        yield


def _label(handler: Any) -> str:
    return {
        "except": "SEH __except block",
        "finally": "SEH __finally handler",
        "catch": f"catch ({handler.type_name or '?'})",
        "catch_all": "catch (...)",
        "cleanup": "cleanup (runs destructors)",
        "exception_spec": "exception specification filter",
    }[handler.kind]


_ONE_LINE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")


def _one_line(text: str) -> str:
    """``text`` with every control and line-separator character (anything ``splitlines`` splits on) as ``?``.

    Names come from the binary; a line break in one would leave fragments
    without the comment prefix that no later run or removal finds.
    """
    return _ONE_LINE.sub("?", text)


def _comment_lines(regions: list[TryRegion]) -> dict[int, list[str]]:
    # Each address's lines are an insertion-ordered set (a dict), so many regions sharing one
    # handler or landing pad cost linear, not quadratic, time.
    lines: dict[int, dict[str, None]] = {}

    def add(addr: int, text: str) -> None:
        lines.setdefault(addr, {})[_one_line(text)] = None

    for region in regions:
        span = region.span()
        label = state_label(region.source, region.state, region.enclosing)
        label = f" ({label})" if label else ""
        add(region.start_addr, f"try{label} {span}: " + "; ".join(h.describe() for h in region.handlers))
        for handler in region.handlers:
            add(handler.addr, f"{_label(handler)} for {span}")
            if handler.filter_addr is not None:
                add(handler.filter_addr, f"SEH filter for {span}")
            if handler.landing_pad is not None and handler.landing_pad != handler.addr:
                add(handler.landing_pad, f"landing pad for {span}")
    return {addr: list(bucket) for addr, bucket in lines.items()}


def _comment_addresses(regions: list[TryRegion]) -> set[int]:
    """The addresses :func:`_comment_lines` comments on, without building the text."""
    addresses: set[int] = set()
    for region in regions:
        addresses.add(region.start_addr)
        for handler in region.handlers:
            addresses.add(handler.addr)
            if handler.filter_addr is not None:
                addresses.add(handler.filter_addr)
            if handler.landing_pad is not None and handler.landing_pad != handler.addr:
                addresses.add(handler.landing_pad)
    return addresses


def _set_comment(bv: Any, addr: int, ours: list[str]) -> bool:
    try:
        existing = bv.get_comment_at(addr) or ""
    except Exception:
        existing = ""
    kept = [line for line in existing.splitlines() if not line.startswith(COMMENT_PREFIX)]
    if len(ours) > MAX_LINES_PER_COMMENT:
        ours = ours[: MAX_LINES_PER_COMMENT - 1] + [f"... {len(ours) - MAX_LINES_PER_COMMENT + 1} more"]
    text = "\n".join(kept + [COMMENT_PREFIX + line for line in ours])
    if text == existing:
        return False
    bv.set_comment_at(addr, text)
    return True


def _clean_name(text: str) -> str:
    for word in ("const ", "volatile ", "class ", "struct ", "union ", "enum "):
        text = text.replace(word, "")
    text = text.replace("&", "").replace("*", "ptr")
    return re.sub(r"[^A-Za-z0-9_:$@.~<>]+", "_", text).strip("_") or "type"


def _funclet_names(bv: Any, regions: list[TryRegion]) -> dict[int, str]:
    """Readable names for the funclets and handler entry points that may be created."""
    names: dict[int, str] = {}
    used: set[str] = set()
    parents: dict[int | None, str] = {}

    def parent(addr: int | None) -> str:
        if addr not in parents:
            parents[addr] = _clean_name(function_name(bv, addr) or (f"sub_{addr:x}" if addr is not None else "unknown"))
        return parents[addr]

    def name(addr: int, text: str, owner: int | None) -> None:
        if addr in names:
            return
        if text in used:  # a second __except block (or pad) of the same function: say where it is
            text += f"+{addr - owner:#x}" if owner is not None and addr >= owner else f"_{addr:x}"
        used.add(text)
        names[addr] = text

    for region in regions:
        owner = parent(region.function_addr)
        where = region.function_addr
        for handler in region.handlers:
            if handler.filter_addr is not None:
                name(handler.filter_addr, f"__except_filter@{owner}", where)
            if handler.kind == "finally":
                name(handler.addr, f"__finally@{owner}", where)
            elif handler.kind == "except":
                name(handler.addr, f"__except@{owner}", where)
            elif handler.kind in ("catch", "catch_all") and region.source in ("msvc-fh3", "msvc-fh4"):
                kind = _clean_name(handler.type_name or "") if handler.kind == "catch" else "all"
                name(handler.addr, f"catch${kind}@{owner}", where)
            elif handler.kind == "cleanup" and region.source in ("msvc-fh3", "msvc-fh4") and handler.object_offset is None:
                name(handler.addr, f"unwind@{owner}", where)
            elif region.source.endswith("-lsda"):
                name(handler.landing_pad or handler.addr, f"landing_pad@{owner}", where)
    return names


def _handler_entries(regions: list[TryRegion]) -> list[int]:
    """Handler code that stays inside its parent function and may be unreachable in the CFG."""
    entries: set[int] = set()
    for region in regions:
        for handler in region.handlers:
            if region.source in ("x64-seh", "arm64-seh"):
                if handler.kind == "except":  # filters and __finally blocks are funclets (function_starts)
                    entries.add(handler.addr)
            elif region.source in ("x86-eh3", "x86-eh4"):
                entries.add(handler.addr)  # __except and __finally blocks
                if handler.filter_addr is not None:
                    entries.add(handler.filter_addr)
            elif region.source.endswith("-lsda"):
                entries.add(handler.landing_pad or handler.addr)
    return sorted(entries)


def _ensure_tag_types(bv: Any) -> bool:
    getter = getattr(bv, "get_tag_type", None)
    creator = getattr(bv, "create_tag_type", None)
    if not callable(getter) or not callable(creator):
        return False
    for name, icon in _TAG_ICONS:
        try:
            if getter(name) is None:
                creator(name, icon)
        except Exception:
            return False
    return True


def _add_tag(bv: Any, addr: int, tag_type: str, text: str) -> bool:
    function = _containing_function(bv, addr)
    try:
        if function is not None:
            function.add_tag(tag_type, text, addr)
        else:
            bv.add_tag(addr, tag_type, text)
    except Exception:
        return False
    return True


def _has_tag(tags: Callable[[], Any], tag_type: str) -> bool:
    try:
        return any(str(tag.type.name) == tag_type for tag in tags())
    except Exception:
        return False


def _remove_tags(bv: Any, addr: int, tag_type: str) -> bool:
    """Remove this plugin's ``tag_type`` tags at ``addr``; whether there were any."""
    present = False
    for function in _functions_containing(bv, addr):
        present = _has_tag(lambda: function.get_tags_at(addr, auto=False), tag_type) or present
        with contextlib.suppress(Exception):
            function.remove_user_address_tags_of_type(addr, tag_type)
    present = _has_tag(lambda: bv.get_tags_at(addr, auto=False), tag_type) or present
    with contextlib.suppress(Exception):
        bv.remove_user_data_tags_of_type(addr, tag_type)
    return present


def _tag_plan(regions: list[TryRegion]) -> dict[tuple[int, str], str]:
    plan: dict[tuple[int, str], str] = {}
    for region in regions:
        plan.setdefault((region.start_addr, TAG_TRY), _one_line(f"try {region.span()}"))
        for handler in region.handlers:
            plan.setdefault((handler.addr, TAG_HANDLER), _one_line(f"{_label(handler)} for {region.span()}"))
            if handler.filter_addr is not None:
                plan.setdefault((handler.filter_addr, TAG_FILTER), _one_line(f"SEH filter for {region.span()}"))
    return plan


def _make_function(bv: Any, addr: int) -> bool:
    if not _is_code(bv, addr):
        return False
    try:
        if bv.get_function_at(addr) is not None:
            return False
    except Exception:
        return False
    maker = getattr(bv, "create_user_function", None) or getattr(bv, "add_function", None)
    if maker is None:
        return False
    try:
        return maker(addr) is not None
    except Exception:
        return False


def _name_function(bv: Any, addr: int, name: str) -> bool:
    try:
        if bv.get_symbol_at(addr) is not None:
            return False
        bv.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, addr, name))
    except Exception:
        return False
    return True


def _applied_record(bv: Any) -> dict[str, Any]:
    try:
        raw = json.loads(bv.query_metadata(METADATA_APPLIED))
    except (KeyError, TypeError, ValueError, AttributeError):
        return {}
    except Exception:
        return {}
    return raw if isinstance(raw, dict) else {}


def _int_list(record: dict[str, Any], key: str) -> list[int]:
    values = record.get(key)
    if not isinstance(values, list):
        return []
    return [value for value in values if isinstance(value, int) and not isinstance(value, bool) and value >= 0]


def _tag_list(record: dict[str, Any]) -> list[tuple[int, str]]:
    out = []
    for item in record.get("tags", []) if isinstance(record.get("tags"), list) else []:
        if isinstance(item, list) and len(item) == 2 and isinstance(item[0], int) and item[1] in (TAG_TRY, TAG_HANDLER, TAG_FILTER):
            out.append((item[0], item[1]))
    return out


def _ref_list(record: dict[str, Any]) -> list[tuple[int, int, int]]:
    out = []
    for item in record.get("code_refs", []) if isinstance(record.get("code_refs"), list) else []:
        if isinstance(item, list) and len(item) == 3 and all(isinstance(v, int) and not isinstance(v, bool) for v in item):
            out.append((item[0], item[1], item[2]))
    return out


def _remove_code_ref(bv: Any, function_addr: int, from_addr: int, to_addr: int) -> bool:
    """Remove the code reference this plugin added; whether it was still there."""
    try:
        function = bv.get_function_at(function_addr)
        if function is None:
            return False
        try:
            present = to_addr in bv.get_code_refs_from(from_addr, function)
        except Exception:
            present = False
        function.remove_user_code_ref(from_addr, to_addr)
    except Exception:
        return False
    return present


def _strip_previous(
    bv: Any,
    record: dict[str, Any],
    previous_regions: list[TryRegion],
    keep: set[int],
    tick: Callable[[str], None] | None = None,
) -> int:
    """Remove the comments, tags and code references of the previous run (not its functions).

    ``tick`` is called for every item, so a cancel can stop the removal (the caller rolls it back).
    """
    stripped = 0
    addresses = set(_int_list(record, "comments")) | _comment_addresses(previous_regions)
    for addr in sorted(addresses - keep):
        if tick is not None:
            tick("previous comments")
        if _set_comment(bv, addr, []):
            stripped += 1
    for addr, tag_type in _tag_list(record):
        if tick is not None:
            tick("previous tags")
        _remove_tags(bv, addr, tag_type)
    for function_addr, from_addr, to_addr in _ref_list(record):
        if tick is not None:
            tick("previous code references")
        _remove_code_ref(bv, function_addr, from_addr, to_addr)
    return stripped


def store_recovery(bv: Any, result: Recovery) -> None:
    regions = result.regions[:MAX_STORED_REGIONS]
    summary = {
        "stats": dict(sorted(result.stats.items())),
        "errors": list(result.errors),
        "notes": list(result.notes),
        "truncated": len(result.regions) > len(regions),
        "stored": len(regions),
        "found": len(result.regions),
    }
    state = {"format": STATE_FORMAT, "version": STATE_VERSION, "stored": len(regions), "found": len(result.regions),
             "truncated": summary["truncated"]}  # fmt: skip
    bv.store_metadata(METADATA_REGIONS, regions_to_json(regions))
    bv.store_metadata(METADATA_SUMMARY, json.dumps(summary, sort_keys=True))
    bv.store_metadata(METADATA_STATE, json.dumps(state, sort_keys=True))


def _state_version(bv: Any) -> int:
    """The layout version of the stored result: 0 when there is no readable state (stored before it existed)."""
    try:
        state = json.loads(bv.query_metadata(METADATA_STATE))
    except Exception:  # missing or unreadable: the older layout
        return 0
    version = state.get("version") if isinstance(state, dict) else None
    return version if isinstance(version, int) and not isinstance(version, bool) else 0


def load_recovery(bv: Any) -> Recovery | None:
    """The stored result of the last run, ``None`` if there is none (``ParseError`` if corrupt or too new)."""
    try:
        raw_regions = bv.query_metadata(METADATA_REGIONS)
    except KeyError:
        return None
    except Exception as exc:  # the host could not hand the value over
        raise ParseError(f"stored regions could not be read ({type(exc).__name__})") from None
    if _state_version(bv) > STATE_VERSION:
        raise ParseError("stored by a newer version of Exception Flow; run Recover again")
    regions = regions_from_json(raw_regions)
    result = Recovery(regions=regions)
    try:
        summary = json.loads(bv.query_metadata(METADATA_SUMMARY))
    except Exception:  # missing, corrupt or too deeply nested: the regions are still usable
        summary = {}
    if isinstance(summary, dict):
        stats = summary.get("stats")
        if isinstance(stats, dict):
            result.stats = {str(k): v for k, v in stats.items() if isinstance(v, int) and not isinstance(v, bool)}
        errors = summary.get("errors")
        if isinstance(errors, list):
            result.errors = [str(e) for e in errors[:MAX_ERRORS]]
        notes = summary.get("notes")
        if isinstance(notes, list):
            result.notes = [str(n) for n in notes[: 2 * MAX_NOTES + 1]]  # with the warn notes and the "not shown" line
            more = _MORE_NOTES.fullmatch(result.notes[-1]) if result.notes else None
            if more is not None:
                result.notes_dropped = int(more.group(1))
        if summary.get("truncated") is True:
            found, stored = summary.get("found"), summary.get("stored", len(regions))
            result.note(
                f"Only the first {stored} of {found if isinstance(found, int) else 'more'} regions were stored "
                "(the view's metadata is capped).",
                warn=True,
            )
    return result


def apply_recovery(
    bv: Any, result: Recovery, options: Options | None = None, progress: Progress | None = None
) -> dict[str, int]:
    """Annotate ``bv`` (one undo step), replacing the previous run's annotations, and store ``result``.

    Returns the counts of what was applied.  When ``progress`` reports a
    cancel, the whole step is rolled back (on views with undo transactions)
    and ``{"cancelled": 1}`` is returned.
    """
    options = options or Options()
    progress = progress or Progress()
    applied = {"comments": 0, "tags": 0, "functions": 0, "names": 0, "code refs": 0, "stale comments removed": 0}
    try:
        previous = load_recovery(bv)
    except Exception:  # corrupt or unreadable metadata: there is nothing to replace
        previous = None
    record = _applied_record(bv)
    new_record: dict[str, Any] = {
        "version": STATE_VERSION,
        "comments": [],
        "tags": [],
        "functions": _int_list(record, "functions"),
        "symbols": _int_list(record, "symbols"),
        "code_refs": [],
    }
    steps = 0

    def tick(label: str) -> None:
        nonlocal steps
        steps += 1
        if steps % APPLY_PROGRESS_EVERY == 0:
            progress.update(f"Exception Flow: applying {label}...")
            if progress.cancelled:
                raise _Cancelled

    lines = sorted(_comment_lines(result.regions).items()) if options.add_comments else []
    skipped = max(0, len(lines) - MAX_COMMENT_ADDRESSES)
    lines = lines[:MAX_COMMENT_ADDRESSES]
    try:
        with _undo_group(bv):
            applied["stale comments removed"] = _strip_previous(
                bv, record, previous.regions if previous is not None else [], {addr for addr, _ in lines}, tick
            )
            for addr, text in lines:
                tick("comments")
                if _set_comment(bv, addr, text):
                    applied["comments"] += 1
                new_record["comments"].append(addr)
            if options.add_tags and _ensure_tag_types(bv):
                tags = list(_tag_plan(result.regions).items())
                if len(tags) > MAX_TAGS:
                    result.capped("tags", MAX_TAGS, len(tags))
                for (addr, tag_type), text in tags[:MAX_TAGS]:
                    tick("tags")
                    if _add_tag(bv, addr, tag_type, text):
                        applied["tags"] += 1
                        new_record["tags"].append([addr, tag_type])
            created: list[int] = []
            if options.define_functions:
                for addr in recover.function_starts(result.regions):
                    tick("functions")
                    if _make_function(bv, addr):
                        created.append(addr)
            if options.link_handlers:
                for addr in _handler_entries(result.regions):
                    tick("functions")
                    if not _functions_containing(bv, addr) and _make_function(bv, addr):
                        created.append(addr)
            applied["functions"] = len(created)
            names = _funclet_names(bv, result.regions) if created else {}
            for addr in created:
                if addr in names and _name_function(bv, addr, names[addr]):
                    applied["names"] += 1
                    new_record["symbols"].append(addr)
            new_record["functions"] += created
            if options.link_handlers:
                for function_addr, from_addr, to_addr in _code_ref_plan(bv, result.regions, tick, result):
                    tick("code references")
                    try:
                        bv.get_function_at(function_addr).add_user_code_ref(from_addr, to_addr)
                    except Exception:
                        continue
                    applied["code refs"] += 1
                    new_record["code_refs"].append([function_addr, from_addr, to_addr])
            if skipped:
                result.note(f"{skipped} comment address(es) were skipped (at most {MAX_COMMENT_ADDRESSES} are annotated).",
                            warn=True)  # fmt: skip
            result.stats.update({f"applied {key}": value for key, value in applied.items()})
            store_recovery(bv, result)
            new_record["functions"] = sorted(set(new_record["functions"]))
            new_record["symbols"] = sorted(set(new_record["symbols"]))
            bv.store_metadata(METADATA_APPLIED, json.dumps(new_record, sort_keys=True))
    except _Cancelled:
        for key in list(result.stats):
            if key.startswith("applied "):
                del result.stats[key]
        return {"cancelled": 1}
    if applied["functions"]:
        updater = getattr(bv, "update_analysis", None)
        if callable(updater):
            updater()
    return applied


def _code_ref_plan(
    bv: Any, regions: list[TryRegion], tick: Callable[[str], None] | None = None, result: Recovery | None = None
) -> list[tuple[int, int, int]]:
    """``(function, from, to)``: from each protected range's start to its handlers, in the owning function.

    At most :data:`MAX_CODE_REFS` entries: planning stops there (each region
    costs a Binary Ninja query) and ``result`` gets a note.  ``tick`` is called
    for every region, so a cancel can stop it.
    """
    plan: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int]] = set()
    for region in regions:
        if tick is not None:
            tick("code references")
        if region.unattributed or region.function_addr is None:
            continue
        function = _containing_function(bv, region.start_addr)
        if function is None:
            continue
        for handler in region.handlers:
            for target in (handler.addr, handler.filter_addr):
                if target is None or (region.start_addr, target) in seen:
                    continue
                if len(plan) >= MAX_CODE_REFS:
                    if result is not None:
                        result.capped("code references", MAX_CODE_REFS)
                    return plan
                seen.add((region.start_addr, target))
                plan.append((int(function.start), region.start_addr, target))
    return plan


def remove_annotations(bv: Any, *, delete_functions: bool = False, progress: Progress | None = None) -> dict[str, int]:
    """Remove every ``[exception-flow]`` comment line, the tags and code references, and optionally the created functions.

    Counts only what was there. Cancelling through ``progress`` rolls the
    removal back (one undo step) and returns ``{"cancelled": 1}``.
    """
    progress = progress or Progress()
    removed = {"comments": 0, "tags": 0, "code refs": 0, "functions": 0, "names": 0}
    steps = 0

    def tick(label: str) -> None:
        nonlocal steps
        steps += 1
        if steps % APPLY_PROGRESS_EVERY == 0:
            progress.update(f"Exception Flow: removing {label}...")
            if progress.cancelled:
                raise _Cancelled

    record = _applied_record(bv)
    try:
        previous = load_recovery(bv)
    except ParseError:
        previous = None
    addresses = set(_int_list(record, "comments"))
    if previous is not None:
        addresses |= _comment_addresses(previous.regions)
    try:
        addresses |= {addr for addr, text in dict(bv.address_comments).items() if COMMENT_PREFIX in (text or "")}
    except Exception:
        pass
    try:
        with _undo_group(bv):
            for addr in sorted(addresses):
                tick("comments")
                if _set_comment(bv, addr, []):
                    removed["comments"] += 1
            for addr, tag_type in _tag_list(record):
                tick("tags")
                if _remove_tags(bv, addr, tag_type):
                    removed["tags"] += 1
            for function_addr, from_addr, to_addr in _ref_list(record):
                tick("code references")
                if _remove_code_ref(bv, function_addr, from_addr, to_addr):
                    removed["code refs"] += 1
            kept_functions = _int_list(record, "functions")
            kept_symbols = _int_list(record, "symbols")
            if delete_functions:
                for addr in kept_symbols:
                    tick("names")
                    try:
                        symbol = bv.get_symbol_at(addr)
                        if symbol is not None:
                            bv.undefine_user_symbol(symbol)
                            removed["names"] += 1
                    except Exception:
                        continue
                for addr in kept_functions:
                    tick("functions")
                    try:
                        function = bv.get_function_at(addr)
                        if function is not None:
                            bv.remove_user_function(function)
                            removed["functions"] += 1
                    except Exception:
                        continue
                kept_functions, kept_symbols = [], []
            bv.store_metadata(
                METADATA_APPLIED,
                json.dumps({"version": STATE_VERSION, "comments": [], "tags": [], "functions": kept_functions,
                            "symbols": kept_symbols, "code_refs": []}),  # fmt: skip
            )
            if previous is not None:
                for key in [key for key in previous.stats if key.startswith("applied ")]:
                    del previous.stats[key]
                previous.note("The annotations of this run were removed (Remove Annotations).")
                store_recovery(bv, previous)
    except _Cancelled:
        return {"cancelled": 1}
    return removed


def created_function_count(bv: Any) -> int:
    return len(_int_list(_applied_record(bv), "functions"))


def remove_comments(bv: Any, regions: list[TryRegion]) -> int:
    """Strip this plugin's comment lines from every address ``regions`` annotate."""
    removed = 0
    with _undo_group(bv):
        for addr in sorted(_comment_addresses(regions)):
            if _set_comment(bv, addr, []):
                removed += 1
    return removed


def _function_ranges(function: Any) -> list[tuple[int, int]]:
    try:
        return [(int(r.start), int(r.end)) for r in function.address_ranges]
    except Exception:
        return []


def regions_for_function(regions: list[TryRegion], function: Any) -> list[TryRegion]:
    """Regions owned by ``function`` or protecting code inside it."""
    start = int(function.start)
    ranges = _function_ranges(function)
    return [
        region
        for region in regions
        if region.function_addr == start or any(region.overlaps(lo, hi) for lo, hi in ranges)
    ]


def regions_handled_by(regions: list[TryRegion], function: Any) -> list[TryRegion]:
    """Regions (of other functions) whose handler, filter or landing pad lies in ``function``."""
    start = int(function.start)
    ranges = _function_ranges(function) or [(start, start + 1)]
    protecting = {id(region) for region in regions_for_function(regions, function)}

    def inside(addr: int | None) -> bool:
        return addr is not None and (addr == start or any(lo <= addr < hi for lo, hi in ranges))

    return [
        region
        for region in regions
        if id(region) not in protecting
        and any(inside(h.addr) or inside(h.filter_addr) or inside(h.landing_pad) for h in region.handlers)
    ]


# -------------------------------------------------------------- parse at address


def _pe_unwind_lines(bv: Any, image: bytearray, base: int, addr: int) -> tuple[list[str], list[unwind_x64.UnwindInfo]]:
    """Decode the UNWIND_INFO the cursor means: a ``.pdata`` entry, code covered by one, or the structure itself."""
    rva = addr - base
    location = _exception_directory(bv, image, base)
    lines: list[str] = []
    entry = None
    entries: list[unwind_x64.RuntimeFunction] = []
    if location is not None:
        start, size, _ = location
        if start <= rva < start + size:
            entry = unwind_x64.read_runtime_function(image, start + (rva - start) // 12 * 12)
            lines.append("cursor is on a .pdata entry")
        else:
            try:
                entries = unwind_x64.parse_pdata(memoryview(image)[start : start + size], start)
            except ParseError:
                entries = []
            entry = next((item for item in entries if item.contains(rva)), None)
            if entry is not None:
                lines.append("cursor is in code covered by .pdata")
    if entry is None:
        if _is_code(bv, addr) and not any(item.unwind_rva == rva for item in entries):
            # Code that no RUNTIME_FUNCTION covers has no unwind info: decoding its bytes would only look plausible.
            where = "no .pdata entry covers" if location is not None else "the image has no exception directory, so nothing describes"
            raise ParseError(
                f"{where} the code at {addr:#x}: it is a leaf function (no stack allocation, no saved registers, "
                "no handler) or code the unwind data does not describe; put the cursor on a .pdata entry, in a "
                "function it covers, or on an UNWIND_INFO"
            )
        return lines, unwind_x64.resolve_chain(image, rva)
    lines += describe_runtime_function(entry, base)
    target = unwind_x64.resolve_runtime_function(image, entry)
    return lines, unwind_x64.resolve_chain(image, target.unwind_rva)


def _arm64_xdata_target(bv: Any, image: bytearray, base: int, addr: int) -> tuple[list[str], int]:
    """The .xdata record the cursor means: the record itself, or the one of the ``.pdata`` entry covering the code."""
    rva = addr - base
    if not _is_code(bv, addr):
        return [], rva
    location = _exception_directory(bv, image, base)
    entries: list[arm64_unwind.Arm64RuntimeFunction] = []
    if location is not None:
        start, size, _ = location
        try:
            entries = arm64_unwind.parse_arm64_pdata(memoryview(image)[start : start + size], start)
        except ParseError:
            entries = []
    if any(entry.xdata_rva == rva for entry in entries):
        return [], rva  # an .xdata record that lives in an executable section
    for entry in entries:
        length = (entry.packed_length if entry.xdata_rva is None else _xdata_length(image, entry.xdata_rva)) or 0
        if not entry.begin <= rva < entry.begin + length:
            continue
        if entry.xdata_rva is None:
            raise ParseError(
                f"the .pdata entry for the code at {base + entry.begin:#x} holds packed unwind data, so there is no "
                ".xdata record (and no exception handler) for this function"
            )
        return [f"cursor is in code covered by .pdata (function {base + entry.begin:#x})"], entry.xdata_rva
    where = "no .pdata entry covers" if location is not None else "the image has no exception directory, so nothing describes"
    raise ParseError(
        f"{where} the code at {addr:#x}: it is a leaf function or code the unwind data does not describe; put the "
        "cursor on the .xdata record a .pdata entry points to, or in a function it covers"
    )


_HOW = {"callee": "identified by what it calls", "structure": "identified by its tables"}


def _handler_line(bv: Any, base: int, handler_rva: int, kinds: _PdataKinds) -> str:
    name = _name_at(bv, base + handler_rva) or "unnamed"
    kind, how = kinds.kind(handler_rva)
    detail = f", {_HOW[how]}" if kind != "unknown" and how in _HOW else ""
    return f"handler {base + handler_rva:#x} ({name}, {kind}{detail})"


def _fh4_starts(image: bytearray, bv: Any, base: int, info_rva: int, progress: Progress | None = None) -> list[int]:
    """Begin RVAs of every ``.pdata`` entry whose handler data references the FuncInfo4 at ``info_rva``.

    Every entry's unwind data is followed, so ``progress`` is polled; a cancel returns the starts found so far.
    """
    progress = progress or Progress()
    location = _exception_directory(bv, image, base)
    if location is None:
        return []
    start, size, _ = location
    starts = []
    if _is_arm64(bv):
        try:
            entries64 = arm64_unwind.parse_arm64_pdata(memoryview(image)[start : start + size], start)
        except ParseError:
            return []
        for index, item in enumerate(entries64):
            if index % 2048 == 0 and progress.cancelled:
                return starts
            try:
                if item.xdata_rva is None:
                    continue
                xdata = arm64_unwind.parse_arm64_xdata(image, item.xdata_rva)
                if xdata.handler_data is not None and ByteReader(image, xdata.handler_data).u32() == info_rva:
                    starts.append(item.begin)
            except ParseError:
                continue
        return starts
    try:
        entries = unwind_x64.parse_pdata(memoryview(image)[start : start + size], start)
    except ParseError:
        return []
    for index, entry in enumerate(entries):
        if index % 2048 == 0 and progress.cancelled:
            return starts
        try:
            primary = unwind_x64.resolve_chain(image, unwind_x64.resolve_runtime_function(image, entry).unwind_rva)[-1]
            if primary.handler_data is not None and ByteReader(image, primary.handler_data).u32() == info_rva:
                starts.append(entry.begin)
        except ParseError:
            continue
    return starts


def _listed(addresses: list[int]) -> str:
    """Up to :data:`MAX_STARTS_LISTED` addresses, then how many more there are."""
    text = ", ".join(f"{address:#x}" for address in addresses[:MAX_STARTS_LISTED])
    if len(addresses) > MAX_STARTS_LISTED:
        text += f" and {len(addresses) - MAX_STARTS_LISTED} more"
    return text


def _describe_funcinfo4(bv: Any, image: bytearray, base: int, rva: int, progress: Progress | None = None) -> list[str]:
    progress = progress or Progress()
    starts = _fh4_starts(image, bv, base, rva, progress)
    if progress.cancelled:
        return []
    if not starts:
        info = cxx_eh.parse_funcinfo4(image, rva)
        note = (
            "no .pdata entry references this FuncInfo4, so its function start is unknown: IP-to-state entries and "
            "function-relative catch continuations are shown as offsets (+0x...) from the function start "
            "(RVA-encoded continuations are still shown as addresses)"
        )
        return [note] + describe_funcinfo(info, base, base, function_relative=True)
    lines: list[str] = []
    for start in starts[:MAX_FH4_STARTS_DESCRIBED]:
        if progress.cancelled:
            return lines
        if lines:
            lines.append("")
        lines.append(f"as used by the code at {base + start:#x}:")
        lines += describe_funcinfo(cxx_eh.parse_funcinfo4(image, rva, function_start=start), base, base)
    rest = starts[MAX_FH4_STARTS_DESCRIBED:]
    if rest:
        lines += ["", f"also used by the code at {_listed([base + start for start in rest])} (not decoded: limit)"]
    return lines


def _lsda_function(bv: Any, addr: int, options: Options, progress: Progress | None = None) -> tuple[int | None, bool]:
    """``(start of the function whose FDE points at the LSDA at addr, whether the scan stopped at the record cap)``."""
    progress = progress or Progress()
    section = _eh_frame_section(bv)
    if section is None:
        return None, False
    ctx = _encoding_context(bv, int(section.start))
    data = _read_capped(bv, int(section.start), int(section.length), options.max_image_bytes, ".eh_frame") or b""
    # Only the FDEs are used: bad records are not kept, and a section of more records than the cap is
    # searched up to the cap instead of failing.
    frames = eh_frame.parse_eh_frame_section(
        data, int(section.start), address_size=ctx.address_size, big_endian=ctx.big_endian, text_base=ctx.text_base,
        data_base=ctx.data_base, should_stop=lambda: progress.cancelled, max_records=eh_frame.MAX_RECORDS,
        cap_records=True, on_error=lambda _problem: None,
    )  # fmt: skip
    found = next((fde.initial_loc for fde in frames.fdes if fde.lsda_ptr == addr), None)
    return found, found is None and frames.capped


def describe_at(
    bv: Any, addr: int, kind: str, options: Options | None = None, progress: Progress | None = None
) -> tuple[str, list[str]]:
    """Parse one structure of ``kind`` at ``addr``; ``ParseError`` (offsets as addresses) for bad data.

    ``progress`` reports a cancel; the lines are then incomplete.
    """
    options = options or Options()
    if kind not in _PARSE_KINDS:
        raise ValueError(f"unknown structure kind {kind!r}")
    base = _image_base(bv)
    try:
        return _describe_at(bv, addr, kind, options, base, progress)
    except ImageTooLarge:
        raise
    except ParseError as exc:
        raise _relocated(exc, _error_base(bv, addr, kind, base, options)) from None


def _error_base(bv: Any, addr: int, kind: str, base: int, options: Options) -> int:
    """What the offsets in a ``ParseError`` from ``kind`` are relative to (found without reading any data)."""
    if kind in ("unwind", "arm64_xdata", "funcinfo", "funcinfo4") and is_pe(bv):
        return base
    if kind in ("fde", "lsda", "exidx"):
        return _SectionCache(bv, options.max_image_bytes).start_of(addr)
    return addr


def _describe_at(
    bv: Any, addr: int, kind: str, options: Options, base: int, progress: Progress | None = None
) -> tuple[str, list[str]]:
    if kind == "unwind":
        if is_pe(bv):
            image = _image_bytes(bv, base, options.max_image_bytes)
            lines, chain = _pe_unwind_lines(bv, image, base, addr)
            lines += describe_unwind_chain(chain, base)
        else:
            chain = [unwind_x64.parse_unwind_info(_read(bv, addr, 1024), 0)]
            lines = [f"UNWIND_INFO at {addr:#x}"] + ["  " + line for line in chain[0].describe()]
            return "UNWIND_INFO", lines
        primary = chain[-1]
        if primary.handler_rva is not None:
            lines.append(_handler_line(bv, base, primary.handler_rva, _PdataKinds(bv, image, base, "x86_64", options, progress)))
        return "UNWIND_INFO", lines
    if kind == "arm64_xdata":
        image = _image_bytes(bv, base, options.max_image_bytes)
        lines, xdata_rva = _arm64_xdata_target(bv, image, base, addr)
        xdata = arm64_unwind.parse_arm64_xdata(image, xdata_rva)
        lines += describe_arm64_xdata(xdata, base)
        if xdata.handler_rva is not None:
            lines.append(_handler_line(bv, base, xdata.handler_rva, _PdataKinds(bv, image, base, "aarch64", options, progress)))
        return "ARM64 .xdata", lines
    if kind == "c_scope":
        head = _read(bv, addr, 4)
        count = int.from_bytes(head, "little") if len(head) == 4 else 0
        window = _read(bv, addr, 4 + 16 * min(count, unwind_x64.MAX_SCOPE_RECORDS))
        return "C scope table", describe_c_scope_table(unwind_x64.parse_c_scope_table(window, 0), base)
    if kind in ("eh3", "eh4"):
        window = _read(bv, addr, SCOPE_WINDOW)
        is_code = lambda address: _is_code(bv, address)  # noqa: E731
        if kind == "eh4":
            table = seh_x86.parse_eh4_scopetable(window, 0, is_code=is_code)
            return "EH4 scope table", describe_scope_entries(table.entries, table.header)
        return "EH3 scope table", describe_scope_entries(seh_x86.parse_scopetable3(window, 0, is_code=is_code))
    if kind in ("funcinfo", "funcinfo4"):
        image = _image_bytes(bv, base, options.max_image_bytes)
        if kind == "funcinfo4":
            return "FuncInfo4", _describe_funcinfo4(bv, image, base, addr - base, progress)
        if _is_x86(bv):
            return "FuncInfo", describe_funcinfo(cxx_eh.parse_funcinfo(image, addr - base, x64=False, base=base), 0, base)
        return "FuncInfo", describe_funcinfo(cxx_eh.parse_funcinfo(image, addr - base, x64=True), base, base)
    sections = _SectionCache(bv, options.max_image_bytes)
    window_start, window = sections.window(addr)
    if kind == "fde":
        fde = eh_frame.parse_fde(window, addr - window_start, _encoding_context(bv, window_start))
        return "FDE", describe_fde(fde, window_start)
    if kind == "exidx":
        entry = arm_ehabi.parse_exidx(window[addr - window_start : addr - window_start + 8], addr, big_endian=_big_endian(bv))
        if not entry:
            raise ParseError("no .ARM.exidx entry here", addr - window_start)
        extab = None
        lines: list[str] = []
        if entry[0].extab_addr is not None:
            extab_start, extab_window = sections.window(entry[0].extab_addr)
            extab = arm_ehabi.parse_extab_entry(extab_window, entry[0].extab_addr - extab_start, extab_start, big_endian=_big_endian(bv))
        lines += describe_exidx(entry[0], extab)
        if extab is not None and extab.model == "generic":
            lsda_start, lsda_window = sections.window(extab.lsda_addr)
            lsda = eh_frame.parse_lsda(
                lsda_window, extab.lsda_addr - lsda_start, _encoding_context(bv, lsda_start, entry[0].function),
                ttype_target2=_target2_mode(bv),
            )  # fmt: skip
            lines += describe_lsda(lsda, lsda_start)
        return ".ARM.exidx entry", lines
    func_base, capped = _lsda_function(bv, addr, options, progress)
    lsda = eh_frame.parse_lsda(window, addr - window_start, _encoding_context(bv, window_start, func_base))
    lines = describe_lsda(lsda, window_start)
    if capped:
        lines.insert(0, f"no FDE among the first {eh_frame.MAX_RECORDS} .eh_frame records (limit) points at this LSDA: "
                        "call-site offsets are shown from 0")  # fmt: skip
    elif func_base is None:
        lines.insert(0, "no FDE points at this LSDA: call-site offsets are shown from 0")
    return "LSDA", lines


# ------------------------------------------------- per-function metadata report


def _describe_handler_data(bv: Any, image: bytearray, base: int, handler_rva: int, handler_data: int, begin: int,
                           kinds: _PdataKinds) -> list[str]:  # fmt: skip
    kind = kinds.kind(handler_rva)[0]
    lines = [_handler_line(bv, base, handler_rva, kinds)]
    try:
        if kind == "seh":
            lines += describe_c_scope_table(unwind_x64.parse_c_scope_table(image, handler_data), base)
        elif kind in ("cxx3", "cxx4"):
            info_rva = ByteReader(image, handler_data).u32()
            if kind == "cxx4":
                lines += describe_funcinfo(cxx_eh.parse_funcinfo4(image, info_rva, function_start=begin), base, base)
            else:
                lines += describe_funcinfo(cxx_eh.parse_funcinfo(image, info_rva, x64=True), base, base)
        elif kind == "gnu-seh":
            ctx = eh_frame.EncodingContext(address_size=8, data_addr=base, func_base=base + begin)
            lines += describe_lsda(eh_frame.parse_lsda(image, handler_data, ctx), base)
        else:
            lines.append(f"handler data at {base + handler_data:#x} (not decoded: the handler kind is {kind})")
    except ParseError as exc:
        lines.append(f"handler data at {base + handler_data:#x}: {_where(exc, base)}")
    return lines


class _Report:
    """The lines of one Show Exception Metadata report.

    Every structure is bounded by the describers, and no further structure is
    decoded once :data:`MAX_REPORT_LINES` lines are reached: the rest are only
    counted.  ``progress`` is polled before each structure is decoded.
    """

    def __init__(self, progress: Progress) -> None:
        self.progress = progress
        self.lines: list[str] = []
        self.skipped = 0
        self.decoded: set[int] = set()
        """LSDA addresses already described: an LSDA reached again is not decoded twice."""

    def room(self) -> bool:
        """Whether one more structure may be decoded (when not, it is counted as left out)."""
        if len(self.lines) < MAX_REPORT_LINES:
            return True
        self.skipped += 1
        return False

    def first_visit(self, lsda_addr: int) -> bool:
        """``True`` the first time ``lsda_addr`` is met; afterwards a line says it was described above."""
        if lsda_addr in self.decoded:
            self.lines.append(f"LSDA at {lsda_addr:#x}: described above")
            return False
        self.decoded.add(lsda_addr)
        return True

    def finish(self) -> list[str]:
        if self.skipped:
            self.lines += ["", f"... report truncated: {self.skipped} more structure(s) not decoded (limit)"]
        return self.lines


def _function_pe(bv: Any, function: Any, options: Options, report: _Report) -> None:
    progress = report.progress
    base = _image_base(bv)
    image = _image_bytes(bv, base, options.max_image_bytes)
    location = _exception_directory(bv, image, base)
    if location is None:
        report.lines.append("the image has no exception directory")
        return
    start, size, _ = location
    ranges = [(lo - base, hi - base) for lo, hi in _function_ranges(function)] or [(int(function.start) - base,) * 2]
    begin = int(function.start) - base
    table = memoryview(image)[start : start + size]
    lines = report.lines
    kinds = _PdataKinds(bv, image, base, "aarch64" if _is_arm64(bv) else "x86_64", options, progress)
    if _is_arm64(bv):
        for index, entry in enumerate(arm64_unwind.parse_arm64_pdata(table, start)):
            if index % 2048 == 0 and progress.cancelled:
                return
            if entry.begin != begin and not any(lo <= entry.begin < hi for lo, hi in ranges):
                continue
            if progress.cancelled:  # each matching entry is decoded: poll on every one
                return
            if not report.room():
                continue
            lines += [""] + describe_runtime_function(entry, base)
            if entry.xdata_rva is None:
                continue
            try:
                xdata = arm64_unwind.parse_arm64_xdata(image, entry.xdata_rva)
            except ParseError as exc:
                lines.append(_where(exc, base))
                continue
            lines += describe_arm64_xdata(xdata, base)
            if xdata.handler_rva is not None and xdata.handler_data is not None:
                lines += _describe_handler_data(bv, image, base, xdata.handler_rva, xdata.handler_data, entry.begin, kinds)
        return
    for index, entry in enumerate(unwind_x64.parse_pdata(table, start)):
        if index % 2048 == 0 and progress.cancelled:  # every entry's chain is followed: poll
            return
        if entry.begin != begin and not any(lo <= entry.begin < hi for lo, hi in ranges) and _primary_begin(image, entry) != begin:
            continue
        if progress.cancelled:  # each matching entry is decoded: poll on every one
            return
        if not report.room():
            continue
        lines += [""] + describe_runtime_function(entry, base)
        try:
            target = unwind_x64.resolve_runtime_function(image, entry)
            chain = unwind_x64.resolve_chain(image, target.unwind_rva)
        except ParseError as exc:
            lines.append(_where(exc, base))
            continue
        lines += describe_unwind_chain(chain, base)
        primary = chain[-1]
        if primary.handler_rva is not None and primary.handler_data is not None:
            lines += _describe_handler_data(bv, image, base, primary.handler_rva, primary.handler_data, target.begin, kinds)


def _function_x86(bv: Any, function: Any, options: Options, report: _Report) -> None:
    progress = report.progress
    base = _image_base(bv)
    image = _image_bytes(bv, base, options.max_image_bytes)
    found = _x86_sites(bv, image, base, Recovery(), progress)
    if found is None:  # cancelled while scanning the code
        return
    sites, codes = found
    owners = _stub_owners(sites, codes, lambda: progress.cancelled)
    if progress.cancelled:
        return
    lines = report.lines
    ranges = _function_ranges(function) or [(int(function.start), int(function.start) + 1)]

    def inside(addr: int | None) -> bool:
        return addr is not None and any(lo <= addr < hi for lo, hi in ranges)

    is_code = lambda address: _is_code(bv, address)  # noqa: E731
    for site in sites:
        owner = owners.get(site.site)
        if inside(site.site):
            heading = f"{site.kind} table {site.table:#x} used at {site.site:#x}"
            if owner is not None and not inside(owner):
                heading += f" (the __ehhandler$ stub registered at {owner:#x})"
        elif inside(owner):  # a C++ function registers the stub that loads its FuncInfo
            heading = f"{site.kind} table {site.table:#x} used at {site.site:#x} by the __ehhandler$ stub registered at {owner:#x}"
        else:
            continue
        if progress.cancelled:  # each matching table is decoded: poll on every one
            return
        if not report.room():
            continue
        lines += ["", heading]
        try:
            if site.kind == "cxx3":
                lines += describe_funcinfo(cxx_eh.parse_funcinfo(image, site.table - base, x64=False, base=base), 0, base)
            else:
                kind = site.kind
                if kind == "seh":
                    kind = seh_x86.guess_scope_table_kind(image, site.table - base, is_code=is_code) or "eh4"
                if kind == "eh4":
                    table = seh_x86.parse_eh4_scopetable(image, site.table - base, is_code=is_code)
                    lines += describe_scope_entries(table.entries, table.header)
                else:
                    lines += describe_scope_entries(seh_x86.parse_scopetable3(image, site.table - base, is_code=is_code))
        except ParseError as exc:
            lines.append(_where(exc, base))


def _function_dwarf(bv: Any, function: Any, options: Options, report: _Report) -> None:
    progress = report.progress
    start = int(function.start)
    lines = report.lines
    limit = options.max_image_bytes
    sections = _SectionCache(bv, limit)
    stop = lambda: progress.cancelled  # noqa: E731
    located = _eh_frame_data(bv, None, options)
    if located is not None:
        frame_start, data, hdr = located
        ctx = _encoding_context(bv, frame_start)
        # The report lists no section-wide record problems, so none are kept; a section of more records
        # than the cap is scanned up to the cap (the lookup table below may still find the FDE).
        parsed = eh_frame.parse_eh_frame_section(
            data, frame_start, address_size=ctx.address_size, big_endian=ctx.big_endian, text_base=ctx.text_base,
            data_base=ctx.data_base, should_stop=stop, max_records=eh_frame.MAX_RECORDS, cap_records=True,
            on_error=lambda _problem: None,
        )  # fmt: skip
        if parsed.cancelled:
            return
        if parsed.capped:
            lines += ["", f".eh_frame: only the first {eh_frame.MAX_RECORDS} records were scanned (limit)"]
        fdes = [fde for fde in parsed.fdes if fde.contains(start)]
        if not fdes and hdr is not None:  # the linear scan may have stopped early: use the lookup table
            offsets = [fde_addr - frame_start for location, fde_addr in hdr.table if location == start]
            problems = _Problems()  # the first MAX_ERRORS problems are listed, the rest only counted
            listed, _ = eh_frame.parse_fdes(
                data, offsets, ctx, should_stop=stop,
                on_error=lambda offset, exc: problems.add(
                    f"FDE {frame_start + offset:#x} (listed in .eh_frame_hdr): {_where(exc, frame_start)}"
                ),
            )  # fmt: skip
            if progress.cancelled:
                return
            for text in problems.kept:
                lines += ["", text]
            if problems.count > len(problems.kept):
                lines += ["", f"... {problems.count - len(problems.kept)} more FDEs listed in .eh_frame_hdr could not "
                              "be read (limit)"]  # fmt: skip
            fdes += listed
        for fde in fdes:
            if progress.cancelled:  # each FDE's LSDA is decoded: poll on every one
                return
            if not report.room():
                continue
            lines += [""] + describe_fde(fde, frame_start)
            if fde.lsda_ptr is not None and report.first_visit(fde.lsda_ptr):
                window_start, window = sections.window(fde.lsda_ptr)
                try:
                    lsda = eh_frame.parse_lsda(window, fde.lsda_ptr - window_start, ctx.replace(data_addr=window_start, func_base=fde.initial_loc))
                    lines += describe_lsda(lsda, window_start)
                except ParseError as exc:
                    lines.append(_where(exc, window_start))
    section = _find_section(bv, "__unwind_info")
    if section is not None:
        base = _image_base(bv)
        raw = _read_capped(bv, int(section.start), int(section.length), limit, "__unwind_info") or b""
        try:
            info = compact_unwind.parse_unwind_info(raw, cancelled=stop)
        except ParseError as exc:
            info = None
            lines.append(f"__unwind_info: {_where(exc, int(section.start))}")
        if progress.cancelled:
            return
        entry = None if info is None else next((item for item in info.entries if base + item.function_offset == start), None)
        if info is not None and entry is not None and report.room():
            lines += ["", f"__unwind_info entry: encoding {entry.encoding:#010x}, personality index {entry.personality_index}"]
            offsets = list(dict.fromkeys(row.lsda_offset for row in info.lsdas if row.function_offset == entry.function_offset))
            for lsda_offset in offsets[:MAX_FUNCTION_LSDAS]:
                if progress.cancelled:  # each LSDA is decoded: poll on every one
                    return
                lsda_addr = base + lsda_offset
                if not report.room() or not report.first_visit(lsda_addr):
                    continue
                window_start, window = sections.window(lsda_addr)
                try:
                    lsda = eh_frame.parse_lsda(window, lsda_addr - window_start, _encoding_context(bv, window_start, start))
                    lines += describe_lsda(lsda, window_start)
                except ParseError as exc:
                    lines.append(_where(exc, window_start))
            if len(offsets) > MAX_FUNCTION_LSDAS:
                lines.append(f"... {len(offsets) - MAX_FUNCTION_LSDAS} more LSDA index rows for this function were not "
                             "decoded (limit)")  # fmt: skip
    exidx = _find_section(bv, ".ARM.exidx")
    if exidx is not None:
        raw = _read_capped(bv, int(exidx.start), int(exidx.length), limit, ".ARM.exidx") or b""
        try:
            entries = arm_ehabi.parse_exidx(raw, int(exidx.start), big_endian=_big_endian(bv))
        except ParseError as exc:
            entries = []
            lines.append(f".ARM.exidx: {_where(exc, int(exidx.start))}")
        for index, item in enumerate(entries):
            if index % 2048 == 0 and progress.cancelled:
                return
            if item.function != start & ~1:
                continue
            if progress.cancelled:  # each matching entry is decoded: poll on every one
                return
            if not report.room():
                continue
            with contextlib.suppress(ParseError):
                lines += [""] + _describe_at(bv, item.entry_addr, "exidx", options, _image_base(bv))[1]


def describe_function(
    bv: Any, function: Any, options: Options | None = None, progress: Progress | None = None
) -> tuple[str, list[str]]:
    """Every piece of exception metadata that belongs to ``function``, decoded.

    ``progress`` reports a cancel; the lines are then incomplete.  The report
    decodes no further structure once it holds :data:`MAX_REPORT_LINES` lines
    and says how many it left out.
    """
    options = options or Options()
    progress = progress or Progress()
    report = _Report(progress)
    if is_pe(bv) and (_is_x64(bv) or _is_arm64(bv)):
        _function_pe(bv, function, options, report)
    elif is_pe(bv) and _is_x86(bv):
        _function_x86(bv, function, options, report)
    if progress.cancelled:
        return "Exception metadata", report.lines
    if has_eh_frame(bv):
        _function_dwarf(bv, function, options, report)
        if progress.cancelled:
            return "Exception metadata", report.lines
    lines = report.finish()
    while lines and lines[0] == "":
        lines.pop(0)
    if not lines:
        lines = ["No exception metadata (unwind entry, scope table, FuncInfo or LSDA) belongs to this function."]
    return "Exception metadata", lines
