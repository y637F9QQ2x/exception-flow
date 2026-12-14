"""Mach-O compact unwind information (the ``__TEXT,__unwind_info`` section).

ld64 converts the unwind information of every function whose frame fits a
compact encoding into this section and drops its ``__eh_frame`` FDE, moving
the personality routine into a personality array and the LSDA pointer into an
LSDA index.  The layout follows Apple's public ``<mach-o/compact_unwind_encoding.h>``
header (also published in the LLVM Project's libunwind):

* header: ``version`` (1), the common encodings array, the personality array
  and the first-level index (offsets are from the start of the section);
* first-level index entries ``{functionOffset, secondLevelPagesSectionOffset,
  lsdaIndexArraySectionOffset}``, the last one a sentinel holding the end;
* LSDA index entries ``{functionOffset, lsdaOffset}``;
* second-level pages, ``REGULAR`` (``{functionOffset, encoding}`` pairs) or
  ``COMPRESSED`` (24-bit function offsets with an 8-bit encoding index into the
  common or the page-local encodings).

Function and LSDA offsets are relative to the Mach-O header (the image base);
personality entries are offsets of the pointer slots holding the routines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .errors import ParseError
from .reader import ByteReader, BytesLike

__all__ = [
    "CompactEntry",
    "CompactLsda",
    "MAX_COMPACT_ENTRIES",
    "UNWIND_HAS_LSDA",
    "UNWIND_IS_NOT_FUNCTION_START",
    "UNWIND_PERSONALITY_MASK",
    "UnwindInfo",
    "build_unwind_info",
    "parse_unwind_info",
]

UNWIND_SECTION_VERSION = 1
UNWIND_SECOND_LEVEL_REGULAR = 2
UNWIND_SECOND_LEVEL_COMPRESSED = 3
UNWIND_IS_NOT_FUNCTION_START = 0x80000000
UNWIND_HAS_LSDA = 0x40000000
UNWIND_PERSONALITY_MASK = 0x30000000
MAX_COMPACT_ENTRIES = 4_000_000
"""Most entries plus page-local encodings decoded; also never more than one per 4-byte word of the section."""
MAX_INDEX_ENTRIES = 0x100000
MAX_ARRAY = 0x10000
CANCEL_POLL_EVERY = 256
"""First-level index entries between two calls of a ``cancelled`` callback."""


@dataclass(frozen=True)
class CompactEntry:
    """One function: ``[function_offset, function_end)`` (image offsets) and its encoding."""

    function_offset: int
    function_end: int | None
    encoding: int

    @property
    def personality_index(self) -> int:
        """1-based index into the personality array (0 = none)."""
        return (self.encoding & UNWIND_PERSONALITY_MASK) >> 28

    @property
    def has_lsda(self) -> bool:
        return bool(self.encoding & UNWIND_HAS_LSDA)


@dataclass(frozen=True)
class CompactLsda:
    """An LSDA index entry joined with its function's range and personality."""

    function_offset: int
    lsda_offset: int
    function_end: int | None = None
    personality_offset: int | None = None
    """Image offset of the pointer slot holding the personality routine."""


@dataclass(frozen=True)
class UnwindInfo:
    version: int
    common_encodings: tuple[int, ...]
    personalities: tuple[int, ...]
    entries: list[CompactEntry]
    lsdas: list[CompactLsda]


def _array(data: BytesLike, offset: int, count: int, what: str) -> tuple[int, ...]:
    if count > MAX_ARRAY:
        raise ParseError(f"{what} claims {count} entries, more than {MAX_ARRAY}", offset)
    if count == 0:
        return ()
    reader = ByteReader(data, offset)
    return tuple(reader.u32() for _ in range(count))


def _page(
    data: BytesLike, offset: int, base_function: int, common: tuple[int, ...], budget: list[int]
) -> list[tuple[int, int]]:
    reader = ByteReader(data, offset)
    kind = reader.u32()
    if kind == UNWIND_SECOND_LEVEL_REGULAR:
        entry_offset, count = reader.u16(), reader.u16()
        budget[0] -= count
        if budget[0] < 0:
            raise ParseError("more compact unwind entries than the limit allows", offset)
        entries = ByteReader(data, offset + entry_offset)
        return [(entries.u32(), entries.u32()) for _ in range(count)]
    if kind == UNWIND_SECOND_LEVEL_COMPRESSED:
        entry_offset, count = reader.u16(), reader.u16()
        encodings_offset, encodings_count = reader.u16(), reader.u16()
        budget[0] -= count + encodings_count  # pages may share their arrays: the encodings are work too
        if budget[0] < 0:
            raise ParseError("more compact unwind entries than the limit allows", offset)
        local = _array(data, offset + encodings_offset, encodings_count, "page encodings")
        entries = ByteReader(data, offset + entry_offset)
        out = []
        for _ in range(count):
            word = entries.u32()
            index = word >> 24
            if index < len(common):
                encoding = common[index]
            elif index - len(common) < len(local):
                encoding = local[index - len(common)]
            else:
                raise ParseError(f"encoding index {index} is outside the common and page encodings", entries.tell() - 4)
            out.append((base_function + (word & 0x00FFFFFF), encoding))
        return out
    raise ParseError(f"unknown second-level page kind {kind}", offset)


def parse_unwind_info(
    data: BytesLike, *, max_entries: int = MAX_COMPACT_ENTRIES, cancelled: Callable[[], bool] | None = None
) -> UnwindInfo:
    """Decode an ``__unwind_info`` section (``data`` starts at the section).

    ld64 gives every first-level index entry its own second-level page and
    lists every function once.  A page that an earlier index entry already
    listed is not decoded again, and only the first entry of a function offset
    is kept.  Each entry and each page-local encoding is a 4-byte word of the
    section, so at most ``len(data) // 4`` of them are decoded (and never more
    than ``max_entries``).  ``cancelled()`` is asked every
    :data:`CANCEL_POLL_EVERY` index entries; when it returns true an empty
    result is returned.
    """
    reader = ByteReader(data)
    version = reader.u32()
    if version != UNWIND_SECTION_VERSION:
        raise ParseError(f"unsupported __unwind_info version {version}", 0)
    common_offset, common_count = reader.u32(), reader.u32()
    personality_offset, personality_count = reader.u32(), reader.u32()
    index_offset, index_count = reader.u32(), reader.u32()
    common = _array(data, common_offset, common_count, "common encodings")
    personalities = _array(data, personality_offset, personality_count, "personality array")
    if index_count > MAX_INDEX_ENTRIES:
        raise ParseError(f"__unwind_info index claims {index_count} entries", 24)
    index_reader = ByteReader(data, index_offset)
    index = [(index_reader.u32(), index_reader.u32(), index_reader.u32()) for _ in range(index_count)]
    budget = [min(max_entries, reader.end // 4)]
    raw: list[tuple[int, int]] = []
    pages_seen: set[int] = set()
    for position, (function_offset, page_offset, _) in enumerate(index[:-1]):
        if cancelled is not None and position % CANCEL_POLL_EVERY == 0 and cancelled():
            return UnwindInfo(version, common, personalities, [], [])
        if page_offset == 0 or page_offset in pages_seen:
            continue
        pages_seen.add(page_offset)
        page = _page(data, page_offset, function_offset, common, budget)
        if page and page[0][0] < function_offset:
            raise ParseError(f"second-level page {position} starts before its index entry", page_offset)
        raw += page
    raw.sort()
    unique: list[tuple[int, int]] = []
    for pair in raw:  # the first pair of each function offset
        if not unique or unique[-1][0] != pair[0]:
            unique.append(pair)
    sentinel = index[-1][0] if index else None
    entries: list[CompactEntry] = []
    for position, (function_offset, encoding) in enumerate(unique):
        following = unique[position + 1][0] if position + 1 < len(unique) else sentinel
        end = following if following is not None and following > function_offset else None
        entries.append(CompactEntry(function_offset, end, encoding))
    lsdas: list[CompactLsda] = []
    if len(index) >= 2:
        start, stop = index[0][2], index[-1][2]
        if stop < start or (stop - start) % 8:
            raise ParseError("malformed LSDA index bounds", index_offset)
        count = (stop - start) // 8
        if count > max_entries:
            raise ParseError(f"LSDA index claims {count} entries", start)
        by_function = {entry.function_offset: entry for entry in entries}
        lsda_reader = ByteReader(data, start)
        for _ in range(count):
            function_offset, lsda_offset = lsda_reader.u32(), lsda_reader.u32()
            entry = by_function.get(function_offset)
            personality = None
            if entry is not None and entry.personality_index:
                if entry.personality_index > len(personalities):
                    raise ParseError(f"personality index {entry.personality_index} is past the personality array", start)
                personality = personalities[entry.personality_index - 1]
            lsdas.append(
                CompactLsda(function_offset, lsda_offset, entry.function_end if entry else None, personality)
            )
    return UnwindInfo(version, common, personalities, entries, lsdas)


def build_unwind_info(
    functions: list[tuple[int, int]],
    *,
    end: int,
    personalities: tuple[int, ...] = (),
    lsdas: tuple[tuple[int, int], ...] = (),
    common: tuple[int, ...] = (),
    compressed: bool = True,
) -> bytes:
    """A one-page ``__unwind_info`` holding ``(function_offset, encoding)`` pairs (for tests).

    ``end`` is the sentinel function offset; ``lsdas`` are ``(function_offset,
    lsda_offset)`` pairs.  Compressed pages use ``common`` first and put any
    other encoding in the page-local table.
    """
    header_size = 28
    common_offset = header_size
    personality_offset = common_offset + 4 * len(common)
    index_offset = personality_offset + 4 * len(personalities)
    lsda_offset = index_offset + 2 * 12
    page_offset = lsda_offset + 8 * len(lsdas)
    first = functions[0][0] if functions else end
    if compressed:
        local: list[int] = []
        words = []
        for function_offset, encoding in functions:
            if encoding in common:
                index = common.index(encoding)
            else:
                if encoding not in local:
                    local.append(encoding)
                index = len(common) + local.index(encoding)
            words.append(index << 24 | (function_offset - first))
        head = (UNWIND_SECOND_LEVEL_COMPRESSED.to_bytes(4, "little") + (12).to_bytes(2, "little")
                + len(words).to_bytes(2, "little") + (12 + 4 * len(words)).to_bytes(2, "little")
                + len(local).to_bytes(2, "little"))  # fmt: skip
        page = head + b"".join(w.to_bytes(4, "little") for w in words) + b"".join(e.to_bytes(4, "little") for e in local)
    else:
        head = UNWIND_SECOND_LEVEL_REGULAR.to_bytes(4, "little") + (8).to_bytes(2, "little") + len(functions).to_bytes(2, "little")
        page = head + b"".join(f.to_bytes(4, "little") + e.to_bytes(4, "little") for f, e in functions)
    out = bytearray()
    for value in (UNWIND_SECTION_VERSION, common_offset, len(common), personality_offset, len(personalities), index_offset, 2):
        out += value.to_bytes(4, "little")
    out += b"".join(value.to_bytes(4, "little") for value in common + personalities)
    out += first.to_bytes(4, "little") + page_offset.to_bytes(4, "little") + lsda_offset.to_bytes(4, "little")
    out += end.to_bytes(4, "little") + bytes(4) + (lsda_offset + 8 * len(lsdas)).to_bytes(4, "little")
    out += b"".join(f.to_bytes(4, "little") + o.to_bytes(4, "little") for f, o in lsdas)
    out += page
    return bytes(out)
