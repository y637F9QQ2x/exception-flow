"""32-bit x86 structured exception handling scope tables (EH3 and EH4).

* ``_except_handler3`` tables are bare arrays of
  ``{EnclosingLevel, FilterFunc, HandlerFunc}`` with ``-1`` as the outermost level.
* ``_except_handler4`` tables start with four frame-relative cookie offsets
  (the GS cookie and its XOR offset, then the EH cookie and its XOR offset)
  and use ``-2`` as the outermost level.

Both layouts are the publicly described ones (for example in Igor
Skochinsky's "Reversing Microsoft Visual C++" articles and angr's MSVC
exception-handling structures); this module is an independent implementation.

The EH4 registration record stores the scope-table pointer XORed with
``__security_cookie``; :func:`parse_scopetable4` decodes such a pointer when a
cookie is supplied.  The header fields locate the frame cookies, which are
stored XORed with ``frame_pointer + xor_offset``; :func:`check_frame_cookies`
undoes that XOR and compares the result with the security cookie.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Callable, Iterable

from .errors import ParseError
from .reader import ByteReader, BytesLike

__all__ = [
    "DEFAULT_SECURITY_COOKIE_X86",
    "EH4Header",
    "EH4ScopeTable",
    "FrameCookieCheck",
    "MAX_FRAME_OFFSET",
    "MAX_SCOPE_ENTRIES",
    "NO_GS_COOKIE",
    "SCOPE_ENTRY_SIZE",
    "ScopeEntry",
    "TRYLEVEL_NONE_EH3",
    "TRYLEVEL_NONE_EH4",
    "build_scopetable3",
    "build_scopetable4",
    "check_frame_cookies",
    "decode_frame_cookie",
    "decode_scopetable_pointer",
    "encode_frame_cookie",
    "encode_scopetable_pointer",
    "guess_scope_table_kind",
    "parse_eh4_scopetable",
    "parse_scopetable3",
    "parse_scopetable4",
]

SCOPE_ENTRY_SIZE = 12
EH4_HEADER_SIZE = 16
TRYLEVEL_NONE_EH3 = -1
TRYLEVEL_NONE_EH4 = -2
NO_GS_COOKIE = -2
"""``GSCookieOffset`` value meaning "this frame has no GS cookie"."""
DEFAULT_SECURITY_COOKIE_X86 = 0xBB40E64E
"""Initial value of ``__security_cookie`` in 32-bit images (randomised at load)."""
MAX_SCOPE_ENTRIES = 4096
MAX_FRAME_OFFSET = 0x1000000
"""Cookie offsets are frame displacements; larger magnitudes are rejected."""

_MASK32 = 0xFFFFFFFF
_ENTRY = struct.Struct("<iII")
_HEADER = struct.Struct("<iiii")


@dataclass(frozen=True)
class ScopeEntry:
    """One scope record.  ``filter_addr == 0`` marks a ``__finally`` block."""

    enclosing_level: int
    filter_addr: int
    handler_addr: int

    @property
    def is_finally(self) -> bool:
        return self.filter_addr == 0


@dataclass(frozen=True)
class EH4Header:
    """The four frame-relative cookie displacements of an EH4 scope table."""

    gs_cookie_offset: int
    gs_cookie_xor_offset: int
    eh_cookie_offset: int
    eh_cookie_xor_offset: int

    @property
    def has_gs_cookie(self) -> bool:
        return self.gs_cookie_offset != NO_GS_COOKIE


@dataclass(frozen=True)
class EH4ScopeTable:
    offset: int
    header: EH4Header
    entries: list[ScopeEntry]


@dataclass(frozen=True)
class FrameCookieCheck:
    """Decoded frame cookies; ``gs_ok`` is ``None`` when the frame has no GS cookie."""

    eh_cookie: int
    eh_ok: bool
    gs_cookie: int | None
    gs_ok: bool | None


def _entry_problem(
    index: int, level: int, filter_addr: int, handler_addr: int, outermost: int, is_code: Callable[[int], bool] | None
) -> str | None:
    if level != outermost and not 0 <= level < index:
        return f"scope entry #{index} has enclosing level {level}"
    if handler_addr == 0:
        return f"scope entry #{index} has no handler"
    if is_code is not None:
        if not is_code(handler_addr):
            return f"scope entry #{index} handler {handler_addr:#x} is not code"
        if filter_addr and not is_code(filter_addr):
            return f"scope entry #{index} filter {filter_addr:#x} is not code"
    return None


def _parse_entries(
    reader: ByteReader,
    count: int | None,
    max_entries: int,
    is_code: Callable[[int], bool] | None,
    outermost: int,
) -> list[ScopeEntry]:
    if count is not None:
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError("count must be an int or None")
        if not 0 <= count <= max_entries:
            raise ParseError(f"scope entry count {count} outside [0, {max_entries}]")
    limit = max_entries if count is None else count
    entries: list[ScopeEntry] = []
    for index in range(limit):
        position = reader.tell()
        if reader.remaining < SCOPE_ENTRY_SIZE:
            if count is not None:
                raise ParseError(f"scope table truncated at entry #{index}", position)
            break
        level, filter_addr, handler_addr = reader.s32(), reader.u32(), reader.u32()
        problem = _entry_problem(index, level, filter_addr, handler_addr, outermost, is_code)
        if problem is not None:
            if count is not None:
                raise ParseError(problem, position)
            break
        entries.append(ScopeEntry(level, filter_addr, handler_addr))
    return entries


def parse_scopetable3(
    data: BytesLike,
    offset: int,
    *,
    count: int | None = None,
    max_entries: int = MAX_SCOPE_ENTRIES,
    is_code: Callable[[int], bool] | None = None,
) -> list[ScopeEntry]:
    """Parse an ``_except_handler3`` scope table at ``offset``.

    The table length is not stored in the image.  With ``count`` every entry
    must be valid; without it, entries are read until the first one that is
    implausible (enclosing level not ``-1`` and not a lower index, a null
    handler, or an address rejected by ``is_code``) or until the data ends.
    """
    return _parse_entries(ByteReader(data, offset), count, max_entries, is_code, TRYLEVEL_NONE_EH3)


def decode_scopetable_pointer(encoded: int, cookie: int) -> int:
    """The scope-table address an EH4 registration record holds as ``table ^ __security_cookie``."""
    return (encoded ^ cookie) & _MASK32


def encode_scopetable_pointer(table_address: int, cookie: int) -> int:
    """The value an EH4 prolog stores: ``scopetable ^ __security_cookie``."""
    return (table_address ^ cookie) & _MASK32


def decode_frame_cookie(stored: int, frame_pointer: int, xor_offset: int) -> int:
    """Undo ``stored = cookie ^ (frame_pointer + xor_offset)``."""
    return (stored ^ (frame_pointer + xor_offset)) & _MASK32


def encode_frame_cookie(cookie: int, frame_pointer: int, xor_offset: int) -> int:
    return (cookie ^ (frame_pointer + xor_offset)) & _MASK32


def parse_eh4_scopetable(
    data: BytesLike,
    offset: int,
    cookie: int | None = None,
    *,
    base: int = 0,
    count: int | None = None,
    max_entries: int = MAX_SCOPE_ENTRIES,
    is_code: Callable[[int], bool] | None = None,
) -> EH4ScopeTable:
    """Parse an ``_except_handler4`` scope table (header and records).

    Without ``cookie``, ``offset`` is the table's position in ``data``.  With
    ``cookie``, ``offset`` is the *encoded* pointer stored in an EH4
    registration record: it is decoded with :func:`decode_scopetable_pointer`
    and converted to a position by subtracting ``base`` (the address of
    ``data[0]``).
    """
    position = offset if cookie is None else decode_scopetable_pointer(offset, cookie) - base
    reader = ByteReader(data, position)
    header = EH4Header(reader.s32(), reader.s32(), reader.s32(), reader.s32())
    values = [header.eh_cookie_offset, header.eh_cookie_xor_offset]
    if header.has_gs_cookie:
        values += [header.gs_cookie_offset, header.gs_cookie_xor_offset]
    if any(abs(value) > MAX_FRAME_OFFSET for value in values):
        raise ParseError("implausible EH4 cookie offsets", position)
    entries = _parse_entries(reader, count, max_entries, is_code, TRYLEVEL_NONE_EH4)
    return EH4ScopeTable(position, header, entries)


def parse_scopetable4(
    data: BytesLike,
    offset: int,
    cookie: int | None = None,
    *,
    base: int = 0,
    count: int | None = None,
    max_entries: int = MAX_SCOPE_ENTRIES,
    is_code: Callable[[int], bool] | None = None,
) -> list[ScopeEntry]:
    """The records of :func:`parse_eh4_scopetable`."""
    return parse_eh4_scopetable(
        data, offset, cookie, base=base, count=count, max_entries=max_entries, is_code=is_code
    ).entries


def guess_scope_table_kind(
    data: BytesLike, offset: int, *, is_code: Callable[[int], bool] | None = None
) -> str | None:
    """``"eh3"``, ``"eh4"`` or ``None`` for a scope table whose handler routine is unknown.

    The two layouts cannot both be read from the same bytes: an EH3 table
    starts with the outermost level ``-1`` followed by code addresses, which
    an EH4 header rejects as cookie offsets, and an EH4 table's first record
    has enclosing level ``-2``, which EH3 rejects.
    """
    try:
        if parse_scopetable3(data, offset, is_code=is_code):
            return "eh3"
    except ParseError:
        pass
    try:
        if parse_eh4_scopetable(data, offset, is_code=is_code).entries:
            return "eh4"
    except ParseError:
        pass
    return None


def check_frame_cookies(
    header: EH4Header, frame: BytesLike, frame_base: int, frame_pointer: int, cookie: int
) -> FrameCookieCheck:
    """Undo the XOR of the frame's EH (and GS) cookie and compare each with the security cookie.

    ``frame`` is a snapshot of stack memory starting at address ``frame_base``
    and ``frame_pointer`` is the establisher frame (EBP) value.
    """
    expected = cookie & _MASK32

    def stored_at(displacement: int) -> int:
        return ByteReader(frame, frame_pointer + displacement - frame_base).u32()

    eh_cookie = decode_frame_cookie(stored_at(header.eh_cookie_offset), frame_pointer, header.eh_cookie_xor_offset)
    gs_cookie = gs_ok = None
    if header.has_gs_cookie:
        gs_cookie = decode_frame_cookie(stored_at(header.gs_cookie_offset), frame_pointer, header.gs_cookie_xor_offset)
        gs_ok = gs_cookie == expected
    return FrameCookieCheck(eh_cookie, eh_cookie == expected, gs_cookie, gs_ok)


def build_scopetable3(entries: Iterable[ScopeEntry]) -> bytes:
    return b"".join(_ENTRY.pack(e.enclosing_level, e.filter_addr, e.handler_addr) for e in entries)


def build_scopetable4(header: EH4Header, entries: Iterable[ScopeEntry]) -> bytes:
    head = _HEADER.pack(
        header.gs_cookie_offset, header.gs_cookie_xor_offset, header.eh_cookie_offset, header.eh_cookie_xor_offset
    )
    return head + build_scopetable3(entries)
