"""MSVC C++ exception metadata.

* ``FuncInfo`` (``__CxxFrameHandler3`` and older), magic numbers
  ``0x19930520``-``0x19930522``.  On x86 the table pointers are virtual
  addresses; on x64 they are RVAs and ``HandlerType`` carries ``dispFrame``.
* ``FuncInfo4`` (``__CxxFrameHandler4``, x64): the compressed format that
  Microsoft introduced on its C++ Team Blog ("Making C++ Exception Handling
  Smaller On x64"), with a header byte whose bits select the optional fields,
  variable-length integers, delta-encoded IP-to-state maps and unwind entries
  that link to their target state by a backwards byte offset.  The table
  encodings are checked against the compiler's own output in the tests.

``base`` is the pointer value (VA on x86, RVA on x64) that corresponds to
``data[0]``; table pointers are converted to positions as ``pointer - base``.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

from .errors import ParseError
from .layout import Layout
from .reader import ByteReader, BytesLike

__all__ = [
    "EH_MAGIC_NUMBER1",
    "EH_MAGIC_NUMBER2",
    "EH_MAGIC_NUMBER3",
    "FI4_BBT",
    "FI4_EHS",
    "FI4_IS_CATCH",
    "FI4_IS_SEPARATED",
    "FI4_NO_EXCEPT",
    "FI4_RESERVED",
    "FI4_TRY_BLOCK_MAP",
    "FI4_UNWIND_MAP",
    "FI_EHNOEXCEPT_FLAG",
    "FI_EHS_FLAG",
    "FuncInfo",
    "HT4_ADJECTIVES",
    "HT4_CONT_IS_RVA",
    "HT4_DISP_CATCH_OBJ",
    "HT4_DISP_TYPE",
    "HT_IsConst",
    "HT_IsReference",
    "HT_IsStdDotDot",
    "HT_IsVolatile",
    "HandlerType",
    "IPStateEntry",
    "MAX_STATES",
    "TryBlockMap",
    "UW4_DTOR_WITH_OBJ",
    "UW4_DTOR_WITH_PTR_TO_OBJ",
    "UW4_NO_UW",
    "UW4_RVA",
    "UnwindMapEntry",
    "build_funcinfo",
    "build_funcinfo4",
    "encode_fh4_uint",
    "parse_funcinfo",
    "parse_funcinfo4",
    "read_fh4_uint",
]

EH_MAGIC_NUMBER1 = 0x19930520
EH_MAGIC_NUMBER2 = 0x19930521
"""FuncInfo has ``pESTypeList``."""
EH_MAGIC_NUMBER3 = 0x19930522
"""FuncInfo has ``EHFlags``."""
_MAGICS = (EH_MAGIC_NUMBER1, EH_MAGIC_NUMBER2, EH_MAGIC_NUMBER3)
_MAGIC_MASK = 0x1FFFFFFF

FI_EHS_FLAG = 0x1
FI_EHNOEXCEPT_FLAG = 0x4

HT_IsConst = 0x01
HT_IsVolatile = 0x02
HT_IsReference = 0x08
HT_IsStdDotDot = 0x40

FI4_IS_CATCH = 0x01
FI4_IS_SEPARATED = 0x02
FI4_BBT = 0x04
FI4_UNWIND_MAP = 0x08
FI4_TRY_BLOCK_MAP = 0x10
FI4_EHS = 0x20
FI4_NO_EXCEPT = 0x40
FI4_RESERVED = 0x80

HT4_ADJECTIVES = 0x01
HT4_DISP_TYPE = 0x02
HT4_DISP_CATCH_OBJ = 0x04
HT4_CONT_IS_RVA = 0x08
_HT4_CONT_SHIFT = 4
_CONT_COUNTS = (0, 1, 2, 0)  # contAddr NONE, ONE, TWO, RESERVED

UW4_NO_UW = 0
UW4_DTOR_WITH_OBJ = 1
UW4_DTOR_WITH_PTR_TO_OBJ = 2
UW4_RVA = 3

MAX_STATES = 0x40000
MAX_TRY_BLOCKS = 0x10000
MAX_CATCHES = 0x1000
MAX_IP_MAP_ENTRIES = 0x100000
MAX_SEGMENTS = 0x1000
MAX_TYPE_NAME = 0x1000
MAX_TOTAL_RECORDS = 0x200000
"""Upper bound on all records decoded for one FuncInfo (tables may share storage)."""
MAX_TOTAL_CATCHES = 0x4000
"""Upper bound on all catch handlers decoded for one FuncInfo; try blocks may share one handler array."""
MAX_TYPE_NAME_BYTES = 0x1000000
"""Upper bound on the distinct type-name text decoded for one FuncInfo (16 MiB)."""

_FH4_MAX_MARKER_ONES = 4
"""Four low one bits in the first byte announce a plain 32-bit value."""
_U32_LIMIT = 1 << 32


# --------------------------------------------------------------------- models


@dataclass(frozen=True)
class UnwindMapEntry:
    """``to_state`` is the state reached after running ``action`` (0 = no action).

    ``kind`` and ``object_offset`` are only set for FuncInfo4 entries.
    """

    to_state: int
    action: int
    kind: int | None = None
    object_offset: int | None = None


@dataclass(frozen=True)
class HandlerType:
    """One ``catch`` clause.  ``type_addr == 0`` (or an empty name) is ``catch(...)``."""

    adjectives: int
    type_rtti_name: str | None
    catch_obj_offset: int
    handler_addr: int
    type_addr: int = 0
    frame_offset: int | None = None
    header: int | None = None
    continuations: tuple[int, ...] = ()

    @property
    def is_catch_all(self) -> bool:
        return self.type_addr == 0 or self.type_rtti_name == ""

    @property
    def is_reference(self) -> bool:
        return bool(self.adjectives & HT_IsReference)

    @property
    def is_const(self) -> bool:
        return bool(self.adjectives & HT_IsConst)

    @property
    def is_volatile(self) -> bool:
        return bool(self.adjectives & HT_IsVolatile)


@dataclass(frozen=True)
class TryBlockMap:
    """A try block: states ``[try_low, try_high]``, catch states up to ``catch_high``."""

    try_low: int
    try_high: int
    catch_high: int
    handlers: list[HandlerType]
    handler_array_addr: int = 0

    def covers(self, state: int) -> bool:
        return self.try_low <= state <= self.try_high


@dataclass(frozen=True)
class IPStateEntry:
    """From ``ip`` (an RVA) on, until the next entry, the EH state is ``state``."""

    ip: int
    state: int


@dataclass(frozen=True)
class FuncInfo:
    """Decoded C++ EH function information (``version`` 3 = FuncInfo, 4 = FuncInfo4)."""

    version: int
    magic: int
    max_state: int
    unwind_map: list[UnwindMapEntry]
    try_blocks: list[TryBlockMap]
    ip_to_state: list[IPStateEntry]
    offset: int = 0
    size: int = 0
    x64: bool = True
    bbt_flags: int = 0
    unwind_map_addr: int = 0
    try_block_map_addr: int = 0
    ip_to_state_addr: int = 0
    unwind_help: int | None = None
    es_type_list: int | None = None
    eh_flags: int | None = None
    header: int | None = None
    frame_offset: int | None = None
    segment_map_addr: int | None = None
    segments: list[tuple[int, int]] = field(default_factory=list)
    function_start: int = 0

    @property
    def is_catch_funclet(self) -> bool:
        return self.version == 4 and bool((self.header or 0) & FI4_IS_CATCH)

    @property
    def ehs(self) -> bool:
        """Compiled with ``/EHs`` (synchronous exceptions only)."""
        if self.version == 4:
            return bool((self.header or 0) & FI4_EHS)
        return bool((self.eh_flags or 0) & FI_EHS_FLAG)

    @property
    def noexcept(self) -> bool:
        if self.version == 4:
            return bool((self.header or 0) & FI4_NO_EXCEPT)
        return bool((self.eh_flags or 0) & FI_EHNOEXCEPT_FLAG)


class _Budget:
    """Caps the total work of one parse (tables may alias each other)."""

    __slots__ = ("left",)

    def __init__(self, total: int) -> None:
        self.left = total

    def take(self, count: int, offset: int | None = None) -> None:
        if count > self.left:
            raise ParseError("FuncInfo decodes more records than the limit allows", offset)
        self.left -= count


def _check_count(count: int, limit: int, what: str, offset: int | None) -> int:
    if not 0 <= count <= limit:
        raise ParseError(f"{what} count {count} outside [0, {limit}]", offset)
    return count


def _type_name(data: BytesLike, type_addr: int, base: int, x64: bool) -> str | None:
    """The decorated name stored in the TypeDescriptor at ``type_addr``, if readable."""
    if type_addr == 0:
        return None
    position = type_addr - base + (16 if x64 else 8)
    try:
        raw = ByteReader(data, position).cstring(MAX_TYPE_NAME)
    except ParseError:
        return None
    return raw.decode("utf-8", "replace")


class _TypeNames:
    """The type names of one parse: each TypeDescriptor is decoded once, and the text decoded in all is capped.

    Handlers that share a TypeDescriptor share one ``str``; descriptors at
    distinct (possibly overlapping) addresses are charged to ``left``.
    """

    __slots__ = ("data", "base", "x64", "cache", "left")

    def __init__(self, data: BytesLike, base: int, x64: bool, limit: int) -> None:
        self.data = data
        self.base = base
        self.x64 = x64
        self.cache: dict[int, str | None] = {}
        self.left = limit

    def get(self, type_addr: int) -> str | None:
        if type_addr in self.cache:
            return self.cache[type_addr]
        name = _type_name(self.data, type_addr, self.base, self.x64)
        if name is not None:
            self.left -= len(name) + 1
            if self.left < 0:
                raise ParseError("FuncInfo type names exceed the limit", None)
        self.cache[type_addr] = name
        return name


# ------------------------------------------------------------------ FuncInfo


def _table(data: BytesLike, pointer: int, count: int, entry_size: int, base: int, what: str) -> ByteReader:
    if pointer == 0:
        raise ParseError(f"{what} has {count} entries but a null pointer")
    reader = ByteReader(data, pointer - base)
    if reader.remaining < count * entry_size:
        raise ParseError(f"{what} truncated: {count} entries of {entry_size} bytes", reader.tell())
    return reader


def parse_funcinfo(
    data: BytesLike,
    offset: int,
    *,
    x64: bool = False,
    base: int = 0,
    max_records: int = MAX_TOTAL_RECORDS,
    max_catches: int = MAX_TOTAL_CATCHES,
    max_name_bytes: int = MAX_TYPE_NAME_BYTES,
) -> FuncInfo:
    """Decode a ``__CxxFrameHandler3`` FuncInfo and the tables it points to.

    At most ``max_records`` records, ``max_catches`` catch handlers and
    ``max_name_bytes`` of distinct type-name text are decoded (try blocks may
    share their handler arrays); handlers naming one TypeDescriptor share its name.
    """
    reader = ByteReader(data, offset)
    raw_magic = reader.u32()
    magic = raw_magic & _MAGIC_MASK
    if magic not in _MAGICS:
        raise ParseError(f"FuncInfo magic {raw_magic:#010x} is not 0x19930520-0x19930522", offset)
    max_state = _check_count(reader.s32(), MAX_STATES, "maxState", offset)
    unwind_ptr = reader.u32()
    n_try = _check_count(reader.u32(), MAX_TRY_BLOCKS, "try block", offset)
    try_ptr = reader.u32()
    n_ip = _check_count(reader.u32(), MAX_IP_MAP_ENTRIES, "IP-to-state", offset)
    ip_ptr = reader.u32()
    unwind_help = reader.s32() if x64 else None
    es_type_list = reader.u32() if magic >= EH_MAGIC_NUMBER2 else None
    eh_flags = reader.u32() if magic >= EH_MAGIC_NUMBER3 else None
    size = reader.tell() - offset
    budget = _Budget(max_records)
    budget.take(max_state + n_try + n_ip, offset)
    catches = _Budget(max_catches)
    names = _TypeNames(data, base, x64, max_name_bytes)

    unwind_map: list[UnwindMapEntry] = []
    if max_state:
        table = _table(data, unwind_ptr, max_state, 8, base, "unwind map")
        for index in range(max_state):
            to_state, action = table.s32(), table.u32()
            if not -1 <= to_state < max_state:
                raise ParseError(f"unwind map entry {index} goes to invalid state {to_state}", table.tell() - 8)
            unwind_map.append(UnwindMapEntry(to_state, action))

    try_blocks: list[TryBlockMap] = []
    if n_try:
        table = _table(data, try_ptr, n_try, 20, base, "try block map")
        for index in range(n_try):
            position = table.tell()
            low, high, catch_high = table.s32(), table.s32(), table.s32()
            n_catches = _check_count(table.s32(), MAX_CATCHES, "catch", position)
            handler_ptr = table.u32()
            if not 0 <= low <= high <= catch_high < max_state:
                raise ParseError(f"try block {index} has invalid states {low}/{high}/{catch_high}", position)
            budget.take(n_catches, position)
            catches.take(n_catches, position)
            handlers: list[HandlerType] = []
            if n_catches:
                entry_size = 20 if x64 else 16
                array = _table(data, handler_ptr, n_catches, entry_size, base, "handler array")
                for _ in range(n_catches):
                    adjectives, type_addr, catch_obj, handler = array.u32(), array.u32(), array.s32(), array.u32()
                    frame = array.s32() if x64 else None
                    handlers.append(
                        HandlerType(
                            adjectives,
                            names.get(type_addr),
                            catch_obj,
                            handler,
                            type_addr=type_addr,
                            frame_offset=frame,
                        )
                    )
            try_blocks.append(TryBlockMap(low, high, catch_high, handlers, handler_ptr))

    ip_to_state: list[IPStateEntry] = []
    if n_ip:
        table = _table(data, ip_ptr, n_ip, 8, base, "IP-to-state map")
        for index in range(n_ip):
            ip, state = table.u32(), table.s32()
            if state < -1:
                raise ParseError(f"IP-to-state entry {index} has invalid state {state}", table.tell() - 8)
            ip_to_state.append(IPStateEntry(ip, state))

    return FuncInfo(
        version=3,
        magic=magic,
        max_state=max_state,
        unwind_map=unwind_map,
        try_blocks=try_blocks,
        ip_to_state=ip_to_state,
        offset=offset,
        size=size,
        x64=x64,
        bbt_flags=raw_magic >> 29,
        unwind_map_addr=unwind_ptr,
        try_block_map_addr=try_ptr,
        ip_to_state_addr=ip_ptr,
        unwind_help=unwind_help,
        es_type_list=es_type_list,
        eh_flags=eh_flags,
    )


# ----------------------------------------------------------------- FuncInfo4


def read_fh4_uint(reader: ByteReader) -> int:
    """Decode one FuncInfo4 variable-length unsigned integer.

    The run of one bits at the bottom of the first byte gives the size: no
    one bit means 1 byte, one bit 2 bytes, two bits 3 bytes and three bits 4
    bytes; the little-endian number those bytes form, shifted right by the
    size, is the value (7, 14, 21 or 28 bits).  Four one bits (``xxxx1111``)
    mean that a plain 32-bit little-endian value follows (5 bytes in all).
    """
    first = reader.peek_u8()
    ones = 0
    while ones < _FH4_MAX_MARKER_ONES and first >> ones & 1:
        ones += 1
    if ones == _FH4_MAX_MARKER_ONES:
        return int.from_bytes(reader.read_bytes(5)[1:], "little")
    size = ones + 1
    return int.from_bytes(reader.read_bytes(size), "little") >> size


def encode_fh4_uint(value: int) -> bytes:
    """The shortest encoding of ``value`` that :func:`read_fh4_uint` reads back."""
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < _U32_LIMIT:
        raise ValueError("FH4 integers must be in [0, 2**32)")
    for size in range(1, _FH4_MAX_MARKER_ONES + 1):
        if value >> (7 * size) == 0:
            marker = (1 << (size - 1)) - 1  # size - 1 one bits, then the zero bit below the value
            return (value << size | marker).to_bytes(size, "little")
    return bytes((0x0F,)) + value.to_bytes(4, "little")


def _reader_at(data: BytesLike, rva: int, base: int, what: str) -> ByteReader:
    try:
        return ByteReader(data, rva - base)
    except ParseError:
        raise ParseError(f"{what} RVA {rva:#x} is outside the data") from None


def _fh4_unwind_map(data: BytesLike, rva: int, base: int, budget: _Budget) -> list[UnwindMapEntry]:
    reader = _reader_at(data, rva, base, "unwind map")
    count = _check_count(read_fh4_uint(reader), MAX_STATES, "unwind map", reader.tell())
    budget.take(count, reader.tell())
    buffer_start = reader.tell()
    raw: list[tuple[int, int, int, int, int | None]] = []
    for _ in range(count):
        start = reader.tell()
        packed = read_fh4_uint(reader)
        kind, next_offset = packed & 0b11, packed >> 2
        action = 0
        obj = None
        if kind in (UW4_DTOR_WITH_OBJ, UW4_DTOR_WITH_PTR_TO_OBJ):
            action = reader.s32()
            obj = read_fh4_uint(reader)
        elif kind == UW4_RVA:
            action = reader.s32()
        raw.append((start, next_offset, kind, action, obj))
    index_of = {start: index for index, (start, *_rest) in enumerate(raw)}
    entries = []
    for index, (start, next_offset, kind, action, obj) in enumerate(raw):
        if next_offset == 0:
            raise ParseError(f"unwind entry {index} links to itself", start)
        target = start - next_offset
        if target < buffer_start:
            to_state = -1
        else:
            found = index_of.get(target)
            if found is None:
                raise ParseError(f"unwind entry {index} links into the middle of an entry", start)
            to_state = found
        entries.append(UnwindMapEntry(to_state, action, kind, obj))
    return entries


def _fh4_handlers(
    data: BytesLike, rva: int, base: int, function_start: int, budget: _Budget, catches: _Budget, names: _TypeNames
) -> list[HandlerType]:
    reader = _reader_at(data, rva, base, "handler map")
    count = _check_count(read_fh4_uint(reader), MAX_CATCHES, "catch", reader.tell())
    budget.take(count, reader.tell())
    catches.take(count, reader.tell())
    handlers = []
    for _ in range(count):
        header = reader.u8()
        adjectives = read_fh4_uint(reader) if header & HT4_ADJECTIVES else 0
        type_addr = reader.s32() if header & HT4_DISP_TYPE else 0
        catch_obj = read_fh4_uint(reader) if header & HT4_DISP_CATCH_OBJ else 0
        handler = reader.s32()
        continuations = []
        for _ in range(_CONT_COUNTS[(header >> _HT4_CONT_SHIFT) & 0b11]):
            if header & HT4_CONT_IS_RVA:
                continuations.append(reader.s32())
            else:
                continuations.append(function_start + read_fh4_uint(reader))
        handlers.append(
            HandlerType(
                adjectives,
                names.get(type_addr),
                catch_obj,
                handler,
                type_addr=type_addr,
                header=header,
                continuations=tuple(continuations),
            )
        )
    return handlers


def _fh4_try_blocks(
    data: BytesLike,
    rva: int,
    base: int,
    function_start: int,
    max_state: int,
    budget: _Budget,
    catches: _Budget,
    names: _TypeNames,
) -> list[TryBlockMap]:
    reader = _reader_at(data, rva, base, "try block map")
    count = _check_count(read_fh4_uint(reader), MAX_TRY_BLOCKS, "try block", reader.tell())
    budget.take(count, reader.tell())
    blocks = []
    for index in range(count):
        position = reader.tell()
        low, high, catch_high = read_fh4_uint(reader), read_fh4_uint(reader), read_fh4_uint(reader)
        handler_rva = reader.s32()
        if not low <= high <= catch_high < max_state:
            raise ParseError(f"try block {index} has invalid states {low}/{high}/{catch_high}", position)
        handlers = _fh4_handlers(data, handler_rva, base, function_start, budget, catches, names) if handler_rva else []
        blocks.append(TryBlockMap(low, high, catch_high, handlers, handler_rva))
    return blocks


def _fh4_ip_map(data: BytesLike, rva: int, base: int, function_start: int, budget: _Budget) -> list[IPStateEntry]:
    reader = _reader_at(data, rva, base, "IP-to-state map")
    count = _check_count(read_fh4_uint(reader), MAX_IP_MAP_ENTRIES, "IP-to-state", reader.tell())
    budget.take(count, reader.tell())
    entries = []
    ip = function_start
    for _ in range(count):
        position = reader.tell()
        ip += read_fh4_uint(reader)
        state = read_fh4_uint(reader) - 1
        if ip >= _U32_LIMIT:
            raise ParseError("IP-to-state map runs past the 32-bit address space", position)
        entries.append(IPStateEntry(ip, state))
    return entries


def parse_funcinfo4(
    data: BytesLike,
    offset: int,
    *,
    base: int = 0,
    function_start: int = 0,
    max_records: int = MAX_TOTAL_RECORDS,
    max_catches: int = MAX_TOTAL_CATCHES,
    max_name_bytes: int = MAX_TYPE_NAME_BYTES,
) -> FuncInfo:
    """Decode a compressed ``__CxxFrameHandler4`` FuncInfo4 and its tables.

    ``function_start`` is the RVA of the function (or code segment) the
    metadata belongs to: IP-to-state entries and function-relative
    continuation addresses are relative to it, and it selects the entry of a
    separated-code segment table.  The limits are those of :func:`parse_funcinfo`.
    """
    reader = ByteReader(data, offset)
    header = reader.u8()
    if header & FI4_RESERVED:
        raise ParseError(f"FuncInfo4 header {header:#04x} has the reserved bit set", offset)
    bbt_flags = read_fh4_uint(reader) if header & FI4_BBT else 0
    unwind_rva = reader.s32() if header & FI4_UNWIND_MAP else 0
    try_rva = reader.s32() if header & FI4_TRY_BLOCK_MAP else 0
    segment_map_rva = None
    segments: list[tuple[int, int]] = []
    budget = _Budget(max_records)
    if header & FI4_IS_SEPARATED:
        segment_map_rva = reader.s32()
        if segment_map_rva == 0:
            raise ParseError("separated FuncInfo4 without a segment table", offset)
        table = _reader_at(data, segment_map_rva, base, "segment table")
        count = _check_count(read_fh4_uint(table), MAX_SEGMENTS, "segment", table.tell())
        budget.take(count)
        for _ in range(count):
            segments.append((table.s32(), table.s32()))
        found = [ip_map for start, ip_map in segments if start == function_start]
        if not found:
            starts = ", ".join(f"{start:#x}" for start, _ in segments[:8]) or "none"
            raise ParseError(
                f"separated FuncInfo4 has no code segment starting at {function_start:#x} (segments: {starts})", offset
            )
        ip_rva = found[0]
    else:
        ip_rva = reader.s32()
    frame_offset = read_fh4_uint(reader) if header & FI4_IS_CATCH else None
    size = reader.tell() - offset

    unwind_map = _fh4_unwind_map(data, unwind_rva, base, budget) if unwind_rva else []
    catches = _Budget(max_catches)
    names = _TypeNames(data, base, True, max_name_bytes)
    try_blocks = (_fh4_try_blocks(data, try_rva, base, function_start, len(unwind_map), budget, catches, names)
                  if try_rva else [])  # fmt: skip
    ip_to_state = _fh4_ip_map(data, ip_rva, base, function_start, budget) if ip_rva else []
    return FuncInfo(
        version=4,
        magic=0,
        max_state=len(unwind_map),
        unwind_map=unwind_map,
        try_blocks=try_blocks,
        ip_to_state=ip_to_state,
        offset=offset,
        size=size,
        x64=True,
        bbt_flags=bbt_flags,
        unwind_map_addr=unwind_rva,
        try_block_map_addr=try_rva,
        ip_to_state_addr=ip_rva,
        header=header,
        frame_offset=frame_offset,
        segment_map_addr=segment_map_rva,
        segments=segments,
        function_start=function_start,
    )


# ------------------------------------------------------------------ builders


def _type_descriptor(name: str, x64: bool) -> bytes:
    return bytes(16 if x64 else 8) + name.encode("utf-8") + b"\x00"


def _put_types(layout: Layout, handlers: list[HandlerType], base: int, x64: bool) -> None:
    for handler in handlers:
        if handler.type_addr and handler.type_rtti_name is not None:
            layout.put(handler.type_addr - base, _type_descriptor(handler.type_rtti_name, x64))


def build_funcinfo(info: FuncInfo, *, base: int = 0) -> bytes:
    """Lay out a FuncInfo (version 3) and its tables at the addresses it records.

    The result covers ``data[0:end]``: the FuncInfo is placed at
    ``info.offset`` and every table at ``address - base``.
    """
    if info.version != 3 or info.magic not in _MAGICS or not 0 <= info.bbt_flags <= 7:
        raise ValueError("build_funcinfo needs a version 3 FuncInfo with a known magic number")
    if info.max_state != len(info.unwind_map):
        raise ValueError("max_state must equal the number of unwind map entries")
    words = [
        ("I", info.magic | info.bbt_flags << 29),
        ("i", info.max_state),
        ("I", info.unwind_map_addr),
        ("I", len(info.try_blocks)),
        ("I", info.try_block_map_addr),
        ("I", len(info.ip_to_state)),
        ("I", info.ip_to_state_addr),
    ]
    if info.x64:
        words.append(("i", info.unwind_help or 0))
    if info.magic >= EH_MAGIC_NUMBER2:
        words.append(("I", info.es_type_list or 0))
    if info.magic >= EH_MAGIC_NUMBER3:
        words.append(("I", info.eh_flags or 0))
    layout = Layout()
    layout.put(info.offset, struct.pack("<" + "".join(code for code, _ in words), *(value for _, value in words)))
    if info.unwind_map:
        layout.put(
            info.unwind_map_addr - base,
            b"".join(struct.pack("<iI", entry.to_state, entry.action) for entry in info.unwind_map),
        )
    if info.try_blocks:
        layout.put(
            info.try_block_map_addr - base,
            b"".join(
                struct.pack("<iiiiI", tb.try_low, tb.try_high, tb.catch_high, len(tb.handlers), tb.handler_array_addr)
                for tb in info.try_blocks
            ),
        )
        for tb in info.try_blocks:
            if not tb.handlers:
                continue
            if info.x64:
                array = b"".join(
                    struct.pack(
                        "<IIiIi", h.adjectives, h.type_addr, h.catch_obj_offset, h.handler_addr, h.frame_offset or 0
                    )
                    for h in tb.handlers
                )
            else:
                array = b"".join(
                    struct.pack("<IIiI", h.adjectives, h.type_addr, h.catch_obj_offset, h.handler_addr)
                    for h in tb.handlers
                )
            layout.put(tb.handler_array_addr - base, array)
            _put_types(layout, tb.handlers, base, info.x64)
    if info.ip_to_state:
        layout.put(
            info.ip_to_state_addr - base,
            b"".join(struct.pack("<Ii", entry.ip, entry.state) for entry in info.ip_to_state),
        )
    return layout.to_bytes()


def _fh4_handler_bytes(handler: HandlerType, function_start: int) -> bytes:
    header = handler.header
    if header is None or not 0 <= header <= 0xFF:
        raise ValueError("FuncInfo4 handlers need an 8-bit header")
    out = bytearray((header,))
    if header & HT4_ADJECTIVES:
        out += encode_fh4_uint(handler.adjectives)
    elif handler.adjectives:
        raise ValueError("adjectives need the HT4_ADJECTIVES header bit")
    if header & HT4_DISP_TYPE:
        out += struct.pack("<i", handler.type_addr)
    elif handler.type_addr:
        raise ValueError("type_addr needs the HT4_DISP_TYPE header bit")
    if header & HT4_DISP_CATCH_OBJ:
        out += encode_fh4_uint(handler.catch_obj_offset)
    elif handler.catch_obj_offset:
        raise ValueError("catch_obj_offset needs the HT4_DISP_CATCH_OBJ header bit")
    out += struct.pack("<i", handler.handler_addr)
    expected = _CONT_COUNTS[(header >> _HT4_CONT_SHIFT) & 0b11]
    if len(handler.continuations) != expected:
        raise ValueError(f"header announces {expected} continuation address(es)")
    for address in handler.continuations:
        if header & HT4_CONT_IS_RVA:
            out += struct.pack("<i", address)
        else:
            out += encode_fh4_uint(address - function_start)
    return bytes(out)


def build_funcinfo4(info: FuncInfo, *, base: int = 0) -> bytes:
    """Lay out a FuncInfo4 and its compressed tables at the RVAs it records."""
    header = info.header
    if info.version != 4 or header is None or not 0 <= header <= 0x7F:
        raise ValueError("build_funcinfo4 needs a version 4 FuncInfo with a valid header")
    start = info.function_start
    out = bytearray((header,))
    if header & FI4_BBT:
        out += encode_fh4_uint(info.bbt_flags)
    if header & FI4_UNWIND_MAP:
        out += struct.pack("<i", info.unwind_map_addr)
    if header & FI4_TRY_BLOCK_MAP:
        out += struct.pack("<i", info.try_block_map_addr)
    if header & FI4_IS_SEPARATED:
        if not info.segment_map_addr:
            raise ValueError("separated FuncInfo4 needs segment_map_addr")
        out += struct.pack("<i", info.segment_map_addr)
    else:
        out += struct.pack("<i", info.ip_to_state_addr)
    if header & FI4_IS_CATCH:
        out += encode_fh4_uint(info.frame_offset or 0)
    layout = Layout()
    layout.put(info.offset, bytes(out))

    if header & FI4_UNWIND_MAP and info.unwind_map_addr:
        table = bytearray(encode_fh4_uint(len(info.unwind_map)))
        origin = info.unwind_map_addr - base
        buffer_start = origin + len(table)
        starts: list[int] = []
        for index, entry in enumerate(info.unwind_map):
            position = origin + len(table)
            starts.append(position)
            if not -1 <= entry.to_state < index:
                raise ValueError(f"unwind entry {index} must link to an earlier state")
            target = buffer_start - 1 if entry.to_state < 0 else starts[entry.to_state]
            kind = UW4_NO_UW if entry.kind is None else entry.kind
            table += encode_fh4_uint(((position - target) << 2) | kind)
            if kind in (UW4_DTOR_WITH_OBJ, UW4_DTOR_WITH_PTR_TO_OBJ):
                table += struct.pack("<i", entry.action) + encode_fh4_uint(entry.object_offset or 0)
            elif kind == UW4_RVA:
                table += struct.pack("<i", entry.action)
            elif entry.action:
                raise ValueError("a NoUW unwind entry has no action")
        layout.put(origin, bytes(table))

    if header & FI4_TRY_BLOCK_MAP and info.try_block_map_addr:
        table = bytearray(encode_fh4_uint(len(info.try_blocks)))
        for tb in info.try_blocks:
            table += encode_fh4_uint(tb.try_low) + encode_fh4_uint(tb.try_high) + encode_fh4_uint(tb.catch_high)
            table += struct.pack("<i", tb.handler_array_addr)
            if tb.handler_array_addr:
                array = bytearray(encode_fh4_uint(len(tb.handlers)))
                for handler in tb.handlers:
                    array += _fh4_handler_bytes(handler, start)
                layout.put(tb.handler_array_addr - base, bytes(array))
                _put_types(layout, tb.handlers, base, True)
            elif tb.handlers:
                raise ValueError("handlers need a handler_array_addr")
        layout.put(info.try_block_map_addr - base, bytes(table))

    if header & FI4_IS_SEPARATED:
        table = bytearray(encode_fh4_uint(len(info.segments)))
        for segment_start, ip_map in info.segments:
            table += struct.pack("<ii", segment_start, ip_map)
        layout.put(info.segment_map_addr - base, bytes(table))  # type: ignore[operator]
    if info.ip_to_state_addr:
        table = bytearray(encode_fh4_uint(len(info.ip_to_state)))
        previous = start
        for entry in info.ip_to_state:
            if entry.ip < previous or entry.state < -1:
                raise ValueError("IP-to-state entries must be ascending with states >= -1")
            table += encode_fh4_uint(entry.ip - previous) + encode_fh4_uint(entry.state + 1)
            previous = entry.ip
        layout.put(info.ip_to_state_addr - base, bytes(table))
    return layout.to_bytes()
