"""Windows x64 exception data: ``.pdata`` entries, ``UNWIND_INFO`` and C scope tables.

Layouts follow the Microsoft "x64 exception handling" documentation.  Version
2 ``EPILOG`` codes, which that page does not describe, are read as the LLVM
Project describes them (the first one holds the epilog size and an "at end"
flag, each later one the offset of an epilog from the function end).
Offsets passed to and returned by these functions are positions in ``data``;
when ``data`` is the image mapped by RVA (``data[rva]`` is the byte at that
RVA) they are RVAs, and ``base`` is the RVA of ``data[0]`` otherwise.
"""

from __future__ import annotations

import struct
import types
from dataclasses import dataclass
from typing import Iterable

from .errors import ParseError
from .reader import ByteReader, BytesLike

__all__ = [
    "CScopeRecord",
    "EXCEPTION_EXECUTE_HANDLER",
    "GPR_NAMES",
    "MAX_CHAIN_DEPTH",
    "MAX_PDATA_ENTRIES",
    "MAX_SCOPE_RECORDS",
    "RUNTIME_FUNCTION_INDIRECT",
    "RUNTIME_FUNCTION_SIZE",
    "RuntimeFunction",
    "UNW_FLAG_CHAININFO",
    "UNW_FLAG_EHANDLER",
    "UNW_FLAG_NHANDLER",
    "UNW_FLAG_UHANDLER",
    "UWOP_ALLOC_LARGE",
    "UWOP_ALLOC_SMALL",
    "UWOP_EPILOG",
    "UWOP_PUSH_MACHFRAME",
    "UWOP_PUSH_NONVOL",
    "UWOP_SAVE_NONVOL",
    "UWOP_SAVE_NONVOL_FAR",
    "UWOP_SAVE_XMM128",
    "UWOP_SAVE_XMM128_FAR",
    "UWOP_SET_FPREG",
    "UWOP_SPARE_CODE",
    "UnwindCode",
    "UnwindInfo",
    "build_c_scope_table",
    "build_pdata",
    "build_unwind_info",
    "parse_c_scope_table",
    "parse_pdata",
    "parse_unwind_info",
    "read_runtime_function",
    "resolve_chain",
    "resolve_runtime_function",
]

RUNTIME_FUNCTION_SIZE = 12
RUNTIME_FUNCTION_INDIRECT = 0x1
"""Low bit of ``UnwindData``: the field is the RVA (+1) of another RUNTIME_FUNCTION."""

MAX_PDATA_ENTRIES = 2_000_000
MAX_CHAIN_DEPTH = 32
MAX_SCOPE_RECORDS = 0x4000
EXCEPTION_EXECUTE_HANDLER = 1
"""``HandlerAddress`` value of a scope record whose filter is the constant 1."""

UNW_FLAG_NHANDLER = 0x0
UNW_FLAG_EHANDLER = 0x1
UNW_FLAG_UHANDLER = 0x2
UNW_FLAG_CHAININFO = 0x4
_KNOWN_FLAGS = UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER | UNW_FLAG_CHAININFO

UWOP_PUSH_NONVOL = 0
UWOP_ALLOC_LARGE = 1
UWOP_ALLOC_SMALL = 2
UWOP_SET_FPREG = 3
UWOP_SAVE_NONVOL = 4
UWOP_SAVE_NONVOL_FAR = 5
UWOP_EPILOG = 6
"""Version 2 epilog descriptor; in version 1 this value was the obsolete UWOP_SAVE_XMM."""
UWOP_SPARE_CODE = 7
"""Reserved in version 2; in version 1 this value was the obsolete UWOP_SAVE_XMM_FAR."""
UWOP_SAVE_XMM128 = 8
UWOP_SAVE_XMM128_FAR = 9
UWOP_PUSH_MACHFRAME = 10

GPR_NAMES = (
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
)  # fmt: skip

_NAMES = types.MappingProxyType({
    UWOP_PUSH_NONVOL: "PUSH_NONVOL",
    UWOP_ALLOC_LARGE: "ALLOC_LARGE",
    UWOP_ALLOC_SMALL: "ALLOC_SMALL",
    UWOP_SET_FPREG: "SET_FPREG",
    UWOP_SAVE_NONVOL: "SAVE_NONVOL",
    UWOP_SAVE_NONVOL_FAR: "SAVE_NONVOL_FAR",
    UWOP_SAVE_XMM128: "SAVE_XMM128",
    UWOP_SAVE_XMM128_FAR: "SAVE_XMM128_FAR",
    UWOP_PUSH_MACHFRAME: "PUSH_MACHFRAME",
})

_U32 = struct.Struct("<I")
_U16 = struct.Struct("<H")
_RF = struct.Struct("<III")
_SCOPE = struct.Struct("<IIII")


def _slot_count(op: int, op_info: int, version: int, offset: int) -> int:
    """Number of 16-bit slots an unwind code occupies (``ParseError`` if invalid)."""
    if op in (UWOP_PUSH_NONVOL, UWOP_ALLOC_SMALL, UWOP_SET_FPREG, UWOP_PUSH_MACHFRAME):
        return 1
    if op == UWOP_ALLOC_LARGE:
        if op_info == 0:
            return 2
        if op_info == 1:
            return 3
        raise ParseError(f"UWOP_ALLOC_LARGE with invalid OpInfo {op_info}", offset)
    if op in (UWOP_SAVE_NONVOL, UWOP_SAVE_XMM128):
        return 2
    if op in (UWOP_SAVE_NONVOL_FAR, UWOP_SAVE_XMM128_FAR):
        return 3
    if op == UWOP_EPILOG:
        return 2 if version == 1 else 1
    if op == UWOP_SPARE_CODE and version == 1:
        return 3
    raise ParseError(f"invalid unwind operation {op} in version {version} unwind info", offset)


@dataclass(frozen=True)
class RuntimeFunction:
    """One ``RUNTIME_FUNCTION`` (``.pdata`` entry); all fields are RVAs."""

    begin: int
    end: int
    unwind_rva: int
    entry_rva: int | None = None
    """Where this entry itself lives, when known."""

    @property
    def is_indirect(self) -> bool:
        return bool(self.unwind_rva & RUNTIME_FUNCTION_INDIRECT)

    @property
    def size(self) -> int:
        return self.end - self.begin

    def contains(self, rva: int) -> bool:
        return self.begin <= rva < self.end

    def to_bytes(self) -> bytes:
        return _RF.pack(self.begin, self.end, self.unwind_rva)


@dataclass(frozen=True)
class UnwindCode:
    """One decoded unwind operation.

    ``operand`` is the raw value of the extra slots (16-bit for two-slot codes,
    32-bit for three-slot codes); use :attr:`alloc_size` and
    :attr:`stack_offset` for the scaled byte values.
    """

    code_offset: int
    op: int
    op_info: int
    slots: int
    operand: int | None = None

    @property
    def name(self) -> str:
        if self.op == UWOP_EPILOG:
            return "EPILOG" if self.slots == 1 else "SAVE_XMM"
        if self.op == UWOP_SPARE_CODE:
            return "SAVE_XMM_FAR"
        return _NAMES.get(self.op, f"UWOP_{self.op}")

    @property
    def register(self) -> str | None:
        if self.op in (UWOP_PUSH_NONVOL, UWOP_SAVE_NONVOL, UWOP_SAVE_NONVOL_FAR):
            return GPR_NAMES[self.op_info]
        if self.op in (UWOP_SAVE_XMM128, UWOP_SAVE_XMM128_FAR, UWOP_SPARE_CODE):
            return f"xmm{self.op_info}"
        if self.op == UWOP_EPILOG and self.slots == 2:
            return f"xmm{self.op_info}"
        return None

    @property
    def alloc_size(self) -> int | None:
        """Bytes allocated by ``ALLOC_SMALL``/``ALLOC_LARGE``."""
        if self.op == UWOP_ALLOC_SMALL:
            return self.op_info * 8 + 8
        if self.op == UWOP_ALLOC_LARGE and self.operand is not None:
            return self.operand * 8 if self.op_info == 0 else self.operand
        return None

    @property
    def stack_offset(self) -> int | None:
        """Stack offset (bytes) of a register saved by a ``SAVE_*`` operation."""
        if self.operand is None:
            return None
        if self.op == UWOP_SAVE_NONVOL or (self.op == UWOP_EPILOG and self.slots == 2):
            return self.operand * 8
        if self.op == UWOP_SAVE_XMM128:
            return self.operand * 16
        if self.op in (UWOP_SAVE_NONVOL_FAR, UWOP_SAVE_XMM128_FAR, UWOP_SPARE_CODE):
            return self.operand
        return None

    @property
    def is_epilog(self) -> bool:
        """A version 2 epilog descriptor."""
        return self.op == UWOP_EPILOG and self.slots == 1

    @property
    def epilog_offset(self) -> int | None:
        """For version 2 ``EPILOG`` descriptors after the first: offset of the epilog from the function end."""
        if self.is_epilog:
            return self.code_offset | (self.op_info << 8)
        return None

    def describe(self, first_epilog: bool = False) -> str:
        """One line in the style of ``dumpbin /unwindinfo``.

        The first version 2 ``EPILOG`` code of an UNWIND_INFO holds the epilog
        size and flags; pass ``first_epilog=True`` for it.
        """
        text = f"{self.code_offset:#04x}: {self.name}"
        if self.is_epilog:
            if first_epilog:
                return text + f" flags={self.op_info:#x} size={self.code_offset:#x}"
            return text + f" offset from end={self.epilog_offset:#x}"
        if self.register is not None:
            text += f" {self.register}"
        if self.alloc_size is not None:
            text += f" size={self.alloc_size:#x}"
        if self.stack_offset is not None:
            text += f" offset={self.stack_offset:#x}"
        if self.op == UWOP_PUSH_MACHFRAME and self.op_info:
            text += " with error code"
        return text

    def to_bytes(self) -> bytes:
        for name, value, limit in (
            ("code_offset", self.code_offset, 0xFF),
            ("op", self.op, 0xF),
            ("op_info", self.op_info, 0xF),
        ):
            if not 0 <= value <= limit:
                raise ValueError(f"{name} {value!r} out of range")
        head = bytes((self.code_offset, self.op | (self.op_info << 4)))
        if self.slots == 1:
            if self.operand is not None:
                raise ValueError("one-slot unwind codes have no operand")
            return head
        if self.operand is None:
            raise ValueError(f"{self.slots}-slot unwind code needs an operand")
        if self.slots == 2:
            if not 0 <= self.operand <= 0xFFFF:
                raise ValueError("two-slot operand must fit in 16 bits")
            return head + _U16.pack(self.operand)
        if self.slots == 3:
            if not 0 <= self.operand <= 0xFFFFFFFF:
                raise ValueError("three-slot operand must fit in 32 bits")
            return head + _U32.pack(self.operand)
        raise ValueError(f"invalid slot count {self.slots}")


@dataclass(frozen=True)
class UnwindInfo:
    """A decoded ``UNWIND_INFO`` structure.

    ``handler_data`` is the position of the language-specific handler data
    (it directly follows ``handler_rva``); ``chained`` is the parent
    RUNTIME_FUNCTION of chained unwind info.  ``size`` counts the bytes of the
    fixed structure, excluding the language-specific data.
    """

    version: int
    flags: int
    prolog_size: int
    frame_reg: int
    unwind_codes: list[UnwindCode]
    handler_rva: int | None = None
    handler_data: int | None = None
    frame_offset: int = 0
    chained: RuntimeFunction | None = None
    offset: int = 0
    size: int = 0

    @property
    def count_of_codes(self) -> int:
        return sum(code.slots for code in self.unwind_codes)

    @property
    def is_chained(self) -> bool:
        return bool(self.flags & UNW_FLAG_CHAININFO)

    @property
    def has_exception_handler(self) -> bool:
        return bool(self.flags & UNW_FLAG_EHANDLER)

    @property
    def has_termination_handler(self) -> bool:
        return bool(self.flags & UNW_FLAG_UHANDLER)

    @property
    def frame_register(self) -> str | None:
        return GPR_NAMES[self.frame_reg] if self.frame_reg else None

    def describe(self, image_base: int | None = None) -> list[str]:
        """``dumpbin``-style lines; with ``image_base`` every location is a VA followed by its RVA."""

        def where(rva: int) -> str:
            return f"{rva:#x}" if image_base is None else f"{image_base + rva:#x} (RVA {rva:#x})"

        flags = [name for bit, name in ((1, "EHANDLER"), (2, "UHANDLER"), (4, "CHAININFO")) if self.flags & bit]
        lines = [
            f"version {self.version}, flags {'|'.join(flags) or 'NHANDLER'}, prolog {self.prolog_size:#x}, "
            f"{self.count_of_codes} code slot(s)"
        ]
        if self.frame_reg:
            lines.append(f"frame register {self.frame_register}, offset {self.frame_offset:#x}")
        seen_epilog = False
        for code in self.unwind_codes:
            lines.append(code.describe(first_epilog=code.is_epilog and not seen_epilog))
            seen_epilog = seen_epilog or code.is_epilog
        if self.handler_rva is not None and self.handler_data is not None:
            if image_base is None:
                lines.append(f"handler RVA {self.handler_rva:#x}, data at {self.handler_data:#x}")
            else:
                lines.append(f"handler {where(self.handler_rva)}, data at {where(self.handler_data)}")
        if self.chained is not None:
            c = self.chained
            if image_base is None:
                lines.append(f"chained to {c.begin:#x}-{c.end:#x} (unwind info {c.unwind_rva:#x})")
            else:
                lines.append(
                    f"chained to {image_base + c.begin:#x}-{image_base + c.end:#x} (unwind info {where(c.unwind_rva)})"
                )
        return lines


def parse_pdata(
    data: BytesLike,
    section_rva: int = 0,
    *,
    strict: bool = False,
    max_entries: int = MAX_PDATA_ENTRIES,
) -> list[RuntimeFunction]:
    """Parse a ``.pdata`` section (an array of 12-byte RUNTIME_FUNCTION entries).

    All-zero entries are padding and are skipped.  Entries with ``end <= begin``
    or a zero ``UnwindData`` are skipped, or rejected when ``strict``; a
    partial trailing entry is ignored unless ``strict``.
    """
    reader = ByteReader(data)
    count, tail = divmod(reader.remaining, RUNTIME_FUNCTION_SIZE)
    if tail and strict:
        raise ParseError(f".pdata size {reader.remaining:#x} is not a multiple of 12")
    if count > max_entries:
        raise ParseError(f".pdata holds {count} entries, more than the limit of {max_entries}")
    entries: list[RuntimeFunction] = []
    for index in range(count):
        position = reader.tell()
        begin, end, unwind = reader.u32(), reader.u32(), reader.u32()
        if begin == 0 and end == 0 and unwind == 0:
            continue
        if end <= begin or unwind == 0:
            if strict:
                raise ParseError(f"invalid RUNTIME_FUNCTION #{index} {begin:#x}-{end:#x}/{unwind:#x}", position)
            continue
        entries.append(RuntimeFunction(begin, end, unwind, section_rva + position))
    return entries


def read_runtime_function(data: BytesLike, offset: int) -> RuntimeFunction:
    """Read one RUNTIME_FUNCTION at ``offset``."""
    reader = ByteReader(data, offset)
    begin, end, unwind = reader.u32(), reader.u32(), reader.u32()
    return RuntimeFunction(begin, end, unwind, offset)


def resolve_runtime_function(data: BytesLike, entry: RuntimeFunction, *, base: int = 0) -> RuntimeFunction:
    """Follow ``RUNTIME_FUNCTION_INDIRECT`` (as ``RtlpConvertFunctionEntry`` does)."""
    if not entry.is_indirect:
        return entry
    target = read_runtime_function(data, entry.unwind_rva - RUNTIME_FUNCTION_INDIRECT - base)
    if target.is_indirect:
        raise ParseError("indirect RUNTIME_FUNCTION points at another indirect entry", target.entry_rva)
    if target.end <= target.begin or target.unwind_rva == 0:
        raise ParseError("indirect RUNTIME_FUNCTION points at an invalid entry", target.entry_rva)
    return RuntimeFunction(target.begin, target.end, target.unwind_rva, (target.entry_rva or 0) + base)


def parse_unwind_info(data: BytesLike, offset: int) -> UnwindInfo:
    """Decode the ``UNWIND_INFO`` at ``offset`` (versions 1 and 2)."""
    reader = ByteReader(data, offset)
    first = reader.u8()
    version = first & 0x7
    flags = first >> 3
    if version not in (1, 2):
        raise ParseError(f"unsupported UNWIND_INFO version {version}", offset)
    if flags & ~_KNOWN_FLAGS:
        raise ParseError(f"undefined UNWIND_INFO flags {flags:#x}", offset)
    if flags & UNW_FLAG_CHAININFO and flags & (UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER):
        raise ParseError("chained unwind info must not also declare a handler", offset)
    prolog_size = reader.u8()
    count = reader.u8()
    frame = reader.u8()
    codes_reader = reader.slice(count * 2)
    codes: list[UnwindCode] = []
    slot = 0
    while slot < count:
        position = codes_reader.tell()
        code_offset = codes_reader.u8()
        packed = codes_reader.u8()
        op, op_info = packed & 0xF, packed >> 4
        slots = _slot_count(op, op_info, version, position)
        if slot + slots > count:
            raise ParseError(f"unwind code at slot {slot} needs {slots} slots, {count - slot} left", position)
        operand = None
        if slots == 2:
            operand = codes_reader.u16()
        elif slots == 3:
            operand = codes_reader.u32()
        codes.append(UnwindCode(code_offset, op, op_info, slots, operand))
        slot += slots
    handler_rva = handler_data = None
    chained = None
    if flags & (UNW_FLAG_CHAININFO | UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER):
        if count & 1:
            reader.skip(2)  # the code array is padded to an even number of slots
        if flags & UNW_FLAG_CHAININFO:
            position = reader.tell()
            chained = RuntimeFunction(reader.u32(), reader.u32(), reader.u32(), position)
        else:
            handler_rva = reader.u32()
            handler_data = reader.tell()
    return UnwindInfo(
        version=version,
        flags=flags,
        prolog_size=prolog_size,
        frame_reg=frame & 0xF,
        unwind_codes=codes,
        handler_rva=handler_rva,
        handler_data=handler_data,
        frame_offset=(frame >> 4) * 16,
        chained=chained,
        offset=offset,
        size=reader.tell() - offset,
    )


def resolve_chain(
    data: BytesLike, offset: int, *, base: int = 0, max_depth: int = MAX_CHAIN_DEPTH
) -> list[UnwindInfo]:
    """Follow ``UNW_FLAG_CHAININFO`` links.

    Returns the unwind info at ``offset`` followed by every chained parent; the
    last element is the primary unwind info, which owns the exception handler.
    Loops and chains deeper than ``max_depth`` raise :class:`ParseError`.
    """
    chain: list[UnwindInfo] = []
    seen: set[int] = set()
    current = offset
    while True:
        if current in seen:
            raise ParseError("unwind info chain loops", current)
        if len(chain) >= max_depth:
            raise ParseError(f"unwind info chain deeper than {max_depth}", current)
        seen.add(current)
        info = parse_unwind_info(data, current)
        chain.append(info)
        if info.chained is None:
            return chain
        parent = resolve_runtime_function(data, info.chained, base=base)
        current = parent.unwind_rva - base


def parse_c_scope_table(data: BytesLike, offset: int, *, max_records: int = MAX_SCOPE_RECORDS) -> list[CScopeRecord]:
    """Decode the ``SCOPE_TABLE`` used by ``__C_specific_handler``."""
    reader = ByteReader(data, offset)
    count = reader.u32()
    if count > max_records:
        raise ParseError(f"scope table claims {count} records, more than the limit of {max_records}", offset)
    records = []
    for index in range(count):
        position = reader.tell()
        begin, end, handler, target = reader.u32(), reader.u32(), reader.u32(), reader.u32()
        if end <= begin:
            raise ParseError(f"scope record #{index} has an empty range {begin:#x}-{end:#x}", position)
        if handler == 0:
            raise ParseError(f"scope record #{index} has no handler", position)
        records.append(CScopeRecord(begin, end, handler, target))
    return records


@dataclass(frozen=True)
class CScopeRecord:
    """One ``__C_specific_handler`` scope record (RVAs).

    ``target == 0`` marks a termination handler (``__finally``) at ``handler``;
    otherwise ``handler`` is the filter (or the constant 1) and ``target`` the
    ``__except`` block.
    """

    begin: int
    end: int
    handler: int
    target: int

    @property
    def is_finally(self) -> bool:
        return self.target == 0

    @property
    def is_constant_filter(self) -> bool:
        return not self.is_finally and self.handler == EXCEPTION_EXECUTE_HANDLER

    @property
    def filter_rva(self) -> int | None:
        if self.is_finally or self.is_constant_filter:
            return None
        return self.handler


# ------------------------------------------------------------------ builders


def build_pdata(entries: Iterable[RuntimeFunction]) -> bytes:
    out = bytearray()
    for entry in entries:
        for value in (entry.begin, entry.end, entry.unwind_rva):
            if not 0 <= value <= 0xFFFFFFFF:
                raise ValueError("RUNTIME_FUNCTION fields must fit in 32 bits")
        out += entry.to_bytes()
    return bytes(out)


def build_unwind_info(info: UnwindInfo, handler_data: bytes = b"") -> bytes:
    """Encode ``info`` (the inverse of :func:`parse_unwind_info`).

    ``handler_data`` is appended after the handler RVA.
    """
    if info.version not in (1, 2):
        raise ValueError("version must be 1 or 2")
    if not 0 <= info.flags <= 0x1F:
        raise ValueError("flags must fit in 5 bits")
    if not 0 <= info.prolog_size <= 0xFF:
        raise ValueError("prolog_size must fit in 8 bits")
    if not 0 <= info.frame_reg <= 0xF:
        raise ValueError("frame_reg must fit in 4 bits")
    if info.frame_offset % 16 or not 0 <= info.frame_offset <= 0xF0:
        raise ValueError("frame_offset must be a multiple of 16 in [0, 240]")
    body = bytearray()
    for code in info.unwind_codes:
        expected = _slot_count(code.op, code.op_info, info.version, 0)
        if expected != code.slots:
            raise ValueError(f"{code.name} occupies {expected} slots in version {info.version}")
        body += code.to_bytes()
    count = len(body) // 2
    if count > 0xFF:
        raise ValueError("too many unwind code slots")
    out = bytearray((info.version | (info.flags << 3), info.prolog_size, count, info.frame_reg | (info.frame_offset // 16) << 4))
    out += body
    has_handler = bool(info.flags & (UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER))
    if info.flags & UNW_FLAG_CHAININFO:
        if has_handler or info.chained is None or info.handler_rva is not None:
            raise ValueError("chained unwind info needs a chained entry and no handler")
        if count & 1:
            out += b"\x00\x00"
        out += build_pdata([info.chained])
    elif has_handler:
        if info.handler_rva is None or info.chained is not None:
            raise ValueError("a handler flag needs handler_rva and no chained entry")
        if count & 1:
            out += b"\x00\x00"
        out += _U32.pack(info.handler_rva)
        out += handler_data
    elif info.handler_rva is not None or info.chained is not None:
        raise ValueError("handler_rva/chained need the matching flag")
    return bytes(out)


def build_c_scope_table(records: Iterable[CScopeRecord]) -> bytes:
    items = list(records)
    out = bytearray(_U32.pack(len(items)))
    for record in items:
        out += _SCOPE.pack(record.begin, record.end, record.handler, record.target)
    return bytes(out)
