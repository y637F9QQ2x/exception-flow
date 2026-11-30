"""Windows ARM64 exception data: 8-byte ``.pdata`` entries and ``.xdata`` records.

Layouts follow the Microsoft "ARM64 exception handling" documentation.  A
``.pdata`` entry is ``{BeginAddress, UnwindData}``; the low two bits of
``UnwindData`` select packed unwind data (``Flag`` 1 or 2, no handler) or the
RVA of an ``.xdata`` record (``Flag`` 0).  An ``.xdata`` record starts with a
header word (``FunctionLength`` in 4-byte units, ``Vers``, ``X``, ``E``,
``EpilogCount``, ``CodeWords``), optionally an extension word, the epilog
scopes, the unwind codes and, when ``X`` is set, the exception handler RVA
followed by its language-specific data.  The handlers (``__C_specific_handler``,
``__CxxFrameHandler3/4``) and their tables are the same as on x64.

Offsets are positions in ``data``; with the image mapped by RVA they are RVAs.
"""

from __future__ import annotations

from dataclasses import dataclass

from .errors import ParseError
from .reader import ByteReader, BytesLike

__all__ = [
    "ARM64_RUNTIME_FUNCTION_SIZE",
    "Arm64RuntimeFunction",
    "Arm64XData",
    "EpilogScope",
    "MAX_ARM64_PDATA_ENTRIES",
    "build_arm64_xdata",
    "parse_arm64_pdata",
    "parse_arm64_xdata",
]

ARM64_RUNTIME_FUNCTION_SIZE = 8
MAX_ARM64_PDATA_ENTRIES = 2_000_000
MAX_FUNCTION_LENGTH = (1 << 18) * 4
FLAG_XDATA = 0
FLAG_PACKED = 1
FLAG_PACKED_FRAGMENT = 2


@dataclass(frozen=True)
class Arm64RuntimeFunction:
    """One ARM64 ``RUNTIME_FUNCTION``; ``begin`` is an RVA."""

    begin: int
    unwind_data: int
    entry_rva: int | None = None

    @property
    def flag(self) -> int:
        return self.unwind_data & 0x3

    @property
    def xdata_rva(self) -> int | None:
        return self.unwind_data if self.flag == FLAG_XDATA else None

    @property
    def packed_length(self) -> int | None:
        """Function length in bytes for packed unwind data."""
        if self.flag in (FLAG_PACKED, FLAG_PACKED_FRAGMENT):
            return ((self.unwind_data >> 2) & 0x7FF) * 4
        return None


@dataclass(frozen=True)
class EpilogScope:
    start_offset: int
    """Byte offset of the epilog from the function start."""
    start_index: int
    """Index of the first unwind code byte of the epilog."""


@dataclass(frozen=True)
class Arm64XData:
    offset: int
    function_length: int
    version: int
    has_exception_data: bool
    single_epilog: bool
    epilog_count: int
    code_words: int
    epilog_scopes: tuple[EpilogScope, ...]
    unwind_codes: bytes
    handler_rva: int | None = None
    handler_data: int | None = None
    size: int = 0

    def describe(self, image_base: int | None = None) -> list[str]:
        def where(rva: int) -> str:
            return f"{rva:#x}" if image_base is None else f"{image_base + rva:#x} (RVA {rva:#x})"

        lines = [
            f"function length {self.function_length:#x}, version {self.version}, "
            f"{'exception data' if self.has_exception_data else 'no exception data'}, "
            f"{self.code_words} code word(s)"
        ]
        if self.single_epilog:
            lines.append(f"one epilog, unwind codes from byte {self.epilog_count}")
        else:
            lines.append(f"{len(self.epilog_scopes)} epilog scope(s)")
            lines += [f"  epilog at +{s.start_offset:#x}, codes from byte {s.start_index}" for s in self.epilog_scopes]
        if self.unwind_codes:
            lines.append("unwind codes " + self.unwind_codes.hex(" "))
        if self.handler_rva is not None and self.handler_data is not None:
            lines.append(f"handler {where(self.handler_rva)}, data at {where(self.handler_data)}")
        return lines


def parse_arm64_pdata(
    data: BytesLike, section_rva: int = 0, *, max_entries: int = MAX_ARM64_PDATA_ENTRIES
) -> list[Arm64RuntimeFunction]:
    """Parse an ARM64 ``.pdata`` section (8-byte entries; zero entries and ``Flag`` 3 are skipped)."""
    reader = ByteReader(data)
    count = reader.remaining // ARM64_RUNTIME_FUNCTION_SIZE
    if count > max_entries:
        raise ParseError(f".pdata holds {count} entries, more than the limit of {max_entries}")
    entries = []
    for _ in range(count):
        position = reader.tell()
        begin, unwind = reader.u32(), reader.u32()
        if (begin == 0 and unwind == 0) or unwind & 0x3 == 0x3 or unwind == 0:
            continue
        entries.append(Arm64RuntimeFunction(begin, unwind, section_rva + position))
    return entries


def parse_arm64_xdata(data: BytesLike, offset: int) -> Arm64XData:
    """Decode the ``.xdata`` record at ``offset``."""
    reader = ByteReader(data, offset)
    header = reader.u32()
    function_length = (header & 0x3FFFF) * 4
    version = (header >> 18) & 0x3
    has_x = bool(header >> 20 & 1)
    single = bool(header >> 21 & 1)
    epilog_count = (header >> 22) & 0x1F
    code_words = (header >> 27) & 0x1F
    if version != 0:
        raise ParseError(f"unsupported ARM64 .xdata version {version}", offset)
    if epilog_count == 0 and code_words == 0:
        extension = reader.u32()
        epilog_count = extension & 0xFFFF
        code_words = (extension >> 16) & 0xFF
        if extension >> 24:
            raise ParseError("reserved bits set in the .xdata extension word", offset + 4)
    scopes: list[EpilogScope] = []
    if not single:
        for _ in range(epilog_count):
            word = reader.u32()
            scopes.append(EpilogScope((word & 0x3FFFF) * 4, word >> 22))
    codes = reader.read_bytes(code_words * 4)
    for scope in scopes:
        if scope.start_index >= max(len(codes), 1):
            raise ParseError(f"epilog scope starts at unwind code byte {scope.start_index}, past the codes", offset)
        if scope.start_offset >= max(function_length, 1):
            raise ParseError(f"epilog at +{scope.start_offset:#x} is outside the function", offset)
    handler_rva = handler_data = None
    if has_x:
        handler_rva = reader.u32()
        handler_data = reader.tell()
    return Arm64XData(
        offset=offset,
        function_length=function_length,
        version=version,
        has_exception_data=has_x,
        single_epilog=single,
        epilog_count=epilog_count,
        code_words=code_words,
        epilog_scopes=tuple(scopes),
        unwind_codes=codes,
        handler_rva=handler_rva,
        handler_data=handler_data,
        size=reader.tell() - offset,
    )


def build_arm64_xdata(
    function_length: int,
    unwind_codes: bytes = b"",
    *,
    epilogs: tuple[EpilogScope, ...] = (),
    single_epilog_index: int | None = None,
    handler_rva: int | None = None,
    handler_data: bytes = b"",
    extended: bool = False,
) -> bytes:
    """Encode an ``.xdata`` record (the inverse of :func:`parse_arm64_xdata`)."""
    if function_length % 4 or not 0 <= function_length < MAX_FUNCTION_LENGTH:
        raise ValueError("function_length must be a multiple of 4 below 1 MiB")
    if len(unwind_codes) % 4:
        raise ValueError("unwind codes must fill whole words")
    words = len(unwind_codes) // 4
    single = single_epilog_index is not None
    count = single_epilog_index if single else len(epilogs)
    assert count is not None
    if single and epilogs:
        raise ValueError("a single-epilog record has no epilog scopes")
    use_extension = extended or count > 0x1F or words > 0x1F or (count == 0 and words == 0)
    header = function_length // 4 | (handler_rva is not None) << 20 | single << 21
    out = bytearray()
    if use_extension:
        if count > 0xFFFF or words > 0xFF:
            raise ValueError("too many epilogs or code words")
        out += header.to_bytes(4, "little") + (count | words << 16).to_bytes(4, "little")
    else:
        out += (header | count << 22 | words << 27).to_bytes(4, "little")
    for scope in epilogs:
        out += ((scope.start_offset // 4) | scope.start_index << 22).to_bytes(4, "little")
    out += unwind_codes
    if handler_rva is not None:
        out += handler_rva.to_bytes(4, "little") + handler_data
    return bytes(out)
