"""PE headers: the data directories and the 32-bit SafeSEH handler table.

``data`` is the image mapped by RVA (``data[rva]`` is the byte at that RVA),
as Binary Ninja's PE view maps it: the headers are at RVA 0.  Layouts follow
the Microsoft "PE Format" specification (``IMAGE_NT_HEADERS``,
``IMAGE_OPTIONAL_HEADER32/64`` and ``IMAGE_LOAD_CONFIG_DIRECTORY32``).
"""

from __future__ import annotations

from dataclasses import dataclass

from .errors import ParseError
from .reader import ByteReader, BytesLike

__all__ = [
    "DataDirectory",
    "IMAGE_DIRECTORY_ENTRY_EXCEPTION",
    "IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG",
    "IMAGE_DLLCHARACTERISTICS_NO_SEH",
    "IMAGE_FILE_MACHINE_AMD64",
    "IMAGE_FILE_MACHINE_ARM64",
    "IMAGE_FILE_MACHINE_I386",
    "MAX_SAFESEH_HANDLERS",
    "PeHeaders",
    "build_pe_headers",
    "parse_pe_headers",
    "parse_safeseh_table",
]

IMAGE_DOS_SIGNATURE = 0x5A4D
IMAGE_NT_SIGNATURE = 0x00004550
IMAGE_NT_OPTIONAL_HDR32_MAGIC = 0x10B
IMAGE_NT_OPTIONAL_HDR64_MAGIC = 0x20B
IMAGE_FILE_MACHINE_I386 = 0x14C
IMAGE_FILE_MACHINE_AMD64 = 0x8664
IMAGE_FILE_MACHINE_ARM64 = 0xAA64
IMAGE_DIRECTORY_ENTRY_EXCEPTION = 3
IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG = 10
IMAGE_DLLCHARACTERISTICS_NO_SEH = 0x0400
IMAGE_NUMBEROF_DIRECTORY_ENTRIES = 16
MAX_E_LFANEW = 0x10000000
MAX_SAFESEH_HANDLERS = 0x100000
_LOAD_CONFIG32_SEH_TABLE = 0x40
_LOAD_CONFIG32_MIN_SIZE = 0x48


@dataclass(frozen=True)
class DataDirectory:
    rva: int
    size: int

    @property
    def present(self) -> bool:
        return self.rva != 0 and self.size != 0


@dataclass(frozen=True)
class PeHeaders:
    machine: int
    pe32_plus: bool
    image_base: int
    size_of_image: int
    dll_characteristics: int
    directories: tuple[DataDirectory, ...]
    nt_offset: int = 0

    def directory(self, index: int) -> DataDirectory | None:
        """The data directory ``index``, ``None`` if absent or empty."""
        if 0 <= index < len(self.directories) and self.directories[index].present:
            return self.directories[index]
        return None

    @property
    def no_seh(self) -> bool:
        return bool(self.dll_characteristics & IMAGE_DLLCHARACTERISTICS_NO_SEH)


def parse_pe_headers(data: BytesLike) -> PeHeaders:
    """Decode the DOS, COFF and optional headers at the start of ``data``."""
    reader = ByteReader(data)
    if reader.u16() != IMAGE_DOS_SIGNATURE:
        raise ParseError("no MZ signature at the image base", 0)
    reader.seek(0x3C)
    nt = reader.u32()
    if not 0x40 <= nt <= MAX_E_LFANEW:
        raise ParseError(f"e_lfanew {nt:#x} is implausible", 0x3C)
    reader = ByteReader(data, nt)
    if reader.u32() != IMAGE_NT_SIGNATURE:
        raise ParseError("no PE signature at e_lfanew", nt)
    machine = reader.u16()
    reader.skip(2 + 4 + 4 + 4)  # NumberOfSections, TimeDateStamp, PointerToSymbolTable, NumberOfSymbols
    optional_size = reader.u16()
    reader.skip(2)  # Characteristics
    optional = reader.slice(min(optional_size, reader.remaining)) if optional_size else None
    if optional is None:
        raise ParseError("the PE has no optional header", nt)
    start = optional.tell()
    magic = optional.u16()
    if magic not in (IMAGE_NT_OPTIONAL_HDR32_MAGIC, IMAGE_NT_OPTIONAL_HDR64_MAGIC):
        raise ParseError(f"unknown optional header magic {magic:#x}", start)
    plus = magic == IMAGE_NT_OPTIONAL_HDR64_MAGIC
    optional.seek(start + 24)
    image_base = optional.u64() if plus else (optional.skip(4), optional.u32())[1]
    optional.seek(start + 56)
    size_of_image = optional.u32()
    optional.seek(start + 70)
    dll_characteristics = optional.u16()
    optional.seek(start + (108 if plus else 92))
    count = min(optional.u32(), IMAGE_NUMBEROF_DIRECTORY_ENTRIES, optional.remaining // 8)
    directories = tuple(DataDirectory(optional.u32(), optional.u32()) for _ in range(count))
    return PeHeaders(machine, plus, image_base, size_of_image, dll_characteristics, directories, nt)


def _rva_of(va: int, bases: tuple[int, ...], size: int) -> int | None:
    for base in bases:
        rva = va - base
        if 0 <= rva < size:
            return rva
    return None


def parse_safeseh_table(
    data: BytesLike, headers: PeHeaders, *, image_base: int | None = None, max_handlers: int = MAX_SAFESEH_HANDLERS
) -> list[int] | None:
    """The handler RVAs registered in a 32-bit image's ``SEHandlerTable``.

    ``None`` when the image has no load configuration or no SafeSEH table.
    The table holds virtual addresses relative to the image base in the
    headers; ``image_base`` (the base the view is loaded at) is tried first
    so rebased views work too.
    """
    if headers.pe32_plus:
        return None
    directory = headers.directory(IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG)
    if directory is None:
        return None
    reader = ByteReader(data, directory.rva)
    size = reader.u32()
    if size < _LOAD_CONFIG32_MIN_SIZE:
        return None
    reader.seek(directory.rva + _LOAD_CONFIG32_SEH_TABLE)
    table_va, count = reader.u32(), reader.u32()
    if table_va == 0 or count == 0:
        return None
    if count > max_handlers:
        raise ParseError(f"SEHandlerCount {count} is more than the limit of {max_handlers}", directory.rva)
    bases = tuple(dict.fromkeys(base for base in (image_base, headers.image_base) if base is not None))
    rva = _rva_of(table_va, bases, len(memoryview(data)))
    if rva is None:
        raise ParseError(f"SEHandlerTable {table_va:#x} is outside the image", directory.rva + _LOAD_CONFIG32_SEH_TABLE)
    table = ByteReader(data, rva)
    return sorted({table.u32() for _ in range(count)})


def build_pe_headers(
    machine: int,
    *,
    pe32_plus: bool,
    image_base: int,
    size_of_image: int = 0x10000,
    directories: dict[int, tuple[int, int]] | None = None,
    dll_characteristics: int = 0,
    nt_offset: int = 0x80,
) -> bytes:
    """Minimal headers that :func:`parse_pe_headers` accepts (for tests and fixtures)."""
    optional = bytearray(240 if pe32_plus else 224)
    optional[0:2] = (IMAGE_NT_OPTIONAL_HDR64_MAGIC if pe32_plus else IMAGE_NT_OPTIONAL_HDR32_MAGIC).to_bytes(2, "little")
    if pe32_plus:
        optional[24:32] = image_base.to_bytes(8, "little")
    else:
        optional[28:32] = image_base.to_bytes(4, "little")
    optional[56:60] = size_of_image.to_bytes(4, "little")
    optional[70:72] = dll_characteristics.to_bytes(2, "little")
    count_at = 108 if pe32_plus else 92
    optional[count_at : count_at + 4] = IMAGE_NUMBEROF_DIRECTORY_ENTRIES.to_bytes(4, "little")
    for index, (rva, size) in (directories or {}).items():
        at = count_at + 4 + 8 * index
        optional[at : at + 8] = rva.to_bytes(4, "little") + size.to_bytes(4, "little")
    out = bytearray(nt_offset)
    out[0:2] = b"MZ"
    out[0x3C:0x40] = nt_offset.to_bytes(4, "little")
    coff = machine.to_bytes(2, "little") + bytes(14) + len(optional).to_bytes(2, "little") + bytes(2)
    return bytes(out) + b"PE\x00\x00" + coff + bytes(optional)
