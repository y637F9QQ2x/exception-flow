"""ELF file and program headers, and the dynamic table (for files without section headers).

``data`` holds the start of the file (at least the ELF header and the program
header table).  Only what exception recovery needs is decoded:
``PT_GNU_EH_FRAME`` (``.eh_frame_hdr``), ``PT_ARM_EXIDX`` (``.ARM.exidx``),
``PT_DYNAMIC`` and ``DT_PLTGOT``.
"""

from __future__ import annotations

from dataclasses import dataclass

from .errors import ParseError
from .reader import ByteReader, BytesLike

__all__ = [
    "DT_NULL",
    "DT_PLTGOT",
    "ElfHeader",
    "MAX_DYNAMIC_ENTRIES",
    "MAX_PROGRAM_HEADERS",
    "PT_ARM_EXIDX",
    "PT_DYNAMIC",
    "PT_GNU_EH_FRAME",
    "PT_LOAD",
    "ProgramHeader",
    "build_elf_header",
    "parse_dynamic",
    "parse_elf_header",
]

PT_LOAD = 1
PT_DYNAMIC = 2
PT_GNU_EH_FRAME = 0x6474E550
PT_ARM_EXIDX = 0x70000001
DT_NULL = 0
DT_PLTGOT = 3
MAX_PROGRAM_HEADERS = 0x1000
MAX_DYNAMIC_ENTRIES = 0x10000
EM_386 = 3
EM_ARM = 40
EM_X86_64 = 62
EM_AARCH64 = 183


@dataclass(frozen=True)
class ProgramHeader:
    type: int
    offset: int
    vaddr: int
    filesz: int
    memsz: int
    flags: int


@dataclass(frozen=True)
class ElfHeader:
    is64: bool
    big_endian: bool
    machine: int
    program_headers: tuple[ProgramHeader, ...]

    def find(self, kind: int) -> ProgramHeader | None:
        return next((header for header in self.program_headers if header.type == kind), None)


def parse_elf_header(data: BytesLike, *, max_headers: int = MAX_PROGRAM_HEADERS) -> ElfHeader:
    """Decode the ELF header and its program header table."""
    reader = ByteReader(data)
    if reader.read_bytes(4) != b"\x7fELF":
        raise ParseError("no ELF signature", 0)
    elf_class, encoding = reader.u8(), reader.u8()
    if elf_class not in (1, 2):
        raise ParseError(f"unknown ELF class {elf_class}", 4)
    if encoding not in (1, 2):
        raise ParseError(f"unknown ELF data encoding {encoding}", 5)
    is64, be = elf_class == 2, encoding == 2
    reader.seek(18)
    machine = reader.u16(be)
    reader.seek(28 if not is64 else 32)
    phoff = reader.u64(be) if is64 else reader.u32(be)
    sizes_at = 54 if is64 else 42
    reader.seek(sizes_at)
    phentsize, phnum = reader.u16(be), reader.u16(be)
    if phnum > max_headers:
        raise ParseError(f"{phnum} program headers, more than the limit of {max_headers}", sizes_at + 2)
    minimum = 56 if is64 else 32
    if phnum and phentsize < minimum:
        raise ParseError(f"program header size {phentsize} is too small", sizes_at)
    headers = []
    for index in range(phnum):
        entry = ByteReader(data, phoff + index * phentsize)
        if is64:
            kind, flags = entry.u32(be), entry.u32(be)
            offset, vaddr = entry.u64(be), entry.u64(be)
            entry.skip(8)
            filesz, memsz = entry.u64(be), entry.u64(be)
        else:
            kind, offset, vaddr = entry.u32(be), entry.u32(be), entry.u32(be)
            entry.skip(4)
            filesz, memsz, flags = entry.u32(be), entry.u32(be), entry.u32(be)
        headers.append(ProgramHeader(kind, offset, vaddr, filesz, memsz, flags))
    return ElfHeader(is64, be, machine, tuple(headers))


def parse_dynamic(data: BytesLike, *, is64: bool, big_endian: bool, max_entries: int = MAX_DYNAMIC_ENTRIES) -> list[tuple[int, int]]:
    """``(tag, value)`` pairs of a dynamic table, up to ``DT_NULL`` or the end of ``data``."""
    reader = ByteReader(data)
    size = 16 if is64 else 8
    entries = []
    while reader.remaining >= size:
        if len(entries) >= max_entries:
            raise ParseError(f"dynamic table longer than {max_entries} entries", reader.tell())
        tag = reader.u64(big_endian) if is64 else reader.u32(big_endian)
        value = reader.u64(big_endian) if is64 else reader.u32(big_endian)
        if tag == DT_NULL:
            break
        entries.append((tag, value))
    return entries


def build_elf_header(
    program_headers: list[ProgramHeader], *, is64: bool = True, big_endian: bool = False, machine: int = EM_X86_64
) -> bytes:
    """An ELF header followed by its program header table (for tests)."""
    order = "big" if big_endian else "little"
    header_size = 64 if is64 else 52
    entry_size = 56 if is64 else 32
    out = bytearray(header_size)
    out[0:4] = b"\x7fELF"
    out[4], out[5], out[6] = (2 if is64 else 1), (2 if big_endian else 1), 1
    out[16:18] = (2).to_bytes(2, order)
    out[18:20] = machine.to_bytes(2, order)
    if is64:
        out[32:40] = header_size.to_bytes(8, order)
    else:
        out[28:32] = header_size.to_bytes(4, order)
    sizes_at = 54 if is64 else 42
    out[sizes_at : sizes_at + 2] = entry_size.to_bytes(2, order)
    out[sizes_at + 2 : sizes_at + 4] = len(program_headers).to_bytes(2, order)
    for header in program_headers:
        if is64:
            out += (header.type.to_bytes(4, order) + header.flags.to_bytes(4, order) + header.offset.to_bytes(8, order)
                    + header.vaddr.to_bytes(8, order) + header.vaddr.to_bytes(8, order) + header.filesz.to_bytes(8, order)
                    + header.memsz.to_bytes(8, order) + (8).to_bytes(8, order))  # fmt: skip
        else:
            out += (header.type.to_bytes(4, order) + header.offset.to_bytes(4, order) + header.vaddr.to_bytes(4, order)
                    + header.vaddr.to_bytes(4, order) + header.filesz.to_bytes(4, order) + header.memsz.to_bytes(4, order)
                    + header.flags.to_bytes(4, order) + (4).to_bytes(4, order))  # fmt: skip
    return bytes(out)
