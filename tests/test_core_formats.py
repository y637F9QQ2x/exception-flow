"""PE headers, ARM64 .pdata/.xdata, Mach-O __unwind_info, ARM EHABI, ELF program headers and .eh_frame_hdr."""

from __future__ import annotations

import struct

import pytest

from exception_flow.core import arm64_unwind, arm_ehabi, compact_unwind, elf, pe
from exception_flow.core.eh_frame import (
    EncodingContext,
    build_eh_frame_hdr,
    parse_eh_frame_hdr,
    parse_lsda,
)
from exception_flow.core.errors import ParseError

# ----------------------------------------------------------------------- PE


def _pe_image(machine: int, plus: bool, base: int, directories: dict[int, tuple[int, int]], size: int = 0x3000) -> bytearray:
    image = bytearray(size)
    headers = pe.build_pe_headers(machine, pe32_plus=plus, image_base=base, directories=directories, size_of_image=size)
    image[: len(headers)] = headers
    return image


@pytest.mark.parametrize("plus,machine", [(True, pe.IMAGE_FILE_MACHINE_AMD64), (False, pe.IMAGE_FILE_MACHINE_I386),
                                           (True, pe.IMAGE_FILE_MACHINE_ARM64)])  # fmt: skip
def test_pe_headers_round_trip(plus, machine):
    image = _pe_image(machine, plus, 0x140000000 if plus else 0x400000, {3: (0x2000, 0x18), 10: (0x2100, 0x48)})
    headers = pe.parse_pe_headers(image)
    assert (headers.machine, headers.pe32_plus, headers.size_of_image) == (machine, plus, 0x3000)
    assert headers.image_base == (0x140000000 if plus else 0x400000) and headers.nt_offset == 0x80
    assert headers.directory(pe.IMAGE_DIRECTORY_ENTRY_EXCEPTION) == pe.DataDirectory(0x2000, 0x18)
    assert headers.directory(1) is None and headers.directory(99) is None and not headers.no_seh
    assert len(headers.directories) == 16


def test_pe_header_errors():
    with pytest.raises(ParseError, match="no MZ"):
        pe.parse_pe_headers(bytes(0x200))
    bad = bytearray(_pe_image(0x14C, False, 0x400000, {}))
    bad[0x3C:0x40] = struct.pack("<I", 0x20)
    with pytest.raises(ParseError, match="e_lfanew"):
        pe.parse_pe_headers(bad)
    bad = bytearray(_pe_image(0x14C, False, 0x400000, {}))
    bad[0x80:0x84] = b"XX\x00\x00"
    with pytest.raises(ParseError, match="no PE signature"):
        pe.parse_pe_headers(bad)
    bad = bytearray(_pe_image(0x14C, False, 0x400000, {}))
    bad[0x98:0x9A] = b"\x07\x01"
    with pytest.raises(ParseError, match="optional header magic"):
        pe.parse_pe_headers(bad)
    bad = bytearray(_pe_image(0x14C, False, 0x400000, {}))
    bad[0x94:0x96] = b"\x00\x00"  # SizeOfOptionalHeader 0
    with pytest.raises(ParseError, match="no optional header"):
        pe.parse_pe_headers(bad)
    with pytest.raises(ParseError):
        pe.parse_pe_headers(_pe_image(0x14C, False, 0x400000, {})[:0x90])  # truncated


def _safeseh_image(handlers: list[int], *, size_field: int = 0x48, base: int = 0x400000, table_va: int | None = None,
                   count: int | None = None, no_seh: bool = False) -> tuple[bytearray, pe.PeHeaders]:  # fmt: skip
    image = _pe_image(0x14C, False, base, {10: (0x2000, 0x40)})
    if no_seh:
        image[0x80 + 24 + 70 : 0x80 + 24 + 72] = struct.pack("<H", pe.IMAGE_DLLCHARACTERISTICS_NO_SEH)
    image[0x2000:0x2004] = struct.pack("<I", size_field)
    table = base + 0x2100 if table_va is None else table_va
    image[0x2040:0x2048] = struct.pack("<II", table, len(handlers) if count is None else count)
    for index, rva in enumerate(handlers):
        image[0x2100 + 4 * index : 0x2104 + 4 * index] = struct.pack("<I", rva)
    return image, pe.parse_pe_headers(image)


def test_safeseh_table():
    image, headers = _safeseh_image([0x1300, 0x1200, 0x1300])
    assert pe.parse_safeseh_table(image, headers) == [0x1200, 0x1300]
    rebased, rebased_headers = _safeseh_image([0x1200], table_va=0x10002100)  # the view was loaded at 0x10000000
    assert pe.parse_safeseh_table(rebased, rebased_headers, image_base=0x10000000) == [0x1200]
    assert pe.parse_safeseh_table(*_safeseh_image([0x1200], size_field=0x40)) is None  # pre-SafeSEH load config
    assert pe.parse_safeseh_table(*_safeseh_image([], count=0)) is None
    assert pe.parse_safeseh_table(*_safeseh_image([0x1200], table_va=0)) is None
    image, headers = _safeseh_image([0x1200], no_seh=True)
    assert headers.no_seh
    plus = _pe_image(0x8664, True, 0x140000000, {10: (0x2000, 0x40)})
    assert pe.parse_safeseh_table(plus, pe.parse_pe_headers(plus)) is None
    none = _pe_image(0x14C, False, 0x400000, {})
    assert pe.parse_safeseh_table(none, pe.parse_pe_headers(none)) is None
    with pytest.raises(ParseError, match="outside the image"):
        pe.parse_safeseh_table(*_safeseh_image([0x1200], table_va=0x900000))
    with pytest.raises(ParseError, match="limit"):
        pe.parse_safeseh_table(*_safeseh_image([0x1200], count=pe.MAX_SAFESEH_HANDLERS + 1))
    with pytest.raises(ParseError):
        pe.parse_safeseh_table(*_safeseh_image([0x1200], count=0x1000))  # runs past the image


# -------------------------------------------------------------------- ARM64


def test_arm64_pdata():
    raw = struct.pack("<IIIIIIII", 0x1000, 0x5000, 0x1100, (8 << 2) | 1, 0, 0, 0x1200, 0x3)
    entries = arm64_unwind.parse_arm64_pdata(raw, 0x7000)
    assert [(e.begin, e.flag, e.xdata_rva, e.packed_length, e.entry_rva) for e in entries] == [
        (0x1000, 0, 0x5000, None, 0x7000),
        (0x1100, 1, None, 0x20, 0x7008),
    ]
    with pytest.raises(ParseError, match="limit"):
        arm64_unwind.parse_arm64_pdata(raw, max_entries=2)
    assert arm64_unwind.parse_arm64_pdata(raw[:7]) == []


def test_arm64_xdata_layouts():
    codes = bytes.fromhex("e1e3e3e4")
    plain = arm64_unwind.build_arm64_xdata(0x80, codes, epilogs=(arm64_unwind.EpilogScope(0x70, 1),),
                                           handler_rva=0x2000, handler_data=b"\x10\x20\x30\x40")  # fmt: skip
    xdata = arm64_unwind.parse_arm64_xdata(plain, 0)
    assert (xdata.function_length, xdata.version, xdata.has_exception_data, xdata.single_epilog) == (0x80, 0, True, False)
    assert xdata.epilog_scopes == (arm64_unwind.EpilogScope(0x70, 1),) and xdata.unwind_codes == codes
    assert (xdata.handler_rva, xdata.handler_data, xdata.code_words, xdata.size) == (0x2000, 16, 1, 16)
    single = arm64_unwind.parse_arm64_xdata(arm64_unwind.build_arm64_xdata(0x40, codes, single_epilog_index=2), 0)
    assert single.single_epilog and single.epilog_count == 2 and single.epilog_scopes == () and single.handler_rva is None
    assert "one epilog, unwind codes from byte 2" in single.describe()
    extended = arm64_unwind.build_arm64_xdata(0x40, codes * 40, extended=True, handler_rva=0x10)
    parsed = arm64_unwind.parse_arm64_xdata(extended, 0)
    assert parsed.code_words == 40 and parsed.handler_rva == 0x10 and parsed.handler_data == 8 + 160 + 4
    empty = arm64_unwind.parse_arm64_xdata(arm64_unwind.build_arm64_xdata(0x10), 0)  # needs the extension word
    assert empty.code_words == 0 and empty.epilog_count == 0 and empty.size == 8
    assert parsed.describe()[0].startswith("function length 0x40, version 0, exception data, 40 code word(s)")
    assert xdata.describe(0x1000)[-1] == "handler 0x3000 (RVA 0x2000), data at 0x1010 (RVA 0x10)"
    assert xdata.describe()[2] == "  epilog at +0x70, codes from byte 1"


@pytest.mark.parametrize(
    "raw,message",
    [
        (struct.pack("<I", 1 << 18 | 1 << 27), "version"),
        (struct.pack("<II", 0x10, 1 << 24), "reserved bits"),
        (struct.pack("<II", 0x10 | 1 << 22 | 1 << 27, (0x8 // 4) | 9 << 22) + bytes(4), "past the codes"),
        (struct.pack("<II", 0x2 | 1 << 22 | 1 << 27, (0x40 // 4)) + bytes(4), "outside the function"),
        (struct.pack("<I", 0x10 | 1 << 20 | 1 << 27) + bytes(4), "truncated"),
    ],
)
def test_arm64_xdata_errors(raw, message):
    with pytest.raises(ParseError, match=message):
        arm64_unwind.parse_arm64_xdata(raw, 0)


def test_arm64_xdata_builder_validation():
    with pytest.raises(ValueError):
        arm64_unwind.build_arm64_xdata(3)
    with pytest.raises(ValueError):
        arm64_unwind.build_arm64_xdata(4, b"\x00")
    with pytest.raises(ValueError):
        arm64_unwind.build_arm64_xdata(4, epilogs=(arm64_unwind.EpilogScope(0, 0),), single_epilog_index=0)
    with pytest.raises(ValueError):
        arm64_unwind.build_arm64_xdata(4, bytes(4 * 256))


# ------------------------------------------------------------ __unwind_info

LSDA_FLAG = compact_unwind.UNWIND_HAS_LSDA


@pytest.mark.parametrize("compressed", [True, False])
def test_compact_unwind_round_trip(compressed):
    functions = [(0x1000, 0x04000000), (0x1040, LSDA_FLAG | 0x10000000 | 0x02000000), (0x1100, 0x04000000),
                 (0x1180, LSDA_FLAG | 0x20000000)]  # fmt: skip
    raw = compact_unwind.build_unwind_info(functions, end=0x1200, personalities=(0x8000, 0x8008),
                                           lsdas=((0x1040, 0x3000), (0x1180, 0x3040)), common=(0x04000000,),
                                           compressed=compressed)  # fmt: skip
    info = compact_unwind.parse_unwind_info(raw)
    assert info.version == 1 and info.common_encodings == (0x04000000,) and info.personalities == (0x8000, 0x8008)
    assert [(e.function_offset, e.function_end) for e in info.entries] == [(0x1000, 0x1040), (0x1040, 0x1100),
                                                                          (0x1100, 0x1180), (0x1180, 0x1200)]  # fmt: skip
    assert info.entries[1].has_lsda and info.entries[1].personality_index == 1 and not info.entries[0].has_lsda
    assert info.lsdas == [
        compact_unwind.CompactLsda(0x1040, 0x3000, 0x1100, 0x8000),
        compact_unwind.CompactLsda(0x1180, 0x3040, 0x1200, 0x8008),
    ]


def test_compact_unwind_lsda_without_entry_and_without_personality():
    raw = compact_unwind.build_unwind_info([(0x1000, LSDA_FLAG)], end=0x1100, lsdas=((0x1000, 0x3000), (0x2000, 0x3100)))
    info = compact_unwind.parse_unwind_info(raw)
    assert info.lsdas == [compact_unwind.CompactLsda(0x1000, 0x3000, 0x1100, None), compact_unwind.CompactLsda(0x2000, 0x3100)]
    empty = struct.pack("<7I", 1, 28, 0, 28, 0, 28, 0)
    assert compact_unwind.parse_unwind_info(empty).entries == []


def _patched(raw: bytes, offset: int, value: bytes) -> bytes:
    data = bytearray(raw)
    data[offset : offset + len(value)] = value
    return bytes(data)


def test_compact_unwind_errors():
    raw = compact_unwind.build_unwind_info([(0x1000, LSDA_FLAG | 0x10000000)], end=0x1100, personalities=(0x8000,),
                                           lsdas=((0x1000, 0x3000),))  # fmt: skip
    with pytest.raises(ParseError, match="version"):
        compact_unwind.parse_unwind_info(_patched(raw, 0, struct.pack("<I", 2)))
    index = struct.unpack_from("<I", raw, 20)[0]
    page = struct.unpack_from("<I", raw, index + 4)[0]
    with pytest.raises(ParseError, match="page kind"):
        compact_unwind.parse_unwind_info(_patched(raw, page, struct.pack("<I", 7)))
    with pytest.raises(ParseError, match="encoding index"):
        compact_unwind.parse_unwind_info(_patched(raw, page + 12, struct.pack("<I", 5 << 24)))
    with pytest.raises(ParseError, match="personality index"):
        compact_unwind.parse_unwind_info(_patched(raw, 16, struct.pack("<I", 0)))  # the personality array shrinks to 0
    with pytest.raises(ParseError, match="LSDA index bounds"):
        stop = struct.unpack_from("<I", raw, index + 12 + 8)[0]
        compact_unwind.parse_unwind_info(_patched(raw, index + 8, struct.pack("<I", stop + 3)))
    with pytest.raises(ParseError, match="index claims"):
        compact_unwind.parse_unwind_info(_patched(raw, 24, struct.pack("<I", 0x100001)))
    with pytest.raises(ParseError, match="claims"):
        compact_unwind.parse_unwind_info(_patched(raw, 8, struct.pack("<I", 0x10001)))
    with pytest.raises(ParseError, match="limit"):
        compact_unwind.parse_unwind_info(raw, max_entries=0)
    regular = compact_unwind.build_unwind_info([(0x1000, 0)], end=0x1100, compressed=False)
    with pytest.raises(ParseError, match="limit"):
        compact_unwind.parse_unwind_info(regular, max_entries=0)
    before = compact_unwind.build_unwind_info([(0x900, 0)], end=0x1100, compressed=False)
    with pytest.raises(ParseError, match="before its index entry"):
        compact_unwind.parse_unwind_info(_patched(before, struct.unpack_from("<I", before, 20)[0], struct.pack("<I", 0x1000)))
    with pytest.raises(ParseError):
        compact_unwind.parse_unwind_info(raw[:30])


def _counting_arrays(monkeypatch) -> list[int]:
    """Record how many words each ``_array`` call decodes."""
    decoded: list[int] = []
    array = compact_unwind._array

    def counting(data, offset, count, what):
        decoded.append(count)
        return array(data, offset, count, what)

    monkeypatch.setattr(compact_unwind, "_array", counting)
    return decoded


def test_compact_unwind_shared_page_is_decoded_once(monkeypatch):
    from ef_hostile import shared_page_unwind_info

    decoded = _counting_arrays(monkeypatch)
    data = shared_page_unwind_info(10000, 0, encodings=0xFFFF)  # every index entry names one 0xFFFF-encoding page
    info = compact_unwind.parse_unwind_info(data)
    assert info.entries == [] and decoded == [1, 0, 0xFFFF]  # common, personalities, then the page once
    assert sum(decoded) <= len(data) // 4  # unbounded, this was 10000 x 0xFFFF words


def test_compact_unwind_overlapping_headers_are_budgeted(monkeypatch):
    from ef_hostile import shared_array_unwind_info

    decoded = _counting_arrays(monkeypatch)
    data = shared_array_unwind_info(16, entries=False)  # 16 distinct headers sharing one 0xFFFF-encoding array
    with pytest.raises(ParseError, match="limit"):
        compact_unwind.parse_unwind_info(data)
    assert sum(decoded) <= len(data) // 4
    entries = shared_array_unwind_info(16, entries=True)  # and sharing one 0xFFFF-entry array
    with pytest.raises(ParseError, match="limit"):
        compact_unwind.parse_unwind_info(entries)
    fits = compact_unwind.parse_unwind_info(shared_array_unwind_info(1, entries=True))
    assert len(fits.entries) == 1 <= len(shared_array_unwind_info(1, entries=True)) // 4


def test_compact_unwind_shared_pages_and_duplicate_offsets():
    from ef_hostile import COMPACT_ENCODING, shared_page_unwind_info

    data = shared_page_unwind_info(61, 0xFFFF, lsdas=64)  # 61 rows naming one page of 0xFFFF copies of one function
    info = compact_unwind.parse_unwind_info(data)
    assert len(data) == 263440 and len(info.lsdas) == 64
    assert info.entries == [compact_unwind.CompactEntry(0x1000, 0x2000, COMPACT_ENCODING)]  # ends at the sentinel
    assert len(compact_unwind.parse_unwind_info(shared_page_unwind_info(1, 0xFFFF)).entries) == 1  # one page alone


def test_compact_unwind_stops_when_cancelled(monkeypatch):
    from ef_hostile import shared_page_unwind_info

    decoded = _counting_arrays(monkeypatch)
    data = shared_page_unwind_info(3, 4, lsdas=2)
    info = compact_unwind.parse_unwind_info(data, cancelled=lambda: True)
    assert info.entries == [] and info.lsdas == [] and decoded == [1, 0]  # no page was decoded
    asked: list[int] = []
    many = shared_page_unwind_info(600, 4)
    compact_unwind.parse_unwind_info(many, cancelled=lambda: asked.append(1) or False)
    assert len(asked) == 3  # every CANCEL_POLL_EVERY index entries
    assert len(compact_unwind.parse_unwind_info(data, cancelled=lambda: False).entries) == 1


# ---------------------------------------------------------------- ARM EHABI


def test_prel31():
    assert arm_ehabi.prel31(0x10, 0x8000) == 0x8010
    assert arm_ehabi.prel31(0x7FFFFFF0, 0x8000) == 0x7FF0  # negative
    assert arm_ehabi.prel31(0x80000010, 0x8000) == 0x8010  # bit 31 ignored


def test_parse_exidx_entries():
    base = 0x20000
    raw = (arm_ehabi.build_exidx_entry(0x10001, base)  # Thumb function, cannot unwind
           + arm_ehabi.build_exidx_entry(0x10100, base + 8, 0x80A8B0B0)  # inline pr0
           + arm_ehabi.build_exidx_entry(0x10200, base + 16, extab=0x21000))  # fmt: skip
    entries = arm_ehabi.parse_exidx(raw, base)
    assert [(e.function, e.thumb, e.kind, e.function_end) for e in entries] == [
        (0x10000, True, "cantunwind", 0x10100),
        (0x10100, False, "inline", 0x10200),
        (0x10200, False, "table", None),
    ]
    assert entries[1].personality_index == 0 and entries[2].extab_addr == 0x21000 and entries[2].entry_addr == base + 16
    big = b"".join(raw[i : i + 4][::-1] for i in range(0, len(raw), 4))
    assert arm_ehabi.parse_exidx(big, base, big_endian=True) == entries
    with pytest.raises(ParseError, match="bit 31"):
        arm_ehabi.parse_exidx(struct.pack("<II", 0x80000000, 1), base)
    with pytest.raises(ParseError, match="not a compact"):
        arm_ehabi.parse_exidx(struct.pack("<II", 0x10, 0x90000000), base)
    with pytest.raises(ParseError, match="limit"):
        arm_ehabi.parse_exidx(raw, base, max_entries=2)


def test_parse_extab_entries():
    base = 0x21000
    generic = struct.pack("<III", (0x20000 - base) & 0x7FFFFFFF, 0x01B0B0B0, 0xB0B0B0B0) + b"LSDA"
    entry = arm_ehabi.parse_extab_entry(generic, 0, base)
    assert (entry.model, entry.personality, entry.opcode_words, entry.lsda_addr) == ("generic", 0x20000, 2, base + 12)
    pr0 = arm_ehabi.parse_extab_entry(struct.pack("<I", 0x80B0B0B0), 0, base)
    assert (pr0.model, pr0.personality_index, pr0.opcode_words, pr0.lsda_addr) == ("compact", 0, 1, base + 4)
    pr1 = arm_ehabi.parse_extab_entry(struct.pack("<II", 0x8101B0B0, 0xB0B0B0B0), 0, base)
    assert (pr1.personality_index, pr1.opcode_words, pr1.lsda_addr) == (1, 2, base + 8)
    with pytest.raises(ParseError, match="personality index 5"):
        arm_ehabi.parse_extab_entry(struct.pack("<I", 0x85000000), 0, base)
    with pytest.raises(ParseError, match="not a compact"):
        arm_ehabi.parse_extab_entry(struct.pack("<I", 0xC0000000), 0, base)
    with pytest.raises(ParseError):
        arm_ehabi.parse_extab_entry(struct.pack("<II", 0x10, 0x05000000), 0, base)  # opcodes run past the data


# ---------------------------------------------------------------------- ELF


@pytest.mark.parametrize("is64,big", [(True, False), (False, False), (True, True), (False, True)])
def test_elf_program_headers(is64, big):
    headers = [elf.ProgramHeader(elf.PT_LOAD, 0, 0x400000, 0x1000, 0x1000, 5),
               elf.ProgramHeader(elf.PT_GNU_EH_FRAME, 0x800, 0x400800, 0x40, 0x40, 4)]  # fmt: skip
    parsed = elf.parse_elf_header(elf.build_elf_header(headers, is64=is64, big_endian=big, machine=elf.EM_AARCH64))
    assert parsed.is64 == is64 and parsed.big_endian == big and parsed.machine == elf.EM_AARCH64
    assert parsed.program_headers == tuple(headers)
    assert parsed.find(elf.PT_GNU_EH_FRAME) == headers[1] and parsed.find(elf.PT_ARM_EXIDX) is None


def test_elf_header_errors():
    with pytest.raises(ParseError, match="signature"):
        elf.parse_elf_header(b"MZ" + bytes(62))
    raw = bytearray(elf.build_elf_header([]))
    raw[4] = 3
    with pytest.raises(ParseError, match="class"):
        elf.parse_elf_header(raw)
    raw = bytearray(elf.build_elf_header([]))
    raw[5] = 0
    with pytest.raises(ParseError, match="encoding"):
        elf.parse_elf_header(raw)
    raw = bytearray(elf.build_elf_header([elf.ProgramHeader(1, 0, 0, 0, 0, 0)]))
    raw[54:56] = struct.pack("<H", 8)
    with pytest.raises(ParseError, match="too small"):
        elf.parse_elf_header(raw)
    with pytest.raises(ParseError, match="limit"):
        elf.parse_elf_header(elf.build_elf_header([elf.ProgramHeader(1, 0, 0, 0, 0, 0)] * 3), max_headers=2)
    with pytest.raises(ParseError):
        elf.parse_elf_header(elf.build_elf_header([elf.ProgramHeader(1, 0, 0, 0, 0, 0)])[:80])


def test_parse_dynamic():
    table = struct.pack("<QQQQQQ", 1, 0x10, elf.DT_PLTGOT, 0x404000, elf.DT_NULL, 0)
    assert elf.parse_dynamic(table, is64=True, big_endian=False) == [(1, 0x10), (elf.DT_PLTGOT, 0x404000)]
    assert elf.parse_dynamic(struct.pack(">IIII", 3, 0x8000, 0, 0), is64=False, big_endian=True) == [(3, 0x8000)]
    assert elf.parse_dynamic(struct.pack("<II", 3, 5) + b"\x01", is64=False, big_endian=False) == [(3, 5)]
    with pytest.raises(ParseError, match="longer than"):
        elf.parse_dynamic(struct.pack("<IIII", 1, 1, 1, 1), is64=False, big_endian=False, max_entries=1)


# ------------------------------------------------------------- .eh_frame_hdr


def test_eh_frame_hdr_round_trip():
    ctx = EncodingContext(data_addr=0x402800)
    table = [(0x401000, 0x402018), (0x401100, 0x402040)]
    hdr = parse_eh_frame_hdr(build_eh_frame_hdr(0x402000, table, ctx), ctx)
    assert (hdr.version, hdr.eh_frame_ptr, hdr.fde_count, hdr.table) == (1, 0x402000, 2, table)
    assert hdr.eh_frame_ptr_encoding == 0x1B and hdr.table_encoding == 0x3B
    bare = parse_eh_frame_hdr(bytes((1, 0x1B, 0xFF, 0xFF)) + struct.pack("<i", -0x804), ctx)
    assert bare.eh_frame_ptr == 0x402000 and bare.table == [] and bare.fde_count == 0


def test_eh_frame_hdr_errors():
    ctx = EncodingContext(data_addr=0x402800)
    with pytest.raises(ParseError, match="version"):
        parse_eh_frame_hdr(bytes((2, 0x1B, 3, 0x3B)) + bytes(8), ctx)
    with pytest.raises(ParseError, match="no eh_frame_ptr"):
        parse_eh_frame_hdr(bytes((1, 0xFF, 3, 0x3B)), ctx)
    raw = build_eh_frame_hdr(0x402000, [(0x401000, 0x402018)] * 3, ctx)
    with pytest.raises(ParseError, match="limit"):
        parse_eh_frame_hdr(raw, ctx, max_entries=2)
    with pytest.raises(ParseError):
        parse_eh_frame_hdr(raw[:-1], ctx)


# ------------------------------------------------------------ target2 LSDAs


def _target2_lsda(mode: str, data_addr: int) -> bytes:
    head = bytes((0xFF, 0x00, 0x0E, 0x01, 0x04, 0x00, 0x10, 0x20, 0x01))  # call site [0, 0x10) -> pad 0x20, action 1
    actions = bytes((0x01, 0x01, 0x7F, 0x00))  # filter 1, then filter -1
    if mode == "rel":
        type_word, spec_word = 0x100 - 13, 0x200 - 17  # slots at data_addr + 0x100 / + 0x200
    else:
        type_word, spec_word = data_addr + 0x100, data_addr + 0x200
    return head + actions + struct.pack("<III", type_word, spec_word, 0)


@pytest.mark.parametrize("mode", ["rel", "abs"])
def test_lsda_with_arm_target2_type_table(mode):
    ctx = EncodingContext(address_size=4, data_addr=0x30000, func_base=0x10000)
    lsda = parse_lsda(_target2_lsda(mode, 0x30000), 0, ctx, ttype_target2=mode)
    assert [(s.start_addr, s.end_addr, s.landing_pad_addr) for s in lsda.call_sites] == [(0x10000, 0x10010, 0x10020)]
    assert lsda.type_table == [0x30100] and lsda.ttype_indirect == (mode == "rel")
    assert lsda.spec_values == [(-1, [0x30200])] and lsda.spec_types(-1) == [0x30200] and lsda.spec_types(-5) == []
    assert lsda.ttype_target2 == mode


def test_lsda_target2_errors_and_generic_spec_values():
    ctx = EncodingContext(address_size=4, data_addr=0x30000, func_base=0x10000)
    with pytest.raises(ValueError):
        parse_lsda(_target2_lsda("rel", 0), 0, ctx, ttype_target2="weird")
    raw = bytearray(_target2_lsda("rel", 0))
    raw[2] = 0x02  # the type table base moves into the action table
    with pytest.raises(ParseError):
        parse_lsda(bytes(raw), 0, ctx, ttype_target2="rel")
    endless = _target2_lsda("abs", 0)[:-4] + struct.pack("<I", 7) * 2000  # a spec list without its terminator
    with pytest.raises(ParseError, match="longer than"):
        parse_lsda(endless, 0, ctx, ttype_target2="abs")



def test_compact_unwind_builder_reuses_page_encodings():
    raw = compact_unwind.build_unwind_info([(0x1000, 0x02000000), (0x1040, 0x02000000), (0x1080, 0x03000000)], end=0x1100)
    info = compact_unwind.parse_unwind_info(raw)
    assert [e.encoding for e in info.entries] == [0x02000000, 0x02000000, 0x03000000]


def test_lsda_spec_index_limit():
    from exception_flow.core.eh_frame import ActionRecord, CallSite, LSDA, build_lsda
    from exception_flow.core.reader import encode_uleb128

    ctx = EncodingContext(data_addr=0x3000, func_base=0x1000)
    lsda = LSDA(0, 0, 0xFF, 0x03, 0x01, [CallSite(0, 4, 8, 1)], [ActionRecord(0, -1, 0)], [], [(-1, [1])])
    raw = bytearray(build_lsda(lsda, ctx))
    spec_at = len(raw) - 2  # the spec list "01 00" is the last thing written
    raw[spec_at : spec_at + 2] = encode_uleb128(0x10001) + b"\x00"
    with pytest.raises(ParseError, match="exceeds the limit"):
        parse_lsda(bytes(raw), 0, ctx)
