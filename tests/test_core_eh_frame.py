""".eh_frame CIE/FDE records, every DW_EH_PE pointer encoding, and GCC LSDAs."""

from __future__ import annotations

import os
import struct
import time

import pytest

from exception_flow.core import eh_frame as ehf
from exception_flow.core.eh_frame import (
    CIE,
    DW_EH_PE_absptr,
    DW_EH_PE_aligned,
    DW_EH_PE_datarel,
    DW_EH_PE_funcrel,
    DW_EH_PE_indirect,
    DW_EH_PE_omit,
    DW_EH_PE_pcrel,
    DW_EH_PE_sdata2,
    DW_EH_PE_sdata4,
    DW_EH_PE_sdata8,
    DW_EH_PE_signed,
    DW_EH_PE_sleb128,
    DW_EH_PE_textrel,
    DW_EH_PE_udata2,
    DW_EH_PE_udata4,
    DW_EH_PE_udata8,
    DW_EH_PE_uleb128,
    FDE,
    LSDA,
    ActionRecord,
    CallSite,
    EncodingContext,
    build_eh_frame,
    build_lsda,
    describe_encoding,
    encode_pointer,
    encoded_size,
    parse_cie,
    parse_eh_frame,
    parse_eh_frame_section,
    parse_fde,
    parse_lsda,
    read_encoded,
)
from exception_flow.core.errors import ParseError
from exception_flow.core.reader import ByteReader, encode_sleb128, encode_uleb128

# A CIE hand-encoded from the LSB layout, in the shape GCC uses for x86-64 code: "zR", code
# alignment 1, data alignment -8, RA r16, augmentation data 1b (pcrel|sdata4), DW_CFA_def_cfa
# r7 ofs 8, DW_CFA_offset r16 at cfa-8, two DW_CFA_nop.
GCC_CIE = bytes.fromhex("1400000000000000017a5200017810011b0c070890010000")

SECTION = 0x2000
TEXT = 0x1000
GOT = 0x4000
CTX = EncodingContext(address_size=8, data_addr=0x10000, text_base=TEXT, data_base=GOT, func_base=0x1100)


def record(body: bytes) -> bytes:
    return struct.pack("<I", len(body)) + body


def fde_body(position: int, cie_offset: int, pc_begin: int, pc_range: int, aug: bytes | None = b"", instructions: bytes = b"") -> bytes:
    """FDE using pcrel|sdata4 pointers; ``position`` is the FDE's offset in the section."""
    field = SECTION + position + 8
    body = struct.pack("<Ii", position + 4 - cie_offset, pc_begin - field) + struct.pack("<i", pc_range)
    if aug is not None:
        body += encode_uleb128(len(aug)) + aug
    return body + instructions


# ---------------------------------------------------------------- encodings


def _encoded(fmt: int, raw: int, ctx: EncodingContext = CTX) -> bytes:
    size = ctx.address_size
    order = "<"
    table = {
        DW_EH_PE_absptr: ("Q" if size == 8 else "I"), DW_EH_PE_signed: ("q" if size == 8 else "i"),
        DW_EH_PE_udata2: "H", DW_EH_PE_udata4: "I", DW_EH_PE_udata8: "Q",
        DW_EH_PE_sdata2: "h", DW_EH_PE_sdata4: "i", DW_EH_PE_sdata8: "q",
    }  # fmt: skip
    if fmt == DW_EH_PE_uleb128:
        return encode_uleb128(raw)
    if fmt == DW_EH_PE_sleb128:
        return encode_sleb128(raw)
    return struct.pack(order + table[fmt], raw)


FORMATS = [DW_EH_PE_absptr, DW_EH_PE_uleb128, DW_EH_PE_udata2, DW_EH_PE_udata4, DW_EH_PE_udata8,
           DW_EH_PE_signed, DW_EH_PE_sleb128, DW_EH_PE_sdata2, DW_EH_PE_sdata4, DW_EH_PE_sdata8]  # fmt: skip
APPLICATIONS = {0x00: 0, DW_EH_PE_pcrel: None, DW_EH_PE_textrel: TEXT, DW_EH_PE_datarel: GOT, DW_EH_PE_funcrel: 0x1100}


@pytest.mark.parametrize("fmt", FORMATS, ids=describe_encoding)
@pytest.mark.parametrize("application", list(APPLICATIONS), ids=lambda a: describe_encoding(a) or "abs")
def test_every_pointer_encoding(fmt, application):
    raw = 0x1234
    data = b"\xaa\xaa\xaa" + _encoded(fmt, raw) + b"\xbb"
    reader = ByteReader(data, 3)
    value = read_encoded(reader, fmt | application, CTX)
    base = APPLICATIONS[application]
    expected = raw + (CTX.data_addr + 3 if base is None else base)
    assert value == expected
    assert reader.tell() == len(data) - 1
    encoded = encode_pointer(value, fmt | application, CTX.data_addr + 3, CTX)
    assert ByteReader(encoded).remaining == len(_encoded(fmt, raw))
    assert read_encoded(ByteReader(b"\xaa\xaa\xaa" + encoded, 3), fmt | application, CTX) == value


@pytest.mark.parametrize("fmt", [DW_EH_PE_signed, DW_EH_PE_sleb128, DW_EH_PE_sdata2, DW_EH_PE_sdata4, DW_EH_PE_sdata8])
def test_signed_formats_and_pcrel_backwards(fmt):
    data = b"\x00" * 8 + _encoded(fmt, -0x10)
    assert read_encoded(ByteReader(data, 8), fmt | DW_EH_PE_pcrel, CTX) == CTX.data_addr + 8 - 0x10
    assert read_encoded(ByteReader(data, 8), fmt, CTX) == (1 << 64) - 0x10  # absolute: masked to the address size


def test_zero_is_never_relocated():
    for encoding in (DW_EH_PE_pcrel | DW_EH_PE_sdata4, DW_EH_PE_datarel | DW_EH_PE_udata4, DW_EH_PE_indirect | 0x1B):
        reader = ByteReader(bytes(4))
        assert read_encoded(reader, encoding, CTX, allow_indirect=True) == 0 and reader.tell() == 4
        assert encode_pointer(0, encoding, 0x123, CTX) == bytes(4)
    # textrel with no base known: a zero needs no base
    assert read_encoded(ByteReader(bytes(4)), DW_EH_PE_textrel | DW_EH_PE_udata4, EncodingContext()) == 0


def test_omit_consumes_nothing():
    reader = ByteReader(b"\x01\x02")
    assert read_encoded(reader, DW_EH_PE_omit, CTX) is None and reader.tell() == 0
    assert encode_pointer(5, DW_EH_PE_omit, 0, CTX) == b""
    assert describe_encoding(DW_EH_PE_omit) == "omit"


def test_aligned_pointers():
    ctx = EncodingContext(address_size=8, data_addr=0x1003)
    data = bytes(5) + struct.pack("<Q", 0xDEADBEEF)  # 0x1003 + 5 = 0x1008 is aligned
    reader = ByteReader(data)
    assert read_encoded(reader, DW_EH_PE_aligned, ctx) == 0xDEADBEEF and reader.tell() == 13
    assert encode_pointer(0xDEADBEEF, DW_EH_PE_aligned, 0x1003, ctx) == data
    with pytest.raises(ParseError, match="absptr"):
        read_encoded(ByteReader(data), DW_EH_PE_aligned | DW_EH_PE_udata4, ctx)


def test_32_bit_and_big_endian_contexts():
    ctx = EncodingContext(address_size=4, big_endian=True, data_addr=0x100)
    reader = ByteReader(struct.pack(">I", 0x400) + struct.pack(">h", -2) + struct.pack(">i", 0x10))
    assert read_encoded(reader, DW_EH_PE_absptr, ctx) == 0x400
    assert read_encoded(reader, DW_EH_PE_sdata2, ctx) == 0xFFFFFFFE
    assert read_encoded(reader, DW_EH_PE_pcrel | DW_EH_PE_sdata4, ctx) == 0x100 + 6 + 0x10
    assert encode_pointer(0x100 + 6 + 0x10, DW_EH_PE_pcrel | DW_EH_PE_sdata4, 0x106, ctx) == struct.pack(">i", 0x10)
    assert encode_pointer(0xFFFFFFFE, DW_EH_PE_signed, 0, ctx) == struct.pack(">i", -2)
    assert encode_pointer(0x50, DW_EH_PE_pcrel | DW_EH_PE_absptr, 0x100, ctx) == struct.pack(">I", 0xFFFFFF50)
    assert encoded_size(DW_EH_PE_absptr, 4) == 4 and encoded_size(DW_EH_PE_signed, 8) == 8
    assert [encoded_size(f, 8) for f in (DW_EH_PE_udata2, DW_EH_PE_sdata4, DW_EH_PE_udata8)] == [2, 4, 8]


def test_indirect_values_are_slot_addresses():
    data = struct.pack("<i", 0x40)
    with pytest.raises(ParseError, match="indirect"):
        read_encoded(ByteReader(data), 0x9B, CTX)
    assert read_encoded(ByteReader(data), 0x9B, CTX, allow_indirect=True) == CTX.data_addr + 0x40
    assert describe_encoding(0x9B) == "indirect|pcrel|sdata4"
    assert describe_encoding(0x03) == "udata4"


@pytest.mark.parametrize("encoding", [0x05, 0x06, 0x07, 0x0D, 0x0E, 0x0F, 0x60, 0x70, 0x53, 0x100, -1])
def test_unknown_encodings_are_rejected(encoding):
    with pytest.raises(ParseError):
        read_encoded(ByteReader(bytes(8)), encoding, CTX, allow_indirect=True)
    with pytest.raises((ParseError, ValueError)):
        encode_pointer(8, encoding, 0, CTX)
    if 0 <= encoding <= 0xFF:
        assert "fmt" in describe_encoding(encoding) or "app" in describe_encoding(encoding) or encoding == 0x53


def test_missing_bases_and_variable_sizes():
    bare = EncodingContext()
    for application in (DW_EH_PE_textrel, DW_EH_PE_datarel, DW_EH_PE_funcrel):
        with pytest.raises(ParseError, match="base is known"):
            read_encoded(ByteReader(struct.pack("<I", 4)), application | DW_EH_PE_udata4, bare)
        with pytest.raises(ValueError, match="base is known"):
            encode_pointer(4, application | DW_EH_PE_udata4, 0, bare)
    for encoding in (DW_EH_PE_uleb128, DW_EH_PE_sleb128, DW_EH_PE_omit):
        with pytest.raises(ParseError, match="fixed size"):
            encoded_size(encoding, 8)
    with pytest.raises(ValueError):
        EncodingContext(address_size=2)
    assert CTX.replace(func_base=None).func_base is None and CTX.mask == (1 << 64) - 1


def test_encode_pointer_range_errors():
    with pytest.raises(ValueError, match="does not fit"):
        encode_pointer(0x10000, DW_EH_PE_udata2, 0, CTX)
    with pytest.raises(ValueError, match="does not fit"):
        encode_pointer(0x10, DW_EH_PE_pcrel | DW_EH_PE_udata4, 0x20, CTX)  # negative delta, unsigned field
    with pytest.raises(ValueError, match="negative"):
        encode_pointer(0x10, DW_EH_PE_pcrel | DW_EH_PE_uleb128, 0x20, CTX)
    with pytest.raises(ValueError, match="stored as 0"):
        encode_pointer(0x20, DW_EH_PE_pcrel | DW_EH_PE_sdata4, 0x20, CTX)
    assert encode_pointer(0x10, DW_EH_PE_pcrel | DW_EH_PE_sleb128, 0x20, CTX) == encode_sleb128(-0x10)


# ------------------------------------------------------------------ CIE/FDE


def test_gcc_canonical_cie():
    cie = parse_cie(GCC_CIE, 0, CTX)
    assert (cie.version, cie.augmentation, cie.code_align, cie.data_align, cie.return_reg) == (1, "zR", 1, -8, 16)
    assert cie.fde_encoding == 0x1B and cie.lsda_encoding == DW_EH_PE_omit and cie.personality is None
    assert cie.initial_instructions == bytes.fromhex("0c070890010000") and cie.has_augmentation_data and not cie.has_lsda
    assert build_eh_frame([cie]) == GCC_CIE


def _cxx_section() -> tuple[bytes, int, int]:
    """zPLR CIE (personality via DW.ref slot), an FDE with an LSDA, a zR CIE and an FDE without."""
    personality_slot, lsda = 0x6000, 0x3000
    cie = b"\x00\x00\x00\x00\x01zPLR\x00\x01\x78\x10\x07\x9b" + struct.pack("<i", personality_slot - (SECTION + 0x13))
    cie += b"\x1b\x1b" + bytes.fromhex("0c07089001") + b"\x00\x00"
    section = record(cie)
    assert len(section) == 0x20
    instructions = bytes.fromhex("410e108602430d06000000")
    fde = fde_body(0x20, 0, 0x1130, 0x42, struct.pack("<i", lsda - (SECTION + 0x20 + 0x11)), instructions)
    section += record(fde)
    second_cie = len(section)
    section += GCC_CIE
    section += record(fde_body(len(section), second_cie, 0x1180, 0x10))
    return section + bytes(4), personality_slot, lsda


def test_eh_frame_with_personality_and_lsda():
    data, slot, lsda = _cxx_section()
    parsed = parse_eh_frame_section(data, SECTION)
    assert parsed.errors == [] and parsed.terminated
    assert [c.offset for c in parsed.cies] == [0, 0x40]
    cxx = parsed.cies[0]
    assert cxx.augmentation == "zPLR" and cxx.personality_encoding == 0x9B and cxx.personality == slot
    assert cxx.lsda_encoding == 0x1B and cxx.fde_encoding == 0x1B and cxx.has_lsda
    first, second = parsed.fdes
    assert (first.initial_loc, first.range, first.lsda_ptr, first.offset, first.end_loc) == (0x1130, 0x42, lsda, 0x20, 0x1172)
    assert first.instructions == bytes.fromhex("410e108602430d06000000") and first.cie is cxx
    assert first.contains(0x1171) and not first.contains(0x1172)
    assert (second.initial_loc, second.range, second.lsda_ptr) == (0x1180, 0x10, None)
    assert parse_eh_frame(data, SECTION) == parsed.fdes
    rebuilt = build_eh_frame(parsed.cies[:1] + [first] + parsed.cies[1:] + [second], SECTION, terminator=True)
    assert rebuilt == data
    assert parse_fde(data, 0x20, EncodingContext(data_addr=SECTION)) == first
    assert parse_cie(data, 0x40, EncodingContext(data_addr=SECTION)).augmentation == "zR"


def test_records_after_the_terminator_are_ignored():
    data, _, _ = _cxx_section()
    parsed = parse_eh_frame_section(data + GCC_CIE, SECTION)
    assert parsed.terminated and len(parsed.cies) == 2
    assert not parse_eh_frame_section(data[:-4], SECTION).terminated


def test_extended_length_records():
    body = GCC_CIE[4:]
    data = b"\xff\xff\xff\xff" + struct.pack("<Q", len(body)) + body
    parsed = parse_eh_frame_section(data, 0)
    assert len(parsed.cies) == 1 and parsed.cies[0].augmentation == "zR"


def test_long_augmentation_data_uses_a_multi_byte_length():
    cie = CIE("z" + "P" * 20, 1, -8, 16, personality_encoding=DW_EH_PE_pcrel | DW_EH_PE_sdata8, personality=0x5000)
    data = build_eh_frame([cie], 0x7000)
    parsed = parse_cie(data, 0, EncodingContext(data_addr=0x7000))
    assert parsed.personality == 0x5000 and parsed.augmentation == cie.augmentation
    assert build_eh_frame([parsed], 0x7000) == data


def test_cie_versions_and_augmentations():
    v3 = record(b"\x00\x00\x00\x00\x03\x00\x04\x7c" + encode_uleb128(300) + b"\x0c\x07\x08")
    cie = parse_cie(v3, 0, CTX)
    assert (cie.version, cie.code_align, cie.data_align, cie.return_reg, cie.fde_encoding) == (3, 4, -4, 300, 0)
    assert not cie.has_augmentation_data and build_eh_frame([cie]) == v3
    v4 = record(b"\x00\x00\x00\x00\x04zR\x00\x04\x00\x01\x7c\x08\x01\x03")
    cie = parse_cie(v4, 0, CTX)
    assert cie.address_size == 4 and cie.segment_size == 0 and cie.fde_encoding == DW_EH_PE_udata4
    assert build_eh_frame([cie]) == v4
    eh = record(b"\x00\x00\x00\x00\x01eh\x00" + struct.pack("<Q", 0x1234) + b"\x01\x78\x10")
    cie = parse_cie(eh, 0, CTX)
    assert cie.eh_data == 0x1234 and cie.augmentation == "eh" and build_eh_frame([cie]) == eh
    signal = record(b"\x00\x00\x00\x00\x01zRSBG\x00\x01\x78\x10\x01\x1b")
    cie = parse_cie(signal, 0, CTX)
    assert cie.signal_frame and build_eh_frame([cie]) == signal
    unknown = record(b"\x00\x00\x00\x00\x01zRX\x00\x01\x78\x10\x03\x1b\xee\xee")
    cie = parse_cie(unknown, 0, CTX)
    assert cie.fde_encoding == 0x1B and cie.initial_instructions == b""  # the rest of the data is skipped
    with pytest.raises(ValueError, match="augmentation character"):
        build_eh_frame([cie])


@pytest.mark.parametrize(
    "body,message",
    [
        (b"\x00\x00\x00\x00\x02\x00\x01\x78\x10", "version 2"),
        (b"\x00\x00\x00\x00\x01ab\x00\x01\x78\x10", "unsupported augmentation"),
        (b"\x00\x00\x00\x00\x04\x00\x02\x00\x01\x78\x10", "address size 2"),
        (b"\x00\x00\x00\x00\x04\x00\x08\x01\x01\x78\x10", "segmented"),
        (b"\x00\x00\x00\x00\x01zR\x00\x01\x78\x10\x01\xff", "cannot be omit"),
        (b"\x00\x00\x00\x00\x01zR\x00\x01\x78\x10\x01\x9b", "indirect"),
        (b"\x00\x00\x00\x00\x01zL\x00\x01\x78\x10\x01\x9b", "indirect"),
        (b"\x00\x00\x00\x00\x01zR\x00\x01\x78\x10\x01\x07", "unknown pointer format"),
        (b"\x00\x00\x00\x00\x01zR\x00\x01\x78\x10\x05\x1b", "truncated"),
        (b"\x00\x00\x00\x00\x01zR", "unterminated"),
        (b"\x00\x00\x00\x00\x01" + b"z" * 70 + b"\x00", "longer than 64"),
    ],
)
def test_malformed_cies(body, message):
    with pytest.raises(ParseError, match=message):
        parse_cie(record(body), 0, CTX)


def test_bad_records_are_reported_and_skipped():
    bad_cie = record(b"\x00\x00\x00\x00\x02\x00\x01\x78\x10")
    data = bad_cie
    data += record(fde_body(len(data), 0, 0x1000, 0x10))  # FDE whose CIE is bad
    data += record(b"\x01\x02")  # too short for a CIE id
    good = len(data)
    data += GCC_CIE
    data += record(fde_body(len(data), good, 0x1200, 0x20))
    data += record(struct.pack("<I", len(data) + 4 + 0x100))  # CIE pointer before the section start
    data += record(struct.pack("<I", len(data) + 4 - good - 4))  # CIE pointer into the middle of a record
    parsed = parse_eh_frame_section(data, SECTION)
    assert [fde.initial_loc for fde in parsed.fdes] == [0x1200]
    assert len(parsed.errors) == 5
    messages = [error.message for error in parsed.errors]
    assert "unsupported CIE version 2" in messages[0]
    assert "bad CIE at 0x0" in messages[1]
    assert "truncated" in messages[2]
    assert "before the section" in messages[3]
    assert "not a CIE" in messages[4] or "bad CIE" in messages[4]
    with pytest.raises(ParseError):
        parse_eh_frame_section(data, SECTION, strict=True)


def test_record_running_past_the_data_ends_the_scan():
    data = GCC_CIE + struct.pack("<I", 0x100) + b"\x00" * 8
    parsed = parse_eh_frame_section(data, 0)
    assert len(parsed.cies) == 1 and len(parsed.errors) == 1 and "truncated" in parsed.errors[0].message
    with pytest.raises(ParseError, match="truncated"):
        parse_eh_frame_section(data, 0, strict=True)


def test_record_cap():
    data = GCC_CIE * 3
    assert len(parse_eh_frame_section(data, 0, max_records=3).cies) == 3
    with pytest.raises(ParseError, match="more than 2 records"):
        parse_eh_frame_section(data, 0, max_records=2)


def test_record_cap_can_truncate_instead_of_raising():
    """With cap_records the first max_records records survive and the result says it was capped."""
    data = GCC_CIE * 3
    capped = parse_eh_frame_section(data, 0, max_records=2, cap_records=True)
    assert len(capped.cies) == 2 and capped.capped and not capped.cancelled
    assert not parse_eh_frame_section(data, 0, max_records=3, cap_records=True).capped


def test_errors_go_to_on_error_without_being_kept():
    """A section or offset list full of bad records hands each problem to on_error and keeps none."""
    bad = b"\x01\x00\x00\x00\xff"  # a 1-byte record body: its CIE id read runs past the record
    data = bad * 50
    seen: list[int] = []
    parsed = parse_eh_frame_section(data, 0, on_error=lambda error: seen.append(error.offset))
    assert parsed.errors == [] and seen == [5 * index for index in range(50)]
    assert len(parse_eh_frame_section(data, 0).errors) == 50  # without on_error the list is unchanged
    listed: list[int] = []
    fdes, errors = ehf.parse_fdes(data, range(0, 250, 5), EncodingContext(data_addr=0), on_error=lambda offset, exc: listed.append(offset))
    assert fdes == [] and errors == [] and listed == list(range(0, 250, 5))
    assert len(ehf.parse_fdes(data, range(0, 250, 5), EncodingContext(data_addr=0))[1]) == 50


def test_cie_pointer_to_terminator_or_fde():
    data = bytes(4) + GCC_CIE
    data += record(fde_body(len(data), 4, 0x1000, 0x10))
    data += record(fde_body(len(data), 0, 0x1000, 0x10))  # points at the terminator
    fde_offset = 4 + len(GCC_CIE)
    with pytest.raises(ParseError, match="terminator"):
        parse_fde(data, len(data) - 17, EncodingContext(data_addr=SECTION))
    data2 = GCC_CIE + record(fde_body(len(GCC_CIE), 0, 0x1000, 0x10))
    data2 += record(fde_body(len(data2), len(GCC_CIE), 0x1000, 0x10))  # points at the first FDE
    parsed = parse_eh_frame_section(data2, SECTION)
    assert len(parsed.fdes) == 1 and "not a CIE" in parsed.errors[0].message
    with pytest.raises(ParseError, match="is a CIE"):
        parse_fde(data2, 0, EncodingContext(data_addr=SECTION))
    with pytest.raises(ParseError, match="terminator"):
        parse_fde(bytes(8), 0, EncodingContext())
    assert parse_fde(data, fde_offset, EncodingContext(data_addr=SECTION)).initial_loc == 0x1000


def test_big_endian_32_bit_eh_frame():
    cie_body = b"\x00\x00\x00\x00\x01zR\x00\x04\x7c\x41\x01\x1b\x0c\x01\x00"
    data = struct.pack(">I", len(cie_body)) + cie_body
    position = len(data)
    fde = struct.pack(">I", position + 4) + struct.pack(">i", 0x100000 - (0x8000 + position + 8)) + struct.pack(">i", 0x40) + b"\x00"
    data += struct.pack(">I", len(fde)) + fde
    parsed = parse_eh_frame_section(data, 0x8000, address_size=4, big_endian=True)
    assert parsed.errors == [] and parsed.fdes[0].initial_loc == 0x100000 and parsed.fdes[0].range == 0x40
    assert build_eh_frame(parsed.cies + parsed.fdes, 0x8000, address_size=4, big_endian=True) == data


def test_fde_without_augmentation_data_and_builder_checks():
    plain = record(b"\x00\x00\x00\x00\x01\x00\x01\x78\x10")
    data = plain + record(struct.pack("<I", len(plain) + 4) + struct.pack("<QQ", 0x1000, 0x20) + b"\x00")
    parsed = parse_eh_frame_section(data, 0)
    assert parsed.fdes[0].initial_loc == 0x1000 and parsed.fdes[0].instructions == b"\x00"
    fde = parsed.fdes[0]
    with pytest.raises(ValueError, match="cannot carry an LSDA"):
        build_eh_frame([parsed.cies[0], FDE(fde.cie, 0x1000, 0x20, 0x5000)])
    with pytest.raises(ValueError, match="written before"):
        build_eh_frame([fde])
    with pytest.raises(TypeError):
        build_eh_frame([object()])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="version"):
        build_eh_frame([CIE("", 1, -8, 16, version=2)])
    with pytest.raises(ValueError, match="cannot encode augmentation"):
        build_eh_frame([CIE("xy", 1, -8, 16)])
    with pytest.raises(ValueError, match="one byte"):
        build_eh_frame([CIE("", 1, -8, 300)])
    equal_copy = CIE(**{f: getattr(parsed.cies[0], f) for f in parsed.cies[0].__dataclass_fields__})
    assert build_eh_frame([parsed.cies[0], FDE(equal_copy, 0x1000, 0x20, None, instructions=b"\x00")]) == data


# --------------------------------------------------------------------- LSDA


def _lsda(lpstart: bytes = b"\xff") -> tuple[bytes, int]:
    """A GCC-style LSDA at 0x40 of a buffer mapped at 0x3000 (returns data, slot address of _ZTIi)."""
    data_addr = 0x3000
    call_sites = b""
    call_sites += encode_uleb128(0x04) + encode_uleb128(0x05) + encode_uleb128(0) + encode_uleb128(0)
    call_sites += encode_uleb128(0x10) + encode_uleb128(0x0A) + encode_uleb128(0x30) + encode_uleb128(3)
    call_sites += encode_uleb128(0x20) + encode_uleb128(0x05) + encode_uleb128(0x50) + encode_uleb128(0)
    call_sites += encode_uleb128(0x28) + encode_uleb128(0x04) + encode_uleb128(0x58) + encode_uleb128(5)
    actions = b"\x02\x00" + b"\x01\x7d" + b"\x7f\x00"  # @0: filter 2; @2: filter 1 -> @0; @4: filter -1
    header_tail = b"\x01" + encode_uleb128(len(call_sites)) + call_sites + actions
    types_size = 8
    ttype_offset = len(header_tail) + types_size
    head = lpstart + b"\x9b" + encode_uleb128(ttype_offset)
    offset = 0x40
    ttype_base = offset + len(head) + ttype_offset
    slot = 0x6100
    type_table = struct.pack("<i", 0)  # filter 2: catch(...)
    type_table += struct.pack("<i", slot - (data_addr + ttype_base - 4))  # filter 1: DW.ref._ZTIi
    spec = encode_uleb128(1) + b"\x00"  # filter -1: throw(int)
    data = bytes(offset) + head + header_tail + type_table + spec
    return data, slot


def test_gcc_lsda():
    data, slot = _lsda()
    ctx = EncodingContext(data_addr=0x3000, func_base=0x1130)
    lsda = parse_lsda(data, 0x40, ctx)
    assert lsda.lpstart == 0x1130 and lsda.region_start == 0x1130 and lsda.lpstart_encoding == DW_EH_PE_omit
    assert lsda.ttype_encoding == 0x9B and lsda.ttype_indirect and lsda.call_site_encoding == DW_EH_PE_uleb128
    assert lsda.call_sites == [
        CallSite(0x04, 0x05, 0, 0, 0x1134, None),
        CallSite(0x10, 0x0A, 0x30, 3, 0x1140, 0x1160),
        CallSite(0x20, 0x05, 0x50, 0, 0x1150, 0x1180),
        CallSite(0x28, 0x04, 0x58, 5, 0x1158, 0x1188),
    ]
    assert lsda.call_sites[1].end_addr == 0x114A
    assert lsda.action_table == [ActionRecord(0, 2, 0, None), ActionRecord(2, 1, -3, 0), ActionRecord(4, -1, 0, None)]
    assert lsda.type_table == [slot, 0]
    assert lsda.type_entry(1) == slot and lsda.type_entry(2) == 0 and lsda.type_entry(3) is None
    assert lsda.exception_specs == [(-1, [1])]
    assert [a.type_filter for a in lsda.actions_for(lsda.call_sites[1])] == [1, 2]
    assert lsda.actions_for(lsda.call_sites[0]) == [] and lsda.action(4).type_filter == -1 and lsda.action(9) is None
    assert build_lsda(lsda, ctx) == data
    assert parse_lsda(build_lsda(lsda, ctx), 0x40, ctx) == lsda


def test_lsda_explicit_lpstart_and_default_region():
    data, _ = _lsda(lpstart=b"\x03" + struct.pack("<I", 0x9000))
    lsda = parse_lsda(data, 0x40, EncodingContext(data_addr=0x3000, func_base=0x1130))
    assert lsda.lpstart == 0x9000 and lsda.call_sites[1].landing_pad_addr == 0x9030
    assert lsda.call_sites[1].start_addr == 0x1140
    plain = parse_lsda(data, 0x40, EncodingContext(data_addr=0x3000))
    assert plain.region_start == 0 and plain.call_sites[1].start_addr == 0x10


def test_lsda_without_type_table():
    data = b"\xff\xff\x03" + encode_uleb128(13) + struct.pack("<3I", 0, 4, 8) + encode_uleb128(1) + b"\x00\x00"
    lsda = parse_lsda(data, 0, EncodingContext(func_base=0x500))
    assert lsda.ttype_base is None and lsda.type_table == [] and lsda.call_sites[0].landing_pad_addr == 0x508
    assert lsda.action_table == [ActionRecord(0, 0, 0, None)]
    assert build_lsda(lsda, EncodingContext(func_base=0x500)) == data


def _lsda_with(
    actions: bytes, *, ttype: bytes = b"\x03", ttype_entries: bytes = b"", spec: bytes = b"", call_action: int = 1
) -> bytes:
    """One call site using ``actions``; type entries end at the type-table base, ``spec`` follows it."""
    call_sites = encode_uleb128(0) + encode_uleb128(4) + encode_uleb128(8) + encode_uleb128(call_action)
    tail = b"\x01" + encode_uleb128(len(call_sites)) + call_sites + actions
    if ttype == b"\xff":
        return b"\xff\xff" + tail
    return b"\xff" + ttype + encode_uleb128(len(tail) + len(ttype_entries)) + tail + ttype_entries + spec


@pytest.mark.parametrize(
    "data,message",
    [
        (_lsda_with(b"\x01\x00", ttype=b"\xff"), "without a type table"),
        (_lsda_with(b"\x7f\x00", ttype=b"\xff"), "without a type table"),
        (_lsda_with(b"\x01\x00", ttype=b"\x01"), "fixed size"),
        (b"\xff\x03\x7f\x01\x00", "outside the data"),
        (b"\xff\xff\xff\x00", "cannot be omit"),
        (b"\xff\xff\x9b\x00", "indirect"),
        (b"\xff\xff\x01\x10\x00", "truncated"),
        (_lsda_with(b"\x01\x7a"), "leaves the action table"),
        (_lsda_with(b"\x05\x00", ttype_entries=struct.pack("<I", 7)), "before the action table"),
        (_lsda_with(b"\x7f\x00", spec=b"\x81"), "truncated"),
        (_lsda_with(b"\x01\x00", call_action=9), "outside"),
    ],
)
def test_malformed_lsdas(data, message):
    with pytest.raises(ParseError, match=message):
        parse_lsda(data, 0, EncodingContext())


def test_lsda_action_cycles_stop_and_caps(monkeypatch):
    looped = _lsda_with(b"\x01\x7f", ttype_entries=struct.pack("<I", 7))  # the record links to itself
    lsda = parse_lsda(looped, 0, EncodingContext())
    assert lsda.action_table == [ActionRecord(0, 1, -1, 0)]
    assert len(lsda.actions_for(lsda.call_sites[0])) == 1
    monkeypatch.setattr(ehf, "MAX_ACTION_CHAIN", 2)
    chain = b"\x00\x01" * 2 + b"\x00\x00"  # three records, each pointing at the next
    with pytest.raises(ParseError, match="longer than 2"):
        parse_lsda(_lsda_with(chain), 0, EncodingContext())
    monkeypatch.setattr(ehf, "MAX_ACTIONS", 1)
    with pytest.raises(ParseError, match="more than 1 action"):
        parse_lsda(_lsda_with(b"\x00\x01\x00\x00"), 0, EncodingContext())
    monkeypatch.setattr(ehf, "MAX_CALL_SITES", 0)
    with pytest.raises(ParseError, match="more than 0 call sites"):
        parse_lsda(_lsda_with(b"\x00\x00"), 0, EncodingContext())


def _two_entry_lsda(actions: bytes, first: int, second: int) -> bytes:
    """Two call sites starting the action chains at records ``first`` and ``second`` (1-based indices)."""
    table = b"\x00\x01\x01" + encode_uleb128(first) + b"\x00\x01\x01" + encode_uleb128(second)
    return b"\xff\xff\x01" + encode_uleb128(len(table)) + table + actions


def test_lsda_chain_running_into_a_decoded_chain_is_not_cut_silently(monkeypatch):
    monkeypatch.setattr(ehf, "MAX_ACTION_CHAIN", 2)
    actions = b"\x00\x01" + b"\x00\x01" + b"\x00\x00"  # records 0 -> 2 -> 4
    # The first call site decodes 2 -> 4 (two records); the second adds 0 and runs on into them: three records.
    with pytest.raises(ParseError, match="action chain longer than 2"):
        parse_lsda(_two_entry_lsda(actions, 3, 1), 0, EncodingContext())
    fits = parse_lsda(_two_entry_lsda(actions, 3, 3), 0, EncodingContext())  # both chains hold exactly the limit
    assert [len(fits.actions_for(site)) for site in fits.call_sites] == [2, 2]
    looped = b"\x00\x01" + b"\x00\x7d"  # records 0 -> 2 -> 0: a cycle of exactly the limit is complete
    cycle = parse_lsda(_two_entry_lsda(looped, 1, 3), 0, EncodingContext())
    assert [[r.offset for r in cycle.actions_for(site)] for site in cycle.call_sites] == [[0, 2], [2, 0]]


def test_lsda_type_index_and_spec_caps(monkeypatch):
    monkeypatch.setattr(ehf, "MAX_TYPE_INDEX", 1)
    with pytest.raises(ParseError, match="exceeds the limit"):
        parse_lsda(_lsda_with(b"\x02\x00", ttype_entries=bytes(8)), 0, EncodingContext())
    monkeypatch.setattr(ehf, "MAX_SPEC_LENGTH", 1)
    with pytest.raises(ParseError, match="longer than 1"):
        parse_lsda(_lsda_with(b"\x7f\x00", spec=b"\x01\x01\x00"), 0, EncodingContext())


def test_lsda_builder_checks():
    data, _ = _lsda()
    ctx = EncodingContext(data_addr=0x3000, func_base=0x1130)
    lsda = parse_lsda(data, 0x40, ctx)
    import dataclasses

    with pytest.raises(ValueError, match="position-independent"):
        build_lsda(dataclasses.replace(lsda, call_site_encoding=0x1B), ctx)
    with pytest.raises(ValueError, match="no room"):
        build_lsda(dataclasses.replace(lsda, ttype_offset=1), ctx)
    with pytest.raises(ValueError, match="ttype encoding"):
        build_lsda(dataclasses.replace(lsda, ttype_encoding=DW_EH_PE_omit), ctx)
    tight = dataclasses.replace(lsda, ttype_offset=None)
    assert parse_lsda(build_lsda(tight, ctx), 0x40, ctx).type_table == lsda.type_table
    explicit = dataclasses.replace(lsda, lpstart=0x9000, lpstart_encoding=DW_EH_PE_udata4)
    assert parse_lsda(build_lsda(explicit, ctx), 0x40, ctx).lpstart == 0x9000
    big = dataclasses.replace(lsda, ttype_offset=None, type_table=lsda.type_table + [0x6100] * 40)
    assert parse_lsda(build_lsda(big, ctx), 0x40, ctx).type_table == lsda.type_table  # only referenced entries


def test_lsda_model_helpers():
    lsda = LSDA(0, 0, 0xFF, 0xFF, 1, [CallSite(0, 1, 2, 9)], [], [])
    assert lsda.actions_for(lsda.call_sites[0]) == [] and not lsda.ttype_indirect


# ------------------------------------------------------ LSDA work limits


def _old_actions_for(lsda: LSDA, call_site: CallSite) -> list[ActionRecord]:
    """The original per-call lookup (a fresh table every time)."""
    by_offset = {record.offset: record for record in lsda.action_table}
    chain: list[ActionRecord] = []
    seen: set[int] = set()
    current = call_site.action_idx - 1 if call_site.action_idx else None
    while current is not None and current not in seen and len(chain) < ehf.MAX_ACTION_CHAIN:
        record = by_offset.get(current)
        if record is None:
            break
        seen.add(current)
        chain.append(record)
        current = record.next
    return chain


def _old_spec_types(lsda: LSDA, type_filter: int) -> list[int]:
    for value, types_ in lsda.spec_values:
        if value == type_filter:
            return types_
    return []


def test_memoised_lookups_give_the_original_answers():
    data, _ = _lsda()
    parsed = parse_lsda(data, 0x40, EncodingContext(data_addr=0x3000, func_base=0x1130))
    looped = parse_lsda(_lsda_with(b"\x01\x7f", ttype_entries=struct.pack("<I", 7)), 0, EncodingContext())
    built = LSDA(0, 0, 0xFF, 0x9B, 1, [CallSite(0, 1, 2, 1), CallSite(1, 1, 2, 3), CallSite(2, 1, 2, 9), CallSite(3, 1, 2, 0)],
                 [ActionRecord(0, 1, 1, 2), ActionRecord(2, -1, 0), ActionRecord(4, 2, -5, 0)], [0x10, 0x20],
                 spec_values=[(-1, [0x10]), (-1, [0x20]), (-2, [])])  # fmt: skip
    for lsda in (parsed, looped, built):
        for site in lsda.call_sites + lsda.call_sites:  # asked twice: the memo answers the second time
            assert lsda.actions_for(site) == _old_actions_for(lsda, site)
        for type_filter in (-3, -2, -1, 0, 1):
            assert lsda.spec_types(type_filter) == _old_spec_types(lsda, type_filter)
    assert built.spec_types(-1) == [0x10]  # the first specification with a filter wins, as before
    chain = parsed.actions_for(parsed.call_sites[1])
    chain.clear()  # callers get their own list
    assert parsed.actions_for(parsed.call_sites[1]) == _old_actions_for(parsed, parsed.call_sites[1])


def _shared_chain_lsda(call_sites: int, chain: int) -> bytes:
    """``call_sites`` cleanup call sites that all start the same ``chain``-record action chain."""
    table = b"\x00\x01\x01\x01" * call_sites  # start 0, length 1, landing pad 1, action record 0
    actions = b"\x00\x01" * (chain - 1) + b"\x00\x00"  # each cleanup record links to the next
    return b"\xff\xff\x01" + encode_uleb128(len(table)) + table + actions


def test_lsda_call_sites_sharing_a_long_chain_are_refused_quickly(monkeypatch):
    walked: list[int] = []
    action_chain = ehf._action_chain

    def counting(by_offset, action_idx):
        chain = action_chain(by_offset, action_idx)
        walked.append(len(chain))
        return chain

    monkeypatch.setattr(ehf, "_action_chain", counting)
    started = time.process_time()  # CPU time: other processes cannot stretch it, unlike a wall-clock bound
    with pytest.raises(ParseError, match=r"call sites reference more than 1048576 action records in total"):
        parse_lsda(_shared_chain_lsda(0x40000, 0x400), 0, EncodingContext())
    if os.environ.get("EXCEPTION_FLOW_PERF"):  # timing is opt-in; the functional bounds always run
        assert time.process_time() - started < 30  # an algorithmic bound, not a benchmark
    assert walked == [0x400]  # the shared chain is walked once, however many call sites start it
    fits = parse_lsda(_shared_chain_lsda(0x100, 0x400), 0, EncodingContext())  # 0x40000 references: within the limit
    assert len(fits.call_sites) == 0x100 and len(fits.actions_for(fits.call_sites[-1])) == 0x400


def test_lsda_specifications_are_capped_in_total():
    # 0x10000 distinct negative filters, each reading a run of up to 0x3FF entries from one stretch of data.
    actions = bytearray()
    starts = []
    for index in range(1, 0x10001):
        starts.append(len(actions))
        actions += encode_sleb128(-index) + b"\x00"
    table = b"".join(b"\x00\x01\x01" + encode_uleb128(start + 1) for start in starts)
    tail = b"\x01" + encode_uleb128(len(table)) + table + bytes(actions)
    type_entries = struct.pack("<I", 0)
    spec = (b"\x01" * 0x3FF + b"\x00") * 0x41
    data = b"\xff\x03" + encode_uleb128(len(tail) + len(type_entries)) + tail + type_entries + spec
    started = time.monotonic()
    with pytest.raises(ParseError, match="exception specifications hold more than 65536 entries in total"):
        parse_lsda(data, 0, EncodingContext())
    if os.environ.get("EXCEPTION_FLOW_PERF"):  # timing is opt-in; the functional bounds always run
        assert time.monotonic() - started < 30


def test_large_legitimate_lsda_is_decoded():
    from exception_flow.core.recover import regions_from_lsda

    sites = 20000
    table = b"\x00\x01\x01\x01" * sites  # every call site: catch filter 1, then filter 2
    actions = b"\x01\x01" + b"\x02\x00"
    body = b"\x01" + encode_uleb128(len(table)) + table + actions + struct.pack("<II", 0, 0x6000)  # entries 2, 1
    data = b"\xff\x03" + encode_uleb128(len(body)) + body
    started = time.monotonic()
    lsda = parse_lsda(data, 0, EncodingContext(func_base=0x1000))
    regions = regions_from_lsda(lsda, function_addr=0x1000)
    if os.environ.get("EXCEPTION_FLOW_PERF"):  # timing is opt-in; the functional bounds always run
        assert time.monotonic() - started < 30
    assert len(regions) == sites and lsda.type_table == [0x6000, 0]
    assert [h.kind for h in regions[-1].handlers] == ["catch", "catch_all"]


# ------------------------------------------- overlapping records: copy budgets


def _copied(cies: list[CIE], fdes: list[FDE]) -> tuple[int, int]:
    """CFA bytes held by the distinct CIE objects (listed or used by an FDE), and by the FDEs."""
    distinct = {id(cie): cie for cie in cies + [fde.cie for fde in fdes]}
    return sum(len(cie.initial_instructions) for cie in distinct.values()), sum(len(fde.instructions) for fde in fdes)


def test_overlapping_fake_cies_are_bounded():
    from ef_hostile import overlapping_cie_eh_frame

    data = overlapping_cie_eh_frame(0x10000)
    parsed = parse_eh_frame_section(data, SECTION)
    cie_bytes, fde_bytes = _copied(parsed.cies, parsed.fdes)
    assert cie_bytes <= len(data) and fde_bytes <= len(data)  # unbounded, this was about len(data) ** 2 / 74
    assert any("overlaps" in error.message for error in parsed.errors)
    assert len(parsed.fdes) + len(parsed.errors) >= 0x10000 // 37 - 1  # every record is still visited
    with pytest.raises(ParseError, match="overlaps"):
        parse_eh_frame_section(data, SECTION, strict=True)


def test_parse_fdes_shares_one_cie_and_a_copy_budget():
    from ef_hostile import embedding_cie_eh_frame

    data, offsets = embedding_cie_eh_frame(400)
    assert parse_eh_frame_section(data, SECTION).fdes == []  # the linear scan sees one CIE
    fdes, errors = ehf.parse_fdes(data, offsets, EncodingContext(data_addr=SECTION))
    assert errors == [] and len(fdes) == 400
    assert len({id(fde.cie) for fde in fdes}) == 1  # one CIE object: its CFA bytes are copied once
    assert sum(_copied([], fdes)) <= 2 * len(data)
    greedy, offsets = embedding_cie_eh_frame(400, greedy=True)  # and every FDE claims the rest of the section
    fdes, errors = ehf.parse_fdes(greedy, offsets, EncodingContext(data_addr=SECTION))
    assert len(fdes) == 1 and len(errors) == 399 and sum(_copied([], fdes)) <= 2 * len(greedy)
    assert all("FDE overlaps FDEs already read" in exc.message for _, exc in errors)


def test_parse_fdes_agrees_with_parse_fde():
    data, _, _ = _cxx_section()
    ctx = EncodingContext(data_addr=SECTION)
    fdes, errors = ehf.parse_fdes(data, [0x20, 0x20, 0x58, 0x20], ctx)
    assert errors == [] and fdes == [parse_fde(data, 0x20, ctx), parse_fde(data, 0x58, ctx)]  # 0x20 is read once
    terminator = len(data) - 4
    fdes, errors = ehf.parse_fdes(data, [0, terminator, 0x58, len(data) + 8], ctx)
    assert [fde.offset for fde in fdes] == [0x58]
    assert [(offset, exc.message) for offset, exc in errors[:2]] == [(0, "record is a CIE, not an FDE"),
                                                                     (terminator, "terminator, not an FDE")]  # fmt: skip
    assert errors[2][0] == len(data) + 8 and "outside" in errors[2][1].message
    assert all(exc.__traceback__ is None for _, exc in errors)


def test_parsing_stops_when_asked():
    data, _, _ = _cxx_section()
    stopped = parse_eh_frame_section(data, SECTION, should_stop=lambda: True)
    assert stopped.cancelled and stopped.cies == [] and stopped.fdes == [] and not stopped.terminated
    assert not parse_eh_frame_section(data, SECTION, should_stop=lambda: False).cancelled
    assert ehf.parse_fdes(data, [0x20], EncodingContext(data_addr=SECTION), should_stop=lambda: True) == ([], [])
    asked: list[int] = []
    many = GCC_CIE * 3000

    def stop_on_the_second_poll() -> bool:
        asked.append(1)
        return len(asked) > 1

    partial = parse_eh_frame_section(many, 0, should_stop=stop_on_the_second_poll)
    assert partial.cancelled and len(partial.cies) == ehf.STOP_POLL_EVERY and len(asked) == 2


def test_failed_cies_are_cached_without_their_frames():
    bad = record(b"\x00\x00\x00\x00\x02\x00\x01\x78\x10")
    cache = ehf._CieCache(bad, CTX)
    with pytest.raises(ParseError, match="bad CIE at 0x0: unsupported CIE version 2"):
        cache.get(0)
    assert cache.known[0].__traceback__ is None
    with pytest.raises(ParseError, match="bad CIE"):
        cache.get(0)  # answered from the cache
