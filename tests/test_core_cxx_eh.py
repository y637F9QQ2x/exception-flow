"""MSVC C++ EH metadata: FuncInfo (FH3, x86 and x64) and the compressed FuncInfo4 (FH4)."""

from __future__ import annotations

import dataclasses
import os
import struct

import pytest

from ef_hostile import aliased_fh3, aliased_fh4
from ef_vectors import FH3_CHUNKS, FH3_CATCH4, FH3_KAT_CXX, FH4_CHUNKS, FH4_KAT_CXX, IMAGE_BASE_X86, X86_CHUNKS, sparse_image
from exception_flow.core.cxx_eh import (
    EH_MAGIC_NUMBER1,
    EH_MAGIC_NUMBER2,
    EH_MAGIC_NUMBER3,
    FI4_BBT,
    FI4_EHS,
    FI4_IS_CATCH,
    FI4_IS_SEPARATED,
    FI4_NO_EXCEPT,
    FI4_TRY_BLOCK_MAP,
    FI4_UNWIND_MAP,
    HT4_CONT_IS_RVA,
    FuncInfo,
    HandlerType,
    IPStateEntry,
    TryBlockMap,
    UnwindMapEntry,
    build_funcinfo,
    build_funcinfo4,
    encode_fh4_uint,
    parse_funcinfo,
    parse_funcinfo4,
    read_fh4_uint,
)
from exception_flow.core.errors import ParseError
from exception_flow.core.reader import ByteReader

BASE = 0x400000


def fh4(value: int) -> bytes:
    """Reference encoding of a FuncInfo4 integer, built bit by bit for the tests.

    A value of up to 7, 14, 21 or 28 bits takes 1-4 little-endian bytes: the
    value's bits, then a zero bit, then (bytes - 1) one bits at the bottom.
    Anything larger is the byte 0x0F followed by the plain 32-bit value.
    """
    for size in (1, 2, 3, 4):
        if value < 2 ** (7 * size):
            bits = format(value, f"0{7 * size}b") + "0" + "1" * (size - 1)
            return int(bits, 2).to_bytes(size, "little")
    return bytes((0x0F,)) + value.to_bytes(4, "little")


def td(name: bytes, pointer: int) -> bytes:
    return bytes(2 * pointer) + name + b"\x00"


def same_layout(built: bytes, image: bytes) -> bool:
    """``built`` equals ``image`` up to its length and ``image`` is zero after that."""
    return built == bytes(image[: len(built)]) and not any(image[len(built) :])


# ------------------------------------------------------------------- FH3 x86


def fh3_x86(magic: int = EH_MAGIC_NUMBER3, *, eh_flags: int = 1) -> bytearray:
    image = bytearray(0x260)
    fields = [magic, 4, BASE + 0x40, 1, BASE + 0x80, 0, 0]
    if magic >= EH_MAGIC_NUMBER2:
        fields.append(0)
    if magic >= EH_MAGIC_NUMBER3:
        fields.append(eh_flags)
    struct.pack_into(f"<{len(fields)}I", image, 0, *fields)
    struct.pack_into("<iIiIiIiI", image, 0x40, -1, BASE + 0x1000, 0, 0, 1, BASE + 0x1010, 0, 0)
    struct.pack_into("<iiiiI", image, 0x80, 1, 2, 3, 3, BASE + 0xC0)
    struct.pack_into("<IIiI", image, 0xC0, 9, BASE + 0x200, -32, BASE + 0x1100)
    struct.pack_into("<IIiI", image, 0xD0, 0, BASE + 0x240, -36, BASE + 0x1110)
    struct.pack_into("<IIiI", image, 0xE0, 0x40, 0, 0, BASE + 0x1120)
    image[0x200 : 0x200 + 32] = td(b".?AVruntime_error@std@@", 4)
    image[0x240 : 0x240 + 11] = td(b".H", 4)
    return image


def test_fh3_x86_funcinfo():
    info = parse_funcinfo(fh3_x86(), 0, base=BASE)
    assert (info.version, info.magic, info.max_state, info.size, info.x64) == (3, EH_MAGIC_NUMBER3, 4, 0x24, False)
    assert info.unwind_map == [
        UnwindMapEntry(-1, BASE + 0x1000), UnwindMapEntry(0, 0), UnwindMapEntry(1, BASE + 0x1010), UnwindMapEntry(0, 0)
    ]
    (block,) = info.try_blocks
    assert (block.try_low, block.try_high, block.catch_high, block.handler_array_addr) == (1, 2, 3, BASE + 0xC0)
    assert block.covers(1) and block.covers(2) and not block.covers(3) and not block.covers(0)
    first, second, third = block.handlers
    assert first == HandlerType(9, ".?AVruntime_error@std@@", -32, BASE + 0x1100, BASE + 0x200, None)
    assert first.is_const and first.is_reference and not first.is_volatile and not first.is_catch_all
    assert second.type_rtti_name == ".H" and second.catch_obj_offset == -36
    assert third.is_catch_all and third.type_rtti_name is None and third.adjectives == 0x40
    assert info.ip_to_state == [] and info.unwind_help is None
    assert (info.es_type_list, info.eh_flags, info.ehs, info.noexcept) == (0, 1, True, False)
    assert info.unwind_map_addr == BASE + 0x40 and info.try_block_map_addr == BASE + 0x80
    assert not info.is_catch_funclet
    assert same_layout(build_funcinfo(info, base=BASE), fh3_x86())


@pytest.mark.parametrize(
    "magic,size,has_es,has_flags",
    [(EH_MAGIC_NUMBER1, 0x1C, False, False), (EH_MAGIC_NUMBER2, 0x20, True, False), (EH_MAGIC_NUMBER3, 0x24, True, True)],
)
def test_fh3_magic_numbers_select_the_layout(magic, size, has_es, has_flags):
    info = parse_funcinfo(fh3_x86(magic), 0, base=BASE)
    assert info.magic == magic and info.size == size
    assert (info.es_type_list is not None, info.eh_flags is not None) == (has_es, has_flags)
    assert same_layout(build_funcinfo(info, base=BASE), fh3_x86(magic))


def test_fh3_bbt_flags_share_the_magic_word():
    image = fh3_x86()
    struct.pack_into("<I", image, 0, EH_MAGIC_NUMBER3 | (5 << 29))
    info = parse_funcinfo(image, 0, base=BASE)
    assert info.magic == EH_MAGIC_NUMBER3 and info.bbt_flags == 5
    assert same_layout(build_funcinfo(info, base=BASE), image)
    assert parse_funcinfo(fh3_x86(eh_flags=4), 0, base=BASE).noexcept


def test_fh3_type_names():
    image = fh3_x86()
    struct.pack_into("<I", image, 0xC4, BASE + 0x5000)  # TypeDescriptor outside the data
    image[0x240 + 8] = 0  # empty name: catch(...) per TD_IS_TYPE_ELLIPSIS
    first, second, _ = parse_funcinfo(image, 0, base=BASE).try_blocks[0].handlers
    assert first.type_rtti_name is None and not first.is_catch_all
    assert second.type_rtti_name == "" and second.is_catch_all
    image = fh3_x86()
    image[0x200 + 8 : 0x200 + 12] = b"\xff\xfe.?"
    assert parse_funcinfo(image, 0, base=BASE).try_blocks[0].handlers[0].type_rtti_name.startswith("\ufffd")
    image = fh3_x86()
    image[0x200 + 8 :] = b"A" * (len(image) - 0x208)  # unterminated
    assert parse_funcinfo(image, 0, base=BASE).try_blocks[0].handlers[0].type_rtti_name is None


def _poke(offset: int, fmt: str, *values: int) -> bytearray:
    image = fh3_x86()
    struct.pack_into(fmt, image, offset, *values)
    return image


@pytest.mark.parametrize(
    "image,message",
    [
        (_poke(0, "<I", 0x19930523), "magic"),
        (_poke(0, "<I", 0x12345678), "magic"),
        (_poke(4, "<i", -1), "maxState"),
        (_poke(4, "<i", 0x40001), "maxState"),
        (_poke(12, "<I", 0x10001), "try block count"),
        (_poke(20, "<I", 0x100001), "IP-to-state count"),
        (_poke(8, "<I", 0), "null pointer"),
        (_poke(8, "<I", BASE + 0x250), "truncated"),
        (_poke(0x40, "<i", -2), "invalid state -2"),
        (_poke(0x48, "<i", 4), "invalid state 4"),
        (_poke(0x80, "<i", 3), "invalid states 3/2/3"),
        (_poke(0x88, "<i", 4), "invalid states 1/2/4"),
        (_poke(0x8C, "<i", -1), "catch count"),
        (_poke(0x8C, "<i", 0x1001), "catch count"),
        (_poke(0x90, "<I", 0), "null pointer"),
        (_poke(0x90, "<I", BASE + 0x250), "truncated"),
        (_poke(0x90, "<I", 0x10), "outside"),
    ],
)
def test_fh3_rejects_malformed_tables(image, message):
    with pytest.raises(ParseError, match=message):
        parse_funcinfo(image, 0, base=BASE)


def test_fh3_truncated_header_and_bad_offset():
    with pytest.raises(ParseError):
        parse_funcinfo(fh3_x86()[:0x20], 0, base=BASE)
    with pytest.raises(ParseError):
        parse_funcinfo(fh3_x86(), 0x1000, base=BASE)


def test_fh3_record_budget_stops_aliased_tables():
    """Hundreds of try blocks sharing one big handler array must not run unbounded."""
    count = 600
    image = bytearray(0x48 + count * 20 + 0x1000 * 16)
    try_map = 0x48
    handlers = try_map + count * 20
    struct.pack_into("<7I", image, 0, EH_MAGIC_NUMBER1, 1, BASE + 0x40, count, BASE + try_map, 0, 0)
    struct.pack_into("<iI", image, 0x40, -1, 0)
    for index in range(count):
        struct.pack_into("<iiiiI", image, try_map + index * 20, 0, 0, 0, 0x1000, BASE + handlers)
    with pytest.raises(ParseError, match="more records than the limit"):
        parse_funcinfo(image, 0, base=BASE)
    small = bytearray(image)
    struct.pack_into("<I", small, 12, 2)  # only two try blocks: 8192 handlers in total
    assert len(parse_funcinfo(small, 0, base=BASE).try_blocks) == 2
    with pytest.raises(ParseError, match="more records"):
        parse_funcinfo(small, 0, base=BASE, max_records=5000)


def test_fh3_aliased_type_names_are_shared():
    import tracemalloc

    image, _ = aliased_fh3(4, 0x1000, x64=True)  # 4 x 4096 handlers, every one naming one 4096-character type
    tracemalloc.start()
    try:
        info = parse_funcinfo(image, 0, x64=True)
        current, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    handlers = [handler for block in info.try_blocks for handler in block.handlers]
    assert len(handlers) == 0x4000 and handlers[0].type_rtti_name == "A" * 0x1000
    assert len({id(handler.type_rtti_name) for handler in handlers}) == 1  # one string, not 16384 copies (64 MiB)
    assert current < 8 * 1024 * 1024


def test_fh3_catch_limit_stops_the_aliased_trigger(monkeypatch):
    import time

    from exception_flow.core import cxx_eh

    image, _ = aliased_fh3(511, 0x1000, x64=True)  # about 96 KB that used to decode 2,093,056 handlers
    assert len(image) < 100_000
    decoded: list[int] = []
    type_name = cxx_eh._type_name
    monkeypatch.setattr(cxx_eh, "_type_name", lambda *args: (decoded.append(1), type_name(*args))[1])
    started = time.process_time()
    with pytest.raises(ParseError, match="more records than the limit"):
        parse_funcinfo(image, 0, x64=True)
    if os.environ.get("EXCEPTION_FLOW_PERF"):  # timing is opt-in; the functional bounds always run
        assert time.process_time() - started < 30  # an algorithmic bound, not a benchmark
    assert decoded == [1]  # the shared TypeDescriptor is decoded once
    with pytest.raises(ParseError, match="more records than the limit"):
        parse_funcinfo(aliased_fh3(2, 0x1000, x64=True)[0], 0, x64=True, max_catches=0x1FFF)


def test_fh3_x86_and_fh4_aliased_type_names_are_shared():
    image, base = aliased_fh3(4, 0x1000, x64=False)
    info = parse_funcinfo(image, 0, base=base)
    handlers = [handler for block in info.try_blocks for handler in block.handlers]
    assert len(handlers) == 0x4000 and len({id(handler.type_rtti_name) for handler in handlers}) == 1
    with pytest.raises(ParseError, match="more records than the limit"):
        parse_funcinfo(aliased_fh3(5, 0x1000, x64=False)[0], 0, base=base)
    info4 = parse_funcinfo4(aliased_fh4(4, 0x1000), 0)
    handlers = [handler for block in info4.try_blocks for handler in block.handlers]
    assert len(handlers) == 0x4000 and handlers[-1].type_rtti_name == "A" * 0x1000
    assert len({id(handler.type_rtti_name) for handler in handlers}) == 1
    with pytest.raises(ParseError, match="more records than the limit"):
        parse_funcinfo4(aliased_fh4(5, 0x1000), 0)


def test_type_name_byte_budget():
    image, _ = aliased_fh3(1, 64, x64=True, name=b"B" * 200, step=1)  # 64 distinct, overlapping names
    info = parse_funcinfo(image, 0, x64=True)
    names = [handler.type_rtti_name for handler in info.try_blocks[0].handlers]
    assert names[0] == "B" * 200 and names[63] == "B" * 137 and len(set(names)) == 64
    with pytest.raises(ParseError, match="FuncInfo type names exceed the limit"):
        parse_funcinfo(image, 0, x64=True, max_name_bytes=1000)
    with pytest.raises(ParseError, match="FuncInfo type names exceed the limit"):
        parse_funcinfo4(aliased_fh4(1, 4, name=b"C" * 300), 0, max_name_bytes=300)
    assert parse_funcinfo4(aliased_fh4(1, 4, name=b"C" * 300), 0, max_name_bytes=301).try_blocks[0].handlers[0].type_rtti_name


# ------------------------------------------------------------------- FH3 x64


def fh3_x64() -> bytearray:
    image = bytearray(0x340)
    struct.pack_into("<IiIIIIIiII", image, 0x100, EH_MAGIC_NUMBER3, 2, 0x140, 1, 0x180, 3, 0x240, 0x28, 0, 1)
    struct.pack_into("<iIiI", image, 0x140, -1, 0x2000, 0, 0)
    struct.pack_into("<iiiiI", image, 0x180, 0, 0, 1, 2, 0x1C0)
    struct.pack_into("<IIiIi", image, 0x1C0, 8, 0x300, 0x30, 0x3000, 0x38)
    struct.pack_into("<IIiIi", image, 0x1D4, 0x40, 0, 0, 0x3010, 0x38)
    struct.pack_into("<IiIiIi", image, 0x240, 0x1000, 0, 0x1010, -1, 0x3004, 1)
    image[0x300 : 0x300 + 27] = td(b".?AVfoo@@", 8)
    return image


def test_fh3_x64_funcinfo():
    info = parse_funcinfo(fh3_x64(), 0x100, x64=True)
    assert (info.size, info.unwind_help, info.max_state, info.x64) == (0x28, 0x28, 2, True)
    (block,) = info.try_blocks
    assert [h.frame_offset for h in block.handlers] == [0x38, 0x38]
    assert block.handlers[0].type_rtti_name == ".?AVfoo@@" and block.handlers[0].is_reference
    assert block.handlers[1].is_catch_all
    assert info.ip_to_state == [IPStateEntry(0x1000, 0), IPStateEntry(0x1010, -1), IPStateEntry(0x3004, 1)]
    assert same_layout(build_funcinfo(info), fh3_x64())
    image = fh3_x64()
    struct.pack_into("<i", image, 0x244, -2)
    with pytest.raises(ParseError, match="invalid state -2"):
        parse_funcinfo(image, 0x100, x64=True)


def test_fh3_builder_validation():
    info = parse_funcinfo(fh3_x64(), 0x100, x64=True)
    for bad in (
        dataclasses.replace(info, version=4),
        dataclasses.replace(info, magic=0x19930519),
        dataclasses.replace(info, bbt_flags=8),
        dataclasses.replace(info, max_state=3),
        dataclasses.replace(info, unwind_map_addr=0x100),  # overlaps the FuncInfo itself
    ):
        with pytest.raises(ValueError):
            build_funcinfo(bad)
    empty = dataclasses.replace(info, try_blocks=[TryBlockMap(0, 0, 1, [], 0)], ip_to_state=[])
    assert parse_funcinfo(build_funcinfo(empty), 0x100, x64=True).try_blocks[0].handlers == []


# -------------------------------------------------------- FH4 integer codec

FH4_VECTORS = [
    (0, "00"), (1, "02"), (127, "fe"), (128, "0102"), (16383, "fdff"), (16384, "030002"),
    (2**21 - 1, "fbffff"), (2**21, "07000002"), (2**28 - 1, "f7ffffff"), (2**28, "0f00000010"),
    (2**32 - 1, "0fffffffff"), (179, "cd02"), (0x68, "d0"),
]  # fmt: skip


@pytest.mark.parametrize("value,expected", FH4_VECTORS)
def test_fh4_compressed_integers(value, expected):
    assert encode_fh4_uint(value).hex() == expected == fh4(value).hex()
    reader = ByteReader(bytes.fromhex(expected) + b"\xaa")
    assert read_fh4_uint(reader) == value and reader.remaining == 1


def test_fh4_decoder_accepts_non_canonical_forms():
    for raw, value in (("1500", 5), ("0f05000000", 5), ("ff05000000", 5), ("1b0000", 3), ("37000000", 3)):
        reader = ByteReader(bytes.fromhex(raw))
        assert read_fh4_uint(reader) == value and reader.remaining == 0


@pytest.mark.parametrize("raw", ["", "01", "03ff", "07ffff", "0f000000"])
def test_fh4_truncated_integers(raw):
    reader = ByteReader(bytes.fromhex(raw))
    with pytest.raises(ParseError):
        read_fh4_uint(reader)
    assert reader.tell() == 0


def test_fh4_encoder_rejects_bad_values():
    for bad in (-1, 2**32, True, 1.5):
        with pytest.raises(ValueError):
            encode_fh4_uint(bad)  # type: ignore[arg-type]


# ----------------------------------------------------------- FH4 structures


def fh4_image(*, header: int = FI4_UNWIND_MAP | FI4_TRY_BLOCK_MAP | FI4_EHS, start: int = 0x1000) -> bytearray:
    """FuncInfo4 at 0x100 for a function at ``start`` with every unwind and handler variant."""
    image = bytearray(0x400)
    info = bytes((header,))
    if header & FI4_BBT:
        info += fh4(3)
    if header & FI4_UNWIND_MAP:
        info += struct.pack("<i", 0x200)
    if header & FI4_TRY_BLOCK_MAP:
        info += struct.pack("<i", 0x280)
    if header & FI4_IS_SEPARATED:
        info += struct.pack("<i", 0x380)
    else:
        info += struct.pack("<i", 0x300)
    if header & FI4_IS_CATCH:
        info += fh4(0x48)
    image[0x100 : 0x100 + len(info)] = info
    # UWMap4: 4 entries; entry starts are 0x201, 0x202, 0x208, 0x20E (after the 1-byte count)
    uw = fh4(4)
    uw += fh4((1 << 2) | 0)  # state 0 -> -1, NoUW
    uw += fh4((1 << 2) | 1) + struct.pack("<i", 0x5000) + fh4(0x20)  # state 1 -> 0, DtorWithObj
    uw += fh4((6 << 2) | 2) + struct.pack("<i", 0x5010) + fh4(0x28)  # state 2 -> 1, DtorWithPtrToObj
    uw += fh4((0xE << 2) | 3) + struct.pack("<i", 0x5020)  # state 3 -> -1, RVA
    image[0x200 : 0x200 + len(uw)] = uw
    # TryBlockMap4: 1 block, states 1..2, catches to 3
    tm = fh4(1) + fh4(1) + fh4(2) + fh4(3) + struct.pack("<i", 0x2C0)
    image[0x280 : 0x280 + len(tm)] = tm
    hm = fh4(4)
    hm += bytes((0x01 | 0x02 | 0x04 | 0x10,)) + fh4(9) + struct.pack("<i", 0x340) + fh4(0x28) + struct.pack("<i", 0x6000) + fh4(0x77)
    hm += bytes((0x02 | 0x08 | 0x20,)) + struct.pack("<i", 0x360) + struct.pack("<i", 0x6010) + struct.pack("<ii", 0x1100, 0x1200)
    hm += bytes((0x20,)) + struct.pack("<i", 0x6020) + fh4(0x10) + fh4(0x20)
    hm += bytes((0x01 | 0x30,)) + fh4(0x40) + struct.pack("<i", 0x6030)  # contAddr 3 (reserved): nothing follows
    image[0x2C0 : 0x2C0 + len(hm)] = hm
    ip = fh4(3) + fh4(0x10) + fh4(2) + fh4(0x20) + fh4(0) + fh4(0x200) + fh4(4)
    image[0x300 : 0x300 + len(ip)] = ip
    image[0x340 : 0x340 + 26] = td(b".?AVbar@@", 8)
    image[0x360 : 0x360 + 19] = td(b".H", 8)
    seg = fh4(2) + struct.pack("<iiii", 0x9000, 0x3F0, start, 0x300)
    image[0x380 : 0x380 + len(seg)] = seg
    return image


def test_fh4_funcinfo_all_variants():
    info = parse_funcinfo4(fh4_image(), 0x100, function_start=0x1000)
    assert (info.version, info.magic, info.header, info.size, info.max_state) == (4, 0, 0x38, 13, 4)
    assert info.ehs and not info.noexcept and not info.is_catch_funclet and info.frame_offset is None
    assert info.unwind_map == [
        UnwindMapEntry(-1, 0, 0, None),
        UnwindMapEntry(0, 0x5000, 1, 0x20),
        UnwindMapEntry(1, 0x5010, 2, 0x28),
        UnwindMapEntry(-1, 0x5020, 3, None),
    ]
    (block,) = info.try_blocks
    assert (block.try_low, block.try_high, block.catch_high, block.handler_array_addr) == (1, 2, 3, 0x2C0)
    typed, rva_cont, relative, reserved = block.handlers
    assert typed == HandlerType(9, ".?AVbar@@", 0x28, 0x6000, 0x340, None, 0x17, (0x1077,))
    assert rva_cont.type_rtti_name == ".H" and rva_cont.continuations == (0x1100, 0x1200) and rva_cont.adjectives == 0
    assert relative.continuations == (0x1010, 0x1020) and relative.is_catch_all
    assert reserved.continuations == () and reserved.adjectives == 0x40
    assert info.ip_to_state == [IPStateEntry(0x1010, 1), IPStateEntry(0x1030, -1), IPStateEntry(0x1230, 3)]


def test_fh4_round_trip_is_exact():
    image = fh4_image()
    info = parse_funcinfo4(image, 0x100, function_start=0x1000)
    built = build_funcinfo4(info)
    assert parse_funcinfo4(built, 0x100, function_start=0x1000) == info
    assert built == bytes(image[: len(built)])


def test_fh4_function_relative_description_keeps_rva_continuations_as_addresses():
    from exception_flow.core.describe import describe_funcinfo

    # decoded without a function start: function-relative continuations stay offsets
    info = parse_funcinfo4(fh4_image(), 0x100)
    _typed, rva_cont, relative, _reserved = info.try_blocks[0].handlers
    assert rva_cont.header & HT4_CONT_IS_RVA and not relative.header & HT4_CONT_IS_RVA
    lines = describe_funcinfo(info, 0x140000000, 0x140000000, function_relative=True)
    handler_lines = [line for line in lines if "continues at" in line]
    assert any(line.endswith("continues at +0x77)") for line in handler_lines)  # typed: function offset
    assert any(line.endswith("continues at 0x140001100, 0x140001200)") for line in handler_lines)  # RVAs
    assert any(line.endswith("continues at +0x10, +0x20)") for line in handler_lines)  # function offsets
    assert not any("+0x1100" in line or "+0x1200" in line for line in lines)
    # with a known start, both kinds are image addresses
    known = describe_funcinfo(parse_funcinfo4(fh4_image(), 0x100, function_start=0x1000), 0x140000000)
    assert any(line.endswith("continues at 0x140001100, 0x140001200)") for line in known)
    assert any(line.endswith("continues at 0x140001010, 0x140001020)") for line in known)


def test_fh4_optional_header_fields():
    header = FI4_BBT | FI4_UNWIND_MAP | FI4_IS_CATCH | FI4_NO_EXCEPT
    info = parse_funcinfo4(fh4_image(header=header), 0x100, function_start=0x1000)
    assert info.bbt_flags == 3 and info.frame_offset == 0x48 and info.is_catch_funclet and info.noexcept
    assert info.try_blocks == [] and info.try_block_map_addr == 0 and not info.ehs
    assert parse_funcinfo4(build_funcinfo4(info), 0x100, function_start=0x1000) == info
    bare = parse_funcinfo4(bytes((0,)) + struct.pack("<i", 0), 0)
    assert bare.unwind_map == [] and bare.try_blocks == [] and bare.ip_to_state == [] and bare.size == 5


def test_fh4_separated_code_segments():
    image = fh4_image(header=FI4_UNWIND_MAP | FI4_TRY_BLOCK_MAP | FI4_IS_SEPARATED, start=0x1000)
    info = parse_funcinfo4(image, 0x100, function_start=0x1000)
    assert info.segments == [(0x9000, 0x3F0), (0x1000, 0x300)] and info.segment_map_addr == 0x380
    assert info.ip_to_state_addr == 0x300 and len(info.ip_to_state) == 3
    other = parse_funcinfo4(image, 0x100, function_start=0x9000)  # the other segment has its own IP map
    assert other.ip_to_state_addr == 0x3F0
    with pytest.raises(ParseError, match=r"no code segment starting at 0x7777 \(segments: 0x9000, 0x1000\)"):
        parse_funcinfo4(image, 0x100, function_start=0x7777)  # silently decoding nothing would hide the mismatch
    assert parse_funcinfo4(build_funcinfo4(info), 0x100, function_start=0x1000) == info
    struct.pack_into("<i", image, 0x109, 0)
    with pytest.raises(ParseError, match="without a segment table"):
        parse_funcinfo4(image, 0x100, function_start=0x1000)


def _fh4_poke(*writes: tuple[int, bytes], **kwargs: int) -> bytearray:
    image = fh4_image(**kwargs)
    for offset, raw in writes:
        image[offset : offset + len(raw)] = raw
    return image


@pytest.mark.parametrize(
    "image,message",
    [
        (_fh4_poke((0x100, b"\x80")), "reserved bit"),
        (_fh4_poke((0x201, fh4(0 << 2))), "links to itself"),
        (_fh4_poke((0x208, fh4((5 << 2) | 2))), "middle of an entry"),
        (_fh4_poke((0x283, fh4(4))), "invalid states 1/2/4"),
        (_fh4_poke((0x281, fh4(3))), "invalid states 3/2/3"),
        (_fh4_poke((0x101, struct.pack("<i", 0x3FF)), (0x3FF, b"\x01")), "truncated"),
        (_fh4_poke((0x101, struct.pack("<i", 0x500))), "outside the data"),
        (_fh4_poke((0x101, struct.pack("<i", -8))), "outside the data"),
        (_fh4_poke((0x200, fh4(0x40001))), "unwind map count"),
        (_fh4_poke((0x280, fh4(0x10001))), "try block count"),
        (_fh4_poke((0x2C0, fh4(0x1001))), "catch count"),
        (_fh4_poke((0x300, fh4(0x100001))), "IP-to-state count"),
        (_fh4_poke((0x300, fh4(1) + fh4(0xFFFFFFFF))), "past the 32-bit"),
        (_fh4_poke((0x380, fh4(0x1001)), header=FI4_IS_SEPARATED), "segment count"),
    ],
)
def test_fh4_rejects_malformed_tables(image, message):
    with pytest.raises(ParseError, match=message):
        parse_funcinfo4(image, 0x100, function_start=0x1000)


def test_fh4_handler_array_rva_zero_means_no_handlers():
    image = fh4_image()
    image[0x284:0x288] = struct.pack("<i", 0)
    assert parse_funcinfo4(image, 0x100).try_blocks[0].handlers == []


def test_fh4_record_budget():
    with pytest.raises(ParseError, match="more records"):
        parse_funcinfo4(fh4_image(), 0x100, max_records=5)


def test_fh4_builder_validation():
    info = parse_funcinfo4(fh4_image(), 0x100, function_start=0x1000)
    handler = info.try_blocks[0].handlers[0]
    block = info.try_blocks[0]
    bad_handlers = [
        dataclasses.replace(handler, header=None),
        dataclasses.replace(handler, header=0x100),
        dataclasses.replace(handler, header=0x12),  # adjectives without their bit
        dataclasses.replace(handler, header=0x15),  # type without its bit
        dataclasses.replace(handler, header=0x13),  # catch object without its bit
        dataclasses.replace(handler, continuations=()),
    ]
    for bad in bad_handlers:
        broken = dataclasses.replace(info, try_blocks=[dataclasses.replace(block, handlers=[bad])])
        with pytest.raises(ValueError):
            build_funcinfo4(broken)
    for broken in (
        dataclasses.replace(info, version=3),
        dataclasses.replace(info, header=0x80),
        dataclasses.replace(info, header=None),
        dataclasses.replace(info, header=FI4_IS_SEPARATED, segment_map_addr=None),
        dataclasses.replace(info, unwind_map=[UnwindMapEntry(0, 0, 0)]),
        dataclasses.replace(info, unwind_map=[UnwindMapEntry(-1, 5, 0)]),
        dataclasses.replace(info, try_blocks=[dataclasses.replace(block, handler_array_addr=0)]),
        dataclasses.replace(info, ip_to_state=[IPStateEntry(0x10, 0)]),
        dataclasses.replace(info, ip_to_state=[IPStateEntry(0x1010, -2)]),
    ):
        with pytest.raises(ValueError):
            build_funcinfo4(broken)
    fh3_style = dataclasses.replace(info, unwind_map=[UnwindMapEntry(-1, 0)], try_blocks=[])
    assert parse_funcinfo4(build_funcinfo4(fh3_style), 0x100, function_start=0x1000).unwind_map == [
        UnwindMapEntry(-1, 0, 0, None)
    ]


# ------------------------------------------------------- MSVC known answers


def test_msvc_fh4_kat_cxx():
    """``$cppxdata$kat_cxx`` and friends from the FH4 listing."""
    image = sparse_image(FH4_CHUNKS)
    info_rva = int.from_bytes(image[0x22070:0x22074], "little")  # handler data of kat_cxx's UNWIND_INFO
    assert info_rva == 0x22074
    info = parse_funcinfo4(image, info_rva, function_start=FH4_KAT_CXX)
    assert info.header == 0x38 and info.ehs  # UnwindMap | TryBlockMap | EHs
    assert info.unwind_map == [
        UnwindMapEntry(-1, 0x10B8, 1, 0x68),  # Guard g: ??1Guard@@QEAA@XZ, object at frame+68h
        UnwindMapEntry(0, 0, 0, None),
        UnwindMapEntry(1, 0x10B8, 1, 0x70),  # Guard h
        UnwindMapEntry(0, 0, 0, None),
    ]
    (block,) = info.try_blocks
    assert (block.try_low, block.try_high, block.catch_high) == (1, 2, 3)
    runtime_error, integer, ellipsis = block.handlers
    assert runtime_error == HandlerType(9, ".?AVruntime_error@std@@", 0x28, 0x184C6, 0x24AC8, None, 0x17, (FH4_KAT_CXX + 0x77,))
    assert integer == HandlerType(0, ".H", 0x24, 0x184A8, 0x24AF0, None, 0x16, (FH4_KAT_CXX + 0x5F,))
    assert ellipsis == HandlerType(0x40, None, 0, 0x184A8, 0, None, 0x11, (FH4_KAT_CXX + 0x58,))
    assert info.ip_to_state == [IPStateEntry(FH4_KAT_CXX + 179, 2), IPStateEntry(FH4_KAT_CXX + 206, -1)]
    built = build_funcinfo4(info)
    for rva, blob in FH4_CHUNKS:
        if 0x22074 <= rva < 0x220C0:  # FuncInfo4, UWMap4, TryBlockMap4, HandlerMap4, IPtoStateMap4
            assert built[rva : rva + len(blob) // 2].hex() == blob


def test_msvc_fh3_x64_kat_cxx():
    image = sparse_image(FH3_CHUNKS)
    info = parse_funcinfo(image, 0x17310, x64=True)
    assert (info.magic, info.max_state, info.unwind_help, info.es_type_list, info.eh_flags) == (EH_MAGIC_NUMBER3, 4, 0x28, 0, 1)
    assert [(e.to_state, e.action) for e in info.unwind_map] == [(-1, 0x15D8B), (0, 0), (1, 0x15D97), (0, 0)]
    (block,) = info.try_blocks
    assert [(h.adjectives, h.type_rtti_name, h.catch_obj_offset, h.handler_addr, h.frame_offset) for h in block.handlers] == [
        (9, ".?AVruntime_error@std@@", 0x30, FH3_CATCH4, 0x38),
        (0, ".H", 0x24, 0x15D55, 0x38),
        (0x40, None, 0, 0x15D70, 0x38),
    ]
    assert info.ip_to_state == [
        IPStateEntry(FH3_KAT_CXX + 187, 2), IPStateEntry(FH3_KAT_CXX + 214, -1), IPStateEntry(FH3_CATCH4 + 20, 3)
    ]
    built = build_funcinfo(info)
    for rva, blob in FH3_CHUNKS:
        if rva in (0x17310, 0x1FFD4, 0x1FFF4, 0x20008, 0x20048):
            assert built[rva : rva + len(blob) // 2].hex() == blob


def test_msvc_fh3_x86_kat_cxx():
    image = sparse_image(X86_CHUNKS)
    stub = image[0x14AB8:0x14AC2]
    assert stub[0] == 0xB8 and stub[5] == 0xE9  # mov eax, offset __ehfuncinfo$_kat_cxx; jmp ___CxxFrameHandler3
    info_va = int.from_bytes(stub[1:5], "little")
    info = parse_funcinfo(image, info_va - IMAGE_BASE_X86, base=IMAGE_BASE_X86)
    assert (info.magic, info.max_state, info.size, info.eh_flags, info.es_type_list) == (EH_MAGIC_NUMBER3, 4, 0x24, 1, 0)
    assert [(e.to_state, e.action) for e in info.unwind_map] == [(-1, 0x414A90), (0, 0), (1, 0x414A98), (0, 0)]
    (block,) = info.try_blocks
    assert [(h.adjectives, h.type_rtti_name, h.catch_obj_offset, h.handler_addr) for h in block.handlers] == [
        (9, ".?AVruntime_error@std@@", -32, 0x401163),
        (0, ".H", -36, 0x401183),
        (0x40, None, 0, 0x40118E),
    ]
    assert info.ip_to_state == []


def test_builders_with_empty_tables():
    fh3 = FuncInfo(3, EH_MAGIC_NUMBER1, 0, [], [], [], x64=False)
    built = build_funcinfo(fh3)
    assert len(built) == 0x1C and parse_funcinfo(built, 0) == dataclasses.replace(fh3, size=0x1C)
    empty4 = FuncInfo(4, 0, 0, [], [TryBlockMap(0, 0, 0, [], 0)], [], header=0)
    assert build_funcinfo4(empty4) == bytes(5)
    header = FI4_UNWIND_MAP | FI4_TRY_BLOCK_MAP
    flagged = FuncInfo(4, 0, 0, [], [], [], header=header)  # the maps are announced but have RVA 0
    assert build_funcinfo4(flagged) == bytes((header,)) + bytes(12)
    no_handlers = FuncInfo(4, 0, 1, [UnwindMapEntry(-1, 0)], [TryBlockMap(0, 0, 0, [], 0)], [], header=header,
                           unwind_map_addr=0x20, try_block_map_addr=0x30)  # fmt: skip
    parsed = parse_funcinfo4(build_funcinfo4(no_handlers), 0)
    assert parsed.try_blocks == [TryBlockMap(0, 0, 0, [], 0)] and parsed.unwind_map == [UnwindMapEntry(-1, 0, 0, None)]


def test_funcinfo_model_defaults():
    info = FuncInfo(4, 0, 0, [], [], [])
    assert not info.is_catch_funclet and not info.ehs and not info.noexcept and info.segments == []
