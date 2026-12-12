"""x64 .pdata, UNWIND_INFO (all operations, chains) and C scope tables."""

from __future__ import annotations

import dataclasses
import struct

import pytest

from ef_synthetic import CHAIN_CHILD, CHAIN_PARENT, UNWIND_VECTORS
from ef_vectors import FH4_CHUNKS, FH4_KAT_SEH, sparse_image
from exception_flow.core.errors import ParseError
from exception_flow.core.unwind_x64 import (
    UNW_FLAG_CHAININFO,
    UNW_FLAG_EHANDLER,
    UNW_FLAG_UHANDLER,
    CScopeRecord,
    RuntimeFunction,
    UnwindCode,
    UnwindInfo,
    build_c_scope_table,
    build_pdata,
    build_unwind_info,
    parse_c_scope_table,
    parse_pdata,
    parse_unwind_info,
    read_runtime_function,
    resolve_chain,
    resolve_runtime_function,
)


def code(offset: int, op: int, info: int = 0) -> bytes:
    return bytes((offset, op | (info << 4)))


def unwind(slots: bytes, *, version: int = 1, flags: int = 0, prolog: int = 0, frame: int = 0, tail: bytes = b"") -> bytes:
    assert len(slots) % 2 == 0
    return bytes((version | flags << 3, prolog, len(slots) // 2, frame)) + slots + tail


# ------------------------------------------------------------------- .pdata


def test_parse_pdata_entries_padding_and_rvas():
    raw = struct.pack("<9I", 0x1000, 0x1040, 0x3000, 0, 0, 0, 0x1040, 0x1100, 0x3010) + b"\x00\x00"
    entries = parse_pdata(raw, section_rva=0x5000)
    assert entries == [RuntimeFunction(0x1000, 0x1040, 0x3000, 0x5000), RuntimeFunction(0x1040, 0x1100, 0x3010, 0x5018)]
    assert entries[0].size == 0x40 and entries[0].contains(0x103F) and not entries[0].contains(0x1040)
    assert not entries[0].is_indirect
    assert entries[1].to_bytes() == raw[24:36]
    with pytest.raises(ParseError, match="multiple of 12"):
        parse_pdata(raw, strict=True)


@pytest.mark.parametrize("entry", [(0x2000, 0x1000, 0x3000), (0x1000, 0x1000, 0x3000), (0x1000, 0x1010, 0)])
def test_invalid_pdata_entries_are_skipped_or_rejected(entry):
    raw = struct.pack("<3I", *entry) + struct.pack("<3I", 0x4000, 0x4010, 0x5000)
    assert parse_pdata(raw) == [RuntimeFunction(0x4000, 0x4010, 0x5000, 12)]
    with pytest.raises(ParseError, match="invalid RUNTIME_FUNCTION #0"):
        parse_pdata(raw, strict=True)


def test_pdata_entry_cap():
    raw = struct.pack("<6I", 1, 2, 3, 4, 5, 6)
    assert len(parse_pdata(raw, max_entries=2)) == 2
    with pytest.raises(ParseError, match="more than the limit"):
        parse_pdata(raw, max_entries=1)
    assert parse_pdata(b"") == []


def test_read_and_resolve_runtime_function():
    image = bytearray(0x100)
    struct.pack_into("<3I", image, 0x10, 0x1000, 0x1100, 0x41)  # indirect -> entry at 0x40
    struct.pack_into("<3I", image, 0x40, 0x1000, 0x1100, 0x80)
    entry = read_runtime_function(image, 0x10)
    assert entry.is_indirect and entry.entry_rva == 0x10
    assert resolve_runtime_function(image, entry) == RuntimeFunction(0x1000, 0x1100, 0x80, 0x40)
    direct = RuntimeFunction(1, 2, 0x80)
    assert resolve_runtime_function(image, direct) is direct
    struct.pack_into("<3I", image, 0x40, 0x1000, 0x1100, 0x51)
    with pytest.raises(ParseError, match="another indirect"):
        resolve_runtime_function(image, entry)
    struct.pack_into("<3I", image, 0x40, 0x1100, 0x1000, 0x80)
    with pytest.raises(ParseError, match="invalid entry"):
        resolve_runtime_function(image, entry)
    with pytest.raises(ParseError):
        resolve_runtime_function(image, RuntimeFunction(0, 1, 0x1001))
    with pytest.raises(ParseError):
        read_runtime_function(image, 0xF8)


# -------------------------------------------------------------- unwind codes


def test_every_version_1_operation():
    slots = (
        code(0x20, 0, 3)  # PUSH_NONVOL rbx
        + code(0x1E, 1, 0) + struct.pack("<H", 0x20)  # ALLOC_LARGE 0x100
        + code(0x1A, 1, 1) + struct.pack("<I", 0x12345)  # ALLOC_LARGE 0x12345
        + code(0x14, 2, 15)  # ALLOC_SMALL 0x80
        + code(0x10, 3, 0)  # SET_FPREG
        + code(0x0C, 4, 6) + struct.pack("<H", 3)  # SAVE_NONVOL rsi 0x18
        + code(0x08, 5, 15) + struct.pack("<I", 0x10000)  # SAVE_NONVOL_FAR r15 0x10000
        + code(0x06, 8, 6) + struct.pack("<H", 2)  # SAVE_XMM128 xmm6 0x20
        + code(0x04, 9, 15) + struct.pack("<I", 0x20000)  # SAVE_XMM128_FAR xmm15 0x20000
        + code(0x02, 10, 1)  # PUSH_MACHFRAME with error code
        + code(0x01, 10, 0)  # PUSH_MACHFRAME
    )
    raw = unwind(slots, prolog=0x20, frame=0x25)
    info = parse_unwind_info(raw, 0)
    assert (info.version, info.flags, info.prolog_size, info.frame_reg, info.frame_offset) == (1, 0, 0x20, 5, 0x20)
    assert info.frame_register == "rbp" and info.count_of_codes == 20 and info.size == len(raw)
    assert info.handler_rva is None and info.chained is None and not info.is_chained
    names = [c.name for c in info.unwind_codes]
    assert names == [
        "PUSH_NONVOL", "ALLOC_LARGE", "ALLOC_LARGE", "ALLOC_SMALL", "SET_FPREG", "SAVE_NONVOL",
        "SAVE_NONVOL_FAR", "SAVE_XMM128", "SAVE_XMM128_FAR", "PUSH_MACHFRAME", "PUSH_MACHFRAME",
    ]  # fmt: skip
    assert [c.slots for c in info.unwind_codes] == [1, 2, 3, 1, 1, 2, 3, 2, 3, 1, 1]
    assert [c.register for c in info.unwind_codes] == [
        "rbx", None, None, None, None, "rsi", "r15", "xmm6", "xmm15", None, None,
    ]  # fmt: skip
    assert [c.alloc_size for c in info.unwind_codes][:4] == [None, 0x100, 0x12345, 0x80]
    assert [c.stack_offset for c in info.unwind_codes] == [
        None, None, None, None, None, 0x18, 0x10000, 0x20, 0x20000, None, None,
    ]  # fmt: skip
    assert info.describe() == [
        "version 1, flags NHANDLER, prolog 0x20, 20 code slot(s)",
        "frame register rbp, offset 0x20",
        "0x20: PUSH_NONVOL rbx",
        "0x1e: ALLOC_LARGE size=0x100",
        "0x1a: ALLOC_LARGE size=0x12345",
        "0x14: ALLOC_SMALL size=0x80",
        "0x10: SET_FPREG",
        "0x0c: SAVE_NONVOL rsi offset=0x18",
        "0x08: SAVE_NONVOL_FAR r15 offset=0x10000",
        "0x06: SAVE_XMM128 xmm6 offset=0x20",
        "0x04: SAVE_XMM128_FAR xmm15 offset=0x20000",
        "0x02: PUSH_MACHFRAME with error code",
        "0x01: PUSH_MACHFRAME",
    ]
    assert build_unwind_info(info) == raw


def test_obsolete_version_1_xmm_codes():
    raw = unwind(code(0x08, 6, 7) + struct.pack("<H", 4) + code(0x04, 7, 8) + struct.pack("<I", 0x400))
    info = parse_unwind_info(raw, 0)
    assert info.count_of_codes == 5 and build_unwind_info(info) == raw
    first, second = info.unwind_codes
    assert (first.name, first.slots, first.register, first.stack_offset) == ("SAVE_XMM", 2, "xmm7", 0x20)
    assert (second.name, second.slots, second.register, second.stack_offset) == ("SAVE_XMM_FAR", 3, "xmm8", 0x400)
    assert first.epilog_offset is None and not first.is_epilog


def test_version_2_epilog_codes_take_one_slot():
    raw = unwind(code(0x04, 6, 1) + code(0x34, 6, 2) + code(0x04, 2, 4), version=2, prolog=4)
    info = parse_unwind_info(raw, 0)
    header, epilog, alloc = info.unwind_codes
    assert info.version == 2 and info.count_of_codes == 3
    assert header.is_epilog and header.slots == 1 and header.name == "EPILOG"
    assert epilog.epilog_offset == 0x234 and header.register is None and header.stack_offset is None
    assert alloc.alloc_size == 0x28
    assert info.describe()[1:] == [
        "0x04: EPILOG flags=0x1 size=0x4",
        "0x34: EPILOG offset from end=0x234",
        "0x04: ALLOC_SMALL size=0x28",
    ]


@pytest.mark.parametrize(
    "raw,message",
    [
        (unwind(b"", version=0), "version 0"),
        (unwind(b"", version=3), "version 3"),
        (unwind(b"", flags=8), "undefined"),
        (unwind(b"", flags=UNW_FLAG_CHAININFO | UNW_FLAG_EHANDLER), "must not also"),
        (unwind(code(0, 1, 2) + b"\0\0\0\0"), "ALLOC_LARGE with invalid OpInfo 2"),
        (unwind(code(0, 7, 0) + b"\0\0", version=2), "invalid unwind operation 7"),
        (unwind(code(0, 11, 0) + b"\0\0"), "invalid unwind operation 11"),
        (unwind(code(0, 15, 0) + b"\0\0"), "invalid unwind operation 15"),
        (unwind(code(0, 4, 0)), "needs 2 slots, 1 left"),
        (unwind(code(0, 9, 0) + b"\0\0"), "needs 3 slots, 2 left"),
        (unwind(b"")[:3], "truncated"),
        (unwind(code(0, 0, 0) + code(1, 0, 0))[:-1], "truncated"),
        (unwind(code(0, 0, 0), flags=UNW_FLAG_EHANDLER, tail=b"\0\0\x10\x00"), "truncated"),
        (unwind(b"", flags=UNW_FLAG_CHAININFO, tail=bytes(11)), "truncated"),
    ],
)
def test_malformed_unwind_info(raw, message):
    with pytest.raises(ParseError, match=message):
        parse_unwind_info(raw, 0)


def test_handler_padding_and_language_data():
    raw = unwind(code(4, 2, 3), flags=UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER, prolog=4,
                 tail=b"\xee\xee" + struct.pack("<I", 0x1FB0) + b"DATA")  # fmt: skip
    info = parse_unwind_info(b"\xcc" * 8 + raw, 8)
    assert info.offset == 8 and info.has_exception_handler and info.has_termination_handler
    assert info.handler_rva == 0x1FB0 and info.handler_data == 8 + 12 and info.size == 12
    assert build_unwind_info(info, b"DATA") == raw.replace(b"\xee\xee", b"\x00\x00")
    even = parse_unwind_info(unwind(code(4, 2, 3) * 2, flags=UNW_FLAG_EHANDLER, tail=struct.pack("<I", 7)), 0)
    assert even.handler_rva == 7 and even.handler_data == 12


def _put(image: bytearray, offset: int, blob: bytes) -> None:
    image[offset : offset + len(blob)] = blob


def _chain_image() -> bytearray:
    """0x100 -chained-> 0x120 -chained (indirect, via the entry at 0x140)-> 0x160 (has the handler)."""
    image = bytearray(0x200)
    _put(image, 0x100, unwind(code(9, 4, 5) + b"\x08\x00", flags=UNW_FLAG_CHAININFO,
                              tail=struct.pack("<3I", 0x1000, 0x1010, 0x120)))  # fmt: skip
    _put(image, 0x120, unwind(code(3, 0, 7), flags=UNW_FLAG_CHAININFO,
                              tail=b"\0\0" + struct.pack("<3I", 0x9F0, 0xA00, 0x141)))  # fmt: skip
    struct.pack_into("<3I", image, 0x140, 0x900, 0x910, 0x160)
    _put(image, 0x160, unwind(code(1, 2, 1), flags=UNW_FLAG_EHANDLER, prolog=1,
                              tail=b"\0\0" + struct.pack("<I", 0x1FB0)))  # fmt: skip
    return image


def test_resolve_chain_follows_parents_and_indirect_entries():
    chain = resolve_chain(_chain_image(), 0x100)
    assert [info.offset for info in chain] == [0x100, 0x120, 0x160]
    assert chain[0].chained == RuntimeFunction(0x1000, 0x1010, 0x120, 0x108)
    assert chain[1].chained == RuntimeFunction(0x9F0, 0xA00, 0x141, 0x128)
    assert chain[-1].handler_rva == 0x1FB0 and chain[-1].unwind_codes[0].alloc_size == 0x10
    assert chain[0].describe()[-1] == "chained to 0x1000-0x1010 (unwind info 0x120)"


def test_resolve_chain_detects_bad_links_loops_and_depth():
    image = _chain_image()
    struct.pack_into("<3I", image, 0x140, 0x910, 0x900, 0x160)  # indirect target is invalid
    with pytest.raises(ParseError, match="invalid entry"):
        resolve_chain(image, 0x100)
    image = _chain_image()
    struct.pack_into("<3I", image, 0x128, 0x900, 0x910, 0x100)  # second link points back to the first
    with pytest.raises(ParseError, match="loops"):
        resolve_chain(image, 0x100)
    with pytest.raises(ParseError, match="deeper than 2"):
        resolve_chain(_chain_image(), 0x100, max_depth=2)
    image = _chain_image()
    struct.pack_into("<3I", image, 0x128, 0x900, 0x910, 0x5000)  # parent outside the data
    with pytest.raises(ParseError):
        resolve_chain(image, 0x100)


def test_resolve_chain_with_base():
    image = _chain_image()
    shifted = bytes(0x40) + bytes(image[0x40:])
    assert len(resolve_chain(memoryview(shifted)[0x40:], 0x100 - 0x40, base=0x40)) == 3


# --------------------------------------------------------- C scope tables


def test_c_scope_table():
    raw = struct.pack("<I", 3) + struct.pack(
        "<12I", 0x1011, 0x1017, 0x2000, 0, 0x1011, 0x101F, 0x2010, 0x101F, 0x102D, 0x1037, 1, 0x1037
    )
    records = parse_c_scope_table(raw, 0)
    assert records == [
        CScopeRecord(0x1011, 0x1017, 0x2000, 0),
        CScopeRecord(0x1011, 0x101F, 0x2010, 0x101F),
        CScopeRecord(0x102D, 0x1037, 1, 0x1037),
    ]
    finally_, filtered, constant = records
    assert finally_.is_finally and finally_.filter_rva is None and not finally_.is_constant_filter
    assert not filtered.is_finally and filtered.filter_rva == 0x2010
    assert constant.is_constant_filter and constant.filter_rva is None
    assert build_c_scope_table(records) == raw
    assert parse_c_scope_table(struct.pack("<I", 0), 0) == []


@pytest.mark.parametrize(
    "raw,message",
    [
        (struct.pack("<I", 0x4001), "more than the limit"),
        (struct.pack("<I", 1) + struct.pack("<4I", 0x20, 0x10, 1, 2), "empty range"),
        (struct.pack("<I", 1) + struct.pack("<4I", 0x10, 0x20, 0, 2), "no handler"),
        (struct.pack("<I", 2) + struct.pack("<4I", 0x10, 0x20, 1, 2), "truncated"),
        (b"\x01\x00", "truncated"),
    ],
)
def test_malformed_c_scope_tables(raw, message):
    with pytest.raises(ParseError, match=message):
        parse_c_scope_table(raw, 0)


# ----------------------------------------------------------------- builders


def test_builders_validate_their_input():
    base = UnwindInfo(1, 0, 0, 0, [])
    bad = [
        dataclasses.replace(base, version=3),
        dataclasses.replace(base, flags=32),
        dataclasses.replace(base, prolog_size=256),
        dataclasses.replace(base, frame_reg=16),
        dataclasses.replace(base, frame_offset=8),
        dataclasses.replace(base, frame_offset=256),
        dataclasses.replace(base, unwind_codes=[UnwindCode(0, 4, 0, 1)]),
        dataclasses.replace(base, unwind_codes=[UnwindCode(0, 0, 0, 1)] * 256),
        dataclasses.replace(base, flags=UNW_FLAG_CHAININFO),
        dataclasses.replace(base, flags=UNW_FLAG_EHANDLER),
        dataclasses.replace(base, handler_rva=5),
        dataclasses.replace(base, chained=RuntimeFunction(1, 2, 3)),
    ]
    for info in bad:
        with pytest.raises(ValueError):
            build_unwind_info(info)
    with pytest.raises(ValueError):
        build_pdata([RuntimeFunction(-1, 2, 3)])
    for bad_code in (
        UnwindCode(256, 0, 0, 1),
        UnwindCode(0, 16, 0, 1),
        UnwindCode(0, 0, 16, 1),
        UnwindCode(0, 0, 0, 1, 5),
        UnwindCode(0, 4, 0, 2),
        UnwindCode(0, 4, 0, 2, 0x10000),
        UnwindCode(0, 5, 0, 3, 1 << 32),
        UnwindCode(0, 5, 0, 4, 1),
    ):
        with pytest.raises(ValueError):
            bad_code.to_bytes()


def test_chained_build_round_trip():
    raw = unwind(code(9, 4, 5) + b"\x08\x00", flags=UNW_FLAG_CHAININFO, tail=struct.pack("<3I", 0x1000, 0x1010, 0x120))
    info = parse_unwind_info(raw, 0)
    assert build_unwind_info(info) == raw
    odd = unwind(code(3, 0, 7), flags=UNW_FLAG_CHAININFO, tail=b"\0\0" + struct.pack("<3I", 1, 2, 3))
    assert build_unwind_info(parse_unwind_info(odd, 0)) == odd
    assert build_pdata(parse_pdata(struct.pack("<6I", 1, 2, 3, 4, 5, 6))) == struct.pack("<6I", 1, 2, 3, 4, 5, 6)


# ------------------------------------------------------------ known answers


@pytest.mark.parametrize("rva,blob,listing", UNWIND_VECTORS, ids=[hex(v[0]) for v in UNWIND_VECTORS])
def test_hand_encoded_unwind_info_known_answers(rva, blob, listing):
    image = sparse_image([(rva, blob)])
    info = parse_unwind_info(image, rva)
    assert info.describe() == listing
    assert info.size == len(bytes.fromhex(blob))
    assert build_unwind_info(info) == bytes.fromhex(blob)


def test_hand_encoded_chain_resolves_to_its_parent():
    image = sparse_image([(rva, blob) for rva, blob, _ in UNWIND_VECTORS if rva in (CHAIN_PARENT, CHAIN_CHILD)])
    chain = resolve_chain(image, CHAIN_CHILD)
    assert [info.offset for info in chain] == [CHAIN_CHILD, CHAIN_PARENT]
    assert chain[0].chained == RuntimeFunction(0x2400, 0x2433, CHAIN_PARENT, CHAIN_CHILD + 12)


def test_msvc_kat_seh_unwind_and_scope_table():
    image = sparse_image(FH4_CHUNKS)
    entries = parse_pdata(image[0x26030:0x26048], 0x26030)
    seh = next(entry for entry in entries if entry.begin == FH4_KAT_SEH)
    info = parse_unwind_info(image, seh.unwind_rva)
    assert info.describe() == [
        "version 1, flags EHANDLER|UHANDLER, prolog 0x9, 1 code slot(s)",
        "0x09: ALLOC_SMALL size=0x38",
        "handler RVA 0x1fb0, data at 0x22024",
    ]
    records = parse_c_scope_table(image, info.handler_data)
    func = FH4_KAT_SEH
    assert records == [
        CScopeRecord(func + 17, func + 23, 0x184FE, 0),  # __finally funclet kat_seh$fin$0
        CScopeRecord(func + 17, func + 31, 0x18511, func + 31),  # filter funclet kat_seh$filt$1
        CScopeRecord(func + 45, func + 55, 1, func + 55),  # __except(EXCEPTION_EXECUTE_HANDLER)
    ]
