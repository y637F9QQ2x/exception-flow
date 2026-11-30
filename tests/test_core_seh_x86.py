"""x86 SEH scope tables: _except_handler3 and _except_handler4 (with security-cookie XOR)."""

from __future__ import annotations

import struct

import pytest

from ef_vectors import IMAGE_BASE_X86, X86_CHUNKS, sparse_image
from exception_flow.core.errors import ParseError
from exception_flow.core.seh_x86 import (
    DEFAULT_SECURITY_COOKIE_X86,
    NO_GS_COOKIE,
    EH4Header,
    ScopeEntry,
    build_scopetable3,
    build_scopetable4,
    check_frame_cookies,
    decode_frame_cookie,
    decode_scopetable_pointer,
    encode_frame_cookie,
    encode_scopetable_pointer,
    parse_eh4_scopetable,
    parse_scopetable3,
    parse_scopetable4,
)

CODE = range(0x401000, 0x402000)


def eh3(*entries: tuple[int, int, int]) -> bytes:
    return b"".join(struct.pack("<iII", *entry) for entry in entries)


def eh4_header(gs: int = NO_GS_COOKIE, gs_xor: int = 0, eh: int = -0x2C, eh_xor: int = 0) -> bytes:
    return struct.pack("<iiii", gs, gs_xor, eh, eh_xor)


# --------------------------------------------------------------------- EH3


def test_eh3_reads_until_the_first_implausible_entry():
    raw = eh3((-1, 0x401010, 0x401020), (0, 0, 0x401030), (1, 0x401040, 0x401050), (7, 1, 2))
    entries = parse_scopetable3(raw, 0)
    assert entries == [
        ScopeEntry(-1, 0x401010, 0x401020),
        ScopeEntry(0, 0, 0x401030),
        ScopeEntry(1, 0x401040, 0x401050),
    ]
    assert [e.is_finally for e in entries] == [False, True, False]
    assert build_scopetable3(entries) == raw[:36]


@pytest.mark.parametrize(
    "bad,why",
    [((-2, 0x401010, 0x401020), "level -2"), ((0, 0x401010, 0x401020), "level 0 at index 0"),
     ((-1, 0x401010, 0), "null handler"), ((5, 0, 0x401000), "forward level")],
)  # fmt: skip
def test_eh3_rejects_implausible_first_entries(bad, why):
    assert parse_scopetable3(eh3(bad), 0) == [], why
    with pytest.raises(ParseError):
        parse_scopetable3(eh3(bad), 0, count=1)


def test_eh3_is_code_filter():
    raw = eh3((-1, 0x401010, 0x401020), (-1, 0x500000, 0x401020), (-1, 0, 0x600000))
    assert len(parse_scopetable3(raw, 0)) == 3
    assert len(parse_scopetable3(raw, 0, is_code=lambda a: a in CODE)) == 1
    with pytest.raises(ParseError, match="filter 0x500000 is not code"):
        parse_scopetable3(raw, 0, count=2, is_code=lambda a: a in CODE)
    with pytest.raises(ParseError, match="handler 0x600000 is not code"):
        parse_scopetable3(eh3((-1, 0, 0x600000)), 0, count=1, is_code=lambda a: a in CODE)


def test_eh3_count_and_limits():
    raw = eh3((-1, 0x401010, 0x401020), (0, 0, 0x401030))
    assert len(parse_scopetable3(raw, 0, count=2)) == 2
    assert parse_scopetable3(raw, 0, count=0) == []
    assert len(parse_scopetable3(raw + b"\x01\x02", 0)) == 2  # partial trailing entry ends the scan
    assert len(parse_scopetable3(raw, 0, max_entries=1)) == 1
    with pytest.raises(ParseError, match="truncated"):
        parse_scopetable3(raw, 0, count=3)
    with pytest.raises(ParseError, match="outside"):
        parse_scopetable3(raw, 0, count=5, max_entries=4)
    with pytest.raises(ParseError, match="outside"):
        parse_scopetable3(raw, 0, count=-1)
    for bad in (True, "2", 1.0):
        with pytest.raises(TypeError):
            parse_scopetable3(raw, 0, count=bad)  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        parse_scopetable3(raw, len(raw) + 1)


# --------------------------------------------------------------------- EH4


def test_eh4_header_and_entries():
    raw = eh4_header(gs=-0x1C, gs_xor=8, eh=-0x30, eh_xor=4) + eh3((-2, 0x401010, 0x401020), (0, 0, 0x401030), (9, 9, 9))
    table = parse_eh4_scopetable(raw, 0)
    assert table.offset == 0
    assert table.header == EH4Header(-0x1C, 8, -0x30, 4) and table.header.has_gs_cookie
    assert table.entries == [ScopeEntry(-2, 0x401010, 0x401020), ScopeEntry(0, 0, 0x401030)]
    assert parse_scopetable4(raw, 0) == table.entries
    assert build_scopetable4(table.header, table.entries) == raw[: 16 + 24]
    assert parse_scopetable4(eh4_header() + eh3((-1, 0x401010, 0x401020)), 0) == []  # -1 is EH3's outermost level


def test_eh4_without_gs_cookie():
    header = parse_eh4_scopetable(eh4_header(gs=NO_GS_COOKIE, gs_xor=0x7FFFFFFF), 0).header
    assert not header.has_gs_cookie  # the XOR offset of an absent GS cookie is not checked


@pytest.mark.parametrize("fields", [(-0x20, 0, 0x7FFFFFFF, 0), (-0x20, 0, -0x30, -0x2000000), (0x2000000, 0, -8, 0)])
def test_eh4_rejects_implausible_cookie_offsets(fields):
    with pytest.raises(ParseError, match="implausible"):
        parse_eh4_scopetable(eh4_header(*fields), 0)


def test_eh4_truncated_header():
    with pytest.raises(ParseError):
        parse_eh4_scopetable(eh4_header()[:15], 0)


def test_security_cookie_xor_decodes_the_registration_pointer():
    """EH4 registration records hold ``scopetable ^ __security_cookie``."""
    base = 0x41B000
    table = eh4_header() + eh3((-2, 0x401010, 0x401020))
    data = bytes(0x98) + table
    table_va = base + 0x98
    for cookie in (DEFAULT_SECURITY_COOKIE_X86, 0x12345678, 0xFFFFFFFF, 0):
        encoded = encode_scopetable_pointer(table_va, cookie)
        assert decode_scopetable_pointer(encoded, cookie) == table_va
        decoded = parse_eh4_scopetable(data, encoded, cookie, base=base)
        assert decoded.offset == 0x98 and decoded.entries == [ScopeEntry(-2, 0x401010, 0x401020)]
        assert parse_scopetable4(data, encoded, cookie, base=base) == decoded.entries
    assert encode_scopetable_pointer(0x0041B098, 0xBB40E64E) == 0xBB0156D6
    with pytest.raises(ParseError):  # the wrong cookie lands outside the data
        parse_eh4_scopetable(data, encode_scopetable_pointer(table_va, 0x1111), 0x2222, base=base)


def test_frame_cookie_xor_decoding():
    """Frame cookies are stored as ``__security_cookie ^ (ebp + xor_offset)`` at ``ebp + offset``."""
    cookie = 0xBB40E64E
    ebp = 0x0019FF40
    header = EH4Header(gs_cookie_offset=-0x1C, gs_cookie_xor_offset=0, eh_cookie_offset=-0x30, eh_cookie_xor_offset=8)
    frame_base = ebp - 0x40
    frame = bytearray(0x60)
    struct.pack_into("<I", frame, ebp - 0x1C - frame_base, encode_frame_cookie(cookie, ebp, 0))
    struct.pack_into("<I", frame, ebp - 0x30 - frame_base, encode_frame_cookie(cookie, ebp, 8))
    assert decode_frame_cookie(encode_frame_cookie(cookie, ebp, 8), ebp, 8) == cookie
    check = check_frame_cookies(header, frame, frame_base, ebp, cookie)
    assert (check.eh_cookie, check.eh_ok, check.gs_cookie, check.gs_ok) == (cookie, True, cookie, True)
    struct.pack_into("<I", frame, ebp - 0x1C - frame_base, 0xDEADBEEF)
    check = check_frame_cookies(header, frame, frame_base, ebp, cookie)
    assert check.eh_ok and not check.gs_ok and check.gs_cookie == 0xDEADBEEF ^ ebp
    no_gs = EH4Header(NO_GS_COOKIE, 0, -0x30, 8)
    check = check_frame_cookies(no_gs, frame, frame_base, ebp, cookie)
    assert check.gs_cookie is None and check.gs_ok is None and check.eh_ok
    assert not check_frame_cookies(no_gs, frame, frame_base, ebp, cookie ^ 1).eh_ok
    with pytest.raises(ParseError):
        check_frame_cookies(EH4Header(NO_GS_COOKIE, 0, 0x40, 0), frame, frame_base, ebp, cookie)


def test_eh4_count_mode_and_is_code():
    raw = eh4_header() + eh3((-2, 0x401010, 0x401020), (0, 0, 0x401030))
    assert len(parse_eh4_scopetable(raw, 0, count=2, is_code=lambda a: a in CODE).entries) == 2
    with pytest.raises(ParseError, match="truncated"):
        parse_eh4_scopetable(raw, 0, count=3)
    assert parse_eh4_scopetable(raw, 0, is_code=lambda a: False).entries == []


# --------------------------------------------------------- MSVC known answer


def test_msvc_eh4_scope_table_of_kat_seh():
    """``__sehtable$_kat_seh`` from the x86 listing: no GS cookie, EH cookie at ebp-2Ch."""
    image = sparse_image(X86_CHUNKS)
    table_va = int.from_bytes(image[0x11FD + 3 : 0x11FD + 7], "little")  # push offset __sehtable$_kat_seh
    assert table_va == 0x41B098
    is_code = lambda a: 0x401000 <= a < 0x415000  # noqa: E731
    table = parse_eh4_scopetable(image, table_va - IMAGE_BASE_X86, is_code=is_code)
    assert table.header == EH4Header(NO_GS_COOKIE, 0, -0x2C, 0)
    assert table.entries == [
        ScopeEntry(-2, 0x401234, 0x401242),  # outer __try/__except(kat_filter(...))
        ScopeEntry(0, 0, 0x40122A),  # inner __try/__finally, nested in level 0
        ScopeEntry(-2, 0x401261, 0x401265),  # second __try/__except(EXCEPTION_EXECUTE_HANDLER)
    ]
    assert parse_eh4_scopetable(image, table_va - IMAGE_BASE_X86, count=3).entries == table.entries
    cookie = 0x2B992DDF
    encoded = encode_scopetable_pointer(table_va, cookie)
    assert parse_scopetable4(image, encoded, cookie, base=IMAGE_BASE_X86, is_code=is_code) == table.entries
