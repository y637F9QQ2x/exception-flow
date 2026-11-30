"""ByteReader and LEB128 codecs."""

from __future__ import annotations

import array
import struct

import pytest

from exception_flow.core.errors import ParseError
from exception_flow.core.reader import (
    ByteReader,
    decode_sleb128,
    decode_uleb128,
    encode_sleb128,
    encode_uleb128,
)

# DWARF 4/5 specification, section 7.6, figures "Examples of unsigned/signed LEB128 encodings".
DWARF_ULEB = [(2, "02"), (127, "7f"), (128, "8001"), (129, "8101"), (130, "8201"), (12857, "b964")]
DWARF_SLEB = [(2, "02"), (-2, "7e"), (127, "ff00"), (-127, "817f"), (128, "8001"), (-128, "807f"),
              (129, "8101"), (-129, "ff7e")]  # fmt: skip
# Wikipedia "LEB128" examples.
WIKI = [("uleb", 624485, "e58e26"), ("sleb", -123456, "c0bb78")]
SPEC_ROUND_TRIP = [0, 1, 127, 128, 16383, 16384, -1, -64, -65]


def test_parse_error_carries_offset():
    error = ParseError("bad", 0x10)
    assert error.offset == 0x10 and error.message == "bad"
    assert str(error) == "bad (at offset 0x10)"
    assert str(ParseError("plain")) == "plain" and ParseError("plain").offset is None
    assert isinstance(error, ValueError)


@pytest.mark.parametrize("value,expected", DWARF_ULEB)
def test_uleb128_dwarf_vectors(value, expected):
    assert encode_uleb128(value).hex() == expected
    assert decode_uleb128(bytes.fromhex(expected)) == (value, len(expected) // 2)


@pytest.mark.parametrize("value,expected", DWARF_SLEB)
def test_sleb128_dwarf_vectors(value, expected):
    assert encode_sleb128(value).hex() == expected
    assert decode_sleb128(bytes.fromhex(expected)) == (value, len(expected) // 2)


@pytest.mark.parametrize("kind,value,expected", WIKI)
def test_leb128_wikipedia_vectors(kind, value, expected):
    encode, decode = (encode_uleb128, decode_uleb128) if kind == "uleb" else (encode_sleb128, decode_sleb128)
    assert encode(value).hex() == expected
    assert decode(bytes.fromhex(expected))[0] == value


@pytest.mark.parametrize("value", SPEC_ROUND_TRIP)
def test_leb128_round_trip_spec_values(value):
    raw = encode_sleb128(value)
    assert decode_sleb128(raw) == (value, len(raw))
    assert ByteReader(raw).sleb128() == value
    if value >= 0:
        raw = encode_uleb128(value)
        assert decode_uleb128(raw) == (value, len(raw))
        assert ByteReader(raw).uleb128() == value


def test_leb128_encoding_lengths():
    assert [len(encode_uleb128(v)) for v in (0, 127, 128, 16383, 16384)] == [1, 1, 2, 2, 3]
    assert [len(encode_sleb128(v)) for v in (-1, -64, -65, 63, 64)] == [1, 1, 2, 1, 2]
    assert encode_sleb128(-1) == b"\x7f" and encode_sleb128(-64) == b"\x40" and encode_sleb128(-65) == b"\xbf\x7f"


def test_leb128_64_bit_limits():
    assert ByteReader(encode_uleb128(2**64 - 1)).uleb128() == 2**64 - 1
    assert len(encode_uleb128(2**64 - 1)) == 10
    assert ByteReader(encode_sleb128(2**63 - 1)).sleb128() == 2**63 - 1
    assert ByteReader(encode_sleb128(-(2**63))).sleb128() == -(2**63)
    with pytest.raises(ParseError, match="64 bits"):
        ByteReader(b"\xff" * 9 + b"\x02").uleb128()  # 2**64
    with pytest.raises(ParseError, match="64 bits"):
        ByteReader(b"\x80" * 9 + b"\x01").sleb128()  # 2**63
    with pytest.raises(ParseError, match="64 bits"):
        ByteReader(b"\xff" * 9 + b"\x7e").sleb128()  # below -2**63


def test_leb128_padding_and_length_limits():
    assert ByteReader(b"\x80\x80\x00").uleb128() == 0  # padded encodings are valid
    assert ByteReader(b"\xff\xff\x7f").sleb128() == -1
    with pytest.raises(ParseError, match="longer than 10"):
        ByteReader(b"\x80" * 10 + b"\x00").uleb128()
    with pytest.raises(ParseError, match="longer than 2"):
        ByteReader(b"\x80\x80\x00").uleb128(max_bytes=2)
    with pytest.raises(ParseError, match="longer than 1"):
        ByteReader(b"\x80\x00").sleb128(max_bytes=1)
    assert ByteReader(b"\x80\x80\x00").uleb128(max_bytes=3) == 0
    for bad in (0, 33, True, "3"):
        with pytest.raises((ValueError, TypeError)):
            ByteReader(b"\x00").uleb128(max_bytes=bad)


@pytest.mark.parametrize("raw", [b"", b"\x80", b"\xff\xff"])
def test_truncated_leb128_does_not_move(raw):
    for method in ("uleb128", "sleb128"):
        reader = ByteReader(raw)
        with pytest.raises(ParseError, match="truncated"):
            getattr(reader, method)()
        assert reader.tell() == 0


def test_leb128_encoder_rejects_bad_values():
    for bad in (-1, 2**64):
        with pytest.raises(ValueError):
            encode_uleb128(bad)
    for bad in (2**63, -(2**63) - 1):
        with pytest.raises(ValueError):
            encode_sleb128(bad)
    with pytest.raises(TypeError):
        encode_uleb128(1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        encode_sleb128(True)


def test_decode_helpers_honour_offset():
    data = b"\xaa" + encode_uleb128(300) + encode_sleb128(-300)
    assert decode_uleb128(data, 1) == (300, 2)
    assert decode_sleb128(data, 3) == (-300, 2)


def test_fixed_width_integers_both_endians():
    data = bytes(range(1, 17))
    reader = ByteReader(data)
    assert reader.u8() == 0x01
    assert reader.u16() == 0x0302 and reader.tell() == 3
    reader.seek(0)
    assert reader.u16be() == 0x0102 and reader.u16le() == 0x0403
    reader.seek(0)
    assert reader.u32() == 0x04030201 and reader.u32be() == 0x05060708
    reader.seek(0)
    assert reader.u32le() == 0x04030201
    reader.seek(0)
    assert reader.u64() == 0x0807060504030201 and reader.u64be() == 0x090A0B0C0D0E0F10
    reader.seek(0)
    assert reader.u64le() == 0x0807060504030201
    assert reader.u16(big_endian=True) == 0x090A and reader.u32(True) == 0x0B0C0D0E
    reader.seek(0)
    assert reader.u64(True) == 0x0102030405060708


def test_signed_integers():
    raw = struct.pack("<bhiq", -1, -2, -3, -4) + struct.pack(">hiq", -5, -6, -7)
    reader = ByteReader(raw)
    assert [reader.s8(), reader.s16(), reader.s32(), reader.s64()] == [-1, -2, -3, -4]
    assert [reader.s16(True), reader.s32(True), reader.s64(True)] == [-5, -6, -7]


def test_generic_integers():
    raw = struct.pack("<BHIQ", 1, 2, 3, 4) + struct.pack(">i", -9)
    reader = ByteReader(raw)
    assert [reader.uint(1), reader.uint(2), reader.uint(4), reader.uint(8)] == [1, 2, 3, 4]
    assert reader.sint(4, big_endian=True) == -9
    reader.seek(0)
    assert reader.sint(1) == 1
    for size in (0, 3, 16):
        with pytest.raises(ValueError):
            reader.uint(size)
        with pytest.raises(ValueError):
            reader.sint(size)


@pytest.mark.parametrize("method,size", [("u8", 1), ("u16", 2), ("u32", 4), ("u64", 8), ("s64", 8)])
def test_out_of_bounds_reads_raise_and_keep_position(method, size):
    reader = ByteReader(bytes(size + 1), 2)
    with pytest.raises(ParseError, match="truncated"):
        getattr(reader, method)()
    assert reader.tell() == 2


def test_construction_accepts_buffers():
    assert ByteReader(bytearray(b"\x01\x02")).u16() == 0x0201
    assert ByteReader(memoryview(b"\x00\x01\x02")[1:]).u16() == 0x0201
    assert ByteReader(array.array("H", [0x0102])).u16() == 0x0102  # cast to bytes
    assert ByteReader(memoryview(bytes(8)).cast("I")).remaining == 8
    for bad in ("text", 5, None, [1, 2]):
        with pytest.raises(TypeError):
            ByteReader(bad)  # type: ignore[arg-type]
    for strided in (memoryview(bytes(8))[::2], memoryview(array.array("H", [1, 2, 3, 4]))[::2]):
        with pytest.raises(TypeError, match="contiguous"):
            ByteReader(strided)
    import ctypes

    assert ByteReader((ctypes.c_int32 * 2)(7, 8)).u32() == 7  # any C-contiguous format is read as bytes
    assert ByteReader(memoryview(bytes(range(6))).cast("B", (2, 3))).remaining == 6  # 2-D views are flattened


def test_construction_validates_offset_and_end():
    data = bytes(10)
    assert ByteReader(data, 10).remaining == 0
    assert ByteReader(data, 2, 6).remaining == 4
    for offset, end in ((11, None), (-1, None), (5, 4), (0, 11), (0, -1)):
        with pytest.raises(ParseError):
            ByteReader(data, offset, end)
    for bad in (1.0, "1", True, None):
        with pytest.raises(TypeError):
            ByteReader(data, bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ByteReader(data, 0, "5")  # type: ignore[arg-type]


def test_navigation():
    reader = ByteReader(bytes(range(16)), 4, 12)
    assert reader.tell() == 4 and reader.start == 0 and reader.end == 12 and reader.remaining == 8
    reader.skip(3)
    assert reader.tell() == 7
    reader.seek(12)
    assert reader.remaining == 0
    with pytest.raises(ParseError):
        reader.seek(13)
    with pytest.raises(ParseError):
        reader.skip(1)
    with pytest.raises(ParseError, match="negative"):
        reader.skip(-1)
    with pytest.raises(TypeError):
        reader.skip(1.5)  # type: ignore[arg-type]
    reader.seek(0)
    assert reader.peek_u8() == 0 and reader.tell() == 0
    assert reader.peek_bytes(3) == b"\x00\x01\x02" and reader.tell() == 0
    assert reader.read_bytes(2) == b"\x00\x01" and reader.tell() == 2
    assert "ByteReader" in repr(reader)


def test_align():
    reader = ByteReader(bytes(32), 5)
    reader.align(4)
    assert reader.tell() == 8
    reader.align(4)
    assert reader.tell() == 8
    reader.align(8, base=0x1003)  # address 0x100B -> 0x1010
    assert reader.tell() == 13
    with pytest.raises(ValueError):
        reader.align(0)
    reader.seek(30)
    reader.align(16)  # padding may end exactly at the end of the data
    assert reader.tell() == 32
    short = ByteReader(bytes(30), 29)
    with pytest.raises(ParseError):
        short.align(16)
    assert short.tell() == 29


def test_peek_at_end():
    reader = ByteReader(b"\x01", 1)
    with pytest.raises(ParseError):
        reader.peek_u8()
    with pytest.raises(ParseError):
        reader.peek_bytes(1)


def test_slice_is_bounded_and_absolute():
    reader = ByteReader(bytes(range(10)), 2)
    sub = reader.slice(4)
    assert reader.tell() == 6
    assert sub.start == 2 and sub.end == 6 and sub.tell() == 2
    assert sub.read_bytes(4) == b"\x02\x03\x04\x05"
    with pytest.raises(ParseError):
        sub.u8()
    with pytest.raises(ParseError):
        sub.seek(1)
    sub.seek(3)
    assert sub.u8() == 3
    with pytest.raises(ParseError):
        reader.slice(5)
    assert reader.tell() == 6


def test_cstring():
    reader = ByteReader(b"abc\x00\x00xyz")
    assert reader.cstring() == b"abc" and reader.tell() == 4
    assert reader.cstring() == b"" and reader.tell() == 5
    with pytest.raises(ParseError, match="unterminated"):
        reader.cstring()
    assert reader.tell() == 5
    assert ByteReader(b"abcd\x00").cstring(4) == b"abcd"
    with pytest.raises(ParseError, match="longer than 3"):
        ByteReader(b"abcd\x00").cstring(3)
    with pytest.raises(ParseError, match="longer than 2"):
        ByteReader(b"abc").cstring(2)
    with pytest.raises(ParseError, match="unterminated"):
        ByteReader(b"ab").cstring(2)
    assert ByteReader(b"\x00").cstring(0) == b""
    with pytest.raises(ValueError):
        ByteReader(b"\x00").cstring(-1)
