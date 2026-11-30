"""Bounds-checked binary reader over a ``memoryview``, plus LEB128 encoders.

Every read checks the remaining length *before* consuming anything, so a
failed read raises :class:`ParseError` and leaves the position unchanged.
"""

from __future__ import annotations

import struct
import types
from typing import Union

from .errors import ParseError

__all__ = [
    "BytesLike",
    "ByteReader",
    "DEFAULT_CSTRING_MAX",
    "MAX_LEB128_BYTES",
    "decode_sleb128",
    "decode_uleb128",
    "encode_sleb128",
    "encode_uleb128",
]

BytesLike = Union[bytes, bytearray, memoryview]

MAX_LEB128_BYTES = 10
"""A 64-bit value never needs more than ten LEB128 bytes."""

DEFAULT_CSTRING_MAX = 4096
"""Default limit on the length of a NUL-terminated string (terminator excluded)."""

_U64_LIMIT = 1 << 64
_S64_MIN = -(1 << 63)
_S64_MAX = (1 << 63) - 1

_STRUCTS = types.MappingProxyType(
    {
        (size, signed, big): struct.Struct((">" if big else "<") + (code.lower() if signed else code))
        for size, code in ((1, "B"), (2, "H"), (4, "I"), (8, "Q"))
        for signed in (False, True)
        for big in (False, True)
    }
)


def _index(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{what} must be an int, not {type(value).__name__}")
    return value


def _as_view(data: object) -> memoryview:
    try:
        view = memoryview(data)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(f"expected a bytes-like object, not {type(data).__name__}") from None
    if not view.c_contiguous:
        raise TypeError("the buffer must be C-contiguous")
    if view.ndim != 1 or view.format != "B":
        view = view.cast("B")  # always allowed for C-contiguous buffers
    return view


class ByteReader:
    """Sequential reader with absolute positions.

    ``ByteReader(data, offset=0, end=None)`` reads ``data[offset:end]``.
    :meth:`tell` and :meth:`seek` use absolute positions in ``data``;
    :meth:`slice` returns a sub-reader confined to the next ``n`` bytes.
    """

    __slots__ = ("_view", "_pos", "_lo", "_hi")

    def __init__(self, data: BytesLike, offset: int = 0, end: int | None = None) -> None:
        view = _as_view(data)
        size = len(view)
        hi = size if end is None else _index(end, "end")
        if not 0 <= hi <= size:
            raise ParseError(f"end {hi:#x} is outside the {size:#x}-byte buffer")
        pos = _index(offset, "offset")
        if not 0 <= pos <= hi:
            raise ParseError(f"offset {pos:#x} is outside the {hi:#x}-byte buffer")
        self._view = view
        self._pos = pos
        self._lo = 0
        self._hi = hi

    @classmethod
    def _bounded(cls, view: memoryview, lo: int, hi: int) -> ByteReader:
        reader = cls.__new__(cls)
        reader._view = view
        reader._pos = lo
        reader._lo = lo
        reader._hi = hi
        return reader

    def __repr__(self) -> str:
        return f"<ByteReader pos={self._pos:#x} range={self._lo:#x}-{self._hi:#x}>"

    # ------------------------------------------------------------- position

    @property
    def start(self) -> int:
        """Lowest position this reader may seek to."""
        return self._lo

    @property
    def end(self) -> int:
        """Position just past the last readable byte."""
        return self._hi

    @property
    def remaining(self) -> int:
        """Bytes left between the current position and :attr:`end`."""
        return self._hi - self._pos

    def tell(self) -> int:
        """Current absolute position in the underlying buffer."""
        return self._pos

    def seek(self, offset: int) -> None:
        pos = _index(offset, "offset")
        if not self._lo <= pos <= self._hi:
            raise ParseError(f"seek to {pos:#x} is outside {self._lo:#x}-{self._hi:#x}")
        self._pos = pos

    def _need(self, count: int) -> None:
        count = _index(count, "count")
        if count < 0:
            raise ParseError(f"negative length {count}", self._pos)
        if count > self._hi - self._pos:
            raise ParseError(f"truncated data: need {count} bytes, {self._hi - self._pos} left", self._pos)

    def skip(self, count: int) -> None:
        self._need(count)
        self._pos += count

    def align(self, alignment: int, base: int = 0) -> None:
        """Skip forward until ``base + position`` is a multiple of ``alignment``."""
        alignment = _index(alignment, "alignment")
        if alignment <= 0:
            raise ValueError("alignment must be positive")
        self.skip((-(_index(base, "base") + self._pos)) % alignment)

    # ---------------------------------------------------------------- bytes

    def read_bytes(self, count: int) -> bytes:
        self._need(count)
        start = self._pos
        self._pos += count
        return self._view[start : self._pos].tobytes()

    def peek_bytes(self, count: int) -> bytes:
        self._need(count)
        return self._view[self._pos : self._pos + count].tobytes()

    def slice(self, count: int) -> ByteReader:
        """Return a reader limited to the next ``count`` bytes and skip past them."""
        self._need(count)
        sub = ByteReader._bounded(self._view, self._pos, self._pos + count)
        self._pos += count
        return sub

    def cstring(self, max_len: int = DEFAULT_CSTRING_MAX) -> bytes:
        """Read a NUL-terminated string of at most ``max_len`` bytes (NUL consumed, not returned)."""
        max_len = _index(max_len, "max_len")
        if max_len < 0:
            raise ValueError("max_len must not be negative")
        limit = min(self._hi, self._pos + max_len + 1)
        window = self._view[self._pos : limit].tobytes()
        nul = window.find(b"\x00")
        if nul < 0:
            if limit == self._hi and len(window) <= max_len:
                raise ParseError("unterminated string", self._pos)
            raise ParseError(f"string longer than {max_len} bytes", self._pos)
        self._pos += nul + 1
        return window[:nul]

    # ------------------------------------------------------------- integers

    def _unpack(self, size: int, signed: bool, big_endian: bool) -> int:
        if size > self._hi - self._pos:
            raise ParseError(f"truncated data: need {size} bytes, {self._hi - self._pos} left", self._pos)
        value = _STRUCTS[(size, signed, bool(big_endian))].unpack_from(self._view, self._pos)[0]
        self._pos += size
        return int(value)

    def peek_u8(self) -> int:
        if self._pos >= self._hi:
            raise ParseError("truncated data: need 1 byte, 0 left", self._pos)
        return int(self._view[self._pos])

    def u8(self) -> int:
        return self._unpack(1, False, False)

    def s8(self) -> int:
        return self._unpack(1, True, False)

    def u16(self, big_endian: bool = False) -> int:
        return self._unpack(2, False, big_endian)

    def s16(self, big_endian: bool = False) -> int:
        return self._unpack(2, True, big_endian)

    def u32(self, big_endian: bool = False) -> int:
        return self._unpack(4, False, big_endian)

    def s32(self, big_endian: bool = False) -> int:
        return self._unpack(4, True, big_endian)

    def u64(self, big_endian: bool = False) -> int:
        return self._unpack(8, False, big_endian)

    def s64(self, big_endian: bool = False) -> int:
        return self._unpack(8, True, big_endian)

    def u16le(self) -> int:
        return self._unpack(2, False, False)

    def u16be(self) -> int:
        return self._unpack(2, False, True)

    def u32le(self) -> int:
        return self._unpack(4, False, False)

    def u32be(self) -> int:
        return self._unpack(4, False, True)

    def u64le(self) -> int:
        return self._unpack(8, False, False)

    def u64be(self) -> int:
        return self._unpack(8, False, True)

    def uint(self, size: int, big_endian: bool = False) -> int:
        """Unsigned integer of ``size`` (1, 2, 4 or 8) bytes."""
        if size not in (1, 2, 4, 8):
            raise ValueError(f"unsupported integer size {size!r}")
        return self._unpack(size, False, big_endian)

    def sint(self, size: int, big_endian: bool = False) -> int:
        """Signed integer of ``size`` (1, 2, 4 or 8) bytes."""
        if size not in (1, 2, 4, 8):
            raise ValueError(f"unsupported integer size {size!r}")
        return self._unpack(size, True, big_endian)

    # --------------------------------------------------------------- LEB128

    def uleb128(self, max_bytes: int = MAX_LEB128_BYTES) -> int:
        """Unsigned LEB128 of at most ``max_bytes`` bytes whose value fits in 64 bits."""
        max_bytes = _check_leb_limit(max_bytes)
        start = self._pos
        view = self._view
        result = 0
        shift = 0
        pos = start
        for _ in range(max_bytes):
            if pos >= self._hi:
                raise ParseError("truncated ULEB128", start)
            byte = view[pos]
            pos += 1
            result |= (byte & 0x7F) << shift
            shift += 7
            if not byte & 0x80:
                if result >= _U64_LIMIT:
                    raise ParseError("ULEB128 value does not fit in 64 bits", start)
                self._pos = pos
                return result
        raise ParseError(f"ULEB128 longer than {max_bytes} bytes", start)

    def sleb128(self, max_bytes: int = MAX_LEB128_BYTES) -> int:
        """Signed LEB128 of at most ``max_bytes`` bytes whose value fits in 64 bits."""
        max_bytes = _check_leb_limit(max_bytes)
        start = self._pos
        view = self._view
        result = 0
        shift = 0
        pos = start
        for _ in range(max_bytes):
            if pos >= self._hi:
                raise ParseError("truncated SLEB128", start)
            byte = view[pos]
            pos += 1
            result |= (byte & 0x7F) << shift
            shift += 7
            if not byte & 0x80:
                if byte & 0x40:
                    result -= 1 << shift
                if not _S64_MIN <= result <= _S64_MAX:
                    raise ParseError("SLEB128 value does not fit in 64 bits", start)
                self._pos = pos
                return result
        raise ParseError(f"SLEB128 longer than {max_bytes} bytes", start)


def _check_leb_limit(max_bytes: object) -> int:
    limit = _index(max_bytes, "max_bytes")
    if not 1 <= limit <= 32:
        raise ValueError("max_bytes must be between 1 and 32")
    return limit


def encode_uleb128(value: int) -> bytes:
    """Minimal unsigned LEB128 encoding of a value in ``[0, 2**64)``."""
    value = _index(value, "value")
    if not 0 <= value < _U64_LIMIT:
        raise ValueError("ULEB128 values must be in [0, 2**64)")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def encode_sleb128(value: int) -> bytes:
    """Minimal signed LEB128 encoding of a value in ``[-2**63, 2**63)``."""
    value = _index(value, "value")
    if not _S64_MIN <= value <= _S64_MAX:
        raise ValueError("SLEB128 values must be in [-2**63, 2**63)")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        done = (value == 0 and not byte & 0x40) or (value == -1 and byte & 0x40)
        if done:
            out.append(byte)
            return bytes(out)
        out.append(byte | 0x80)


def decode_uleb128(data: BytesLike, offset: int = 0, max_bytes: int = MAX_LEB128_BYTES) -> tuple[int, int]:
    """Return ``(value, length)`` of the ULEB128 at ``offset``."""
    reader = ByteReader(data, offset)
    value = reader.uleb128(max_bytes)
    return value, reader.tell() - offset


def decode_sleb128(data: BytesLike, offset: int = 0, max_bytes: int = MAX_LEB128_BYTES) -> tuple[int, int]:
    """Return ``(value, length)`` of the SLEB128 at ``offset``."""
    reader = ByteReader(data, offset)
    value = reader.sleb128(max_bytes)
    return value, reader.tell() - offset
