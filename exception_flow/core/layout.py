"""Sparse output buffer used by the structure builders."""

from __future__ import annotations

__all__ = ["Layout"]


class Layout:
    """Collects byte strings at fixed positions and joins them, zero-filling gaps.

    Writing different bytes over an already written position raises
    ``ValueError``; writing identical bytes (a shared structure) is allowed.
    """

    __slots__ = ("_chunks",)

    def __init__(self) -> None:
        self._chunks: list[tuple[int, bytes]] = []

    def put(self, offset: int, payload: bytes) -> None:
        if isinstance(offset, bool) or not isinstance(offset, int):
            raise TypeError("offset must be an int")
        if offset < 0:
            raise ValueError(f"cannot place a structure at negative offset {offset:#x}")
        payload = bytes(payload)
        end = offset + len(payload)
        for start, existing in self._chunks:
            lo = max(start, offset)
            hi = min(start + len(existing), end)
            if lo < hi and existing[lo - start : hi - start] != payload[lo - offset : hi - offset]:
                raise ValueError(f"structures overlap at offset {lo:#x}")
        self._chunks.append((offset, payload))

    def to_bytes(self) -> bytes:
        size = max((start + len(payload) for start, payload in self._chunks), default=0)
        out = bytearray(size)
        for start, payload in self._chunks:
            out[start : start + len(payload)] = payload
        return bytes(out)
