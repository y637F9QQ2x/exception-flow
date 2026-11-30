"""The single exception type raised by every parser in :mod:`exception_flow.core`."""

from __future__ import annotations

__all__ = ["ParseError"]


class ParseError(ValueError):
    """Malformed, truncated, out-of-bounds or oversized exception metadata.

    Parsers raise this (and only this) for bad input bytes; they never let
    ``IndexError``, ``struct.error``, ``RecursionError`` or ``MemoryError``
    escape.  ``offset`` is the position in the input buffer where the problem
    was detected, when known.
    """

    def __init__(self, message: str, offset: int | None = None) -> None:
        self.message = message
        self.offset = offset
        if offset is not None:
            message = f"{message} (at offset {offset:#x})"
        super().__init__(message)
