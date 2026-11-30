"""The sparse buffer used by the builders."""

from __future__ import annotations

import pytest

from exception_flow.core.layout import Layout


def test_layout_places_and_zero_fills():
    layout = Layout()
    assert layout.to_bytes() == b""
    layout.put(4, b"\x01\x02")
    layout.put(0, b"\xaa")
    assert layout.to_bytes() == b"\xaa\x00\x00\x00\x01\x02"


def test_identical_overlaps_are_allowed_and_conflicts_are_not():
    layout = Layout()
    layout.put(0, b"abcd")
    layout.put(2, b"cd")  # shared structure
    layout.put(4, b"")  # empty writes never conflict
    with pytest.raises(ValueError, match="overlap at offset 0x3"):
        layout.put(3, b"X")
    assert layout.to_bytes() == b"abcd"


def test_layout_rejects_bad_offsets():
    layout = Layout()
    with pytest.raises(ValueError, match="negative"):
        layout.put(-1, b"x")
    for bad in (True, "1", 1.0):
        with pytest.raises(TypeError):
            layout.put(bad, b"x")  # type: ignore[arg-type]
