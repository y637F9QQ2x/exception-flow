"""Hostile inputs: small encodings that make a naive implementation do a huge amount of work."""

from __future__ import annotations

_BASE36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def msvc_bomb(levels: int, repeats: int = 20) -> str:
    """An MSVC RTTI name whose every template level repeats the level below it ``repeats`` more times.

    Each level is ``V?$A<n>@<inner>`` followed by ``repeats`` argument back-references
    (``0``) to its first argument, so the decoded text grows by ``repeats + 1`` per level.
    """
    inner = "_N"
    for level in range(levels):
        inner = f"V?$A{level}@{inner}" + "0" * repeats + "@@"
    return ".?A" + inner


def itanium_seq_id(index: int) -> str:
    """The Itanium ``<substitution>`` that refers to entry ``index`` of the substitution table."""
    if index == 0:
        return "S_"
    value, digits = index - 1, ""
    while True:
        value, digit = divmod(value, 36)
        digits = _BASE36[digit] + digits
        if not value:
            return f"S{digits}_"


def itanium_bomb(levels: int, repeats: int = 10) -> str:
    """``A<levels><A<levels-1><... X<int> ...>, ...>``: each level repeats the one below it by substitution.

    The parser remembers the level names outermost first (entries ``0`` to
    ``levels - 1``), then ``X`` and ``X<int>``; the instance of level ``k`` is
    remembered after its arguments, so level ``k`` refers to entry ``levels + k``.
    """
    text = "1XIiE"
    for level in range(1, levels + 1):
        name = f"A{level}"
        text = f"{len(name)}{name}I{text}" + itanium_seq_id(levels + level) * repeats + "E"
    return text
