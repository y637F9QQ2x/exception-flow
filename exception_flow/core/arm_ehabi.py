"""32-bit ARM exception tables (``.ARM.exidx`` and ``.ARM.extab``), per the ARM EHABI.

* An ``.ARM.exidx`` entry is two words: a ``prel31`` offset to the function
  start, then ``EXIDX_CANTUNWIND`` (1), an inline compact-model entry (bit 31
  set, personality index in bits 24-27) or a ``prel31`` offset to an
  ``.ARM.extab`` entry.
* An ``.ARM.extab`` entry in the *generic* model starts with a ``prel31``
  offset to the personality routine (``__gxx_personality_v0`` for GCC and
  Clang).  The unwind opcodes follow in the pr1 layout (the top byte of the
  first opcode word counts the extra words), and the GCC LSDA comes right
  after them.  In the *compact* model (bit 31 set) the personality index and,
  for ``__aeabi_unwind_cpp_pr1``/``pr2``, the count of extra opcode words are
  in the first word; ARM-defined descriptors (not a GCC LSDA) follow.

Addresses are absolute: ``data_addr`` is the address of ``data[0]``.  Bit 0 of
a function address marks Thumb code and is cleared in :attr:`ExidxEntry.function`.
"""

from __future__ import annotations

from dataclasses import dataclass

from .errors import ParseError
from .reader import ByteReader, BytesLike

__all__ = [
    "EXIDX_CANTUNWIND",
    "ExidxEntry",
    "ExtabEntry",
    "MAX_EXIDX_ENTRIES",
    "build_exidx_entry",
    "parse_exidx",
    "parse_extab_entry",
    "prel31",
]

EXIDX_CANTUNWIND = 0x1
MAX_EXIDX_ENTRIES = 2_000_000
_MASK32 = 0xFFFFFFFF


def prel31(word: int, field_addr: int) -> int:
    """Decode a ``prel31`` place-relative offset stored at ``field_addr``."""
    offset = word & 0x7FFFFFFF
    if offset & 0x40000000:
        offset -= 0x80000000
    return (field_addr + offset) & _MASK32


@dataclass(frozen=True)
class ExidxEntry:
    """One index entry; ``kind`` is ``cantunwind``, ``inline`` or ``table``."""

    function: int
    thumb: bool
    kind: str
    entry_addr: int
    personality_index: int | None = None
    extab_addr: int | None = None
    function_end: int | None = None


@dataclass(frozen=True)
class ExtabEntry:
    """An ``.ARM.extab`` entry: ``model`` is ``generic`` or ``compact``.

    ``lsda_addr`` is where the language-specific data starts (after the
    unwind opcodes); for the generic model it is a GCC LSDA.
    """

    address: int
    model: str
    opcode_words: int
    lsda_addr: int
    personality: int | None = None
    personality_index: int | None = None


def parse_exidx(
    data: BytesLike, data_addr: int, *, big_endian: bool = False, max_entries: int = MAX_EXIDX_ENTRIES
) -> list[ExidxEntry]:
    """Parse an ``.ARM.exidx`` table (sorted by function); ends are the next entry's start."""
    reader = ByteReader(data)
    count = reader.remaining // 8
    if count > max_entries:
        raise ParseError(f".ARM.exidx holds {count} entries, more than the limit of {max_entries}")
    raw: list[ExidxEntry] = []
    for _ in range(count):
        position = reader.tell()
        first, second = reader.u32(big_endian), reader.u32(big_endian)
        if first & 0x80000000:
            raise ParseError("an .ARM.exidx function offset has bit 31 set", position)
        target = prel31(first, data_addr + position)
        function, thumb = target & ~1, bool(target & 1)
        if second == EXIDX_CANTUNWIND:
            raw.append(ExidxEntry(function, thumb, "cantunwind", data_addr + position))
        elif second & 0x80000000:
            index = (second >> 24) & 0x0F
            if (second >> 28) & 0x7:
                raise ParseError(f"inline .ARM.exidx entry {second:#010x} is not a compact model entry", position + 4)
            raw.append(ExidxEntry(function, thumb, "inline", data_addr + position, personality_index=index))
        else:
            raw.append(
                ExidxEntry(function, thumb, "table", data_addr + position, extab_addr=prel31(second, data_addr + position + 4))
            )
    raw.sort(key=lambda entry: entry.function)
    entries = []
    for position, entry in enumerate(raw):
        following = raw[position + 1].function if position + 1 < len(raw) else None
        end = following if following is not None and following > entry.function else None
        entries.append(
            ExidxEntry(entry.function, entry.thumb, entry.kind, entry.entry_addr, entry.personality_index,
                       entry.extab_addr, end)  # fmt: skip
        )
    return entries


def parse_extab_entry(data: BytesLike, offset: int, data_addr: int, *, big_endian: bool = False) -> ExtabEntry:
    """Decode the ``.ARM.extab`` entry at ``offset`` and locate the data after its opcodes."""
    reader = ByteReader(data, offset)
    first = reader.u32(big_endian)
    address = data_addr + offset
    if first & 0x80000000:
        if (first >> 28) & 0x7:
            raise ParseError(f"extab word {first:#010x} is not a compact model entry", offset)
        index = (first >> 24) & 0x0F
        if index == 0:
            extra = 0
        elif index in (1, 2):
            extra = (first >> 16) & 0xFF
        else:
            raise ParseError(f"unknown compact model personality index {index}", offset)
        reader.skip(4 * extra)
        return ExtabEntry(address, "compact", 1 + extra, data_addr + reader.tell(), personality_index=index)
    personality = prel31(first, address)
    opcodes = reader.u32(big_endian)
    extra = opcodes >> 24
    reader.skip(4 * extra)
    return ExtabEntry(address, "generic", 1 + extra, data_addr + reader.tell(), personality=personality)


def build_exidx_entry(function: int, entry_addr: int, second: int | None = None, extab: int | None = None) -> bytes:
    """Encode one index entry (``second`` raw, or a ``prel31`` to ``extab``), little-endian."""
    word = (function - entry_addr) & 0x7FFFFFFF
    if extab is not None:
        second = (extab - (entry_addr + 4)) & 0x7FFFFFFF
    if second is None:
        second = EXIDX_CANTUNWIND
    return word.to_bytes(4, "little") + second.to_bytes(4, "little")
