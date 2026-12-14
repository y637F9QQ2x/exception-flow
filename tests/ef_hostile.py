"""Hostile inputs: small encodings that make a naive implementation do a huge amount of work."""

from __future__ import annotations

import struct

_BASE36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_PLAIN_CIE_HEADER = struct.pack("<I", 0) + bytes((1, 0, 1, 0x78, 16))  # id 0, version 1, no augmentation, 1, -8, r16
COMPACT_ENCODING = 0x04000000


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


# ----------------------------------------------------------------- .eh_frame


def overlapping_cie_eh_frame(size: int) -> bytes:
    """A CIE, then 37-byte FDEs whose CIE pointers name a fake CIE in the tail of the FDE before them.

    Each fake CIE (the 13 CFA bytes of the previous FDE) claims the rest of the
    section, so a parser that copied every CIE body it reached would copy about
    ``size ** 2 / 74`` bytes.  The CIE has no augmentation: FDE pointers are
    8-byte absolute values.
    """
    out = bytearray(struct.pack("<I", len(_PLAIN_CIE_HEADER)) + _PLAIN_CIE_HEADER)
    while len(out) + 37 <= size:
        position = len(out)
        fake = position + 24  # where this FDE's CFA bytes (the fake CIE) start
        body = struct.pack("<IQQ", 17, 0x1000 + position, 0x10)  # the CIE pointer 17 reaches back 13 bytes
        body += struct.pack("<II", size - fake - 4, 0) + bytes((1, 0, 0, 0, 0))
        out += struct.pack("<I", len(body)) + body
    return bytes(out) + bytes(size - len(out))


def embedding_cie_eh_frame(count: int, *, greedy: bool = False) -> tuple[bytes, list[int]]:
    """One CIE whose body claims the whole section, with ``count`` FDE records inside its CFA bytes.

    Returns the section and the FDE offsets (what an ``.eh_frame_hdr`` would
    list; the linear scan sees only the CIE).  With ``greedy`` every FDE's
    length also claims the rest of the section.
    """
    size = 4 + len(_PLAIN_CIE_HEADER) + 24 * count
    out = bytearray(struct.pack("<I", size - 4) + _PLAIN_CIE_HEADER)
    offsets = []
    for index in range(count):
        position = len(out)
        offsets.append(position)
        length = size - position - 4 if greedy else 20
        out += struct.pack("<IIQQ", length, position + 4, 0x1000 + 0x10 * index, 0x10)
    return bytes(out), offsets


# ------------------------------------------------------------ MSVC FuncInfo


def aliased_fh3(
    blocks: int,
    catches: int,
    *,
    x64: bool,
    name: bytes = b"A" * 0x1000,
    adjectives: int = 0,
    step: int = 0,
    ip_rows: int = 0,
) -> tuple[bytearray, int]:
    """A FuncInfo (FH3) whose ``blocks`` try blocks all use one array of ``catches`` handlers naming one TypeDescriptor.

    With ``step`` handler ``k`` names the descriptor ``k * step`` bytes further
    on, inside the same name, so every name is distinct and they overlap.
    ``ip_rows`` IP-to-state entries alternate between states 0 and -1 every 2
    bytes from RVA 0x1000.  Returns the image and its base (RVAs on x64, VAs on x86).
    """
    base = 0 if x64 else 0x400000
    unwind, tries = 0x40, 0x48
    ip_map = tries + 20 * blocks
    handlers = ip_map + 8 * ip_rows
    entry = 20 if x64 else 16
    descriptor = handlers + entry * catches
    image = bytearray(descriptor + (16 if x64 else 8) + len(name) + 1 + step * catches)
    fields = [0x19930522, 1, base + unwind, blocks, base + tries, ip_rows, base + ip_map if ip_rows else 0]
    fields += ([0] if x64 else []) + [0, 0]
    struct.pack_into(f"<{len(fields)}I", image, 0, *fields)
    struct.pack_into("<iI", image, unwind, -1, 0)
    for index in range(blocks):
        struct.pack_into("<iiiiI", image, tries + 20 * index, 0, 0, 0, catches, base + handlers)
    for index in range(ip_rows):
        struct.pack_into("<Ii", image, ip_map + 8 * index, 0x1000 + 2 * index, -1 if index % 2 else 0)
    for index in range(catches):
        values = (adjectives, base + descriptor + step * index, 0, base + 0x1000 + index) + ((0,) if x64 else ())
        struct.pack_into("<IIiI" + ("i" if x64 else ""), image, handlers + entry * index, *values)
    start = descriptor + (16 if x64 else 8)
    image[start : start + len(name)] = name
    return image, base


def aliased_fh4(blocks: int, catches: int, name: bytes = b"A" * 0x1000) -> bytes:
    """The FuncInfo4 form of :func:`aliased_fh3`: try blocks sharing one handler map of HT4_DISP_TYPE handlers."""
    from exception_flow.core.cxx_eh import FI4_TRY_BLOCK_MAP, FI4_UNWIND_MAP, HT4_DISP_TYPE, encode_fh4_uint

    unwind = 13
    tries = unwind + 2
    handlers = tries + len(encode_fh4_uint(blocks)) + 7 * blocks
    descriptor = handlers + len(encode_fh4_uint(catches)) + 9 * catches
    out = bytearray(struct.pack("<Biii", FI4_UNWIND_MAP | FI4_TRY_BLOCK_MAP, unwind, tries, 0))
    out += encode_fh4_uint(1) + encode_fh4_uint(1 << 2)  # one state, no action, linked before the map (state -1)
    out += encode_fh4_uint(blocks) + (encode_fh4_uint(0) * 3 + struct.pack("<i", handlers)) * blocks
    out += encode_fh4_uint(catches)
    out += b"".join(struct.pack("<Bii", HT4_DISP_TYPE, descriptor, 0x1000 + index) for index in range(catches))
    assert len(out) == descriptor
    return bytes(out + bytes(16) + name + bytes(1))


# ------------------------------------------------------------ __unwind_info


def shared_page_unwind_info(
    rows: int, words: int, *, encodings: int = 0, lsdas: int = 0, function: int = 0x1000, end: int = 0x2000
) -> bytes:
    """``rows`` first-level index entries for ``function``, all pointing at one COMPRESSED page.

    The page holds ``words`` zero words (each: ``function`` with common
    encoding 0), then ``encodings`` page-local encodings, and the section
    ``lsdas`` LSDA index rows for ``function``, each naming its own LSDA
    (``0x3000 + 0x40 * k``).
    """
    index_offset = 32
    lsda_start = index_offset + 12 * (rows + 1)
    page = lsda_start + 8 * lsdas
    out = bytearray(struct.pack("<7I", 1, 28, 1, index_offset, 0, index_offset, rows + 1))
    out += struct.pack("<I", COMPACT_ENCODING)
    out += struct.pack("<III", function, page, lsda_start) * rows
    out += struct.pack("<III", end, 0, lsda_start + 8 * lsdas)
    out += b"".join(struct.pack("<II", function, 0x3000 + 0x40 * k) for k in range(lsdas))
    local = 12 + 4 * words if encodings else 12
    out += struct.pack("<IHHHH", 3, 12, words, local, encodings) + bytes(4 * words)
    out += struct.pack("<I", COMPACT_ENCODING) * encodings
    return bytes(out)


def shared_array_unwind_info(pages: int, *, entries: bool, words: int = 0xFFFF) -> bytes:
    """``pages`` distinct COMPRESSED page headers that all use one array of ``words`` zero words.

    With ``entries`` the array is every page's entry array, otherwise every
    page's local encodings; each header is 12 bytes, so the array (262 KB by
    default) is reached from every one of them.
    """
    index_offset = 32
    headers = index_offset + 12 * (pages + 1)
    array = headers + 12 * pages
    out = bytearray(struct.pack("<7I", 1, 28, 1, index_offset, 0, index_offset, pages + 1))
    out += struct.pack("<I", COMPACT_ENCODING)
    for index in range(pages):
        out += struct.pack("<III", 0x1000, headers + 12 * index, headers)
    out += struct.pack("<III", 0x2000, 0, headers)
    for index in range(pages):
        reach = array - (headers + 12 * index)
        if entries:
            out += struct.pack("<IHHHH", 3, reach, words, 12, 0)
        else:
            out += struct.pack("<IHHHH", 3, 12, 0, reach, words)
    return bytes(out) + bytes(4 * words)
