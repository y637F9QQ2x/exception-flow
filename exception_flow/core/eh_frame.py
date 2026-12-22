"""DWARF-based exception metadata: ``.eh_frame`` CIE/FDE records and GCC LSDAs.

The record layout follows the Linux Standard Base "Exception Frames" chapter
(4-byte CIE ids/pointers, ``z`` augmentation data, ``DW_EH_PE_*`` pointer
encodings); the LSDA is the table that the Itanium C++ ABI personality
routine ``__gxx_personality_v0`` reads (call-site table, action table, type
table and exception specifications), as GCC and Clang emit it.

Pointer decoding: a stored zero stays zero (an absent pointer is never
relocated, which compiler-generated tables rely on), ``pcrel`` is relative to
the address of the encoded field, and ``textrel``/``datarel``/``funcrel`` use
the bases supplied in an :class:`EncodingContext`.  ``DW_EH_PE_indirect`` values are returned as the
address of the pointer slot; only personality pointers and type-table entries
may use it.
"""

from __future__ import annotations

import dataclasses
import functools
import struct
import types
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence, Union

from .errors import ParseError
from .layout import Layout
from .reader import ByteReader, BytesLike, encode_sleb128, encode_uleb128

__all__ = [
    "ActionRecord",
    "CIE",
    "CallSite",
    "DW_EH_PE_absptr",
    "DW_EH_PE_aligned",
    "DW_EH_PE_datarel",
    "DW_EH_PE_funcrel",
    "DW_EH_PE_indirect",
    "DW_EH_PE_omit",
    "DW_EH_PE_pcrel",
    "DW_EH_PE_sdata2",
    "DW_EH_PE_sdata4",
    "DW_EH_PE_sdata8",
    "DW_EH_PE_signed",
    "DW_EH_PE_sleb128",
    "DW_EH_PE_textrel",
    "DW_EH_PE_udata2",
    "DW_EH_PE_udata4",
    "DW_EH_PE_udata8",
    "DW_EH_PE_uleb128",
    "EhFrame",
    "EhFrameHdr",
    "EncodingContext",
    "FDE",
    "LSDA",
    "RecordError",
    "build_eh_frame",
    "build_eh_frame_hdr",
    "build_lsda",
    "describe_encoding",
    "encode_pointer",
    "encoded_size",
    "parse_cie",
    "parse_eh_frame",
    "parse_eh_frame_hdr",
    "parse_eh_frame_section",
    "parse_fde",
    "parse_fdes",
    "parse_lsda",
    "read_encoded",
]

DW_EH_PE_absptr = 0x00
DW_EH_PE_uleb128 = 0x01
DW_EH_PE_udata2 = 0x02
DW_EH_PE_udata4 = 0x03
DW_EH_PE_udata8 = 0x04
DW_EH_PE_signed = 0x08
DW_EH_PE_sleb128 = 0x09
DW_EH_PE_sdata2 = 0x0A
DW_EH_PE_sdata4 = 0x0B
DW_EH_PE_sdata8 = 0x0C
DW_EH_PE_pcrel = 0x10
DW_EH_PE_textrel = 0x20
DW_EH_PE_datarel = 0x30
DW_EH_PE_funcrel = 0x40
DW_EH_PE_aligned = 0x50
DW_EH_PE_indirect = 0x80
DW_EH_PE_omit = 0xFF

_FORMAT_NAMES = types.MappingProxyType({
    DW_EH_PE_absptr: "absptr",
    DW_EH_PE_uleb128: "uleb128",
    DW_EH_PE_udata2: "udata2",
    DW_EH_PE_udata4: "udata4",
    DW_EH_PE_udata8: "udata8",
    DW_EH_PE_signed: "signed",
    DW_EH_PE_sleb128: "sleb128",
    DW_EH_PE_sdata2: "sdata2",
    DW_EH_PE_sdata4: "sdata4",
    DW_EH_PE_sdata8: "sdata8",
})
_APPLICATION_NAMES = types.MappingProxyType({
    0x00: "",
    DW_EH_PE_pcrel: "pcrel",
    DW_EH_PE_textrel: "textrel",
    DW_EH_PE_datarel: "datarel",
    DW_EH_PE_funcrel: "funcrel",
    DW_EH_PE_aligned: "aligned",
})

MAX_RECORDS = 1_000_000
MAX_AUGMENTATION = 64
MAX_CALL_SITES = 0x40000
MAX_ACTIONS = 0x10000
MAX_ACTION_CHAIN = 0x400
MAX_TYPE_INDEX = 0x10000
MAX_SPEC_LENGTH = 0x400
MAX_SPEC_TOTAL = 0x10000
"""Most exception-specification entries read for one LSDA (specifications may overlap)."""
MAX_LSDA_ACTION_WORK = 0x100000
"""Most action records the call sites of one LSDA may reference in total (call sites may share chains)."""
STOP_POLL_EVERY = 1024
"""Records (or listed offsets) between two calls of a ``should_stop`` callback."""

_EXTENDED_LENGTH = 0xFFFFFFFF


@dataclass(frozen=True)
class EncodingContext:
    """Everything needed to decode ``DW_EH_PE_*`` values.

    ``data_addr`` is the address of ``data[0]`` (the base for ``pcrel``);
    ``text_base``, ``data_base`` and ``func_base`` are the ``textrel``,
    ``datarel`` and ``funcrel`` bases (``None`` when unknown).  For
    :func:`parse_lsda`, ``func_base`` is also the start of the region the
    call-site table is relative to.
    """

    address_size: int = 8
    big_endian: bool = False
    data_addr: int = 0
    text_base: int | None = None
    data_base: int | None = None
    func_base: int | None = None

    def __post_init__(self) -> None:
        if self.address_size not in (4, 8):
            raise ValueError("address_size must be 4 or 8")

    @property
    def mask(self) -> int:
        return (1 << (8 * self.address_size)) - 1

    def replace(self, **changes: object) -> EncodingContext:
        return dataclasses.replace(self, **changes)  # type: ignore[arg-type]


def describe_encoding(encoding: int) -> str:
    """Human-readable name such as ``"pcrel|sdata4"`` or ``"omit"``."""
    if encoding == DW_EH_PE_omit:
        return "omit"
    parts = []
    if encoding & DW_EH_PE_indirect:
        parts.append("indirect")
    application = _APPLICATION_NAMES.get(encoding & 0x70)
    parts.append(application if application is not None else f"app{encoding & 0x70:#x}")
    parts.append(_FORMAT_NAMES.get(encoding & 0x0F, f"fmt{encoding & 0x0F:#x}"))
    return "|".join(part for part in parts if part)


def _check_encoding(encoding: int, offset: int | None, *, allow_indirect: bool) -> None:
    if isinstance(encoding, bool) or not isinstance(encoding, int) or not 0 <= encoding <= 0xFF:
        raise ParseError(f"pointer encoding {encoding!r} is not a byte", offset)
    if encoding == DW_EH_PE_omit:
        return
    if encoding & 0x0F not in _FORMAT_NAMES:
        raise ParseError(f"unknown pointer format in encoding {encoding:#04x}", offset)
    if encoding & 0x70 not in _APPLICATION_NAMES:
        raise ParseError(f"unknown pointer application in encoding {encoding:#04x}", offset)
    if encoding & 0x70 == DW_EH_PE_aligned and encoding & 0x0F != DW_EH_PE_absptr:
        raise ParseError(f"DW_EH_PE_aligned needs the absptr format, not {encoding:#04x}", offset)
    if encoding & DW_EH_PE_indirect and not allow_indirect:
        raise ParseError(f"indirect encoding {encoding:#04x} is not supported for this field", offset)


def encoded_size(encoding: int, address_size: int) -> int:
    """Byte size of a fixed-size encoding (``ParseError`` for LEB128 or omit)."""
    _check_encoding(encoding, None, allow_indirect=True)
    fmt = encoding & 0x0F
    if encoding == DW_EH_PE_omit or fmt in (DW_EH_PE_uleb128, DW_EH_PE_sleb128):
        raise ParseError(f"encoding {encoding:#04x} has no fixed size")
    if fmt in (DW_EH_PE_absptr, DW_EH_PE_signed):
        return address_size
    return {DW_EH_PE_udata2: 2, DW_EH_PE_sdata2: 2, DW_EH_PE_udata4: 4, DW_EH_PE_sdata4: 4}.get(fmt, 8)


def _read_format(reader: ByteReader, fmt: int, ctx: EncodingContext) -> int:
    be = ctx.big_endian
    if fmt == DW_EH_PE_absptr:
        return reader.uint(ctx.address_size, be)
    if fmt == DW_EH_PE_signed:
        return reader.sint(ctx.address_size, be)
    if fmt == DW_EH_PE_uleb128:
        return reader.uleb128()
    if fmt == DW_EH_PE_sleb128:
        return reader.sleb128()
    signed = fmt & 0x08
    size = {2: 2, 3: 4, 4: 8}[fmt & 0x07]
    return reader.sint(size, be) if signed else reader.uint(size, be)


def _base_for(application: int, field_addr: int, ctx: EncodingContext, offset: int) -> int:
    if application in (0x00, DW_EH_PE_aligned):
        return 0
    if application == DW_EH_PE_pcrel:
        return field_addr
    name, value = {
        DW_EH_PE_textrel: ("textrel", ctx.text_base),
        DW_EH_PE_datarel: ("datarel", ctx.data_base),
        DW_EH_PE_funcrel: ("funcrel", ctx.func_base),
    }[application]
    if value is None:
        raise ParseError(f"{name} pointer but no {name} base is known", offset)
    return value


def read_encoded(
    reader: ByteReader, encoding: int, ctx: EncodingContext, *, allow_indirect: bool = False
) -> int | None:
    """Read one ``DW_EH_PE_*`` encoded value; ``None`` for ``DW_EH_PE_omit``."""
    position = reader.tell()
    _check_encoding(encoding, position, allow_indirect=allow_indirect)
    if encoding == DW_EH_PE_omit:
        return None
    application = encoding & 0x70
    if application == DW_EH_PE_aligned:
        reader.align(ctx.address_size, ctx.data_addr)
    field_addr = ctx.data_addr + reader.tell()
    raw = _read_format(reader, encoding & 0x0F, ctx)
    if raw == 0:
        return 0
    return (raw + _base_for(application, field_addr, ctx, position)) & ctx.mask


def encode_pointer(value: int, encoding: int, field_addr: int, ctx: EncodingContext) -> bytes:
    """Encode ``value`` so that :func:`read_encoded` at ``field_addr`` returns it.

    For ``DW_EH_PE_indirect`` the value is the address of the pointer slot.
    ``DW_EH_PE_aligned`` output starts with the alignment padding.
    """
    try:
        _check_encoding(encoding, None, allow_indirect=True)
    except ParseError as exc:
        raise ValueError(str(exc)) from None
    if encoding == DW_EH_PE_omit:
        return b""
    application = encoding & 0x70
    fmt = encoding & 0x0F
    size = ctx.address_size
    padding = b""
    if application == DW_EH_PE_aligned:
        padding = bytes((-field_addr) % size)
        field_addr += len(padding)
    mask = ctx.mask
    if value == 0:
        raw = 0
    else:
        try:
            raw = value - _base_for(application, field_addr, ctx, 0)
        except ParseError as exc:
            raise ValueError(str(exc)) from None
        if raw == 0:
            raise ValueError(f"{value:#x} would be stored as 0, which always reads back as 0")
    order = "big" if ctx.big_endian else "little"
    if fmt == DW_EH_PE_uleb128:
        if raw < 0:
            raise ValueError("uleb128 cannot hold a negative delta")
        return padding + encode_uleb128(raw)
    if fmt == DW_EH_PE_sleb128:
        return padding + encode_sleb128(raw)
    width = encoded_size(encoding, size)
    signed = fmt in (DW_EH_PE_signed, DW_EH_PE_sdata2, DW_EH_PE_sdata4, DW_EH_PE_sdata8)
    if width == size:
        raw &= mask
        if signed and raw >= 1 << (8 * width - 1):
            raw -= 1 << (8 * width)
    try:
        return padding + raw.to_bytes(width, order, signed=signed)
    except OverflowError:
        raise ValueError(f"{value:#x} does not fit encoding {encoding:#04x} at {field_addr:#x}") from None


# --------------------------------------------------------------- CIE and FDE


@dataclass(frozen=True)
class CIE:
    """A Common Information Entry."""

    augmentation: str
    code_align: int
    data_align: int
    return_reg: int
    version: int = 1
    offset: int = 0
    fde_encoding: int = DW_EH_PE_absptr
    lsda_encoding: int = DW_EH_PE_omit
    personality_encoding: int = DW_EH_PE_omit
    personality: int | None = None
    signal_frame: bool = False
    eh_data: int | None = None
    address_size: int = 8
    segment_size: int = 0
    initial_instructions: bytes = b""

    @property
    def has_augmentation_data(self) -> bool:
        aug = self.augmentation[2:] if self.augmentation.startswith("eh") else self.augmentation
        return aug.startswith("z")

    @property
    def has_lsda(self) -> bool:
        return self.lsda_encoding != DW_EH_PE_omit


@dataclass(frozen=True)
class FDE:
    """A Frame Description Entry: code ``[initial_loc, initial_loc + range)``."""

    cie: CIE
    initial_loc: int
    range: int
    lsda_ptr: int | None
    offset: int = 0
    instructions: bytes = b""

    @property
    def end_loc(self) -> int:
        return self.initial_loc + self.range

    def contains(self, address: int) -> bool:
        return self.initial_loc <= address < self.initial_loc + self.range


@dataclass(frozen=True)
class RecordError:
    offset: int
    message: str


@dataclass(frozen=True)
class EhFrame:
    """Everything :func:`parse_eh_frame_section` found, including per-record errors."""

    cies: list[CIE]
    fdes: list[FDE]
    errors: list[RecordError]
    terminated: bool = False
    cancelled: bool = False
    """``should_stop`` ended the scan early: the lists hold the records read until then."""
    capped: bool = False
    """``max_records`` ended the scan (``cap_records``): the lists hold the first ``max_records`` records."""


def _record_body(reader: ByteReader, ctx: EncodingContext) -> ByteReader | None:
    """Consume one length-prefixed record; ``None`` for the zero terminator."""
    length = reader.u32(ctx.big_endian)
    if length == _EXTENDED_LENGTH:
        length = reader.u64(ctx.big_endian)
    elif length == 0:
        return None
    return reader.slice(length)


def _parse_cie_body(body: ByteReader, offset: int, ctx: EncodingContext) -> CIE:
    version = body.u8()
    if version not in (1, 3, 4):
        raise ParseError(f"unsupported CIE version {version}", offset)
    augmentation = body.cstring(MAX_AUGMENTATION).decode("latin-1")
    rest = augmentation
    eh_data = None
    if rest.startswith("eh"):
        eh_data = body.uint(ctx.address_size, ctx.big_endian)
        rest = rest[2:]
    address_size, segment_size = ctx.address_size, 0
    if version >= 4:
        address_size, segment_size = body.u8(), body.u8()
        if address_size not in (4, 8):
            raise ParseError(f"unsupported CIE address size {address_size}", offset)
        if segment_size:
            raise ParseError("segmented addresses are not supported", offset)
    code_align = body.uleb128()
    data_align = body.sleb128()
    return_reg = body.u8() if version == 1 else body.uleb128()
    fde_encoding = DW_EH_PE_absptr
    lsda_encoding = personality_encoding = DW_EH_PE_omit
    personality = None
    signal_frame = False
    if rest.startswith("z"):
        aug = body.slice(body.uleb128())
        actx = ctx if address_size == ctx.address_size else ctx.replace(address_size=address_size)
        for char in rest[1:]:
            if char == "L":
                lsda_encoding = aug.u8()
                _check_encoding(lsda_encoding, aug.tell() - 1, allow_indirect=False)
            elif char == "R":
                fde_encoding = aug.u8()
                _check_encoding(fde_encoding, aug.tell() - 1, allow_indirect=False)
                if fde_encoding == DW_EH_PE_omit:
                    raise ParseError("FDE pointer encoding cannot be omit", aug.tell() - 1)
            elif char == "P":
                personality_encoding = aug.u8()
                personality = read_encoded(aug, personality_encoding, actx, allow_indirect=True)
            elif char == "S":
                signal_frame = True
            elif char not in "BG":
                break  # unknown augmentation: the rest of the data is skipped, as GCC does
    elif rest:
        raise ParseError(f"unsupported augmentation {augmentation!r}", offset)
    return CIE(
        augmentation=augmentation,
        code_align=code_align,
        data_align=data_align,
        return_reg=return_reg,
        version=version,
        offset=offset,
        fde_encoding=fde_encoding,
        lsda_encoding=lsda_encoding,
        personality_encoding=personality_encoding,
        personality=personality,
        signal_frame=signal_frame,
        eh_data=eh_data,
        address_size=address_size,
        segment_size=segment_size,
        initial_instructions=body.read_bytes(body.remaining),
    )


def _parse_fde_body(body: ByteReader, cie: CIE, offset: int, ctx: EncodingContext) -> FDE:
    fctx = ctx if cie.address_size == ctx.address_size else ctx.replace(address_size=cie.address_size)
    initial_loc = read_encoded(body, cie.fde_encoding, fctx)
    address_range = read_encoded(body, cie.fde_encoding & 0x0F, fctx)
    assert initial_loc is not None and address_range is not None  # 'omit' is rejected for FDE pointers
    lsda_ptr = None
    if cie.has_augmentation_data:
        aug = body.slice(body.uleb128())
        if cie.lsda_encoding != DW_EH_PE_omit:
            lsda_ptr = read_encoded(aug, cie.lsda_encoding, fctx.replace(func_base=initial_loc)) or None
    return FDE(cie, initial_loc, address_range, lsda_ptr, offset, body.read_bytes(body.remaining))


class _CieCache:
    """Per-parse CIE memo (keeps failures too, so bad CIEs are parsed once) and its copy budgets.

    A CIE pointer may name any earlier byte, so hostile records can overlap
    and each claim the rest of the section.  Genuine records never overlap and
    every CIE is parsed once, so the CIE bodies and the FDE bodies read through
    one cache each total at most the section size: ``cie_budget`` and
    ``fde_budget`` hold what is left, and a record larger than that is refused
    before anything is copied.
    """

    def __init__(self, data: BytesLike, ctx: EncodingContext) -> None:
        self.data = data
        self.ctx = ctx
        self.known: dict[int, CIE | ParseError] = {}
        self.cie_budget = self.fde_budget = ByteReader(data).end

    def get(self, offset: int) -> CIE:
        entry = self.known.get(offset)
        if entry is None:
            try:
                entry = self._parse(offset)
            except ParseError as exc:
                entry = exc.with_traceback(None)  # cached failures must not keep their frames alive
            self.known[offset] = entry
        if isinstance(entry, ParseError):
            raise ParseError(f"bad CIE at {offset:#x}: {entry.message}", offset)
        return entry

    def _parse(self, offset: int) -> CIE:
        reader = ByteReader(self.data, offset)
        body = _record_body(reader, self.ctx)
        if body is None:
            raise ParseError("CIE pointer refers to a terminator", offset)
        if body.u32(self.ctx.big_endian) != 0:
            raise ParseError("CIE pointer refers to a record that is not a CIE", offset)
        size = body.end - body.start
        if size > self.cie_budget:
            raise ParseError("CIE overlaps CIEs already read (more CIE bytes than the section holds)", offset)
        cie = _parse_cie_body(body, offset, self.ctx)
        self.cie_budget -= size
        return cie


def _fde_with_cache(body: ByteReader, offset: int, cache: _CieCache) -> FDE:
    size = body.end - body.start
    if size > cache.fde_budget:
        raise ParseError("FDE overlaps FDEs already read (more FDE bytes than the section holds)", offset)
    pointer_position = body.tell()
    pointer = body.u32(cache.ctx.big_endian)
    cie_offset = pointer_position - pointer
    if cie_offset < 0:
        raise ParseError(f"CIE pointer {pointer:#x} points before the section", offset)
    fde = _parse_fde_body(body, cache.get(cie_offset), offset, cache.ctx)
    cache.fde_budget -= size
    return fde


def _context(
    section_addr: int, address_size: int, big_endian: bool, text_base: int | None, data_base: int | None
) -> EncodingContext:
    return EncodingContext(address_size, big_endian, section_addr, text_base, data_base)


def parse_eh_frame_section(
    data: BytesLike,
    section_addr: int = 0,
    *,
    address_size: int = 8,
    big_endian: bool = False,
    text_base: int | None = None,
    data_base: int | None = None,
    strict: bool = False,
    max_records: int = MAX_RECORDS,
    should_stop: Callable[[], bool] | None = None,
    cap_records: bool = False,
    on_error: Callable[[RecordError], None] | None = None,
) -> EhFrame:
    """Parse every record of an ``.eh_frame`` section whose first byte is at ``section_addr``.

    A malformed record is reported in ``errors`` and skipped (its length still
    locates the next record); with ``strict`` the first problem raises.  A
    length that runs past the data ends the scan.  ``should_stop()`` is asked
    every :data:`STOP_POLL_EVERY` records; when it returns true the scan ends
    and the result is marked ``cancelled``.  More than ``max_records`` records
    raise :class:`ParseError`, or with ``cap_records`` end the scan with the
    result marked ``capped``.  With ``on_error`` each malformed record is passed
    to it instead of being kept in ``errors``, so a section full of bad records
    costs no memory per record.
    """
    ctx = _context(section_addr, address_size, big_endian, text_base, data_base)
    reader = ByteReader(data)
    cache = _CieCache(data, ctx)
    cies: list[CIE] = []
    fdes: list[FDE] = []
    errors: list[RecordError] = []
    terminated = False
    count = 0
    while reader.remaining:
        if should_stop is not None and count % STOP_POLL_EVERY == 0 and should_stop():
            return EhFrame(cies, fdes, errors, terminated, cancelled=True)
        if count >= max_records:
            if cap_records:
                return EhFrame(cies, fdes, errors, terminated, capped=True)
            raise ParseError(f".eh_frame has more than {max_records} records", reader.tell())
        count += 1
        start = reader.tell()
        try:
            body = _record_body(reader, ctx)
        except ParseError as exc:
            if strict:
                raise
            _record_error(errors, on_error, RecordError(start, exc.message))
            break
        if body is None:
            terminated = True
            break
        try:
            if body.u32(big_endian) == 0:
                cies.append(cache.get(start))
            else:
                body.seek(body.start)
                fdes.append(_fde_with_cache(body, start, cache))
        except ParseError as exc:
            if strict:
                raise
            _record_error(errors, on_error, RecordError(start, exc.message))
    return EhFrame(cies, fdes, errors, terminated)


def _record_error(errors: list[RecordError], on_error: Callable[[RecordError], None] | None, error: RecordError) -> None:
    if on_error is None:
        errors.append(error)
    else:
        on_error(error)


def parse_eh_frame(
    data: BytesLike,
    section_addr: int = 0,
    *,
    address_size: int = 8,
    big_endian: bool = False,
    text_base: int | None = None,
    data_base: int | None = None,
    strict: bool = False,
    max_records: int = MAX_RECORDS,
) -> list[FDE]:
    """The FDEs of :func:`parse_eh_frame_section`."""
    return parse_eh_frame_section(
        data,
        section_addr,
        address_size=address_size,
        big_endian=big_endian,
        text_base=text_base,
        data_base=data_base,
        strict=strict,
        max_records=max_records,
    ).fdes


def parse_cie(data: BytesLike, offset: int, ctx: EncodingContext) -> CIE:
    """Parse the CIE record at ``offset`` (``ctx.data_addr`` is the address of ``data[0]``)."""
    return _CieCache(data, ctx)._parse(offset)


def _fde_at(data: BytesLike, offset: int, cache: _CieCache) -> FDE:
    reader = ByteReader(data, offset)
    body = _record_body(reader, cache.ctx)
    if body is None:
        raise ParseError("terminator, not an FDE", offset)
    if body.peek_bytes(4) == b"\x00\x00\x00\x00":
        raise ParseError("record is a CIE, not an FDE", offset)
    return _fde_with_cache(body, offset, cache)


def parse_fde(data: BytesLike, offset: int, ctx: EncodingContext) -> FDE:
    """Parse the FDE record at ``offset`` and the CIE it points to."""
    return _fde_at(data, offset, _CieCache(data, ctx))


def parse_fdes(
    data: BytesLike,
    offsets: Iterable[int],
    ctx: EncodingContext,
    *,
    should_stop: Callable[[], bool] | None = None,
    on_error: Callable[[int, ParseError], None] | None = None,
) -> tuple[list[FDE], list[tuple[int, ParseError]]]:
    """Parse the FDE records at ``offsets`` (for example those an ``.eh_frame_hdr`` lists).

    Returns the FDEs and ``(offset, error)`` for each offset that holds no
    valid FDE, both in the order of ``offsets`` (a repeated offset is read
    once).  All records share one CIE memo and its copy budgets, so FDEs that
    use the same CIE share one :class:`CIE` and overlapping records cannot make
    the work grow faster than the data.  ``should_stop()`` is asked every
    :data:`STOP_POLL_EVERY` offsets; when it returns true the lists so far are
    returned.  With ``on_error``, ``on_error(offset, error)`` receives each
    problem instead of the returned list (which then stays empty), so a table
    listing many bad offsets costs no memory per offset.
    """
    cache = _CieCache(data, ctx)
    fdes: list[FDE] = []
    errors: list[tuple[int, ParseError]] = []
    for index, offset in enumerate(dict.fromkeys(offsets)):
        if should_stop is not None and index % STOP_POLL_EVERY == 0 and should_stop():
            break
        try:
            fdes.append(_fde_at(data, offset, cache))
        except ParseError as exc:
            if on_error is None:
                errors.append((offset, exc.with_traceback(None)))
            else:
                on_error(offset, exc.with_traceback(None))
    return fdes, errors


# --------------------------------------------------------------------- LSDA


@dataclass(frozen=True)
class CallSite:
    """One call-site record.

    ``start``/``length`` are relative to the region (function) start and
    ``landing_pad`` to LPStart (0 = no landing pad); ``action_idx`` is 0 for
    "cleanup only" or 1 + the byte offset of the first action record.
    """

    start: int
    length: int
    landing_pad: int
    action_idx: int
    start_addr: int = 0
    landing_pad_addr: int | None = None

    @property
    def end_addr(self) -> int:
        return self.start_addr + self.length


@dataclass(frozen=True)
class ActionRecord:
    """``type_filter`` > 0 selects a type-table entry, 0 is a cleanup, < 0 an exception spec.

    ``offset`` and ``next`` are byte offsets from the start of the action table.
    """

    offset: int
    type_filter: int
    next_offset: int
    next: int | None = None


def _action_chain(by_offset: dict[int, ActionRecord], action_idx: int) -> list[ActionRecord]:
    """The records ``action_idx`` leads to: each at most once, at most ``MAX_ACTION_CHAIN``, up to a missing one."""
    chain: list[ActionRecord] = []
    seen: set[int] = set()
    current = action_idx - 1 if action_idx else None
    while current is not None and current not in seen and len(chain) < MAX_ACTION_CHAIN:
        record = by_offset.get(current)
        if record is None:
            break
        seen.add(current)
        chain.append(record)
        current = record.next
    return chain


@dataclass(frozen=True)
class LSDA:
    """A decoded language-specific data area."""

    offset: int
    lpstart: int
    lpstart_encoding: int
    ttype_encoding: int
    call_site_encoding: int
    call_sites: list[CallSite]
    action_table: list[ActionRecord]
    type_table: list[int]
    exception_specs: list[tuple[int, list[int]]] = field(default_factory=list)
    ttype_offset: int | None = None
    ttype_base: int | None = None
    action_table_offset: int = 0
    region_start: int = 0
    ttype_target2: str | None = None
    """``"rel"``/``"abs"`` for ARM EHABI type tables (``R_ARM_TARGET2`` words), else ``None``."""
    spec_values: list[tuple[int, list[int]]] = field(default_factory=list)
    """Exception specifications as ``(filter, type values)`` (resolved through the type table)."""

    @property
    def ttype_indirect(self) -> bool:
        if self.ttype_target2 is not None:
            return self.ttype_target2 == "rel"
        return self.ttype_encoding != DW_EH_PE_omit and bool(self.ttype_encoding & DW_EH_PE_indirect)

    # The lookups below are built once per LSDA (call sites are many and share chains).

    @functools.cached_property
    def _by_offset(self) -> dict[int, ActionRecord]:
        return {record.offset: record for record in self.action_table}

    @functools.cached_property
    def _chains(self) -> dict[int, tuple[ActionRecord, ...]]:
        return {}  # action_idx -> its chain, filled by actions_for

    @functools.cached_property
    def _specs(self) -> dict[int, list[int]]:
        specs: dict[int, list[int]] = {}
        for value, types_ in self.spec_values:
            specs.setdefault(value, types_)  # the first specification with a filter wins
        return specs

    def spec_types(self, type_filter: int) -> list[int]:
        """The type values an exception specification filter allows (empty for ``throw()``)."""
        return self._specs.get(type_filter, [])

    def action(self, offset: int) -> ActionRecord | None:
        for record in self.action_table:
            if record.offset == offset:
                return record
        return None

    def actions_for(self, call_site: CallSite) -> list[ActionRecord]:
        """The action chain of ``call_site`` (empty for cleanup-only call sites)."""
        chain = self._chains.get(call_site.action_idx)
        if chain is None:
            chain = tuple(_action_chain(self._by_offset, call_site.action_idx))
            self._chains[call_site.action_idx] = chain
        return list(chain)

    def type_entry(self, type_filter: int) -> int | None:
        """Type-table value for a positive filter (0 = catch-all), ``None`` if absent."""
        if 1 <= type_filter <= len(self.type_table):
            return self.type_table[type_filter - 1]
        return None


def _type_value(data: BytesLike, ttype_base: int, index: int, lower: int, ctx: EncodingContext, encoding: int) -> int:
    size = encoded_size(encoding, ctx.address_size)
    position = ttype_base - index * size
    if position < lower:
        raise ParseError(f"type table entry {index} lies before the action table", position)
    value = read_encoded(ByteReader(data, position, ttype_base), encoding, ctx, allow_indirect=True)
    return 0 if value is None else value


def _target2_value(data: BytesLike, position: int, lower: int, ctx: EncodingContext, mode: str) -> int:
    if position < lower:
        raise ParseError("type table entry lies before the action table", position)
    word = ByteReader(data, position).u32(ctx.big_endian)
    if word == 0 or mode == "abs":
        return word
    signed = word - (1 << 32) if word & 0x80000000 else word
    return (ctx.data_addr + position + signed) & ctx.mask


def parse_lsda(data: BytesLike, offset: int, encoding_ctx: EncodingContext, *, ttype_target2: str | None = None) -> LSDA:
    """Parse the LSDA at ``offset``.

    ``encoding_ctx.data_addr`` is the address of ``data[0]`` and
    ``encoding_ctx.func_base`` the start of the function (the FDE's
    ``initial_loc``), which is the default LPStart and the base of call-site
    offsets.

    ``ttype_target2`` selects the ARM EHABI type table: 4-byte
    ``R_ARM_TARGET2`` words, ``"rel"`` (GOT-relative indirect, Linux and
    Android) or ``"abs"`` (absolute, bare metal), with exception
    specifications stored as zero-terminated word lists, as GCC's
    ``__gxx_personality_v0`` reads them under ``__ARM_EABI_UNWINDER__``.
    """
    if ttype_target2 not in (None, "rel", "abs"):
        raise ValueError("ttype_target2 must be None, 'rel' or 'abs'")
    ctx = encoding_ctx
    region_start = ctx.func_base if ctx.func_base is not None else 0
    reader = ByteReader(data, offset)
    lpstart_encoding = reader.u8()
    lpstart = region_start
    if lpstart_encoding != DW_EH_PE_omit:
        lpstart = read_encoded(reader, lpstart_encoding, ctx) or 0
    ttype_encoding = reader.u8()
    ttype_offset = ttype_base = None
    if ttype_encoding != DW_EH_PE_omit:
        if ttype_target2 is None:
            encoded_size(ttype_encoding, ctx.address_size)
        ttype_offset = reader.uleb128()
        ttype_base = reader.tell() + ttype_offset
        if ttype_base > reader.end:
            raise ParseError(f"type table base {ttype_base:#x} is outside the data", offset)
    call_site_encoding = reader.u8()
    if call_site_encoding == DW_EH_PE_omit:
        raise ParseError("the call-site encoding cannot be omit", offset)
    _check_encoding(call_site_encoding, reader.tell() - 1, allow_indirect=False)
    table = reader.slice(reader.uleb128())
    action_table_offset = reader.tell()
    mask = ctx.mask
    call_sites: list[CallSite] = []
    while table.remaining:
        if len(call_sites) >= MAX_CALL_SITES:
            raise ParseError(f"more than {MAX_CALL_SITES} call sites", table.tell())
        start = read_encoded(table, call_site_encoding, ctx) or 0
        length = read_encoded(table, call_site_encoding, ctx) or 0
        landing_pad = read_encoded(table, call_site_encoding, ctx) or 0
        action_idx = table.uleb128()
        call_sites.append(
            CallSite(
                start,
                length,
                landing_pad,
                action_idx,
                (region_start + start) & mask,
                (lpstart + landing_pad) & mask if landing_pad else None,
            )
        )

    action_end = max(ttype_base if ttype_base is not None else reader.end, action_table_offset)
    records: dict[int, ActionRecord] = {}
    for call_site in call_sites:
        if not call_site.action_idx:
            continue
        current: int | None = call_site.action_idx - 1
        steps = 0
        while current is not None and current not in records:
            if len(records) >= MAX_ACTIONS:
                raise ParseError(f"more than {MAX_ACTIONS} action records", action_table_offset)
            steps += 1
            if steps > MAX_ACTION_CHAIN:
                raise ParseError(f"action chain longer than {MAX_ACTION_CHAIN}", action_table_offset + current)
            if current < 0:
                raise ParseError("action chain leaves the action table", action_table_offset)
            action_reader = ByteReader(data, action_table_offset + current, action_end)
            type_filter = action_reader.sleb128()
            displacement_position = action_reader.tell()
            displacement = action_reader.sleb128()
            following = None if displacement == 0 else displacement_position + displacement - action_table_offset
            records[current] = ActionRecord(current, type_filter, displacement, following)
            current = following

    # Call sites may share chains: what they reference in total is what a reader walks.
    chain_lengths: dict[int, int] = {}
    work = 0
    for call_site in call_sites:
        if not call_site.action_idx:
            continue
        length = chain_lengths.get(call_site.action_idx)
        if length is None:
            chain = _action_chain(records, call_site.action_idx)
            # The walk above counts only new records: a chain that runs on into one decoded earlier is longer.
            following = chain[-1].next if chain and len(chain) >= MAX_ACTION_CHAIN else None
            if following in records and following not in {r.offset for r in chain}:
                raise ParseError(f"action chain longer than {MAX_ACTION_CHAIN}", action_table_offset + call_site.action_idx - 1)
            length = chain_lengths[call_site.action_idx] = len(chain)
        work += length
        if work > MAX_LSDA_ACTION_WORK:
            raise ParseError(f"call sites reference more than {MAX_LSDA_ACTION_WORK} action records in total", offset)

    max_index = max([0] + [r.type_filter for r in records.values()])
    if max_index > MAX_TYPE_INDEX:
        raise ParseError(f"type index {max_index} exceeds the limit of {MAX_TYPE_INDEX}", offset)
    tctx = ctx.replace(func_base=region_start)
    exception_specs: list[tuple[int, list[int]]] = []
    target2_specs: list[tuple[int, list[int]]] = []
    spec_total = 0

    def count_spec_entry(position: int) -> None:
        nonlocal spec_total
        spec_total += 1
        if spec_total > MAX_SPEC_TOTAL:
            raise ParseError(f"exception specifications hold more than {MAX_SPEC_TOTAL} entries in total", position)

    for type_filter in sorted({r.type_filter for r in records.values() if r.type_filter < 0}, reverse=True):
        if ttype_base is None:
            raise ParseError("exception specification without a type table", offset)
        if ttype_target2 is not None:
            position = ttype_base + 4 * (-type_filter - 1)
            values: list[int] = []
            while ByteReader(data, position).u32(ctx.big_endian) != 0:
                if len(values) >= MAX_SPEC_LENGTH:
                    raise ParseError(f"exception specification longer than {MAX_SPEC_LENGTH}", position)
                count_spec_entry(position)
                values.append(_target2_value(data, position, 0, tctx, ttype_target2))
                position += 4
            target2_specs.append((type_filter, values))
            continue
        spec_reader = ByteReader(data, ttype_base + (-type_filter - 1))
        indices: list[int] = []
        while True:
            index = spec_reader.uleb128()
            if index == 0:
                break
            if len(indices) >= MAX_SPEC_LENGTH:
                raise ParseError(f"exception specification longer than {MAX_SPEC_LENGTH}", spec_reader.tell())
            count_spec_entry(spec_reader.tell())
            indices.append(index)
            max_index = max(max_index, index)
        exception_specs.append((type_filter, indices))
    if max_index > MAX_TYPE_INDEX:
        raise ParseError(f"type index {max_index} exceeds the limit of {MAX_TYPE_INDEX}", offset)
    type_table: list[int] = []
    if max_index:
        if ttype_base is None:
            raise ParseError("catch clauses without a type table", offset)
        if ttype_target2 is not None:
            type_table = [
                _target2_value(data, ttype_base - 4 * index, action_table_offset, tctx, ttype_target2)
                for index in range(1, max_index + 1)
            ]
        else:
            type_table = [
                _type_value(data, ttype_base, index, action_table_offset, tctx, ttype_encoding)
                for index in range(1, max_index + 1)
            ]
    spec_values = target2_specs or [
        (type_filter, [type_table[index - 1] for index in indices]) for type_filter, indices in exception_specs
    ]
    return LSDA(
        offset=offset,
        lpstart=lpstart,
        lpstart_encoding=lpstart_encoding,
        ttype_encoding=ttype_encoding,
        call_site_encoding=call_site_encoding,
        call_sites=call_sites,
        action_table=sorted(records.values(), key=lambda record: record.offset),
        type_table=type_table,
        exception_specs=exception_specs,
        ttype_offset=ttype_offset,
        ttype_base=ttype_base,
        action_table_offset=action_table_offset,
        region_start=region_start,
        ttype_target2=ttype_target2,
        spec_values=spec_values,
    )


# ------------------------------------------------------------- .eh_frame_hdr


@dataclass(frozen=True)
class EhFrameHdr:
    """The ``.eh_frame_hdr`` lookup table (``PT_GNU_EH_FRAME``).

    ``table`` holds ``(initial_loc, fde_address)`` pairs sorted by location.
    """

    version: int
    eh_frame_ptr: int
    fde_count: int
    table: list[tuple[int, int]]
    eh_frame_ptr_encoding: int = DW_EH_PE_omit
    table_encoding: int = DW_EH_PE_omit


def parse_eh_frame_hdr(data: BytesLike, ctx: EncodingContext, *, max_entries: int = MAX_RECORDS) -> EhFrameHdr:
    """Decode ``.eh_frame_hdr`` (``ctx.data_addr`` is its address, which is also the datarel base)."""
    reader = ByteReader(data)
    version = reader.u8()
    if version != 1:
        raise ParseError(f"unsupported .eh_frame_hdr version {version}", 0)
    pointer_encoding, count_encoding, table_encoding = reader.u8(), reader.u8(), reader.u8()
    hctx = ctx.replace(data_base=ctx.data_addr)
    eh_frame_ptr = read_encoded(reader, pointer_encoding, hctx)
    if eh_frame_ptr is None:
        raise ParseError(".eh_frame_hdr has no eh_frame_ptr", 4)
    if count_encoding == DW_EH_PE_omit or table_encoding == DW_EH_PE_omit:
        return EhFrameHdr(version, eh_frame_ptr, 0, [], pointer_encoding, table_encoding)
    count = read_encoded(reader, count_encoding, hctx) or 0
    if count > max_entries:
        raise ParseError(f".eh_frame_hdr claims {count} FDEs, more than the limit of {max_entries}", reader.tell())
    table = []
    for _ in range(count):
        location = read_encoded(reader, table_encoding, hctx) or 0
        fde = read_encoded(reader, table_encoding, hctx) or 0
        table.append((location, fde))
    return EhFrameHdr(version, eh_frame_ptr, count, table, pointer_encoding, table_encoding)


def build_eh_frame_hdr(eh_frame_ptr: int, table: Sequence[tuple[int, int]], ctx: EncodingContext) -> bytes:
    """Encode ``.eh_frame_hdr`` with ``pcrel|sdata4`` / ``udata4`` / ``datarel|sdata4``, as GNU ld does."""
    hctx = ctx.replace(data_base=ctx.data_addr)
    out = bytearray((1, 0x1B, 0x03, 0x3B))
    out += encode_pointer(eh_frame_ptr, 0x1B, ctx.data_addr + len(out), hctx)
    out += len(table).to_bytes(4, "big" if ctx.big_endian else "little")
    for location, fde in table:
        out += encode_pointer(location, 0x3B, ctx.data_addr + len(out), hctx)
        out += encode_pointer(fde, 0x3B, ctx.data_addr + len(out), hctx)
    return bytes(out)


# ------------------------------------------------------------------ builders


def _u32(value: int, big_endian: bool) -> bytes:
    return struct.pack(">I" if big_endian else "<I", value)


def _augmentation_data(cie: CIE, field_addr: int, ctx: EncodingContext) -> bytes:
    rest = cie.augmentation[2:] if cie.augmentation.startswith("eh") else cie.augmentation
    out = bytearray()
    for char in rest[1:]:
        if char == "L":
            out.append(cie.lsda_encoding)
        elif char == "R":
            out.append(cie.fde_encoding)
        elif char == "P":
            out.append(cie.personality_encoding)
            out += encode_pointer(cie.personality or 0, cie.personality_encoding, field_addr + len(out), ctx)
        elif char not in "SBG":
            raise ValueError(f"cannot encode augmentation character {char!r}")
    return bytes(out)


def _cie_body(cie: CIE, position: int, ctx: EncodingContext) -> bytes:
    rest = cie.augmentation[2:] if cie.augmentation.startswith("eh") else cie.augmentation
    if rest and not rest.startswith("z"):
        raise ValueError(f"cannot encode augmentation {cie.augmentation!r}")
    if cie.version not in (1, 3, 4):
        raise ValueError("CIE version must be 1, 3 or 4")
    actx = ctx if cie.address_size == ctx.address_size else ctx.replace(address_size=cie.address_size)
    body = bytearray(4)  # CIE id 0
    body.append(cie.version)
    body += cie.augmentation.encode("latin-1") + b"\x00"
    if cie.augmentation.startswith("eh"):
        body += (cie.eh_data or 0).to_bytes(ctx.address_size, "big" if ctx.big_endian else "little")
    if cie.version >= 4:
        body += bytes((cie.address_size, cie.segment_size))
    body += encode_uleb128(cie.code_align) + encode_sleb128(cie.data_align)
    if cie.version == 1:
        if not 0 <= cie.return_reg <= 0xFF:
            raise ValueError("version 1 CIEs store the return register in one byte")
        body.append(cie.return_reg)
    else:
        body += encode_uleb128(cie.return_reg)
    if rest.startswith("z"):
        length_size = 1
        while True:
            data_addr = ctx.data_addr + position + 4 + len(body) + length_size
            aug = _augmentation_data(cie, data_addr, actx)
            if len(encode_uleb128(len(aug))) == length_size:
                break
            length_size = len(encode_uleb128(len(aug)))
        body += encode_uleb128(len(aug)) + aug
    body += cie.initial_instructions
    return bytes(body)


def _fde_body(fde: FDE, position: int, cie_position: int, ctx: EncodingContext) -> bytes:
    cie = fde.cie
    fctx = ctx if cie.address_size == ctx.address_size else ctx.replace(address_size=cie.address_size)
    body = bytearray(_u32(position + 4 - cie_position, ctx.big_endian))
    body += encode_pointer(fde.initial_loc, cie.fde_encoding, ctx.data_addr + position + 4 + len(body), fctx)
    body += encode_pointer(fde.range, cie.fde_encoding & 0x0F, ctx.data_addr + position + 4 + len(body), fctx)
    if cie.has_augmentation_data:
        aug = b""
        if cie.lsda_encoding != DW_EH_PE_omit:
            # At most one pointer (<= 10 bytes, plus alignment), so the length always fits one ULEB128 byte.
            field_addr = ctx.data_addr + position + 4 + len(body) + 1
            aug = encode_pointer(fde.lsda_ptr or 0, cie.lsda_encoding, field_addr, fctx.replace(func_base=fde.initial_loc))
        body += encode_uleb128(len(aug)) + aug
    elif fde.lsda_ptr:
        raise ValueError("the CIE has no augmentation data, so the FDE cannot carry an LSDA pointer")
    body += fde.instructions
    return bytes(body)


def build_eh_frame(
    records: Sequence[Union[CIE, FDE]],
    section_addr: int = 0,
    *,
    address_size: int = 8,
    big_endian: bool = False,
    text_base: int | None = None,
    data_base: int | None = None,
    terminator: bool = False,
) -> bytes:
    """Serialise CIEs and FDEs in order (an FDE's CIE must appear before it)."""
    ctx = _context(section_addr, address_size, big_endian, text_base, data_base)
    out = bytearray()
    placed: list[tuple[CIE, int]] = []
    for record in records:
        position = len(out)
        if isinstance(record, CIE):
            body = _cie_body(record, position, ctx)
            placed.append((record, position))
        elif isinstance(record, FDE):
            cie_position = next((pos for cie, pos in placed if cie is record.cie), None)
            if cie_position is None:
                cie_position = next((pos for cie, pos in placed if cie == record.cie), None)
            if cie_position is None:
                raise ValueError("an FDE's CIE must be written before the FDE")
            body = _fde_body(record, position, cie_position, ctx)
        else:
            raise TypeError(f"cannot serialise {type(record).__name__}")
        if len(body) >= _EXTENDED_LENGTH:  # pragma: no cover - needs a 4 GiB record
            raise ValueError("record too large")
        out += _u32(len(body), big_endian) + body
    if terminator:
        out += bytes(4)
    return bytes(out)


def build_lsda(lsda: LSDA, encoding_ctx: EncodingContext) -> bytes:
    """Serialise ``lsda`` at position ``lsda.offset`` of a buffer whose byte 0 is at ``encoding_ctx.data_addr``.

    Call sites are written from their raw ``start``/``length``/``landing_pad``/
    ``action_idx`` fields, action records at their recorded offsets, and the
    type table so that it ends at ``ttype_offset`` past the ULEB128 holding it
    (the smallest valid ``ttype_offset`` is used when it is ``None``).
    """
    ctx = encoding_ctx
    region_start = ctx.func_base if ctx.func_base is not None else 0
    tctx = ctx.replace(func_base=region_start)
    if lsda.call_site_encoding == DW_EH_PE_omit or lsda.call_site_encoding & 0x70 in (
        DW_EH_PE_pcrel,
        DW_EH_PE_aligned,
    ):
        raise ValueError("the builder needs a position-independent call-site encoding")
    head = bytearray((lsda.lpstart_encoding,))
    if lsda.lpstart_encoding != DW_EH_PE_omit:
        head += encode_pointer(lsda.lpstart, lsda.lpstart_encoding, ctx.data_addr + lsda.offset + 1, ctx)
    head.append(lsda.ttype_encoding)
    table = bytearray()
    for site in lsda.call_sites:
        for value in (site.start, site.length, site.landing_pad):
            table += encode_pointer(value, lsda.call_site_encoding, 0, ctx)
        table += encode_uleb128(site.action_idx)
    actions = {record.offset: encode_sleb128(record.type_filter) + encode_sleb128(record.next_offset)
               for record in lsda.action_table}  # fmt: skip
    action_size = max((offset + len(raw) for offset, raw in actions.items()), default=0)
    has_types = lsda.ttype_encoding != DW_EH_PE_omit
    entry_size = encoded_size(lsda.ttype_encoding, ctx.address_size) if has_types else 0
    if not has_types and (lsda.type_table or lsda.exception_specs):
        raise ValueError("type table entries need a ttype encoding")

    def assemble(ttype_uleb: bytes) -> tuple[bytes, int, int]:
        body = bytearray(head) + ttype_uleb
        after_uleb = lsda.offset + len(body)
        body.append(lsda.call_site_encoding)
        body += encode_uleb128(len(table)) + table
        return bytes(body), after_uleb, lsda.offset + len(body)

    if has_types:
        ttype_offset = lsda.ttype_offset
        uleb = encode_uleb128(ttype_offset or 0)
        for _ in range(4):
            body, after_uleb, action_start = assemble(uleb)
            minimum = action_start + action_size + entry_size * len(lsda.type_table) - after_uleb
            wanted = minimum if lsda.ttype_offset is None else lsda.ttype_offset
            if wanted < minimum:
                raise ValueError("ttype_offset leaves no room for the action and type tables")
            if encode_uleb128(wanted) == uleb:
                ttype_offset = wanted
                break
            uleb = encode_uleb128(wanted)
        else:  # pragma: no cover - the ULEB128 length converges after one adjustment
            raise ValueError("could not lay out the type table")
        ttype_base = after_uleb + (ttype_offset or 0)
    else:
        body, after_uleb, action_start = assemble(b"")
        ttype_base = None
    layout = Layout()
    layout.put(lsda.offset, body)
    for offset, raw in actions.items():
        layout.put(action_start + offset, raw)
    if ttype_base is not None:
        for index, value in enumerate(lsda.type_table, start=1):
            position = ttype_base - index * entry_size
            layout.put(position, encode_pointer(value, lsda.ttype_encoding, ctx.data_addr + position, tctx))
        for type_filter, indices in lsda.exception_specs:
            raw = b"".join(encode_uleb128(index) for index in indices) + b"\x00"
            layout.put(ttype_base + (-type_filter - 1), raw)
    return layout.to_bytes()
