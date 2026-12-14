"""Line-oriented descriptions of parsed structures (used by the "Parse Here" reports).

Every location is printed as a virtual address when the caller passes the
base the structure's positions are relative to (``image_base`` for RVAs,
``data_addr`` for positions in a section buffer); an RVA, where useful, is
labelled as such.  Without a base the raw positions are printed.

Parsed tables can be huge (and hostile ones share storage), so every table
shows at most :data:`MAX_DESCRIBED_ENTRIES` rows followed by ``... N more``,
an exception specification at most :data:`MAX_SPEC_SHOWN` types, and one
description at most :data:`MAX_STRUCTURE_LINES` lines.
"""

from __future__ import annotations

import types
from typing import Callable, Sequence

from .arm64_unwind import Arm64RuntimeFunction, Arm64XData
from .arm_ehabi import ExidxEntry, ExtabEntry
from .cxx_eh import HT4_CONT_IS_RVA, UW4_DTOR_WITH_OBJ, UW4_DTOR_WITH_PTR_TO_OBJ, UW4_RVA, FuncInfo
from .demangle import catch_declarator, pretty_rtti_name
from .eh_frame import CIE, FDE, LSDA, EhFrameHdr, describe_encoding
from .seh_x86 import EH4Header, ScopeEntry
from .unwind_x64 import CScopeRecord, RuntimeFunction, UnwindInfo

__all__ = [
    "MAX_DESCRIBED_ENTRIES",
    "MAX_SPEC_SHOWN",
    "MAX_STRUCTURE_LINES",
    "describe_arm64_xdata",
    "describe_c_scope_table",
    "describe_cie",
    "describe_eh_frame_hdr",
    "describe_exidx",
    "describe_fde",
    "describe_funcinfo",
    "describe_lsda",
    "describe_runtime_function",
    "describe_scope_entries",
    "describe_unwind_chain",
]

_UW4_KINDS = types.MappingProxyType({
    UW4_DTOR_WITH_OBJ: "destructor with object",
    UW4_DTOR_WITH_PTR_TO_OBJ: "destructor with pointer to object",
    UW4_RVA: "unwind funclet",
})

MAX_DESCRIBED_ENTRIES = 256
"""Rows shown per table (unwind map, try blocks, handlers, IP-to-state map, call sites, actions, records)."""
MAX_STRUCTURE_LINES = 2000
"""Lines in one structure's description, including the line that says it was cut."""
MAX_SPEC_SHOWN = 16
"""Types shown per exception specification."""


class _Lines:
    """The lines of one description: appending stops once :data:`MAX_STRUCTURE_LINES` would be passed."""

    __slots__ = ("lines", "cut")

    def __init__(self, lines: list[str]) -> None:
        self.lines = lines
        self.cut = False

    def add(self, line: str) -> bool:
        """Append ``line``; ``False`` (and nothing appended) once the description is full."""
        if len(self.lines) >= MAX_STRUCTURE_LINES - 1:
            self.cut = True
            return False
        self.lines.append(line)
        return True

    def more(self, total: int, what: str, indent: str = "  ") -> None:
        """Say how many of ``total`` rows were left out, when :data:`MAX_DESCRIBED_ENTRIES` cut the table."""
        if total > MAX_DESCRIBED_ENTRIES:
            self.add(f"{indent}... {total - MAX_DESCRIBED_ENTRIES} more {what}")

    def done(self) -> list[str]:
        if self.cut:
            self.lines.append(f"... the rest is not shown (a description holds at most {MAX_STRUCTURE_LINES} lines)")
        return self.lines


def _joined(shown: Sequence[str], total: int) -> str:
    """The ``shown`` items (the first of ``total``) joined by commas, then ``... N more`` for the rest."""
    text = ", ".join(shown)
    if total > len(shown):
        text += f", ... {total - len(shown)} more"
    return text


def _place(base: int | None) -> Callable[[int], str]:
    """Format a position: as an address (plus its RVA) when ``base`` is known."""
    if base is None:
        return lambda value: f"{value:#x}"
    return lambda value: f"{base + value:#x} (RVA {value:#x})"


def describe_runtime_function(entry: RuntimeFunction | Arm64RuntimeFunction, image_base: int = 0) -> list[str]:
    """One ``.pdata`` entry (x64 or ARM64)."""
    where = f" at {image_base + entry.entry_rva:#x}" if entry.entry_rva is not None else ""
    if isinstance(entry, Arm64RuntimeFunction):
        if entry.xdata_rva is not None:
            return [f"RUNTIME_FUNCTION{where}: {image_base + entry.begin:#x}, .xdata at {image_base + entry.xdata_rva:#x}"]
        return [
            f"RUNTIME_FUNCTION{where}: {image_base + entry.begin:#x}-{image_base + entry.begin + (entry.packed_length or 0):#x}, "
            f"packed unwind data {entry.unwind_data:#010x} (flag {entry.flag}, no handler)"
        ]
    return [
        f"RUNTIME_FUNCTION{where}: {image_base + entry.begin:#x}-{image_base + entry.end:#x}, "
        f"UNWIND_INFO at {image_base + (entry.unwind_rva & ~1):#x}" + (" (indirect)" if entry.is_indirect else "")
    ]


def describe_unwind_chain(chain: Sequence[UnwindInfo], image_base: int | None = None) -> list[str]:
    where = _place(image_base)
    lines: list[str] = []
    for depth, info in enumerate(chain):
        lines.append(f"UNWIND_INFO at {where(info.offset)}" + (" (chained parent)" if depth else ""))
        lines += ["  " + line for line in info.describe(image_base)]
    return lines


def describe_arm64_xdata(xdata: Arm64XData, image_base: int | None = None) -> list[str]:
    where = _place(image_base)
    return [f".xdata at {where(xdata.offset)}"] + ["  " + line for line in xdata.describe(image_base)]


def describe_c_scope_table(records: Sequence[CScopeRecord], image_base: int = 0) -> list[str]:
    out = _Lines([f"{len(records)} scope record(s)"])
    for index, record in enumerate(records[:MAX_DESCRIBED_ENTRIES]):
        span = f"[{index}] {image_base + record.begin:#x}-{image_base + record.end:#x}"
        if record.is_finally:
            line = f"{span} __finally {image_base + record.handler:#x}"
        elif record.is_constant_filter:
            line = f"{span} __except(EXCEPTION_EXECUTE_HANDLER) -> {image_base + record.target:#x}"
        else:
            line = f"{span} __except(filter {image_base + record.handler:#x}) -> {image_base + record.target:#x}"
        out.add(line)
    out.more(len(records), "scope records", "")
    return out.done()


def describe_scope_entries(entries: Sequence[ScopeEntry], header: EH4Header | None = None) -> list[str]:
    lines = []
    if header is not None:
        gs = (
            f"GS cookie at frame{header.gs_cookie_offset:+#x} xor frame{header.gs_cookie_xor_offset:+#x}"
            if header.has_gs_cookie
            else "no GS cookie"
        )
        lines.append(
            f"{gs}; EH cookie at frame{header.eh_cookie_offset:+#x} xor frame{header.eh_cookie_xor_offset:+#x}"
        )
    lines.append(f"{len(entries)} try level(s)")
    out = _Lines(lines)
    for level, entry in enumerate(entries[:MAX_DESCRIBED_ENTRIES]):
        kind = "__finally" if entry.is_finally else f"__except filter {entry.filter_addr:#x}"
        out.add(f"[{level}] enclosing {entry.enclosing_level}: {kind} handler {entry.handler_addr:#x}")
    out.more(len(entries), "try levels", "")
    return out.done()


def describe_funcinfo(
    info: FuncInfo, image_base: int = 0, position_base: int | None = None, *, function_relative: bool = False
) -> list[str]:
    """``image_base`` is added to table pointers (RVAs on x64, 0 for x86 VAs); ``position_base`` locates ``info.offset``.

    ``function_relative`` is for a FuncInfo4 decoded without knowing its
    function: its IP-to-state entries and catch continuations are offsets from
    the (unknown) function start and are shown as ``+offset``, not as addresses.
    Continuations of a handler with ``HT4_CONT_IS_RVA`` set are image RVAs and
    are always shown as addresses.
    """
    at = f"{info.offset:#x}" if position_base is None else f"{position_base + info.offset:#x}"

    def code(value: int) -> str:
        return f"+{value:#x}" if function_relative else f"{image_base + value:#x}"

    if info.version == 4:
        start = "function start unknown" if function_relative else f"function start {image_base + info.function_start:#x}"
        lines = [f"FuncInfo4 at {at}, header {info.header or 0:#04x}, {start}"]
        if info.is_catch_funclet:
            lines.append(f"catch funclet, frame offset {info.frame_offset:#x}")
        if info.segments:
            lines.append(
                "separated code segments: "
                + ", ".join(f"{image_base + s:#x} -> IP map {image_base + m:#x}" for s, m in info.segments)
            )
    else:
        lines = [f"FuncInfo at {at}, magic {info.magic:#010x}, {'x64' if info.x64 else 'x86'}"]
        if info.eh_flags is not None:
            lines.append(f"EH flags {info.eh_flags:#x}")
    lines.append(f"{info.max_state} state(s), /EHs: {'yes' if info.ehs else 'no'}, noexcept: {'yes' if info.noexcept else 'no'}")
    out = _Lines(lines)
    for state, entry in enumerate(info.unwind_map[:MAX_DESCRIBED_ENTRIES]):
        if entry.action:
            kind = _UW4_KINDS.get(entry.kind or 0, "unwind action")
            action = f"{kind} {image_base + entry.action:#x}"
        else:
            action = "no action"
        extra = "" if entry.object_offset is None else f", object at frame{entry.object_offset:+#x}"
        out.add(f"  state {state} -> {entry.to_state}: {action}{extra}")  # the first rows: always within the line cap
    out.more(len(info.unwind_map), "states")
    for index, block in enumerate(info.try_blocks[:MAX_DESCRIBED_ENTRIES]):
        if not out.add(f"try block {index}: states {block.try_low}-{block.try_high}, catches up to {block.catch_high}"):
            break
        for handler in block.handlers[:MAX_DESCRIBED_ENTRIES]:
            if handler.is_catch_all:
                kind = "catch (...)"
            else:
                kind = f"catch ({catch_declarator(pretty_rtti_name(handler.type_rtti_name), handler.adjectives)})"
            details = [f"adjectives {handler.adjectives:#x}", f"object {handler.catch_obj_offset:#x}"]
            if handler.frame_offset is not None:
                details.append(f"frame {handler.frame_offset:#x}")
            if handler.continuations:
                # HT4_CONT_IS_RVA continuations are image RVAs, not function offsets,
                # so they are addresses even when the function start is unknown.
                if handler.header is not None and handler.header & HT4_CONT_IS_RVA:
                    shown = [f"{image_base + c:#x}" for c in handler.continuations]
                else:
                    shown = [code(c) for c in handler.continuations]
                details.append("continues at " + ", ".join(shown))
            if not out.add(f"    {kind} -> {image_base + handler.handler_addr:#x} ({', '.join(details)})"):
                break
        out.more(len(block.handlers), "catch handlers", "    ")
    out.more(len(info.try_blocks), "try blocks", "")
    if info.ip_to_state:
        out.add(f"{len(info.ip_to_state)} IP-to-state entries")
        for entry in info.ip_to_state[:MAX_DESCRIBED_ENTRIES]:
            if not out.add(f"  {code(entry.ip)}: state {entry.state}"):
                break
        out.more(len(info.ip_to_state), "IP-to-state entries")
    return out.done()


def describe_cie(cie: CIE, data_addr: int = 0) -> list[str]:
    lines = [
        f"CIE at {data_addr + cie.offset:#x}: version {cie.version}, augmentation {cie.augmentation!r}",
        f"  code align {cie.code_align}, data align {cie.data_align}, return register {cie.return_reg}",
        f"  FDE encoding {describe_encoding(cie.fde_encoding)}, LSDA encoding {describe_encoding(cie.lsda_encoding)}",
    ]
    if cie.personality is not None:
        lines.append(f"  personality {cie.personality:#x} ({describe_encoding(cie.personality_encoding)})")
    if cie.signal_frame:
        lines.append("  signal frame")
    return lines


def describe_fde(fde: FDE, data_addr: int = 0) -> list[str]:
    lines = [f"FDE at {data_addr + fde.offset:#x}: {fde.initial_loc:#x}-{fde.end_loc:#x}"]
    lines.append(f"  LSDA {fde.lsda_ptr:#x}" if fde.lsda_ptr is not None else "  no LSDA")
    return lines + describe_cie(fde.cie, data_addr)


def describe_eh_frame_hdr(hdr: EhFrameHdr, address: int = 0) -> list[str]:
    lines = [f".eh_frame_hdr at {address:#x}: version {hdr.version}, .eh_frame at {hdr.eh_frame_ptr:#x}, {hdr.fde_count} FDE(s)"]
    lines += [f"  {location:#x}: FDE at {fde:#x}" for location, fde in hdr.table[:64]]
    if len(hdr.table) > 64:
        lines.append(f"  ... {len(hdr.table) - 64} more")
    return lines


def describe_exidx(entry: ExidxEntry, extab: ExtabEntry | None = None) -> list[str]:
    mode = " (Thumb)" if entry.thumb else ""
    end = f"-{entry.function_end:#x}" if entry.function_end is not None else ""
    lines = [f".ARM.exidx entry at {entry.entry_addr:#x}: function {entry.function:#x}{end}{mode}"]
    if entry.kind == "cantunwind":
        lines.append("  EXIDX_CANTUNWIND")
    elif entry.kind == "inline":
        lines.append(f"  inline compact model entry, __aeabi_unwind_cpp_pr{entry.personality_index}")
    else:
        lines.append(f"  .ARM.extab entry at {entry.extab_addr:#x}")
    if extab is not None:
        if extab.model == "generic":
            lines.append(f"  generic model, personality {extab.personality:#x}, {extab.opcode_words} opcode word(s)")
            lines.append(f"  LSDA at {extab.lsda_addr:#x}")
        else:
            lines.append(
                f"  compact model __aeabi_unwind_cpp_pr{extab.personality_index}, {extab.opcode_words} opcode word(s), "
                f"descriptors at {extab.lsda_addr:#x}"
            )
    return lines


def describe_lsda(lsda: LSDA, data_addr: int = 0) -> list[str]:
    lines = [
        f"LSDA at {data_addr + lsda.offset:#x}: region start {lsda.region_start:#x}, LPStart {lsda.lpstart:#x}",
        f"  call sites {describe_encoding(lsda.call_site_encoding)}, types "
        + ("R_ARM_TARGET2 " + lsda.ttype_target2 if lsda.ttype_target2 else describe_encoding(lsda.ttype_encoding)),
    ]
    out = _Lines(lines)
    for index, site in enumerate(lsda.call_sites[:MAX_DESCRIBED_ENTRIES]):
        pad = f"landing pad {site.landing_pad_addr:#x}" if site.landing_pad_addr is not None else "no landing pad"
        if not out.add(f"  [{index}] {site.start_addr:#x}-{site.end_addr:#x} {pad}, action {site.action_idx}"):
            break
        actions = lsda.actions_for(site)
        for action in actions[:MAX_DESCRIBED_ENTRIES]:
            if action.type_filter > 0:
                value = lsda.type_entry(action.type_filter)
                what = "catch (...)" if value == 0 else f"catch type {value:#x}" if value is not None else "catch ?"
            elif action.type_filter < 0:
                spec = lsda.spec_types(action.type_filter)
                allowed = _joined([f"{value:#x}" for value in spec[:MAX_SPEC_SHOWN]], len(spec))
                what = f"exception specification {action.type_filter}: throw({allowed})"
            else:
                what = "cleanup"
            if not out.add(f"      filter {action.type_filter}: {what}"):
                break
        out.more(len(actions), "actions", "      ")
    out.more(len(lsda.call_sites), "call sites")
    if lsda.type_table:
        shown = [f"{index}={value:#x}" for index, value in enumerate(lsda.type_table[:MAX_DESCRIBED_ENTRIES], 1)]
        out.add("  type table: " + _joined(shown, len(lsda.type_table)))
    return out.done()
