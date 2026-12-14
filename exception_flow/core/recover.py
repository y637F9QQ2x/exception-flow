"""Turn parsed exception metadata into :class:`~.models.TryRegion` lists.

Also holds the small, pure helpers the adapter uses to recognise handler
routines by name and to pick immediate operands out of x86 code.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator, Mapping, Sequence

from .cxx_eh import UW4_NO_UW, FuncInfo, IPStateEntry, TryBlockMap
from .demangle import catch_declarator, pretty_rtti_name
from .eh_frame import LSDA
from .errors import ParseError
from .flow import chain_runs
from .models import MAX_DETAIL_ITEMS, MAX_TYPE_NAME, Handler, TryRegion
from .seh_x86 import ScopeEntry
from .unwind_x64 import CScopeRecord

__all__ = [
    "GCC_COMPATIBLE_PERSONALITIES",
    "INCOMPATIBLE_PERSONALITIES",
    "MAX_FUNCINFO_HANDLER_REFS",
    "MAX_FUNCINFO_RANGES",
    "MAX_LSDA_HANDLERS",
    "MAX_X86_SITES",
    "SCAN_WINDOW",
    "X86Site",
    "branch_target",
    "branch_target_arm64",
    "classify_handler_name",
    "classify_personality",
    "classify_x86_handler_name",
    "function_starts",
    "imm32_before",
    "immediate_sites",
    "normalize_symbol_name",
    "pretty_rtti_name",
    "regions_from_c_scope_table",
    "regions_from_funcinfo",
    "regions_from_lsda",
    "regions_from_scope_entries",
    "regions_from_unwind_map",
    "scan_x86_sites",
    "state_ranges",
    "stub_owner",
    "summarize",
    "try_block_handlers",
    "windowed_matches",
]

MAX_LSDA_HANDLERS = 0x40000
"""Most handlers plus exception-specification entries the regions of one LSDA may hold."""
MAX_X86_SITES = 0x40000
MAX_FUNCINFO_RANGES = 0x40000
"""Most state runs the try blocks (or unwind/scope chains) of one table may cover in total."""
MAX_FUNCINFO_HANDLER_REFS = 0x40000
"""Most handler entries the regions of one FuncInfo may hold in total (each run of a try block repeats its handlers)."""
SCAN_WINDOW = 1 << 20
"""Bytes searched per regular-expression call (see :func:`windowed_matches`)."""

# Each lookahead's reach is its longest possible match minus one (see windowed_matches).
_PUSH_CALL = re.compile(rb"(?=\x68(.{4})\xe8(.{4}))", re.DOTALL)
_PUSH_CALL_REACH = 9  # 10 bytes
_PUSH_PUSH = re.compile(rb"(?=\x68(.{4})\x68(.{4}))", re.DOTALL)
_PUSH_PUSH_REACH = 9  # 10 bytes
_MOV_JMP = re.compile(rb"(?=\xb8(.{4})(?:\xe9(.{4})|\xeb(.)|\xff\x25(.{4})))", re.DOTALL)
_MOV_JMP_REACH = 10  # at most 11 bytes: b8 imm32 ff25 imm32
_IMMEDIATE = re.compile(rb"(?=[\x68\xb8](.{4}))", re.DOTALL)
_IMMEDIATE_REACH = 4  # 5 bytes
_FS0_ACCESS = (b"\x64\xa1\x00\x00\x00\x00", b"\x64\xff\x35\x00\x00\x00\x00")
_MAX_ADDRESS = 0xFFFFFFFFFFFFFFFF


@dataclass(frozen=True)
class X86Site:
    """An instruction that hands an EH table to a 32-bit handler.

    ``site`` is the address of the ``push imm32``/``mov eax, imm32`` and
    ``table`` its immediate (scope table or FuncInfo address).  ``kind`` is
    ``eh3``, ``eh4``, ``cxx3`` or ``seh`` (a scope table whose routine is not
    known yet: the caller decides EH3 or EH4 from the table); ``handler`` is
    the routine or helper the table is passed to, when known.
    """

    kind: str
    site: int
    table: int
    handler: int | None = field(default=None, compare=False)


def _u32(raw: bytes) -> int:
    return int.from_bytes(raw, "little")


def _s32(raw: bytes) -> int:
    return int.from_bytes(raw, "little", signed=True)


def windowed_matches(
    pattern: re.Pattern[bytes],
    code: bytes,
    reach: int,
    *,
    window: int | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Iterator[re.Match[bytes]]:
    """The matches of ``pattern.finditer(code)``, searched one window at a time.

    One ``finditer`` call over a large buffer holds the interpreter lock until
    its next match, which can be at the end of the buffer.  Each window
    ``[position, stop)`` is searched in ``code[position:stop + reach]``, and a
    match that starts at ``stop`` or later is left to the next window.  With
    ``reach`` = the longest possible match minus one, every match that starts
    inside a window is complete in its search range, so the result is exactly
    that of one scan over ``code``.  ``window`` defaults to :data:`SCAN_WINDOW`
    (read at call time); ``cancelled()`` is asked after every window and ends
    the scan early when it returns true.
    """
    size = len(code)
    step = SCAN_WINDOW if window is None else window
    if step <= 0:
        raise ValueError("the scan window must be positive")
    for position in range(0, size, step):
        stop = min(size, position + step)
        for match in pattern.finditer(code, position, min(size, stop + reach)):
            if match.start() >= stop:
                break
            yield match
        if cancelled is not None and cancelled():
            return


def scan_x86_sites(
    code: bytes,
    code_addr: int,
    targets: Mapping[int, str],
    *,
    max_sites: int = MAX_X86_SITES,
    candidates: Iterable[int] = (),
    funcinfo_at: Callable[[int], bool] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> list[X86Site]:
    """Find the instructions that pass EH tables to handler routines.

    ``targets`` maps handler/helper addresses (and import slots) to the kinds
    returned by :func:`classify_x86_handler_name`; ``candidates`` are routines
    known to be SEH handlers of an undetermined kind (SafeSEH entries, helpers
    found by their code); ``funcinfo_at(address)`` says whether a ``FuncInfo``
    magic number is stored there.  Recognised sequences:

    * ``push table; call helper`` (``68 imm32 E8 rel32``) for ``__SEH_prolog4[_GS]``/``__SEH_prolog``;
    * ``push table; push handler`` (``68 imm32 68 imm32``), the handler known or a
      candidate, or followed by an ``fs:[0]`` access that installs it;
    * ``mov eax, FuncInfo`` followed by ``jmp rel32``, ``jmp rel8`` or ``jmp [slot]``
      to ``__CxxFrameHandler3`` - or to anything when ``funcinfo_at`` confirms the
      FuncInfo magic number.

    The code is searched in windows (:func:`windowed_matches`); ``cancelled()``
    is asked after each one and stops the scan early (the result is then partial).
    """
    found: dict[tuple[str, int, int], X86Site] = {}
    maybe = set(candidates)

    def add(kind: str, site: int, table: int, handler: int | None) -> None:
        found.setdefault((kind, site, table), X86Site(kind, site, table, handler))

    for match in windowed_matches(_PUSH_CALL, code, _PUSH_CALL_REACH, cancelled=cancelled):
        target = (code_addr + match.start() + 10 + _s32(match.group(2))) & 0xFFFFFFFF
        kind = targets.get(target)
        if kind in ("eh3", "eh4"):
            add(kind, code_addr + match.start(), _u32(match.group(1)), target)
        elif target in maybe:
            add("seh", code_addr + match.start(), _u32(match.group(1)), target)
        if len(found) > max_sites:
            break
    for match in windowed_matches(_PUSH_PUSH, code, _PUSH_PUSH_REACH, cancelled=cancelled):
        handler = _u32(match.group(2))
        kind = targets.get(handler)
        site = code_addr + match.start()
        if kind in ("eh3", "eh4"):
            add(kind, site, _u32(match.group(1)), handler)
        elif handler in maybe or code[match.start() + 10 : match.start() + 17].startswith(_FS0_ACCESS):
            add("seh", site, _u32(match.group(1)), handler)
        if len(found) > max_sites:
            break
    for match in windowed_matches(_MOV_JMP, code, _MOV_JMP_REACH, cancelled=cancelled):
        start = match.start()
        if match.group(2) is not None:
            target = (code_addr + start + 10 + _s32(match.group(2))) & 0xFFFFFFFF
        elif match.group(3) is not None:
            target = (code_addr + start + 7 + int.from_bytes(match.group(3), "little", signed=True)) & 0xFFFFFFFF
        else:
            target = _u32(match.group(4))  # the import slot
        info = _u32(match.group(1))
        if targets.get(target) == "cxx3" or (funcinfo_at is not None and funcinfo_at(info)):
            add("cxx3", code_addr + start, info, target)
        if len(found) > max_sites:
            break
    return sorted(found.values(), key=lambda site: (site.site, site.kind, site.table))[:max_sites]


def immediate_sites(
    code: bytes,
    code_addr: int,
    wanted: Iterable[int] | None = None,
    *,
    accept: Callable[[int], bool] | None = None,
    cancelled: Callable[[], bool] | None = None,
    stub_reach: int | None = None,
) -> dict[int, list[int]]:
    """Addresses of ``push imm32``/``mov eax, imm32`` instructions, keyed by immediate.

    With ``wanted``, only those immediates are collected; ``accept(value)``
    selects them without building a set (with both, a value must pass both).
    The code is searched in windows; ``cancelled()`` ends the scan early.

    With ``stub_reach`` (the ``max_back`` of :func:`stub_owner`), each value
    keeps only the users :func:`stub_owner` can pick: the lowest one, those in
    ``[value, value + stub_reach]`` and the lowest one above that range, so a
    code segment full of matching bytes cannot grow the lists without bound.
    """
    keep = None if wanted is None else set(wanted)
    sites: dict[int, list[int]] = {}
    lowest: dict[int, int] = {}
    beyond: dict[int, int] = {}
    for match in windowed_matches(_IMMEDIATE, code, _IMMEDIATE_REACH, cancelled=cancelled):
        value = _u32(match.group(1))
        if keep is not None and value not in keep:
            continue
        if accept is not None and not accept(value):
            continue
        user = code_addr + match.start()
        if stub_reach is None or value <= user <= value + stub_reach:
            sites.setdefault(value, []).append(user)
            continue
        if user < value:
            lowest[value] = min(user, lowest.get(value, user))
        else:
            beyond[value] = min(user, beyond.get(value, user))
    for extra in (lowest, beyond):
        for value, user in extra.items():
            sites.setdefault(value, []).append(user)
    return sites


def stub_owner(sites: Mapping[int, list[int]], stub_site: int, max_back: int = 96) -> int | None:
    """Site of the instruction that references the ``__ehhandler$`` stub ending at ``stub_site``.

    x86 C++ functions register a small stub that loads their FuncInfo; the stub
    starts at most ``max_back`` bytes before the ``mov eax, FuncInfo``.  The
    nearest start whose address is used as an immediate elsewhere wins.
    """
    for back in range(0, max_back + 1):
        users = sites.get(stub_site - back)
        if users:
            outside = [user for user in users if not stub_site - back <= user <= stub_site]
            if outside:
                return min(outside)
    return None


_STDCALL_SUFFIX = re.compile(r"@\d+$")
_PREFIXES = ("j_", "__imp_", "_imp_", "imp_")


def normalize_symbol_name(name: str | None) -> str:
    """Lower-case a symbol name without thunk/import prefixes, underscores or ``@N``."""
    if not name:
        return ""
    text = name.strip()
    changed = True
    while changed:
        changed = False
        for prefix in _PREFIXES:
            if text.startswith(prefix):
                text = text[len(prefix) :]
                changed = True
        stripped = text.lstrip("_")
        if stripped != text:
            text = stripped
            changed = True
    return _STDCALL_SUFFIX.sub("", text).lower()


_GNU_SEH_NAMES = frozenset({
    "gxx_personality_seh0", "gcc_personality_seh0", "gcc_specific_handler", "rust_eh_personality",
    "gnat_personality_seh0", "gdc_personality_seh0", "objc_personality_seh0", "gnu_objc_personality_seh0",
})  # fmt: skip

GCC_COMPATIBLE_PERSONALITIES = frozenset({
    "gxx_personality_v0", "gcc_personality_v0", "objc_personality_v0", "gnu_objc_personality_v0",
    "gxx_personality_seh0", "gcc_personality_seh0", "rust_eh_personality", "gnat_personality_v0",
    "gdc_personality_v0", "gccgo_personality_v0", "d_eh_personality", "objc_personality_seh0",
})  # fmt: skip
"""Personality routines (normalised) that read the GCC/Itanium LSDA layout."""

INCOMPATIBLE_PERSONALITIES = frozenset({
    "dmd_personality_v0", "gxx_personality_sj0", "gcc_personality_sj0", "objc_personality_sj0",
})  # fmt: skip
"""Personality routines whose language data is not a GCC LSDA (DMD, SjLj call-site tables)."""


def classify_personality(name: str | None) -> str:
    """``gcc`` (reads a GCC LSDA), ``incompatible`` or ``unknown`` for a personality routine name."""
    base = normalize_symbol_name(name)
    for prefix in ("dw.ref.", ".refptr.", "refptr."):
        if base.startswith(prefix):
            base = normalize_symbol_name(base[len(prefix) :])
    if base in GCC_COMPATIBLE_PERSONALITIES:
        return "gcc"
    if base in INCOMPATIBLE_PERSONALITIES:
        return "incompatible"
    return "unknown"


def classify_handler_name(name: str | None) -> str:
    """Language handler kind of an x64/ARM64 handler routine.

    ``seh`` (``__C_specific_handler``, ``__GSHandlerCheck_SEH``: data is a scope
    table), ``cxx3`` (``__CxxFrameHandler3``/``2``, ``__GSHandlerCheck_EH``: data
    is a FuncInfo RVA), ``cxx4`` (``__CxxFrameHandler4``,
    ``__GSHandlerCheck_EH4``: data is a FuncInfo4 RVA), ``gnu-seh``
    (``__gxx_personality_seh0`` and the other MinGW/windows-gnu personalities:
    data is a GCC LSDA), ``gs`` (``__GSHandlerCheck``) or ``unknown``.
    """
    base = normalize_symbol_name(name)
    if base in ("c_specific_handler", "c_specific_handler_noexcept", "gshandlercheck_seh", "gshandlercheck_seh_noexcept"):
        return "seh"
    if base in ("cxxframehandler4", "gshandlercheck_eh4"):
        return "cxx4"
    if base in ("cxxframehandler3", "cxxframehandler2", "cxxframehandler", "gshandlercheck_eh"):
        return "cxx3"
    if base in _GNU_SEH_NAMES:
        return "gnu-seh"
    if base == "gshandlercheck":
        return "gs"
    return "unknown"


def classify_x86_handler_name(name: str | None) -> str:
    """Kind of a 32-bit handler routine or prolog helper.

    ``eh3`` (``_except_handler3``, VC7 ``__SEH_prolog``), ``eh4``
    (``_except_handler4``, ``__SEH_prolog4[_GS]``), ``cxx3``
    (``__CxxFrameHandler3``), ``eh4_common`` (``_except_handler4_common``, the
    dynamic-CRT routine that the local ``_except_handler4`` stub calls - the
    stub, not this routine, is what functions register) or ``unknown``.
    """
    base = normalize_symbol_name(name)
    if base in ("except_handler3", "seh_prolog"):
        return "eh3"
    if base in ("except_handler4", "seh_prolog4", "seh_prolog4_gs"):
        return "eh4"
    if base in ("cxxframehandler3", "cxxframehandler2", "cxxframehandler"):
        return "cxx3"
    if base == "except_handler4_common":
        return "eh4_common"
    return "unknown"


def imm32_before(code: bytes, ref_offset: int, opcodes: bytes = b"\x68") -> int | None:
    """The imm32 of a ``push imm32`` (or other one-byte-opcode ``op imm32``) ending at ``ref_offset``."""
    if not 5 <= ref_offset <= len(code):
        return None
    if code[ref_offset - 5] not in opcodes:
        return None
    return int.from_bytes(code[ref_offset - 4 : ref_offset], "little")


def branch_target(code: bytes, address: int, x64: bool) -> tuple[str, int] | None:
    """Decode a thunk at ``address``: ``("slot", ptr)`` for ``jmp [mem]``, ``("jump", target)`` for ``jmp rel``."""
    if len(code) >= 6 and code[0] == 0xFF and code[1] == 0x25:
        value = int.from_bytes(code[2:6], "little", signed=x64)
        return ("slot", (address + 6 + value) & 0xFFFFFFFFFFFFFFFF if x64 else value & 0xFFFFFFFF)
    if len(code) >= 7 and code[0] == 0x48 and code[1] == 0xFF and code[2] == 0x25 and x64:
        value = int.from_bytes(code[3:7], "little", signed=True)
        return ("slot", (address + 7 + value) & 0xFFFFFFFFFFFFFFFF)
    mask = 0xFFFFFFFFFFFFFFFF if x64 else 0xFFFFFFFF
    if len(code) >= 5 and code[0] == 0xE9:
        return ("jump", (address + 5 + int.from_bytes(code[1:5], "little", signed=True)) & mask)
    if len(code) >= 2 and code[0] == 0xEB:
        return ("jump", (address + 2 + int.from_bytes(code[1:2], "little", signed=True)) & mask)
    return None


def _sign_extend(value: int, bits: int) -> int:
    return value - (1 << bits) if value & (1 << (bits - 1)) else value


def branch_target_arm64(code: bytes, address: int) -> tuple[str, int] | None:
    """Decode an ARM64 thunk: ``b target`` or ``adrp xN, page; ldr xN, [xN, #off]; br xN``."""
    if len(code) < 4:
        return None
    first = int.from_bytes(code[0:4], "little")
    mask = 0xFFFFFFFFFFFFFFFF
    if first & 0xFC000000 == 0x14000000:
        return ("jump", (address + 4 * _sign_extend(first & 0x3FFFFFF, 26)) & mask)
    if len(code) < 12 or first & 0x9F000000 != 0x90000000:
        return None
    second = int.from_bytes(code[4:8], "little")
    third = int.from_bytes(code[8:12], "little")
    register = first & 0x1F
    if second & 0xFFC00000 != 0xF9400000 or (second >> 5) & 0x1F != register or second & 0x1F != register:
        return None
    if third & 0xFFFFFC1F != 0xD61F0000 or (third >> 5) & 0x1F != register:
        return None
    immediate = _sign_extend(((first >> 5) & 0x7FFFF) << 2 | (first >> 29) & 0x3, 21) << 12
    page = ((address & ~0xFFF) + immediate) & mask
    return ("slot", (page + ((second >> 10) & 0xFFF) * 8) & mask)


# ------------------------------------------------------------------ regions


def _cut(name: str) -> str:
    """``name``, cut to :data:`~.models.MAX_TYPE_NAME` characters (ending in ``...``) when it is longer."""
    return name if len(name) <= MAX_TYPE_NAME else name[: MAX_TYPE_NAME - 3] + "..."


def _bounded_name(name: str | None) -> str | None:
    return None if name is None else _cut(name)


def _spec_names(values: Sequence[int], name_of: Callable[[int], str | None]) -> tuple[str, ...]:
    """The types of an exception specification, at most :data:`~.models.MAX_DETAIL_ITEMS` entries.

    A longer specification keeps its first entries and ends with ``... N more``.
    """

    def named(value: int) -> str:
        return _cut(name_of(value) or f"{value:#x}")

    if len(values) <= MAX_DETAIL_ITEMS:
        return tuple(named(value) for value in values)
    keep = MAX_DETAIL_ITEMS - 1
    return tuple(named(value) for value in values[:keep]) + (f"... {len(values) - keep} more",)


class _RunGroups:
    """State runs grouped by state once, so the runs of any set of states are found without a full scan."""

    def __init__(self, runs: Iterable[tuple[int, int, int]]) -> None:
        self.by_state: dict[int, list[tuple[int, int, int]]] = {}
        for run in runs:
            self.by_state.setdefault(run[2], []).append(run)
        self.states = sorted(self.by_state)
        self.prefix = [0]
        for state in self.states:
            self.prefix.append(self.prefix[-1] + len(self.by_state[state]))

    def span(self, low: int, high: int) -> tuple[int, int]:
        """``(lo, hi)``: ``states[lo:hi]`` are the states in ``[low, high]``."""
        lo = bisect.bisect_left(self.states, low)
        return lo, max(lo, bisect.bisect_right(self.states, high))

    def span_count(self, span: tuple[int, int]) -> int:
        return self.prefix[span[1]] - self.prefix[span[0]]

    def count(self, states: Iterable[int]) -> int:
        return sum(len(self.by_state[state]) for state in states)

    def runs_of(self, states: Iterable[int]) -> list[tuple[int, int, int]]:
        return [run for state in states for run in self.by_state[state]]


def _ranges(groups: _RunGroups, states: Iterable[int]) -> list[tuple[int, int]]:
    """:func:`.flow.chain_runs` over the runs of ``states`` only."""
    selected = groups.runs_of(states)
    return chain_runs(selected, lambda _state: True) if selected else []


def _check_work(total: int, what: str) -> None:
    if total > MAX_FUNCINFO_RANGES:
        raise ParseError(f"{what} cover more than {MAX_FUNCINFO_RANGES} state runs")


def _covering_states(
    groups: _RunGroups, count: int, chain: Callable[[int], set[int]], what: str
) -> dict[int, list[int]]:
    """For each table entry ``s``, the run states ``c`` (``0 <= c < count``) whose ``chain(c)`` holds ``s``.

    Chains are built only for the states the runs use, and their total length is capped.
    """
    covering: dict[int, list[int]] = {}
    work = 0
    for state in groups.states:
        if not 0 <= state < count:
            continue
        members = chain(state)
        work += len(members)
        if work > MAX_FUNCINFO_RANGES:
            raise ParseError(f"{what} hold more than {MAX_FUNCINFO_RANGES} entries in total")
        for member in members:
            covering.setdefault(member, []).append(state)
    return covering


def regions_from_c_scope_table(
    records: Sequence[CScopeRecord], image_base: int, function_addr: int | None = None, source: str = "x64-seh"
) -> list[TryRegion]:
    """One region per ``__C_specific_handler`` scope record; ``state`` is the record index."""
    regions = []
    for index, record in enumerate(records):
        if record.is_finally:
            handler = Handler(image_base + record.handler, "finally")
        else:
            filter_addr = None if record.filter_rva is None else image_base + record.filter_rva
            handler = Handler(image_base + record.target, "except", None, filter_addr)
        regions.append(TryRegion(image_base + record.begin, image_base + record.end, [handler], source, function_addr, index))
    return regions


def _scope_chain(entries: Sequence[ScopeEntry], level: int) -> set[int]:
    """``level`` and every level that encloses it."""
    chain: set[int] = set()
    current = level
    while 0 <= current < len(entries) and current not in chain:
        chain.add(current)
        current = entries[current].enclosing_level
    return chain


def regions_from_scope_entries(
    entries: Sequence[ScopeEntry],
    function_start: int,
    function_end: int,
    source: str,
    *,
    runs: Sequence[tuple[int, int, int]] | None = None,
    function_addr: int | None = None,
    unattributed: bool = False,
) -> list[TryRegion]:
    """Regions of an x86 scope table.

    x86 tables carry no address ranges.  With ``runs`` (the try-level runs of
    the owning function, see :func:`.flow.propagate_states`) each level gets
    the code where it or a level it encloses is active, as nested scope chains
    work.  Without them - or for a level the code never enters - the level is
    attributed to the whole function and flagged ``approximate``;
    ``unattributed`` tables get the empty range of the instruction using them.
    Raises :class:`ParseError` when the levels would cover more than
    :data:`MAX_FUNCINFO_RANGES` runs in total.
    """
    owner = function_start if function_addr is None else function_addr
    groups = _RunGroups(runs or [])
    covering: dict[int, list[int]] = {}
    if runs and not unattributed:
        covering = _covering_states(groups, len(entries), lambda state: _scope_chain(entries, state), "x86 scope chains")
        _check_work(sum(groups.count(covering.get(level, ())) for level in range(len(entries))), "x86 try levels")
    regions = []
    for level, entry in enumerate(entries):
        if entry.is_finally:
            handler = Handler(entry.handler_addr, "finally")
        else:
            handler = Handler(entry.handler_addr, "except", None, entry.filter_addr)
        enclosing = entry.enclosing_level if 0 <= entry.enclosing_level < len(entries) else None
        if unattributed:
            regions.append(TryRegion(function_start, function_start, [handler], source, None, level,
                                     flags=("unattributed",), enclosing=enclosing))  # fmt: skip
            continue
        ranges = _ranges(groups, covering.get(level, ())) if runs else []
        if not ranges:
            regions.append(TryRegion(function_start, function_end, [handler], source, owner, level, flags=("approximate",),
                                     enclosing=enclosing))  # fmt: skip
            continue
        for start, end in ranges:
            regions.append(TryRegion(start, end, [handler], source, owner, level, enclosing=enclosing))
    return regions


def state_ranges(
    entries: Sequence[IPStateEntry], chunk_end: Callable[[int], int | None] | None = None
) -> list[tuple[int, int, int]]:
    """``(start, end, state)`` runs of an IP-to-state map (RVAs).

    Each entry lasts until the next one; a run is also cut at the end of the
    code chunk (function or funclet) containing its start when ``chunk_end``
    knows it.  The last entry needs ``chunk_end`` to get an end.
    """
    ordered = sorted(entries, key=lambda entry: entry.ip)
    runs = []
    for index, entry in enumerate(ordered):
        following = ordered[index + 1].ip if index + 1 < len(ordered) else None
        if following is not None and following <= entry.ip:
            continue  # a later entry for the same address wins
        limit = chunk_end(entry.ip) if chunk_end is not None else None
        candidates = [value for value in (following, limit) if value is not None and value > entry.ip]
        if not candidates:
            continue
        runs.append((entry.ip, min(candidates), entry.state))
    return runs


def try_block_handlers(
    block: TryBlockMap,
    image_base: int,
    type_namer: Callable[[str | None], str | None] = pretty_rtti_name,
    *,
    declarators: dict[tuple[str | None, int], str | None] | None = None,
) -> list[Handler]:
    """The catch clauses of a try block, with declarators, catch-object offsets and continuations.

    ``declarators`` (shared by the try blocks of one table) memoises the
    declarator of each ``(type name, adjectives)``, so handlers that catch the
    same type share one string.
    """
    names = {} if declarators is None else declarators
    handlers = []
    for item in block.handlers:
        address = image_base + item.handler_addr
        details = {
            "object_offset": item.catch_obj_offset or None,
            "frame_offset": item.frame_offset,
            "continuations": tuple(image_base + value for value in item.continuations),
        }
        if item.is_catch_all:
            handlers.append(Handler(address, "catch_all", **details))  # type: ignore[arg-type]
        else:
            key = (item.type_rtti_name, item.adjectives & 0x0B)  # the const, volatile and reference bits
            if key not in names:
                names[key] = _bounded_name(catch_declarator(type_namer(item.type_rtti_name), item.adjectives))
            handlers.append(Handler(address, "catch", names[key], **details))  # type: ignore[arg-type]
    return handlers


def _funcinfo_flags(info: FuncInfo) -> tuple[str, ...]:
    return tuple(flag for flag, on in (("ehs", info.ehs), ("noexcept", info.noexcept)) if on)


def _funcinfo_runs(
    info: FuncInfo,
    chunk_end: Callable[[int], int | None] | None,
    state_runs: Sequence[tuple[int, int, int]] | None,
    image_base: int,
) -> list[tuple[int, int, int]]:
    if info.ip_to_state:
        return [(image_base + start, image_base + end, state) for start, end, state in state_ranges(info.ip_to_state, chunk_end)]
    return list(state_runs or [])


def regions_from_funcinfo(
    info: FuncInfo,
    *,
    image_base: int = 0,
    function_addr: int | None = None,
    function_range: tuple[int, int] | None = None,
    chunk_end: Callable[[int], int | None] | None = None,
    state_runs: Sequence[tuple[int, int, int]] | None = None,
    type_namer: Callable[[str | None], str | None] = pretty_rtti_name,
) -> list[TryRegion]:
    """Regions of a C++ FuncInfo.

    With an IP-to-state map (x64, ARM64) - or ``state_runs`` recovered from
    the code (x86, virtual addresses) - each try block yields one region per
    contiguous run of code whose state is in ``[try_low, try_high]``.  Without
    either, each try block is attributed to ``function_range`` and flagged
    ``approximate``.  ``state`` is the block's ``try_low``.  Handler and type
    addresses are RVAs on x64, so ``image_base`` is added; pass 0 for x86
    virtual addresses.  Raises :class:`ParseError` when the try blocks would
    cover more than :data:`MAX_FUNCINFO_RANGES` runs, or their regions would
    hold more than :data:`MAX_FUNCINFO_HANDLER_REFS` handler entries, in total.
    """
    source = "msvc-fh4" if info.version == 4 else "msvc-fh3"
    flags = _funcinfo_flags(info)
    regions: list[TryRegion] = []
    runs = _funcinfo_runs(info, chunk_end, state_runs, image_base)
    groups = _RunGroups(runs)
    spans = [groups.span(block.try_low, block.try_high) for block in info.try_blocks]
    total = 0
    refs = 0
    for block, span in zip(info.try_blocks, spans):  # count first: nothing is built for a table that covers too much
        count = groups.span_count(span)
        total += count
        _check_work(total, "FuncInfo try blocks")
        refs += max(count, 1) * max(len(block.handlers), 1)
        if refs > MAX_FUNCINFO_HANDLER_REFS:
            raise ParseError(f"FuncInfo try blocks hold more than {MAX_FUNCINFO_HANDLER_REFS} handler entries in total")
    declarators: dict[tuple[str | None, int], str | None] = {}
    for block, (lo, hi) in zip(info.try_blocks, spans):
        handlers = try_block_handlers(block, image_base, type_namer, declarators=declarators)
        ranges = _ranges(groups, groups.states[lo:hi]) if runs else []
        if ranges:
            for start, end in ranges:
                regions.append(TryRegion(start, end, list(handlers), source, function_addr, block.try_low, flags=flags))
        elif function_range is not None:
            regions.append(
                TryRegion(function_range[0], function_range[1], handlers, source, function_addr, block.try_low,
                          flags=flags + ("approximate",))  # fmt: skip
            )
    return regions


def _unwind_chain(info: FuncInfo, state: int) -> set[int]:
    chain: set[int] = set()
    current = state
    while 0 <= current < len(info.unwind_map) and current not in chain:
        chain.add(current)
        current = info.unwind_map[current].to_state
    return chain


def regions_from_unwind_map(
    info: FuncInfo,
    *,
    image_base: int = 0,
    function_addr: int | None = None,
    function_range: tuple[int, int] | None = None,
    chunk_end: Callable[[int], int | None] | None = None,
    state_runs: Sequence[tuple[int, int, int]] | None = None,
) -> list[TryRegion]:
    """``cleanup`` regions for the unwind actions (destructors and unwind funclets) of a C++ FuncInfo.

    The action of state ``s`` runs when an exception unwinds through code in
    state ``s`` or in any state whose unwind chain passes through ``s``.  For
    FuncInfo4 ``DtorWithObj``/``DtorWithPtrToObj`` entries the handler is the
    destructor and ``object_offset`` the object's frame offset.  Raises
    :class:`ParseError` when the unwind chains or the code they cover exceed
    :data:`MAX_FUNCINFO_RANGES` entries in total.
    """
    source = "msvc-fh4" if info.version == 4 else "msvc-fh3"
    flags = _funcinfo_flags(info)
    runs = _funcinfo_runs(info, chunk_end, state_runs, image_base)
    groups = _RunGroups(runs)
    covering: dict[int, list[int]] = {}
    if runs:
        covering = _covering_states(groups, len(info.unwind_map), lambda state: _unwind_chain(info, state), "unwind chains")
        acting = [state for state, entry in enumerate(info.unwind_map) if entry.action and entry.kind != UW4_NO_UW]
        _check_work(sum(groups.count(covering.get(state, ())) for state in acting), "unwind actions")
    regions: list[TryRegion] = []
    for state, entry in enumerate(info.unwind_map):
        if not entry.action or entry.kind == UW4_NO_UW:
            continue
        handler = Handler(image_base + entry.action, "cleanup", object_offset=entry.object_offset)
        ranges = _ranges(groups, covering.get(state, ())) if runs else []
        if ranges:
            for start, end in ranges:
                regions.append(TryRegion(start, end, [handler], source, function_addr, state, flags=flags))
        elif function_range is not None:
            regions.append(
                TryRegion(function_range[0], function_range[1], [handler], source, function_addr, state,
                          flags=flags + ("approximate",))  # fmt: skip
            )
    return regions


def regions_from_lsda(
    lsda: LSDA,
    *,
    function_addr: int | None = None,
    include_cleanups: bool = False,
    type_name: Callable[[int, bool], str | None] | None = None,
    max_handlers: int = MAX_LSDA_HANDLERS,
    source: str = "dwarf-lsda",
    personality: str | None = None,
    catch_blocks: Mapping[tuple[int, int] | int, int] | None = None,
    truncated: Callable[[], None] | None = None,
) -> list[TryRegion]:
    """One region per call site that has a landing pad and (unless ``include_cleanups``) a catch.

    Handlers point at the landing pad, where control arrives before the
    selector picks a catch clause, unless ``catch_blocks`` maps the call
    site's ``(landing pad, type filter)`` to the catch block found behind that
    pad (the pad is then kept in ``landing_pad``); a plain type-filter key, the
    older form, applies to every pad.  ``type_name(value, indirect)`` names a
    type-table entry; ``state`` is the call-site index.  Names longer than a
    region can hold are cut, and so are long exception specifications; a call
    site whose end lies past the address space is skipped.  ``max_handlers``
    counts handlers plus the entries of their exception specifications, and
    ``truncated()`` is called when that budget stops the decoding.
    """
    regions: list[TryRegion] = []
    budget = max_handlers
    blocks = catch_blocks or {}
    personality = _bounded_name(personality)
    specs: dict[int, tuple[str, ...]] = {}  # call sites sharing a filter share its names

    def name_of(value: int | None) -> str | None:
        if type_name is None or value is None:
            return None
        return _bounded_name(type_name(value, lsda.ttype_indirect))

    def catch_target(pad: int, type_filter: int) -> int:
        target = blocks.get((pad, type_filter))
        return blocks.get(type_filter, pad) if target is None else target

    for index, site in enumerate(lsda.call_sites):
        pad = site.landing_pad_addr
        if pad is None or site.length == 0 or site.end_addr > _MAX_ADDRESS:
            continue
        handlers: list[Handler] = []
        actions = lsda.actions_for(site)
        if not actions and include_cleanups:
            handlers.append(Handler(pad, "cleanup"))
        for action in actions:
            if action.type_filter > 0:
                value = lsda.type_entry(action.type_filter)
                target = catch_target(pad, action.type_filter)
                landing = pad if target != pad else None
                if value == 0:
                    handlers.append(Handler(target, "catch_all", landing_pad=landing))
                else:
                    handlers.append(Handler(target, "catch", name_of(value), landing_pad=landing))
            elif action.type_filter < 0:
                allowed = specs.get(action.type_filter)
                if allowed is None:
                    allowed = specs[action.type_filter] = _spec_names(lsda.spec_types(action.type_filter), name_of)
                handlers.append(Handler(pad, "exception_spec", spec_types=allowed))
            elif include_cleanups:
                handlers.append(Handler(pad, "cleanup"))
        if not handlers:
            continue
        budget -= sum(1 + len(handler.spec_types) for handler in handlers)
        if budget < 0:
            if truncated is not None:
                truncated()
            break
        regions.append(TryRegion(site.start_addr, site.end_addr, handlers, source, function_addr, index, personality))
    return regions


_FUNCLET_SEH = ("x64-seh", "arm64-seh")
_MSVC = ("msvc-fh3", "msvc-fh4")


def function_starts(regions: Iterable[TryRegion]) -> list[int]:
    """Handler addresses that begin separate functions (funclets).

    x64/ARM64 SEH filters and ``__finally`` handlers, MSVC C++ catch blocks
    and MSVC unwind actions (destructor funclets) are funclets; ``__except``
    blocks, x86 SEH code and DWARF landing pads live inside their parent
    function and are not included.
    """
    starts: set[int] = set()
    for region in regions:
        for handler in region.handlers:
            if region.source in _FUNCLET_SEH:
                if handler.filter_addr is not None:
                    starts.add(handler.filter_addr)
                if handler.kind == "finally":
                    starts.add(handler.addr)
            elif region.source in _MSVC and handler.kind in ("catch", "catch_all", "cleanup"):
                starts.add(handler.addr)
    return sorted(starts)


def summarize(regions: Iterable[TryRegion]) -> dict[str, int]:
    """Counts per source and per handler kind (keys like ``source:x64-seh`` and ``kind:catch``)."""
    counts: dict[str, int] = {}
    for region in regions:
        key = f"source:{region.source or 'unknown'}"
        counts[key] = counts.get(key, 0) + 1
        for handler in region.handlers:
            key = f"kind:{handler.kind}"
            counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))
