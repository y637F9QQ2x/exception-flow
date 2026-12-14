"""Identify exception handler routines that have no symbol name.

The handler routines that matter most (``__GSHandlerCheck_SEH``,
``__GSHandlerCheck_EH4``, ``_except_handler4``, ``__SEH_prolog4``, the whole
static CRT) are linked into the module, so a stripped binary has no names for
them.  Two kinds of evidence identify them anyway:

* **structure** (:func:`infer_handler_kind`): every function that registers
  a given handler routine stores the same kind of table in its handler data.
  Each candidate reading (C scope table, ``FuncInfo4``, ``FuncInfo``, GCC
  LSDA) is checked against the function it belongs to - protected ranges,
  ``__except`` targets and IP-to-state entries must lie inside that function,
  filters, ``__finally`` blocks and catch handlers must be code - and the
  reading most functions agree on wins;
* **code patterns** (:func:`seh_prolog_handler`, :func:`stub_start`): the x86
  ``__SEH_prolog4``/``__SEH_prolog`` helpers start by pushing their handler
  and the registration chain head ``fs:[0]``; the dynamic-CRT
  ``_except_handler4`` stub is a small frame that calls
  ``_except_handler4_common``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

from .cxx_eh import parse_funcinfo, parse_funcinfo4
from .eh_frame import EncodingContext, parse_lsda
from .errors import ParseError
from .reader import ByteReader, BytesLike
from .unwind_x64 import parse_c_scope_table

__all__ = [
    "HandlerUse",
    "INFERABLE_KINDS",
    "Inference",
    "infer_handler_kind",
    "looks_like_gs_handler_check",
    "plausible_kinds",
    "seh_prolog_handler",
    "stub_start",
]

INFERABLE_KINDS = ("cxx3", "cxx4", "seh", "gnu-seh")
MAX_SAMPLES = 32
MAX_CODE_CHECKS = 4096  # distinct addresses of one table checked with is_code (sampled evenly beyond)
_MAX_GS_COOKIE_OFFSET = 0x100000


@dataclass(frozen=True)
class HandlerUse:
    """One function registering a handler: RVAs of its entry, owning function, end and handler data."""

    begin: int
    primary: int
    end: int
    handler_data: int


@dataclass(frozen=True)
class Inference:
    kind: str
    """One of :data:`INFERABLE_KINDS`, ``"gs"`` or ``"unknown"``."""
    votes: dict[str, int] = field(default_factory=dict)
    samples: int = 0


Owner = Callable[[int], "int | None"]
IsCode = Callable[[int], bool]


def _all_code(addresses: Iterable[int], is_code: IsCode) -> bool:
    """Whether ``is_code`` holds for the addresses, checking at most :data:`MAX_CODE_CHECKS` distinct ones.

    A table can list a million entries; each check may be a Binary Ninja
    lookup, so a long list is sampled evenly (its first entry always).
    """
    distinct = list(dict.fromkeys(addresses))
    if len(distinct) > MAX_CODE_CHECKS:
        step = len(distinct) / MAX_CODE_CHECKS
        distinct = [distinct[int(index * step)] for index in range(MAX_CODE_CHECKS)]
    return all(is_code(address) for address in distinct)


def _inside(owner: Owner, rva: int, use: HandlerUse) -> bool:
    return owner(rva) in (use.primary, use.begin)


def _seh(image: BytesLike, use: HandlerUse, owner: Owner, is_code: IsCode) -> bool:
    records = parse_c_scope_table(image, use.handler_data)
    if not records:
        return False
    for record in records:
        if not (_inside(owner, record.begin, use) and _inside(owner, record.end - 1, use)):
            return False
        if record.is_finally:
            if not is_code(record.handler):
                return False
        else:
            if record.filter_rva is not None and not is_code(record.filter_rva):
                return False
            if not _inside(owner, record.target, use):
                return False
    return True


def _cxx4(image: BytesLike, use: HandlerUse, owner: Owner, is_code: IsCode) -> bool:
    info_rva = ByteReader(image, use.handler_data).u32()
    info = parse_funcinfo4(image, info_rva, function_start=use.begin)
    if not info.ip_to_state:
        return False
    if not all(_inside(owner, entry.ip, use) for entry in info.ip_to_state):
        return False
    if not _all_code((h.handler_addr for block in info.try_blocks for h in block.handlers), is_code):
        return False
    return _all_code((entry.action for entry in info.unwind_map if entry.action), is_code)


def _cxx3(image: BytesLike, use: HandlerUse, owner: Owner, is_code: IsCode) -> bool:
    info_rva = ByteReader(image, use.handler_data).u32()
    info = parse_funcinfo(image, info_rva, x64=True)
    if not _all_code((entry.ip for entry in info.ip_to_state), is_code):
        return False
    return _all_code((h.handler_addr for block in info.try_blocks for h in block.handlers), is_code)


def _gnu_seh(image: BytesLike, use: HandlerUse, owner: Owner, is_code: IsCode) -> bool:
    lsda = parse_lsda(image, use.handler_data, EncodingContext(address_size=8, data_addr=0, func_base=use.begin))
    if not lsda.call_sites:
        return False
    for site in lsda.call_sites:
        if not use.begin <= site.start_addr <= site.end_addr <= use.end:
            return False
        if site.landing_pad_addr is not None and not _inside(owner, site.landing_pad_addr, use):
            return False
    return True


_CHECKS = (("cxx3", _cxx3), ("cxx4", _cxx4), ("seh", _seh), ("gnu-seh", _gnu_seh))


def _memo_key(kind: str, image: BytesLike, use: HandlerUse) -> tuple[str, int] | None:
    """A key under which ``kind``'s verdict holds for every use, or ``None`` when it depends on the use.

    The FH3 check reads only the ``FuncInfo`` the handler data points at, so
    functions sharing one ``FuncInfo`` share its verdict.
    """
    if kind != "cxx3":
        return None
    try:
        return kind, ByteReader(image, use.handler_data).u32()
    except ParseError:
        return None


def plausible_kinds(
    image: BytesLike, use: HandlerUse, *, owner: Owner, is_code: IsCode, memo: dict[tuple[str, int], bool] | None = None
) -> set[str]:
    """The table kinds that ``use``'s handler data can be read as, consistently with its function.

    ``memo`` (shared across the uses of one routine) keeps the verdicts that do
    not depend on the use, so a table shared by many functions is checked once.
    """
    kinds = set()
    for kind, check in _CHECKS:
        key = _memo_key(kind, image, use) if memo is not None else None
        if memo is not None and key is not None and key in memo:
            plausible = memo[key]
        else:
            try:
                plausible = check(image, use, owner, is_code)
            except ParseError:
                plausible = False
            if memo is not None and key is not None:
                memo[key] = plausible
        if plausible:
            kinds.add(kind)
    return kinds


def _looks_like_gs_data(image: BytesLike, use: HandlerUse) -> bool:
    try:
        value = ByteReader(image, use.handler_data).u32()
    except ParseError:
        return False
    return value != 0 and (value & ~0x7) < _MAX_GS_COOKIE_OFFSET


def _samples(uses: Sequence[HandlerUse], limit: int) -> list[HandlerUse]:
    if len(uses) <= limit:
        return list(uses)
    step = len(uses) / limit
    return [uses[int(index * step)] for index in range(limit)]


_GS_LOAD_DATA = bytes.fromhex("4d8b4138")  # mov r8, [r9+38h] (DispatcherContext->HandlerData)
_RETURN_CONTINUE_SEARCH = bytes.fromhex("b801000000")  # mov eax, ExceptionContinueSearch
_CALL = 0xE8
_RET = 0xC3


def looks_like_gs_handler_check(code: bytes) -> bool:
    """Whether ``code`` (the start of an x64 handler) has the shape of ``__GSHandlerCheck``.

    The routine passes ``DispatcherContext->HandlerData`` to
    ``__GSHandlerCheckCommon`` in one call and returns ``ExceptionContinueSearch``
    a few bytes before its ``ret``; it never forwards to an EH handler.
    """
    raw = bytes(code[:0x40])
    load = raw.find(_GS_LOAD_DATA)
    result = raw.find(_RETURN_CONTINUE_SEARCH)
    if load < 0 or result < 0 or result < load or _CALL not in raw[load:result]:
        return False
    return _RET in raw[result + 5 : result + 12]


def infer_handler_kind(
    image: BytesLike,
    uses: Sequence[HandlerUse],
    *,
    owner: Owner,
    is_code: IsCode,
    max_samples: int = MAX_SAMPLES,
    gs_code: bool = False,
    cancelled: Callable[[], bool] | None = None,
) -> Inference:
    """The kind of table a handler routine reads, from the functions that register it.

    A kind needs the support of at least half of the sampled functions and
    must beat every other kind; ``FuncInfo`` (which has a magic number) wins a
    tie.  When no table kind fits, the routine's code has the shape of
    ``__GSHandlerCheck`` (``gs_code``, see :func:`looks_like_gs_handler_check`)
    and every handler-data word looks like a ``/GS`` cookie offset, the
    routine is ``__GSHandlerCheck`` (``"gs"``).  ``cancelled()`` is asked
    before each sample; when it returns true the result is ``"unknown"``.
    """
    sample = _samples(uses, max_samples)
    votes = {kind: 0 for kind in INFERABLE_KINDS}
    memo: dict[tuple[str, int], bool] = {}
    for index, use in enumerate(sample):
        if cancelled is not None and cancelled():
            return Inference("unknown", votes, index)
        for kind in plausible_kinds(image, use, owner=owner, is_code=is_code, memo=memo):
            votes[kind] += 1
    if not sample:
        return Inference("unknown", votes, 0)
    best = max(votes.values())
    leaders = [kind for kind, count in votes.items() if count == best]
    if best and best * 2 >= len(sample):
        if len(leaders) == 1:
            return Inference(leaders[0], votes, len(sample))
        if "cxx3" in leaders:
            return Inference("cxx3", votes, len(sample))
        return Inference("unknown", votes, len(sample))
    if best == 0 and gs_code and all(_looks_like_gs_data(image, use) for use in sample):
        return Inference("gs", votes, len(sample))
    return Inference("unknown", votes, len(sample))


# ------------------------------------------------------------- x86 patterns

_FS0_PUSH = b"\x64\xff\x35\x00\x00\x00\x00"  # push dword ptr fs:[0]
_FS0_LOAD = b"\x64\xa1\x00\x00\x00\x00"  # mov eax, fs:[0]


def seh_prolog_handler(code: bytes) -> int | None:
    """The handler a ``__SEH_prolog4``/``__SEH_prolog``-style helper registers, if ``code`` starts one.

    Both helpers begin ``push offset handler`` followed by ``push fs:[0]``
    (``__SEH_prolog4``) or ``mov eax, fs:[0]`` (VC7 ``__SEH_prolog``).
    """
    raw = bytes(code)
    if len(raw) < 11 or raw[0] != 0x68:
        return None
    if raw[5:12] == _FS0_PUSH or raw[5:11] == _FS0_LOAD:
        return int.from_bytes(raw[1:5], "little")
    return None


def stub_start(code: bytes, code_addr: int, call_addr: int, max_back: int = 0x40) -> int | None:
    """Start of the ``push ebp; mov ebp, esp`` frame that contains the call at ``call_addr``."""
    offset = call_addr - code_addr
    if not 0 <= offset <= len(code):
        return None
    for back in range(0, min(max_back, offset) + 1):
        position = offset - back
        if code[position : position + 3] == b"\x55\x8b\xec":
            return code_addr + position
    return None
