"""Format-independent results: protected regions and their handlers.

These are what the plugin stores in the view's metadata, so
:meth:`TryRegion.from_dict` validates its (untrusted) input thoroughly.
Dictionaries without the optional detail fields (the original metadata layout)
are still accepted.
"""

from __future__ import annotations

import hashlib
import json
import types
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from .errors import ParseError

__all__ = [
    "FLAGS",
    "HANDLER_KINDS",
    "Handler",
    "MAX_STORED_REGIONS",
    "SOURCES",
    "SOURCE_LABELS",
    "TryRegion",
    "regions_from_json",
    "regions_to_json",
    "sort_regions",
    "state_label",
]

HANDLER_KINDS = ("except", "finally", "catch", "catch_all", "cleanup", "exception_spec")
"""``except``: SEH ``__except`` block; ``finally``: SEH termination handler;
``catch``/``catch_all``: C++ catch clause; ``cleanup``: landing pad or unwind
action that only runs destructors; ``exception_spec``: dynamic exception
specification filter."""

SOURCES = (
    "x64-seh",
    "arm64-seh",
    "x86-eh3",
    "x86-eh4",
    "msvc-fh3",
    "msvc-fh4",
    "dwarf-lsda",
    "compact-unwind-lsda",
    "gnu-seh-lsda",
    "arm-ehabi-lsda",
)

SOURCE_LABELS = types.MappingProxyType({
    "x64-seh": "x64 SEH (__C_specific_handler)",
    "arm64-seh": "ARM64 SEH (__C_specific_handler)",
    "x86-eh3": "x86 SEH (_except_handler3)",
    "x86-eh4": "x86 SEH (_except_handler4)",
    "msvc-fh3": "MSVC C++ (FuncInfo)",
    "msvc-fh4": "MSVC C++ (FuncInfo4)",
    "dwarf-lsda": "DWARF LSDA (.eh_frame)",
    "compact-unwind-lsda": "DWARF LSDA (Mach-O __unwind_info)",
    "gnu-seh-lsda": "GCC LSDA (MinGW SEH)",
    "arm-ehabi-lsda": "GCC LSDA (ARM EHABI)",
})

FLAGS = ("approximate", "unattributed", "ehs", "noexcept")
"""``approximate``: the range is the whole function because the metadata has no
address ranges and the code could not be analysed; ``unattributed``: no
function owns the table, the range is only the instruction that uses it;
``ehs``/``noexcept``: MSVC function flags (``/EHs``, ``noexcept``)."""

MAX_STORED_REGIONS = 500_000
MAX_HANDLERS_PER_REGION = 4096
MAX_TYPE_NAME = 4096
MAX_DETAIL_ITEMS = 256
_MAX_ADDRESS = (1 << 64) - 1
_MAX_OFFSET = 1 << 40

_HANDLER_KEYS = frozenset({"addr", "kind", "type_name", "filter_addr"})
_HANDLER_DETAIL_KEYS = frozenset({"object_offset", "frame_offset", "continuations", "spec_types", "landing_pad"})
_REGION_KEYS = frozenset({"start_addr", "end_addr", "handlers", "source", "function_addr", "state"})
_REGION_DETAIL_KEYS = frozenset({"personality", "flags", "enclosing"})


def _address(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _MAX_ADDRESS:
        raise ParseError(f"{what} must be an address, not {value!r}")
    return value


def _optional_address(value: Any, what: str) -> int | None:
    return None if value is None else _address(value, what)


def _optional_offset(value: Any, what: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not -_MAX_OFFSET <= value <= _MAX_OFFSET:
        raise ParseError(f"{what} must be a frame offset, not {value!r}")
    return value


def _optional_state(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not -2 <= value <= 0x7FFFFFFF:
        raise ParseError(f"state must be a small integer, not {value!r}")
    return value


def _short_string(value: Any, what: str) -> str:
    if not isinstance(value, str) or len(value) > MAX_TYPE_NAME:
        raise ParseError(f"{what} must be a short string")
    return value


def _items(value: Any, what: str, check: Callable[[Any, str], Any]) -> tuple[Any, ...]:
    if not isinstance(value, (list, tuple)) or len(value) > MAX_DETAIL_ITEMS:
        raise ParseError(f"{what} must be a short list")
    checked = tuple(check(item, what) for item in value)
    return value if isinstance(value, tuple) else checked  # a shared tuple stays shared


def _hex(value: int) -> str:
    return f"{value:#x}"


def state_label(source: str, state: int | None, enclosing: int | None = None) -> str:
    """What ``state`` means for ``source``: a scope record, try level, EH state or call site."""
    if state is None:
        return ""
    if source in ("x64-seh", "arm64-seh"):
        return f"scope #{state}"
    if source in ("x86-eh3", "x86-eh4"):
        return f"level {state}" + (f" inside level {enclosing}" if enclosing is not None and enclosing >= 0 else "")
    if source in ("msvc-fh3", "msvc-fh4"):
        return f"state {state}"
    if source.endswith("-lsda"):
        return f"call site {state}"
    return f"#{state}"


@dataclass
class Handler:
    """Code that runs for a region: ``addr`` is the handler, catch block, landing pad or ``__except`` block.

    Optional details: ``object_offset`` is the frame offset of the caught (or
    destroyed) object, ``frame_offset`` the MSVC ``dispFrame``,
    ``continuations`` where execution resumes after an MSVC catch,
    ``spec_types`` the types an exception specification allows and
    ``landing_pad`` the DWARF landing pad when ``addr`` is the catch block
    behind it.
    """

    addr: int
    kind: str
    type_name: str | None = None
    filter_addr: int | None = None
    object_offset: int | None = None
    frame_offset: int | None = None
    continuations: tuple[int, ...] = ()
    spec_types: tuple[str, ...] = ()
    landing_pad: int | None = None

    def __post_init__(self) -> None:
        _address(self.addr, "handler address")
        if self.kind not in HANDLER_KINDS:
            raise ParseError(f"unknown handler kind {self.kind!r}")
        if self.type_name is not None and (not isinstance(self.type_name, str) or len(self.type_name) > MAX_TYPE_NAME):
            raise ParseError("type_name must be a short string or None")
        _optional_address(self.filter_addr, "filter address")
        _optional_offset(self.object_offset, "object offset")
        _optional_offset(self.frame_offset, "frame offset")
        self.continuations = _items(self.continuations, "continuations", _address)
        self.spec_types = _items(self.spec_types, "spec_types", _short_string)
        _optional_address(self.landing_pad, "landing pad")

    def describe(self, address: Callable[[int], str] = _hex) -> str:
        """One line; ``address`` formats every address (hex by default, links in reports)."""
        if self.kind == "except":
            target = f"filter {address(self.filter_addr)}" if self.filter_addr is not None else "EXCEPTION_EXECUTE_HANDLER"
            text = f"__except ({target}) -> {address(self.addr)}"
        elif self.kind == "finally":
            text = f"__finally -> {address(self.addr)}"
        elif self.kind == "catch":
            text = f"catch ({self.type_name or '?'}) -> {address(self.addr)}"
        elif self.kind == "catch_all":
            text = f"catch (...) -> {address(self.addr)}"
        elif self.kind == "exception_spec":
            allowed = ", ".join(self.spec_types) if self.spec_types else "nothing"
            text = f"exception specification throw({allowed}) -> {address(self.addr)}"
        else:
            text = f"cleanup -> {address(self.addr)}"
        details = []
        if self.landing_pad is not None and self.landing_pad != self.addr:
            details.append(f"landing pad {address(self.landing_pad)}")
        if self.object_offset is not None:
            details.append(f"object at frame{self.object_offset:+#x}")
        if self.frame_offset is not None:
            details.append(f"dispFrame {self.frame_offset:#x}")
        if self.continuations:
            details.append("resumes at " + ", ".join(address(value) for value in self.continuations))
        if details:
            text += " [" + "; ".join(details) + "]"
        return text

    def to_dict(self) -> dict[str, Any]:
        return {
            "addr": self.addr,
            "kind": self.kind,
            "type_name": self.type_name,
            "filter_addr": self.filter_addr,
            "object_offset": self.object_offset,
            "frame_offset": self.frame_offset,
            "continuations": list(self.continuations),
            "spec_types": list(self.spec_types),
            "landing_pad": self.landing_pad,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> Handler:
        if not isinstance(raw, dict) or set(raw) not in (_HANDLER_KEYS, _HANDLER_KEYS | _HANDLER_DETAIL_KEYS):
            raise ParseError("a handler must be a dict with addr, kind, type_name and filter_addr (and its details)")
        return cls(
            raw["addr"],
            raw["kind"],
            raw["type_name"],
            raw["filter_addr"],
            raw.get("object_offset"),
            raw.get("frame_offset"),
            raw.get("continuations", ()),
            raw.get("spec_types", ()),
            raw.get("landing_pad"),
        )

    def sort_key(self) -> tuple[Any, ...]:
        return (
            self.addr,
            self.kind,
            self.type_name or "",
            -1 if self.filter_addr is None else self.filter_addr,
            -1 if self.landing_pad is None else self.landing_pad,
        )


@dataclass
class TryRegion:
    """A protected address range ``[start_addr, end_addr)`` and its handlers, in match order.

    ``state`` is the scope record index (SEH), try level (x86), EH state (MSVC
    C++) or call-site index (LSDA); see :func:`state_label`.  ``personality``
    names the routine that interprets the region (DWARF), ``flags`` come from
    :data:`FLAGS` and ``enclosing`` is the x86 try level that encloses
    ``state`` (``None`` at the outermost level).
    """

    start_addr: int
    end_addr: int
    handlers: list[Handler] = field(default_factory=list)
    source: str = ""
    function_addr: int | None = None
    state: int | None = None
    personality: str | None = None
    flags: tuple[str, ...] = ()
    enclosing: int | None = None

    def __post_init__(self) -> None:
        _address(self.start_addr, "start address")
        _address(self.end_addr, "end address")
        if self.end_addr < self.start_addr:
            raise ParseError(f"region end {self.end_addr:#x} is before its start {self.start_addr:#x}")
        if not isinstance(self.handlers, list) or not all(isinstance(h, Handler) for h in self.handlers):
            raise ParseError("handlers must be a list of Handler")
        if len(self.handlers) > MAX_HANDLERS_PER_REGION:
            raise ParseError("too many handlers in one region")
        if self.source and self.source not in SOURCES:
            raise ParseError(f"unknown source {self.source!r}")
        _optional_address(self.function_addr, "function address")
        _optional_state(self.state)
        if self.personality is not None:
            _short_string(self.personality, "personality")
        flags = _items(self.flags, "flags", _short_string)
        unknown = [flag for flag in flags if flag not in FLAGS]
        if unknown:
            raise ParseError(f"unknown region flag {unknown[0]!r}")
        self.flags = tuple(sorted(set(flags), key=FLAGS.index))
        _optional_state(self.enclosing)

    @property
    def size(self) -> int:
        return self.end_addr - self.start_addr

    @property
    def approximate(self) -> bool:
        return "approximate" in self.flags

    @property
    def unattributed(self) -> bool:
        return "unattributed" in self.flags

    def contains(self, address: int) -> bool:
        return self.start_addr <= address < self.end_addr

    def overlaps(self, start: int, end: int) -> bool:
        return self.start_addr < end and start < self.end_addr

    def span(self, address: Callable[[int], str] = _hex) -> str:
        """The protected range as text, saying when it is not a real range."""
        if self.unattributed:
            return f"table used at {address(self.start_addr)}"
        text = f"{address(self.start_addr)}-{address(self.end_addr)}"
        if self.approximate:
            text += " (whole function; exact range unknown)"
        return text

    def describe(self, address: Callable[[int], str] = _hex) -> str:
        head = self.span(address)
        label = state_label(self.source, self.state, self.enclosing)
        if label:
            head += f" ({label})"
        return head + ": " + "; ".join(h.describe(address) for h in self.handlers)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_addr": self.start_addr,
            "end_addr": self.end_addr,
            "handlers": [h.to_dict() for h in self.handlers],
            "source": self.source,
            "function_addr": self.function_addr,
            "state": self.state,
            "personality": self.personality,
            "flags": list(self.flags),
            "enclosing": self.enclosing,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> TryRegion:
        if not isinstance(raw, dict) or not _REGION_KEYS <= set(raw) <= _REGION_KEYS | _REGION_DETAIL_KEYS:
            raise ParseError("a region must be a dict with exactly " + ", ".join(sorted(_REGION_KEYS)) + " (and its details)")
        handlers = raw["handlers"]
        if not isinstance(handlers, list) or len(handlers) > MAX_HANDLERS_PER_REGION:
            raise ParseError("region handlers must be a short list")
        if not isinstance(raw["source"], str):
            raise ParseError("region source must be a string")
        return cls(
            raw["start_addr"],
            raw["end_addr"],
            [Handler.from_dict(h) for h in handlers],
            raw["source"],
            raw["function_addr"],
            raw["state"],
            raw.get("personality"),
            raw.get("flags", ()),
            raw.get("enclosing"),
        )

    def sort_key(self) -> tuple[Any, ...]:
        return (
            self.start_addr,
            self.end_addr,
            self.source,
            -3 if self.state is None else self.state,
            -1 if self.function_addr is None else self.function_addr,
            [h.sort_key() for h in self.handlers],
        )


def _encoded(region: TryRegion) -> str:
    return json.dumps(region.to_dict(), sort_keys=True)


def sort_regions(regions: Iterable[TryRegion]) -> list[TryRegion]:
    """Deterministic order with exact duplicates removed.

    Regions are ordered by :meth:`TryRegion.sort_key`, then by their JSON
    text.  The identity kept for each region is a digest of that text, not
    the text: regions that repeat thousands of long type names would
    otherwise each hold a copy of all of them.
    """
    unique: dict[bytes, TryRegion] = {}
    for region in regions:
        unique.setdefault(hashlib.sha256(_encoded(region).encode("utf-8")).digest(), region)
    keyed = sorted(((region.sort_key(), region) for region in unique.values()), key=lambda item: item[0])
    ordered: list[TryRegion] = []
    index = 0
    while index < len(keyed):
        end = index + 1
        while end < len(keyed) and keyed[end][0] == keyed[index][0]:
            end += 1
        group = [region for _, region in keyed[index:end]]
        if len(group) > 1:  # equal sort keys (rare): the JSON text breaks the tie, as it always has
            group.sort(key=_encoded)
        ordered += group
        index = end
    return ordered


def regions_to_json(regions: Iterable[TryRegion]) -> str:
    return json.dumps([region.to_dict() for region in regions], sort_keys=True, separators=(",", ":"))


def regions_from_json(text: str, *, max_regions: int = MAX_STORED_REGIONS) -> list[TryRegion]:
    """Inverse of :func:`regions_to_json`; any malformation raises :class:`ParseError`."""
    if not isinstance(text, str):
        raise ParseError("stored regions must be a JSON string")
    try:
        raw = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise ParseError(f"stored regions are not valid JSON: {exc}") from None
    if not isinstance(raw, list):
        raise ParseError("stored regions must be a JSON list")
    if len(raw) > max_regions:
        raise ParseError(f"more than {max_regions} stored regions")
    return [TryRegion.from_dict(item) for item in raw]
