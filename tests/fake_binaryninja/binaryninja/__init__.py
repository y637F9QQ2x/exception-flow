"""A small, inspectable stand-in for the Binary Ninja Python API.

Only what Exception Flow uses is modelled, with the real signatures and enum
values (``binaryninja.enums``).  Everything records what happened so tests can
assert on it; :func:`reset` clears the global state between tests.
"""

from __future__ import annotations

import contextlib
import copy
import enum
import json
from typing import Any, Callable, Iterable, Iterator

from . import log
from .log import log_alert, log_debug, log_error, log_info, log_warn

FAKE = True

__all__ = [
    "AddressRange",
    "BackgroundTask",
    "BackgroundTaskThread",
    "BinaryView",
    "Endianness",
    "FakeArchitecture",
    "FakeBinaryView",
    "FakeFunction",
    "FakeReferenceSource",
    "FakeSection",
    "FakeSegment",
    "HighlightStandardColor",
    "MessageBoxButtonResult",
    "MessageBoxButtonSet",
    "MessageBoxIcon",
    "PluginCommand",
    "SectionSemantics",
    "Settings",
    "SettingsScope",
    "Symbol",
    "SymbolBinding",
    "SymbolType",
    "core_ui_enabled",
    "get_address_input",
    "get_choice_input",
    "get_save_filename_input",
    "get_text_line_input",
    "log",
    "log_alert",
    "log_debug",
    "log_error",
    "log_info",
    "log_warn",
    "queue_answers",
    "reset",
    "set_ui_enabled",
    "show_markdown_report",
    "show_message_box",
    "show_plain_text_report",
]


# --------------------------------------------------------------------- enums


class Endianness(enum.IntEnum):
    LittleEndian = 0
    BigEndian = 1


class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class SymbolBinding(enum.IntEnum):
    NoBinding = 0
    LocalBinding = 1
    GlobalBinding = 2
    WeakBinding = 3


class HighlightStandardColor(enum.IntEnum):
    NoHighlightColor = 0
    BlueHighlightColor = 1
    GreenHighlightColor = 2
    CyanHighlightColor = 3
    RedHighlightColor = 4
    MagentaHighlightColor = 5
    YellowHighlightColor = 6
    OrangeHighlightColor = 7
    WhiteHighlightColor = 8
    BlackHighlightColor = 9


class SectionSemantics(enum.IntEnum):
    DefaultSectionSemantics = 0
    ReadOnlyCodeSectionSemantics = 1
    ReadOnlyDataSectionSemantics = 2
    ReadWriteDataSectionSemantics = 3
    ExternalSectionSemantics = 4


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


# ----------------------------------------------------------------- UI state

_ui_enabled = True


def core_ui_enabled() -> bool:
    return _ui_enabled


def set_ui_enabled(value: bool) -> None:
    global _ui_enabled
    _ui_enabled = bool(value)


# ------------------------------------------------------------- PluginCommand


class PluginCommand:
    """Records registrations in ``PluginCommand.registered``."""

    registered: list[dict[str, Any]] = []

    @classmethod
    def _record(cls, kind: str, name: str, description: str, action: Any, is_valid: Any) -> None:
        if not isinstance(name, str) or not name:
            raise TypeError("name must be a non-empty str")
        if not isinstance(description, str):
            raise TypeError("description must be a str")
        if not callable(action):
            raise TypeError("action must be callable")
        if is_valid is not None and not callable(is_valid):
            raise TypeError("is_valid must be callable or None")
        cls.registered.append(
            {"kind": kind, "name": name, "description": description, "action": action, "is_valid": is_valid}
        )

    @classmethod
    def register(cls, name: str, description: str, action: Any, is_valid: Any = None) -> None:
        cls._record("global", name, description, action, is_valid)

    @classmethod
    def register_for_address(cls, name: str, description: str, action: Any, is_valid: Any = None) -> None:
        cls._record("address", name, description, action, is_valid)

    @classmethod
    def register_for_range(cls, name: str, description: str, action: Any, is_valid: Any = None) -> None:
        cls._record("range", name, description, action, is_valid)

    @classmethod
    def register_for_function(cls, name: str, description: str, action: Any, is_valid: Any = None) -> None:
        cls._record("function", name, description, action, is_valid)

    @classmethod
    def names(cls) -> list[str]:
        return [entry["name"] for entry in cls.registered]

    @classmethod
    def find(cls, name: str) -> dict[str, Any]:
        for entry in cls.registered:
            if entry["name"] == name:
                return entry
        raise KeyError(name)

    @classmethod
    def reset(cls) -> None:
        cls.registered.clear()


# ------------------------------------------------------------------ Settings


class Settings:
    """Dict-backed settings shared by every instance (like the default schema)."""

    groups: dict[str, str] = {}
    schema: dict[str, dict[str, Any]] = {}
    values: dict[str, Any] = {}
    _TYPES = {"array", "boolean", "number", "string", "object"}

    def __init__(self, instance_id: str = "default") -> None:
        self.instance_id = instance_id

    def register_group(self, group: str, title: str) -> bool:
        if not isinstance(group, str) or not group or not isinstance(title, str):
            return False
        Settings.groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        if not isinstance(key, str) or "." not in key or key in Settings.schema:
            return False
        if key.split(".", 1)[0] not in Settings.groups:
            return False
        try:
            parsed = json.loads(properties)
        except (TypeError, ValueError):
            return False
        if not isinstance(parsed, dict):
            return False
        if not all(isinstance(parsed.get(name), str) for name in ("title", "type", "description")):
            return False
        if parsed["type"] not in self._TYPES or "default" not in parsed:
            return False
        for scope in parsed.get("ignore", []):
            if scope not in SettingsScope.__members__:
                return False
        Settings.schema[key] = parsed
        return True

    def contains(self, key: str) -> bool:
        return key in Settings.schema

    def _get(self, key: str, fallback: Any) -> Any:
        if key in Settings.values:
            return Settings.values[key]
        if key in Settings.schema:
            return Settings.schema[key].get("default", fallback)
        return fallback

    def get_bool(self, key: str, resource: Any = None) -> bool:
        return bool(self._get(key, False))

    def get_integer(self, key: str, resource: Any = None) -> int:
        return int(self._get(key, 0))

    def get_string(self, key: str, resource: Any = None) -> str:
        return str(self._get(key, ""))

    def _set(self, key: str, value: Any) -> bool:
        if key not in Settings.schema:
            return False
        Settings.values[key] = value
        return True

    def set_bool(self, key: str, value: bool, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, bool(value))

    def set_integer(self, key: str, value: int, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, int(value))

    def set_string(self, key: str, value: str, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, str(value))

    @classmethod
    def reset(cls) -> None:
        cls.groups.clear()
        cls.schema.clear()
        cls.values.clear()


# ----------------------------------------------------------- background tasks


class BackgroundTask:
    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        self._progress = initial_progress_text
        self.progress_history = [initial_progress_text]
        self.can_cancel = can_cancel
        self._cancelled = False
        self.finished = False

    @property
    def progress(self) -> str:
        return self._progress

    @progress.setter
    def progress(self, value: str) -> None:
        self._progress = str(value)
        self.progress_history.append(self._progress)
        limit = BackgroundTaskThread.cancel_after_updates
        if limit is not None and len(self.progress_history) - 1 >= limit:
            self._cancelled = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self) -> None:
        self._cancelled = True

    def finish(self) -> None:
        self.finished = True


class BackgroundTaskThread(BackgroundTask):
    """``start()`` runs ``run()`` synchronously, then ``finish()``, like the real thread wrapper."""

    started: list[BackgroundTaskThread] = []
    cancel_after_updates: int | None = None

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        BackgroundTask.__init__(self, initial_progress_text, can_cancel)

    def run(self) -> None:
        pass

    def start(self) -> None:
        BackgroundTaskThread.started.append(self)
        try:
            self.run()
        finally:
            self.finish()

    def join(self, timeout: float | None = None) -> None:
        pass


# --------------------------------------------------------------- interaction

_answers: dict[str, list[Any]] = {}
reports: list[dict[str, Any]] = []
message_boxes: list[dict[str, Any]] = []


def queue_answers(function_name: str, *values: Any) -> None:
    _answers.setdefault(function_name, []).extend(values)


def _answer(function_name: str, default: Any = None) -> Any:
    queue = _answers.get(function_name)
    return queue.pop(0) if queue else default


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    reports.append({"kind": "markdown", "title": title, "contents": contents, "plaintext": plaintext})


def show_plain_text_report(title: str, contents: str) -> None:
    reports.append({"kind": "text", "title": title, "contents": contents, "plaintext": contents})


def show_message_box(
    title: str,
    text: str,
    buttons: MessageBoxButtonSet = MessageBoxButtonSet.OKButtonSet,
    icon: MessageBoxIcon = MessageBoxIcon.InformationIcon,
) -> MessageBoxButtonResult:
    message_boxes.append({"title": title, "text": text, "buttons": buttons, "icon": icon})
    return _answer("show_message_box", MessageBoxButtonResult.OKButton)


def get_text_line_input(prompt: str, title: str) -> bytes | None:
    value = _answer("get_text_line_input")
    return value.encode("utf-8") if isinstance(value, str) else value


def get_choice_input(prompt: str, title: str, choices: list[str]) -> int | None:
    return _answer("get_choice_input")


def get_address_input(prompt: str, title: str, view: Any = None, current_address: int | None = None) -> int | None:
    return _answer("get_address_input")


save_prompts: list[dict[str, Any]] = []


def get_save_filename_input(prompt: str, ext: str = "", default_name: str = "") -> str | None:
    save_prompts.append({"prompt": prompt, "ext": ext, "default_name": default_name})
    return _answer("get_save_filename_input")


class RegisterValueType(enum.IntEnum):
    UndeterminedValue = 0
    EntryValue = 1
    ConstantValue = 2
    ConstantPointerValue = 3


class RegisterValue:
    def __init__(self, value_type: RegisterValueType, value: int = 0) -> None:
        self.type = value_type
        self.value = value


class FakeRegisterInfo:
    def __init__(self, full_width_reg: str) -> None:
        self.full_width_reg = full_width_reg


# ------------------------------------------------------------------- IL fakes


class LowLevelILOperation(enum.IntEnum):
    LLIL_NOP = 0
    LLIL_SET_REG = 1
    LLIL_REG = 2
    LLIL_CONST = 3
    LLIL_CONST_PTR = 4
    LLIL_CALL = 5
    LLIL_IF = 6
    LLIL_CMP_E = 7
    LLIL_CMP_NE = 8
    LLIL_GOTO = 9
    LLIL_RET = 10
    LLIL_ADD = 11
    LLIL_TAILCALL = 12


class FakeLLIL:
    """One LLIL expression or instruction: ``operation`` plus whatever operands the test gives."""

    def __init__(self, operation: str, address: int = 0, **operands: Any) -> None:
        self.operation = LowLevelILOperation[operation]
        self.address = address
        for name, value in operands.items():
            setattr(self, name, value)


def llil_reg(name: str) -> FakeLLIL:
    return FakeLLIL("LLIL_REG", src=name)


def llil_const(value: int) -> FakeLLIL:
    return FakeLLIL("LLIL_CONST", constant=value)


class FakeEdge:
    def __init__(self, target: Any) -> None:
        self.target = target


class FakeLLILBasicBlock:
    def __init__(self, il: FakeLLILFunction, start: int, end: int) -> None:
        self.il = il
        self.start = start
        self.end = end
        self.outgoing_edges: list[FakeEdge] = []

    def __iter__(self) -> Iterator[FakeLLIL]:
        return iter(self.il.instructions[self.start : self.end])


class FakeLLILFunction:
    """``blocks`` are ``(start index, end index, [successor block numbers])``."""

    def __init__(self, instructions: list[FakeLLIL], blocks: list[tuple[int, int, list[int]]]) -> None:
        self.instructions = instructions
        self.basic_blocks = [FakeLLILBasicBlock(self, start, end) for start, end, _ in blocks]
        for block, (_, _, successors) in zip(self.basic_blocks, blocks):
            block.outgoing_edges = [FakeEdge(self.basic_blocks[index]) for index in successors]

    def __getitem__(self, index: int) -> FakeLLIL:
        return self.instructions[index]


class FakeBasicBlock:
    """A disassembly basic block: iterating yields ``(tokens, length)`` per instruction."""

    def __init__(self, start: int, lengths: list[int], successors: list[int] = ()) -> None:  # type: ignore[assignment]
        self.start = start
        self.lengths = list(lengths)
        self.end = start + sum(self.lengths)
        self.outgoing_edges = [FakeEdge(_BlockRef(target)) for target in successors]

    def __iter__(self) -> Iterator[tuple[list[Any], int]]:
        return iter([([], length) for length in self.lengths])


class _BlockRef:
    def __init__(self, start: int) -> None:
        self.start = start


class TagType:
    def __init__(self, name: str, icon: str) -> None:
        self.name = name
        self.icon = icon


class Tag:
    """Mirror of ``binaryninja.binaryview.Tag``: ``type`` (a TagType) and ``data``."""

    def __init__(self, tag_type: TagType, data: str) -> None:
        self.type = tag_type
        self.data = data


# ------------------------------------------------------------------- symbols


class Symbol:
    """Mirror of ``binaryninja.types.Symbol(sym_type, addr, short_name, full_name, raw_name, ...)``."""

    def __init__(
        self,
        sym_type: Any,
        addr: int,
        short_name: str,
        full_name: str | None = None,
        raw_name: str | None = None,
        binding: Any = None,
        namespace: Any = None,
        ordinal: int = 0,
    ) -> None:
        if isinstance(sym_type, str):
            sym_type = SymbolType[sym_type]
        self.type = SymbolType(sym_type)
        self.address = int(addr)
        self.short_name = short_name
        self.full_name = full_name if full_name is not None else short_name
        self.raw_name = raw_name if raw_name is not None else short_name
        self.binding = binding if binding is not None else SymbolBinding.NoBinding
        self.namespace = namespace
        self.ordinal = ordinal

    @property
    def name(self) -> str:
        return self.full_name

    def __repr__(self) -> str:
        return f"<{self.type.name}: \"{self.full_name}\" @ {self.address:#x}>"


# ------------------------------------------------------------- binary views


_FULL_WIDTH = {"eax": "rax", "ebx": "rbx", "ecx": "rcx", "edx": "rdx", "esi": "rsi", "edi": "rdi", "w1": "x1", "w0": "x0"}


class _Registers(dict):
    def __init__(self, arch_name: str) -> None:
        super().__init__()
        self.arch_name = arch_name

    def __missing__(self, name: str) -> FakeRegisterInfo:
        if self.arch_name == "x86_64" or self.arch_name == "aarch64":
            return FakeRegisterInfo(_FULL_WIDTH.get(name, name))
        return FakeRegisterInfo(name)


class FakeArchitecture:
    def __init__(self, name: str, address_size: int, endianness: Endianness = Endianness.LittleEndian) -> None:
        self.name = name
        self.address_size = address_size
        self.endianness = endianness
        self.regs = _Registers(name)
        self.max_instr_length = 16
        self.instruction_lengths: dict[int, int] = {}
        """Lengths ``get_instruction_info`` reports by address; an address not listed decodes to ``None``."""

    def get_instruction_info(self, data: bytes, addr: int) -> InstructionInfo | None:
        if not data or addr not in self.instruction_lengths:
            return None
        return InstructionInfo(self.instruction_lengths[addr])

    def __repr__(self) -> str:
        return f"<arch: {self.name}>"


class InstructionInfo:
    """Mirror of ``binaryninja.architecture.InstructionInfo`` (only ``length`` is modelled)."""

    def __init__(self, length: int = 0) -> None:
        self.length = length


class FakeSegment:
    def __init__(
        self, start: int, length: int, *, readable: bool = True, writable: bool = False, executable: bool = False
    ) -> None:
        self.start = start
        self.length = length
        self.end = start + length
        self.readable = readable
        self.writable = writable
        self.executable = executable

    def __contains__(self, addr: int) -> bool:
        return self.start <= addr < self.end


class FakeSection:
    def __init__(self, name: str, start: int, length: int, semantics: SectionSemantics = SectionSemantics.DefaultSectionSemantics) -> None:
        self.name = name
        self.start = start
        self.length = length
        self.end = start + length
        self.semantics = semantics


class AddressRange:
    def __init__(self, start: int, end: int) -> None:
        self.start = start
        self.end = end

    def __repr__(self) -> str:
        return f"<{self.start:#x}-{self.end:#x}>"


class FakeFunction:
    def __init__(self, view: FakeBinaryView, start: int, end: int | None = None, name: str | None = None) -> None:
        self.view = view
        self.start = start
        self.address_ranges = [AddressRange(start, end if end is not None else start + 1)]
        self._name = name
        self.basic_blocks: list[FakeBasicBlock] = []
        self.llil: FakeLLILFunction | None = None
        self.register_values: dict[tuple[int, str], int] = {}
        self.address_tags: list[tuple[int, str, str]] = []
        self.user_code_refs: list[tuple[int, int]] = []

    def get_reg_value_at(self, addr: int, reg: str, arch: Any = None) -> RegisterValue:
        if (addr, reg) in self.register_values:
            return RegisterValue(RegisterValueType.ConstantValue, self.register_values[(addr, reg)])
        return RegisterValue(RegisterValueType.UndeterminedValue)

    def add_tag(self, tag_type: str, data: str, addr: int | None = None, auto: bool = False, arch: Any = None) -> None:
        if self.view.get_tag_type(tag_type) is None:
            raise ValueError(f"no tag type {tag_type}")
        self.address_tags.append((addr if addr is not None else self.start, tag_type, data))

    def remove_user_address_tags_of_type(self, addr: int, tag_type: str, arch: Any = None) -> None:
        self.address_tags = [tag for tag in self.address_tags if not (tag[0] == addr and tag[1] == tag_type)]

    def get_tags_at(self, addr: int, arch: Any = None, auto: bool | None = None) -> list[Tag]:
        return [Tag(self.view.tag_types.get(name) or TagType(name, ""), data) for at, name, data in self.address_tags if at == addr]

    def add_user_code_ref(self, from_addr: int, to_addr: int, arch: Any = None) -> None:
        self.user_code_refs.append((from_addr, to_addr))

    def remove_user_code_ref(self, from_addr: int, to_addr: int, from_arch: Any = None) -> None:
        if (from_addr, to_addr) in self.user_code_refs:
            self.user_code_refs.remove((from_addr, to_addr))

    @property
    def name(self) -> str:
        symbol = self.view.get_symbol_at(self.start)
        if symbol is not None:
            return symbol.name
        return self._name or f"sub_{self.start:x}"

    @property
    def lowest_address(self) -> int:
        return min(r.start for r in self.address_ranges)

    @property
    def highest_address(self) -> int:
        return max(r.end for r in self.address_ranges) - 1

    def __repr__(self) -> str:
        return f"<func: {self.start:#x}>"


class FakeReferenceSource:
    def __init__(self, function: FakeFunction | None, arch: Any, address: int) -> None:
        self.function = function
        self.arch = arch
        self.address = address


class FakeBinaryView:
    """Memory-backed view: ``data`` is mapped at ``start``; reads stop outside ``segments``."""

    def __init__(
        self,
        data: bytes = b"",
        *,
        start: int = 0,
        segments: Iterable[FakeSegment] | None = None,
        sections: Iterable[FakeSection] = (),
        view_type: str = "Raw",
        arch: FakeArchitecture | None = None,
        image_base: int | None = None,
        endianness: Endianness | None = None,
    ) -> None:
        self._memory = bytearray(data)
        self._base = start
        self._segments = list(segments) if segments is not None else [
            FakeSegment(start, len(data), writable=True, executable=True)
        ]
        self._sections = {section.name: section for section in sections}
        self.view_type = view_type
        self.arch = arch
        self.platform = None
        self._image_base = image_base
        self.endianness = endianness if endianness is not None else (arch.endianness if arch else Endianness.LittleEndian)
        self._functions: dict[int, FakeFunction] = {}
        self._symbols: dict[int, Symbol] = {}
        self._code_refs: dict[int, list[int]] = {}
        self.comments: dict[int, str] = {}
        self.metadata_store: dict[str, Any] = {}
        self.created_functions: list[int] = []
        self.transactions = 0
        self.analysis_updates = 0
        self.tag_types: dict[str, TagType] = {}
        self.data_tags: list[tuple[int, str, str]] = []
        self.relocations: dict[int, list[Any]] = {}
        self.parent_view: FakeBinaryView | None = None
        self.removed_functions: list[int] = []
        self.file = _FakeFile("sample.exe")
        self.view_reports: list[dict[str, Any]] = []

    # -- geometry ------------------------------------------------------------

    @property
    def start(self) -> int:
        return min((s.start for s in self._segments), default=self._base)

    @property
    def end(self) -> int:
        return max((s.end for s in self._segments), default=self._base)

    @property
    def length(self) -> int:
        return self.end - self.start

    @property
    def image_base(self) -> int:
        return self.start if self._image_base is None else self._image_base

    @property
    def address_size(self) -> int:
        return self.arch.address_size if self.arch is not None else 8

    @property
    def segments(self) -> list[FakeSegment]:
        return list(self._segments)

    def get_segment_at(self, addr: int) -> FakeSegment | None:
        return next((s for s in self._segments if addr in s), None)

    @property
    def sections(self) -> dict[str, FakeSection]:
        return dict(self._sections)

    def get_section_by_name(self, name: str) -> FakeSection | None:
        return self._sections.get(name)

    def get_sections_at(self, addr: int) -> list[FakeSection]:
        return [s for s in self._sections.values() if s.start <= addr < s.end]

    def add_section(self, section: FakeSection) -> None:
        self._sections[section.name] = section

    # -- bytes -----------------------------------------------------------------

    def read(self, addr: int, length: int) -> bytes:
        if addr < 0 or length < 0:
            raise ValueError("length and address must both be positive")
        out = bytearray()
        position = addr
        while position < addr + length:
            segment = self.get_segment_at(position)
            if segment is None:
                break
            stop = min(addr + length, segment.end)
            lo, hi = position - self._base, stop - self._base
            chunk = bytes(self._memory[max(lo, 0) : max(hi, 0)])
            chunk += bytes((hi - lo) - len(chunk))  # segment bytes beyond the data read as zero
            out += chunk
            position = stop
        return bytes(out)

    def write(self, addr: int, data: bytes) -> int:
        payload = bytes(data)
        written = 0
        for index, byte in enumerate(payload):
            position = addr + index
            if self.get_segment_at(position) is None or not 0 <= position - self._base < len(self._memory):
                break
            self._memory[position - self._base] = byte
            written += 1
        return written

    # -- functions -------------------------------------------------------------

    def define_function(self, start: int, end: int, name: str | None = None) -> FakeFunction:
        """Test helper: an analysed function covering ``[start, end)``."""
        function = FakeFunction(self, start, end, name)
        self._functions[start] = function
        return function

    @property
    def functions(self) -> list[FakeFunction]:
        return [self._functions[k] for k in sorted(self._functions)]

    def get_function_at(self, addr: int, plat: Any = None) -> FakeFunction | None:
        return self._functions.get(addr)

    def get_functions_containing(self, addr: int, plat: Any = None) -> list[FakeFunction]:
        return [
            f for f in self.functions if any(r.start <= addr < r.end for r in f.address_ranges)
        ]

    def create_user_function(self, addr: int, plat: Any = None) -> FakeFunction | None:
        if self.get_segment_at(addr) is None:
            return None
        function = self._functions.get(addr) or FakeFunction(self, addr)
        self._functions[addr] = function
        self.created_functions.append(addr)
        return function

    def add_function(self, addr: int, plat: Any = None, auto_discovered: bool = False, func_type: Any = None) -> FakeFunction | None:
        return self.create_user_function(addr, plat)

    def update_analysis(self) -> None:
        self.analysis_updates += 1

    def remove_user_function(self, func: FakeFunction) -> None:
        self._functions.pop(func.start, None)
        self.removed_functions.append(func.start)

    # -- symbols and references ------------------------------------------------

    def define_user_symbol(self, sym: Symbol) -> None:
        self._symbols[sym.address] = sym

    define_auto_symbol = define_user_symbol

    def undefine_user_symbol(self, sym: Symbol) -> None:
        self._symbols.pop(sym.address, None)

    def get_symbol_at(self, addr: int, namespace: Any = None) -> Symbol | None:
        return self._symbols.get(addr)

    def get_symbols(self, start: int | None = None, length: int | None = None, namespace: Any = None) -> list[Symbol]:
        symbols = [self._symbols[a] for a in sorted(self._symbols)]
        if start is not None:
            symbols = [s for s in symbols if start <= s.address < start + (length or 1)]
        return symbols

    def get_symbols_by_name(self, name: str, namespace: Any = None, ordered_filter: Any = None) -> list[Symbol]:
        return [s for s in self.get_symbols() if name in (s.short_name, s.full_name, s.raw_name)]

    @property
    def symbols(self) -> dict[str, list[Symbol]]:
        out: dict[str, list[Symbol]] = {}
        for symbol in self.get_symbols():
            out.setdefault(symbol.raw_name, []).append(symbol)
        return out

    def add_code_ref(self, from_addr: int, to_addr: int) -> None:
        """Test helper: an instruction at ``from_addr`` references ``to_addr``."""
        self._code_refs.setdefault(to_addr, []).append(from_addr)

    def get_code_refs_from(self, addr: int, func: FakeFunction | None = None, arch: Any = None, length: int | None = None) -> list[int]:
        """User references of ``func`` (or of every function containing ``addr``) and the test helper's references."""
        functions = [func] if func is not None else self.get_functions_containing(addr)
        targets = [to for function in functions for source, to in function.user_code_refs if source == addr]
        return targets + [to for to, sources in self._code_refs.items() if addr in sources]

    def get_code_refs(self, addr: int, length: int | None = None, max_items: int | None = None) -> Iterator[FakeReferenceSource]:
        for source in self._code_refs.get(addr, []):
            functions = self.get_functions_containing(source)
            yield FakeReferenceSource(functions[0] if functions else None, self.arch, source)

    # -- annotations -------------------------------------------------------------

    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    @property
    def address_comments(self) -> dict[int, str]:
        return dict(self.comments)

    # -- tags and relocations -------------------------------------------------

    def create_tag_type(self, name: str, icon: str) -> TagType:
        self.tag_types[name] = TagType(name, icon)
        return self.tag_types[name]

    def get_tag_type(self, name: str) -> TagType | None:
        return self.tag_types.get(name)

    def add_tag(self, addr: int, tag_type_name: str, data: str, user: bool = True) -> None:
        if tag_type_name not in self.tag_types:
            return
        self.data_tags.append((addr, tag_type_name, data))

    def remove_user_data_tags_of_type(self, addr: int, tag_type: str) -> None:
        self.data_tags = [tag for tag in self.data_tags if not (tag[0] == addr and tag[1] == tag_type)]

    def get_tags_at(self, addr: int, auto: bool | None = None) -> list[Tag]:
        return [Tag(self.tag_types.get(name) or TagType(name, ""), data) for at, name, data in self.data_tags if at == addr]

    def relocations_at(self, addr: int) -> list[Any]:
        return list(self.relocations.get(addr, []))

    def show_markdown_report(self, title: str, contents: str, plaintext: str = "") -> None:
        reports.append({"kind": "markdown", "title": title, "contents": contents, "plaintext": plaintext, "view": self})

    def set_comment_at(self, addr: int, comment: str) -> None:
        if comment:
            self.comments[addr] = comment
        else:
            self.comments.pop(addr, None)

    def store_metadata(self, key: str, md: Any, flags: Any = None, isAuto: Any = None) -> None:
        if not isinstance(key, str):
            raise TypeError("key must be a str")
        if not isinstance(md, (str, int, float, bool, bytes, list, dict)):
            raise TypeError(f"cannot store {type(md).__name__} as metadata")
        self.metadata_store[key] = md

    def query_metadata(self, key: str) -> Any:
        if key not in self.metadata_store:
            raise KeyError(key)
        return self.metadata_store[key]

    def remove_metadata(self, key: str) -> None:
        self.metadata_store.pop(key, None)

    @contextlib.contextmanager
    def undoable_transaction(self) -> Iterator[None]:
        """Changes made inside are reverted if an exception escapes."""
        saved = (copy.deepcopy(self.comments), copy.deepcopy(self.metadata_store), dict(self._functions))
        self.transactions += 1
        try:
            yield
        except Exception:
            self.comments, self.metadata_store, self._functions = saved
            raise


BinaryView = FakeBinaryView


class _FakeFile:
    def __init__(self, filename: str) -> None:
        self.filename = filename


class FakeRelocation:
    def __init__(self, symbol: Symbol | None, target: int = 0) -> None:
        self.symbol = symbol
        self.target = target


def reset() -> None:
    """Forget every registration, report and log message."""
    PluginCommand.reset()
    Settings.reset()
    BackgroundTaskThread.started.clear()
    BackgroundTaskThread.cancel_after_updates = None
    _answers.clear()
    reports.clear()
    message_boxes.clear()
    save_prompts.clear()
    log.reset()
    set_ui_enabled(True)
