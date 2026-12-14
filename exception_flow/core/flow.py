"""Small control-flow analyses over an abstract CFG built by the adapter.

* :func:`propagate_states` follows the stores of a 32-bit function's EH state
  variable (the SEH try level or the C++ state at ``[ebp-4]``) across its
  basic blocks and returns the address ranges in which each state is active,
  which is what x86 tables lack.
* :func:`locate_catch_blocks` follows the selector register from a DWARF
  landing pad through equality tests to the blocks that call
  ``__cxa_begin_catch``, which locates each catch clause behind the pad.
* :func:`decode_state_store` recognises the x86 instructions that write the
  state variable.

Everything here is pure: the adapter turns Binary Ninja's basic blocks and IL
into :class:`Block`/:class:`PadBlock` values first.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

__all__ = [
    "Block",
    "MAX_BLOCKS",
    "MAX_PAD_STATES",
    "PadBlock",
    "StateStore",
    "chain_runs",
    "decode_state_store",
    "index_pad_blocks",
    "locate_catch_blocks",
    "propagate_states",
]

MAX_BLOCKS = 0x10000
MAX_PAD_STATES = 1024
_REGISTERS = ("eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi")


@dataclass(frozen=True)
class StateStore:
    """An instruction at ``addr`` (``length`` bytes) that sets the EH state to ``state``."""

    addr: int
    length: int
    state: int


@dataclass(frozen=True)
class Block:
    start: int
    end: int
    successors: tuple[int, ...] = ()
    stores: tuple[StateStore, ...] = ()


def decode_state_store(code: bytes) -> tuple[str, int | str] | None:
    """Decode one instruction that writes the dword at ``[ebp-4]``.

    Returns ``("imm", value)`` for a constant store or ``("reg", name)`` for a
    register store (whose value the caller must find), ``None`` otherwise.
    Recognised: ``mov dword [ebp-4], imm32`` (``C7 45 FC``/``C7 85 FCFFFFFF``),
    ``mov byte [ebp-4], imm8`` (``C6 45 FC``, used for small C++ states),
    ``and dword [ebp-4], 0`` (``83 65 FC 00``), ``or dword [ebp-4], -1``
    (``83 4D FC FF``) and ``mov [ebp-4], r32`` (``89 /r``).
    """
    raw = bytes(code)
    if raw[:3] == b"\xc7\x45\xfc" and len(raw) >= 7:
        return ("imm", int.from_bytes(raw[3:7], "little", signed=True))
    if raw[:6] == b"\xc7\x85\xfc\xff\xff\xff" and len(raw) >= 10:
        return ("imm", int.from_bytes(raw[6:10], "little", signed=True))
    if raw[:3] == b"\xc6\x45\xfc" and len(raw) >= 4:
        return ("imm", raw[3])
    if raw[:4] == b"\x83\x65\xfc\x00":
        return ("imm", 0)
    if raw[:4] == b"\x83\x4d\xfc\xff":
        return ("imm", -1)
    if len(raw) >= 3 and raw[0] == 0x89 and raw[2] == 0xFC and raw[1] & 0xC7 == 0x45:
        return ("reg", _REGISTERS[(raw[1] >> 3) & 7])
    return None


def propagate_states(blocks: Sequence[Block], entry: int, initial: int, *, max_blocks: int = MAX_BLOCKS) -> list[tuple[int, int, int]]:
    """``(start, end, state)`` runs of the EH state, merged and sorted.

    The state at a block's entry is the state all its analysed predecessors
    leave; where they disagree the block's state is unknown until the next
    store, and unknown code is left out.  A store takes effect after its
    instruction.  Blocks never reached from ``entry`` are left out too.
    """
    if len(blocks) > max_blocks:
        return []
    by_start = {block.start: block for block in blocks}
    if entry not in by_start:
        return []
    conflict = None
    state_in: dict[int, int | None] = {entry: initial}
    work = [entry]
    while work:
        start = work.pop()
        block = by_start[start]
        state = state_in[start]
        for store in sorted(block.stores, key=lambda item: item.addr):
            state = store.state
        for successor in block.successors:
            if successor not in by_start:
                continue
            if successor not in state_in:
                state_in[successor] = state
                work.append(successor)
            elif state_in[successor] is not conflict and state_in[successor] != state:
                state_in[successor] = conflict
                work.append(successor)
    runs: list[tuple[int, int, int]] = []
    for start, state in state_in.items():
        block = by_start[start]
        position = block.start
        current = state
        for store in sorted(block.stores, key=lambda item: item.addr):
            if not block.start <= store.addr < block.end:
                continue
            after = min(store.addr + store.length, block.end)
            if current is not None and position < after:
                runs.append((position, after, current))
            position, current = after, store.state
        if current is not None and position < block.end:
            runs.append((position, block.end, current))
    runs.sort()
    merged: list[tuple[int, int, int]] = []
    for start, end, state in runs:
        if merged and merged[-1][2] == state and merged[-1][1] >= start:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end), state)
        elif merged and start < merged[-1][1]:
            if end > merged[-1][1]:
                merged.append((merged[-1][1], end, state))
        else:
            merged.append((start, end, state))
    return merged


def chain_runs(
    runs: Iterable[tuple[int, int, int]], covers: Callable[[int], bool]
) -> list[tuple[int, int]]:
    """Contiguous ``(start, end)`` ranges of the runs whose state satisfies ``covers``."""
    ranges: list[tuple[int, int]] = []
    for start, end, state in sorted(runs):
        if not covers(state):
            continue
        if ranges and ranges[-1][1] == start:
            ranges[-1] = (ranges[-1][0], end)
        else:
            ranges.append((start, end))
    return ranges


# ------------------------------------------------------------ landing pads


@dataclass(frozen=True)
class PadBlock:
    """A basic block for :func:`locate_catch_blocks`.

    ``ops`` are ``("copy", dst, src)``, ``("clobber", dst)`` and
    ``("call", target)`` in order; ``branch`` is the closing conditional
    ``(register, value, is_equality, true_target, false_target)`` or ``None``,
    in which case control continues to ``successors``.
    """

    start: int
    ops: tuple[tuple, ...] = ()
    successors: tuple[int, ...] = ()
    branch: tuple[str, int, bool, int, int] | None = None


@dataclass
class _Path:
    block: int
    registers: frozenset[str]
    equal: int | None
    excluded: frozenset[int]
    entry: int
    key: tuple = field(init=False)

    def __post_init__(self) -> None:
        self.key = (self.block, self.registers, self.equal, self.excluded)


def index_pad_blocks(blocks: Iterable[PadBlock]) -> dict[int, PadBlock]:
    """``{start: block}`` for :func:`locate_catch_blocks` (the last block wins for a repeated start)."""
    return {block.start: block for block in blocks}


def locate_catch_blocks(
    blocks: Sequence[PadBlock] | Mapping[int, PadBlock],
    pad: int,
    selector: str,
    filters: Iterable[int],
    is_begin_catch: Callable[[int], bool],
    *,
    max_states: int = MAX_PAD_STATES,
) -> dict[int, int]:
    """Map type filters to the start of the block where their catch clause begins.

    The walk starts at ``pad`` with the selector in ``selector`` and tracks
    which registers hold it.  An equality test on such a register splits the
    path; a path that reaches a call to ``__cxa_begin_catch`` (per
    ``is_begin_catch``) belongs to the filter it was tested equal to, or to
    the only filter its failed tests leave.  The catch begins at the target
    of the last deciding branch (the pad itself when nothing was tested).
    ``blocks`` may be a prebuilt ``{start: block}`` index, so that many pads
    of one function do not each rebuild it.
    """
    wanted = frozenset(filters)
    by_start = blocks if isinstance(blocks, Mapping) else index_pad_blocks(blocks)
    found: dict[int, int] = {}
    stack = [_Path(pad, frozenset((selector,)), None, frozenset(), pad)]
    seen: set[tuple] = set()
    while stack and len(seen) < max_states:
        path = stack.pop()
        if path.key in seen:
            continue
        seen.add(path.key)
        block = by_start.get(path.block)
        if block is None:
            continue
        registers = path.registers
        reached = False
        for op in block.ops:
            if op[0] == "copy":
                registers = registers | {op[1]} if op[2] in registers else registers - {op[1]}
            elif op[0] == "clobber":
                registers = registers - {op[1]}
            elif op[0] == "call" and is_begin_catch(op[1]):
                reached = True
                break
        if reached:
            choice = path.equal
            if choice is None:
                left = wanted - path.excluded
                choice = next(iter(left)) if len(left) == 1 else None
            if choice is not None and choice in wanted and choice not in found:
                found[choice] = path.entry
            continue
        if block.branch is not None:
            register, value, equality, when_true, when_false = block.branch
            if register in registers:
                same, other = (when_true, when_false) if equality else (when_false, when_true)
                if path.equal is None or path.equal == value:
                    if value not in path.excluded:
                        stack.append(_Path(same, registers, value, path.excluded, same))
                if path.equal != value:
                    stack.append(_Path(other, registers, path.equal, path.excluded | {value}, other))
            else:
                for target in (when_false, when_true):
                    stack.append(_Path(target, registers, path.equal, path.excluded, path.entry))
        else:
            for target in reversed(block.successors):
                stack.append(_Path(target, registers, path.equal, path.excluded, path.entry))
    return found
