"""Seeded fuzzing: every parser either succeeds or raises ParseError (nothing else), deterministically.

Each parser gets at least 2000 inputs from ``random.Random(42)``: random bytes plus
mutations (bit flips, boundary values, truncation, insertion, duplication) of
valid seeds: hand-encoded structures and the compiled tables of the suite's own test program.
"""

from __future__ import annotations

import random
import struct
from typing import Any, Callable

import pytest

from ef_hostile import itanium_bomb, msvc_bomb
from ef_synthetic import UNWIND_VECTORS, chained_unwind_image
from ef_vectors import FH3_CHUNKS, FH4_CHUNKS, IMAGE_BASE_X86, X86_CHUNKS, sparse_image
from exception_flow.core import cxx_eh, eh_frame, models, recover, seh_x86, unwind_x64
from exception_flow.core.errors import ParseError
from exception_flow.core.reader import ByteReader

ITERATIONS = 2000
BOUNDARY_BYTES = (0x00, 0x01, 0x02, 0x7E, 0x7F, 0x80, 0x81, 0xFE, 0xFF)
BOUNDARY_WORDS = (0, 1, 2, 4, 8, 0x7F, 0x80, 0xFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF)


def random_bytes(rng: random.Random, limit: int = 192) -> bytes:
    return bytes(rng.getrandbits(8) for _ in range(rng.randint(0, limit)))


def mutate(rng: random.Random, seed: bytes, region: tuple[int, int] | None = None) -> bytes:
    """Apply 1-6 random edits, confined to ``region`` (start, end) when given."""
    data = bytearray(seed)
    lo, hi = region if region is not None else (0, len(data))
    for _ in range(rng.randint(1, 6)):
        if hi <= lo:
            break
        position = rng.randrange(lo, hi)
        choice = rng.random()
        if choice < 0.35:
            data[position] = rng.getrandbits(8)
        elif choice < 0.55:
            data[position] = rng.choice(BOUNDARY_BYTES)
        elif choice < 0.7 and position + 4 <= len(data):
            data[position : position + 4] = struct.pack("<I", rng.choice(BOUNDARY_WORDS + (len(data), position)))
        elif choice < 0.8:
            data[position] ^= 1 << rng.randrange(8)
        elif region is None and choice < 0.88:
            del data[position:]
            hi = len(data)
        elif region is None and choice < 0.95:
            data.insert(position, rng.getrandbits(8))
            hi = len(data)
        elif region is None:
            chunk = data[position : position + rng.randint(1, 16)]
            data[position:position] = chunk
            hi = len(data)
    return bytes(data)


def fuzz(
    parse: Callable[[bytes], Any],
    seeds: list[bytes],
    *,
    rng_seed: int = 42,
    region: tuple[int, int] | None = None,
    raw_limit: int = 192,
    iterations: int = ITERATIONS,
) -> dict[str, int]:
    """Run ``parse`` over random and mutated inputs; only ParseError may escape."""
    rng = random.Random(rng_seed)
    outcomes = {"ok": 0, "error": 0}
    for iteration in range(iterations):
        if region is None and iteration % 4 == 0:
            data = random_bytes(rng, raw_limit)
        else:
            data = mutate(rng, rng.choice(seeds), region)
        try:
            first = parse(data)
        except ParseError as exc:
            outcomes["error"] += 1
            assert isinstance(exc.message, str)
            with pytest.raises(ParseError) as again:
                parse(data)
            assert str(again.value) == str(exc), "non-deterministic error"
            continue
        except Exception as exc:  # pragma: no cover - this is the failure being hunted
            pytest.fail(f"iteration {iteration}: {type(exc).__name__}: {exc} for input {data[:64].hex()}...")
        outcomes["ok"] += 1
        if iteration % 8 == 0:
            assert parse(data) == first, "non-deterministic result"
    assert sum(outcomes.values()) == iterations
    return outcomes


# -------------------------------------------------------------------- reader


def _reader_ops(data: bytes) -> tuple[Any, ...]:
    reader = ByteReader(data)
    results = []
    for op in data[:24]:
        name = ("u8", "u16", "u32", "u64", "s16", "s32", "s64", "uleb128", "sleb128", "cstring")[op % 10]
        method = getattr(reader, name)
        results.append(method(16) if name == "cstring" else method())
    return tuple(results)


def test_fuzz_byte_reader():
    seeds = [bytes(range(64)), b"\x80\x80\x80\x01" * 8, b"abc\x00def\x00" * 4, b"\xff" * 40]
    outcomes = fuzz(_reader_ops, seeds)
    assert outcomes["ok"] and outcomes["error"]


def _fh4_ints(data: bytes) -> tuple[int, ...]:
    reader = ByteReader(data)
    values = []
    while reader.remaining:
        values.append(cxx_eh.read_fh4_uint(reader))
    return tuple(values)


def test_fuzz_fh4_integers():
    seeds = [b"".join(cxx_eh.encode_fh4_uint(v) for v in (0, 127, 128, 16383, 16384, 2**21, 2**28, 2**32 - 1))]
    outcomes = fuzz(_fh4_ints, seeds)
    assert outcomes["ok"] and outcomes["error"]


# ------------------------------------------------------------------ x64 data


def _pdata_seed() -> bytes:
    return struct.pack("<9I", 0x1000, 0x1040, 0x3000, 0x1040, 0x1100, 0x3011, 0, 0, 0)


def test_fuzz_pdata():
    outcomes = fuzz(lambda d: unwind_x64.parse_pdata(d, 0x5000), [_pdata_seed()])
    assert outcomes["ok"]
    fuzz(lambda d: unwind_x64.parse_pdata(d, strict=True), [_pdata_seed()], rng_seed=43)


UNWIND_SEEDS = [bytes.fromhex(blob) for _, blob, _ in UNWIND_VECTORS] + [
    bytes.fromhex(blob) for rva, blob in FH4_CHUNKS if rva in (0x22018, 0x22060)
]


def test_fuzz_unwind_info():
    outcomes = fuzz(lambda d: unwind_x64.parse_unwind_info(d, 0), UNWIND_SEEDS)
    assert outcomes["ok"] and outcomes["error"]


def _round_trip_unwind(data: bytes) -> bytes:
    info = unwind_x64.parse_unwind_info(data, 0)
    built = unwind_x64.build_unwind_info(info)
    assert unwind_x64.parse_unwind_info(built, 0) == info
    return built


def test_fuzz_unwind_round_trip():
    """Whatever parses must rebuild to bytes that parse back to the same structure."""
    outcomes = fuzz(_round_trip_unwind, UNWIND_SEEDS, rng_seed=44)
    assert outcomes["ok"]


def _chain_seed() -> bytes:
    return chained_unwind_image()  # chained unwind info at 0x10 -> its parent at 0x40


def test_fuzz_unwind_chains():
    outcomes = fuzz(lambda d: unwind_x64.resolve_chain(d, 0x10), [_chain_seed()], region=(0x10, 0x50))
    assert outcomes["ok"] and outcomes["error"]


def test_fuzz_c_scope_table():
    seed = unwind_x64.build_c_scope_table(
        [unwind_x64.CScopeRecord(0x10, 0x20, 0x30, 0), unwind_x64.CScopeRecord(0x10, 0x28, 1, 0x28)]
    )
    outcomes = fuzz(lambda d: unwind_x64.parse_c_scope_table(d, 0), [seed])
    assert outcomes["ok"] and outcomes["error"]


# ------------------------------------------------------------------ x86 SEH


def _eh3_seed() -> bytes:
    return seh_x86.build_scopetable3(
        [seh_x86.ScopeEntry(-1, 0x401010, 0x401020), seh_x86.ScopeEntry(0, 0, 0x401030), seh_x86.ScopeEntry(1, 5, 6)]
    )


def test_fuzz_scopetable3():
    is_code = lambda a: 0x401000 <= a < 0x402000  # noqa: E731
    outcomes = fuzz(lambda d: seh_x86.parse_scopetable3(d, 0, is_code=is_code), [_eh3_seed()])
    assert outcomes["ok"]
    fuzz(lambda d: seh_x86.parse_scopetable3(d, 0, count=2), [_eh3_seed()], rng_seed=45)


def test_fuzz_scopetable4_with_cookie():
    image = sparse_image(X86_CHUNKS)
    seed = bytes(image[0x1B000:0x1B100])
    cookie = 0xBB40E64E
    encoded = seh_x86.encode_scopetable_pointer(IMAGE_BASE_X86 + 0x1B098, cookie)
    parse = lambda d: seh_x86.parse_eh4_scopetable(d, encoded, cookie, base=IMAGE_BASE_X86 + 0x1B000)  # noqa: E731
    outcomes = fuzz(parse, [seed], region=(0x98, 0xD0))
    assert outcomes["ok"] and outcomes["error"]
    fuzz(lambda d: seh_x86.parse_scopetable4(d, 0), [seed[0x98:]], rng_seed=46)


def test_fuzz_frame_cookie_check():
    headers = (
        seh_x86.EH4Header(-0x1C, 0, -0x30, 8),
        seh_x86.EH4Header(seh_x86.NO_GS_COOKIE, 0, -0x30, 8),
        seh_x86.EH4Header(-0x1C, 0, 0x40, 8),
    )
    ebp = 0x19FF40
    frame = bytearray(0x60)
    struct.pack_into("<I", frame, 0x24, seh_x86.encode_frame_cookie(0x1234, ebp, 0))
    struct.pack_into("<I", frame, 0x10, seh_x86.encode_frame_cookie(0x1234, ebp, 8))

    def parse(data: bytes) -> Any:
        header = headers[data[0] % 3] if data else headers[0]
        return seh_x86.check_frame_cookies(header, data, ebp - 0x40, ebp, 0x1234)

    outcomes = fuzz(parse, [bytes(frame)])
    assert outcomes["ok"] and outcomes["error"]


# ------------------------------------------------------------------ C++ EH


def test_fuzz_funcinfo4_msvc():
    image = sparse_image(FH4_CHUNKS)
    seed = bytes(image[0x22000:0x25000])
    parse = lambda d: cxx_eh.parse_funcinfo4(d, 0x74, base=0x22000, function_start=0x1150)  # noqa: E731
    outcomes = fuzz(parse, [seed], region=(0x74, 0xC0))
    assert outcomes["ok"] and outcomes["error"]


def test_fuzz_funcinfo4_raw():
    image = sparse_image(FH4_CHUNKS)
    seed = bytes(image[0x22074:0x220C0])
    outcomes = fuzz(lambda d: cxx_eh.parse_funcinfo4(d, 0, base=0x22074), [seed], rng_seed=47)
    assert outcomes["error"]


def test_fuzz_funcinfo3_x64_msvc():
    image = sparse_image(FH3_CHUNKS)
    seed = bytes(image[0x17000:0x22B20])
    parse = lambda d: cxx_eh.parse_funcinfo(d, 0x310, x64=True, base=0x17000)  # noqa: E731
    outcomes = fuzz(parse, [seed], region=(0x310, 0x338))
    assert outcomes["ok"] and outcomes["error"]
    outcomes = fuzz(parse, [seed], region=(0x8FD4, 0x9060), rng_seed=48)
    assert outcomes["ok"] and outcomes["error"]


def test_fuzz_funcinfo3_x86_msvc():
    image = sparse_image(X86_CHUNKS)
    seed = bytes(image[0x1B000:0x1C940])
    base = IMAGE_BASE_X86 + 0x1B000
    parse = lambda d: cxx_eh.parse_funcinfo(d, 0x100, base=base)  # noqa: E731
    outcomes = fuzz(parse, [seed], region=(0xCC, 0x154))
    assert outcomes["ok"] and outcomes["error"]


def test_fuzz_funcinfo_raw_bytes():
    fuzz(lambda d: cxx_eh.parse_funcinfo(d, 0, x64=bool(len(d) % 2)), [bytes(40)], rng_seed=49)


def test_fuzz_cxx_pipeline():
    """Parsed FuncInfo4 data flows through region recovery and rebuilding without surprises."""
    image = sparse_image(FH4_CHUNKS)
    seed = bytes(image[0x22000:0x25000])

    def pipeline(data: bytes) -> Any:
        info = cxx_eh.parse_funcinfo4(data, 0x74, base=0x22000, function_start=0x1150)
        regions = recover.regions_from_funcinfo(info, image_base=0x140000000, chunk_end=lambda ip: ip + 0x10)
        return info, models.regions_to_json(regions)

    fuzz(pipeline, [seed], region=(0x74, 0xC0), rng_seed=50)


# ------------------------------------------------------------- DWARF / GCC


def _eh_frame_seed() -> bytes:
    cie = eh_frame.CIE("zPLR", 1, -8, 16, fde_encoding=0x1B, lsda_encoding=0x1B, personality_encoding=0x9B,
                       personality=0x6000, initial_instructions=bytes.fromhex("0c070890010000"))  # fmt: skip
    plain = eh_frame.CIE("zR", 1, -8, 16, fde_encoding=0x1B, initial_instructions=bytes.fromhex("0c070890010000"))
    records = [
        cie,
        eh_frame.FDE(cie, 0x1130, 0x42, 0x3000, instructions=bytes.fromhex("410e108602430d06")),
        plain,
        eh_frame.FDE(plain, 0x1180, 0x10, None),
        eh_frame.FDE(plain, 0x1200, 0x30, None, instructions=b"\x00\x00\x00"),
    ]
    return eh_frame.build_eh_frame(records, 0x2000, terminator=True)


def test_fuzz_eh_frame_section():
    outcomes = fuzz(lambda d: eh_frame.parse_eh_frame_section(d, 0x2000), [_eh_frame_seed()])
    assert outcomes["ok"]
    fuzz(lambda d: eh_frame.parse_eh_frame(d, 0x2000, strict=True), [_eh_frame_seed()], rng_seed=51)
    fuzz(lambda d: eh_frame.parse_eh_frame_section(d, 0, address_size=4, big_endian=True), [_eh_frame_seed()], rng_seed=52)


def test_fuzz_cie_and_fde():
    ctx = eh_frame.EncodingContext(data_addr=0x2000)
    seed = _eh_frame_seed()
    outcomes = fuzz(lambda d: eh_frame.parse_cie(d, 0, ctx), [seed], rng_seed=53)
    assert outcomes["ok"] and outcomes["error"]
    fde_offset = 4 + int.from_bytes(seed[:4], "little")
    outcomes = fuzz(lambda d: eh_frame.parse_fde(d, fde_offset, ctx), [seed], rng_seed=54)
    assert outcomes["ok"] and outcomes["error"]


def _lsda_seed() -> bytes:
    sites = [
        eh_frame.CallSite(0x04, 0x05, 0, 0),
        eh_frame.CallSite(0x10, 0x0A, 0x30, 3),
        eh_frame.CallSite(0x20, 0x05, 0x50, 0),
        eh_frame.CallSite(0x28, 0x04, 0x58, 5),
    ]
    actions = [eh_frame.ActionRecord(0, 2, 0), eh_frame.ActionRecord(2, 1, -3), eh_frame.ActionRecord(4, -1, 0)]
    lsda = eh_frame.LSDA(0, 0, 0xFF, 0x9B, 0x01, sites, actions, [0x6100, 0], [(-1, [1])])
    return eh_frame.build_lsda(lsda, eh_frame.EncodingContext(data_addr=0x3000, func_base=0x1130))


def test_fuzz_lsda():
    ctx = eh_frame.EncodingContext(data_addr=0x3000, func_base=0x1130)
    seed = _lsda_seed()
    assert eh_frame.parse_lsda(seed, 0, ctx).type_table == [0x6100, 0]
    outcomes = fuzz(lambda d: eh_frame.parse_lsda(d, 0, ctx), [seed])
    assert outcomes["ok"] and outcomes["error"]


def test_fuzz_lsda_pipeline():
    ctx = eh_frame.EncodingContext(data_addr=0x3000, func_base=0x1130)

    def pipeline(data: bytes) -> Any:
        lsda = eh_frame.parse_lsda(data, 0, ctx)
        regions = recover.regions_from_lsda(lsda, include_cleanups=True, type_name=lambda v, i: f"t{v:x}")
        try:
            rebuilt = eh_frame.build_lsda(lsda, ctx)
        except ValueError:  # overlapping tables parse, but cannot be laid out again
            rebuilt = b""
        if rebuilt:
            again = eh_frame.parse_lsda(rebuilt, 0, ctx)
            assert again.call_sites == lsda.call_sites and again.type_table == lsda.type_table
        return lsda, models.regions_to_json(regions), len(rebuilt)

    fuzz(pipeline, [_lsda_seed()], rng_seed=55)


# -------------------------------------------------------------- stored JSON


def test_fuzz_stored_regions():
    regions = [
        models.TryRegion(0x1010, 0x1020, [models.Handler(0x1030, "except", None, 0x2000)], "x64-seh", 0x1000, 1),
        models.TryRegion(0x3000, 0x3010, [models.Handler(0x4000, "catch", "int")], "msvc-fh4"),
    ]
    seed = models.regions_to_json(regions).encode()

    def parse(data: bytes) -> Any:
        return models.regions_from_json(data.decode("latin-1"))

    outcomes = fuzz(parse, [seed])
    assert outcomes["ok"] and outcomes["error"]


def test_fuzz_x86_scanner():
    targets = {0x401380: "eh4", 0x402500: "eh3", 0x402570: "cxx3"}
    seed = bytes(sparse_image(X86_CHUNKS)[0x11F0:0x1210])

    def scan(data: bytes) -> Any:
        sites = recover.scan_x86_sites(data, 0x4011F0, targets)
        return sites, recover.stub_owner(recover.immediate_sites(data, 0x4011F0), 0x4011FD)

    fuzz(scan, [seed])


# ---------------------------------------------------------- 1.1 parsers


def test_fuzz_pe_headers_and_safeseh():
    from exception_flow.core import pe

    image = bytearray(0x3000)
    headers = pe.build_pe_headers(0x14C, pe32_plus=False, image_base=0x400000, directories={10: (0x2000, 0x40)})
    image[: len(headers)] = headers
    image[0x2000:0x2004] = struct.pack("<I", 0x48)
    image[0x2040:0x2048] = struct.pack("<II", 0x402100, 2)
    image[0x2100:0x2108] = struct.pack("<II", 0x1200, 0x1300)
    seed = bytes(image[:0x2108])

    def parse(data: bytes) -> Any:
        parsed = pe.parse_pe_headers(data)
        return parsed, pe.parse_safeseh_table(data, parsed, image_base=0x400000)

    assert parse(seed)[1] == [0x1200, 0x1300]
    outcomes = fuzz(parse, [seed], region=(0, 0x200))
    assert outcomes["ok"] and outcomes["error"]
    fuzz(parse, [seed], region=(0x2000, 0x2108), rng_seed=43)


def test_fuzz_arm64_xdata_and_pdata():
    from exception_flow.core import arm64_unwind

    seeds = [
        arm64_unwind.build_arm64_xdata(0x80, bytes.fromhex("e1e3e3e4"), epilogs=(arm64_unwind.EpilogScope(0x70, 1),),
                                       handler_rva=0x2000, handler_data=b"\x01\x00\x00\x00"),  # fmt: skip
        arm64_unwind.build_arm64_xdata(0x40, bytes(8), single_epilog_index=1),
        arm64_unwind.build_arm64_xdata(0x40, bytes(4), extended=True),
    ]
    outcomes = fuzz(lambda d: arm64_unwind.parse_arm64_xdata(d, 0), seeds)
    assert outcomes["ok"] and outcomes["error"]
    fuzz(lambda d: arm64_unwind.parse_arm64_pdata(d, 0x1000), [struct.pack("<IIII", 0x1000, 0x5000, 0x1100, 0x21)])


def test_fuzz_compact_unwind():
    from exception_flow.core import compact_unwind

    flag = compact_unwind.UNWIND_HAS_LSDA
    seeds = [
        compact_unwind.build_unwind_info([(0x1000, 0x04000000), (0x1040, flag | 0x10000000)], end=0x1100,
                                         personalities=(0x8000,), lsdas=((0x1040, 0x3000),), common=(0x04000000,)),
        compact_unwind.build_unwind_info([(0x1000, flag)], end=0x1100, lsdas=((0x1000, 0x3000),), compressed=False),
    ]  # fmt: skip
    outcomes = fuzz(compact_unwind.parse_unwind_info, seeds)
    assert outcomes["ok"] and outcomes["error"]


def test_fuzz_arm_ehabi():
    from exception_flow.core import arm_ehabi

    exidx = arm_ehabi.build_exidx_entry(0x10001, 0x20000) + arm_ehabi.build_exidx_entry(0x10100, 0x20008, extab=0x21000)
    fuzz(lambda d: arm_ehabi.parse_exidx(d, 0x20000), [exidx])
    extab = struct.pack("<III", 0x7FFFF000, 0x01B0B0B0, 0xB0B0B0B0) + bytes(8)
    outcomes = fuzz(lambda d: arm_ehabi.parse_extab_entry(d, 0, 0x21000), [extab, struct.pack("<II", 0x8101B0B0, 0)])
    assert outcomes["ok"] and outcomes["error"]


def test_fuzz_elf_headers():
    from exception_flow.core import elf

    headers = [elf.ProgramHeader(elf.PT_LOAD, 0, 0x400000, 0x1000, 0x1000, 5), elf.ProgramHeader(elf.PT_GNU_EH_FRAME, 0, 1, 2, 3, 4)]
    seeds = [elf.build_elf_header(headers), elf.build_elf_header(headers, is64=False, big_endian=True)]
    outcomes = fuzz(elf.parse_elf_header, seeds)
    assert outcomes["ok"] and outcomes["error"]
    fuzz(lambda d: elf.parse_dynamic(d, is64=True, big_endian=False), [struct.pack("<QQQQ", 3, 0x404000, 0, 0)])


def test_fuzz_eh_frame_hdr_and_target2_lsda():
    ctx = eh_frame.EncodingContext(data_addr=0x402800)
    seed = eh_frame.build_eh_frame_hdr(0x402000, [(0x401000, 0x402018), (0x401100, 0x402040)], ctx)
    outcomes = fuzz(lambda d: eh_frame.parse_eh_frame_hdr(d, ctx), [seed])
    assert outcomes["ok"] and outcomes["error"]
    lsda = bytes((0xFF, 0x00, 0x0E, 0x01, 0x04, 0x00, 0x10, 0x20, 0x01, 0x01, 0x01, 0x7F, 0x00)) + struct.pack("<III", 0xF3, 0x1EF, 0)
    actx = eh_frame.EncodingContext(address_size=4, data_addr=0x30000, func_base=0x10000)
    for mode in ("rel", "abs"):
        fuzz(lambda d: eh_frame.parse_lsda(d, 0, actx, ttype_target2=mode), [lsda], rng_seed=7)


def test_fuzz_demanglers():
    from exception_flow.core.demangle import itanium_type_name, msvc_type_name

    msvc_seeds = [b".?AV?$basic_string@DU?$char_traits@D@std@@V?$allocator@D@2@@std@@", b".PEAVCException@@", b".?AV?$A@$0BA@@@",
                  msvc_bomb(10).encode(), msvc_bomb(2).encode()]  # fmt: skip
    itanium_seeds = [b"NSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE", b"3FooIiS_E", b"PKc", b"3FooILin5EE",
                     itanium_bomb(10).encode(), itanium_bomb(2).encode()]  # fmt: skip
    for parse, seeds in ((msvc_type_name, msvc_seeds), (itanium_type_name, itanium_seeds)):
        def run(data: bytes, parse: Any = parse) -> Any:
            result = parse(data.decode("latin-1"))
            assert result is None or isinstance(result, str)
            return result

        fuzz(run, seeds, raw_limit=64)


def test_fuzz_flow_analyses():
    from exception_flow.core import flow

    def blocks_from(data: bytes) -> list[flow.Block]:
        blocks = []
        for index in range(0, len(data) - 3, 4):
            start = index * 4
            successors = tuple((data[index + k] % 16) * 16 for k in (1, 2) if data[index + k] & 0x80)
            stores = (flow.StateStore(start + (data[index + 3] & 7), 2, (data[index + 3] >> 3) - 8),) if data[index] & 1 else ()
            blocks.append(flow.Block(start, start + 16, successors, stores))
        return blocks

    def analyse(data: bytes) -> Any:
        blocks = blocks_from(data)
        runs = flow.propagate_states(blocks, 0, -1)
        for start, end, _ in runs:
            assert start < end
        pads = [flow.PadBlock(b.start, (("copy", "r1", "rdx"),) if b.stores else (("call", 0xBEEF),), b.successors,
                              ("rdx", b.start % 3, bool(b.start & 16), b.start + 16, b.start + 32) if b.start & 32 else None)
                for b in blocks]  # fmt: skip
        return runs, flow.locate_catch_blocks(pads, 0, "rdx", {0, 1, 2}, lambda a: a == 0xBEEF)

    fuzz(analyse, [bytes(range(64))], raw_limit=96)


# ------------------------------------------------ amplification invariants


def _copied_bytes(cies: list[eh_frame.CIE], fdes: list[eh_frame.FDE]) -> int:
    """CFA bytes held by the distinct CIE objects (listed or used by an FDE) plus those of the FDEs."""
    distinct = {id(cie): cie for cie in cies + [fde.cie for fde in fdes]}
    return sum(len(cie.initial_instructions) for cie in distinct.values()) + sum(len(fde.instructions) for fde in fdes)


def test_fuzz_eh_frame_section_copies_are_bounded():
    from ef_hostile import overlapping_cie_eh_frame

    def parse(data: bytes) -> Any:
        parsed = eh_frame.parse_eh_frame_section(data, 0x2000)
        assert _copied_bytes(parsed.cies, parsed.fdes) <= 2 * len(data)
        return parsed

    outcomes = fuzz(parse, [_eh_frame_seed(), overlapping_cie_eh_frame(0x300)], rng_seed=56)
    assert outcomes["ok"]


def test_fuzz_parse_fdes():
    from ef_hostile import embedding_cie_eh_frame

    ctx = eh_frame.EncodingContext(data_addr=0x2000)

    def parse(data: bytes) -> Any:
        fdes, errors = eh_frame.parse_fdes(data, range(len(data)), ctx)  # every offset of the data
        assert _copied_bytes([], fdes) <= 2 * len(data) and len(fdes) + len(errors) == len(data)
        return fdes, [(offset, str(exc)) for offset, exc in errors]

    seeds = [_eh_frame_seed(), embedding_cie_eh_frame(6)[0], embedding_cie_eh_frame(6, greedy=True)[0]]
    outcomes = fuzz(parse, seeds, rng_seed=57)
    assert outcomes["ok"]


def _aliased_seeds() -> tuple[bytes, bytes, bytes]:
    from ef_hostile import aliased_fh3, aliased_fh4

    name = b".?AV" + b"x" * 60 + b"@@"
    return (bytes(aliased_fh3(3, 6, x64=True, name=name, adjectives=9)[0]),
            bytes(aliased_fh3(3, 6, x64=False, name=name, step=1)[0]), aliased_fh4(3, 6, name=name))  # fmt: skip


def test_fuzz_aliased_funcinfo_tables():
    fh3_x64, fh3_x86, fh4 = _aliased_seeds()
    outcomes = fuzz(lambda d: cxx_eh.parse_funcinfo(d, 0, x64=True, max_catches=64, max_name_bytes=4096), [fh3_x64],
                    rng_seed=58)  # fmt: skip
    assert outcomes["ok"] and outcomes["error"]
    outcomes = fuzz(lambda d: cxx_eh.parse_funcinfo(d, 0, base=0x400000, max_catches=64), [fh3_x86], rng_seed=59)
    assert outcomes["ok"] and outcomes["error"]
    outcomes = fuzz(lambda d: cxx_eh.parse_funcinfo4(d, 0, max_catches=64, max_name_bytes=4096), [fh4], rng_seed=60)
    assert outcomes["ok"] and outcomes["error"]


def test_fuzz_funcinfo_regions_hold_a_bounded_number_of_handlers(monkeypatch):
    from ef_hostile import aliased_fh3

    monkeypatch.setattr(recover, "MAX_FUNCINFO_HANDLER_REFS", 96)
    seed = bytes(aliased_fh3(2, 8, x64=True, name=b".H", ip_rows=8)[0])

    def pipeline(data: bytes) -> Any:
        info = cxx_eh.parse_funcinfo(data, 0, x64=True)
        regions = recover.regions_from_funcinfo(info, image_base=0x140000000, chunk_end=lambda ip: ip + 0x10)
        assert sum(len(region.handlers) for region in regions) <= 96
        return models.regions_to_json(regions)

    assert len(models.regions_from_json(pipeline(seed))) == 8  # 2 blocks x 4 runs of 8 handlers
    outcomes = fuzz(pipeline, [seed], rng_seed=61)
    assert outcomes["ok"] and outcomes["error"]


def test_fuzz_compact_unwind_shared_pages():
    from exception_flow.core import compact_unwind

    from ef_hostile import shared_array_unwind_info, shared_page_unwind_info

    seeds = [shared_page_unwind_info(3, 8, lsdas=2), shared_page_unwind_info(2, 2, encodings=8),
             shared_array_unwind_info(3, entries=False, words=16), shared_array_unwind_info(3, entries=True, words=16)]  # fmt: skip

    def parse(data: bytes) -> Any:
        info = compact_unwind.parse_unwind_info(data)
        offsets = [entry.function_offset for entry in info.entries]
        assert len(offsets) <= len(data) // 4 and offsets == sorted(set(offsets))  # unique, increasing
        return info

    outcomes = fuzz(parse, seeds, rng_seed=62)
    assert outcomes["ok"] and outcomes["error"]


def _spec_lsda_seed() -> bytes:
    """32 call sites sharing a chain of 16 exception specifications that each allow 64 types."""
    sites = [eh_frame.CallSite(4 * index, 4, 0x40, 1) for index in range(32)]
    actions = [eh_frame.ActionRecord(2 * index, -1, 1, 2 * index + 2) for index in range(15)] + [eh_frame.ActionRecord(30, -1, 0)]
    types = [0x7000 + 0x10 * index for index in range(64)]
    lsda = eh_frame.LSDA(0, 0, 0xFF, 0x03, 0x01, sites, actions, types, [(-1, list(range(1, 65)))])
    return eh_frame.build_lsda(lsda, eh_frame.EncodingContext(func_base=0x1000))


def test_fuzz_lsda_handler_budget_counts_specifications():
    ctx = eh_frame.EncodingContext(func_base=0x1000)
    seed = _spec_lsda_seed()

    def pipeline(data: bytes) -> Any:
        lsda = eh_frame.parse_lsda(data, 0, ctx)
        regions = recover.regions_from_lsda(lsda, include_cleanups=True, max_handlers=4096)
        charged = sum(1 + len(handler.spec_types) for region in regions for handler in region.handlers)
        assert charged <= 4096
        return models.regions_to_json(regions)

    assert len(models.regions_from_json(pipeline(seed))) == 3  # 16 x (1 + 64) per call site: three fit in 4096
    outcomes = fuzz(pipeline, [seed], rng_seed=63)
    assert outcomes["ok"] and outcomes["error"]
