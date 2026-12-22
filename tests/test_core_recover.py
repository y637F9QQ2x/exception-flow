"""Converting parsed metadata into TryRegions, plus the name and code-pattern helpers."""

from __future__ import annotations

import os
import random
import struct
import time

import pytest

from ef_vectors import (
    FH3_CHUNKS,
    FH4_CHUNKS,
    FH4_KAT_CXX,
    FH4_KAT_CXX_END,
    FH4_KAT_SEH,
    IMAGE_BASE_X64,
    IMAGE_BASE_X86,
    X86_CHUNKS,
    X86_CXX_FRAME_HANDLER3,
    X86_EH_STUB_MOV,
    X86_KAT_SEH,
    X86_SEH_PROLOG4,
    sparse_image,
)
from exception_flow.core.cxx_eh import (
    UW4_DTOR_WITH_OBJ,
    UW4_NO_UW,
    FuncInfo,
    HandlerType,
    IPStateEntry,
    TryBlockMap,
    UnwindMapEntry,
    parse_funcinfo,
    parse_funcinfo4,
)
from exception_flow.core import recover
from exception_flow.core.eh_frame import LSDA, ActionRecord, CallSite
from exception_flow.core.errors import ParseError
from exception_flow.core.flow import chain_runs
from exception_flow.core.models import MAX_DETAIL_ITEMS, MAX_TYPE_NAME, Handler, TryRegion
from exception_flow.core.recover import (
    X86Site,
    branch_target,
    branch_target_arm64,
    classify_handler_name,
    classify_personality,
    classify_x86_handler_name,
    function_starts,
    imm32_before,
    immediate_sites,
    normalize_symbol_name,
    pretty_rtti_name,
    regions_from_c_scope_table,
    regions_from_funcinfo,
    regions_from_lsda,
    regions_from_scope_entries,
    regions_from_unwind_map,
    scan_x86_sites,
    state_ranges,
    stub_owner,
    summarize,
    try_block_handlers,
    windowed_matches,
)
from exception_flow.core.seh_x86 import ScopeEntry
from exception_flow.core.unwind_x64 import CScopeRecord, parse_c_scope_table


@pytest.mark.parametrize(
    "name,normalized",
    [
        ("__C_specific_handler", "c_specific_handler"),
        ("j___C_specific_handler", "c_specific_handler"),
        ("__imp___CxxFrameHandler4", "cxxframehandler4"),
        ("_imp__except_handler3", "except_handler3"),
        ("___CxxFrameHandler3", "cxxframehandler3"),
        ("@__security_check_cookie@4", "@__security_check_cookie"),
        ("__SEH_prolog4_GS", "seh_prolog4_gs"),
        ("  _except_handler4@16  ", "except_handler4"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalize_symbol_name(name, normalized):
    assert normalize_symbol_name(name) == normalized


@pytest.mark.parametrize(
    "name,kind",
    [
        ("__C_specific_handler", "seh"),
        ("__C_specific_handler_noexcept", "seh"),
        ("__GSHandlerCheck_SEH", "seh"),
        ("__CxxFrameHandler4", "cxx4"),
        ("__GSHandlerCheck_EH4", "cxx4"),
        ("__CxxFrameHandler3", "cxx3"),
        ("__CxxFrameHandler2", "cxx3"),
        ("__CxxFrameHandler", "cxx3"),
        ("__GSHandlerCheck_EH", "cxx3"),
        ("__GSHandlerCheck", "gs"),
        ("__gxx_personality_seh0", "gnu-seh"),
        ("__imp___gcc_personality_seh0", "gnu-seh"),
        ("_GCC_specific_handler", "gnu-seh"),
        ("rust_eh_personality", "gnu-seh"),
        ("sub_140001000", "unknown"),
        (None, "unknown"),
    ],
)
def test_classify_handler_name(name, kind):
    assert classify_handler_name(name) == kind


@pytest.mark.parametrize(
    "name,kind",
    [
        ("__except_handler3", "eh3"),
        ("_except_handler3", "eh3"),
        ("__except_handler4", "eh4"),
        ("__SEH_prolog4", "eh4"),
        ("__SEH_prolog4_GS", "eh4"),
        ("___CxxFrameHandler3", "cxx3"),
        ("__CxxFrameHandler", "cxx3"),
        ("_except_handler4_common", "eh4_common"),  # the stub that calls it is what functions register
        ("__imp___except_handler4_common", "eh4_common"),
        ("__SEH_prolog", "eh3"),  # VC7.x prolog helper (uses _except_handler3)
        ("main", "unknown"),
    ],
)
def test_classify_x86_handler_name(name, kind):
    assert classify_x86_handler_name(name) == kind


def test_imm32_before():
    code = b"\x6a\x0c\x68\x98\xb0\x41\x00\xe8\x77\x01\x00\x00"
    assert imm32_before(code, 7) == 0x41B098
    assert imm32_before(code, 6) is None  # not preceded by a push
    assert imm32_before(code, 4) is None  # too close to the start
    assert imm32_before(code, 13) is None  # past the end
    assert imm32_before(b"\xb8\x00\xb1\x41\x00", 5, b"\xb8") == 0x41B100
    assert imm32_before(b"\xb8\x00\xb1\x41\x00", 5) is None


def test_branch_target():
    assert branch_target(b"\xff\x25\x10\x00\x00\x00", 0x1000, True) == ("slot", 0x1016)
    assert branch_target(b"\xff\x25\xf0\xff\xff\xff", 0x1000, True) == ("slot", 0xFF6)
    assert branch_target(b"\xff\x25\x00\x20\x40\x00", 0x401000, False) == ("slot", 0x402000)
    assert branch_target(b"\x48\xff\x25\x10\x00\x00\x00", 0x1000, True) == ("slot", 0x1017)
    assert branch_target(b"\x48\xff\x25\x10\x00\x00\x00", 0x1000, False) is None
    assert branch_target(b"\xe9\xfb\xff\xff\xff", 0x1000, True) == ("jump", 0x1000)
    assert branch_target(b"\xeb\xfe", 0x1000, False) == ("jump", 0x1000)
    assert branch_target(b"\xe9\x00\x00\x00\x80", 0x1000, False) == ("jump", (0x1005 - 0x80000000) & 0xFFFFFFFF)
    for code in (b"", b"\xff", b"\xff\x25\x00", b"\x90\x90\x90\x90\x90\x90", b"\xe9\x00"):
        assert branch_target(code, 0x1000, True) is None


@pytest.mark.parametrize(
    "raw,pretty",
    [
        (".?AVruntime_error@std@@", "class std::runtime_error"),
        (".?AVexception@std@@", "class std::exception"),
        (".?AUMyStruct@@", "struct MyStruct"),
        (".?ATU@ns@@", "union ns::U"),
        (".?AW4Color@gfx@@", "enum gfx::Color"),
        (".H", "int"),
        ("._K", "unsigned __int64"),
        ("._N", "bool"),
        (".PEAD", "char *"),
        (".?AV?$vector@HV?$allocator@H@std@@@std@@", "class std::vector<int,class std::allocator<int> >"),
        (".PAVCException@@", "class CException *"),
        (".?AV?$weird", ".?AV?$weird"),
        (".?AV@@", ".?AV@@"),
        ("weird", "weird"),
        (None, None),
    ],
)
def test_pretty_rtti_name(raw, pretty):
    assert pretty_rtti_name(raw) == pretty


# ------------------------------------------------------------------ regions


def test_regions_from_c_scope_table():
    records = [CScopeRecord(0x1011, 0x1017, 0x2000, 0), CScopeRecord(0x1011, 0x101F, 0x2010, 0x101F),
               CScopeRecord(0x102D, 0x1037, 1, 0x1037)]  # fmt: skip
    regions = regions_from_c_scope_table(records, 0x140000000, 0x140001000)
    assert regions == [
        TryRegion(0x140001011, 0x140001017, [Handler(0x140002000, "finally")], "x64-seh", 0x140001000, 0),
        TryRegion(0x140001011, 0x14000101F, [Handler(0x14000101F, "except", None, 0x140002010)], "x64-seh", 0x140001000, 1),
        TryRegion(0x14000102D, 0x140001037, [Handler(0x140001037, "except")], "x64-seh", 0x140001000, 2),
    ]
    assert function_starts(regions) == [0x140002000, 0x140002010]


def test_regions_from_scope_entries():
    entries = [ScopeEntry(-2, 0x401234, 0x401242), ScopeEntry(0, 0, 0x40122A)]
    regions = regions_from_scope_entries(entries, 0x4011FD, 0x401270, "x86-eh4")
    whole = ("approximate",)  # no runs: the range is the whole function, and says so
    assert regions == [
        TryRegion(0x4011FD, 0x401270, [Handler(0x401242, "except", None, 0x401234)], "x86-eh4", 0x4011FD, 0, flags=whole),
        TryRegion(0x4011FD, 0x401270, [Handler(0x40122A, "finally")], "x86-eh4", 0x4011FD, 1, flags=whole, enclosing=0),
    ]
    assert regions[1].describe() == ("0x4011fd-0x401270 (whole function; exact range unknown) (level 1 inside level 0): "
                                     "__finally -> 0x40122a")  # fmt: skip
    assert function_starts(regions) == []  # x86 SEH code lives inside its function


def test_regions_from_scope_entries_with_runs_nest_levels():
    entries = [ScopeEntry(-2, 0x401234, 0x401242), ScopeEntry(0, 0, 0x40122A), ScopeEntry(-2, 0x401261, 0x401265)]
    runs = [(0x401200, 0x401208, -2), (0x401208, 0x401210, 0), (0x401210, 0x401218, 1), (0x401218, 0x401220, 0),
            (0x401220, 0x401228, -2)]  # fmt: skip
    regions = regions_from_scope_entries(entries, 0x4011FD, 0x401270, "x86-eh4", runs=runs, function_addr=0x4011FD)
    assert [(r.start_addr, r.end_addr, r.state, r.flags) for r in regions] == [
        (0x401208, 0x401220, 0, ()),  # level 0 encloses level 1: one contiguous range
        (0x401210, 0x401218, 1, ()),
        (0x4011FD, 0x401270, 2, ("approximate",)),  # the code never enters level 2
    ]
    assert all(r.function_addr == 0x4011FD for r in regions)
    loose = regions_from_scope_entries(entries[:1], 0x401234, 0x401234, "x86-eh3", unattributed=True)
    assert loose == [TryRegion(0x401234, 0x401234, [Handler(0x401242, "except", None, 0x401234)], "x86-eh3", None, 0,
                               flags=("unattributed",))]  # fmt: skip
    looping = [ScopeEntry(1, 0, 0x10), ScopeEntry(0, 0, 0x20)]  # corrupt enclosing levels must not loop
    assert len(regions_from_scope_entries(looping, 0, 0x40, "x86-eh3", runs=[(0, 8, 1)])) == 2


def test_state_ranges():
    entries = [IPStateEntry(0x1030, -1), IPStateEntry(0x1010, 1), IPStateEntry(0x1010, 2), IPStateEntry(0x2000, 3)]
    ends = {0x1010: 0x1100, 0x1030: 0x1100, 0x2000: 0x2040}
    assert state_ranges(entries, ends.get) == [(0x1010, 0x1030, 2), (0x1030, 0x1100, -1), (0x2000, 0x2040, 3)]
    assert state_ranges(entries) == [(0x1010, 0x1030, 2), (0x1030, 0x2000, -1)]
    assert state_ranges([]) == []
    assert state_ranges([IPStateEntry(5, 0)], lambda ip: None) == []


def _funcinfo(ip_map: list[IPStateEntry]) -> FuncInfo:
    handlers = [HandlerType(9, ".?AVexception@std@@", 0, 0x3000, 0x9000), HandlerType(0x40, None, 0, 0x3100)]
    blocks = [TryBlockMap(1, 2, 3, handlers), TryBlockMap(5, 5, 6, [HandlerType(0, ".H", 0, 0x3200, 0x9100)])]
    return FuncInfo(3, 0x19930522, 7, [], blocks, ip_map)


def test_regions_from_funcinfo_with_ip_map():
    ip_map = [IPStateEntry(0x1000, -1), IPStateEntry(0x1010, 1), IPStateEntry(0x1020, 2), IPStateEntry(0x1030, 0),
              IPStateEntry(0x1040, 1), IPStateEntry(0x1050, 5), IPStateEntry(0x1060, -1)]  # fmt: skip
    regions = regions_from_funcinfo(_funcinfo(ip_map), image_base=0x10000, function_addr=0x11000, chunk_end=lambda ip: 0x1100)
    assert [(r.start_addr, r.end_addr, r.state) for r in regions] == [
        (0x11010, 0x11030, 1),  # states 1 and 2 merge
        (0x11040, 0x11050, 1),
        (0x11050, 0x11060, 5),
    ]
    assert regions[0].handlers == [
        Handler(0x13000, "catch", "const class std::exception &"),  # adjectives 9: const, reference
        Handler(0x13100, "catch_all"),
    ]
    assert regions[2].handlers == [Handler(0x13200, "catch", "int")] and regions[0].source == "msvc-fh3"
    assert function_starts(regions) == [0x13000, 0x13100, 0x13200]


def test_regions_from_funcinfo_without_ip_map():
    info = _funcinfo([])
    assert regions_from_funcinfo(info) == []
    regions = regions_from_funcinfo(info, function_addr=0x401000, function_range=(0x401000, 0x401100))
    assert [(r.start_addr, r.end_addr, r.state, len(r.handlers), r.flags) for r in regions] == [
        (0x401000, 0x401100, 1, 2, ("approximate",)),
        (0x401000, 0x401100, 5, 1, ("approximate",)),
    ]
    assert try_block_handlers(info.try_blocks[0], 0)[0].type_name == "const class std::exception &"
    runs = [(0x401010, 0x401020, 1), (0x401020, 0x401030, 2), (0x401030, 0x401040, -1)]  # x86 runs recovered from code
    exact = regions_from_funcinfo(info, function_addr=0x401000, function_range=(0x401000, 0x401100), state_runs=runs)
    assert [(r.start_addr, r.end_addr, r.state, r.flags) for r in exact] == [
        (0x401010, 0x401030, 1, ()),
        (0x401000, 0x401100, 5, ("approximate",)),  # state 5 never stored: whole function, flagged
    ]


def _lsda() -> LSDA:
    sites = [
        CallSite(0, 4, 0, 0, 0x1000, None),  # no landing pad
        CallSite(4, 8, 0x40, 1, 0x1004, 0x1040),  # catch(int) then catch(...)
        CallSite(12, 4, 0x50, 0, 0x100C, 0x1050),  # cleanup only
        CallSite(16, 4, 0x60, 5, 0x1010, 0x1060),  # exception spec, then cleanup
        CallSite(20, 0, 0x70, 1, 0x1014, 0x1070),  # empty range
        CallSite(24, 4, 0x80, 9, 0x1018, 0x1080),  # filter 3: type entry missing
    ]
    actions = [ActionRecord(0, 1, 1, 2), ActionRecord(2, 2, 0), ActionRecord(4, -1, 1, 6), ActionRecord(6, 0, 0),
               ActionRecord(8, 3, 0)]  # fmt: skip
    return LSDA(0, 0x1000, 0xFF, 0x9B, 1, sites, actions, [0x6000, 0])


def test_regions_from_lsda():
    names = {0x6000: "int"}
    regions = regions_from_lsda(_lsda(), function_addr=0x1000, type_name=lambda value, indirect: names.get(value))
    assert [(r.start_addr, r.end_addr, r.state) for r in regions] == [(0x1004, 0x100C, 1), (0x1010, 0x1014, 3), (0x1018, 0x101C, 5)]
    assert regions[0].handlers == [Handler(0x1040, "catch", "int"), Handler(0x1040, "catch_all")]
    assert regions[1].handlers == [Handler(0x1060, "exception_spec")]  # throw(): allows nothing
    assert regions[2].handlers == [Handler(0x1080, "catch")]  # unknown type entry: no name
    assert all(r.source == "dwarf-lsda" and r.function_addr == 0x1000 for r in regions)
    assert function_starts(regions) == []


def test_regions_from_lsda_with_cleanups_and_budget():
    regions = regions_from_lsda(_lsda(), include_cleanups=True)
    kinds = [[h.kind for h in r.handlers] for r in regions]
    assert kinds == [["catch", "catch_all"], ["cleanup"], ["exception_spec", "cleanup"], ["catch"]]
    assert regions[0].handlers[0].type_name is None  # no namer
    assert len(regions_from_lsda(_lsda(), include_cleanups=True, max_handlers=3)) == 2


def test_summarize():
    regions = [
        TryRegion(0, 1, [Handler(1, "catch"), Handler(2, "catch_all")], "msvc-fh4"),
        TryRegion(0, 1, [Handler(1, "finally")], "x64-seh"),
        TryRegion(0, 1, [], ""),
    ]
    assert summarize(regions) == {
        "kind:catch": 1,
        "kind:catch_all": 1,
        "kind:finally": 1,
        "source:msvc-fh4": 1,
        "source:unknown": 1,
        "source:x64-seh": 1,
    }


# -------------------------------------------------------- x86 code patterns


def test_scan_x86_sites_patterns():
    base = 0x401000
    code = bytearray(0x40)
    code[0:5] = b"\x68" + struct.pack("<I", 0x41B098)  # push table
    code[5:10] = b"\xe8" + struct.pack("<i", 0x401380 - (base + 10))  # call __SEH_prolog4
    code[0x10:0x15] = b"\x68" + struct.pack("<I", 0x41C000)  # push table
    code[0x15:0x1A] = b"\x68" + struct.pack("<I", 0x402500)  # push offset __except_handler3
    code[0x20:0x25] = b"\xb8" + struct.pack("<I", 0x41B100)  # mov eax, FuncInfo
    code[0x25:0x2A] = b"\xe9" + struct.pack("<i", 0x402570 - (base + 0x2A))  # jmp __CxxFrameHandler3
    code[0x30:0x35] = b"\x68" + struct.pack("<I", 0x41D000)  # push; call to an unrelated function
    code[0x35:0x3A] = b"\xe8" + struct.pack("<i", 0x409999 - (base + 0x3A))
    targets = {0x401380: "eh4", 0x402500: "eh3", 0x402570: "cxx3"}
    assert scan_x86_sites(bytes(code), base, targets) == [
        X86Site("eh4", 0x401000, 0x41B098),
        X86Site("eh3", 0x401010, 0x41C000),
        X86Site("cxx3", 0x401020, 0x41B100),
    ]
    assert scan_x86_sites(bytes(code), base, {}) == []
    assert len(scan_x86_sites(bytes(code), base, targets, max_sites=1)) == 1


def test_immediate_sites_and_stub_owner():
    code = bytes.fromhex("68 00104000 90 b8 05104000 68 00104000".replace(" ", ""))
    sites = immediate_sites(code, 0x500000)
    assert sites[0x401000] == [0x500000, 0x50000B] and sites[0x401005] == [0x500006]
    assert immediate_sites(code, 0x500000, [0x401005]) == {0x401005: [0x500006]}
    assert stub_owner(sites, 0x401010) == 0x500006  # the nearest referenced start (0x401005) wins
    assert stub_owner(sites, 0x401004) == 0x500000
    assert stub_owner({}, 0x401010) is None
    assert stub_owner({0x401000: [0x401004]}, 0x401010) is None  # a reference from inside the stub does not count


def test_immediate_sites_for_stubs_keep_bounded_lists():
    """Code full of 0x68 bytes: every offset pushes one value; only the users stub_owner can pick are kept."""
    base = 0x68680000
    value = 0x68686868
    code = b"\x68" * 30000  # straddles the value: users below it, inside its 96-byte window and above it
    full = immediate_sites(code, base)
    bounded = immediate_sites(code, base, stub_reach=96)
    assert len(full[value]) > 29000 and len(bounded[value]) == 99
    assert sorted(bounded[value]) == [base] + list(range(value, value + 97)) + [value + 97]
    for stub_site in range(value - 4, value + 200):
        assert stub_owner(bounded, stub_site) == stub_owner(full, stub_site)
    above = immediate_sites(b"\x68" + struct.pack("<I", 0x500000) + b"\x68" + struct.pack("<I", 0x500000), 0x600000, stub_reach=96)
    assert above == {0x500000: [0x600000]}  # only the lowest user above the window is kept


def test_x86_kat_patterns():
    """The real ``push table; call __SEH_prolog4`` and ``mov eax, FuncInfo; jmp ___CxxFrameHandler3`` sequences."""
    image = sparse_image(X86_CHUNKS)
    targets = {X86_SEH_PROLOG4: "eh4", X86_CXX_FRAME_HANDLER3: "cxx3"}
    text_start = 0x1000
    sites = scan_x86_sites(bytes(image[text_start:0x15000]), IMAGE_BASE_X86 + text_start, targets)
    assert X86Site("eh4", X86_KAT_SEH + 2, 0x41B098) in sites
    assert X86Site("cxx3", X86_EH_STUB_MOV, 0x41B100) in sites


# --------------------------------------------------------- MSVC end to end


def test_msvc_fh4_regions():
    image = sparse_image(FH4_CHUNKS)
    info = parse_funcinfo4(image, 0x22074, function_start=FH4_KAT_CXX)
    regions = regions_from_funcinfo(info, image_base=IMAGE_BASE_X64, chunk_end=lambda ip: FH4_KAT_CXX_END)
    (region,) = regions
    assert (region.start_addr, region.end_addr, region.state, region.source) == (
        IMAGE_BASE_X64 + FH4_KAT_CXX + 179, IMAGE_BASE_X64 + FH4_KAT_CXX + 206, 1, "msvc-fh4"
    )  # fmt: skip
    assert [h.describe() for h in region.handlers] == [  # catch (const std::runtime_error&), catch (int v), catch (...)
        "catch (const class std::runtime_error &) -> 0x1400184c6 [object at frame+0x28; resumes at 0x1400011c7]",
        "catch (int) -> 0x1400184a8 [object at frame+0x24; resumes at 0x1400011af]",
        "catch (...) -> 0x1400184a8 [resumes at 0x1400011a8]",
    ]
    assert region.flags == ("ehs",)


def test_msvc_fh3_regions_stop_at_the_function_end():
    image = sparse_image(FH3_CHUNKS)
    info = parse_funcinfo(image, 0x17310, x64=True)
    chunks = {0x120B: 0x1227, 0x1226: 0x1227, 0x15D34: 0x15D55}
    regions = regions_from_funcinfo(info, image_base=IMAGE_BASE_X64, chunk_end=chunks.get)
    assert [(r.start_addr - IMAGE_BASE_X64, r.end_addr - IMAGE_BASE_X64) for r in regions] == [(0x120B, 0x1226)]


def test_msvc_seh_regions():
    image = sparse_image(FH4_CHUNKS)
    regions = regions_from_c_scope_table(parse_c_scope_table(image, 0x22024), IMAGE_BASE_X64, IMAGE_BASE_X64 + FH4_KAT_SEH)
    assert [r.describe() for r in regions] == [
        "0x14000123d-0x140001243 (scope #0): __finally -> 0x1400184fe",
        "0x14000123d-0x14000124b (scope #1): __except (filter 0x140018511) -> 0x14000124b",
        "0x140001259-0x140001263 (scope #2): __except (EXCEPTION_EXECUTE_HANDLER) -> 0x140001263",
    ]


# ------------------------------------------------------- 1.1 additions


def test_scan_x86_sites_extended_patterns():
    base = 0x401000
    code = bytearray(0x80)
    code[0:5] = b"\x68" + struct.pack("<I", 0x41B000)  # push table; call unnamed helper (a candidate)
    code[5:10] = b"\xe8" + struct.pack("<i", 0x402000 - (base + 10))
    code[0x10:0x15] = b"\x68" + struct.pack("<I", 0x41B100)  # push table; push unknown handler; mov eax, fs:[0]
    code[0x15:0x1A] = b"\x68" + struct.pack("<I", 0x403000)
    code[0x1A:0x20] = b"\x64\xa1\x00\x00\x00\x00"
    code[0x20:0x25] = b"\x68" + struct.pack("<I", 0x41B200)  # push table; push SafeSEH candidate
    code[0x25:0x2A] = b"\x68" + struct.pack("<I", 0x404000)
    code[0x30:0x35] = b"\xb8" + struct.pack("<I", 0x41C000)  # mov eax, FuncInfo; jmp [__imp___CxxFrameHandler3]
    code[0x35:0x3B] = b"\xff\x25" + struct.pack("<I", 0x415000)
    code[0x40:0x45] = b"\xb8" + struct.pack("<I", 0x41C100)  # mov eax, FuncInfo; jmp short (unnamed, magic checked)
    code[0x45:0x47] = b"\xeb\x10"
    code[0x50:0x55] = b"\xb8" + struct.pack("<I", 0x41C200)  # mov eax, imm; jmp somewhere: no magic, no name
    code[0x55:0x5A] = b"\xe9" + struct.pack("<i", 0x100)
    code[0x60:0x65] = b"\x68" + struct.pack("<I", 0x41B300)  # push; push unrelated value: not a site
    code[0x65:0x6A] = b"\x68" + struct.pack("<I", 0x405000)
    sites = scan_x86_sites(bytes(code), base, {0x415000: "cxx3"}, candidates={0x402000, 0x404000},
                           funcinfo_at=lambda value: value == 0x41C100)  # fmt: skip
    assert sites == [
        X86Site("seh", 0x401000, 0x41B000),
        X86Site("seh", 0x401010, 0x41B100),
        X86Site("seh", 0x401020, 0x41B200),
        X86Site("cxx3", 0x401030, 0x41C000),
        X86Site("cxx3", 0x401040, 0x41C100),
    ]
    assert [site.handler for site in sites] == [0x402000, 0x403000, 0x404000, 0x415000, 0x401040 + 7 + 0x10]
    assert X86Site("eh4", 1, 2, 3) == X86Site("eh4", 1, 2)  # the handler is informational


def test_branch_target_arm64():
    assert branch_target_arm64(struct.pack("<I", 0x14000004), 0x1000) == ("jump", 0x1010)
    assert branch_target_arm64(struct.pack("<I", 0x17FFFFFF), 0x1000) == ("jump", 0xFFC)
    # adrp x16, #0x2000 ; ldr x16, [x16, #0x18] ; br x16
    adrp = 0x90000010 | (2 >> 2) << 5 | (2 & 3) << 29
    thunk = struct.pack("<III", adrp, 0xF9400000 | (3 << 10) | (16 << 5) | 16, 0xD61F0000 | (16 << 5))
    assert branch_target_arm64(thunk, 0x140001234) == ("slot", 0x140003000 + 0x18)
    wrong_reg = struct.pack("<III", adrp, 0xF9400000 | (3 << 10) | (17 << 5) | 17, 0xD61F0000 | (16 << 5))
    assert branch_target_arm64(wrong_reg, 0x1000) is None
    not_br = struct.pack("<III", adrp, 0xF9400000 | (3 << 10) | (16 << 5) | 16, 0xD65F03C0)
    assert branch_target_arm64(not_br, 0x1000) is None
    for code in (b"", b"\x00\x00\x00", struct.pack("<I", 0xD503201F), struct.pack("<I", adrp)):
        assert branch_target_arm64(code, 0x1000) is None


@pytest.mark.parametrize(
    "name,kind",
    [
        ("__gxx_personality_v0", "gcc"),
        ("DW.ref.__gxx_personality_v0", "gcc"),
        ("__objc_personality_v0", "gcc"),
        ("rust_eh_personality", "gcc"),
        ("__dmd_personality_v0", "incompatible"),
        ("__gxx_personality_sj0", "incompatible"),
        ("my_personality", "unknown"),
        (None, "unknown"),
    ],
)
def test_classify_personality(name, kind):
    assert classify_personality(name) == kind


@pytest.mark.parametrize(
    "name,kind",
    [
        (".refptr.__gxx_personality_seh0", "gcc"),
        (".refptr.__gcc_personality_v0", "gcc"),
        (".refptr.__gxx_personality_sj0", "incompatible"),
    ],
)
def test_classify_personality_dot_refptr(name, kind):
    assert classify_personality(name) == kind


def test_regions_from_unwind_map():
    unwind = [UnwindMapEntry(-1, 0x5000), UnwindMapEntry(0, 0), UnwindMapEntry(1, 0x5100, UW4_DTOR_WITH_OBJ, 0x40),
              UnwindMapEntry(-1, 0, UW4_NO_UW)]  # fmt: skip
    info = FuncInfo(4, 0, 4, unwind, [], [IPStateEntry(0x1000, 0), IPStateEntry(0x1010, 2), IPStateEntry(0x1020, 1),
                                          IPStateEntry(0x1030, 3), IPStateEntry(0x1040, -1)], header=0x60)  # fmt: skip
    regions = regions_from_unwind_map(info, image_base=0x10000, function_addr=0x11000, chunk_end=lambda ip: 0x1050)
    assert [(r.start_addr, r.end_addr, r.state, r.handlers[0].addr, r.handlers[0].object_offset) for r in regions] == [
        (0x11000, 0x11030, 0, 0x15000, None),  # state 0's action runs from states 0, 1 and 2 (they unwind through it)
        (0x11010, 0x11020, 2, 0x15100, 0x40),
    ]
    assert all(r.source == "msvc-fh4" and r.flags == ("ehs", "noexcept") for r in regions)
    assert function_starts(regions) == [0x15000, 0x15100]
    fallback = regions_from_unwind_map(FuncInfo(3, 0x19930522, 1, [UnwindMapEntry(-1, 0x401500)], [], []),
                                       function_addr=0x401000, function_range=(0x401000, 0x401100))  # fmt: skip
    assert [(r.start_addr, r.end_addr, r.flags) for r in fallback] == [(0x401000, 0x401100, ("approximate",))]
    assert regions_from_unwind_map(FuncInfo(3, 0x19930522, 1, [UnwindMapEntry(-1, 0x401500)], [], [])) == []
    cyclic = FuncInfo(3, 0x19930522, 2, [UnwindMapEntry(1, 0x10), UnwindMapEntry(0, 0x20)], [], [])
    assert len(regions_from_unwind_map(cyclic, state_runs=[(0, 4, 0)])) == 2


def test_regions_from_lsda_catch_blocks_specs_and_sources():
    lsda = _lsda()
    spec_lsda = LSDA(0, 0x1000, 0xFF, 0x9B, 1, lsda.call_sites, lsda.action_table, [0x6000, 0], spec_values=[(-1, [0x6000, 0x7000])])
    names = {0x6000: "int"}
    regions = regions_from_lsda(
        spec_lsda, function_addr=0x1000, type_name=lambda value, indirect: names.get(value), source="arm-ehabi-lsda",
        personality="__gxx_personality_v0", catch_blocks={1: 0x1048, 2: 0x1040},
    )  # fmt: skip
    first = regions[0]
    assert first.handlers == [Handler(0x1048, "catch", "int", landing_pad=0x1040), Handler(0x1040, "catch_all")]
    assert first.source == "arm-ehabi-lsda" and first.personality == "__gxx_personality_v0"
    assert regions[1].handlers == [Handler(0x1060, "exception_spec", spec_types=("int", "0x7000"))]
    assert function_starts(regions) == []


def test_function_starts_for_arm64_and_cleanups():
    regions = [
        TryRegion(0x10, 0x20, [Handler(0x30, "except", None, 0x40), Handler(0x50, "finally")], "arm64-seh"),
        TryRegion(0x10, 0x20, [Handler(0x60, "cleanup")], "msvc-fh3"),
        TryRegion(0x10, 0x20, [Handler(0x70, "cleanup")], "dwarf-lsda"),
    ]
    assert function_starts(regions) == [0x40, 0x50, 0x60]



def test_scan_x86_sites_caps_every_pattern():
    base = 0x401000
    push_call = b"".join(b"\x68" + struct.pack("<I", 0x41B000 + i) + b"\xe8" + struct.pack("<i", 0x402000 - (base + 10 * i + 10))
                         for i in range(4))  # fmt: skip
    assert len(scan_x86_sites(push_call, base, {0x402000: "eh4"}, max_sites=2)) == 2
    assert len(scan_x86_sites(push_call, base, {}, candidates={0x402000}, max_sites=1)) == 1


# --------------------------------------------- state runs: grouped, capped and exact


def _old_regions_from_funcinfo(info: FuncInfo, runs: list, function_range: tuple[int, int]) -> list[TryRegion]:
    """The original formulation: one chain_runs pass over every run per try block."""
    source = "msvc-fh4" if info.version == 4 else "msvc-fh3"
    flags = recover._funcinfo_flags(info)
    regions = []
    for block in info.try_blocks:
        handlers = try_block_handlers(block, 0)
        ranges = chain_runs(runs, block.covers) if runs else []
        if ranges:
            regions += [TryRegion(start, end, list(handlers), source, 0x1000, block.try_low, flags=flags) for start, end in ranges]
        else:
            regions.append(TryRegion(*function_range, handlers, source, 0x1000, block.try_low, flags=flags + ("approximate",)))
    return regions


def _old_regions_from_unwind_map(info: FuncInfo, runs: list, function_range: tuple[int, int]) -> list[TryRegion]:
    source = "msvc-fh4" if info.version == 4 else "msvc-fh3"
    flags = recover._funcinfo_flags(info)
    chains = [recover._unwind_chain(info, state) for state in range(len(info.unwind_map))]
    regions = []
    for state, entry in enumerate(info.unwind_map):
        if not entry.action or entry.kind == UW4_NO_UW:
            continue
        handler = Handler(entry.action, "cleanup", object_offset=entry.object_offset)
        ranges = (chain_runs(runs, lambda current, state=state: 0 <= current < len(chains) and state in chains[current])
                  if runs else [])  # fmt: skip
        if ranges:
            regions += [TryRegion(start, end, [handler], source, 0x1000, state, flags=flags) for start, end in ranges]
        else:
            regions.append(TryRegion(*function_range, [handler], source, 0x1000, state, flags=flags + ("approximate",)))
    return regions


def _old_regions_from_scope_entries(entries: list, runs: list, function_range: tuple[int, int]) -> list[TryRegion]:
    chains = [recover._scope_chain(entries, level) for level in range(len(entries))]
    regions = []
    for level, entry in enumerate(entries):
        handler = Handler(entry.handler_addr, "finally") if entry.is_finally else Handler(entry.handler_addr, "except", None,
                                                                                            entry.filter_addr)  # fmt: skip
        enclosing = entry.enclosing_level if 0 <= entry.enclosing_level < len(entries) else None
        ranges = (chain_runs(runs, lambda state, level=level: 0 <= state < len(chains) and level in chains[state])
                  if runs else [])  # fmt: skip
        if not ranges:
            regions.append(TryRegion(*function_range, [handler], "x86-eh4", 0x1000, level, flags=("approximate",),
                                     enclosing=enclosing))  # fmt: skip
            continue
        regions += [TryRegion(start, end, [handler], "x86-eh4", 0x1000, level, enclosing=enclosing) for start, end in ranges]
    return regions


def _random_runs(rng: random.Random) -> list[tuple[int, int, int]]:
    runs = []
    position = 0x1010
    for _ in range(rng.randint(0, 14)):
        start = position + rng.choice((0, 0, 0, 2))  # mostly adjacent, sometimes a gap
        end = start + rng.randint(1, 8)
        runs.append((start, end, rng.randint(-2, 8)))
        position = end if rng.random() < 0.85 else start  # and sometimes an overlap
    runs += rng.sample(runs, min(len(runs), rng.randint(0, 2)))  # duplicates
    rng.shuffle(runs)
    return runs


def test_grouped_state_runs_equal_the_original_formulation():
    rng = random.Random(2026)
    whole = (0x1000, 0x1100)
    for _ in range(400):
        runs = _random_runs(rng)
        blocks = []
        for index in range(rng.randint(0, 5)):
            low = rng.randint(-2, 8)
            blocks.append(TryBlockMap(low, low + rng.randint(-1, 4), 0, [HandlerType(0, None, 0, 0x5000 + index)]))
        unwind = [UnwindMapEntry(rng.randint(-2, 9), rng.choice((0, 0x6000 + state))) for state in range(rng.randint(0, 9))]
        info = FuncInfo(3, 0x19930522, len(unwind), unwind, blocks, [])
        assert regions_from_funcinfo(info, function_addr=0x1000, function_range=whole, state_runs=runs) == \
            _old_regions_from_funcinfo(info, runs, whole)  # fmt: skip
        assert regions_from_unwind_map(info, function_addr=0x1000, function_range=whole, state_runs=runs) == \
            _old_regions_from_unwind_map(info, runs, whole)  # fmt: skip
        entries = [ScopeEntry(rng.randint(-2, 7), rng.choice((0, 0x7000 + level)), 0x7100 + level) for level in range(rng.randint(0, 7))]
        assert regions_from_scope_entries(entries, *whole, "x86-eh4", runs=runs, function_addr=0x1000) == \
            _old_regions_from_scope_entries(entries, runs, whole)  # fmt: skip


def test_funcinfo_regions_reject_tables_that_cover_too_much():
    # Every try block covers state 0, which half of the IP map uses: 65536 blocks x 32768 runs if followed.
    entries = [IPStateEntry(0x1000 + 2 * index, -1 if index % 2 else 0) for index in range(0x10000)]
    blocks = [TryBlockMap(0, 0, 0, [HandlerType(0, None, 0, 0x5000)])] * 0x10000
    info = FuncInfo(4, 0, 1, [UnwindMapEntry(-1, 0)], blocks, entries)
    started = time.monotonic()
    with pytest.raises(ParseError, match="FuncInfo try blocks cover more than"):
        regions_from_funcinfo(info, image_base=0x140000000, chunk_end=lambda ip: 0x1000 + 2 * 0x10000)
    # A linear unwind chain of 0x40000 states: the chains alone would hold 0x40000**2 / 2 entries.
    unwind = [UnwindMapEntry(state - 1, 0x6000) for state in range(0x40000)]
    deep = FuncInfo(4, 0, 0x40000, unwind, [], [IPStateEntry(0x1000, 0x3FFFE), IPStateEntry(0x1010, 0x3FFFF)])
    with pytest.raises(ParseError, match="unwind chains hold more than"):
        regions_from_unwind_map(deep, chunk_end=lambda ip: 0x1020)
    if os.environ.get("EXCEPTION_FLOW_PERF"):  # timing is opt-in; the functional bounds always run
        assert time.monotonic() - started < 30  # an algorithmic bound, not a benchmark
    small = [IPStateEntry(0x1000 + 2 * index, -1 if index % 2 else 0) for index in range(64)]
    assert len(regions_from_funcinfo(FuncInfo(4, 0, 1, [], blocks[:4], small), chunk_end=lambda ip: 0x1080)) == 4 * 32


def test_funcinfo_work_limit_is_read_at_call_time(monkeypatch):
    runs = [(0x10, 0x20, 0), (0x20, 0x30, 1), (0x30, 0x40, 0)]
    info = FuncInfo(3, 0x19930522, 2, [UnwindMapEntry(-1, 0x500), UnwindMapEntry(0, 0x600)],
                    [TryBlockMap(0, 1, 1, [HandlerType(0, None, 0, 0x5000)])], [])  # fmt: skip
    monkeypatch.setattr(recover, "MAX_FUNCINFO_RANGES", 2)
    with pytest.raises(ParseError, match="FuncInfo try blocks cover more than 2 state runs"):
        regions_from_funcinfo(info, state_runs=runs)  # one block covering three runs
    with pytest.raises(ParseError, match="unwind chains hold more than 2 entries"):
        regions_from_unwind_map(info, state_runs=runs)  # the chains of states 0 and 1: 1 + 2 entries
    monkeypatch.setattr(recover, "MAX_FUNCINFO_RANGES", 3)
    assert len(regions_from_funcinfo(info, state_runs=runs)) == 1
    with pytest.raises(ParseError, match="unwind actions cover more than 3 state runs"):
        regions_from_unwind_map(info, state_runs=runs)  # the chains fit; the runs they cover (3 + 1) do not
    entries = [ScopeEntry(-1, 0, 0x7000), ScopeEntry(0, 0, 0x7010)]
    with pytest.raises(ParseError, match="x86 try levels cover more than 3 state runs"):
        regions_from_scope_entries(entries, 0, 0x100, "x86-eh4", runs=runs)


# ------------------------------------------------- bounded names and specs


def test_long_names_and_specifications_are_bounded():
    block = TryBlockMap(1, 1, 1, [HandlerType(9, ".x", 0, 0x3000, 0x9000)])
    (handler,) = try_block_handlers(block, 0, type_namer=lambda raw: "N" * 5000)
    assert len(handler.type_name) == MAX_TYPE_NAME and handler.type_name.endswith("NNN...")
    sites = [CallSite(0, 4, 0x40, 1, 0x1000, 0x1040), CallSite(4, 4, 0x50, 3, 0x1004, 0x1050),
             CallSite(8, 0x10, 0x60, 1, 0xFFFFFFFFFFFFFFF8, 0x1060)]  # the last one ends past the address space
    actions = [ActionRecord(0, 1, 0), ActionRecord(2, -1, 0)]
    lsda = LSDA(0, 0x1000, 0xFF, 0x9B, 1, sites, actions, [0x6000], spec_values=[(-1, list(range(0x7000, 0x7000 + 300)))])
    regions = regions_from_lsda(lsda, type_name=lambda value, indirect: "T" * 5000 if value == 0x6000 else None,
                                personality="P" * 5000)  # fmt: skip
    assert [r.state for r in regions] == [0, 1]
    assert len(regions[0].handlers[0].type_name) == MAX_TYPE_NAME and len(regions[0].personality) == MAX_TYPE_NAME
    spec = regions[1].handlers[0].spec_types
    assert len(spec) == MAX_DETAIL_ITEMS and spec[0] == "0x7000" and spec[-2] == f"{0x7000 + 254:#x}"
    assert spec[-1] == "... 45 more"
    exact = LSDA(0, 0x1000, 0xFF, 0x9B, 1, sites[1:2], actions, [], spec_values=[(-1, list(range(MAX_DETAIL_ITEMS)))])
    assert len(regions_from_lsda(exact)[0].handlers[0].spec_types) == MAX_DETAIL_ITEMS  # exactly the limit: kept whole


def test_regions_from_lsda_reports_its_handler_budget():
    cut: list[int] = []
    regions = regions_from_lsda(_lsda(), include_cleanups=True, max_handlers=3, truncated=lambda: cut.append(1))
    assert len(regions) == 2 and cut == [1]
    regions_from_lsda(_lsda(), include_cleanups=True, truncated=lambda: cut.append(2))
    assert cut == [1]  # within the budget: not called


# --------------------------------------------------- windowed regex scans


def _instances(rng: random.Random) -> dict[str, list[bytes]]:
    def word() -> bytes:
        return bytes(rng.getrandbits(8) for _ in range(4))

    return {
        "push_call": [b"\x68" + word() + b"\xe8" + word()],
        "push_push": [b"\x68" + word() + b"\x68" + word()],
        "mov_jmp": [b"\xb8" + word() + b"\xe9" + word(), b"\xb8" + word() + b"\xeb" + word()[:1],
                    b"\xb8" + word() + b"\xff\x25" + word()],  # fmt: skip
        "immediate": [b"\x68" + word(), b"\xb8" + word()],
        "adapter_push_call": [b"\x68" + word() + b"\xe8" + word()],
    }


def _patterns():
    from exception_flow import bn_adapter

    return {
        "push_call": (recover._PUSH_CALL, recover._PUSH_CALL_REACH),
        "push_push": (recover._PUSH_PUSH, recover._PUSH_PUSH_REACH),
        "mov_jmp": (recover._MOV_JMP, recover._MOV_JMP_REACH),
        "immediate": (recover._IMMEDIATE, recover._IMMEDIATE_REACH),
        "adapter_push_call": (bn_adapter._PUSH_CALL, bn_adapter._PUSH_CALL_REACH),
    }


def _found(matches) -> list:
    return [(match.start(), match.groups()) for match in matches]


@pytest.mark.parametrize("name", ["push_call", "push_push", "mov_jmp", "immediate", "adapter_push_call"])
def test_windowed_scan_matches_a_whole_buffer_scan(name):
    pattern, reach = _patterns()[name]
    rng = random.Random(f"windowed-{name}")
    window = 16
    straddling = 0
    for instance in _instances(rng)[name]:
        assert reach == max(len(item) for item in _instances(random.Random(0))[name]) - 1  # the documented reach
        for boundary in range(window, 5 * window, window):
            for offset in range(boundary - len(instance), boundary + 2):  # starts before, across and after the edge
                code = bytearray(rng.getrandbits(8) for _ in range(6 * window))
                code[offset : offset + len(instance)] = instance
                code = bytes(code)
                expected = _found(pattern.finditer(code))
                assert _found(windowed_matches(pattern, code, reach, window=window)) == expected
                assert _found(windowed_matches(pattern, code, reach)) == expected  # the default window
                if _found(windowed_matches(pattern, code, reach - 1, window=window)) != expected:
                    straddling += 1  # a reach one short misses matches: the planted ones really cross edges
    assert straddling
    noise = bytes(random.Random(7).getrandbits(8) for _ in range(4096))
    assert _found(windowed_matches(pattern, noise, reach, window=window)) == _found(pattern.finditer(noise))
    assert list(windowed_matches(pattern, b"", reach, window=window)) == []
    with pytest.raises(ValueError):
        list(windowed_matches(pattern, noise, reach, window=0))


def test_x86_scans_do_not_depend_on_the_window(monkeypatch):
    image = sparse_image(X86_CHUNKS)
    code = bytes(image[0x1000:0x15000])
    base = IMAGE_BASE_X86 + 0x1000
    targets = {X86_SEH_PROLOG4: "eh4", X86_CXX_FRAME_HANDLER3: "cxx3"}
    noise = bytes(random.Random(11).getrandbits(8) for _ in range(0x3000))
    default = [(scan_x86_sites(blob, base, targets, candidates={0x401380}), immediate_sites(blob, base)) for blob in (code, noise)]
    monkeypatch.setattr(recover, "SCAN_WINDOW", 16)
    assert [(scan_x86_sites(blob, base, targets, candidates={0x401380}), immediate_sites(blob, base))
            for blob in (code, noise)] == default  # fmt: skip
    assert default[0][0]  # the real image has sites


def test_x86_scans_stop_when_cancelled(monkeypatch):
    monkeypatch.setattr(recover, "SCAN_WINDOW", 16)
    base = 0x401000
    code = bytearray(0x40)
    code[0x20:0x25] = b"\x68" + struct.pack("<I", 0x41B098)  # in the third window
    code[0x25:0x2A] = b"\xe8" + struct.pack("<i", 0x401380 - (base + 0x2A))
    code = bytes(code)
    assert scan_x86_sites(code, base, {0x401380: "eh4"}) == [X86Site("eh4", 0x401020, 0x41B098)]
    asked: list[int] = []

    def cancelled() -> bool:
        asked.append(1)
        return True

    assert scan_x86_sites(code, base, {0x401380: "eh4"}, cancelled=cancelled) == []  # stopped after the first window
    assert immediate_sites(code, base) and immediate_sites(code, base, cancelled=cancelled) == {}
    assert asked


# ------------------------------------------- handler work across shared tables


def _wide_funcinfo(runs: int, catches: int = 0x1000) -> FuncInfo:
    """One try block with ``catches`` catch(...) handlers, entered by ``runs`` separate runs of state 0."""
    entries = [IPStateEntry(0x1000 + 2 * index, -1 if index % 2 else 0) for index in range(2 * runs)]
    block = TryBlockMap(0, 0, 0, [HandlerType(0, None, 0, 0x5000 + index) for index in range(catches)])
    return FuncInfo(4, 0, 1, [UnwindMapEntry(-1, 0)], [block], entries)


def test_funcinfo_handler_entries_are_capped():
    started = time.process_time()
    with pytest.raises(ParseError, match="FuncInfo try blocks hold more than 262144 handler entries in total"):
        regions_from_funcinfo(_wide_funcinfo(65), chunk_end=lambda ip: 0x1000 + 4 * 65)  # 65 runs x 4096 handlers
    if os.environ.get("EXCEPTION_FLOW_PERF"):  # timing is opt-in; the functional bounds always run
        assert time.process_time() - started < 30  # an algorithmic bound, not a benchmark
    regions = regions_from_funcinfo(_wide_funcinfo(64), chunk_end=lambda ip: 0x1000 + 4 * 64)  # exactly the limit
    assert len(regions) == 64 and sum(len(region.handlers) for region in regions) == recover.MAX_FUNCINFO_HANDLER_REFS
    blocks = [TryBlockMap(0, 0, 0, [HandlerType(0, None, 0, 0x5000)])] * 4  # one handler per block: as before
    small = [IPStateEntry(0x1000 + 2 * index, -1 if index % 2 else 0) for index in range(64)]
    assert len(regions_from_funcinfo(FuncInfo(4, 0, 1, [], blocks, small), chunk_end=lambda ip: 0x1080)) == 4 * 32


def test_funcinfo_handler_limit_is_read_at_call_time(monkeypatch):
    info = _wide_funcinfo(2, catches=8)
    assert len(regions_from_funcinfo(info, chunk_end=lambda ip: 0x1008)) == 2
    monkeypatch.setattr(recover, "MAX_FUNCINFO_HANDLER_REFS", 15)
    with pytest.raises(ParseError, match="hold more than 15 handler entries"):
        regions_from_funcinfo(info, chunk_end=lambda ip: 0x1008)
    monkeypatch.setattr(recover, "MAX_FUNCINFO_HANDLER_REFS", 16)
    assert len(regions_from_funcinfo(info, chunk_end=lambda ip: 0x1008)) == 2
    unrun = FuncInfo(3, 0x19930522, 1, [UnwindMapEntry(-1, 0)], [TryBlockMap(0, 0, 0, info.try_blocks[0].handlers * 2)], [])
    assert len(regions_from_funcinfo(unrun, function_range=(0x1000, 0x1100))) == 1  # no runs: the whole function, once
    unrun = FuncInfo(3, 0x19930522, 1, [UnwindMapEntry(-1, 0)], [TryBlockMap(0, 0, 0, info.try_blocks[0].handlers * 3)], [])
    with pytest.raises(ParseError, match="hold more than 16 handler entries"):
        regions_from_funcinfo(unrun, function_range=(0x1000, 0x1100))


def test_funcinfo_handler_limit_through_the_parser():
    rows = 130  # 65 runs of state 0
    handlers = 0x60 + 8 * rows
    image = bytearray(handlers + 20 * 0x1000)
    struct.pack_into("<IiIIIIIiII", image, 0, 0x19930522, 1, 0x40, 1, 0x48, rows, 0x60, 0, 0, 0)
    struct.pack_into("<iI", image, 0x40, -1, 0)
    struct.pack_into("<iiiiI", image, 0x48, 0, 0, 0, 0x1000, handlers)
    for index in range(rows):
        struct.pack_into("<Ii", image, 0x60 + 8 * index, 0x1000 + 2 * index, -1 if index % 2 else 0)
    for index in range(0x1000):
        struct.pack_into("<IIiIi", image, handlers + 20 * index, 0, 0, 0, 0x5000 + index, 0)
    info = parse_funcinfo(image, 0, x64=True)
    assert len(info.try_blocks[0].handlers) == 0x1000 and len(info.ip_to_state) == rows
    with pytest.raises(ParseError, match="handler entries in total"):
        regions_from_funcinfo(info, image_base=0x140000000, chunk_end=lambda ip: 0x1000 + 2 * rows)


def test_funcinfo_declarators_are_shared():
    handlers = [HandlerType(0x9, ".?AVexception@std@@", 0, 0x5000 + index, 0x9000) for index in range(64)]
    handlers += [HandlerType(0x1, ".?AVexception@std@@", 0, 0x6000 + index, 0x9000) for index in range(8)]
    blocks = [TryBlockMap(0, 0, 0, handlers), TryBlockMap(0, 0, 0, list(handlers))]
    entries = [IPStateEntry(0x1000 + 2 * index, -1 if index % 2 else 0) for index in range(8)]
    regions = regions_from_funcinfo(FuncInfo(4, 0, 1, [UnwindMapEntry(-1, 0)], blocks, entries), chunk_end=lambda ip: 0x1010)
    references = [h.type_name for r in regions for h in r.handlers if h.type_name == "const class std::exception &"]
    constants = [h.type_name for r in regions for h in r.handlers if h.type_name == "const class std::exception"]
    assert len(references) == 2 * 4 * 64 and len({id(name) for name in references}) == 1
    assert len(constants) == 2 * 4 * 8 and len({id(name) for name in constants}) == 1
    assert try_block_handlers(blocks[0], 0)[0].type_name == "const class std::exception &"  # without a shared memo


def _spec_lsda(sites: int) -> LSDA:
    """``sites`` call sites whose one action is a 300-type exception specification."""
    call_sites = [CallSite(4 * index, 4, 0x40, 1, 0x1000 + 4 * index, 0x1040 + index) for index in range(sites)]
    return LSDA(0, 0x1000, 0xFF, 0x9B, 1, call_sites, [ActionRecord(0, -1, 0)], [],
                spec_values=[(-1, list(range(0x7000, 0x7000 + 300)))])  # fmt: skip


def test_regions_from_lsda_charges_exception_specifications():
    cut: list[int] = []
    regions = regions_from_lsda(_spec_lsda(4), max_handlers=600, truncated=lambda: cut.append(1))
    assert len(regions) == 2 and cut == [1]  # 1 + 256 entries per handler: the third one is past 600
    whole = regions_from_lsda(_spec_lsda(4), truncated=lambda: cut.append(2))
    assert len(whole) == 4 and cut == [1]
    specs = [region.handlers[0].spec_types for region in whole]
    assert len(specs[0]) == MAX_DETAIL_ITEMS and all(spec is specs[0] for spec in specs)  # one tuple, shared


def test_regions_from_lsda_catch_blocks_are_per_landing_pad():
    sites = [CallSite(0, 4, 0x40, 1, 0x1000, 0x1040), CallSite(4, 4, 0x60, 1, 0x1004, 0x1060),
             CallSite(8, 4, 0x80, 1, 0x1008, 0x1080)]  # fmt: skip
    lsda = LSDA(0, 0x1000, 0xFF, 0x9B, 1, sites, [ActionRecord(0, 1, 0)], [0x6000])
    regions = regions_from_lsda(lsda, catch_blocks={(0x1040, 1): 0x1048, (0x1060, 1): 0x1068})
    assert [(h.addr, h.landing_pad) for r in regions for h in r.handlers] == [(0x1048, 0x1040), (0x1068, 0x1060), (0x1080, None)]
    first_at_its_pad = regions_from_lsda(lsda, catch_blocks={(0x1060, 1): 0x1068})  # the first pad holds its catch
    assert [(h.addr, h.landing_pad) for r in first_at_its_pad for h in r.handlers] == [
        (0x1040, None), (0x1068, 0x1060), (0x1080, None)
    ]


def test_catch_blocks_follow_their_own_landing_pad_property():
    rng = random.Random(2212)
    for _ in range(2000):
        pads = [0x1040 + 0x20 * index for index in range(rng.randint(1, 4))]
        sites = [CallSite(4 * i, 4, 0, 1 + 2 * rng.randrange(3), 0x1000 + 4 * i, rng.choice(pads)) for i in range(rng.randint(1, 6))]
        actions = [ActionRecord(0, 1, 0), ActionRecord(2, 2, 0), ActionRecord(4, 1, -3, 2)]
        lsda = LSDA(0, 0x1000, 0xFF, 0x9B, 1, sites, actions, [0x6000, 0])
        blocks = {(pad, type_filter): pad + 8 * type_filter for pad in pads for type_filter in (1, 2) if rng.random() < 0.5}
        for site, region in zip(sites, regions_from_lsda(lsda, catch_blocks=blocks)):
            for handler, action in zip(region.handlers, lsda.actions_for(site)):
                assert handler.addr == blocks.get((site.landing_pad_addr, action.type_filter), site.landing_pad_addr)
                assert handler.landing_pad == (site.landing_pad_addr if handler.addr != site.landing_pad_addr else None)
