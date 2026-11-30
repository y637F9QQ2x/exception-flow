"""Converting parsed metadata into TryRegions, plus the name and code-pattern helpers."""

from __future__ import annotations

import struct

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
from exception_flow.core.eh_frame import LSDA, ActionRecord, CallSite
from exception_flow.core.models import Handler, TryRegion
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
