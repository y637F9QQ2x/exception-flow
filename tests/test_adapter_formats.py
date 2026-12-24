"""bn_adapter on the 1.1 formats and analyses: ARM64 PE, MinGW SEH, Mach-O compact unwind, ARM EHABI,
ELF without sections, x86 state ranges, landing-pad catch blocks, PE data directories, SafeSEH, naming
and the annotation life cycle."""

from __future__ import annotations

import json
import random
import struct

import binaryninja as bn
import pytest

import ef_views
from ef_synthetic import GS_SHAPED_HANDLER
from ef_vectors import FH4_C_SPECIFIC_HANDLER, FH4_CXX_FRAME_HANDLER4, FH4_KAT_CXX, FH4_KAT_SEH, IMAGE_BASE_X64, X86_KAT_CXX, X86_KAT_SEH
from exception_flow import bn_adapter as adapter
from exception_flow.core import eh_frame, models, pe, recover, unwind_x64
from exception_flow.core.errors import ParseError
from exception_flow.core.models import Handler, TryRegion

B = IMAGE_BASE_X64
A64 = ef_views.ARM64_BASE


# ------------------------------------------------------------------ ARM64 PE


def test_arm64_pe_regions():
    view = ef_views.pe_arm64()
    assert adapter.supported(view)
    result = adapter.collect(view)
    assert result.errors == []
    assert [(r.source, r.start_addr - A64, r.end_addr - A64, r.state, r.function_addr) for r in result.regions] == [
        ("arm64-seh", 0x1010, 0x1020, 0, A64 + 0x1000),
        ("arm64-seh", 0x1040, 0x1050, 1, A64 + 0x1000),
        ("msvc-fh4", 0x1220, 0x1230, 1, A64 + 0x1200),
    ]
    assert result.regions[0].handlers == [Handler(A64 + 0x1030, "except", None, A64 + 0x1100)]
    assert result.stats["handler routines identified by name"] == 2  # __C_specific_handler through its adrp/ldr/br thunk
    assert result.notes == ["Unwind data read from the exception data directory at 0x140005000."]
    applied = adapter.apply_recovery(view, result, adapter.Options(link_handlers=False))
    assert sorted(view.created_functions) == [A64 + 0x1100, A64 + 0x1180, A64 + 0x1400] and applied["names"] == 3
    with_cleanups = adapter.collect(view, adapter.Options(include_cleanups=True))
    cleanup = [r for r in with_cleanups.regions if r.handlers[0].kind == "cleanup"]
    assert [(r.start_addr - A64, r.end_addr - A64, r.handlers[0].addr - A64) for r in cleanup] == [(0x1210, 0x1240, 0x1500)]


def test_arm64_pe_without_names_and_with_bad_xdata():
    result = adapter.collect(ef_views.pe_arm64(symbols=False))
    assert [r.source for r in result.regions] == ["arm64-seh", "arm64-seh", "msvc-fh4"]
    assert result.stats["handler routines identified by structure"] == 2
    view = ef_views.pe_arm64()
    view.write(A64 + ef_views.ARM64_XDATA, struct.pack("<I", 1 << 18))  # .xdata version 1
    result = adapter.collect(view)
    assert result.errors == ["RUNTIME_FUNCTION 0x140001000: unsupported ARM64 .xdata version 1 (at 0x140003000)"]
    assert adapter.collect(ef_views.pe_arm64(), progress=adapter.Progress(None, lambda: True)).cancelled


def test_arm64_parse_here_and_metadata():
    view = ef_views.pe_arm64()
    title, lines = adapter.describe_at(view, ef_views.ARM64_XDATA_VA, "arm64_xdata")
    assert title == "ARM64 .xdata" and lines[0] == ".xdata at 0x140003000 (RVA 0x3000)"
    assert lines[-1] == "handler 0x140001f00 (unnamed, seh)"
    lines = adapter.describe_function(view, view.get_function_at(A64 + 0x1200))[1]
    assert lines[0] == "RUNTIME_FUNCTION at 0x140005018: 0x140001200, .xdata at 0x140003100"
    assert any(line.startswith("FuncInfo4 at 0x140003200") for line in lines)
    funclet = view.define_function(A64 + 0x1100, A64 + 0x1120, "filter")
    assert adapter.describe_function(view, funclet)[1][0].endswith("packed unwind data 0x00000021 (flag 1, no handler)")
    title, lines = adapter.describe_at(view, A64 + 0x3200, "funcinfo4")
    assert lines[0] == "as used by the code at 0x140001200:"
    view.write(A64 + 0x3100, struct.pack("<I", 1 << 18))  # .xdata version 1
    assert any("unsupported ARM64 .xdata version 1" in line for line in adapter.describe_function(view, view.get_function_at(A64 + 0x1200))[1])


# ------------------------------------------------------------------- MinGW


def test_mingw_gcc_lsda_in_pe_handler_data():
    view = ef_views.pe_mingw()
    result = adapter.collect(view)
    assert result.errors == []
    (region,) = result.regions
    base = ef_views.MINGW_BASE
    assert (region.source, region.start_addr, region.end_addr, region.function_addr) == (
        "gnu-seh-lsda", base + 0x1010, base + 0x1018, base + 0x1000)  # fmt: skip
    assert region.handlers == [Handler(base + 0x1040, "catch", "int")] and region.personality == "__gxx_personality_seh0"
    lines = adapter.describe_function(view, view.get_function_at(base + 0x1000))[1]
    assert "handler 0x140001f00 (__gxx_personality_seh0, gnu-seh)" in lines
    assert any(line.startswith("LSDA at 0x140003008: region start 0x140001000") for line in lines)
    view.write(base + 0x3008, b"\xff\xff\xff")  # call-site encoding omit
    assert adapter.collect(view).errors == ["handler data of 0x140001000: the call-site encoding cannot be omit (at 0x140003008)"]


# ---------------------------------------------------------- Mach-O compact


def test_macho_compact_unwind_lsdas():
    view = ef_views.macho_compact()
    assert adapter.supported(view) and adapter.has_eh_frame(view)
    result = adapter.collect(view)
    assert result.errors == [] and result.stats["compact unwind LSDAs"] == 1
    (region,) = result.regions
    assert (region.source, region.start_addr, region.end_addr) == ("compact-unwind-lsda", ef_views.MACHO_FUNC + 0x10, ef_views.MACHO_FUNC + 0x18)
    assert region.handlers == [Handler(ef_views.MACHO_FUNC + 0x40, "catch", "std::exception")]  # __ZTI... demangled
    assert region.personality == "___gxx_personality_v0"
    lines = adapter.describe_function(view, view.get_function_at(ef_views.MACHO_FUNC))[1]
    assert lines[0] == "__unwind_info entry: encoding 0x51000000, personality index 1"
    assert lines[1].startswith("LSDA at 0x100003000")


def test_macho_compact_unwind_errors_and_dedup():
    view = ef_views.macho_compact()
    view.write(ef_views.MACHO_BASE + 0x2000, struct.pack("<I", 9))
    result = adapter.collect(view)
    assert result.errors == ["__unwind_info: unsupported __unwind_info version 9 (at 0x100002000)"]
    assert any("unsupported __unwind_info version 9" in line for line in
               adapter.describe_function(view, view.get_function_at(ef_views.MACHO_FUNC))[1])  # fmt: skip
    view = ef_views.macho_compact()
    view.write(ef_views.MACHO_LSDA, b"\xff\xff\xff")
    assert adapter.collect(view).errors[0].startswith("LSDA 0x100003000 of 0x100001000 (__unwind_info): the call-site encoding")
    assert adapter.collect(ef_views.macho_compact(), progress=adapter.Progress(None, lambda: True)).cancelled
    seen = {ef_views.MACHO_LSDA}  # an LSDA already reached through __eh_frame is not decoded twice
    result = adapter.Recovery()
    adapter._collect_compact_unwind(ef_views.macho_compact(), adapter.Options(), result, adapter.Progress(), seen)
    assert result.regions == [] and "compact unwind LSDAs" not in result.stats


# -------------------------------------------------------------- ARM EHABI


def test_arm_ehabi_lsdas():
    view = ef_views.elf_arm()
    assert adapter.supported(view)
    result = adapter.collect(view)
    assert result.errors == []
    (region,) = result.regions
    assert (region.source, region.start_addr, region.end_addr, region.function_addr) == ("arm-ehabi-lsda", 0x8004, 0x800C, 0x8000)
    assert region.handlers == [Handler(0x8020, "catch", "int")]  # R_ARM_TARGET2: GOT slot -> _ZTIi
    assert result.stats["EHABI compact model tables"] == 1 and "compact model" in result.notes[0]
    title, lines = adapter.describe_at(view, ef_views.ARM_EXIDX, "exidx")
    assert lines[0] == ".ARM.exidx entry at 0x9000: function 0x8000 (Thumb)"
    assert lines[3].startswith("  LSDA at 0x9108") and any("R_ARM_TARGET2 rel" in line for line in lines)
    lines = adapter.describe_function(view, view.get_function_at(0x8000))[1]
    assert lines[0] == ".ARM.exidx entry at 0x9000: function 0x8000 (Thumb)"
    with pytest.raises(ParseError, match=r"no .ARM.exidx entry here"):
        adapter.describe_at(view, 0x9000 + 0x3FFC, "exidx")


def test_arm_ehabi_platforms_and_errors():
    view = ef_views.elf_arm()

    class Platform:
        name = "armv7-baremetal"

    view.platform = Platform()
    assert adapter._target2_mode(view) == "abs"
    Platform.name = "linux-armv7"
    assert adapter._target2_mode(view) == "rel"
    broken = ef_views.elf_arm()
    broken.write(ef_views.ARM_EXIDX, struct.pack("<I", 0x80000000))
    assert adapter.collect(broken).errors[0].startswith(".ARM.exidx: an .ARM.exidx function offset has bit 31 set (at 0x9000)")
    broken = ef_views.elf_arm()
    broken.write(ef_views.ARM_EXTAB + 0x80, struct.pack("<I", 0x85000000))
    assert broken and adapter.collect(broken).errors == [
        ".ARM.extab entry 0x9180 of 0x8200: unknown compact model personality index 5 (at 0x9180)"
    ]
    bad_lsda = ef_views.elf_arm()
    bad_lsda.write(ef_views.ARM_EXTAB + 8, b"\xff\xff\xff")
    assert adapter.collect(bad_lsda).errors[0].startswith("LSDA 0x9108 of 0x8000 (.ARM.extab): the call-site encoding")
    assert adapter.collect(ef_views.elf_arm(), progress=adapter.Progress(None, lambda: True)).cancelled


def test_arm_exidx_through_program_headers():
    view = ef_views.elf_arm()
    view._sections.pop(".ARM.exidx")
    from exception_flow.core import elf

    header = elf.build_elf_header([elf.ProgramHeader(elf.PT_ARM_EXIDX, 0x1000, ef_views.ARM_EXIDX, 24, 24, 4)], is64=False,
                                  machine=elf.EM_ARM)  # fmt: skip
    view.parent_view = bn.FakeBinaryView(header)
    assert adapter.has_eh_frame(view)
    result = adapter.collect(view)
    assert len(result.regions) == 1 and ".ARM.exidx located through PT_ARM_EXIDX at 0x9000." in result.notes


# --------------------------------------------------- ELF without sections


def test_elf_without_section_headers_uses_eh_frame_hdr():
    view = ef_views.elf_without_sections()
    assert adapter.supported(view) and adapter.has_eh_frame(view)
    result = adapter.collect(view)
    assert len(result.regions) == 2 and result.stats["FDEs"] == 3
    assert ".eh_frame located through .eh_frame_hdr at 0x402000 (the file has no section headers)." in result.notes
    lines = adapter.describe_function(view, view.get_function_at(ef_views.FUNC))[1]
    assert lines[0] == "FDE at 0x402020: 0x401130-0x401190"


def test_eh_frame_hdr_recovers_fdes_after_a_corrupt_record():
    view = ef_views.elf_without_sections(corrupt=True, keep_eh_frame=True)
    result = adapter.collect(view)
    assert result.stats["FDEs from .eh_frame_hdr"] == 1 and result.stats["FDEs"] == 2
    assert result.errors[0].startswith(".eh_frame record at 0x402035: truncated data")
    assert result.errors[1].startswith("FDE 0x402035 (listed in .eh_frame_hdr): truncated data")
    assert len(result.regions) == 2


def test_eh_frame_hdr_problems():
    view = ef_views.elf_without_sections()
    view.write(ef_views.EH_FRAME_HDR, b"\x07")
    result = adapter.collect(view)
    assert result.errors == [".eh_frame_hdr at 0x402400: unsupported .eh_frame_hdr version 7 (at 0x402400)"]
    assert result.regions == []
    view = ef_views.elf_without_sections()
    view.parent_view = None  # the header is read from the mapped image instead (here: not an ELF header)
    assert not adapter.has_eh_frame(view)
    raw = bn.FakeBinaryView(b"\x7fELF" + bytes(60), view_type="ELF")  # ELF class 0: unreadable
    assert adapter._elf_header(raw) is None and not adapter.has_eh_frame(raw)

    class Parentless:
        view_type = "ELF"
        start = 0

        @property
        def parent_view(self):
            raise RuntimeError("no parent")

        def read(self, addr, length):
            return b""

    assert adapter._elf_header(Parentless()) is None


# ----------------------------------------------------------- DWARF details


def test_dwarf_data_base_sources():
    view = ef_views.elf_x64()
    assert adapter._data_base(view) == (ef_views.DATA + 0x800, ".got")
    view.add_section(bn.FakeSection(".got.plt", ef_views.DATA + 0x900, 0x40))
    assert adapter._data_base(view) == (ef_views.DATA + 0x900, ".got.plt")
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, ef_views.DATA + 0x910, "_GLOBAL_OFFSET_TABLE_"))
    assert adapter._data_base(view) == (ef_views.DATA + 0x910, "_GLOBAL_OFFSET_TABLE_")
    from exception_flow.core import elf

    bare = ef_views.elf_x64()
    bare._sections = {}
    bare.write(ef_views.DATA + 0xA00, struct.pack("<QQQQ", elf.DT_PLTGOT, 0x404C00, 0, 0))
    header = elf.build_elf_header([elf.ProgramHeader(elf.PT_DYNAMIC, 0, ef_views.DATA + 0xA00, 32, 32, 6)])
    bare.parent_view = bn.FakeBinaryView(header)
    assert adapter._data_base(bare) == (0x404C00, "DT_PLTGOT")
    bare.write(ef_views.DATA + 0xA00, bytes(32))
    assert adapter._data_base(bare) == (None, "none")


def test_type_names_without_symbols():
    view = ef_views.elf_x64()
    namer = adapter._type_namer(view)
    typeinfo, text = ef_views.DATA + 0x300, ef_views.DATA + 0x380
    view.write(typeinfo, struct.pack("<QQ", 0, text))
    view.write(text, b"N3foo3BarE\x00")
    assert namer(typeinfo, False) == "foo::Bar"  # from std::type_info::__name
    slot = ef_views.DATA + 0x400
    view.write(slot, struct.pack("<Q", typeinfo))
    assert namer(slot, True) == "foo::Bar"
    view.write(text, b"*N3zap3ZipE\x00")
    assert adapter._type_namer(view)(typeinfo, False) == "zap::Zip"  # local type marker
    view.write(text, b"\xff\xfe\x00")
    assert adapter._type_namer(view)(typeinfo, False) is None
    view.write(text, b"\x00")
    assert adapter._type_namer(view)(typeinfo, False) is None
    relocated = ef_views.DATA + 0x500  # a DW.ref slot that is still 0: the relocation names its symbol
    view.relocations[relocated] = [bn.FakeRelocation(None), bn.FakeRelocation(bn.Symbol("ExternalSymbol", 0, "_ZTISt12length_error"))]
    assert adapter._type_namer(view)(relocated, True) == "std::length_error"
    assert adapter._type_namer(view)(ef_views.DATA + 0x600, True) is None
    assert adapter._type_namer(view)(ef_views.DATA + 0x700, False) is None


def test_demangle_type_uses_binary_ninja_when_available(monkeypatch):
    view = ef_views.elf_x64()
    monkeypatch.setattr(bn, "demangle_gnu3", lambda arch, name: (None, ["typeinfo name for ns", "Thing"]), raising=False)
    assert adapter._demangle_type(view, "N2ns5ThingE") == "ns::Thing"
    monkeypatch.setattr(bn, "demangle_gnu3", lambda arch, name: (None, "something else"), raising=False)
    assert adapter._demangle_type(view, "N2ns5ThingE") == "ns::Thing"  # falls back to the core demangler

    def explode(arch, name):
        raise RuntimeError

    monkeypatch.setattr(bn, "demangle_gnu3", explode, raising=False)
    assert adapter._demangle_type(view, "i") == "int"


def test_msvc_type_names_fall_back_to_binary_ninja(monkeypatch):
    view = ef_views.pe_x64_fh4()
    namer = adapter._msvc_type_namer(view)
    assert namer(".?AVexception@std@@") == "class std::exception" and namer(None) is None
    monkeypatch.setattr(bn, "demangle_ms", lambda arch, name: (None, ["Odd<`anonymous namespace'::X> `RTTI Type Descriptor'"]),
                        raising=False)  # fmt: skip
    assert adapter._msvc_type_namer(view)(".?AV?$Odd@V?A0x1234@X@@@@") == "Odd<`anonymous namespace'::X>"
    monkeypatch.setattr(bn, "demangle_ms", lambda arch, name: (None, "not a descriptor"), raising=False)
    assert adapter._msvc_type_namer(view)(".?AV?$Odd@V?A0x1234@X@@@@") == ".?AV?$Odd@V?A0x1234@X@@@@"
    monkeypatch.setattr(bn, "demangle_ms", lambda arch, name: 1 / 0, raising=False)
    assert adapter._msvc_type_namer(view)(".?AV?$Odd@V?A0x1234@X@@@@") == ".?AV?$Odd@V?A0x1234@X@@@@"
    assert adapter._bn_demangle_ms(view, "no dot") is None


def test_incompatible_personality_is_reported_not_parsed():
    view = ef_views.elf_x64()
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, ef_views.PERSONALITY_SLOT, "DW.ref.__dmd_personality_v0"))
    result = adapter.collect(view)
    assert result.regions == [] and result.stats["LSDAs with an incompatible personality"] == 2
    assert any(note.startswith("LSDAs interpreted by __dmd_personality_v0 use a different layout") for note in result.notes)
    view.write(ef_views.PERSONALITY_SLOT, struct.pack("<Q", 0x401500))
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, 0x401500, "__gxx_personality_v0"))
    result = adapter.collect(view)
    assert len(result.regions) == 2 and result.regions[0].personality == "__gxx_personality_v0"
    assert adapter._personality_name(view, None, False) is None and adapter._personality_name(view, 0x401500, False) == "__gxx_personality_v0"


# ------------------------------------------------------- catch-block location


def _pad_function(view: bn.FakeBinaryView, pad: int, begin_catch: int) -> bn.FakeFunction:
    L = bn.FakeLLIL
    instructions = [
        L("LLIL_IF", pad, condition=L("LLIL_CMP_E", left=bn.llil_reg("edx"), right=bn.llil_const(1)), true=1, false=3),
        L("LLIL_SET_REG", pad + 4, dest="rbx", src=bn.llil_reg("rax")),
        L("LLIL_CALL", pad + 8, dest=L("LLIL_CONST_PTR", constant=begin_catch)),
        L("LLIL_IF", pad + 0x10, condition=L("LLIL_CMP_NE", left=bn.llil_const(3), right=bn.llil_reg("rdx")), true=5, false=4),
        L("LLIL_CALL", pad + 0x18, dest=L("LLIL_CONST_PTR", constant=begin_catch)),
        L("LLIL_SET_REG", pad + 0x20, dest="ecx", src=bn.llil_const(0)),
        L("LLIL_CALL", pad + 0x24, dest=L("LLIL_CONST_PTR", constant=begin_catch)),
    ]
    il = bn.FakeLLILFunction(instructions, [(0, 1, [1, 2]), (1, 3, []), (3, 4, [3, 4]), (4, 5, []), (5, 7, [])])
    function = view.define_function(pad, pad + 0x30, "landing_pad")
    function.llil = il
    return function


def test_catch_blocks_are_located_behind_the_landing_pad():
    view = ef_views.elf_x64()
    pad = ef_views.FUNC + 0x30
    view.define_user_symbol(bn.Symbol(bn.SymbolType.ImportedFunctionSymbol, 0x401600, "__cxa_begin_catch"))
    _pad_function(view, pad, 0x401600)
    result = adapter.collect(view)
    assert result.stats["catch blocks located"] == 3
    assert result.regions[0].handlers == [  # in the LSDA's match order: filters 1, 3 and 2
        Handler(pad + 4, "catch", "int", landing_pad=pad),  # edx == 1 (the block copies rax, then begins the catch)
        Handler(pad + 0x18, "catch", "std::exception", landing_pad=pad),  # rdx == 3 (tested as "3 != rdx")
        Handler(pad + 0x20, "catch_all", landing_pad=pad),  # neither: only filter 2 is left
    ]
    lines = adapter._comment_lines(result.regions)
    assert lines[pad] == ["landing pad for 0x401140-0x40114a"]
    off = adapter.collect(view, adapter.Options(analyse_code=False))
    assert "catch blocks located" not in off.stats and off.regions[0].handlers[0].addr == pad


def test_catch_location_edge_cases():
    view = ef_views.elf_x64()
    view._functions.clear()  # the pads are not inside any function yet
    result = adapter.collect(view)
    assert any(note.startswith("1 landing pad(s) are not inside any analysed function") for note in result.notes)
    view = ef_views.elf_x64()
    function = view.get_function_at(ef_views.FUNC)

    class BrokenIL:
        basic_blocks = property(lambda self: (_ for _ in ()).throw(RuntimeError()))

    function.llil = BrokenIL()
    assert adapter._pad_blocks(view, function) == []
    weird = bn.FakeLLILFunction([bn.FakeLLIL("LLIL_IF", 0x10, condition=bn.FakeLLIL("LLIL_CMP_E", left=bn.llil_reg("rdx"),
                                 right=bn.llil_const(1)), true=9, false=9)], [(0, 1, [])])  # fmt: skip
    function.llil = weird
    (block,) = adapter._pad_blocks(view, function)
    assert block.branch is None  # the branch targets do not exist
    function.llil = bn.FakeLLILFunction([], [(0, 0, [])])
    assert adapter._pad_blocks(view, function) == []
    arm = ef_views.elf_arm()
    assert adapter._CatchLocator(arm, True).selector == "r1"
    assert not adapter._CatchLocator(bn.FakeBinaryView(b"", arch=bn.FakeArchitecture("mips32", 4)), True).enabled


# ------------------------------------------------------------ x86 analyses


def _kat_seh_blocks(view: bn.FakeBinaryView) -> bn.FakeFunction:
    stores = {0x401209: b"\x83\x65\xfc\x00", 0x401210: b"\xc7\x45\xfc\x01\x00\x00\x00", 0x401220: b"\xc7\x45\xfc\x00\x00\x00\x00",
              0x401228: b"\xc7\x45\xfc\xfe\xff\xff\xff", 0x401240: b"\x89\x5d\xfc", 0x401250: b"\xc7\x45\xfc\xfe\xff\xff\xff"}  # fmt: skip
    for addr, code in stores.items():
        view.write(addr, code)
    function = view.get_function_at(X86_KAT_SEH)
    function.basic_blocks = [
        bn.FakeBasicBlock(0x4011FD, [2, 5, 5], [0x401209]),
        bn.FakeBasicBlock(0x401209, [4, 3], [0x401210]),
        bn.FakeBasicBlock(0x401210, [7, 9], [0x401220]),
        bn.FakeBasicBlock(0x401220, [7, 1], [0x401228]),
        bn.FakeBasicBlock(0x401228, [7, 17], [0x401240]),
        bn.FakeBasicBlock(0x401240, [3, 13], [0x401250]),
        bn.FakeBasicBlock(0x401250, [7, 25], []),
    ]
    function.register_values[(0x401240, "ebx")] = 2
    return function


def _kat_cxx_blocks(view: bn.FakeBinaryView) -> bn.FakeFunction:
    view.write(0x40112E, b"\xc6\x45\xfc\x01")
    view.write(0x401136, b"\xc6\x45\xfc\x02")
    view.write(0x401142, b"\x83\x4d\xfc\xff")
    function = view.get_function_at(X86_KAT_CXX)
    function.basic_blocks = [bn.FakeBasicBlock(0x401122, [2, 5, 5], [0x40112E]), bn.FakeBasicBlock(0x40112E, [4, 4], [0x401136]),
                             bn.FakeBasicBlock(0x401136, [4, 8], [0x401142]), bn.FakeBasicBlock(0x401142, [4, 0x17], [])]  # fmt: skip
    return function


def test_x86_try_levels_get_exact_ranges():
    view = ef_views.pe_x86()
    _kat_seh_blocks(view)
    _kat_cxx_blocks(view)
    result = adapter.collect(view, adapter.Options(include_cleanups=True))
    seh = [(r.start_addr, r.end_addr, r.state, r.flags) for r in result.regions if r.source == "x86-eh4"]
    assert seh == [(0x40120D, 0x40122F, 0, ()), (0x401217, 0x401227, 1, ()), (0x401243, 0x401257, 2, ())]
    cxx = [(r.start_addr, r.end_addr, r.state, r.handlers[0].kind) for r in result.regions if r.source == "msvc-fh3"]
    assert cxx == [
        (0x401132, 0x401146, 0, "cleanup"),  # state 0's destructor runs from states 1 and 2 too
        (0x401132, 0x401146, 1, "catch"),
        (0x40113A, 0x401146, 2, "cleanup"),
    ]
    assert result.stats["x86 functions with state ranges"] == 2 and not any("whole function" in n for n in result.notes)
    loose = adapter.collect(view, adapter.Options(analyse_code=False))
    assert all(r.approximate for r in loose.regions)


def test_x86_level_count_comes_from_the_code():
    view = ef_views.pe_x86()
    function = _kat_seh_blocks(view)
    function.register_values.clear()  # level 2 is never stored any more: the table is cut to two levels
    result = adapter.collect(view)
    assert [r.state for r in result.regions if r.source == "x86-eh4"] == [0, 1]
    function.register_values[(0x401240, "ebx")] = 5  # a level past the table: the heuristic length is kept
    result = adapter.collect(view)
    levels = sorted((r.state, r.approximate) for r in result.regions if r.source == "x86-eh4")
    assert levels == [(0, False), (1, False), (2, True)]  # level 2 is never entered: whole function, flagged


def _decodable(view: bn.FakeBinaryView, *functions: bn.FakeFunction) -> None:
    """Let the fake architecture decode every instruction of ``functions`` (the lengths their blocks list)."""
    for function in functions:
        for block in function.basic_blocks:
            address = block.start
            for length in block.lengths:
                view.arch.instruction_lengths[address] = length
                address += length


def test_x86_instruction_lengths_come_from_the_architecture_without_rendering_text(monkeypatch):
    view = ef_views.pe_x86()
    seh, cxx = _kat_seh_blocks(view), _kat_cxx_blocks(view)
    rendered = {function.start: [adapter._x86_state_runs(view, function, initial)]
                for function, initial in ((seh, -2), (cxx, -1))}  # fmt: skip
    expected = [(r.start_addr, r.end_addr, r.state) for r in adapter.collect(view, adapter.Options(include_cleanups=True)).regions]
    assert all(runs for (runs,) in rendered.values())
    _decodable(view, seh, cxx)

    def no_text(self):
        raise AssertionError("the block's disassembly text was rendered")

    monkeypatch.setattr(bn.FakeBasicBlock, "__iter__", no_text)
    for function, initial in ((seh, -2), (cxx, -1)):
        assert adapter._x86_state_runs(view, function, initial) == rendered[function.start][0]
    regions = adapter.collect(view, adapter.Options(include_cleanups=True)).regions
    assert [(r.start_addr, r.end_addr, r.state) for r in regions] == expected  # the same ranges either way


def test_x86_instruction_lengths_fall_back_to_the_block():
    view = ef_views.pe_x86()
    block = bn.FakeBasicBlock(0x401000, [2, 5, 5])
    code = bytes(12)
    assert list(adapter._instructions(block, code, view.arch)) == [(0x401000, 2), (0x401002, 5), (0x401007, 5)]  # no lengths
    view.arch.instruction_lengths.update({0x401000: 2, 0x401002: 5})  # the last one cannot be decoded: the block decides
    assert list(adapter._instructions(block, code, view.arch)) == [(0x401000, 2), (0x401002, 5), (0x401007, 5)]
    view.arch.instruction_lengths[0x401007] = 5
    assert adapter._decoded_lengths(block, code, view.arch) == [(0x401000, 2), (0x401002, 5), (0x401007, 5)]
    assert adapter._decoded_lengths(block, code[:4], view.arch) is None  # fewer bytes than the block
    assert adapter._decoded_lengths(block, code, object()) is None  # no get_instruction_info

    class Odd:
        max_instr_length = 0  # nonsense: 16 bytes are offered, as the default

        def __init__(self, length):
            self.length = length
            self.seen = []

        def get_instruction_info(self, data, addr):
            self.seen.append(len(data))
            if self.length == "raise":
                raise RuntimeError
            return None if self.length is None else bn.InstructionInfo(self.length)

    odd = Odd(4)
    assert adapter._decoded_lengths(bn.FakeBasicBlock(0x401000, [20, 4]), bytes(24), odd) == [(0x401000, 4), (0x401004, 4),
                                                                                             (0x401008, 4), (0x40100C, 4),
                                                                                             (0x401010, 4), (0x401014, 4)]  # fmt: skip
    assert odd.seen == [16, 16, 16, 12, 8, 4]  # at most max_instr_length bytes, never past the block's end
    for length in (None, 0, True, "raise"):
        assert adapter._decoded_lengths(block, code, Odd(length)) is None

    class BadBlock:
        start = "x"
        end = 0

    assert adapter._decoded_lengths(BadBlock(), code, odd) is None

    class NoArch:
        @property
        def arch(self):
            raise RuntimeError

    assert adapter._block_arch(None, NoArch(), NoArch()) is None
    assert adapter._block_arch(view, NoArch(), block) is view.arch


def test_x86_state_analysis_polls_for_a_cancel(monkeypatch):
    view = ef_views.pe_x86()
    function = _kat_seh_blocks(view)
    polls: list[int] = []

    def cancelled():
        polls.append(1)
        return False

    monkeypatch.setattr(adapter, "STATE_BLOCK_POLL", 2)
    runs = adapter._x86_state_runs(view, function, -2, cancelled)
    assert runs and runs == adapter._x86_state_runs(view, function, -2) and len(polls) == 4  # blocks 0, 2, 4 and 6
    assert adapter._x86_state_runs(view, function, -2, lambda: True) == []
    calls = 0

    def cancel_during_analysis():  # nothing is cancelled until the state analysis of the first function polls
        nonlocal calls
        calls += 1
        return calls > 3

    real_runs = adapter._x86_state_runs

    def spy(bv, fn, initial, cancelled=None):
        assert cancelled is not None
        return real_runs(bv, fn, initial, cancel_during_analysis)

    monkeypatch.setattr(adapter, "_x86_state_runs", spy)
    result = adapter.Recovery()
    progress = adapter.Progress(None, lambda: calls > 3)
    adapter._collect_pe_x86(view, adapter.Options(), result, progress)
    assert result.cancelled and calls > 3


def test_x86_state_helpers_tolerate_odd_functions():
    view = ef_views.pe_x86()

    class NoBlocks:
        start = X86_KAT_SEH
        basic_blocks = property(lambda self: (_ for _ in ()).throw(RuntimeError()))

    assert adapter._x86_state_runs(view, NoBlocks(), -2) == []

    class Weird:
        start = 0x401000

        def __iter__(self):
            return iter([([], "x")])

    assert list(adapter._instructions(Weird())) == []

    class Zero(Weird):
        def __iter__(self):
            return iter([([], 0)])

    assert list(adapter._instructions(Zero())) == []

    class Opaque:
        start = 0x401000

        def __iter__(self):
            raise RuntimeError

    assert list(adapter._instructions(Opaque())) == []

    class Values:
        def get_reg_value_at(self, addr, reg):
            if reg == "eax":
                return bn.RegisterValue(bn.RegisterValueType.ConstantValue, 0xFFFFFFFE)
            if reg == "ebx":
                raise RuntimeError
            if reg == "ecx":
                return bn.RegisterValue(bn.RegisterValueType.ConstantPointerValue, "nope")
            return bn.RegisterValue(bn.RegisterValueType.UndeterminedValue)

    assert adapter._register_constant(Values(), 0, "eax") == -2
    assert adapter._register_constant(Values(), 0, "ebx") is None and adapter._register_constant(Values(), 0, "ecx") is None
    assert adapter._register_constant(Values(), 0, "edx") is None


def test_x86_safeseh_candidates_and_inline_frames():
    view = ef_views.pe_x86()
    view._symbols.clear()
    headers = pe.build_pe_headers(pe.IMAGE_FILE_MACHINE_I386, pe32_plus=False, image_base=0x400000, directories={10: (0x500, 0x48)})
    view._memory[: len(headers)] = headers
    view.write(0x400500, struct.pack("<I", 0x48))
    view.write(0x400540, struct.pack("<II", 0x400600, 1))
    view.write(0x400600, struct.pack("<I", 0x25F0))  # _except_handler4, registered but unnamed
    view.write(0x401300, b"\x68" + struct.pack("<I", 0x41B098) + b"\x68" + struct.pack("<I", 0x4025F0))  # an inline frame
    view.define_function(0x401300, 0x401340, "inline_frame")
    result = adapter.collect(view)
    assert result.stats["x86 SafeSEH handlers"] == 1
    assert [r.function_addr for r in result.regions if r.source == "x86-eh4"] == [0x401300] * 3
    view.write(0x400540, struct.pack("<II", 0x900000, 1))  # the table points outside the image
    assert adapter.collect(view).errors[0] == "SafeSEH table: SEHandlerTable 0x900000 is outside the image (at 0x400540)"
    empty = ef_views.pe_x86()
    empty._symbols.clear()
    empty._memory[: len(headers)] = headers  # a load config without SafeSEH entries
    assert adapter._safeseh_candidates(empty, adapter._image_bytes(empty, 0x400000, 1 << 24), 0x400000, adapter.Recovery()) == set()


def test_x86_neither_eh3_nor_eh4_and_nothing_found_note():
    view = ef_views.pe_x86()
    view._symbols.clear()
    view.write(0x401300, b"\x68" + struct.pack("<I", 0x41D000) + b"\x68" + struct.pack("<I", 0x401380) + b"\x64\xa1" + bytes(4))
    result = adapter.collect(view)
    assert result.stats["x86 registrations without a scope table"] == 1 and result.errors == []
    skipped = ("1 SEH registration(s) push something that is neither an EH3 nor an EH4 scope table (at 0x401300); "
               "they were skipped.")  # fmt: skip
    assert skipped in result.notes and result.is_warning(skipped)  # dropped data is logged as a warning
    bare = bn.FakeBinaryView(bytes(0x2000), start=0x400000, view_type="PE", arch=ef_views.X86, image_base=0x400000,
                             segments=[bn.FakeSegment(0x400000, 0x2000, executable=True)])  # fmt: skip
    result = adapter.collect(bare)
    assert result.regions == [] and result.notes[0].startswith("No _except_handler3/4, __SEH_prolog4 or __CxxFrameHandler3")


def test_x86_handler4_common_stub():
    view = ef_views.pe_x86()
    view._symbols.clear()
    slot, stub = 0x415200, 0x402600
    view.write(stub, b"\x55\x8b\xec\xff\x75\x14\xff\x75\x10\xff\x75\x0c\xff\x75\x08\xff\x15" + struct.pack("<I", slot))
    view.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, slot, "__imp___except_handler4_common"))
    view.add_code_ref(stub + 15, slot)  # call [__imp__except_handler4_common], no function defined there yet
    assert adapter._x86_targets(view) == {stub: "eh4"}
    view.define_function(0x402580, 0x402700, "covering")
    assert adapter._x86_targets(view) == {0x402580: "eh4"}  # the containing function wins when there is one
    view.write(0x401300, b"\x68" + struct.pack("<I", 0x41B098) + b"\x68" + struct.pack("<I", 0x402580))
    view.define_function(0x401300, 0x401340, "inline_frame")
    assert [r.source for r in adapter.collect(view).regions].count("x86-eh4") == 3


# -------------------------------------------------- x64 handler identification


def test_x64_handler_identified_by_its_callee():
    view = ef_views.pe_x64_fh4(symbols=False)
    common, specific = B + 0x3000, B + 0x3100
    view.write(B + FH4_C_SPECIFIC_HANDLER, b"\xe8" + struct.pack("<i", common - (B + FH4_C_SPECIFIC_HANDLER + 5))
               + b"\xe9" + struct.pack("<i", specific - (B + FH4_C_SPECIFIC_HANDLER + 10)))  # fmt: skip
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, common, "__GSHandlerCheckCommon"))
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, specific, "__C_specific_handler"))
    result = adapter.collect(view)
    assert result.stats["handler routines identified by callee"] == 1
    assert [r.source for r in result.regions].count("x64-seh") == 3
    slot = B + 0x26F00
    view.write(B + FH4_C_SPECIFIC_HANDLER, b"\xff\x15" + struct.pack("<i", slot - (B + FH4_C_SPECIFIC_HANDLER + 6)))
    view.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, slot, "__imp___C_specific_handler"))
    assert adapter._callee_kind(view, B + FH4_C_SPECIFIC_HANDLER, adapter._HandlerNames(view, "x86_64")) == "seh"
    view.write(B + FH4_C_SPECIFIC_HANDLER, b"\x48\xff\x25" + struct.pack("<i", 0x100))
    other = B + FH4_C_SPECIFIC_HANDLER + 7 + 0x100
    view.write(other, struct.pack("<Q", specific))  # an unnamed slot holding the routine's address
    assert adapter._callee_kind(view, B + FH4_C_SPECIFIC_HANDLER, adapter._HandlerNames(view, "x86_64")) == "seh"


def test_gs_only_handler_identified_by_its_code():
    view = ef_views.pe_x64_fh4(symbols=False)
    view.write(B + FH4_C_SPECIFIC_HANDLER, GS_SHAPED_HANDLER)  # hand-assembled for the tests (ef_synthetic)
    view.write(B + 0x22024, struct.pack("<I", 0x48))  # handler data: a cookie offset, not a scope table
    result = adapter.collect(view)
    assert result.stats["GS-only handlers"] == 1 and [r.source for r in result.regions] == ["msvc-fh4"]


def test_exception_directory_is_preferred_over_the_section_name():
    view = ef_views.pe_x64_fh4()
    headers = pe.build_pe_headers(pe.IMAGE_FILE_MACHINE_AMD64, pe32_plus=True, image_base=B, directories={3: (0x26030, 0x18)})
    view._memory[: len(headers)] = headers
    view._sections[".rdata2"] = view._sections.pop(".pdata")  # merged or renamed section
    result = adapter.collect(view)
    assert len(result.regions) == 4 and result.notes == ["Unwind data read from the exception data directory at 0x140026030."]
    lines = adapter.describe_at(view, B + 0x26030, "unwind")[1]  # the cursor on a .pdata entry
    assert lines[:2] == ["cursor is on a .pdata entry",
                         "RUNTIME_FUNCTION at 0x140026030: 0x140001150-0x14000121f, UNWIND_INFO at 0x140022060"]  # fmt: skip
    lines = adapter.describe_at(view, B + FH4_KAT_CXX + 0x10, "unwind")[1]  # the cursor in the function's code
    assert lines[0] == "cursor is in code covered by .pdata" and lines[2] == "UNWIND_INFO at 0x140022060 (RVA 0x22060)"
    huge = ef_views.pe_x64_fh4()
    bad = pe.build_pe_headers(pe.IMAGE_FILE_MACHINE_AMD64, pe32_plus=True, image_base=B, directories={3: (0x7FFFFFF0, 0x100)})
    huge._memory[: len(bad)] = bad  # a directory outside the image: the section is used
    assert len(adapter.collect(huge).regions) == 4


# ------------------------------------------------------ annotation life cycle


def test_rerun_removes_stale_comments_tags_and_refs():
    view = ef_views.pe_x64_fh4()
    first = adapter.collect(view)
    adapter.apply_recovery(view, first)
    subset = adapter.Recovery(regions=first.regions[:1])
    applied = adapter.apply_recovery(view, subset)
    assert applied["stale comments removed"] == 6 and set(view.comments) == {B + 0x1203, B + 0x184A8, B + 0x184C6}
    kat_seh = view.get_function_at(B + FH4_KAT_SEH)
    assert kat_seh.address_tags == [] and kat_seh.user_code_refs == []
    legacy = ef_views.pe_x64_fh4()  # stored in the original layout: no applied record, only the regions
    adapter.apply_recovery(legacy, adapter.collect(legacy), adapter.Options(add_tags=False, link_handlers=False))
    legacy.remove_metadata(adapter.METADATA_APPLIED)
    assert adapter.apply_recovery(legacy, adapter.Recovery())["stale comments removed"] == 9 and legacy.comments == {}


def test_remove_annotations_scans_every_comment():
    view = ef_views.pe_x64_fh4()
    view.set_comment_at(B + 0x10, "[exception-flow] stale line from an old version\nkept")
    view.store_metadata(adapter.METADATA_REGIONS, "[]")
    removed = adapter.remove_annotations(view)
    assert removed["comments"] == 1 and view.comments == {B + 0x10: "kept"}
    assert json.loads(view.query_metadata(adapter.METADATA_APPLIED))["functions"] == []
    view.store_metadata(adapter.METADATA_APPLIED, json.dumps({"tags": [[1, "bogus"], "x"], "code_refs": [[1, 2]], "functions": [True, -1, 5]}))
    assert adapter.created_function_count(view) == 1
    view.store_metadata(adapter.METADATA_APPLIED, "not json")
    assert adapter.created_function_count(view) == 0
    view.store_metadata(adapter.METADATA_APPLIED, "[]")
    assert adapter.created_function_count(view) == 0


def test_remove_annotations_tolerates_failures():
    view = ef_views.pe_x64_fh4()
    adapter.apply_recovery(view, adapter.collect(view))

    class Failing(Exception):
        pass

    def explode(*args):
        raise Failing

    view.undefine_user_symbol = explode
    view.remove_user_function = explode
    removed = adapter.remove_annotations(view, delete_functions=True)
    assert removed["functions"] == 0 and removed["names"] == 0 and removed["comments"] == 9


def test_remove_annotations_counts_only_what_was_there():
    view = ef_views.pe_x64_fh4()
    applied = adapter.apply_recovery(view, adapter.collect(view))
    record = json.loads(view.query_metadata(adapter.METADATA_APPLIED))
    tags, refs = len(record["tags"]), len(record["code_refs"])
    assert tags >= 2 and refs >= 2 and applied["tags"] == tags and applied["code refs"] == refs
    addr, tag_type = record["tags"][0]  # the user deleted one tag and one code reference by hand
    for function in view.get_functions_containing(addr):
        function.remove_user_address_tags_of_type(addr, tag_type)
    view.remove_user_data_tags_of_type(addr, tag_type)
    function_addr, from_addr, to_addr = record["code_refs"][0]
    view.get_function_at(function_addr).remove_user_code_ref(from_addr, to_addr)
    removed = adapter.remove_annotations(view)
    assert removed["tags"] == tags - 1 and removed["code refs"] == refs - 1
    assert all(not f.address_tags and not f.user_code_refs for f in view.functions) and view.data_tags == []
    view.store_metadata(adapter.METADATA_APPLIED, json.dumps(record))  # a stale record: nothing is there any more
    again = adapter.remove_annotations(view)
    assert again["tags"] == 0 and again["code refs"] == 0


def test_remove_annotations_reports_progress_and_can_be_cancelled(monkeypatch):
    view = ef_views.pe_x64_fh4()
    adapter.apply_recovery(view, adapter.collect(view))
    comments, stored = dict(view.comments), dict(view.metadata_store)
    monkeypatch.setattr(adapter, "APPLY_PROGRESS_EVERY", 1)
    texts: list[str] = []
    cancelling = adapter.Progress(texts.append, lambda: len(texts) >= 3)
    assert adapter.remove_annotations(view, delete_functions=True, progress=cancelling) == {"cancelled": 1}
    assert texts == ["Exception Flow: removing comments..."] * 3
    assert view.comments == comments and view.metadata_store == stored  # the undo group rolled everything back
    texts.clear()
    removed = adapter.remove_annotations(view, delete_functions=True, progress=adapter.Progress(texts.append))
    assert removed["comments"] == 9 and removed["functions"] == 4 and view.comments == {}
    phases = [text for index, text in enumerate(texts) if text not in texts[:index]]
    assert phases == [f"Exception Flow: removing {label}..." for label in ("comments", "tags", "code references", "names",
                                                                            "functions")]  # fmt: skip


def test_removing_the_previous_run_reports_progress_and_can_be_cancelled(monkeypatch):
    view = ef_views.pe_x64_fh4()
    adapter.apply_recovery(view, adapter.collect(view))
    comments, stored = dict(view.comments), dict(view.metadata_store)
    tags = (list(view.data_tags), {f.start: list(f.address_tags) for f in view.functions})
    refs = {f.start: list(f.user_code_refs) for f in view.functions}
    monkeypatch.setattr(adapter, "APPLY_PROGRESS_EVERY", 1)
    texts: list[str] = []
    cancelling = adapter.Progress(texts.append, lambda: True)
    assert adapter.apply_recovery(view, adapter.Recovery(), progress=cancelling) == {"cancelled": 1}
    assert texts == ["Exception Flow: applying previous comments..."]  # cancelled while the old run was removed
    assert view.comments == comments and view.metadata_store == stored  # the undo group rolled everything back
    assert (list(view.data_tags), {f.start: list(f.address_tags) for f in view.functions}) == tags
    assert {f.start: list(f.user_code_refs) for f in view.functions} == refs
    texts.clear()
    applied = adapter.apply_recovery(view, adapter.Recovery(), progress=adapter.Progress(texts.append))
    assert applied["stale comments removed"] == 9 and view.comments == {}
    phases = [text for index, text in enumerate(texts) if text not in texts[:index]]
    assert phases == [f"Exception Flow: applying previous {label}..." for label in ("comments", "tags", "code references")]


def test_tags_on_data_and_failures():
    view = ef_views.pe_x64_fh4()
    region = TryRegion(B + 0x1000, B + 0x1010, [Handler(B + 0x19000, "finally")], "x64-seh", B + 0x1000, 0)
    applied = adapter.apply_recovery(view, adapter.Recovery([region]), adapter.Options(define_functions=False))
    assert applied["tags"] == 2 and (B + 0x1000, adapter.TAG_TRY, "try 0x140001000-0x140001010") in view.data_tags
    adapter.remove_annotations(view)
    assert view.data_tags == []

    class NoTagTypes(bn.FakeBinaryView):
        def create_tag_type(self, name, icon):
            raise RuntimeError

    odd = NoTagTypes(bytes(0x100), start=B + 0x1000)
    assert adapter.apply_recovery(odd, adapter.Recovery([region]))["tags"] == 0
    assert adapter._add_tag(object(), 0, adapter.TAG_TRY, "x") is False


def test_link_handlers_creates_named_entry_points():
    view = ef_views.pe_x64_fh4()
    view.get_function_at(B + FH4_KAT_SEH).address_ranges = [bn.AddressRange(B + FH4_KAT_SEH, B + 0x124B)]  # as analysed by BN
    applied = adapter.apply_recovery(view, adapter.collect(view))
    assert applied["functions"] == 6 and view.get_symbol_at(B + 0x124B).name == "__except@kat_seh"
    assert view.get_symbol_at(B + 0x1263).name == "__except@kat_seh+0x37"  # the second one says where it is
    elf = ef_views.elf_x64()
    elf._functions.clear()
    result = adapter.collect(elf)
    adapter.apply_recovery(elf, result)
    assert elf.get_symbol_at(ef_views.FUNC + 0x30).name == "landing_pad@sub_401130"
    x86 = ef_views.pe_x86()
    x86.get_function_at(X86_KAT_SEH).address_ranges = [bn.AddressRange(X86_KAT_SEH, X86_KAT_SEH + 0x20)]
    adapter.apply_recovery(x86, adapter.collect(x86))
    assert x86.get_symbol_at(0x401234).name == "__except_filter@kat_seh"
    assert x86.get_symbol_at(0x40122A).name == "__finally@kat_seh"
    assert x86.get_symbol_at(0x401242).name == "__except@kat_seh"
    names = adapter._funclet_names(x86, [TryRegion(1, 2, [Handler(0x50, "cleanup"), Handler(0x60, "cleanup")], "msvc-fh3", None, 0)])
    assert names == {0x50: "unwind@unknown", 0x60: "unwind@unknown_60"}


def test_function_creation_and_naming_failures():
    view = ef_views.pe_x64_fh4()

    class Exploding(bn.FakeBinaryView):
        def create_user_function(self, addr, plat=None):
            raise RuntimeError

    odd = Exploding(bytes(0x100), start=B + 0x1000)
    assert adapter._make_function(odd, B + 0x1000) is False
    named = ef_views.pe_x64_fh4()  # an existing symbol (from a PDB, say) is never overwritten
    assert adapter._name_function(named, B + FH4_C_SPECIFIC_HANDLER, "y") is False
    assert named.get_symbol_at(B + FH4_C_SPECIFIC_HANDLER).name == "__C_specific_handler"
    assert adapter._name_function(named, B + 0x7000, "fresh") is True and named.get_symbol_at(B + 0x7000).name == "fresh"
    view.define_user_symbol = lambda symbol: (_ for _ in ()).throw(RuntimeError())
    assert adapter._name_function(view, B + 0x7000, "x") is False


def test_code_ref_failures_are_skipped():
    view = ef_views.pe_x64_fh4()
    view.get_function_at(B + FH4_KAT_SEH).add_user_code_ref = lambda *a: (_ for _ in ()).throw(RuntimeError())
    applied = adapter.apply_recovery(view, adapter.collect(view))
    assert applied["code refs"] == 2  # only kat_cxx's
    adapter._remove_code_ref(view, B + 0x9999, 1, 2)  # no function there: ignored


def test_regions_handled_by():
    regions = [
        TryRegion(0x100, 0x110, [Handler(0x900, "finally")], "x64-seh", 0x100, 0),
        TryRegion(0x120, 0x130, [Handler(0x200, "except", None, 0x910)], "x64-seh", 0x100, 1),
        TryRegion(0x140, 0x150, [Handler(0x940, "catch", landing_pad=0x920)], "dwarf-lsda", 0x100, 2),
    ]

    class Function:
        start = 0x900
        address_ranges = [bn.AddressRange(0x900, 0x930)]

    assert adapter.regions_handled_by(regions, Function()) == regions

    class Bare:
        start = 0x900

    assert adapter.regions_handled_by(regions, Bare()) == regions[:1]


def test_function_name_and_metadata_fallbacks():
    view = ef_views.pe_x64_fh4()
    assert adapter.function_name(view, B + FH4_KAT_SEH) == "kat_seh" and adapter.function_name(view, None) is None
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, B + 0x7000, "data_label"))
    assert adapter.function_name(view, B + 0x7000) == "data_label"
    raw = bn.FakeBinaryView(bytes(16))
    assert adapter.describe_function(raw, raw.define_function(0, 4))[1] == [
        "No exception metadata (unwind entry, scope table, FuncInfo or LSDA) belongs to this function."
    ]
    nopdata = ef_views.pe_x64_fh4()
    nopdata._sections.pop(".pdata")
    assert adapter.describe_function(nopdata, nopdata.get_function_at(B + FH4_KAT_SEH))[1] == ["the image has no exception directory"]
    broken = ef_views.pe_x64_fh4()
    broken.write(B + 0x22018, b"\x07")
    lines = adapter.describe_function(broken, broken.get_function_at(B + FH4_KAT_SEH))[1]
    assert lines[-1] == "unsupported UNWIND_INFO version 7 (at 0x140022018)"
    gs = ef_views.pe_x64_fh4()
    gs.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, B + FH4_C_SPECIFIC_HANDLER, "__GSHandlerCheck"))
    lines = adapter.describe_function(gs, gs.get_function_at(B + FH4_KAT_SEH))[1]
    assert lines[-1] == "handler data at 0x140022024 (not decoded: the handler kind is gs)"
    corrupt = ef_views.pe_x64_fh4()
    corrupt.write(B + 0x22074, b"\x80")
    lines = adapter.describe_function(corrupt, corrupt.get_function_at(B + FH4_KAT_CXX))[1]
    assert lines[-1].startswith("handler data at 0x140022070: FuncInfo4 header 0x80 has the reserved bit set")


def test_function_metadata_x86_and_elf():
    view = ef_views.pe_x86()
    lines = adapter.describe_function(view, view.get_function_at(X86_KAT_SEH))[1]
    assert lines[0] == "eh4 table 0x41b098 used at 0x4011ff" and lines[2] == "3 try level(s)"
    lines = adapter.describe_function(view, view.get_function_at(X86_KAT_CXX))[1]
    # kat_cxx only pushes the address of its __ehhandler$ stub (at 0x401124); the stub loads the FuncInfo.
    # Recover attributes that FuncInfo to kat_cxx, and so does the metadata command.
    assert lines[0] == "cxx3 table 0x41b100 used at 0x414ab8 by the __ehhandler$ stub registered at 0x401124"
    assert lines[1] == "FuncInfo at 0x41b100, magic 0x19930522, x86" and "try block 0: states 1-2, catches up to 3" in lines
    assert {r.function_addr for r in adapter.collect(view).regions if r.source == "msvc-fh3"} == {X86_KAT_CXX}
    stub = view.define_function(0x414AA5, 0x414AC2, "stub")
    lines = adapter.describe_function(view, stub)[1]
    assert lines[0] == "cxx3 table 0x41b100 used at 0x414ab8 (the __ehhandler$ stub registered at 0x401124)"
    assert lines[1] == "FuncInfo at 0x41b100, magic 0x19930522, x86"
    merged = ef_views.pe_x86()
    whole = merged.define_function(X86_KAT_CXX, 0x414AC2, "both")  # the registration and the stub in one function
    assert "cxx3 table 0x41b100 used at 0x414ab8" in adapter.describe_function(merged, whole)[1]
    unregistered = ef_views.pe_x86()
    unregistered.write(0x401124, bytes(5))  # nothing pushes the stub any more: the FuncInfo has no owner
    lines = adapter.describe_function(unregistered, unregistered.get_function_at(X86_KAT_CXX))[1]
    assert not any(line.startswith("cxx3 table") for line in lines)
    view.write(0x41B098 + 16, struct.pack("<iII", 5, 0, 0))
    view._symbols.clear()
    view.write(0x401380, b"\x68" + struct.pack("<I", 0x4025F0) + bytes.fromhex("64ff3500000000"))
    lines = adapter.describe_function(view, view.get_function_at(X86_KAT_SEH))[1]
    assert lines[0] == "seh table 0x41b098 used at 0x4011ff" and lines[2] == "0 try level(s)"
    view.write(0x41B100, bytes(4))
    assert adapter.describe_function(view, stub)[1] == [
        "No exception metadata (unwind entry, scope table, FuncInfo or LSDA) belongs to this function."
    ]
    elf = ef_views.elf_x64()
    lines = adapter.describe_function(elf, elf.get_function_at(ef_views.FUNC))[1]
    assert lines[0] == "FDE at 0x402020: 0x401130-0x401190" and any(line.startswith("LSDA at 0x402100") for line in lines)
    bad = elf.define_function(ef_views.BAD_FUNC, ef_views.BAD_FUNC + 0x10, "bad")
    assert adapter.describe_function(elf, bad)[1][-1] == "the call-site encoding cannot be omit (at 0x402180)"
    hdr_only = ef_views.elf_without_sections(corrupt=True)
    lines = adapter.describe_function(hdr_only, hdr_only.define_function(ef_views.PLAIN_FUNC, ef_views.PLAIN_FUNC + 0x20))[1]
    assert lines == ["FDE at 0x402062: 0x401200-0x401220", "  no LSDA", "CIE at 0x40204a: version 1, augmentation 'zR'"] + lines[3:]
    broken_fde = ef_views.elf_without_sections(corrupt=True)
    broken = broken_fde.define_function(ef_views.BAD_FUNC, ef_views.BAD_FUNC + 0x10, "bad")
    assert adapter.describe_function(broken_fde, broken)[1][0].startswith("FDE 0x402035 (listed in .eh_frame_hdr): truncated")


def test_describe_at_kind_checks_and_errors():
    view = ef_views.pe_x64_fh4()
    with pytest.raises(adapter.ImageTooLarge):
        adapter.describe_at(view, B + 0x22060, "unwind", adapter.Options(max_image_bytes=0x1000))
    with pytest.raises(ParseError, match=r"unsupported UNWIND_INFO version 0 \(at 0x140000000\)"):
        adapter.describe_at(view, B, "unwind")
    with pytest.raises(ParseError, match=r"implausible EH4 cookie offsets \(at 0x140024ac8\)"):
        adapter.describe_at(view, B + 0x24AC8, "eh4")  # offsets in a window at the cursor become addresses
    assert adapter._where(ParseError("x", 5), None) == "x (at offset 0x5)" and adapter._where(ParseError("y"), 9) == "y"



def test_x86_eh3_tables_end_to_end():
    view = ef_views.pe_x86()
    handler3, table = 0x402700, 0x41C800
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, handler3, "__except_handler3"))
    eh3 = struct.pack("<iII", -1, 0x401320, 0x401330) + struct.pack("<iII", 0, 0, 0x401338) + struct.pack("<iII", 0, 0, 0)
    view.write(table, eh3)
    view.write(0x401300, b"\x68" + struct.pack("<I", table) + b"\x68" + struct.pack("<I", handler3))
    view.write(0x401310, b"\xc7\x45\xfc\x00\x00\x00\x00")
    function = view.define_function(0x401300, 0x401340, "vc6_seh")
    function.basic_blocks = [bn.FakeBasicBlock(0x401300, [5, 5, 6], [0x401310]), bn.FakeBasicBlock(0x401310, [7, 9], [])]
    regions = [r for r in adapter.collect(view).regions if r.source == "x86-eh3"]
    # the heuristic reads two plausible levels; the code only ever enters level 0, so the table is cut to one
    assert [(r.start_addr, r.end_addr, r.state, r.flags) for r in regions] == [(0x401317, 0x401320, 0, ())]
    assert regions[0].handlers == [Handler(0x401330, "except", None, 0x401320)]
    view.write(0x401310, b"\xc7\x45\xfc\x01\x00\x00\x00")  # level 1 (inside level 0): the table keeps two levels
    regions = [r for r in adapter.collect(view).regions if r.source == "x86-eh3"]
    assert [(r.state, r.enclosing, r.approximate) for r in regions] == [(0, None, False), (1, 0, False)]
    assert adapter.describe_function(view, function)[1][:2] == ["eh3 table 0x41c800 used at 0x401300", "2 try level(s)"]


def test_chained_pdata_entries_belong_to_their_primary():
    from exception_flow.core import unwind_x64

    image = bytearray(0x3000)
    primary = unwind_x64.build_unwind_info(unwind_x64.UnwindInfo(1, 0, 0, 0, []))
    chained = unwind_x64.build_unwind_info(unwind_x64.UnwindInfo(1, unwind_x64.UNW_FLAG_CHAININFO, 0, 0, [],
                                           chained=unwind_x64.RuntimeFunction(0x1000, 0x1100, 0x2000)))  # fmt: skip
    image[0x2000 : 0x2000 + len(primary)] = primary
    image[0x2100 : 0x2100 + len(chained)] = chained
    entries = [unwind_x64.RuntimeFunction(0x1000, 0x1100, 0x2000), unwind_x64.RuntimeFunction(0x1500, 0x1540, 0x2100)]
    assert [adapter._primary_begin(image, entry) for entry in entries] == [0x1000, 0x1000]
    assert adapter._primary_begin(image, unwind_x64.RuntimeFunction(0x1600, 0x1610, 0x2F00)) == 0x1600  # unreadable
    pdata = adapter._Pdata([(e.begin, e.end, adapter._primary_begin(image, e)) for e in entries])
    assert pdata.owner(0x1520) == 0x1000 and pdata.chunk_end(0x1520) == 0x1540 and pdata.owner(0x1200) is None


def test_eh_frame_hdr_section_and_skipped_comments(monkeypatch):
    view = ef_views.elf_without_sections(keep_eh_frame=True)
    view.parent_view = None
    view.add_section(bn.FakeSection(".eh_frame_hdr", ef_views.EH_FRAME_HDR, 0x30))
    assert len(adapter.collect(view).regions) == 2
    monkeypatch.setattr(adapter, "MAX_COMMENT_ADDRESSES", 2)
    result = adapter.collect(ef_views.pe_x64_fh4())
    adapter.apply_recovery(ef_views.pe_x64_fh4(), result, adapter.Options(add_tags=False))
    assert "7 comment address(es) were skipped (at most 2 are annotated)." in result.notes


def test_function_metadata_follows_scope_tables_and_funcinfo():
    view = ef_views.pe_x64_fh4()
    lines = adapter.describe_function(view, view.get_function_at(B + FH4_KAT_SEH))[1]
    assert "handler 0x140001fb0 (__C_specific_handler, seh)" in lines and "3 scope record(s)" in lines
    fh3 = ef_views.pe_x64_fh3()
    lines = adapter.describe_function(fh3, fh3.get_function_at(B + 0x1150))[1]
    assert "FuncInfo at 0x140017310, magic 0x19930522, x64" in lines
    unnamed = ef_views.pe_x64_fh4(symbols=False)
    specific = B + 0x3100
    unnamed.write(B + FH4_C_SPECIFIC_HANDLER, b"\xe9" + struct.pack("<i", specific - (B + FH4_C_SPECIFIC_HANDLER + 5)))
    unnamed.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, specific, "__C_specific_handler"))
    lines = adapter.describe_function(unnamed, unnamed.get_function_at(B + FH4_KAT_SEH))[1]
    assert "handler 0x140001fb0 (unnamed, seh)" in lines and "3 scope record(s)" in lines  # found through its jump



def test_empty_results_explain_themselves():
    plain = ef_views.elf_x64()
    plain.write(ef_views.EXCEPT_TABLE, bytes((0xFF, 0xFF, 0xFF)))  # both LSDAs are now unreadable
    result = adapter.collect(plain)
    assert result.regions == [] and result.errors
    assert "No protected regions were recovered; the problems below say which tables could not be read." in result.notes
    nothing = adapter.collect(bn.FakeBinaryView(bytes(0x40), view_type="ELF", sections=[bn.FakeSection(".eh_frame", 0, 4)]))
    assert nothing.notes[-1] == "No protected regions were found: the binary's exception tables describe no try blocks or handlers."


# ------------------------------------- Parse Here / metadata: handlers and code


def test_metadata_commands_identify_stripped_handlers_like_recover():
    view = ef_views.pe_x64_fh4(symbols=False)  # the stripped static-CRT case: handlers found by structure
    recovered = adapter.collect(view)
    assert recovered.stats["handler routines identified by structure"] == 2
    lines = adapter.describe_function(view, view.get_function_at(B + FH4_KAT_CXX))[1]
    assert "handler 0x140002f90 (unnamed, cxx4, identified by its tables)" in lines
    assert "FuncInfo4 at 0x140022074, header 0x38, function start 0x140001150" in lines
    assert not any("not decoded" in line for line in lines)
    lines = adapter.describe_function(view, view.get_function_at(B + FH4_KAT_SEH))[1]
    assert "handler 0x140001fb0 (unnamed, seh, identified by its tables)" in lines and "3 scope record(s)" in lines
    lines = adapter.describe_at(view, B + 0x22060, "unwind")[1]  # Parse Here > x64 UNWIND_INFO
    assert lines[-1] == "handler 0x140002f90 (unnamed, cxx4, identified by its tables)"
    named = adapter.describe_at(ef_views.pe_x64_fh4(), B + 0x22060, "unwind")[1]
    assert named[-1] == "handler 0x140002f90 (__CxxFrameHandler4, cxx4)"  # by name: no qualifier


def test_metadata_commands_report_callee_and_unknown_handlers():
    view = ef_views.pe_x64_fh4(symbols=False)
    common, specific = B + 0x3000, B + 0x3100
    view.write(B + FH4_C_SPECIFIC_HANDLER, b"\xe8" + struct.pack("<i", common - (B + FH4_C_SPECIFIC_HANDLER + 5))
               + b"\xe9" + struct.pack("<i", specific - (B + FH4_C_SPECIFIC_HANDLER + 10)))  # fmt: skip
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, common, "__GSHandlerCheckCommon"))
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, specific, "__C_specific_handler"))
    lines = adapter.describe_function(view, view.get_function_at(B + FH4_KAT_SEH))[1]
    assert "handler 0x140001fb0 (unnamed, seh, identified by what it calls)" in lines
    broken = ef_views.pe_x64_fh4(symbols=False)
    broken.write(B + 0x22074, b"\x80")  # no table proves what the routine is: Recover lists it as unrecognised
    assert B + FH4_CXX_FRAME_HANDLER4 in adapter.collect(broken).unrecognised
    lines = adapter.describe_function(broken, broken.get_function_at(B + FH4_KAT_CXX))[1]
    assert lines[-2:] == ["handler 0x140002f90 (unnamed, unknown)",
                          "handler data at 0x140022070 (not decoded: the handler kind is unknown)"]  # fmt: skip
    kinds = adapter._PdataKinds(view, bytearray(0x10), B, "x86_64", adapter.Options())  # no exception directory
    assert kinds.kind(0x5000) == ("unknown", "structure") and kinds.kind(0x5000) is kinds.kind(0x5000)
    assert adapter._handler_line(view, B, 0x5000, kinds) == "handler 0x140005000 (unnamed, unknown)"


def test_handler_kinds_survive_an_unreadable_pdata(monkeypatch):
    view = ef_views.pe_x64_fh4(symbols=False)

    def broken(*args):
        raise ParseError("bad table", 0)

    monkeypatch.setattr(adapter, "_pdata_x64", broken)
    image = adapter._image_bytes(view, B, adapter.DEFAULT_MAX_IMAGE)
    assert adapter._PdataKinds(view, image, B, "x86_64", adapter.Options()).kind(FH4_CXX_FRAME_HANDLER4) == (
        "unknown", "structure",
    )  # fmt: skip


def test_arm64_metadata_identifies_stripped_handlers():
    view = ef_views.pe_arm64(symbols=False)
    lines = adapter.describe_function(view, view.get_function_at(A64 + 0x1200))[1]
    assert "handler 0x140001f80 (unnamed, cxx4, identified by its tables)" in lines
    assert any(line.startswith("FuncInfo4 at 0x140003200") for line in lines)
    lines = adapter.describe_at(view, ef_views.ARM64_XDATA_VA, "arm64_xdata")[1]
    assert lines[-1] == "handler 0x140001f00 (unnamed, seh, identified by its tables)"


def test_parse_here_unwind_refuses_code_without_pdata():
    view = ef_views.pe_x64_fh4()
    with pytest.raises(ParseError, match=r"^no \.pdata entry covers the code at 0x140001000: it is a leaf function"):
        adapter.describe_at(view, B + 0x1000, "unwind")  # leaf code: its bytes are no UNWIND_INFO
    lines = adapter.describe_at(view, B + FH4_KAT_CXX + 0x10, "unwind")[1]
    assert lines[0] == "cursor is in code covered by .pdata"  # covered code still works
    nopdata = ef_views.pe_x64_fh4()
    nopdata._sections.pop(".pdata")
    with pytest.raises(ParseError, match=r"^the image has no exception directory, so nothing describes the code"):
        adapter.describe_at(nopdata, B + FH4_KAT_CXX, "unwind")
    executable = ef_views.pe_x64_fh4()  # an UNWIND_INFO that a .pdata entry uses decodes even in executable memory
    executable.get_segment_at(B + 0x22060).executable = True
    lines = adapter.describe_at(executable, B + 0x22060, "unwind")[1]
    assert lines[0] == "UNWIND_INFO at 0x140022060 (RVA 0x22060)"
    with pytest.raises(ParseError, match="no .pdata entry covers the code at 0x140022061"):
        adapter.describe_at(executable, B + 0x22061, "unwind")  # one byte in: not a structure any entry uses
    assert adapter.describe_at(view, B + 0x22060, "unwind")[1][0] == "UNWIND_INFO at 0x140022060 (RVA 0x22060)"


def test_parse_here_arm64_xdata_follows_code_to_its_record():
    view = ef_views.pe_arm64()
    lines = adapter.describe_at(view, A64 + 0x1210, "arm64_xdata")[1]
    assert lines[0] == "cursor is in code covered by .pdata (function 0x140001200)"
    assert lines[-1] == "handler 0x140001f80 (__CxxFrameHandler4, cxx4)"
    with pytest.raises(ParseError, match=r"the \.pdata entry for the code at 0x140001100 holds packed unwind data"):
        adapter.describe_at(view, A64 + 0x1104, "arm64_xdata")
    with pytest.raises(ParseError, match=r"^no \.pdata entry covers the code at 0x140001f00: it is a leaf function"):
        adapter.describe_at(view, A64 + 0x1F00, "arm64_xdata")
    view.get_segment_at(ef_views.ARM64_XDATA_VA).executable = True
    assert adapter.describe_at(view, ef_views.ARM64_XDATA_VA, "arm64_xdata")[1][0] == ".xdata at 0x140003000 (RVA 0x3000)"
    unreadable = ef_views.pe_arm64()
    unreadable._sections.pop(".pdata")
    image = adapter._image_bytes(unreadable, A64, adapter.DEFAULT_MAX_IMAGE)
    image[0x3C:0x40] = bytes(4)  # no PE header any more: neither a data directory nor a .pdata section
    with pytest.raises(ParseError, match=r"^the image has no exception directory"):
        adapter._arm64_xdata_target(unreadable, image, A64, A64 + 0x1210)


# ------------------------------------------------------ limits on the collected work


def _many_scope_tables(functions: int, records: int) -> bn.FakeBinaryView:
    """An x64 PE whose ``functions`` functions each have a ``records``-record __C_specific_handler scope table."""
    image = bytearray(0x20000)
    handler = 0x1F00
    entries = []
    position = 0x4000
    for index in range(functions):
        begin = 0x1000 + index * 0x10
        scope = unwind_x64.build_c_scope_table(
            [unwind_x64.CScopeRecord(begin + 1, begin + 2 + record % 8, 0x1E00, begin + 0xC) for record in range(records)]
        )
        info = unwind_x64.build_unwind_info(
            unwind_x64.UnwindInfo(1, unwind_x64.UNW_FLAG_EHANDLER, 0, 0, [], handler_rva=handler), scope
        )
        image[position : position + len(info)] = info
        entries.append(unwind_x64.RuntimeFunction(begin, begin + 0x10, position))
        position += (len(info) + 3) & ~3
    pdata = unwind_x64.build_pdata(entries)
    image[0x10000 : 0x10000 + len(pdata)] = pdata
    segments = [bn.FakeSegment(B, 0x1000), bn.FakeSegment(B + 0x1000, 0x3000, executable=True), bn.FakeSegment(B + 0x4000, 0x1C000)]
    sections = [bn.FakeSection(".text", B + 0x1000, 0x3000), bn.FakeSection(".xdata", B + 0x4000, 0xC000),
                bn.FakeSection(".pdata", B + 0x10000, len(pdata))]  # fmt: skip
    view = bn.FakeBinaryView(bytes(image), start=B, segments=segments, sections=sections, view_type="PE", arch=ef_views.X64,
                             image_base=B)  # fmt: skip
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, B + handler, "__C_specific_handler"))
    return view


def test_collected_regions_are_capped(monkeypatch):
    assert adapter.MAX_COLLECTED_REGIONS == models.MAX_STORED_REGIONS
    view = _many_scope_tables(40, 16)
    assert len(adapter.collect(view).regions) == 640
    monkeypatch.setattr(adapter, "MAX_COLLECTED_REGIONS", 100)
    result = adapter.collect(view)
    assert len(result.regions) == 100 and result.stats["regions"] == 100
    assert result.stats["regions dropped"] == 12  # the seventh table overflowed; collecting then stopped
    assert "Only the first 100 regions were collected; the rest were dropped." in result.notes
    capped = adapter.Recovery()
    capped.add(result.regions[:60])
    capped.add(result.regions[:60])
    capped.add(result.regions[:5])
    assert len(capped.regions) == 100 and capped.full and capped.stats["regions dropped"] == 25
    assert capped.notes == ["Only the first 100 regions were collected; the rest were dropped."]


def test_cancel_is_noticed_between_handler_tables():
    view = _many_scope_tables(40, 16)
    asked: list[int] = []

    def cancelled() -> bool:  # the first polls come before the per-table loop
        asked.append(1)
        return len(asked) > 6

    result = adapter.collect(view, progress=adapter.Progress(None, cancelled))
    assert result.cancelled and len(asked) == 7  # stopped at the first poll that said so
    assert len(result.regions) < 640 and view.metadata_store == {}


def test_code_reference_plan_is_capped(monkeypatch):
    view = ef_views.pe_x64_fh4()
    result = adapter.collect(view)
    assert len(adapter._code_ref_plan(view, result.regions)) == 6
    monkeypatch.setattr(adapter, "MAX_CODE_REFS", 2)
    record = adapter.Recovery()
    ticks: list[str] = []
    plan = adapter._code_ref_plan(view, result.regions, ticks.append, record)
    assert len(plan) == 2 and ticks and "Only the first 2 code references were examined (limit)." in record.notes
    applied = adapter.apply_recovery(view, result)
    assert applied["code refs"] == 2 and result.stats["code references limit reached"] == 1


def test_limits_that_cut_the_work_are_reported(monkeypatch):
    result = adapter.collect(ef_views.pe_x64_fh4(), adapter.Options(max_entries=1))
    assert "Only the first 1 runtime functions of 2 were examined (limit)." in result.notes
    assert result.stats["runtime functions skipped"] == 1
    elf = adapter.collect(ef_views.elf_x64(), adapter.Options(max_entries=1))
    assert "Only the first 1 FDEs of 3 were examined (limit)." in elf.notes and elf.stats["FDEs skipped"] == 2
    arm = adapter.collect(ef_views.elf_arm(), adapter.Options(max_entries=1))
    assert "Only the first 1 .ARM.exidx entries of 3 were examined (limit)." in arm.notes
    monkeypatch.setattr(adapter, "MAX_TAGS", 1)
    view = ef_views.pe_x64_fh4()
    result = adapter.collect(view)
    applied = adapter.apply_recovery(view, result)
    assert applied["tags"] == 1 and "Only the first 1 tags of 9 were examined (limit)." in result.notes
    assert result.stats["tags skipped"] == 8
    regions_from_lsda = recover.regions_from_lsda
    monkeypatch.setattr(recover, "MAX_LSDA_HANDLERS", 1)
    monkeypatch.setattr(recover, "regions_from_lsda", lambda lsda, **kwargs: regions_from_lsda(lsda, max_handlers=1, **kwargs))
    cut = adapter.collect(ef_views.elf_x64())
    assert cut.stats["LSDAs cut at the handler limit"] == 1
    assert "Only the first 1 handlers of each LSDA were examined (limit)." in cut.notes
    assert cut.is_warning("Only the first 1 handlers of each LSDA were examined (limit).")


def test_x86_site_limit_holds_across_segments(monkeypatch):
    base = 0x400000
    memory = bytearray(0x3000)
    helper = 0x401F00
    for segment in (0x401000, 0x402000):
        for index in range(4):
            site = segment + 0x10 * index
            memory[site - base : site - base + 10] = (b"\x68" + struct.pack("<I", 0x41B000 + 0x10 * index)
                                                      + b"\xe8" + struct.pack("<i", helper - (site + 10)))  # fmt: skip
    segments = [bn.FakeSegment(base, 0x1000), bn.FakeSegment(0x401000, 0x1000, executable=True),
                bn.FakeSegment(0x402000, 0x1000, executable=True)]  # fmt: skip
    view = bn.FakeBinaryView(bytes(memory), start=base, segments=segments, view_type="PE", arch=ef_views.X86, image_base=base)
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, helper, "__SEH_prolog4"))
    image = adapter._image_bytes(view, base, adapter.DEFAULT_MAX_IMAGE)
    found = adapter._x86_sites(view, image, base, adapter.Recovery(), adapter.Progress())
    assert found is not None and len(found[0]) == 8
    monkeypatch.setattr(recover, "MAX_X86_SITES", 3)
    result = adapter.Recovery()
    sites, _ = adapter._x86_sites(view, image, base, result, adapter.Progress())
    assert len(sites) == 3 and {site.site for site in sites} <= {0x401000, 0x401010, 0x401020, 0x401030}
    assert "Only the first 3 x86 EH table registrations were examined (limit)." in result.notes
    assert result.stats["x86 EH table registrations limit reached"] == 1


def _old_stub_owners(sites: list[recover.X86Site], codes: list[tuple[int, bytes]]) -> dict[int, int]:
    """The original formulation: every possible stub start (97 per C++ site) in one set."""
    stubs = {site.site - back for site in sites if site.kind == "cxx3" for back in range(97)}
    if not stubs:
        return {}
    stub_refs: dict[int, list[int]] = {}
    for start, code in codes:
        for value, users in recover.immediate_sites(code, start, stubs).items():
            stub_refs.setdefault(value, []).extend(users)
    owners = {}
    for site in sites:
        if site.kind == "cxx3":
            owner = recover.stub_owner(stub_refs, site.site)
            if owner is not None:
                owners[site.site] = owner
    return owners


def test_stub_owners_match_the_original_formulation():
    base = 0x401000
    rng = random.Random(97)
    filler = bytes(value for value in range(0x100) if value not in (0x68, 0xB8))  # no stray push/mov opcodes
    sites = [recover.X86Site("cxx3", 0x401400, 0x41B100), recover.X86Site("cxx3", 0x401600, 0x41B200),
             recover.X86Site("cxx3", 0x401700, 0x41B300), recover.X86Site("seh", 0x401800, 0x41B400)]  # fmt: skip
    for round_ in range(20):
        code = bytearray(rng.choice(filler) for _ in range(0x900))
        pushes = {0x10: 0x401400, 0x20: 0x401600 - 96, 0x30: 0x401700 - 97, 0x40: 0x401800}  # back 0, 96 and 97
        for offset, value in pushes.items():
            code[offset : offset + 5] = b"\x68" + struct.pack("<I", value)
        for _ in range(round_):  # and more references at random distances (0-119 bytes before a site)
            offset = rng.randrange(0x50, 0x300)
            code[offset : offset + 5] = rng.choice(b"\x68\xb8").to_bytes(1, "little") + struct.pack(
                "<I", rng.choice((0x401400, 0x401600, 0x401700)) - rng.randrange(0, 120)
            )
        codes = [(base, bytes(code))]
        owners = adapter._stub_owners(sites, codes)
        assert owners == _old_stub_owners(sites, codes)
        if round_ == 0:  # 0 and 96 bytes back match, 97 is too far, and seh sites have no stub
            assert owners == {0x401400: 0x401010, 0x401600: 0x401020}
    assert adapter._stub_owners(sites[3:], codes) == {}
    assert adapter._stub_owners(sites, codes, lambda: True) == {}  # cancelled before the first segment


def test_x86_collection_is_cancelled_inside_a_segment(monkeypatch):
    monkeypatch.setattr(recover, "SCAN_WINDOW", 16)
    asked: list[int] = []

    def cancelled() -> bool:  # false after the first window, true from then on
        asked.append(1)
        return len(asked) > 1

    result = adapter.collect(ef_views.pe_x86(), progress=adapter.Progress(None, cancelled))
    assert result.cancelled and result.regions == [] and len(asked) <= 4
    view = ef_views.pe_x86()
    function = view.get_function_at(X86_KAT_SEH)
    assert adapter.describe_function(view, function, progress=adapter.Progress(None, lambda: True))[1] == []
    assert adapter.describe_function(view, function)[1][0] == "eh4 table 0x41b098 used at 0x4011ff"  # not cancelled


# ------------------------------------------------------ one bad LSDA, oversized data


SPEC_LSDA = 0x402400


def _elf_with_a_long_specification() -> bn.FakeBinaryView:
    """elf_x64 whose first FDE's LSDA allows 300 types and whose second FDE uses the valid LSDA."""
    view = ef_views.elf_x64()
    types = [ef_views.DATA + 0x10 * index for index in range(1, 301)]
    lsda = eh_frame.LSDA(0, 0, 0xFF, 0x03, 0x01, [eh_frame.CallSite(0x10, 0x8, 0x30, 1)], [eh_frame.ActionRecord(0, -1, 0)],
                         types, exception_specs=[(-1, list(range(1, 301)))])  # fmt: skip
    view.write(SPEC_LSDA, eh_frame.build_lsda(lsda, eh_frame.EncodingContext(data_addr=SPEC_LSDA, func_base=ef_views.FUNC)))
    parsed = eh_frame.parse_eh_frame_section(view.read(ef_views.EH_FRAME, 0x100), ef_views.EH_FRAME)
    cxx, plain = parsed.cies
    frame = eh_frame.build_eh_frame(
        [cxx, eh_frame.FDE(cxx, ef_views.FUNC, 0x60, SPEC_LSDA), eh_frame.FDE(cxx, ef_views.BAD_FUNC, 0x10, ef_views.EXCEPT_TABLE),
         plain, eh_frame.FDE(plain, ef_views.PLAIN_FUNC, 0x20, None)],
        ef_views.EH_FRAME, terminator=True,
    )  # fmt: skip
    assert len(frame) == view.sections[".eh_frame"].length
    view.write(ef_views.EH_FRAME, frame)
    return view


def test_one_bad_lsda_does_not_stop_the_others(monkeypatch):
    ran: list[str] = []
    for name in ("_collect_compact_unwind", "_collect_arm_ehabi"):
        original = getattr(adapter, name)
        monkeypatch.setattr(adapter, name, lambda *args, name=name, original=original: (ran.append(name), original(*args))[1])
    result = adapter.collect(_elf_with_a_long_specification())
    assert result.errors == [] and ran == ["_collect_compact_unwind", "_collect_arm_ehabi"]
    spec = next(region for region in result.regions if region.function_addr == ef_views.FUNC)
    allowed = spec.handlers[0].spec_types
    assert spec.handlers[0].kind == "exception_spec" and len(allowed) == models.MAX_DETAIL_ITEMS
    assert allowed[0] == f"{ef_views.DATA + 0x10:#x}" and allowed[-1] == "... 45 more"
    assert sorted(r.state for r in result.regions if r.function_addr == ef_views.BAD_FUNC) == [1, 3]
    regions_from_lsda = recover.regions_from_lsda

    def broken_for_the_first(lsda, **kwargs):
        if kwargs["function_addr"] == ef_views.FUNC:
            raise ParseError("region data out of range")
        return regions_from_lsda(lsda, **kwargs)

    monkeypatch.setattr(recover, "regions_from_lsda", broken_for_the_first)
    ran.clear()
    result = adapter.collect(_elf_with_a_long_specification())
    assert result.errors == [f"LSDA {SPEC_LSDA:#x} of {ef_views.FUNC:#x}: region data out of range"]
    assert sorted(r.state for r in result.regions) == [1, 3] and ran == ["_collect_compact_unwind", "_collect_arm_ehabi"]


def test_catch_locator_is_asked_once_per_landing_pad(monkeypatch):
    calls: list[tuple[int, set[int]]] = []
    monkeypatch.setattr(adapter._CatchLocator, "locate", lambda self, filters, pad: calls.append((pad, set(filters))) or {})
    adapter.collect(ef_views.elf_x64())
    pad = ef_views.FUNC
    assert calls == [(pad + 0x30, {1, 2, 3}), (pad + 0x50, set()), (pad + 0x58, set())]


def _recording(view: bn.FakeBinaryView) -> bn.FakeBinaryView:
    class Recording(type(view)):
        def read(self, addr, length):
            self.requested.append(length)
            return super().read(addr, length)

    view.__class__ = Recording
    view.requested = []
    return view


def test_oversized_dwarf_sections_are_not_read():
    limit = 1 << 20
    options = adapter.Options(max_image_bytes=limit)
    hint = "above the 1 MiB limit (Settings > Exception Flow > Maximum Image Size)"
    view = _recording(ef_views.elf_x64())
    view._sections[".eh_frame"] = bn.FakeSection(".eh_frame", ef_views.EH_FRAME, 0x10000000)
    result = adapter.collect(view, options)
    assert result.errors == [f".eh_frame at 0x402000 is 256 MiB, {hint}"] and result.regions == []
    assert all(length <= limit for length in view.requested)
    with pytest.raises(adapter.ImageTooLarge, match=r"\.eh_frame at 0x402000 is 256 MiB"):
        adapter.describe_function(view, view.get_function_at(ef_views.FUNC), options)
    tables = _recording(ef_views.elf_x64())  # an LSDA in an oversized section is read through a bounded window
    tables._sections[".gcc_except_table"] = bn.FakeSection(".gcc_except_table", ef_views.EXCEPT_TABLE, 0x10000000)
    result = adapter.collect(tables, options)
    assert len(result.regions) == 2 and all(length <= limit for length in tables.requested)
    assert result.errors == ["LSDA 0x402180 of 0x401300: the call-site encoding cannot be omit (at 0x402180)"]
    with pytest.raises(ParseError, match=r"cannot be omit \(at 0x402180\)"):  # offsets from the window, not the section
        adapter.describe_at(tables, ef_views.BAD_LSDA, "lsda", options)
    arm = _recording(ef_views.elf_arm())
    arm._sections[".ARM.exidx"] = bn.FakeSection(".ARM.exidx", ef_views.ARM_EXIDX, 0x10000000)
    assert adapter.collect(arm, options).errors == [f".ARM.exidx at 0x9000 is 256 MiB, {hint}"]
    assert all(length <= limit for length in arm.requested)
    macho = _recording(ef_views.macho_compact())
    macho._sections["__unwind_info"] = bn.FakeSection("__unwind_info", ef_views.MACHO_BASE + 0x2000, 0x10000000)
    assert adapter.collect(macho, options).errors == [f"__unwind_info at 0x100002000 is 256 MiB, {hint}"]
    assert all(length <= limit for length in macho.requested)


def test_dynamic_table_read_is_bounded():
    from exception_flow.core import elf

    bare = _recording(ef_views.elf_x64())
    bare._sections = {}
    bare.write(ef_views.DATA + 0xA00, struct.pack("<QQQQ", elf.DT_PLTGOT, 0x404C00, 0, 0))
    header = elf.build_elf_header([elf.ProgramHeader(elf.PT_DYNAMIC, 0, ef_views.DATA + 0xA00, 0x10000000, 0x10000000, 6)])
    bare.parent_view = bn.FakeBinaryView(header)
    assert adapter._data_base(bare) == (0x404C00, "DT_PLTGOT") and max(bare.requested) <= adapter.DYNAMIC_READ


# ------------------------------------------------------- stored state and names


def test_load_recovery_tolerates_hostile_summaries_and_host_errors():
    view = ef_views.pe_x64_fh4()
    adapter.apply_recovery(view, adapter.collect(view))
    view.store_metadata(adapter.METADATA_SUMMARY, "[" * 100000 + "]" * 100000)
    loaded = adapter.load_recovery(view)
    assert len(loaded.regions) == 4 and loaded.stats == {}
    assert adapter.remove_annotations(view)["comments"] == 9
    for failure in (TypeError("cannot convert the value"), RecursionError("too deep")):

        class Failing(bn.FakeBinaryView):
            def query_metadata(self, key, failure=failure):
                if key == adapter.METADATA_REGIONS:
                    raise failure
                return super().query_metadata(key)

        broken = ef_views.pe_x64_fh4()
        adapter.apply_recovery(broken, adapter.collect(broken))
        broken.__class__ = Failing
        with pytest.raises(ParseError, match=rf"stored regions could not be read \({type(failure).__name__}\)"):
            adapter.load_recovery(broken)
        assert adapter.remove_annotations(broken)["comments"] == 9  # the applied record still lists them


def test_stored_state_is_versioned():
    view = ef_views.pe_x64_fh4()
    adapter.apply_recovery(view, adapter.collect(view))
    state = json.loads(view.query_metadata(adapter.METADATA_STATE))
    assert state == {"format": "exception-flow-state", "version": 1, "stored": 4, "found": 4, "truncated": False}
    assert json.loads(view.query_metadata(adapter.METADATA_APPLIED))["version"] == 1
    legacy = ef_views.pe_x64_fh4()  # the regions and summary only, as stored before the state existed
    legacy.store_metadata(adapter.METADATA_REGIONS, view.query_metadata(adapter.METADATA_REGIONS))
    legacy.store_metadata(adapter.METADATA_SUMMARY, view.query_metadata(adapter.METADATA_SUMMARY))
    assert len(adapter.load_recovery(legacy).regions) == 4
    view.store_metadata(adapter.METADATA_STATE, "not json")
    assert len(adapter.load_recovery(view).regions) == 4  # an unreadable state counts as the older layout
    view.store_metadata(adapter.METADATA_STATE, json.dumps({"version": True}))
    assert len(adapter.load_recovery(view).regions) == 4
    view.store_metadata(adapter.METADATA_STATE, json.dumps({"version": 99}))
    with pytest.raises(ParseError, match="stored by a newer version of Exception Flow; run Recover again"):
        adapter.load_recovery(view)
    removed = ef_views.pe_x64_fh4()
    adapter.apply_recovery(removed, adapter.collect(removed))
    removed.remove_metadata(adapter.METADATA_STATE)
    adapter.remove_annotations(removed)  # re-stores the result, and with it the current state
    assert json.loads(removed.query_metadata(adapter.METADATA_STATE))["version"] == 1
    assert json.loads(removed.query_metadata(adapter.METADATA_APPLIED))["version"] == 1


def test_names_with_line_breaks_stay_on_one_comment_line():
    view = ef_views.pe_x64_fh4()
    odd = "A\nB\rC\x85D\u2028E\x0bF"
    region = TryRegion(B + 0x1203, B + 0x1210, [Handler(B + 0x184A8, "catch", odd)], "msvc-fh4", B + FH4_KAT_CXX, 1)
    view.set_comment_at(B + 0x1203, "user note")
    for _ in range(2):  # a second run must find and replace every line of the first
        adapter.apply_recovery(view, adapter.Recovery([region]), adapter.Options(define_functions=False, link_handlers=False))
        assert set(view.comments) == {B + 0x1203, B + 0x184A8}
        for text in view.comments.values():
            ours = [line for line in text.splitlines() if line != "user note"]
            assert len(ours) == 1 and ours[0].startswith(adapter.COMMENT_PREFIX) and "A?B?C?D?E?F" in ours[0], text
    tags = [tag for function in view.functions for tag in function.address_tags] + view.data_tags
    assert tags and all(len(data.splitlines()) == 1 for _, _, data in tags)
    adapter.remove_annotations(view)
    assert view.comments == {B + 0x1203: "user note"}


# ------------------------------------------------ hostile tables: bounded work


def _overlapping_eh_frame_view(listed: int = 1000) -> bn.FakeBinaryView:
    """An ELF whose 64 KiB .eh_frame chains fake CIEs through every FDE, and whose .eh_frame_hdr lists ``listed`` FDEs."""
    from ef_hostile import overlapping_cie_eh_frame

    base, frame_addr = 0x400000, 0x410000
    frame = overlapping_cie_eh_frame(0x10000)
    hdr_addr = frame_addr + len(frame)
    fdes = [13 + 37 * index for index in range(2, 2 + listed)]  # the linear scan cannot parse these (overlapping CIEs)
    hdr = eh_frame.build_eh_frame_hdr(frame_addr, [(0x1000 + offset, frame_addr + offset) for offset in fdes],
                                      eh_frame.EncodingContext(data_addr=hdr_addr))  # fmt: skip
    memory = bytearray(hdr_addr - base + len(hdr))
    memory[frame_addr - base : frame_addr - base + len(frame)] = frame
    memory[hdr_addr - base :] = hdr
    sections = [bn.FakeSection(".eh_frame", frame_addr, len(frame)), bn.FakeSection(".eh_frame_hdr", hdr_addr, len(hdr))]
    return bn.FakeBinaryView(bytes(memory), start=base, segments=[bn.FakeSegment(base, len(memory))], sections=sections,
                             view_type="ELF", arch=ef_views.X64)  # fmt: skip


def test_overlapping_eh_frame_records_are_refused_not_copied():
    view = _overlapping_eh_frame_view()
    result = adapter.collect(view)
    assert not result.cancelled and result.stats["problems"] > 1000
    assert any("CIE overlaps CIEs already read" in error for error in result.errors)
    assert result.stats["FDEs from .eh_frame_hdr"] == 1  # the first listed FDE copies its fake CIE; the rest overlap it
    cancelled = adapter.collect(_overlapping_eh_frame_view(), progress=adapter.Progress(None, lambda: True))
    assert cancelled.cancelled and "FDEs" not in cancelled.stats and "LSDAs" not in cancelled.stats
    asked: list[int] = []

    def after_the_linear_scan() -> bool:  # the scan polls twice (records 0 and 1024), then the listed FDEs
        asked.append(1)
        return len(asked) > 2

    late = adapter.collect(_overlapping_eh_frame_view(), progress=adapter.Progress(None, after_the_linear_scan))
    assert late.cancelled and "FDEs from .eh_frame_hdr" not in late.stats and len(asked) == 4
    lines = adapter.describe_function(view, view.define_function(0x1000 + 13 + 37 * 2, 0x1000 + 13 + 37 * 2 + 0x10))[1]
    assert lines[0].startswith("FDE at ")  # Show Exception Metadata reads the same table through parse_fdes


def test_collected_handlers_are_capped(monkeypatch):
    assert adapter.MAX_COLLECTED_HANDLERS == 2_000_000
    regions = [TryRegion(0x1000 + index, 0x1001 + index, [Handler(0x2000, "catch_all")] * 3, "dwarf-lsda") for index in range(10)]
    monkeypatch.setattr(adapter, "MAX_COLLECTED_HANDLERS", 10)
    capped = adapter.Recovery()
    capped.add(regions[:2])
    assert capped.handlers == 6 and not capped.full
    capped.add(regions[2:5])
    assert len(capped.regions) == 3 and capped.handlers == 9 and capped.full and capped.stats["regions dropped"] == 2
    assert capped.notes == ["Only the first 10 handlers were collected; the rest were dropped."]
    capped.add(regions[5:])
    assert len(capped.regions) == 3 and capped.stats["regions dropped"] == 7 and len(capped.notes) == 1
    spec = TryRegion(0x3000, 0x3004, [Handler(0x2000, "exception_spec", spec_types=("int", "long")),
                                      Handler(0x2000, "catch", "int", continuations=(0x5000,))], "msvc-fh4")  # fmt: skip
    assert adapter._handler_weight(spec) == 3 + 2
    monkeypatch.setattr(adapter, "MAX_COLLECTED_HANDLERS", 3)
    result = adapter.collect(ef_views.elf_x64())  # catch(int), catch(std::exception&), catch(...); then throw(int)
    assert len(result.regions) == 1 and result.full and result.stats["regions dropped"] == 1
    assert "Only the first 3 handlers were collected; the rest were dropped." in result.notes


def _handler_heavy_elf(lsdas: int, sites: int = 64, chain: int = 256) -> bn.FakeBinaryView:
    """An ELF with ``lsdas`` FDEs, each with its own LSDA: ``sites`` call sites sharing a chain of ``chain`` catches."""
    base, text, frame_addr, tables = 0x400000, 0x401000, 0x402000, 0x404000
    memory = bytearray(0x4000 + 0x400 * lsdas + 0x100)
    call_sites = [eh_frame.CallSite(4 * index, 4, 0x200, 1) for index in range(sites)]
    actions = [eh_frame.ActionRecord(2 * index, 1, 1, 2 * index + 2) for index in range(chain - 1)]
    actions.append(eh_frame.ActionRecord(2 * chain - 2, 1, 0))
    cie = eh_frame.CIE("zLR", 1, -8, 16, fde_encoding=0x1B, lsda_encoding=0x1B)
    records: list[eh_frame.CIE | eh_frame.FDE] = [cie]
    for index in range(lsdas):
        function, address = text + 0x100 * index, tables + 0x400 * index
        lsda = eh_frame.LSDA(0, 0, 0xFF, 0x03, 0x01, call_sites, actions, [0x405F00])
        raw = eh_frame.build_lsda(lsda, eh_frame.EncodingContext(data_addr=address, func_base=function))
        assert len(raw) <= 0x400
        memory[address - base : address - base + len(raw)] = raw
        records.append(eh_frame.FDE(cie, function, 0x100, address))
    frame = eh_frame.build_eh_frame(records, frame_addr, terminator=True)
    memory[frame_addr - base : frame_addr - base + len(frame)] = frame
    sections = [bn.FakeSection(".text", text, 0x1000), bn.FakeSection(".eh_frame", frame_addr, len(frame)),
                bn.FakeSection(".gcc_except_table", tables, 0x400 * lsdas)]  # fmt: skip
    return bn.FakeBinaryView(bytes(memory), start=base, segments=[bn.FakeSegment(base, len(memory))], sections=sections,
                             view_type="ELF", arch=ef_views.X64)  # fmt: skip


def test_handlers_of_many_lsdas_are_capped_in_total(monkeypatch):
    options = adapter.Options(analyse_code=False)
    whole = adapter.collect(_handler_heavy_elf(2, sites=4, chain=8), options)
    assert len(whole.regions) == 8 and not whole.full and whole.handlers == 64
    monkeypatch.setattr(adapter, "MAX_COLLECTED_HANDLERS", 20000)
    result = adapter.collect(_handler_heavy_elf(3), options)  # 3 LSDAs x 64 call sites x 256 handlers = 49152
    assert result.full and result.handlers <= 20000 and result.stats["LSDAs"] == 2  # the third LSDA is not decoded
    assert sum(adapter._handler_weight(region) for region in result.regions) == result.handlers == 64 * 256 + 14 * 256
    assert "Only the first 20000 handlers were collected; the rest were dropped." in result.notes


def _many_starts_pe(count: int, *, same_begin: bool) -> bn.FakeBinaryView:
    """pe_x64_fh4 whose .pdata holds ``count`` entries using kat_cxx's unwind info (and so its FuncInfo4)."""
    view = ef_views.pe_x64_fh4()
    view._memory.extend(bytes(0x50000 - len(view._memory)))
    view._segments.append(bn.FakeSegment(B + 0x30000, 0x20000))
    begins = [FH4_KAT_CXX if same_begin else FH4_KAT_CXX + 0x10 * index for index in range(count)]
    pdata = unwind_x64.build_pdata([unwind_x64.RuntimeFunction(begin, begin + 0x10, 0x22060) for begin in begins])
    view.write(B + 0x30000, pdata)
    view._sections[".pdata"] = bn.FakeSection(".pdata", B + 0x30000, len(pdata))
    return view


def test_parse_here_funcinfo4_used_by_many_functions_is_bounded():
    view = _many_starts_pe(10000, same_begin=False)
    title, lines = adapter.describe_at(view, B + 0x22074, "funcinfo4")
    assert title == "FuncInfo4" and lines[0] == f"as used by the code at {B + FH4_KAT_CXX:#x}:"
    assert sum(line.startswith("as used by the code at") for line in lines) == adapter.MAX_FH4_STARTS_DESCRIBED
    shown = ", ".join(f"{B + FH4_KAT_CXX + 0x10 * index:#x}" for index in range(4, 4 + adapter.MAX_STARTS_LISTED))
    assert lines[-1] == f"also used by the code at {shown} and {10000 - 4 - 64} more (not decoded: limit)"
    assert len(lines) < 200
    assert adapter.describe_at(view, B + 0x22074, "funcinfo4", progress=adapter.Progress(None, lambda: True)) == ("FuncInfo4", [])
    asked: list[int] = []

    def after_the_search() -> bool:  # 10000 entries: polled at 0, 2048, ..., 8192; then once more and per start
        asked.append(1)
        return len(asked) > 7

    lines = adapter.describe_at(view, B + 0x22074, "funcinfo4", progress=adapter.Progress(None, after_the_search))[1]
    assert sum(line.startswith("as used by the code at") for line in lines) == 1 and len(asked) == 8


def test_function_metadata_report_is_bounded(monkeypatch):
    monkeypatch.setattr(adapter, "MAX_REPORT_LINES", 500)
    view = _many_starts_pe(5000, same_begin=True)
    function = view.get_function_at(B + FH4_KAT_CXX)
    lines = adapter.describe_function(view, function)[1]
    decoded = sum(line.startswith("RUNTIME_FUNCTION") for line in lines)
    assert 0 < decoded < 5000 and len(lines) < 500 + 100
    assert lines[-1] == f"... report truncated: {5000 - decoded} more structure(s) not decoded (limit)"
    asked: list[int] = []

    def soon() -> bool:
        asked.append(1)
        return len(asked) > 3

    partial = adapter.describe_function(view, function, progress=adapter.Progress(None, soon))[1]
    # polls: entry 0 (the every-2048 check, then its own), entry 1, entry 2 (cancelled), describe_function's check
    assert sum(line.startswith("RUNTIME_FUNCTION") for line in partial) == 2 and len(asked) == 5


def _macho_with_unwind_info(info: bytes) -> bn.FakeBinaryView:
    """A Mach-O view whose __unwind_info is ``info``; LSDAs (zero bytes) live at 0x3000 + 0x40 * k."""
    base = ef_views.MACHO_BASE
    memory = bytearray(0x10000 + len(info))
    memory[0x10000:] = info
    segments = [bn.FakeSegment(base, 0x2000, executable=True), bn.FakeSegment(base + 0x2000, len(memory) - 0x2000)]
    sections = [bn.FakeSection("__text", base + 0x1000, 0x1000), bn.FakeSection("__unwind_info", base + 0x10000, len(info)),
                bn.FakeSection("__gcc_except_tab", base + 0x3000, 0x2000)]  # fmt: skip
    view = bn.FakeBinaryView(bytes(memory), start=base, segments=segments, sections=sections, view_type="Mach-O",
                             arch=ef_views.X64, image_base=base)  # fmt: skip
    view.define_function(base + 0x1000, base + 0x1100, "_listed_many_times")
    return view


def test_metadata_of_a_function_listed_many_times_in_unwind_info(monkeypatch):
    from ef_hostile import shared_page_unwind_info

    view = _macho_with_unwind_info(shared_page_unwind_info(61, 4096, lsdas=40))
    function = view.get_function_at(ef_views.MACHO_BASE + 0x1000)
    decoded: list[int] = []
    parse_lsda = eh_frame.parse_lsda
    monkeypatch.setattr(eh_frame, "parse_lsda", lambda *args, **kwargs: (decoded.append(1), parse_lsda(*args, **kwargs))[1])
    lines = adapter.describe_function(view, function)[1]
    assert sum(line.startswith("__unwind_info entry") for line in lines) == 1  # not one per duplicate (250,000)
    assert len(decoded) == adapter.MAX_FUNCTION_LSDAS
    assert lines[-1] == f"... {40 - adapter.MAX_FUNCTION_LSDAS} more LSDA index rows for this function were not decoded (limit)"
    result = adapter.collect(view)
    assert result.stats["compact unwind entries"] == 1
    decoded.clear()
    asked: list[int] = []

    def mid_way() -> bool:  # describe_function, the unwind_info parse and its check poll first; then each LSDA
        asked.append(1)
        return len(asked) > 5

    partial = adapter.describe_function(view, function, progress=adapter.Progress(None, mid_way))[1]
    assert len(decoded) == 2 and len(asked) == 7  # the third LSDA's poll cancels, then describe_function checks once
    assert partial[0] == "" and partial[1].startswith("__unwind_info entry")
    assert adapter.collect(view, progress=adapter.Progress(None, lambda: True)).cancelled


def test_catch_blocks_belong_to_their_own_landing_pad(monkeypatch):
    view = ef_views.elf_x64()
    first, second = ef_views.FUNC + 0x30, ef_views.FUNC + 0x50
    located = {first: {1: first + 8}, second: {1: second + 8}}
    monkeypatch.setattr(adapter._CatchLocator, "locate", lambda self, filters, pad: dict(located.get(pad, {})))
    sites = [eh_frame.CallSite(0x10, 0x8, 0x30, 1, ef_views.FUNC + 0x10, first),
             eh_frame.CallSite(0x20, 0x8, 0x50, 1, ef_views.FUNC + 0x20, second)]  # fmt: skip
    lsda = eh_frame.LSDA(0, 0, 0xFF, 0x9B, 0x01, sites, [eh_frame.ActionRecord(0, 1, 0)], [ef_views.SLOT_INT])
    result = adapter.Recovery()
    locator = adapter._CatchLocator(view, True)
    adapter._lsda_regions(view, lsda, ef_views.FUNC, adapter.Options(), result, lambda value, indirect: "int", locator,
                          "dwarf-lsda", None)  # fmt: skip
    assert result.stats["catch blocks located"] == 2
    assert [(h.addr, h.landing_pad) for r in result.regions for h in r.handlers] == [(first + 8, first), (second + 8, second)]
    lines = adapter._comment_lines(result.regions)
    assert lines[first + 8] == ["catch (int) for 0x401140-0x401148"] and lines[second + 8] == ["catch (int) for 0x401150-0x401158"]
    plan = adapter._code_ref_plan(view, result.regions)
    assert [(source, target) for _, source, target in plan] == [(ef_views.FUNC + 0x10, first + 8), (ef_views.FUNC + 0x20, second + 8)]
    located[first] = {1: first}  # the first pad is its own catch block: it keeps it
    result = adapter.Recovery()
    adapter._lsda_regions(view, lsda, ef_views.FUNC, adapter.Options(), result, lambda value, indirect: "int", locator,
                          "dwarf-lsda", None)  # fmt: skip
    assert [(h.addr, h.landing_pad) for r in result.regions for h in r.handlers] == [(first, None), (second + 8, second)]


def test_comment_lines_of_regions_sharing_one_handler_are_linear(monkeypatch):
    """Many regions sharing one landing pad: deduplicating their comment lines must not compare every pair."""
    compares = [0]

    class Counted(str):
        __hash__ = str.__hash__

        def __eq__(self, other: object) -> bool:
            compares[0] += 1
            return str.__eq__(self, other)

    real = adapter._one_line
    monkeypatch.setattr(adapter, "_one_line", lambda text: Counted(real(text)))
    count = 2000
    pad = 0x500000
    regions = [TryRegion(0x401000 + 4 * i, 0x401004 + 4 * i, [Handler(pad + 8, "catch", "int", landing_pad=pad)], "dwarf-lsda", 0x401000)
               for i in range(count)]  # fmt: skip
    regions.append(regions[0])  # a repeated region adds no line
    lines = adapter._comment_lines(regions)
    assert compares[0] < 10 * count  # the old list scan made about count * count / 2 comparisons
    assert len(lines[pad + 8]) == count and len(lines[pad]) == count
    assert lines[pad + 8][0] == "catch (int) for 0x401000-0x401004" and lines[pad][-1] == f"landing pad for {0x401000 + 4 * (count - 1):#x}-{0x401004 + 4 * (count - 1):#x}"
    assert adapter._comment_addresses(regions) == set(lines)
    seh = [TryRegion(0x1000, 0x1010, [Handler(0x2000, "except", filter_addr=0x3000)], "x64-seh", 0x1000)]
    assert adapter._comment_addresses(seh) == set(adapter._comment_lines(seh)) == {0x1000, 0x2000, 0x3000}


def _many_pad_lsda(count: int) -> eh_frame.LSDA:
    sites = [eh_frame.CallSite(4 * i, 4, 0x1000 + 0x10 * i, 1, ef_views.FUNC + 4 * i, ef_views.FUNC + 0x1000 + 0x10 * i)
             for i in range(count)]  # fmt: skip
    return eh_frame.LSDA(0, 0, 0xFF, 0x9B, 0x01, sites, [eh_frame.ActionRecord(0, 1, 0)], [ef_views.SLOT_INT])


def test_catch_block_search_polls_cancel_and_caps_pads_inside_one_lsda(monkeypatch):
    """One LSDA with many distinct landing pads: Cancel is polled between pads and the pads searched are capped."""
    view = ef_views.elf_x64()
    searched: list[int] = []
    monkeypatch.setattr(adapter._CatchLocator, "locate", lambda self, filters, pad: searched.append(pad) or {})
    asked: list[int] = []

    def cancel_later() -> bool:
        asked.append(1)
        return len(asked) > 2

    result = adapter.Recovery()
    locator = adapter._CatchLocator(view, True, adapter.Progress(None, cancel_later))
    adapter._lsda_regions(view, _many_pad_lsda(1000), ef_views.FUNC, adapter.Options(), result, lambda value, indirect: "int",
                          locator, "dwarf-lsda", None)  # fmt: skip
    assert result.cancelled and len(searched) == 128 and result.regions == []
    monkeypatch.setattr(adapter, "MAX_LOCATED_PADS", 5)
    searched.clear()
    result = adapter.Recovery()
    adapter._lsda_regions(view, _many_pad_lsda(20), ef_views.FUNC, adapter.Options(), result, lambda value, indirect: "int",
                          adapter._CatchLocator(view, True), "dwarf-lsda", None)  # fmt: skip
    assert len(searched) == 5 and len(result.regions) == 20 and not result.cancelled
    assert "Only the first 5 landing pads of an LSDA searched for catch blocks of 20 were examined (limit)." in result.notes


def test_push_call_counts_stay_bounded(monkeypatch):
    """Code made of `push imm32; call rel32` pairs with distinct targets cannot grow the counter with its size."""
    start = 0x401000
    helper = 0x480000
    code = bytearray()
    for _ in range(30):  # a prolog helper called by 30 functions
        code += b"\x68" + bytes(4) + b"\xe8" + struct.pack("<i", helper - (start + len(code) + 10))
    code += (b"\x68" + bytes(4) + b"\xe8" + bytes(4)) * 200  # 200 targets called once each
    naive = adapter._push_call_counts([(start, bytes(code))])
    assert naive is not None and len(naive) == 201 and naive[helper] == 30
    monkeypatch.setattr(adapter, "MAX_PROLOG_CALLEES", 16)
    bounded = adapter._push_call_counts([(start, bytes(code))])
    assert bounded is not None and len(bounded) <= 17 and bounded[helper] == 30
    assert adapter._push_call_counts([(start, bytes(code))], lambda: True) is None


def test_collected_name_text_is_bounded(monkeypatch):
    """A few long names repeated by many handlers: the characters collected are capped, not only the entries."""
    assert adapter.MAX_COLLECTED_TEXT == 64 * 1024 * 1024
    name = "T" * 4000
    region = TryRegion(0x1000, 0x1010, [Handler(0x2000 + h, "catch", name, spec_types=("ab",)) for h in range(8)], "dwarf-lsda",
                       0x1000, personality="__gxx_personality_v0")  # fmt: skip
    assert adapter._text_weight(region) == 8 * 4002 + len("__gxx_personality_v0")
    monkeypatch.setattr(adapter, "MAX_COLLECTED_TEXT", 3 * adapter._text_weight(region))
    result = adapter.Recovery()
    result.add([region] * 5)
    assert len(result.regions) == 3 and result.full and result.stats["regions dropped"] == 2
    assert result.text == 3 * adapter._text_weight(region) and result.handlers == 3 * 16
    assert result.notes == [f"Only the first {3 * adapter._text_weight(region)} characters of type and personality names "
                            "were collected; the rest were dropped."]  # fmt: skip
    plain = adapter.Recovery()
    plain.add([TryRegion(0x1000, 0x1010, [Handler(0x2000, "finally")], "x64-seh", 0x1000)] * 5)
    assert len(plain.regions) == 5 and plain.text == 0 and not plain.full
