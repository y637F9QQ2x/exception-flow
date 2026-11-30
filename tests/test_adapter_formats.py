"""bn_adapter on the 1.1 formats and analyses: ARM64 PE, MinGW SEH, Mach-O compact unwind, ARM EHABI,
ELF without sections, x86 state ranges, landing-pad catch blocks, PE data directories, SafeSEH, naming
and the annotation life cycle."""

from __future__ import annotations

import json
import struct

import binaryninja as bn
import pytest

import ef_views
from ef_vectors import FH4_C_SPECIFIC_HANDLER, FH4_CXX_FRAME_HANDLER4, FH4_KAT_CXX, FH4_KAT_SEH, IMAGE_BASE_X64, X86_KAT_CXX, X86_KAT_SEH
from exception_flow import bn_adapter as adapter
from exception_flow.core import pe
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
    assert ("1 SEH registration(s) push something that is neither an EH3 nor an EH4 scope table (at 0x401300); "
            "they were skipped.") in result.notes  # fmt: skip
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
    gs_code = bytes.fromhex("4883ec284d8b4138488bca498bd1e80d000000b8010000004883c428c3")
    view.write(B + FH4_C_SPECIFIC_HANDLER, gs_code)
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
    legacy = ef_views.pe_x64_fh4()  # stored by version 1.0: no applied record, only the regions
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
