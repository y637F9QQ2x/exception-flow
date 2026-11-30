"""Fake Binary Ninja views: PE images rebuilt from the MSVC vectors and a synthetic ELF."""

from __future__ import annotations

import struct

import binaryninja as bn

from ef_vectors import (
    FH3_C_SPECIFIC_HANDLER,
    FH3_CHUNKS,
    FH3_CXX_FRAME_HANDLER3,
    FH3_KAT_CXX,
    FH3_KAT_CXX_END,
    FH3_KAT_SEH,
    FH3_SECTIONS,
    FH4_C_SPECIFIC_HANDLER,
    FH4_CHUNKS,
    FH4_CXX_FRAME_HANDLER4,
    FH4_KAT_CXX,
    FH4_KAT_CXX_END,
    FH4_KAT_SEH,
    FH4_KAT_SEH_END,
    FH4_SECTIONS,
    IMAGE_BASE_X64,
    IMAGE_BASE_X86,
    X86_CHUNKS,
    X86_CXX_FRAME_HANDLER3,
    X86_EXCEPT_HANDLER4,
    X86_KAT_CXX,
    X86_KAT_SEH,
    X86_KAT_SEH_END,
    X86_SECTIONS,
    X86_SEH_PROLOG4,
    sparse_image,
)
from exception_flow.core import eh_frame, elf

X64 = bn.FakeArchitecture("x86_64", 8)
X86 = bn.FakeArchitecture("x86", 4)


def _pe(chunks: list[tuple[int, str]], sections: list[tuple[str, int, int]], base: int, arch: bn.FakeArchitecture) -> bn.FakeBinaryView:
    segments = [bn.FakeSegment(base, 0x1000)]
    fake_sections = []
    for name, rva, length in sections:
        segments.append(
            bn.FakeSegment(base + rva, (length + 0xFFF) & ~0xFFF, executable=name == ".text", writable=name == ".data")
        )
        fake_sections.append(bn.FakeSection(name, base + rva, length))
    return bn.FakeBinaryView(
        bytes(sparse_image(chunks)), start=base, segments=segments, sections=fake_sections, view_type="PE",
        arch=arch, image_base=base,
    )  # fmt: skip


def _function_symbol(view: bn.FakeBinaryView, addr: int, name: str) -> None:
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, addr, name))


def pe_x64_fh4(*, symbols: bool = True) -> bn.FakeBinaryView:
    view = _pe(FH4_CHUNKS, FH4_SECTIONS, IMAGE_BASE_X64, X64)
    if symbols:
        _function_symbol(view, IMAGE_BASE_X64 + FH4_C_SPECIFIC_HANDLER, "__C_specific_handler")
        _function_symbol(view, IMAGE_BASE_X64 + FH4_CXX_FRAME_HANDLER4, "__CxxFrameHandler4")
    view.define_function(IMAGE_BASE_X64 + FH4_KAT_CXX, IMAGE_BASE_X64 + FH4_KAT_CXX_END, "kat_cxx")
    view.define_function(IMAGE_BASE_X64 + FH4_KAT_SEH, IMAGE_BASE_X64 + FH4_KAT_SEH_END, "kat_seh")
    return view


def pe_x64_fh3(*, symbols: bool = True) -> bn.FakeBinaryView:
    view = _pe(FH3_CHUNKS, FH3_SECTIONS, IMAGE_BASE_X64, X64)
    if symbols:
        _function_symbol(view, IMAGE_BASE_X64 + FH3_C_SPECIFIC_HANDLER, "__C_specific_handler")
        _function_symbol(view, IMAGE_BASE_X64 + FH3_CXX_FRAME_HANDLER3, "__CxxFrameHandler3")
    view.define_function(IMAGE_BASE_X64 + FH3_KAT_CXX, IMAGE_BASE_X64 + FH3_KAT_CXX_END, "kat_cxx")
    view.define_function(IMAGE_BASE_X64 + FH3_KAT_SEH, IMAGE_BASE_X64 + FH3_KAT_SEH + 0x47, "kat_seh")
    return view


def pe_x86() -> bn.FakeBinaryView:
    view = _pe(X86_CHUNKS, X86_SECTIONS, IMAGE_BASE_X86, X86)
    _function_symbol(view, X86_SEH_PROLOG4, "__SEH_prolog4")
    _function_symbol(view, X86_CXX_FRAME_HANDLER3, "___CxxFrameHandler3")
    _function_symbol(view, X86_EXCEPT_HANDLER4, "__except_handler4")
    view.define_function(X86_KAT_CXX, X86_KAT_SEH, "kat_cxx")
    view.define_function(X86_KAT_SEH, X86_KAT_SEH_END, "kat_seh")
    return view


# ----------------------------------------------------------------------- ELF

ELF_BASE = 0x400000
TEXT = 0x401000
EH_FRAME = 0x402000
EXCEPT_TABLE = 0x402100
BAD_LSDA = 0x402180
DATA = 0x404000
FUNC = 0x401130
PLAIN_FUNC = 0x401200
BAD_FUNC = 0x401300
TYPEINFO_INT = 0x404100
SLOT_INT = 0x404200
SLOT_EXCEPTION = 0x404208
PERSONALITY_SLOT = 0x404300


def elf_lsda() -> eh_frame.LSDA:
    sites = [
        eh_frame.CallSite(0x04, 0x05, 0, 0),
        eh_frame.CallSite(0x10, 0x0A, 0x30, 1),  # catch(int), catch(std::exception&), catch(...)
        eh_frame.CallSite(0x20, 0x05, 0x50, 0),  # cleanup only
        eh_frame.CallSite(0x28, 0x04, 0x58, 7),  # throw(int) exception specification
    ]
    actions = [
        eh_frame.ActionRecord(0, 1, 1),
        eh_frame.ActionRecord(2, 3, 1),
        eh_frame.ActionRecord(4, 2, 0),
        eh_frame.ActionRecord(6, -1, 0),
    ]
    return eh_frame.LSDA(0, 0, 0xFF, 0x9B, 0x01, sites, actions, [SLOT_INT, 0, SLOT_EXCEPTION], [(-1, [1])])


def elf_x64(*, section_names: tuple[str, str] = (".eh_frame", ".gcc_except_table"), view_type: str = "ELF") -> bn.FakeBinaryView:
    memory = bytearray(0x5000)
    ctx = eh_frame.EncodingContext(data_addr=EXCEPT_TABLE, func_base=FUNC)
    lsda = eh_frame.build_lsda(elf_lsda(), ctx)
    memory[EXCEPT_TABLE - ELF_BASE : EXCEPT_TABLE - ELF_BASE + len(lsda)] = lsda
    memory[BAD_LSDA - ELF_BASE : BAD_LSDA - ELF_BASE + 4] = b"\xff\xff\xff\x00"  # call-site encoding omit
    cxx = eh_frame.CIE("zPLR", 1, -8, 16, fde_encoding=0x1B, lsda_encoding=0x1B, personality_encoding=0x9B,
                       personality=PERSONALITY_SLOT, initial_instructions=bytes.fromhex("0c070890010000"))  # fmt: skip
    plain = eh_frame.CIE("zR", 1, -8, 16, fde_encoding=0x1B, initial_instructions=bytes.fromhex("0c070890010000"))
    frame = eh_frame.build_eh_frame(
        [
            cxx,
            eh_frame.FDE(cxx, FUNC, 0x60, EXCEPT_TABLE),
            eh_frame.FDE(cxx, BAD_FUNC, 0x10, BAD_LSDA),
            plain,
            eh_frame.FDE(plain, PLAIN_FUNC, 0x20, None),
        ],
        EH_FRAME,
        terminator=True,
    )
    memory[EH_FRAME - ELF_BASE : EH_FRAME - ELF_BASE + len(frame)] = frame
    struct.pack_into("<Q", memory, SLOT_INT - ELF_BASE, TYPEINFO_INT)  # DW.ref._ZTIi -> _ZTIi
    segments = [
        bn.FakeSegment(ELF_BASE, 0x1000),
        bn.FakeSegment(TEXT, 0x1000, executable=True),
        bn.FakeSegment(EH_FRAME, 0x1000),
        bn.FakeSegment(DATA, 0x1000, writable=True),
    ]
    eh_name, table_name = section_names
    sections = [
        bn.FakeSection(".text", TEXT, 0x1000, bn.SectionSemantics.ReadOnlyCodeSectionSemantics),
        bn.FakeSection(eh_name, EH_FRAME, len(frame)),
        bn.FakeSection(table_name, EXCEPT_TABLE, 0x100),
        bn.FakeSection(".got", DATA + 0x800, 0x100),
    ]
    view = bn.FakeBinaryView(bytes(memory), start=ELF_BASE, segments=segments, sections=sections, view_type=view_type, arch=X64)
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, TYPEINFO_INT, "_ZTIi", "typeinfo for int"))
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, SLOT_INT, "DW.ref._ZTIi"))
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, SLOT_EXCEPTION, "DW.ref._ZTISt9exception"))
    view.define_function(FUNC, FUNC + 0x60, "cxx_function")
    return view


# ------------------------------------------------------------- ARM64 PE

ARM64 = bn.FakeArchitecture("aarch64", 8)
ARMV7 = bn.FakeArchitecture("armv7", 4)
ARM64_BASE = 0x140000000
ARM64_SCOPE_FUNC = 0x1000  # f_seh: 0x1000-0x1080
ARM64_CXX_FUNC = 0x1200  # f_cxx: 0x1200-0x1300
ARM64_C_SPECIFIC_HANDLER = 0x1F00  # an import thunk: adrp/ldr/br through the IAT
ARM64_CXX_FRAME_HANDLER4 = 0x1F80
ARM64_XDATA = 0x3000
ARM64_XDATA_VA = ARM64_BASE + ARM64_XDATA
ARM64_IAT_SLOT = 0x6000


def _arm64_thunk(address: int, slot: int) -> bytes:
    page = ((slot & ~0xFFF) - (address & ~0xFFF)) >> 12
    adrp = 0x90000010 | (page & 3) << 29 | ((page >> 2) & 0x7FFFF) << 5
    ldr = 0xF9400000 | ((slot & 0xFFF) // 8) << 10 | 16 << 5 | 16
    return struct.pack("<III", adrp, ldr, 0xD61F0000 | 16 << 5)


def pe_arm64(*, symbols: bool = True) -> bn.FakeBinaryView:
    from exception_flow.core import arm64_unwind, cxx_eh, pe, unwind_x64

    image = bytearray(0x7000)
    headers = pe.build_pe_headers(pe.IMAGE_FILE_MACHINE_ARM64, pe32_plus=True, image_base=ARM64_BASE,
                                  directories={3: (0x5000, 0x30)}, size_of_image=0x7000)  # fmt: skip
    image[: len(headers)] = headers
    scope = unwind_x64.build_c_scope_table([
        unwind_x64.CScopeRecord(0x1010, 0x1020, 0x1100, 0x1030),  # __except (filter funclet 0x1100) -> 0x1030
        unwind_x64.CScopeRecord(0x1040, 0x1050, 0x1180, 0),  # __finally funclet 0x1180
    ])  # fmt: skip
    xdata = arm64_unwind.build_arm64_xdata(0x80, bytes.fromhex("e1e3e3e4"), handler_rva=ARM64_C_SPECIFIC_HANDLER,
                                           handler_data=scope)  # fmt: skip
    image[ARM64_XDATA : ARM64_XDATA + len(xdata)] = xdata
    info = cxx_eh.FuncInfo(
        4, 0, 2,
        [cxx_eh.UnwindMapEntry(-1, 0x1500, cxx_eh.UW4_RVA), cxx_eh.UnwindMapEntry(0, 0, cxx_eh.UW4_NO_UW)],
        [cxx_eh.TryBlockMap(1, 1, 1, [cxx_eh.HandlerType(0, None, 0, 0x1400, header=0)], 0x3280)],
        [cxx_eh.IPStateEntry(0x1210, 0), cxx_eh.IPStateEntry(0x1220, 1), cxx_eh.IPStateEntry(0x1230, 0),
         cxx_eh.IPStateEntry(0x1240, -1)],
        offset=0x3200, unwind_map_addr=0x3220, try_block_map_addr=0x3240, ip_to_state_addr=0x3260,
        header=cxx_eh.FI4_UNWIND_MAP | cxx_eh.FI4_TRY_BLOCK_MAP, function_start=ARM64_CXX_FUNC,
    )  # fmt: skip
    built = cxx_eh.build_funcinfo4(info)
    image[0x3200 : len(built)] = built[0x3200:]
    xdata2 = arm64_unwind.build_arm64_xdata(0x100, bytes.fromhex("e1e3e3e4"), handler_rva=ARM64_CXX_FRAME_HANDLER4,
                                            handler_data=struct.pack("<I", 0x3200))  # fmt: skip
    image[0x3100 : 0x3100 + len(xdata2)] = xdata2

    def packed(length: int) -> int:
        return (length // 4) << 2 | 1

    pdata = struct.pack("<II", ARM64_SCOPE_FUNC, ARM64_XDATA) + struct.pack("<II", 0x1100, packed(0x20))
    pdata += struct.pack("<II", 0x1180, packed(0x20)) + struct.pack("<II", ARM64_CXX_FUNC, 0x3100)
    pdata += struct.pack("<II", 0x1400, packed(0x40)) + struct.pack("<II", 0x1500, packed(0x10))
    image[0x5000 : 0x5000 + len(pdata)] = pdata
    thunk = _arm64_thunk(ARM64_BASE + ARM64_C_SPECIFIC_HANDLER, ARM64_BASE + ARM64_IAT_SLOT)
    image[ARM64_C_SPECIFIC_HANDLER : ARM64_C_SPECIFIC_HANDLER + 12] = thunk
    segments = [bn.FakeSegment(ARM64_BASE, 0x1000), bn.FakeSegment(ARM64_BASE + 0x1000, 0x2000, executable=True),
                bn.FakeSegment(ARM64_BASE + 0x3000, 0x4000)]  # fmt: skip
    sections = [bn.FakeSection(".text", ARM64_BASE + 0x1000, 0x2000), bn.FakeSection(".rdata", ARM64_BASE + 0x3000, 0x2000),
                bn.FakeSection(".pdata", ARM64_BASE + 0x5000, 0x30)]  # fmt: skip
    view = bn.FakeBinaryView(bytes(image), start=ARM64_BASE, segments=segments, sections=sections, view_type="PE",
                             arch=ARM64, image_base=ARM64_BASE)  # fmt: skip
    if symbols:
        slot = ARM64_BASE + ARM64_IAT_SLOT
        view.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, slot, "__imp___C_specific_handler"))
        _function_symbol(view, ARM64_BASE + ARM64_CXX_FRAME_HANDLER4, "__CxxFrameHandler4")
    view.define_function(ARM64_BASE + ARM64_SCOPE_FUNC, ARM64_BASE + ARM64_SCOPE_FUNC + 0x80, "f_seh")
    view.define_function(ARM64_BASE + ARM64_CXX_FUNC, ARM64_BASE + ARM64_CXX_FUNC + 0x100, "f_cxx")
    return view


# ------------------------------------------------------------- ARM EHABI ELF

ARM_FUNC = 0x8000  # Thumb function 0x8000-0x8100
ARM_EXIDX = 0x9000
ARM_EXTAB = 0x9100
ARM_PERSONALITY = 0x8800
ARM_GOT_SLOT = 0xA100
ARM_TYPEINFO = 0xA200


def elf_arm() -> bn.FakeBinaryView:
    from exception_flow.core import arm_ehabi

    memory = bytearray(0x3000)
    base = 0x8000
    exidx = (arm_ehabi.build_exidx_entry(ARM_FUNC | 1, ARM_EXIDX, extab=ARM_EXTAB)
             + arm_ehabi.build_exidx_entry(0x8100, ARM_EXIDX + 8)
             + arm_ehabi.build_exidx_entry(0x8200, ARM_EXIDX + 16, extab=ARM_EXTAB + 0x80))  # fmt: skip
    memory[ARM_EXIDX - base : ARM_EXIDX - base + len(exidx)] = exidx
    head = struct.pack("<II", (ARM_PERSONALITY - ARM_EXTAB) & 0x7FFFFFFF, 0x00B0B0B0)  # personality, opcodes
    lsda_addr = ARM_EXTAB + len(head)
    lsda = eh_frame.LSDA(0, 0, 0xFF, 0x10, 0x01, [eh_frame.CallSite(0x4, 0x8, 0x20, 1)], [eh_frame.ActionRecord(0, 1, 0)],
                         [ARM_GOT_SLOT])  # fmt: skip
    raw_lsda = eh_frame.build_lsda(lsda, eh_frame.EncodingContext(address_size=4, data_addr=lsda_addr, func_base=ARM_FUNC))
    memory[ARM_EXTAB - base : ARM_EXTAB - base + len(head)] = head
    memory[lsda_addr - base : lsda_addr - base + len(raw_lsda)] = raw_lsda
    memory[ARM_EXTAB + 0x80 - base : ARM_EXTAB + 0x84 - base] = struct.pack("<I", 0x8101B0B0)  # compact model, pr1
    struct.pack_into("<I", memory, ARM_GOT_SLOT - base, ARM_TYPEINFO)
    segments = [bn.FakeSegment(0x8000, 0x1000, executable=True), bn.FakeSegment(0x9000, 0x2000, writable=True)]
    sections = [bn.FakeSection(".text", 0x8000, 0x1000), bn.FakeSection(".ARM.exidx", ARM_EXIDX, len(exidx)),
                bn.FakeSection(".ARM.extab", ARM_EXTAB, 0x100), bn.FakeSection(".got", 0xA000, 0x400)]  # fmt: skip
    view = bn.FakeBinaryView(bytes(memory), start=base, segments=segments, sections=sections, view_type="ELF", arch=ARMV7)
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, ARM_PERSONALITY, "__gxx_personality_v0"))
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, ARM_TYPEINFO, "_ZTIi"))
    view.define_function(ARM_FUNC, ARM_FUNC + 0x100, "thumb_cxx")
    return view


# ----------------------------------------------------- Mach-O compact unwind

MACHO_BASE = 0x100000000
MACHO_FUNC = MACHO_BASE + 0x1000
MACHO_LSDA = MACHO_BASE + 0x3000


def macho_compact() -> bn.FakeBinaryView:
    from exception_flow.core import compact_unwind

    memory = bytearray(0x6000)
    info = compact_unwind.build_unwind_info(
        [(0x1000, compact_unwind.UNWIND_HAS_LSDA | 0x10000000 | 0x01000000), (0x1100, 0x01000000)], end=0x1200,
        personalities=(0x4000,), lsdas=((0x1000, 0x3000),),
    )  # fmt: skip
    memory[0x2000 : 0x2000 + len(info)] = info
    lsda = eh_frame.LSDA(0, 0, 0xFF, 0x9B, 0x01, [eh_frame.CallSite(0x10, 0x8, 0x40, 1)], [eh_frame.ActionRecord(0, 1, 0)],
                         [MACHO_BASE + 0x4008])  # fmt: skip
    raw = eh_frame.build_lsda(lsda, eh_frame.EncodingContext(data_addr=MACHO_LSDA, func_base=MACHO_FUNC))
    memory[0x3000 : 0x3000 + len(raw)] = raw
    struct.pack_into("<QQ", memory, 0x4000, MACHO_BASE + 0x5000, MACHO_BASE + 0x5100)  # personality and typeinfo slots
    segments = [bn.FakeSegment(MACHO_BASE, 0x2000, executable=True), bn.FakeSegment(MACHO_BASE + 0x2000, 0x4000)]
    sections = [bn.FakeSection("__text", MACHO_BASE + 0x1000, 0x1000),
                bn.FakeSection("__unwind_info", MACHO_BASE + 0x2000, len(info)),
                bn.FakeSection("__gcc_except_tab", MACHO_LSDA, 0x100), bn.FakeSection("__got", MACHO_BASE + 0x4000, 0x100)]  # fmt: skip
    view = bn.FakeBinaryView(bytes(memory), start=MACHO_BASE, segments=segments, sections=sections, view_type="Mach-O",
                             arch=X64, image_base=MACHO_BASE)  # fmt: skip
    view.define_user_symbol(bn.Symbol(bn.SymbolType.ImportedFunctionSymbol, MACHO_BASE + 0x5000, "___gxx_personality_v0"))
    view.define_user_symbol(bn.Symbol(bn.SymbolType.ImportedDataSymbol, MACHO_BASE + 0x5100, "__ZTISt9exception"))
    view.define_function(MACHO_FUNC, MACHO_FUNC + 0x100, "_compact_cxx")
    return view


# ---------------------------------------------------- ELF without sections

EH_FRAME_HDR = 0x402400


def elf_without_sections(*, corrupt: bool = False, keep_eh_frame: bool = False) -> bn.FakeBinaryView:
    view = elf_x64()
    parsed = eh_frame.parse_eh_frame_section(view.read(EH_FRAME, 0x100), EH_FRAME)
    table = sorted((fde.initial_loc, EH_FRAME + fde.offset) for fde in parsed.fdes)
    hdr = eh_frame.build_eh_frame_hdr(EH_FRAME, table, eh_frame.EncodingContext(data_addr=EH_FRAME_HDR))
    view.write(EH_FRAME_HDR, hdr)
    if corrupt:  # the record after the first FDE claims to run past the section: the linear scan stops there
        second = sorted(fde.offset for fde in parsed.fdes)[1]
        view.write(EH_FRAME + second, struct.pack("<I", 0xFFFFFF00))
    header = elf.build_elf_header([
        elf.ProgramHeader(elf.PT_LOAD, 0, ELF_BASE, 0x5000, 0x5000, 5),
        elf.ProgramHeader(elf.PT_GNU_EH_FRAME, EH_FRAME_HDR - ELF_BASE, EH_FRAME_HDR, len(hdr), len(hdr), 4),
    ])  # fmt: skip
    view.parent_view = bn.FakeBinaryView(header + bytes(0x100))
    view._sections = {name: section for name, section in view._sections.items() if keep_eh_frame and name == ".eh_frame"}
    return view


# ------------------------------------------------------------- MinGW x64 PE

MINGW_BASE = 0x140000000
MINGW_FUNC = 0x1000
MINGW_PERSONALITY = 0x1F00


def pe_mingw() -> bn.FakeBinaryView:
    from exception_flow.core import unwind_x64

    image = bytearray(0x6000)
    sites = [eh_frame.CallSite(0x10, 0x8, 0x40, 1), eh_frame.CallSite(0x20, 0x8, 0x50, 0)]
    lsda = eh_frame.LSDA(0x3008, 0, 0xFF, 0x9B, 0x01, sites, [eh_frame.ActionRecord(0, 1, 0)], [MINGW_BASE + 0x5000])
    raw = eh_frame.build_lsda(lsda, eh_frame.EncodingContext(data_addr=MINGW_BASE, func_base=MINGW_BASE + MINGW_FUNC))
    flags = unwind_x64.UNW_FLAG_EHANDLER | unwind_x64.UNW_FLAG_UHANDLER
    unwind = unwind_x64.build_unwind_info(unwind_x64.UnwindInfo(1, flags, 0, 0, [], handler_rva=MINGW_PERSONALITY))
    image[0x3000 : 0x3000 + len(unwind)] = unwind
    image[0x3008 : len(raw)] = raw[0x3008:]
    image[0x4000:0x400C] = unwind_x64.build_pdata([unwind_x64.RuntimeFunction(MINGW_FUNC, MINGW_FUNC + 0x80, 0x3000)])
    struct.pack_into("<Q", image, 0x5000, MINGW_BASE + 0x5100)  # .refptr._ZTIi -> _ZTIi
    segments = [bn.FakeSegment(MINGW_BASE, 0x1000), bn.FakeSegment(MINGW_BASE + 0x1000, 0x2000, executable=True),
                bn.FakeSegment(MINGW_BASE + 0x3000, 0x3000)]  # fmt: skip
    sections = [bn.FakeSection(".text", MINGW_BASE + 0x1000, 0x2000), bn.FakeSection(".xdata", MINGW_BASE + 0x3000, 0x100),
                bn.FakeSection(".pdata", MINGW_BASE + 0x4000, 0xC), bn.FakeSection(".rdata", MINGW_BASE + 0x5000, 0x200)]  # fmt: skip
    view = bn.FakeBinaryView(bytes(image), start=MINGW_BASE, segments=segments, sections=sections, view_type="PE", arch=X64,
                             image_base=MINGW_BASE)  # fmt: skip
    _function_symbol(view, MINGW_BASE + MINGW_PERSONALITY, "__gxx_personality_seh0")
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, MINGW_BASE + 0x5100, "_ZTIi"))
    view.define_function(MINGW_BASE + MINGW_FUNC, MINGW_BASE + MINGW_FUNC + 0x80, "mingw_cxx")
    return view
