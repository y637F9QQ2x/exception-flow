"""Known-answer vectors: the compiled exception tables of a small test program written for this suite.

The program below was written for these tests and compiled with MSVC
14.51.36231 (``cl /O1 /EHsc /GS``).  Only data generated for its own two
functions is kept: their ``.pdata`` entries, unwind info, scope tables, C++
exception tables, the two ``TypeDescriptor`` records they reference, and the
first instructions of each function plus the compiler-generated
``__ehhandler$`` stub of ``kat_cxx``.  No bytes of the C runtime, the C++
standard library or any other library code are included (only their
addresses, which the tables point to).  See ``tests/PROVENANCE.md``.

Source program:

    extern "C" int kat_filter(unsigned code);          // returns EXCEPTION_EXECUTE_HANDLER for AVs
    extern "C" int kat_seh(volatile int* p) {
        int r = 0;
        __try { __try { r = *p; } __finally { r += 1; } }
        __except (kat_filter(GetExceptionCode())) { r = -1; }
        __try { r += *p; } __except (EXCEPTION_EXECUTE_HANDLER) { r = -2; }
        return r;
    }
    extern "C" int kat_cxx(int x) {
        Guard g(x);                                     // Guard has a destructor
        try {
            Guard h(x + 1);
            if (x > 5) throw std::runtime_error("big");
            if (x > 3) throw x;
            printf("%d\\n", h.v);
        } catch (const std::runtime_error& e) { printf("%s\\n", e.what()); return 1; }
          catch (int v) { return v; }
          catch (...) { return 3; }
        return 0;
    }

Three images were built: x64 with the default ``__CxxFrameHandler4``
(``FH4``), x64 with ``/d2FH4-`` (``__CxxFrameHandler3``, ``FH3``) and x86
(``_except_handler4`` + ``__CxxFrameHandler3``).  Each entry is ``(rva, hex)``
as the bytes appear in the linked test program.  The expected decodings in
the tests come from the compiler's ``/FAs`` listings of this program (which
print the tables symbolically) and from ``dumpbin /unwindinfo``.
"""

from __future__ import annotations

IMAGE_BASE_X64 = 0x140000000
IMAGE_BASE_X86 = 0x400000

# --- x64, __CxxFrameHandler4 --------------------------------------------------
FH4_KAT_SEH = 0x122C
FH4_KAT_SEH_END = 0x1273
FH4_KAT_CXX = 0x1150
FH4_KAT_CXX_END = 0x121F
FH4_C_SPECIFIC_HANDLER = 0x1FB0
FH4_CXX_FRAME_HANDLER4 = 0x2F90
FH4_PDATA = 0x26000
FH4_CHUNKS = [
    (0x22018, "1909010009620000b01f0000030000003d12000043120000fe840100000000003d1200004b120000"
              "118501004b12000059120000631200000100000063120000"),  # UNWIND_INFO + scope table of kat_seh
    (0x22060, "190f04000f340f000f920b70902f000074200200"),  # UNWIND_INFO of kat_cxx
    (0x22074, "388120020090200200b7200200"),  # FuncInfo4
    (0x22081, "080ab8100000d0300ab8100000e068"),  # UWMap4
    (0x22090, "0202040698200200"),  # TryBlockMap4
    (0x22098, "061712c84a020050c6840100ee16f04a020048a8840100be1180a8840100b0"),  # HandlerMap4
    (0x220B7, "04cd02063600"),  # IPtoStateMap4
    (0x24AC8, "789301400100000000000000000000002e3f415672756e74696d655f6572726f7240737464404000"),  # TypeDescriptor
    (0x24AF0, "789301400100000000000000000000002e4800"),  # TypeDescriptor (int)
    (0x26030, "501100001f12000060200200"),  # RUNTIME_FUNCTION kat_cxx
    (0x2603C, "2c1200007312000018200200"),  # RUNTIME_FUNCTION kat_seh
]  # fmt: skip

# --- x64, __CxxFrameHandler3 (/d2FH4-) ----------------------------------------
FH3_KAT_SEH = 0x1234
FH3_KAT_CXX = 0x1150
FH3_KAT_CXX_END = 0x1227
FH3_CATCH4 = 0x15D20  # kat_cxx$catch$4 (runtime_error), its RUNTIME_FUNCTION ends at 0x15D55
FH3_CHUNKS = [
    (0x17310, "2205931904000000d4ff010001000000f4ff01000300000048000200280000000000000001000000"),  # FuncInfo
    (0x1FF78, "1909010009620000c01f000003000000451200004b120000a35d0100000000004512000053120000"
              "b65d010053120000611200006b120000010000006b120000"),  # UNWIND_INFO + scope table of kat_seh
    (0x1FFC0, "1917040017340f000b9207705028000010730100"),  # UNWIND_INFO of kat_cxx
    (0x1FFD4, "ffffffff8b5d0100000000000000000001000000975d01000000000000000000"),  # UnwindMap
    (0x1FFF4, "0100000002000000030000000300000008000200"),  # TryBlockMap
    (0x20008, "09000000c82a020030000000205d01003800000000000000f02a020024000000555d010038000000"
              "400000000000000000000000705d010038000000"),  # HandlerType[3]
    (0x20048, "0b1200000200000026120000ffffffff345d010003000000"),  # IPtoStateMap
    (0x22AC8, "a07301400100000000000000000000002e3f415672756e74696d655f6572726f7240737464404000"),  # TypeDescriptor
    (0x22AF0, "a07301400100000000000000000000002e4800"),  # TypeDescriptor (int)
    (0x24030, "5011000027120000c0ff0100"),  # RUNTIME_FUNCTION kat_cxx
    (0x2403C, "341200007b12000078ff0100"),  # RUNTIME_FUNCTION kat_seh
]  # fmt: skip
FH3_C_SPECIFIC_HANDLER = 0x1FC0
FH3_CXX_FRAME_HANDLER3 = 0x2850

# Section layouts of the linked images (RVA, size).
FH4_SECTIONS = [(".text", 0x1000, 0x17BA0), (".rdata", 0x19000, 0xAFF8), (".data", 0x24000, 0x1648),
                (".pdata", 0x26000, 0x15CC)]  # fmt: skip
FH3_SECTIONS = [(".text", 0x1000, 0x15270), (".rdata", 0x17000, 0xAC80), (".data", 0x22000, 0x1648),
                (".pdata", 0x24000, 0x13C8)]  # fmt: skip
X86_SECTIONS = [(".text", 0x1000, 0x13BCF), (".rdata", 0x15000, 0x6DF0), (".data", 0x1C000, 0xFDC)]

# --- x86 ----------------------------------------------------------------------
X86_KAT_SEH = 0x4011FD
X86_KAT_SEH_END = 0x401270
X86_KAT_CXX = 0x401122
X86_SEH_PROLOG4 = 0x401380
X86_CXX_FRAME_HANDLER3 = 0x402570
X86_EXCEPT_HANDLER4 = 0x4025F0
X86_EH_STUB = 0x414AA5  # __ehhandler$_kat_cxx
X86_EH_STUB_MOV = 0x414AB8  # "mov eax, offset FuncInfo; jmp ___CxxFrameHandler3" in that stub
X86_CHUNKS = [
    (0x1122, "6a24b8a54a4100e812020000"),  # kat_cxx: push 24h; mov eax, offset __ehhandler$_kat_cxx; call __EH_prolog3_catch
    (0x11FD, "6a0c6898b04100e877010000"),  # kat_seh: push 0Ch; push offset table; call __SEH_prolog4
    # __ehhandler$_kat_cxx: npad 2; mov edx,[esp+8]; lea eax,[edx+0Ch]; mov ecx,[edx-34h]; xor ecx,eax;
    # call @__security_check_cookie@4; mov eax, offset __ehfuncinfo$_kat_cxx; jmp ___CxxFrameHandler3
    (0x14AA5, "90908b5424088d420c8b4acc33c8e818c8feffb800b14100e9aedafeff"),
    (0x1B098, "feffffff00000000d4ffffff00000000feffffff341240004212400000000000000000002a124000"
              "feffffff6112400065124000"),  # EH4 scope table of kat_seh
    (0x1B0CC, "0100000002000000030000000300000024b14100"),  # TryBlockMap
    (0x1B0E0, "ffffffff904a4100000000000000000001000000984a41000000000000000000"),  # UnwindMap
    (0x1B100, "2205931904000000e0b0410001000000ccb0410000000000000000000000000001000000"),  # FuncInfo
    (0x1B124, "090000000cc94100e0ffffff63114000000000002cc94100dcffffff83114000400000000000000000000000"
              "8e114000"),  # HandlerType[3]
    (0x1C90C, "b8514100000000002e3f415672756e74696d655f6572726f7240737464404000"),  # TypeDescriptor
    (0x1C92C, "b8514100000000002e4800"),  # TypeDescriptor (int)
]  # fmt: skip


def sparse_image(chunks: list[tuple[int, str]], size: int | None = None) -> bytearray:
    """An RVA-mapped buffer holding ``chunks`` (zeros elsewhere)."""
    end = max(rva + len(bytes.fromhex(blob)) for rva, blob in chunks)
    image = bytearray(max(end, size or 0))
    for rva, blob in chunks:
        raw = bytes.fromhex(blob)
        image[rva : rva + len(raw)] = raw
    return image
