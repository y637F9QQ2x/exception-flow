"""Known-answer vectors taken from real MSVC output.

Source program (compiled with MSVC 14.51.36231, ``cl /O1 /EHsc /GS``):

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
copied byte for byte from the linked executable.  The expected decodings in
the tests come from the compiler's ``/FAs`` listings (which print the tables
symbolically) and from ``dumpbin /unwindinfo``.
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

# --- x64 unwind codes from the MSVC CRT linked into the FH4 image -------------
# (unwind RVA, hex, dumpbin /unwindinfo listing)
CRT_UNWIND = [
    (0x235B0, "02040300010602060442", [
        "version 2, flags NHANDLER, prolog 0x4, 3 code slot(s)",
        "0x01: EPILOG flags=0x0 size=0x1",
        "0x02: EPILOG offset from end=0x2",
        "0x04: ALLOC_SMALL size=0x28",
    ]),
    (0x228C8, "020204000316000602600170", [
        "version 2, flags NHANDLER, prolog 0x2, 4 code slot(s)",
        "0x03: EPILOG flags=0x1 size=0x3",
        "0x00: EPILOG offset from end=0x0",
        "0x02: PUSH_NONVOL rsi",
        "0x01: PUSH_NONVOL rdi",
    ]),
    (0x22138, "01090400091205e003700260", [
        "version 1, flags NHANDLER, prolog 0x9, 4 code slot(s)",
        "0x09: ALLOC_SMALL size=0x10",
        "0x05: PUSH_NONVOL r14",
        "0x03: PUSH_NONVOL rdi",
        "0x02: PUSH_NONVOL rsi",
    ]),
    (0x22144, "219f04009f54080005340700601b00006b1b000038210200", [
        "version 1, flags CHAININFO, prolog 0x9f, 4 code slot(s)",
        "0x9f: SAVE_NONVOL rbp offset=0x40",
        "0x05: SAVE_NONVOL rbx offset=0x38",
        "chained to 0x1b60-0x1b6b (unwind info 0x22138)",
    ]),
    (0x235CC, "19270b551953140113000df00be009d007c005700460033002500000d0720100", [
        "version 1, flags EHANDLER|UHANDLER, prolog 0x27, 11 code slot(s)",
        "frame register rbp, offset 0x50",
        "0x19: SET_FPREG",
        "0x14: ALLOC_LARGE size=0x98",
        "0x0d: PUSH_NONVOL r15",
        "0x0b: PUSH_NONVOL r14",
        "0x09: PUSH_NONVOL r13",
        "0x07: PUSH_NONVOL r12",
        "0x05: PUSH_NONVOL rdi",
        "0x04: PUSH_NONVOL rsi",
        "0x03: PUSH_NONVOL rbx",
        "0x02: PUSH_NONVOL rbp",
        "handler RVA 0x172d0, data at 0x235ec",
    ]),
    (0x2334C, "19350d0024687e00203408012001fe0012f010e00ed00cc00a70096008500000d0720100", [
        "version 1, flags EHANDLER|UHANDLER, prolog 0x35, 13 code slot(s)",
        "0x24: SAVE_XMM128 xmm6 offset=0x7e0",
        "0x20: SAVE_NONVOL rbx offset=0x840",
        "0x20: ALLOC_LARGE size=0x7f0",
        "0x12: PUSH_NONVOL r15",
        "0x10: PUSH_NONVOL r14",
        "0x0e: PUSH_NONVOL r13",
        "0x0c: PUSH_NONVOL r12",
        "0x0a: PUSH_NONVOL rdi",
        "0x09: PUSH_NONVOL rsi",
        "0x08: PUSH_NONVOL rbp",
        "handler RVA 0x172d0, data at 0x23370",
    ]),
    (0x23560, "010a03000a68020004a2", [
        "version 1, flags NHANDLER, prolog 0xa, 3 code slot(s)",
        "0x0a: SAVE_XMM128 xmm6 offset=0x20",
        "0x04: ALLOC_SMALL size=0x58",
    ]),
]  # fmt: skip


def sparse_image(chunks: list[tuple[int, str]], size: int | None = None) -> bytearray:
    """An RVA-mapped buffer holding ``chunks`` (zeros elsewhere)."""
    end = max(rva + len(bytes.fromhex(blob)) for rva, blob in chunks)
    image = bytearray(max(end, size or 0))
    for rva, blob in chunks:
        raw = bytes.fromhex(blob)
        image[rva : rva + len(raw)] = raw
    return image
