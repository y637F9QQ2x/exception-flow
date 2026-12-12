"""Hand-encoded x64 test inputs written for this test suite.

Nothing here is taken from a compiler runtime or any other binary: every byte
was written for these tests from the public layouts (the Microsoft "x64
exception handling" documentation; for version 2 ``EPILOG`` codes, the LLVM
Project's description of them), and the expected listings were worked out by
hand from the same layouts.  The positions (RVAs) and handler addresses are
arbitrary.
"""

from __future__ import annotations

# --- UNWIND_INFO records -------------------------------------------------------
# (RVA, hex, expected UnwindInfo.describe() lines).  Header bytes: version | flags << 3,
# prolog size, count of code slots, frame register | scaled frame offset << 4.  Each code
# slot: prolog offset, operation | operation info << 4, then any operand slots.
UNWIND_VECTORS = [
    # version 2 epilogs (size 5, then one 0x12 bytes before the end) and a 0x48-byte allocation
    (0x5000, "02060300" "0506" "1206" "0682", [
        "version 2, flags NHANDLER, prolog 0x6, 3 code slot(s)",
        "0x05: EPILOG flags=0x0 size=0x5",
        "0x12: EPILOG offset from end=0x12",
        "0x06: ALLOC_SMALL size=0x48",
    ]),
    # version 2 epilog at the end of the function (flag 1, size 2) plus one more, then two pushes
    (0x5010, "02030400" "0216" "2a06" "03c0" "0130", [
        "version 2, flags NHANDLER, prolog 0x3, 4 code slot(s)",
        "0x02: EPILOG flags=0x1 size=0x2",
        "0x2a: EPILOG offset from end=0x2a",
        "0x03: PUSH_NONVOL r12",
        "0x01: PUSH_NONVOL rbx",
    ]),
    # the parent of the chained record below: three pushes and a 0x20-byte allocation
    (0x5020, "01080400" "0832" "04d0" "0250" "0130", [
        "version 1, flags NHANDLER, prolog 0x8, 4 code slot(s)",
        "0x08: ALLOC_SMALL size=0x20",
        "0x04: PUSH_NONVOL r13",
        "0x02: PUSH_NONVOL rbp",
        "0x01: PUSH_NONVOL rbx",
    ]),
    # chained unwind info: two register saves, then the parent RUNTIME_FUNCTION {0x2400, 0x2433, 0x5020}
    (0x5030, "210e0400" "0e640600" "05e40b00" "00240000" "33240000" "20500000", [
        "version 1, flags CHAININFO, prolog 0xe, 4 code slot(s)",
        "0x0e: SAVE_NONVOL rsi offset=0x30",
        "0x05: SAVE_NONVOL r14 offset=0x58",
        "chained to 0x2400-0x2433 (unwind info 0x5020)",
    ]),
    # frame pointer rbp at rsp+0x20, a 0x110-byte allocation (scaled form), six pushes, a handler
    (0x5050, "19140925" "1403" "0f012200" "08f0" "06c0" "0470" "0360" "0230" "0150" "0000" "403a0000", [
        "version 1, flags EHANDLER|UHANDLER, prolog 0x14, 9 code slot(s)",
        "frame register rbp, offset 0x20",
        "0x14: SET_FPREG",
        "0x0f: ALLOC_LARGE size=0x110",
        "0x08: PUSH_NONVOL r15",
        "0x06: PUSH_NONVOL r12",
        "0x04: PUSH_NONVOL rdi",
        "0x03: PUSH_NONVOL rsi",
        "0x02: PUSH_NONVOL rbx",
        "0x01: PUSH_NONVOL rbp",
        "handler RVA 0x3a40, data at 0x506c",
    ]),
    # an XMM save, a far register save, a 0x88010-byte allocation (unscaled form), three pushes, a handler
    (0x5080, "192a0b00" "2a780400" "223558800800" "181110800800" "04e0" "0260" "0170" "0000" "803b0000", [
        "version 1, flags EHANDLER|UHANDLER, prolog 0x2a, 11 code slot(s)",
        "0x2a: SAVE_XMM128 xmm7 offset=0x40",
        "0x22: SAVE_NONVOL_FAR rbx offset=0x88058",
        "0x18: ALLOC_LARGE size=0x88010",
        "0x04: PUSH_NONVOL r14",
        "0x02: PUSH_NONVOL rsi",
        "0x01: PUSH_NONVOL rdi",
        "handler RVA 0x3b80, data at 0x50a0",
    ]),
    # a far XMM save after a 0x100040-byte allocation
    (0x50B0, "01100600" "10f910001000" "091140001000", [
        "version 1, flags NHANDLER, prolog 0x10, 6 code slot(s)",
        "0x10: SAVE_XMM128_FAR xmm15 offset=0x100010",
        "0x09: ALLOC_LARGE size=0x100040",
    ]),
    # a machine frame with an error code (an interrupt routine's dummy prolog)
    (0x50C0, "01050200" "0502" "011a", [
        "version 1, flags NHANDLER, prolog 0x5, 2 code slot(s)",
        "0x05: ALLOC_SMALL size=0x8",
        "0x01: PUSH_MACHFRAME with error code",
    ]),
]  # fmt: skip

CHAIN_PARENT = 0x5020
CHAIN_CHILD = 0x5030
PARENT_UNWIND = "01080400" "0832" "04d0" "0250" "0130"
"""The parent record above on its own (``version 1, flags NHANDLER, prolog 0x8``)."""


def chained_unwind_image() -> bytes:
    """A 0x100-byte buffer: chained unwind info at 0x10 whose parent RUNTIME_FUNCTION points at 0x40."""
    image = bytearray(0x100)
    image[0x10:0x28] = bytes.fromhex("210e0400" "0e640600" "05e40b00" "00000000" "00000000" "40000000")
    image[0x40:0x4C] = bytes.fromhex(PARENT_UNWIND)
    return bytes(image)


# --- an x64 handler routine with the shape of __GSHandlerCheck -------------------
# Assembled for these tests (it is not the runtime's code): it loads
# DispatcherContext->HandlerData (offset 0x38 of the documented DISPATCHER_CONTEXT),
# calls one routine and returns ExceptionContinueSearch (1).
#   push rbx; sub rsp,30h; mov rbx,r9; mov r8,[r9+38h]; mov rcx,rdx; call +0x20;
#   mov eax,1; add rsp,30h; pop rbx; ret
GS_SHAPED_HANDLER = bytes.fromhex(
    "53" "4883ec30" "4c89cb" "4d8b4138" "4889d1" "e820000000" "b801000000" "4883c430" "5b" "c3"
)
GS_LOAD = bytes.fromhex("4d8b4138")
GS_CALL = bytes.fromhex("e820000000")
