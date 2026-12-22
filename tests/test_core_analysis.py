"""Demanglers, CFG analyses (x86 EH state, landing-pad catch blocks) and handler inference."""

from __future__ import annotations

import struct

import pytest

from ef_hostile import itanium_bomb, msvc_bomb
from ef_synthetic import GS_CALL, GS_LOAD, GS_SHAPED_HANDLER
from ef_vectors import FH3_CHUNKS, FH4_CHUNKS, FH4_KAT_CXX, FH4_KAT_CXX_END, FH4_KAT_SEH, FH4_KAT_SEH_END, X86_CHUNKS, sparse_image
from exception_flow.core import flow, infer, models
from exception_flow.core.demangle import MAX_DEMANGLED, catch_declarator, itanium_type_name, msvc_type_name, pretty_rtti_name
from exception_flow.core.eh_frame import LSDA, CallSite, EncodingContext, build_lsda
from exception_flow.core.seh_x86 import guess_scope_table_kind

# ---------------------------------------------------------------- demangle


@pytest.mark.parametrize(
    "raw,name",
    [
        (".?AVexception@std@@", "class std::exception"),
        (".?AUPoint@geo@@", "struct geo::Point"),
        (".?ATU@@", "union U"),
        (".?AW4Color@@", "enum Color"),
        (".H", "int"),
        ("._N", "bool"),
        (".$$T", "std::nullptr_t"),
        (".PEAD", "char *"),
        (".PEBD", "const char *"),
        (".QEBD", "const char * const"),
        (".PAX", "void *"),
        (".PEAVCException@@", "class CException *"),
        (".PEAPEAVCException@@", "class CException * *"),
        (".?AV?$basic_string@DU?$char_traits@D@std@@V?$allocator@D@2@@std@@",
         "class std::basic_string<char,struct std::char_traits<char>,class std::allocator<char> >"),
        (".?AV?$A@$0BA@@@", "class A<16>"),
        (".?AV?$A@$0?0@@", "class A<-1>"),
        (".?AV?$A@$00@@", "class A<1>"),
        (".?AV?$pair@HH@std@@", "class std::pair<int,int>"),
        (".?AV?$pair@PEADPEAD@std@@", "class std::pair<char *,char *>"),
        (".?AV?$pair@PEAD0@std@@", "class std::pair<char *,char *>"),  # argument back-reference
        (".?AVInner@Outer@0@", "class Inner::Outer::Inner"),  # name back-reference
    ],
)
def test_msvc_type_name(raw, name):
    assert msvc_type_name(raw) == name


@pytest.mark.parametrize(
    "raw",
    [None, "", "H", ".", ".?AV@@", ".?AVx", ".?AVx@?1??f@@YAXXZ@", ".?AV?$A@$0Z@@@", ".?AV?$A@9@@", ".?AVa@9@@",
     ".Z", ".PZ", ".W5x@@", ".HH", ".?AV?$A@H", "." + "?$A@" * 40, ".?AV" + "x" * 3000 + "@@", ".?AVa b@@x"],
)
def test_msvc_type_name_rejects(raw):
    assert msvc_type_name(raw) is None


def test_pretty_rtti_name_and_declarators():
    assert pretty_rtti_name(".?AV?$x") == ".?AV?$x" and pretty_rtti_name(None) is None
    assert catch_declarator("class std::exception", 0x09) == "const class std::exception &"
    assert catch_declarator("int", 0x03) == "const volatile int"
    assert catch_declarator("int", 0x40) == "int" and catch_declarator(None, 9) is None


@pytest.mark.parametrize(
    "mangled,name",
    [
        ("i", "int"),
        ("St9exception", "std::exception"),
        ("_ZTISt13runtime_error", "std::runtime_error"),
        ("_ZTSN3foo3BarE", "foo::Bar"),
        ("N3foo3BarE", "foo::Bar"),
        ("*N12_GLOBAL__N_11XE", "(anonymous namespace)::X"),
        ("PKc", "const char *"),
        ("RKi", "const int &"),
        ("OVi", "volatile int &&"),
        ("Dn", "decltype(nullptr)"),
        ("NSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE",
         "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >"),
        ("St6vectorIiSaIiEE", "std::vector<int, std::allocator<int> >"),
        ("3FooIiS_E", "Foo<int, Foo>"),
        ("3FooILi5EE", "Foo<5>"),
        ("3FooILin5EE", "Foo<-5>"),
        ("3FooILb1EE", "Foo<true>"),
        ("3FooILb0EE", "Foo<false>"),
        ("3FooILj7EE", "Foo<7u>"),
        ("3FooILc65EE", "Foo<(char)65>"),
        ("Ss", "std::string"),
        ("SaIcE", "std::allocator<char>"),
        ("NKSt3fooE", "std::foo"),
        ("N3fooIiE3barE", "foo<int>::bar"),
        ("N3fooSaE", "std::allocator"),
        ("3FooIiS0_E", None),
        ("NS_3barE", None),
        ("3FooIiS1_E", None),
    ],
)
def test_itanium_type_name(mangled, name):
    if name is None:
        assert itanium_type_name(mangled) is None
    else:
        assert itanium_type_name(mangled) == name


@pytest.mark.parametrize(
    "mangled",
    [None, "", "Z1fvE1X", "PFvvE", "N3fooE3bar", "NIiEE", "N3foo", "3fo", "0x", "9abc", "3FooI", "3FooILiE",
     "3FooILi5", "S", "Sx_", "SA", "N3fooS", "3a b", "1" * 10 + "x", "P" * 40 + "i", "i" * 3000],
)
def test_itanium_type_name_rejects(mangled):
    assert itanium_type_name(mangled) is None


def test_itanium_substitution_indices():
    assert itanium_type_name("3FooIiS_S0_E") is None  # only one candidate exists
    assert itanium_type_name("N1a1bEIS_E") is None  # template arguments need a template name
    assert itanium_type_name("N1a1bIiEES0_") is None  # trailing data is rejected
    assert itanium_type_name("3FooI1aS0_E") == "Foo<a, a>"
    # A standard abbreviation (Sa, Sb, ...) is never a candidate itself, only its instantiation.
    assert itanium_type_name("St4pairISaIcES0_E") == "std::pair<std::allocator<char>, std::allocator<char> >"
    assert itanium_type_name("St4pairISaIcES1_E") is None  # only std::pair and std::allocator<char> exist
    assert itanium_type_name("3FooINSa6rebindIcEES0_E") == "Foo<std::allocator::rebind<char>, std::allocator::rebind>"


def test_demanglers_bound_their_output():
    """Back-references and substitutions cannot expand a short name past MAX_DEMANGLED."""
    assert MAX_DEMANGLED == models.MAX_TYPE_NAME
    # The builders really amplify: one level decodes to 21 (MSVC) or 11 (Itanium) copies of the level below.
    assert msvc_type_name(msvc_bomb(1)) == "class A0<" + ",".join(["bool"] * 21) + ">"
    assert itanium_type_name(itanium_bomb(1)) == "A1<" + ", ".join(["X<int>"] * 11) + " >"
    for levels in range(7, 11):  # 21**10 and 11**10 copies: far beyond memory if expanded
        raw = msvc_bomb(levels)
        assert len(raw) < 300 and msvc_type_name(raw) is None
        assert pretty_rtti_name(raw) == raw  # undecodable names stay raw
        mangled = itanium_bomb(levels)
        assert len(mangled) < 400 and itanium_type_name(mangled) is None
    # Legitimate names of about 4000 characters still decode.
    long_name = "x" * 990
    legit = itanium_type_name("3FooI" + f"{len(long_name)}{long_name}" + "S0_" * 3 + "E")
    assert legit == "Foo<" + ", ".join([long_name] * 4) + ">" and 3900 < len(legit) <= MAX_DEMANGLED
    record = msvc_type_name(".?AV?$A@V" + "x" * 1000 + "@@" + "000" + "@@")
    assert record == "class A<" + ",".join(["class " + "x" * 1000] * 4) + ">" and 4000 < len(record) <= MAX_DEMANGLED


# --------------------------------------------------------------- flow: state


@pytest.mark.parametrize(
    "code,decoded",
    [
        (b"\xc7\x45\xfc\x01\x00\x00\x00", ("imm", 1)),
        (b"\xc7\x45\xfc\xfe\xff\xff\xff", ("imm", -2)),
        (b"\xc7\x85\xfc\xff\xff\xff\x03\x00\x00\x00", ("imm", 3)),
        (b"\xc6\x45\xfc\x05", ("imm", 5)),
        (b"\x83\x65\xfc\x00", ("imm", 0)),
        (b"\x83\x4d\xfc\xff", ("imm", -1)),
        (b"\x89\x5d\xfc", ("reg", "ebx")),
        (b"\x89\x7d\xfc", ("reg", "edi")),
        (b"\x89\x5d\xf8", None),
        (b"\xc7\x45\xf8\x01\x00\x00\x00", None),
        (b"\xc7\x45\xfc\x01", None),
        (b"\x90", None),
        (b"", None),
    ],
)
def test_decode_state_store(code, decoded):
    assert flow.decode_state_store(code) == decoded


def test_propagate_states_follows_the_cfg():
    blocks = [
        flow.Block(0x100, 0x110, (0x110,), (flow.StateStore(0x108, 4, 0),)),  # entry: state -1, then 0
        flow.Block(0x110, 0x120, (0x120, 0x130)),
        flow.Block(0x120, 0x130, (0x140,), (flow.StateStore(0x124, 4, 1),)),  # one arm stores 1
        flow.Block(0x130, 0x140, (0x140,)),  # the other keeps 0
        flow.Block(0x140, 0x150, (0x150,)),  # join: conflicting states -> unknown
        flow.Block(0x150, 0x160, (0x110, 0x999), (flow.StateStore(0x150, 4, -1),)),  # loop back with -1 (conflict at 0x110)
        flow.Block(0x200, 0x210, (), (flow.StateStore(0x200, 4, 5),)),  # unreachable
    ]
    runs = flow.propagate_states(blocks, 0x100, -1)
    # 0x110 is reached with 0 and (around the loop) -1, so it and the blocks it reaches before a store are unknown
    assert runs == [(0x100, 0x10C, -1), (0x10C, 0x110, 0), (0x128, 0x130, 1), (0x154, 0x160, -1)]
    assert flow.propagate_states(blocks, 0x999, -1) == []
    assert flow.propagate_states(blocks, 0x100, -1, max_blocks=3) == []


def test_propagate_states_simple_sequence_and_merging():
    blocks = [
        flow.Block(0x10, 0x20, (0x20,), (flow.StateStore(0x10, 4, 1), flow.StateStore(0x18, 4, 1))),
        flow.Block(0x20, 0x30, (), (flow.StateStore(0x2C, 4, -1), flow.StateStore(0x40, 4, 9))),  # one store outside
    ]
    assert flow.propagate_states(blocks, 0x10, -1) == [(0x10, 0x14, -1), (0x14, 0x30, 1)]
    overlap = [flow.Block(0x10, 0x30, (0x18,)), flow.Block(0x18, 0x40, (), (flow.StateStore(0x18, 2, 3),))]
    assert flow.propagate_states(overlap, 0x10, 0) == [(0x10, 0x30, 0), (0x30, 0x40, 3)]
    nested = [flow.Block(0x10, 0x40, (0x18,)), flow.Block(0x18, 0x20, (), (flow.StateStore(0x18, 2, 3),))]
    assert flow.propagate_states(nested, 0x10, 0) == [(0x10, 0x40, 0)]


def test_chain_runs():
    runs = [(0x10, 0x20, 1), (0x20, 0x30, 2), (0x30, 0x40, 0), (0x50, 0x60, 1)]
    assert flow.chain_runs(runs, lambda state: state >= 1) == [(0x10, 0x30), (0x50, 0x60)]
    assert flow.chain_runs([], lambda state: True) == []


# ---------------------------------------------------------- flow: catch blocks


def _is_begin_catch(addr: int) -> bool:
    return addr == 0xBEEF


def test_locate_catch_blocks_compare_chain():
    blocks = [
        flow.PadBlock(0x100, (("copy", "rbx", "rax"), ("copy", "r12", "rdx")), branch=("r12", 1, True, 0x200, 0x110)),
        flow.PadBlock(0x110, (), branch=("r12", 2, False, 0x130, 0x300)),  # jne: falls to catch 2 at 0x300
        flow.PadBlock(0x130, (("call", 0x5000), ("clobber", "rax")), ()),  # _Unwind_Resume path
        flow.PadBlock(0x200, (("clobber", "rdi"), ("call", 0xBEEF))),  # catch for filter 1
        flow.PadBlock(0x300, (), (0x310,)),
        flow.PadBlock(0x310, (("call", 0xBEEF),)),  # catch for filter 2, one block later
    ]
    assert flow.locate_catch_blocks(blocks, 0x100, "rdx", {1, 2}, _is_begin_catch) == {1: 0x200, 2: 0x300}


def test_locate_catch_blocks_takes_a_prebuilt_index():
    """The adapter indexes a function's blocks once and reuses the index for every landing pad."""
    blocks = [
        flow.PadBlock(0x100, (), branch=("rdx", 1, True, 0x200, 0x300)),
        flow.PadBlock(0x200, (("call", 0xBEEF),)),
        flow.PadBlock(0x300, (("call", 0xBEEF),)),
    ]
    index = flow.index_pad_blocks(blocks)
    assert sorted(index) == [0x100, 0x200, 0x300] and index[0x200] is blocks[1]
    assert flow.locate_catch_blocks(index, 0x100, "rdx", {1, 2}, _is_begin_catch) == {1: 0x200, 2: 0x300}
    assert flow.locate_catch_blocks(index, 0x200, "rdx", {1}, _is_begin_catch) == {1: 0x200}


def test_locate_catch_blocks_fallthrough_and_single_filter():
    blocks = [
        flow.PadBlock(0x100, (), branch=("rdx", 1, True, 0x200, 0x300)),
        flow.PadBlock(0x200, (("call", 0xBEEF),)),
        flow.PadBlock(0x300, (("call", 0xBEEF),)),  # selector != 1, only filter 2 is left
    ]
    assert flow.locate_catch_blocks(blocks, 0x100, "rdx", {1, 2}, _is_begin_catch) == {1: 0x200, 2: 0x300}
    single = [flow.PadBlock(0x100, (("call", 0xBEEF),))]
    assert flow.locate_catch_blocks(single, 0x100, "rdx", {3}, _is_begin_catch) == {3: 0x100}
    assert flow.locate_catch_blocks(single, 0x100, "rdx", {1, 2}, _is_begin_catch) == {}  # ambiguous


def test_locate_catch_blocks_lost_selector_and_limits():
    clobbered = [
        flow.PadBlock(0x100, (("clobber", "rdx"),), branch=("rdx", 1, True, 0x200, 0x300)),
        flow.PadBlock(0x200, (("call", 0xBEEF),)),
        flow.PadBlock(0x300, (("call", 0xBEEF),)),
    ]
    assert flow.locate_catch_blocks(clobbered, 0x100, "rdx", {1, 2}, _is_begin_catch) == {}
    copied_away = [flow.PadBlock(0x100, (("copy", "rcx", "rdx"), ("copy", "rdx", "rsi")), branch=("rcx", 2, True, 0x200, 0x400)),
                   flow.PadBlock(0x200, (("call", 0xBEEF),))]  # fmt: skip
    assert flow.locate_catch_blocks(copied_away, 0x100, "rdx", {2}, _is_begin_catch) == {2: 0x200}
    contradiction = [  # equal to 1, then tested against 1 again: only the consistent edge is followed
        flow.PadBlock(0x100, (), branch=("rdx", 1, True, 0x110, 0x400)),
        flow.PadBlock(0x110, (), branch=("rdx", 1, False, 0x500, 0x120)),
        flow.PadBlock(0x120, (("call", 0xBEEF),)),
    ]
    assert flow.locate_catch_blocks(contradiction, 0x100, "rdx", {1}, _is_begin_catch) == {1: 0x120}
    loop = [flow.PadBlock(0x100, (), (0x100,))]
    assert flow.locate_catch_blocks(loop, 0x100, "rdx", {1}, _is_begin_catch) == {}
    wide = [flow.PadBlock(0x100 + i, (), (0x101 + i, 0x100)) for i in range(50)]
    assert flow.locate_catch_blocks(wide, 0x100, "rdx", {1}, _is_begin_catch, max_states=10) == {}
    unrelated = [flow.PadBlock(0x100, (), branch=("rax", 1, True, 0x200, 0x300)), flow.PadBlock(0x200, (("call", 0xBEEF),))]
    assert flow.locate_catch_blocks(unrelated, 0x100, "rdx", {7}, _is_begin_catch) == {7: 0x100}
    assert flow.locate_catch_blocks([], 0x100, "rdx", {1}, _is_begin_catch) == {}


# --------------------------------------------------------------- inference


def _owner(table: list[tuple[int, int, int]]):
    def owner(rva: int) -> int | None:
        for begin, end, primary in table:
            if begin <= rva < end:
                return primary
        return None

    return owner


FH4_FUNCS = [(FH4_KAT_CXX, FH4_KAT_CXX_END, FH4_KAT_CXX), (FH4_KAT_SEH, FH4_KAT_SEH_END, FH4_KAT_SEH),
             (0x18400, 0x18600, 0x18400)]  # fmt: skip


def _code(rva: int) -> bool:
    return 0x1000 <= rva < 0x18BA0


def test_infer_kat_tables():
    image = sparse_image(FH4_CHUNKS)
    owner = _owner(FH4_FUNCS)
    seh = infer.HandlerUse(FH4_KAT_SEH, FH4_KAT_SEH, FH4_KAT_SEH_END, 0x22024)
    cxx = infer.HandlerUse(FH4_KAT_CXX, FH4_KAT_CXX, FH4_KAT_CXX_END, 0x22070)
    assert infer.plausible_kinds(image, seh, owner=owner, is_code=_code) == {"seh"}
    assert infer.plausible_kinds(image, cxx, owner=owner, is_code=_code) == {"cxx4"}
    assert infer.infer_handler_kind(image, [seh], owner=owner, is_code=_code).kind == "seh"
    result = infer.infer_handler_kind(image, [cxx], owner=owner, is_code=_code)
    assert result.kind == "cxx4" and result.votes["cxx4"] == 1 and result.samples == 1
    wrong_owner = _owner([(FH4_KAT_SEH, FH4_KAT_SEH_END, 0x5000)])
    assert infer.plausible_kinds(image, seh, owner=wrong_owner, is_code=_code) == set()
    assert infer.plausible_kinds(image, seh, owner=owner, is_code=lambda rva: False) == set()
    assert infer.plausible_kinds(image, cxx, owner=owner, is_code=lambda rva: False) == set()


def test_infer_checks_a_shared_funcinfo_once_and_polls_cancel():
    """32 functions sharing one FuncInfo: its entries are checked once, and Cancel is asked between samples."""
    image = sparse_image(FH3_CHUNKS)
    uses = [infer.HandlerUse(0x1150, 0x1150, 0x1227, 0x1FFD0)] * 32
    owner = _owner([(0x1150, 0x1227, 0x1150)])
    calls: list[int] = []

    def counted(rva: int) -> bool:
        calls.append(rva)
        return _code(rva)

    single = infer.plausible_kinds(image, uses[0], owner=owner, is_code=counted)
    once = len(calls)
    calls.clear()
    result = infer.infer_handler_kind(image, uses, owner=owner, is_code=counted)
    assert single == {"cxx3"} and result.kind == "cxx3" and result.votes["cxx3"] == 32
    calls_before = len(calls)
    calls.clear()
    infer._cxx3(image, uses[0], owner, counted)
    fh3_calls = len(calls)
    assert fh3_calls > 0 and calls_before == 32 * once - 31 * fh3_calls  # the FH3 check ran for the first use only
    asked: list[int] = []
    stopped = infer.infer_handler_kind(image, uses, owner=owner, is_code=_code, cancelled=lambda: asked.append(1) or len(asked) > 3)
    assert stopped.kind == "unknown" and stopped.samples == 3 and len(asked) == 4


def test_code_checks_of_a_long_table_are_sampled():
    calls: list[int] = []
    addresses = list(range(0x1000, 0x1000 + 100_000)) + [0x1000] * 5

    def counted(rva: int) -> bool:
        calls.append(rva)
        return True

    assert infer._all_code(addresses, counted)
    assert len(calls) == infer.MAX_CODE_CHECKS and calls[0] == 0x1000 and len(set(calls)) == len(calls)
    assert not infer._all_code([0x10, 0x20], lambda rva: rva != 0x20)
    assert infer._all_code([], lambda rva: False)


def test_infer_fh3_and_gnu_seh():
    image = sparse_image(FH3_CHUNKS)
    use = infer.HandlerUse(0x1150, 0x1150, 0x1227, 0x1FFD0)
    assert infer.plausible_kinds(image, use, owner=_owner([(0x1150, 0x1227, 0x1150)]), is_code=_code) == {"cxx3"}
    assert infer.plausible_kinds(image, use, owner=_owner([]), is_code=lambda rva: False) == set()
    data = bytearray(0x3000)
    lsda = LSDA(0, 0, 0xFF, 0xFF, 0x01, [CallSite(0x4, 0x8, 0x20, 0)], [], [])
    raw = build_lsda(lsda, EncodingContext(data_addr=0, func_base=0x1000))
    data[0x2000 : 0x2000 + len(raw)] = raw
    gnu = infer.HandlerUse(0x1000, 0x1000, 0x1100, 0x2000)
    owner = _owner([(0x1000, 0x1100, 0x1000)])
    assert "gnu-seh" in infer.plausible_kinds(data, gnu, owner=owner, is_code=lambda rva: True)
    outside = infer.HandlerUse(0x1000, 0x1000, 0x1006, 0x2000)  # the call site runs past the function
    assert "gnu-seh" not in infer.plausible_kinds(data, outside, owner=owner, is_code=lambda rva: True)
    far_pad = _owner([(0x1000, 0x1010, 0x1000)])  # the landing pad (0x1020) is outside the function
    assert "gnu-seh" not in infer.plausible_kinds(data, gnu, owner=far_pad, is_code=lambda rva: True)
    no_sites = bytearray(0x3000)
    no_sites[0x2000:0x2004] = bytes((0xFF, 0xFF, 0x01, 0x00))
    assert infer.plausible_kinds(no_sites, gnu, owner=owner, is_code=lambda rva: True) == set()


def test_infer_votes_ties_and_gs():
    image = sparse_image(FH4_CHUNKS)
    owner = _owner(FH4_FUNCS)
    seh = infer.HandlerUse(FH4_KAT_SEH, FH4_KAT_SEH, FH4_KAT_SEH_END, 0x22024)
    junk = infer.HandlerUse(FH4_KAT_SEH, FH4_KAT_SEH, FH4_KAT_SEH_END, 0x26000)
    assert infer.infer_handler_kind(image, [seh, seh, junk], owner=owner, is_code=_code).kind == "seh"
    assert infer.infer_handler_kind(image, [seh, junk, junk, junk], owner=owner, is_code=_code).kind == "unknown"
    assert infer.infer_handler_kind(image, [], owner=owner, is_code=_code) == infer.Inference("unknown", {k: 0 for k in infer.INFERABLE_KINDS}, 0)
    gs_image = bytearray(0x100)
    gs_image[0x10:0x14] = struct.pack("<I", 0x48 | 1)  # a cookie offset with the EHandler bit
    gs = infer.HandlerUse(0x1000, 0x1000, 0x1100, 0x10)
    assert infer.infer_handler_kind(gs_image, [gs], owner=_owner([]), is_code=lambda rva: False, gs_code=True).kind == "gs"
    # without the __GSHandlerCheck code shape a small data word proves nothing
    assert infer.infer_handler_kind(gs_image, [gs], owner=_owner([]), is_code=lambda rva: False).kind == "unknown"
    gone = infer.HandlerUse(0x1000, 0x1000, 0x1100, 0x200)
    assert infer.infer_handler_kind(gs_image, [gone], owner=_owner([]), is_code=lambda rva: False, gs_code=True).kind == "unknown"
    samples = [seh] * 100
    assert infer.infer_handler_kind(image, samples, owner=owner, is_code=_code, max_samples=8).samples == 8


def test_looks_like_gs_handler_check():
    assert infer.looks_like_gs_handler_check(GS_SHAPED_HANDLER)  # hand-assembled for the tests (ef_synthetic)
    assert not infer.looks_like_gs_handler_check(GS_SHAPED_HANDLER[:-1])  # no ret
    assert not infer.looks_like_gs_handler_check(GS_SHAPED_HANDLER.replace(GS_CALL, bytes(5)))
    assert not infer.looks_like_gs_handler_check(GS_SHAPED_HANDLER.replace(GS_LOAD, bytes(4)))
    assert not infer.looks_like_gs_handler_check(b"")


def test_infer_tie_prefers_funcinfo(monkeypatch):
    use = infer.HandlerUse(0, 0, 1, 0)
    monkeypatch.setattr(infer, "plausible_kinds", lambda *args, **kwargs: {"cxx3", "seh"})
    assert infer.infer_handler_kind(b"", [use], owner=lambda rva: None, is_code=lambda rva: True).kind == "cxx3"
    monkeypatch.setattr(infer, "plausible_kinds", lambda *args, **kwargs: {"cxx4", "seh"})
    assert infer.infer_handler_kind(b"", [use], owner=lambda rva: None, is_code=lambda rva: True).kind == "unknown"


def test_seh_prolog_handler_and_stub_start():
    prolog4 = b"\x68" + struct.pack("<I", 0x402500) + b"\x64\xff\x35\x00\x00\x00\x00\x8b"
    assert infer.seh_prolog_handler(prolog4) == 0x402500
    prolog3 = b"\x68" + struct.pack("<I", 0x402600) + b"\x64\xa1\x00\x00\x00\x00\x50"
    assert infer.seh_prolog_handler(prolog3) == 0x402600
    for code in (b"", b"\x55\x8b\xec" + bytes(9), b"\x68" + bytes(4) + b"\x90" * 7, prolog4[:10]):
        assert infer.seh_prolog_handler(code) is None
    stub = b"\x90\x55\x8b\xec\xff\x75\x14" + b"\x90" * 20
    assert infer.stub_start(stub, 0x401000, 0x401010) == 0x401001
    assert infer.stub_start(stub, 0x401000, 0x401010, max_back=2) is None
    assert infer.stub_start(stub, 0x401000, 0x400000) is None


def test_guess_scope_table_kind():
    image = sparse_image(X86_CHUNKS)
    assert guess_scope_table_kind(image, 0x1B098) == "eh4"
    eh3 = struct.pack("<iII", -1, 0x401234, 0x401242) + struct.pack("<iII", 0, 0, 0x40122A)
    assert guess_scope_table_kind(eh3, 0) == "eh3"
    assert guess_scope_table_kind(bytes(32), 0) is None
    assert guess_scope_table_kind(eh3, 400) is None  # outside the data


# ------------------------------------------------------------- edge cases


def test_itanium_nested_substitutions_and_limits():
    assert itanium_type_name("N3fooIiES0_E") == "foo<int>"  # a substitution as the nested prefix
    assert itanium_type_name("3BarI3FooS0_IiEE") == "Bar<Foo, Foo<int> >"  # a substitution followed by template args
    assert itanium_type_name("NE") is None and itanium_type_name("NIiEE") is None
    many = "3Foo" + "I" + "".join(f"{len(str(i)) + 1}x{i}" for i in range(300)) + "E"
    assert itanium_type_name(many).startswith("Foo<x0, x1")  # the substitution table stays bounded


def test_infer_rejections():
    image = sparse_image(FH4_CHUNKS)
    owner = _owner(FH4_FUNCS)
    seh = infer.HandlerUse(FH4_KAT_SEH, FH4_KAT_SEH, FH4_KAT_SEH_END, 0x22024)
    no_filter_code = lambda rva: rva != 0x18511  # noqa: E731  (the filter funclet is not code)
    assert "seh" not in infer.plausible_kinds(image, seh, owner=owner, is_code=no_filter_code)
    target_elsewhere = _owner([(FH4_KAT_SEH, 0x124B, FH4_KAT_SEH), (0x124B, FH4_KAT_SEH_END, 0x5000), *FH4_FUNCS[:1]])
    assert "seh" not in infer.plausible_kinds(image, seh, owner=target_elsewhere, is_code=_code)
    cxx = infer.HandlerUse(FH4_KAT_CXX, FH4_KAT_CXX, FH4_KAT_CXX_END, 0x22070)
    short = _owner([(FH4_KAT_CXX, FH4_KAT_CXX + 0x40, FH4_KAT_CXX)])  # the IP map runs past the function
    assert infer.plausible_kinds(image, cxx, owner=short, is_code=_code) == set()
    no_unwind_code = lambda rva: rva != 0x10B8  # noqa: E731  (the destructor of state 0)
    assert infer.plausible_kinds(image, cxx, owner=owner, is_code=no_unwind_code) == set()
