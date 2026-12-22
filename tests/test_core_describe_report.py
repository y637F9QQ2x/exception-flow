"""Human-readable descriptions and the Markdown/text reports."""

from __future__ import annotations

from ef_vectors import FH3_CHUNKS, FH4_CHUNKS, FH4_KAT_CXX, X86_CHUNKS, sparse_image
from exception_flow.core.cxx_eh import parse_funcinfo, parse_funcinfo4
from exception_flow.core.describe import (
    describe_c_scope_table,
    describe_cie,
    describe_fde,
    describe_funcinfo,
    describe_lsda,
    describe_scope_entries,
    describe_unwind_chain,
)
from exception_flow.core.eh_frame import CIE, FDE, LSDA, ActionRecord, CallSite
from exception_flow.core.models import Handler, TryRegion
from exception_flow.core.report import render_markdown, render_structure, render_text
from exception_flow.core.seh_x86 import EH4Header, ScopeEntry, parse_eh4_scopetable
from exception_flow.core.unwind_x64 import CScopeRecord, parse_unwind_info, resolve_chain


def test_describe_unwind_chain():
    image = sparse_image(FH4_CHUNKS)
    lines = describe_unwind_chain([parse_unwind_info(image, 0x22060)])
    assert lines[0] == "UNWIND_INFO at 0x22060"
    assert "  0x0f: SAVE_NONVOL rbx offset=0x78" in lines
    chained = sparse_image([(0x100, "219f04009f54080005340700000000000000000040010000"), (0x140, "01090400091205e003700260")])
    lines = describe_unwind_chain(resolve_chain(chained, 0x100))
    assert lines[0] == "UNWIND_INFO at 0x100" and "UNWIND_INFO at 0x140 (chained parent)" in lines


def test_describe_c_scope_table():
    records = [CScopeRecord(0x10, 0x20, 0x30, 0), CScopeRecord(0x10, 0x28, 1, 0x28), CScopeRecord(0x10, 0x28, 0x40, 0x50)]
    assert describe_c_scope_table(records, 0x1000) == [
        "3 scope record(s)",
        "[0] 0x1010-0x1020 __finally 0x1030",
        "[1] 0x1010-0x1028 __except(EXCEPTION_EXECUTE_HANDLER) -> 0x1028",
        "[2] 0x1010-0x1028 __except(filter 0x1040) -> 0x1050",
    ]


def test_describe_scope_entries():
    image = sparse_image(X86_CHUNKS)
    table = parse_eh4_scopetable(image, 0x1B098, count=3)
    assert describe_scope_entries(table.entries, table.header) == [
        "no GS cookie; EH cookie at frame-0x2c xor frame+0x0",
        "3 try level(s)",
        "[0] enclosing -2: __except filter 0x401234 handler 0x401242",
        "[1] enclosing 0: __finally handler 0x40122a",
        "[2] enclosing -2: __except filter 0x401261 handler 0x401265",
    ]
    with_gs = describe_scope_entries([ScopeEntry(-1, 0, 5)], EH4Header(-0x1C, 0, -0x30, 4))
    assert with_gs[0] == "GS cookie at frame-0x1c xor frame+0x0; EH cookie at frame-0x30 xor frame+0x4"
    assert describe_scope_entries([]) == ["0 try level(s)"]


def test_describe_funcinfo_fh4_and_fh3():
    fh4 = describe_funcinfo(parse_funcinfo4(sparse_image(FH4_CHUNKS), 0x22074, function_start=FH4_KAT_CXX), 0x140000000)
    assert fh4[0] == "FuncInfo4 at 0x22074, header 0x38, function start 0x140001150"
    at_va = describe_funcinfo(parse_funcinfo4(sparse_image(FH4_CHUNKS), 0x22074, function_start=FH4_KAT_CXX), 0x140000000, 0x140000000)
    assert at_va[0] == "FuncInfo4 at 0x140022074, header 0x38, function start 0x140001150"
    assert "4 state(s), /EHs: yes, noexcept: no" in fh4
    assert "  state 0 -> -1: destructor with object 0x1400010b8, object at frame+0x68" in fh4
    assert "  state 1 -> 0: no action" in fh4
    assert "try block 0: states 1-2, catches up to 3" in fh4
    assert ("    catch (const class std::runtime_error &) -> 0x1400184c6 (adjectives 0x9, object 0x28, "
            "continues at 0x1400011c7)") in fh4  # fmt: skip
    assert "    catch (...) -> 0x1400184a8 (adjectives 0x40, object 0x0, continues at 0x1400011a8)" in fh4
    assert "2 IP-to-state entries" in fh4 and "  0x140001203: state 2" in fh4
    relative = describe_funcinfo(parse_funcinfo4(sparse_image(FH4_CHUNKS), 0x22074), 0x140000000, 0x140000000,
                                 function_relative=True)  # fmt: skip
    assert relative[0] == "FuncInfo4 at 0x140022074, header 0x38, function start unknown"
    assert relative[-2:] == ["  +0xb3: state 2", "  +0xce: state -1"]  # offsets, not image-base addresses
    assert "  state 0 -> -1: destructor with object 0x1400010b8, object at frame+0x68" in relative  # RVAs still are
    assert any(line.endswith("continues at +0x77)") for line in relative)
    assert describe_funcinfo(parse_funcinfo4(sparse_image(FH4_CHUNKS), 0x22074), function_relative=True)[-1] == "  +0xce: state -1"
    fh3 = describe_funcinfo(parse_funcinfo(sparse_image(FH3_CHUNKS), 0x17310, x64=True), 0x140000000)
    assert fh3[:2] == ["FuncInfo at 0x17310, magic 0x19930522, x64", "EH flags 0x1"]
    assert "  state 2 -> 1: unwind action 0x140015d97" in fh3
    assert any(line.endswith("(adjectives 0x9, object 0x30, frame 0x38)") for line in fh3)
    catch = parse_funcinfo4(bytes((0x01,)) + bytes(4) + b"\x10", 0)
    lines = describe_funcinfo(catch)
    assert "catch funclet, frame offset 0x8" in lines
    separated = parse_funcinfo4(bytes((0x02,)) + (6).to_bytes(4, "little") + b"\x00" + bytes.fromhex("02") + bytes(8), 0)
    assert any(line.startswith("separated code segments: 0x0 -> IP map 0x0") for line in describe_funcinfo(separated))


def test_describe_cie_fde_lsda():
    cie = CIE("zPLRS", 1, -8, 16, fde_encoding=0x1B, lsda_encoding=0x1B, personality_encoding=0x9B, personality=0x6000,
              signal_frame=True)  # fmt: skip
    assert describe_cie(cie) == [
        "CIE at 0x0: version 1, augmentation 'zPLRS'",
        "  code align 1, data align -8, return register 16",
        "  FDE encoding pcrel|sdata4, LSDA encoding pcrel|sdata4",
        "  personality 0x6000 (indirect|pcrel|sdata4)",
        "  signal frame",
    ]
    assert describe_fde(FDE(cie, 0x1000, 0x40, 0x3000, 0x18))[:2] == ["FDE at 0x18: 0x1000-0x1040", "  LSDA 0x3000"]
    assert describe_fde(FDE(CIE("zR", 1, -8, 16), 0x1000, 0x40, None))[1] == "  no LSDA"
    lsda = LSDA(
        0x40, 0x1000, 0xFF, 0x9B, 0x01,
        [CallSite(0, 4, 0, 0, 0x1000, None), CallSite(4, 8, 0x40, 1, 0x1004, 0x1040), CallSite(12, 4, 0x50, 5, 0x100C, 0x1050)],
        [ActionRecord(0, 1, 1, 2), ActionRecord(2, 2, 1, 4), ActionRecord(4, 0, 0), ActionRecord(6, 7, 0)],
        [0x6000, 0],
        region_start=0x1000,
    )  # fmt: skip
    lines = describe_lsda(lsda)
    assert lines[0] == "LSDA at 0x40: region start 0x1000, LPStart 0x1000"
    assert lines[1] == "  call sites uleb128, types indirect|pcrel|sdata4"
    assert "  [0] 0x1000-0x1004 no landing pad, action 0" in lines
    assert "  [1] 0x1004-0x100c landing pad 0x1040, action 1" in lines
    assert "      filter 1: catch type 0x6000" in lines and "      filter 2: catch (...)" in lines
    assert "      filter 0: cleanup" in lines and "  type table: 1=0x6000, 2=0x0" in lines
    spec = LSDA(0, 0, 0xFF, 0x03, 1, [CallSite(0, 1, 2, 1, 0, 2)], [ActionRecord(0, -1, 0), ], [], [(-1, [1])],
                spec_values=[(-1, [0x6000])])  # fmt: skip
    assert "      filter -1: exception specification -1: throw(0x6000)" in describe_lsda(spec)
    assert describe_lsda(spec, 0x402000)[0] == "LSDA at 0x402000: region start 0x0, LPStart 0x0"
    missing = LSDA(0, 0, 0xFF, 0x03, 1, [CallSite(0, 1, 2, 1, 0, 2)], [ActionRecord(0, 3, 0)], [])
    assert "      filter 3: catch ?" in describe_lsda(missing)


def test_describe_with_addresses():
    image = sparse_image(FH4_CHUNKS)
    lines = describe_unwind_chain([parse_unwind_info(image, 0x22060)], 0x140000000)
    assert lines[0] == "UNWIND_INFO at 0x140022060 (RVA 0x22060)"
    assert lines[-1] == "  handler 0x140002f90 (RVA 0x2f90), data at 0x140022070 (RVA 0x22070)"
    chained = sparse_image([(0x100, "219f04009f54080005340700000000000000000040010000"), (0x140, "01090400091205e003700260")])
    lines = describe_unwind_chain(resolve_chain(chained, 0x100), 0x10000)
    assert lines[0] == "UNWIND_INFO at 0x10100 (RVA 0x100)"
    assert "  chained to 0x10000-0x10000 (unwind info 0x10140 (RVA 0x140))" in lines
    assert "UNWIND_INFO at 0x10140 (RVA 0x140) (chained parent)" in lines
    cie = CIE("zR", 1, -8, 16, offset=0x10)
    assert describe_fde(FDE(cie, 0x1000, 0x40, None, 0x30), 0x402000)[0] == "FDE at 0x402030: 0x1000-0x1040"
    assert describe_cie(cie, 0x402000)[0].startswith("CIE at 0x402010:")


def test_describe_runtime_functions_xdata_exidx_and_hdr():
    from exception_flow.core.arm64_unwind import Arm64RuntimeFunction, build_arm64_xdata, parse_arm64_xdata
    from exception_flow.core.arm_ehabi import ExidxEntry, ExtabEntry
    from exception_flow.core.describe import describe_arm64_xdata, describe_eh_frame_hdr, describe_exidx, describe_runtime_function
    from exception_flow.core.eh_frame import EhFrameHdr
    from exception_flow.core.unwind_x64 import RuntimeFunction

    assert describe_runtime_function(RuntimeFunction(0x1000, 0x1040, 0x2001, 0x5000), 0x140000000) == [
        "RUNTIME_FUNCTION at 0x140005000: 0x140001000-0x140001040, UNWIND_INFO at 0x140002000 (indirect)"
    ]
    assert describe_runtime_function(Arm64RuntimeFunction(0x1000, 0x2000), 0x10) == ["RUNTIME_FUNCTION: 0x1010, .xdata at 0x2010"]
    packed = describe_runtime_function(Arm64RuntimeFunction(0x1000, (4 << 2) | 1, 0x30), 0)
    assert packed == ["RUNTIME_FUNCTION at 0x30: 0x1000-0x1010, packed unwind data 0x00000011 (flag 1, no handler)"]
    xdata = parse_arm64_xdata(build_arm64_xdata(0x40, b"\xe4\xe3\xe3\xe3", handler_rva=0x3000, handler_data=b"\x01\x00\x00\x00"), 0)
    lines = describe_arm64_xdata(xdata, 0x140000000)
    assert lines[0] == ".xdata at 0x140000000 (RVA 0x0)"
    assert "  unwind codes e4 e3 e3 e3" in lines and "  handler 0x140003000 (RVA 0x3000), data at 0x14000000c (RVA 0xc)" in lines
    entry = ExidxEntry(0x8000, True, "table", 0x9000, extab_addr=0xA000, function_end=0x8040)
    assert describe_exidx(entry, ExtabEntry(0xA000, "generic", 1, 0xA008, personality=0x7000)) == [
        ".ARM.exidx entry at 0x9000: function 0x8000-0x8040 (Thumb)",
        "  .ARM.extab entry at 0xa000",
        "  generic model, personality 0x7000, 1 opcode word(s)",
        "  LSDA at 0xa008",
    ]
    assert describe_exidx(ExidxEntry(0x8000, False, "cantunwind", 0x9000))[1] == "  EXIDX_CANTUNWIND"
    assert describe_exidx(ExidxEntry(0x8000, False, "inline", 0x9000, personality_index=0))[1].endswith("pr0")
    compact = describe_exidx(entry, ExtabEntry(0xA000, "compact", 2, 0xA008, personality_index=1))
    assert compact[-1].startswith("  compact model __aeabi_unwind_cpp_pr1, 2 opcode word(s)")
    hdr = EhFrameHdr(1, 0x402000, 70, [(0x401000 + i, 0x402018 + i) for i in range(70)])
    lines = describe_eh_frame_hdr(hdr, 0x403000)
    assert lines[0] == ".eh_frame_hdr at 0x403000: version 1, .eh_frame at 0x402000, 70 FDE(s)"
    assert lines[1] == "  0x401000: FDE at 0x402018" and lines[-1] == "  ... 6 more"


def _regions() -> list[TryRegion]:
    return [
        TryRegion(0x1010, 0x1020, [Handler(0x1030, "except", None, 0x2000)], "x64-seh", 0x1000, 0),
        TryRegion(0x3000, 0x3010, [Handler(0x4000, "catch", "a|b`c"), Handler(0x4010, "catch_all")], "msvc-fh4"),
        TryRegion(0x5000, 0x5004, [Handler(0x5100, "cleanup")], ""),
    ]


LINK = "binaryninja://?expr="


def test_render_markdown():
    names = {0x1000: "kat_seh"}.get
    text = render_markdown(_regions(), title="T", stats={"FDEs": 3, "regions": 3, "problems": 1, "applied comments": 2},
                           errors=["bad | thing\nhere"], name_of=names, notes=["why <so> few"])  # fmt: skip
    assert text.startswith("# T\n\nFound **3** protected region(s) in **1** function(s).\n")
    assert "## Notes\n\n- why &lt;so> few" in text  # no raw HTML can reach the renderer
    assert "| x64 SEH (\\_\\_C\\_specific\\_handler) | 1 | 0 | 0 |" in text and "| MSVC C++ (FuncInfo4) | 1 | 0 | 0 |" in text
    assert "| unknown | 1 | 0 | 0 |" in text
    assert "### Found\n\n| | Count |\n|---|---:|\n| FDEs | 3 |" in text  # 'regions'/'problems' are not repeated
    assert "### Applied\n\n| | Count |\n|---|---:|\n| Comments | 2 |" in text
    assert f"### kat\\_seh ([0x1000]({LINK}0x1000))" in text
    assert (f"| [0x1010]({LINK}0x1010)-[0x1020]({LINK}0x1020) | x64 SEH (\\_\\_C\\_specific\\_handler) | scope #0 | "
            f"\\_\\_except (filter [0x2000]({LINK}0x2000)) -> [0x1030]({LINK}0x1030) |") in text  # fmt: skip
    assert f"catch (a\\|b\\`c) -> [0x4000]({LINK}0x4000)<br>catch (...) -> [0x4010]({LINK}0x4010)" in text
    assert "### No owning function" in text and "## Columns" in text
    assert "## Problems (1)" in text and "- bad \\| thing here" in text
    assert text.endswith("\n")
    limited = render_markdown(_regions(), max_rows=1, errors=["x", "y"], problem_count=250)
    assert "*2 more region(s) not shown; use Exception Flow > Export Regions to save all of them.*" in limited
    assert "## Problems (250, showing the first 1)" in limited and "- ... 1 more" in limited  # max_rows entries are shown
    assert render_markdown([]) == "# Exception Flow\n\nFound **0** protected region(s) in **0** function(s).\n"
    plain = render_markdown(_regions(), links=False, columns=False)
    assert LINK not in plain and "## Columns" not in plain and "| 0x1010-0x1020 |" in plain
    handled = render_markdown([], summary="custom", handled=_regions()[:1])
    assert "custom" in handled and "## Handlers in this function" in handled and "scope #0" in handled
    flagged = [TryRegion(0x1, 0x9, [Handler(0x4, "catch", "int")], "dwarf-lsda", 0x1, 0, "__gxx_personality_v0", ("noexcept",))]
    assert "<br>*noexcept, personality \\_\\_gxx\\_personality\\_v0*" in render_markdown(flagged)
    approx = [TryRegion(0x10, 0x20, [], "x86-eh4", 0x10, 0, flags=("approximate",)),
              TryRegion(0x30, 0x30, [], "x86-eh4", None, 1, flags=("unattributed",))]  # fmt: skip
    approx_text = render_markdown(approx)
    assert "| x86 SEH (\\_except\\_handler4) | 2 | 1 | 1 |" in approx_text
    assert "(whole function; exact range unknown)" in approx_text and f"table used at [0x30]({LINK}0x30)" in approx_text


def test_problem_lists_cut_to_max_rows_say_so():
    errors = [f"e{index}" for index in range(5)]
    text = render_text([], errors=errors, max_rows=2).splitlines()
    assert text[-4:] == ["5 problem(s), showing the first 2:", "  e0", "  e1", "  ... 3 more"]
    assert render_text([], errors=errors, max_rows=2, problem_count=9).splitlines()[-4] == "9 problem(s), showing the first 2:"
    assert render_text([], errors=errors[:2], max_rows=2).splitlines()[-3:] == ["2 problem(s):", "  e0", "  e1"]
    markdown = render_markdown([], errors=errors, max_rows=2, problem_count=9)
    assert "## Problems (9, showing the first 2)" in markdown and "- e1\n- ... 3 more\n" in markdown
    assert "## Problems (5, showing the first 2)" in render_markdown([], errors=errors, max_rows=2)
    assert "## Problems (5)\n" in render_markdown([], errors=errors)


def test_names_holding_nul_characters_cannot_forge_addresses():
    for name in ("\x0099\x00", "\x000\x00", "\x00\x00\x001\x00\x00\x00", "\x00", "a\x00" + "9" * 4000 + "\x00b"):
        region = TryRegion(0x1010, 0x1020, [Handler(0x4000, "catch", name), Handler(0x4010, "catch", "x" + name)],
                           "dwarf-lsda", 0x1000, 0, personality=name)  # fmt: skip
        for links in (True, False):
            text = render_markdown([region], links=links)
            shown = [f"[{a:#x}]({LINK}{a:#x})" if links else f"{a:#x}" for a in (0x1010, 0x1020, 0x4000, 0x4010)]
            row = next(line for line in text.splitlines() if line.startswith("| " + shown[0]))
            assert "\x00" not in row.partition("<br>*")[0]  # the linked range and handler cells
            assert row.count(shown[2]) == 1 and row.count(shown[3]) == 1 and row.startswith(f"| {shown[0]}-{shown[1]} |")
            assert row.count(LINK) == (4 if links else 0)
    clean = render_markdown([TryRegion(0x1010, 0x1020, [Handler(0x4000, "catch", "int")], "dwarf-lsda", 0x1000, 0)])
    assert f"catch (int) -> [0x4000]({LINK}0x4000)" in clean


def test_render_text():
    text = render_text(_regions(), title="Title", stats={"LSDAs": 1, "applied tags": 4}, errors=["oops"],
                       name_of={0x1000: "kat_seh"}.get, notes=["a note"], problem_count=3)  # fmt: skip
    lines = text.splitlines()
    assert lines[:4] == ["Title", "=====", "3 protected region(s) in 1 function(s)", "note: a note"]
    assert "  LSDAs: 1" in lines and "  applied tags: 4" in lines and "3 problem(s), showing the first 1:" in lines
    assert "kat_seh @ 0x1000:" in lines and "no owning function:" in lines
    assert "  x64 SEH (__C_specific_handler): 0x1010-0x1020 (scope #0): __except (filter 0x2000) -> 0x1030" in lines
    assert "... 2 more region(s)" in render_text(_regions(), max_rows=1)
    assert render_text([], summary="nothing").splitlines()[2] == "nothing"


def test_render_csv_and_json():
    import csv
    import io
    import json

    from exception_flow.core.report import address_link, render_csv, render_json

    rows = list(csv.reader(io.StringIO(render_csv(_regions() + [TryRegion(1, 2, [], "x64-seh")], {0x1000: "kat_seh"}.get))))
    assert rows[0][:5] == ["function", "function_name", "start", "end", "source"]
    assert rows[1][:9] == ["0x1000", "kat_seh", "0x1010", "0x1020", "x64-seh", "scope #0", "", "except", "0x1030"]
    assert rows[2][9] == "a|b`c" and rows[3][7] == "catch_all" and len(rows) == 6 and rows[5][7] == ""
    decoded = json.loads(render_json(_regions(), {"stats": {"a": 1}}))
    assert decoded["summary"] == {"stats": {"a": 1}} and len(decoded["regions"]) == 3
    assert decoded["regions"][0]["handlers"][0]["filter_addr"] == 0x2000
    assert json.loads(render_json([]))["summary"] == {}
    assert address_link(0x401000) == "[0x401000](binaryninja://?expr=0x401000)"


def test_render_csv_quotes_bare_carriage_returns():
    """A name from the binary may hold a bare CR: the row must still read back as one row (Python 3.10 too)."""
    import csv
    import io

    from exception_flow.core.report import render_csv

    region = TryRegion(0x1010, 0x1020, [Handler(0x1030, "catch", "Ev\ril")], "msvc-fh4", 0x1000, 1)
    text = render_csv([region], {0x1000: "fn\rx"}.get)
    rows = list(csv.reader(io.StringIO(text, newline="")))
    assert len(rows) == 2  # the header and one row
    assert rows[1][1] == "fn\rx" and rows[1][9] == "Ev\ril" and rows[1][12] == region.handlers[0].describe()
    plain = render_csv([TryRegion(0x1010, 0x1020, [Handler(0x1030, "catch", "int")], "msvc-fh4", 0x1000, 1)])
    assert '"' not in plain  # rows without line breaks keep the minimal quoting


def test_render_csv_neutralises_formula_cells():
    """Names from the binary starting with = + - @ TAB CR must not reach a cell as a live formula."""
    import csv
    import io

    from exception_flow.core.report import render_csv

    region = TryRegion(0x1010, 0x1020, [Handler(0x1030, "catch", '=HYPERLINK("http://x","y")')], "msvc-fh4", 0x1000, 1)
    for lead in ("=", "+", "-", "@", "\t", "\r"):
        rows = list(csv.reader(io.StringIO(render_csv([region], {0x1000: lead + "cmd|x"}.get), newline="")))
        assert rows[1][1] == "'" + lead + "cmd|x"
    assert rows[1][9] == "'=HYPERLINK(\"http://x\",\"y\")"
    assert all(not cell.startswith(("=", "+", "-", "@", "\t", "\r")) for cell in rows[1])
    plain = list(csv.reader(io.StringIO(render_csv([TryRegion(0x1010, 0x1020, [Handler(0x1030, "catch", "int")], "msvc-fh4", 0x1000, 1)], {0x1000: "main"}.get))))
    assert plain[1][1] == "main" and plain[1][9] == "int"  # ordinary names are unchanged


def test_render_structure():
    assert render_structure("UNWIND_INFO at 0x10", ["a", "b ``` c"]) == "# UNWIND_INFO at 0x10\n\n```\na\nb ''' c\n```\n"



def test_row_limits_inside_one_function():
    regions = [TryRegion(0x1000 + i, 0x1010, [Handler(0x2000, "finally")], "x64-seh", 0x1000, i) for i in range(3)]
    markdown = render_markdown(regions, max_rows=2)
    assert markdown.count("| scope #") == 2 and "*1 more region(s) not shown" in markdown
    text = render_text(regions, max_rows=2)
    assert text.count("scope #") == 2 and "... 1 more region(s)" in text


def test_describe_remaining_variants():
    from exception_flow.core.arm64_unwind import Arm64XData
    from exception_flow.core.cxx_eh import FuncInfo

    plain = describe_funcinfo(FuncInfo(3, 0x19930520, 0, [], [], [], x64=False))
    assert plain[0] == "FuncInfo at 0x0, magic 0x19930520, x86" and not any(line.startswith("EH flags") for line in plain)
    bare = describe_funcinfo(FuncInfo(4, 0, 0, [], [], [], header=0))
    assert bare[0] == "FuncInfo4 at 0x0, header 0x00, function start 0x0" and len(bare) == 2
    xdata = Arm64XData(0, 0x10, 0, False, False, 0, 0, (), b"")
    assert xdata.describe() == ["function length 0x10, version 0, no exception data, 0 code word(s)", "0 epilog scope(s)"]


# --------------------------------------------------------------- size caps


def test_described_tables_are_capped():
    from exception_flow.core.cxx_eh import FuncInfo, HandlerType, IPStateEntry, TryBlockMap, UnwindMapEntry
    from exception_flow.core.describe import MAX_DESCRIBED_ENTRIES, MAX_STRUCTURE_LINES

    entries = [IPStateEntry(0x1000 + index, index % 3 - 1) for index in range(100_000)]
    info = FuncInfo(4, 0, 1, [UnwindMapEntry(-1, 0)], [], entries, header=0)
    lines = describe_funcinfo(info, 0x140000000)
    assert len(lines) <= MAX_STRUCTURE_LINES and "100000 IP-to-state entries" in lines
    assert lines[-1] == f"  ... {100_000 - MAX_DESCRIBED_ENTRIES} more IP-to-state entries"
    assert lines[-2] == f"  {0x140000000 + 0x1000 + MAX_DESCRIBED_ENTRIES - 1:#x}: state {(MAX_DESCRIBED_ENTRIES - 1) % 3 - 1}"
    handlers = [HandlerType(0, None, 0, 0x5000 + index) for index in range(0x1000)]
    wide = FuncInfo(4, 0, 0x40000, [UnwindMapEntry(-1, 0)] * 0x40000, [TryBlockMap(0, 0, 0, handlers)] * 600, entries,
                    header=0)  # fmt: skip
    lines = describe_funcinfo(wide)
    assert len(lines) == MAX_STRUCTURE_LINES and lines[-1].startswith("... the rest is not shown")
    assert f"  ... {0x40000 - MAX_DESCRIBED_ENTRIES} more states" in lines
    assert f"    ... {0x1000 - MAX_DESCRIBED_ENTRIES} more catch handlers" in lines
    from exception_flow.core.unwind_x64 import CScopeRecord as Record

    records = describe_c_scope_table([Record(0x10, 0x20, 0x30, 0)] * 300)
    assert records[0] == "300 scope record(s)" and records[-1] == "... 44 more scope records" and len(records) == 258
    levels = describe_scope_entries([ScopeEntry(-1, 0, 5)] * 1000)
    assert levels[0] == "1000 try level(s)" and levels[-1] == "... 744 more try levels" and len(levels) == 258


def test_described_lsdas_are_capped():
    from exception_flow.core.describe import MAX_SPEC_SHOWN, MAX_STRUCTURE_LINES

    sites = [CallSite(index, 1, 2, 1, index, 2) for index in range(20_000)]
    spec = list(range(0x6000, 0x6000 + 1023))
    lsda = LSDA(0, 0, 0xFF, 0x03, 1, sites, [ActionRecord(0, -1, 0)], [0x10] * 600, spec_values=[(-1, spec)])
    lines = describe_lsda(lsda)
    assert len(lines) <= MAX_STRUCTURE_LINES and sum(len(line) for line in lines) < 1 << 20  # was 392 MiB at this size
    specification = "      filter -1: exception specification -1: throw(" + ", ".join(
        f"{value:#x}" for value in spec[:MAX_SPEC_SHOWN]) + f", ... {1023 - MAX_SPEC_SHOWN} more)"  # fmt: skip
    assert lines[3] == specification
    assert "  ... 19744 more call sites" in lines
    assert lines[-1].startswith("  type table: 1=0x10, 2=0x10") and lines[-1].endswith(", ... 344 more")
    chain = [ActionRecord(2 * index, 1, 1, 2 * index + 2) for index in range(299)] + [ActionRecord(598, 1, 0)]
    long = LSDA(0, 0, 0xFF, 0x03, 1, sites[:1], chain, [0x10])
    lines = describe_lsda(long)
    assert lines[-2] == "      ... 44 more actions" and len(lines) == 2 + 1 + 256 + 1 + 1
    twenty = [ActionRecord(2 * index, 1, 1, 2 * index + 2) for index in range(19)] + [ActionRecord(38, 1, 0)]
    crowded = LSDA(0, 0, 0xFF, 0x03, 1, sites[:300], twenty, [0x10])  # 256 call sites x 21 lines each
    lines = describe_lsda(crowded)
    assert len(lines) == MAX_STRUCTURE_LINES and lines[-2] == "      filter 1: catch type 0x10"
    assert lines[-1] == f"... the rest is not shown (a description holds at most {MAX_STRUCTURE_LINES} lines)"
