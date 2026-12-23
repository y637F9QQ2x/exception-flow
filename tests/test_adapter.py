"""bn_adapter against the fake API: PE x64 (FH4, FH3), PE x86 and ELF/Mach-O views."""

from __future__ import annotations

import json
import struct

import binaryninja as bn
import pytest

import ef_views
from ef_synthetic import PARENT_UNWIND
from ef_vectors import (
    FH4_CXX_FRAME_HANDLER4,
    FH4_C_SPECIFIC_HANDLER,
    FH4_KAT_CXX,
    FH4_KAT_SEH,
    IMAGE_BASE_X64,
    X86_KAT_CXX,
    X86_KAT_SEH,
    X86_KAT_SEH_END,
)
from exception_flow import bn_adapter as adapter
from exception_flow.core.errors import ParseError
from exception_flow.core.models import Handler, TryRegion

B = IMAGE_BASE_X64


def kinds(result: adapter.Recovery) -> list[tuple[str, int, int]]:
    return [(r.source, r.start_addr, r.end_addr) for r in result.regions]


# ------------------------------------------------------------------ x64 FH4


def test_collect_pe_x64_fh4():
    view = ef_views.pe_x64_fh4()
    result = adapter.collect(view)
    assert result.errors == [] and not result.cancelled
    assert kinds(result) == [
        ("msvc-fh4", B + 0x1203, B + 0x121E),
        ("x64-seh", B + 0x123D, B + 0x1243),
        ("x64-seh", B + 0x123D, B + 0x124B),
        ("x64-seh", B + 0x1259, B + 0x1263),
    ]
    cxx = result.regions[0]
    assert cxx.function_addr == B + FH4_KAT_CXX and cxx.state == 1
    assert [h.describe() for h in cxx.handlers] == [
        "catch (const class std::runtime_error &) -> 0x1400184c6 [object at frame+0x28; resumes at 0x1400011c7]",
        "catch (int) -> 0x1400184a8 [object at frame+0x24; resumes at 0x1400011af]",
        "catch (...) -> 0x1400184a8 [resumes at 0x1400011a8]",
    ]
    assert all(r.function_addr == B + FH4_KAT_SEH for r in result.regions[1:])
    assert result.stats == {"runtime functions": 2, "functions with handlers": 2, "handler routines": 2,
                            "handler routines identified by name": 2, "regions": 4}  # fmt: skip
    assert result.notes == [] and result.unrecognised == []


def test_apply_annotates_creates_funclets_and_stores():
    view = ef_views.pe_x64_fh4()
    view.set_comment_at(B + 0x123D, "user note")
    result = adapter.collect(view)
    applied = adapter.apply_recovery(view, result)
    assert applied == {"comments": 9, "tags": 9, "functions": 4, "names": 4, "code refs": 6, "stale comments removed": 0}
    # the four funclets; the __except blocks are inside kat_seh, which the fixture analysed completely
    assert sorted(view.created_functions) == [B + 0x184A8, B + 0x184C6, B + 0x184FE, B + 0x18511]
    assert view.get_symbol_at(B + 0x18511).name == "__except_filter@kat_seh"
    assert view.get_symbol_at(B + 0x184FE).name == "__finally@kat_seh"
    assert view.get_symbol_at(B + 0x184C6).name == "catch$std::runtime_error@kat_cxx"
    assert view.get_symbol_at(B + 0x184A8).name == "catch$int@kat_cxx"
    assert view.analysis_updates == 1 and view.transactions == 1
    comment = view.get_comment_at(B + 0x123D).splitlines()
    assert comment[0] == "user note"
    assert comment[1] == "[exception-flow] try (scope #0) 0x14000123d-0x140001243: __finally -> 0x1400184fe"
    assert comment[2].startswith("[exception-flow] try (scope #1) 0x14000123d-0x14000124b: __except (filter 0x140018511)")
    assert view.get_comment_at(B + 0x18511) == "[exception-flow] SEH filter for 0x14000123d-0x14000124b"
    assert view.get_comment_at(B + 0x184A8).splitlines() == [
        "[exception-flow] catch (int) for 0x140001203-0x14000121e",
        "[exception-flow] catch (...) for 0x140001203-0x14000121e",
    ]
    kat_seh = view.get_function_at(B + FH4_KAT_SEH)
    assert (B + 0x123D, B + 0x184FE) in kat_seh.user_code_refs and (B + 0x123D, B + 0x18511) in kat_seh.user_code_refs
    assert (B + 0x123D, adapter.TAG_TRY, "try 0x14000123d-0x140001243") in kat_seh.address_tags
    assert set(view.tag_types) == {adapter.TAG_TRY, adapter.TAG_HANDLER, adapter.TAG_FILTER}
    stored = adapter.load_recovery(view)
    assert stored is not None and stored.regions == result.regions and stored.stats == result.stats
    assert stored.stats["applied comments"] == 9
    again = adapter.apply_recovery(view, adapter.collect(view))
    assert again["comments"] == 0 and again["functions"] == 0 and again["names"] == 0  # idempotent
    assert again["tags"] == 9 and len(kat_seh.address_tags) == len(set(kat_seh.address_tags))  # tags replaced, not doubled
    assert view.get_comment_at(B + 0x123D).count("[exception-flow]") == 2
    record = json.loads(view.query_metadata(adapter.METADATA_APPLIED))
    assert len(record["functions"]) == 4 and len(record["symbols"]) == 4  # still known, so they can be removed


def test_apply_respects_options_and_skips_data():
    view = ef_views.pe_x64_fh4()
    result = adapter.collect(view)
    off = adapter.Options(define_functions=False, add_comments=False, add_tags=False, link_handlers=False)
    assert adapter.apply_recovery(view, result, off) == {
        "comments": 0, "tags": 0, "functions": 0, "names": 0, "code refs": 0, "stale comments removed": 0,
    }  # fmt: skip
    assert view.comments == {} and adapter.METADATA_REGIONS in view.metadata_store and view.data_tags == []
    data_only = TryRegion(B + 0x1000, B + 0x1010, [Handler(B + 0x19000, "finally")], "x64-seh")
    assert adapter.apply_recovery(view, adapter.Recovery([data_only]), adapter.Options(add_comments=False))["functions"] == 0


def test_remove_comments_keeps_user_text():
    view = ef_views.pe_x64_fh4()
    view.set_comment_at(B + 0x123D, "user note")
    result = adapter.collect(view)
    adapter.apply_recovery(view, result)
    assert adapter.remove_comments(view, result.regions) == 9
    assert view.comments == {B + 0x123D: "user note"}
    assert adapter.remove_comments(view, result.regions) == 0


def test_handler_names_through_thunks():
    view = ef_views.pe_x64_fh4(symbols=False)
    slot = B + 0x26F00
    view.write(B + FH4_CXX_FRAME_HANDLER4, b"\xff\x25" + struct.pack("<i", slot - (B + FH4_CXX_FRAME_HANDLER4 + 6)))
    view.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, slot, "__imp___CxxFrameHandler4"))
    target = B + 0x3000
    view.write(B + FH4_C_SPECIFIC_HANDLER, b"\xe9" + struct.pack("<i", target - (B + FH4_C_SPECIFIC_HANDLER + 5)))
    view.write(target, b"\xff\x25" + struct.pack("<i", 0x1000))  # jmp [slot2]
    slot2 = target + 6 + 0x1000
    view.write(slot2, struct.pack("<Q", B + 0x3100))  # the slot holds the routine's address
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, B + 0x3100, "__C_specific_handler"))
    result = adapter.collect(view)
    assert [r.source for r in result.regions] == ["msvc-fh4", "x64-seh", "x64-seh", "x64-seh"]


def test_unnamed_handlers_are_identified_by_their_tables():
    view = ef_views.pe_x64_fh4(symbols=False)
    result = adapter.collect(view)
    assert [r.source for r in result.regions] == ["msvc-fh4", "x64-seh", "x64-seh", "x64-seh"]
    assert result.stats["handler routines identified by structure"] == 2 and "unrecognised handlers" not in result.stats


def test_unknown_handlers_are_counted_and_listed():
    view = ef_views.pe_x64_fh4(symbols=False)
    view.write(B + 0x22024, b"\x00\x00\x01\x00")  # the scope table count becomes absurd
    view.write(B + 0x22074, b"\x80")  # FuncInfo4 header with the reserved bit
    result = adapter.collect(view)
    assert result.regions == [] and result.stats["unrecognised handlers"] == 2
    assert result.stats["unrecognised handler routines"] == 2
    assert result.unrecognised == [B + FH4_C_SPECIFIC_HANDLER, B + FH4_CXX_FRAME_HANDLER4]
    (note,) = result.notes
    assert note.startswith("2 handler routine(s) could not be identified") and "0x140001fb0, 0x140002f90" in note
    assert "name it (or load the PDB)" in note


def test_gs_only_handlers_and_bad_handler_data():
    view = ef_views.pe_x64_fh4()
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, B + FH4_C_SPECIFIC_HANDLER, "__GSHandlerCheck"))
    view.write(B + 0x22074, b"\x80")  # FuncInfo4 header with the reserved bit
    result = adapter.collect(view)
    assert result.regions == [] and result.stats["GS-only handlers"] == 1
    assert result.errors == ["handler data of 0x140001150: FuncInfo4 header 0x80 has the reserved bit set (at 0x140022074)"]


def test_corrupt_unwind_info_is_reported_and_skipped():
    view = ef_views.pe_x64_fh4()
    view.write(B + 0x22060, b"\x07")  # version 7
    result = adapter.collect(view)
    assert [r.source for r in result.regions] == ["x64-seh"] * 3
    assert result.errors == ["RUNTIME_FUNCTION 0x140001150: unsupported UNWIND_INFO version 7 (at 0x140022060)"]
    assert result.stats["problems"] == 1


def test_missing_pdata_and_oversized_images():
    view = ef_views.pe_x64_fh4()
    view._sections.pop(".pdata")
    missing = adapter.collect(view)
    assert missing.errors == [] and missing.notes[0].startswith("This x86_64 PE has no exception directory and no .pdata")
    result = adapter.collect(ef_views.pe_x64_fh4(), adapter.Options(max_image_bytes=0x1000))
    assert result.errors[0] == ("x86_64 unwind data: the image is 0x28000 bytes, above the 0x1000 bytes limit "
                                "(Settings > Exception Flow > Maximum Image Size)")  # fmt: skip
    big = adapter.collect(ef_views.pe_x64_fh4(), adapter.Options(max_image_bytes=1 << 20))
    assert big.errors == [] and len(big.regions) == 4
    empty = bn.FakeBinaryView(b"", segments=[], view_type="PE", arch=ef_views.X64, sections=[bn.FakeSection(".pdata", 0, 0)])
    assert adapter.collect(empty).errors == ["x86_64 unwind data: the view has no segments"]
    below = bn.FakeBinaryView(bytes(16), start=0x1000, view_type="PE", arch=ef_views.X64, image_base=0x9000,
                              sections=[bn.FakeSection(".pdata", 0x1000, 0)])  # fmt: skip
    assert "below its image base" in adapter.collect(below).errors[0]


def test_cancellation():
    progress = adapter.Progress(lambda text: None, lambda: True)
    result = adapter.collect(ef_views.pe_x64_fh4(), progress=progress)
    assert result.cancelled and result.regions == []
    texts: list[str] = []
    adapter.collect(ef_views.pe_x64_fh4(), progress=adapter.Progress(texts.append))
    assert texts == ["Exception Flow: reading the image...", "Exception Flow: unwind info 0/2"]
    assert not adapter.Progress().cancelled


# ------------------------------------------------------------------ x64 FH3


def test_collect_pe_x64_fh3():
    result = adapter.collect(ef_views.pe_x64_fh3())
    assert result.errors == []
    assert kinds(result)[0] == ("msvc-fh3", B + 0x120B, B + 0x1226)
    assert [r.source for r in result.regions] == ["msvc-fh3", "x64-seh", "x64-seh", "x64-seh"]


def test_fh3_and_seh_found_without_symbols():
    result = adapter.collect(ef_views.pe_x64_fh3(symbols=False))
    assert [r.source for r in result.regions] == ["msvc-fh3", "x64-seh", "x64-seh", "x64-seh"]
    assert result.stats["handler routines identified by structure"] == 2


# ----------------------------------------------------------------------- x86


def test_collect_pe_x86():
    view = ef_views.pe_x86()
    result = adapter.collect(view)
    assert result.errors == []
    assert [(r.source, r.start_addr, r.end_addr, r.state, r.approximate) for r in result.regions] == [
        ("msvc-fh3", X86_KAT_CXX, X86_KAT_SEH, 1, True),  # no basic blocks: whole function, flagged
        ("x86-eh4", X86_KAT_SEH, X86_KAT_SEH_END, 0, True),
        ("x86-eh4", X86_KAT_SEH, X86_KAT_SEH_END, 1, True),
        ("x86-eh4", X86_KAT_SEH, X86_KAT_SEH_END, 2, True),
    ]
    assert [h.describe() for h in result.regions[0].handlers] == [
        "catch (const class std::runtime_error &) -> 0x401163 [object at frame-0x20]",
        "catch (int) -> 0x401183 [object at frame-0x24]",
        "catch (...) -> 0x40118e",
    ]
    assert result.regions[2].handlers == [Handler(0x40122A, "finally")]
    assert result.stats["x86 handler routines"] == 3
    assert result.notes == ["4 x86 region(s) cover their whole function: the tables store no ranges and the try-level "
                            "stores in the code could not be followed (let analysis finish, then run Recover again)."]  # fmt: skip
    applied = adapter.apply_recovery(view, result, adapter.Options(link_handlers=False))
    assert sorted(view.created_functions) == [0x401163, 0x401183, 0x40118E] and applied["functions"] == 3


def test_x86_problems_are_reported():
    view = ef_views.pe_x86()
    view._functions.clear()  # nothing is analysed
    result = adapter.collect(view)
    assert result.errors == ["FuncInfo 0x41b100: no function registers the handler stub at 0x414ab8"]
    assert [r.start_addr for r in result.regions] == [0x4011FF] * 3 and result.stats["unattributed scope tables"] == 1
    assert all(r.unattributed and r.function_addr is None for r in result.regions)
    assert result.regions[0].describe().startswith("table used at 0x4011ff (level 0): ")
    view = ef_views.pe_x86()
    view.write(0x41B098 + 16, struct.pack("<iII", 5, 0, 0))  # first scope record is invalid
    view.write(0x41B100, b"\x00\x00\x00\x00")  # FuncInfo magic destroyed
    result = adapter.collect(view)
    assert result.errors == [  # in site order: kat_seh's prolog comes first
        "scope table 0x41b098: no plausible entries",
        "cxx3 table 0x41b100 (used at 0x414ab8): FuncInfo magic 0x00000000 is not 0x19930520-0x19930522 (at 0x41b100)",
    ]


def test_x86_without_handler_symbols_and_with_import_thunks():
    view = ef_views.pe_x86()
    view._symbols.clear()
    stripped = adapter.collect(view)
    assert [r.source for r in stripped.regions] == ["msvc-fh3"]  # the FuncInfo is found by its magic number alone
    assert stripped.stats["x86 handler routines"] == 0
    # __SEH_prolog4 begins "push offset _except_handler4; push fs:[0]": found by its code, the table kind by its layout
    view.write(0x401380, b"\x68" + struct.pack("<I", 0x4025F0) + bytes.fromhex("64ff3500000000"))
    stripped = adapter.collect(view)
    assert [r.source for r in stripped.regions] == ["msvc-fh3", "x86-eh4", "x86-eh4", "x86-eh4"]
    view = ef_views.pe_x86()
    view._symbols.pop(0x401380)  # __SEH_prolog4
    slot = 0x415100
    thunk = 0x401380  # make __SEH_prolog4 a thunk "jmp [slot]" to an imported routine
    view.write(thunk, b"\xff\x25" + struct.pack("<I", slot))
    view.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, slot, "__imp___SEH_prolog4"))
    view.add_code_ref(thunk, slot)
    view.add_code_ref(0x401000, slot)  # an unrelated reference that is not a thunk
    result = adapter.collect(view)
    assert [r.source for r in result.regions].count("x86-eh4") == 3


def test_x86_cancellation():
    result = adapter.collect(ef_views.pe_x86(), progress=adapter.Progress(None, lambda: True))
    assert result.cancelled and result.regions == []


# ----------------------------------------------------------------- DWARF


def test_collect_elf():
    view = ef_views.elf_x64()
    result = adapter.collect(view)
    assert [(r.start_addr, r.end_addr, r.state) for r in result.regions] == [
        (ef_views.FUNC + 0x10, ef_views.FUNC + 0x1A, 1),
        (ef_views.FUNC + 0x28, ef_views.FUNC + 0x2C, 3),
    ]
    pad = ef_views.FUNC + 0x30
    assert result.regions[0].handlers == [
        Handler(pad, "catch", "int"),  # through DW.ref._ZTIi -> _ZTIi ("typeinfo for int")
        Handler(pad, "catch", "std::exception"),  # unrelocated slot: the DW.ref symbol, demangled
        Handler(pad, "catch_all"),
    ]
    assert result.regions[1].handlers == [Handler(ef_views.FUNC + 0x58, "exception_spec", spec_types=("int",))]
    assert result.stats == {"FDEs": 3, "LSDAs": 2, "problems": 1, "regions": 2}
    assert result.errors == ["LSDA 0x402180 of 0x401300: the call-site encoding cannot be omit (at 0x402180)"]
    assert result.notes == ["DWARF pointer bases: textrel 0x401000 (.text), datarel 0x404800 (.got)."]
    with_cleanups = adapter.collect(view, adapter.Options(include_cleanups=True))
    assert [r.state for r in with_cleanups.regions] == [1, 2, 3]
    assert adapter.apply_recovery(view, result, adapter.Options(link_handlers=False))["functions"] == 0  # pads stay inside


def test_collect_macho_names_and_windows():
    view = ef_views.elf_x64(section_names=("__eh_frame", "__gcc_except_tab"), view_type="Mach-O")
    assert len(adapter.collect(view).regions) == 2
    view = ef_views.elf_x64()
    view._sections.pop(".gcc_except_table")  # the LSDA is then read through a bounded window
    assert len(adapter.collect(view).regions) == 2


def test_eh_frame_record_errors_and_cancellation():
    view = ef_views.elf_x64()
    view.write(ef_views.EH_FRAME + 4 + 4, b"\x02")  # first CIE: version 2
    result = adapter.collect(view)
    assert result.errors == [
        ".eh_frame record at 0x402000: bad CIE at 0x0: unsupported CIE version 2",
        ".eh_frame record at 0x402020: bad CIE at 0x0: unsupported CIE version 2",
        ".eh_frame record at 0x402035: bad CIE at 0x0: unsupported CIE version 2",
    ]
    assert result.regions == []  # both FDEs with LSDAs used that CIE
    assert adapter.collect(ef_views.elf_x64(), progress=adapter.Progress(None, lambda: True)).cancelled


def test_eh_frame_record_cap_keeps_the_records_read(monkeypatch):
    """More .eh_frame records than the cap: the first ones are kept and the cap is noted, nothing is lost."""
    monkeypatch.setattr(adapter.eh_frame, "MAX_RECORDS", 2)
    result = adapter.collect(ef_views.elf_x64())
    assert not any("more than" in error for error in result.errors)
    assert any("Only the first 2 .eh_frame records were examined" in note for note in result.notes)


def test_one_failing_dwarf_collector_does_not_skip_the_others(monkeypatch):
    calls: list[str] = []

    def broken(*_args):
        raise adapter.ParseError(".eh_frame has more than 1048576 records", 0)

    monkeypatch.setattr(adapter, "_collect_eh_frame", broken)
    monkeypatch.setattr(adapter, "_collect_compact_unwind", lambda *_args: calls.append("compact"))
    monkeypatch.setattr(adapter, "_collect_arm_ehabi", lambda *_args: calls.append("arm"))
    result = adapter.collect(ef_views.elf_x64())
    assert calls == ["compact", "arm"]
    assert result.errors == [".eh_frame: .eh_frame has more than 1048576 records (at offset 0x0)"]


def test_eh_frame_problems_are_counted_but_bounded(monkeypatch):
    monkeypatch.setattr(adapter, "MAX_ERRORS", 1)
    view = ef_views.elf_x64()
    view.write(ef_views.EH_FRAME + 4 + 4, b"\x02")  # three records that use a bad CIE
    result = adapter.collect(view)
    assert result.errors == [".eh_frame record at 0x402000: bad CIE at 0x0: unsupported CIE version 2"]
    assert result.stats["problems"] == 3


def _parse_spy(monkeypatch) -> list[dict]:
    """Record the keyword arguments of every .eh_frame section and FDE-list parse the adapter makes."""
    calls: list[dict] = []
    section, fdes = adapter.eh_frame.parse_eh_frame_section, adapter.eh_frame.parse_fdes

    def spy_section(*args, **kwargs):
        calls.append({"parse": "section", **kwargs})
        return section(*args, **kwargs)

    def spy_fdes(*args, **kwargs):
        calls.append({"parse": "fdes", **kwargs})
        return fdes(*args, **kwargs)

    monkeypatch.setattr(adapter.eh_frame, "parse_eh_frame_section", spy_section)
    monkeypatch.setattr(adapter.eh_frame, "parse_fdes", spy_fdes)
    return calls


def test_function_metadata_eh_frame_record_cap_and_bounded_problems(monkeypatch):
    """Show Exception Metadata: more .eh_frame records than the cap are scanned up to the cap, not a failure,
    and no parse keeps one error object per bad record or listed offset."""
    calls = _parse_spy(monkeypatch)
    elf = ef_views.elf_x64()
    plain = adapter.describe_function(elf, elf.get_function_at(ef_views.FUNC))[1]
    assert plain[0] == "FDE at 0x402020: 0x401130-0x401190" and not any("limit" in line for line in plain)
    assert calls and all(call["on_error"] is not None for call in calls)
    assert all(call["cap_records"] for call in calls if call["parse"] == "section")
    monkeypatch.setattr(adapter.eh_frame, "MAX_RECORDS", 2)  # the CIE and the function's FDE
    lines = adapter.describe_function(elf, elf.get_function_at(ef_views.FUNC))[1]
    assert lines == [".eh_frame: only the first 2 records were scanned (limit)", ""] + plain
    monkeypatch.setattr(adapter.eh_frame, "MAX_RECORDS", 1)  # the CIE only: no FDE, and no lookup table
    assert adapter.describe_function(elf, elf.get_function_at(ef_views.FUNC))[1] == [
        ".eh_frame: only the first 1 records were scanned (limit)"
    ]
    hdr = ef_views.elf_without_sections()  # the lookup table still finds the FDE past the cap
    lines = adapter.describe_function(hdr, hdr.get_function_at(ef_views.FUNC))[1]
    assert lines[0] == ".eh_frame: only the first 1 records were scanned (limit)"
    assert "FDE at 0x402020: 0x401130-0x401190" in lines
    monkeypatch.setattr(adapter.eh_frame, "MAX_RECORDS", 1 << 20)
    broken_fde = ef_views.elf_without_sections(corrupt=True)
    broken = broken_fde.define_function(ef_views.BAD_FUNC, ef_views.BAD_FUNC + 0x10, "bad")
    calls.clear()  # the fixture parses the section itself
    assert adapter.describe_function(broken_fde, broken)[1][0].startswith("FDE 0x402035 (listed in .eh_frame_hdr): truncated")
    assert [call["parse"] for call in calls] == ["section", "fdes"] and all(call["on_error"] for call in calls)
    monkeypatch.setattr(adapter, "MAX_ERRORS", 0)  # the problems past the first MAX_ERRORS are only counted
    assert adapter.describe_function(broken_fde, broken)[1] == ["... 1 more FDEs listed in .eh_frame_hdr could not be read (limit)"]


def test_parse_here_lsda_eh_frame_record_cap(monkeypatch):
    """Parse Here > LSDA: the FDE search stops at the record cap instead of failing, and keeps no errors."""
    calls = _parse_spy(monkeypatch)
    elf = ef_views.elf_x64()
    assert adapter._lsda_function(elf, ef_views.EXCEPT_TABLE, adapter.Options()) == (ef_views.FUNC, False)
    assert calls[-1]["on_error"] is not None and calls[-1]["cap_records"]
    assert adapter._lsda_function(elf, ef_views.BAD_LSDA, adapter.Options()) == (ef_views.BAD_FUNC, False)
    assert adapter._lsda_function(elf, 0x402300, adapter.Options()) == (None, False)  # no FDE points there
    monkeypatch.setattr(adapter.eh_frame, "MAX_RECORDS", 2)  # the FDE is the second record: still found
    assert adapter._lsda_function(elf, ef_views.EXCEPT_TABLE, adapter.Options()) == (ef_views.FUNC, False)
    monkeypatch.setattr(adapter.eh_frame, "MAX_RECORDS", 1)
    assert adapter._lsda_function(elf, ef_views.EXCEPT_TABLE, adapter.Options()) == (None, True)
    lines = adapter.describe_at(elf, ef_views.EXCEPT_TABLE, "lsda")[1]
    assert lines[0] == ("no FDE among the first 1 .eh_frame records (limit) points at this LSDA: call-site offsets are "
                        "shown from 0")  # fmt: skip
    assert lines[1].startswith("LSDA at 0x402100: region start 0x0")


def test_section_cache_holds_a_bounded_total():
    """Many sections, each under the per-read limit: the cache keeps at most twice `limit` bytes of them."""
    assert adapter.SECTION_CACHE_BUDGET == 2
    view = bn.FakeBinaryView(bytes(range(256)) * 64, start=0x10000)
    for index in range(8):
        view.add_section(bn.FakeSection(f".s{index}", 0x10000 + 0x800 * index, 0x800))
    windows = adapter._SectionCache(view, limit=0x1000)
    for index in range(8):
        start, data = windows.window(0x10000 + 0x800 * index + 4)
        assert start == 0x10000 + 0x800 * index and data == view.read(start, 0x800)
    assert windows.held <= 0x2000 and sum(len(data) for _, data in windows.cache.values()) == windows.held
    assert sorted(windows.cache) == [0x12000, 0x12800, 0x13000, 0x13800]  # the four most recently used
    assert windows.window(0x12000) == (0x12000, view.read(0x12000, 0x800))  # a hit refreshes it
    assert windows.window(0x10010) == (0x10000, view.read(0x10000, 0x800))  # a dropped one is read again
    assert sorted(windows.cache) == [0x10000, 0x12000, 0x13000, 0x13800] and windows.held == 0x2000


def test_section_cache_reads_two_large_sections_used_in_turn_once(monkeypatch):
    """Two sections, each under the limit but together over it, used alternately: each is read only once."""
    view = bn.FakeBinaryView(bytes(range(256)) * 64, start=0x10000)
    view.add_section(bn.FakeSection(".a", 0x10000, 0xC00))
    view.add_section(bn.FakeSection(".b", 0x11000, 0xC00))
    reads: list[int] = []
    real = adapter._read
    monkeypatch.setattr(adapter, "_read", lambda bv, addr, size: reads.append(addr) or real(bv, addr, size))
    windows = adapter._SectionCache(view, limit=0x1000)
    for _ in range(5):
        assert windows.window(0x10010) == (0x10000, view.read(0x10000, 0xC00))
        assert windows.window(0x11010) == (0x11000, view.read(0x11000, 0xC00))
    assert reads == [0x10000, 0x11000] and windows.held == 0x1800


def test_unsupported_views():
    raw = bn.FakeBinaryView(bytes(16))
    result = adapter.collect(raw)
    assert result.errors == ["nothing to recover in a Raw view for no architecture"] and result.regions == []
    assert not adapter.supported(raw) and adapter.supported(ef_views.elf_x64()) and adapter.supported(ef_views.pe_x86())
    assert not adapter.supported(object())
    assert not adapter.is_pe(object()) and not adapter.has_eh_frame(object())


# ---------------------------------------------------------- stored results


def test_load_recovery_variants():
    view = ef_views.pe_x64_fh4()
    assert adapter.load_recovery(view) is None
    view.store_metadata(adapter.METADATA_REGIONS, "[]")
    assert adapter.load_recovery(view).regions == []  # no summary stored
    view.store_metadata(adapter.METADATA_SUMMARY, json.dumps({"stats": {"a": 1, "b": "x", "c": True}, "errors": ["e"] * 300}))
    loaded = adapter.load_recovery(view)
    assert loaded.stats == {"a": 1} and len(loaded.errors) == adapter.MAX_ERRORS
    view.store_metadata(adapter.METADATA_SUMMARY, "[1]")
    assert adapter.load_recovery(view).stats == {}
    view.store_metadata(adapter.METADATA_SUMMARY, "not json")
    assert adapter.load_recovery(view).errors == []
    view.store_metadata(adapter.METADATA_REGIONS, "[{\"bad\": 1}]")
    with pytest.raises(ParseError):
        adapter.load_recovery(view)


def test_store_truncates_huge_results(monkeypatch):
    monkeypatch.setattr(adapter, "MAX_STORED_REGIONS", 1)
    view = ef_views.pe_x64_fh4()
    adapter.store_recovery(view, adapter.collect(view))
    summary = json.loads(view.query_metadata(adapter.METADATA_SUMMARY))
    assert summary["truncated"] is True and len(json.loads(view.query_metadata(adapter.METADATA_REGIONS))) == 1


def test_errors_are_capped():
    result = adapter.Recovery()
    for index in range(adapter.MAX_ERRORS + 5):
        result.error(f"e{index}")
    assert len(result.errors) == adapter.MAX_ERRORS and result.stats["problems"] == adapter.MAX_ERRORS + 5


def test_notes_keep_room_for_limits_and_count_the_rest():
    result = adapter.Recovery()
    for index in range(adapter.MAX_NOTES):
        result.note(f"n{index}")
    result.note("n0")  # a repeat is not counted
    assert len(result.notes) == adapter.MAX_NOTES and result.notes_dropped == 0
    result.note("late")
    result.note("later")
    assert result.notes[-1] == "2 further note(s) not shown." and result.notes_dropped == 2
    assert result.is_warning(result.notes[-1]) and not result.is_warning("n0")
    result.capped("code references", 50_000)  # a limit is still kept, before the "not shown" line
    assert result.notes[-2:] == ["Only the first 50000 code references were examined (limit).", "2 further note(s) not shown."]
    assert result.is_warning(result.notes[-2]) and result.stats["code references limit reached"] == 1
    result.note("again", warn=False)
    assert result.notes[-1] == "3 further note(s) not shown." and len(result.notes) == adapter.MAX_NOTES + 2
    for index in range(adapter.MAX_NOTES + 3):
        result.note(f"cap {index}", warn=True)
    assert len(result.notes) == 2 * adapter.MAX_NOTES + 1  # limits have MAX_NOTES places of their own
    assert result.notes[-1] == "7 further note(s) not shown." and result.notes_dropped == 7  # 39 of the 43 fit
    fresh = adapter.Recovery()
    for index in range(adapter.MAX_NOTES):
        fresh.note(f"n{index}")
    fresh.capped("tags", 10, 12)  # no note was dropped yet: the limit is appended
    assert fresh.notes[-1] == "Only the first 10 tags of 12 were examined (limit)." and fresh.notes_dropped == 0


def test_a_repeated_dropped_note_is_counted_once():
    result = adapter.Recovery()
    for index in range(adapter.MAX_NOTES):
        result.note(f"n{index}")
    for _ in range(5):
        result.note("late")
    assert result.notes_dropped == 1 and result.notes[-1] == "1 further note(s) not shown."
    assert len(result.notes) == adapter.MAX_NOTES + 1
    result.note("later")
    assert result.notes_dropped == 2 and result.notes[-1] == "2 further note(s) not shown."


def test_a_note_repeated_with_warn_becomes_a_warning():
    result = adapter.Recovery()
    result.note("x")
    assert not result.is_warning("x")
    result.note("x", warn=True)
    assert result.is_warning("x") and result.notes == ["x"]


def test_limit_notes_recorded_first_leave_room_for_ordinary_notes():
    result = adapter.Recovery()
    for index in range(adapter.MAX_NOTES + 5):
        result.note(f"cap {index}", warn=True)
    assert result.notes_dropped == 5 and len(result.notes) == adapter.MAX_NOTES + 1
    for index in range(adapter.MAX_NOTES):
        result.note(f"n{index}", explains=index == 0)
    assert result.notes_dropped == 5 and len(result.notes) == 2 * adapter.MAX_NOTES + 1
    assert result.notes[adapter.MAX_NOTES : 2 * adapter.MAX_NOTES] == [f"n{index}" for index in range(adapter.MAX_NOTES)]
    assert result.explained is True and result.notes[-1] == "5 further note(s) not shown."
    result.note("one too many")
    assert result.notes_dropped == 6 and len(result.notes) == 2 * adapter.MAX_NOTES + 1


def test_dropped_regions_and_stored_notes_are_warnings(monkeypatch):
    monkeypatch.setattr(adapter, "MAX_COLLECTED_REGIONS", 2)
    result = adapter.Recovery()
    result.add([TryRegion(0x401000, 0x401010, [Handler(0x401100, "finally")], "x64-seh")] * 3)
    note = "Only the first 2 regions were collected; the rest were dropped."
    assert result.notes == [note] and result.is_warning(note)
    view = ef_views.pe_x64_fh4()
    stored = adapter.Recovery(regions=[])
    for index in range(adapter.MAX_NOTES + 2):
        stored.note(f"n{index}")
    for index in range(3):
        stored.note(f"cap {index}", warn=True)
    adapter.store_recovery(view, stored)
    loaded = adapter.load_recovery(view)
    assert loaded.notes == stored.notes and loaded.notes_dropped == 2 and len(loaded.notes) == adapter.MAX_NOTES + 4
    loaded.note("one more")  # the "not shown" line read back keeps counting
    assert loaded.notes[-1] == "3 further note(s) not shown."
    summary = json.loads(view.query_metadata(adapter.METADATA_SUMMARY))
    summary["notes"] = [f"x{index}" for index in range(500)]
    view.store_metadata(adapter.METADATA_SUMMARY, json.dumps(summary))
    assert len(adapter.load_recovery(view).notes) == 2 * adapter.MAX_NOTES + 1  # a corrupt summary stays bounded


def test_comment_line_cap_and_views_without_transactions():
    regions = [TryRegion(0x401000 + i, 0x401100, [Handler(0x401200, "catch", f"T{i}")], "msvc-fh3") for i in range(20)]

    class Plain:
        def __init__(self) -> None:
            self.comments: dict[int, str] = {}
            self.metadata: dict[str, object] = {}

        def get_comment_at(self, addr: int) -> str:
            raise RuntimeError("broken view")

        def set_comment_at(self, addr: int, text: str) -> None:
            self.comments[addr] = text

        def store_metadata(self, key: str, value: object) -> None:
            self.metadata[key] = value

    plain = Plain()
    applied = adapter.apply_recovery(plain, adapter.Recovery(regions), adapter.Options(define_functions=False))
    assert applied["comments"] == 21 and applied["tags"] == 0  # the view cannot tag
    lines = plain.comments[0x401200].splitlines()
    assert len(lines) == adapter.MAX_LINES_PER_COMMENT and lines[-1] == "[exception-flow] ... 5 more"


def test_define_functions_edge_cases():
    view = ef_views.pe_x64_fh4()
    region = TryRegion(B + 0x1000, B + 0x1010, [Handler(B + 0x2000, "finally"), Handler(B + 0x2010, "finally")], "x64-seh")
    view.define_function(B + 0x2000, B + 0x2008)
    assert adapter.apply_recovery(view, adapter.Recovery([region]), adapter.Options(add_comments=False))["functions"] == 1

    class NoMaker(bn.FakeBinaryView):
        create_user_function = None  # type: ignore[assignment]
        add_function = None  # type: ignore[assignment]

    bare = NoMaker(bytes(0x100), start=B + 0x2000)
    assert adapter.apply_recovery(bare, adapter.Recovery([region]), adapter.Options(add_comments=False))["functions"] == 0

    class Failing(bn.FakeBinaryView):
        def get_function_at(self, addr: int, plat: object = None) -> object:
            raise RuntimeError("analysis busy")

    failing = Failing(bytes(0x100), start=B + 0x2000)
    assert adapter.apply_recovery(failing, adapter.Recovery([region]), adapter.Options(add_comments=False))["functions"] == 0


def test_regions_for_function():
    view = ef_views.pe_x64_fh4()
    result = adapter.collect(view)
    kat_seh = view.get_function_at(B + FH4_KAT_SEH)
    assert [r.source for r in adapter.regions_for_function(result.regions, kat_seh)] == ["x64-seh"] * 3
    kat_cxx = view.get_function_at(B + FH4_KAT_CXX)
    assert [r.source for r in adapter.regions_for_function(result.regions, kat_cxx)] == ["msvc-fh4"]

    class Bare:
        start = B + FH4_KAT_SEH

    assert len(adapter.regions_for_function(result.regions, Bare())) == 3


# ------------------------------------------------------------ parse at address


def test_describe_at_pe_structures():
    fh4 = ef_views.pe_x64_fh4()
    title, lines = adapter.describe_at(fh4, B + 0x22060, "unwind")
    assert title == "UNWIND_INFO" and lines[0] == "UNWIND_INFO at 0x140022060 (RVA 0x22060)"
    assert lines[-2] == "  handler 0x140002f90 (RVA 0x2f90), data at 0x140022070 (RVA 0x22070)"
    assert lines[-1] == "handler 0x140002f90 (__CxxFrameHandler4, cxx4)"
    title, lines = adapter.describe_at(fh4, B + 0x22024, "c_scope")
    assert title == "C scope table" and lines[1] == "[0] 0x14000123d-0x140001243 __finally 0x1400184fe"
    title, lines = adapter.describe_at(fh4, B + 0x22074, "funcinfo4")
    assert title == "FuncInfo4" and lines[0] == "as used by the code at 0x140001150:"
    assert lines[1] == "FuncInfo4 at 0x140022074, header 0x38, function start 0x140001150"
    fh3 = ef_views.pe_x64_fh3()
    title, lines = adapter.describe_at(fh3, B + 0x17310, "funcinfo")
    assert lines[0] == "FuncInfo at 0x140017310, magic 0x19930522, x64"
    x86 = ef_views.pe_x86()
    title, lines = adapter.describe_at(x86, 0x41B100, "funcinfo")
    assert lines[0] == "FuncInfo at 0x41b100, magic 0x19930522, x86"
    title, lines = adapter.describe_at(x86, 0x41B098, "eh4")
    assert title == "EH4 scope table" and lines[1] == "3 try level(s)"
    with pytest.raises(ValueError):
        adapter.describe_at(x86, 0, "bogus")


def test_describe_at_other_structures():
    code = bytes.fromhex(PARENT_UNWIND)
    raw = bn.FakeBinaryView(code + struct.pack("<iII", -1, 0x40, 0x50) + bytes(64))
    assert adapter.describe_at(raw, 0, "unwind")[1][:2] == ["UNWIND_INFO at 0x0", "  version 1, flags NHANDLER, prolog 0x8, 4 code slot(s)"]
    title, lines = adapter.describe_at(raw, len(code), "eh3")
    assert title == "EH3 scope table" and lines == ["1 try level(s)", "[0] enclosing -1: __except filter 0x40 handler 0x50"]
    elf = ef_views.elf_x64()
    fde_addr = ef_views.EH_FRAME + 4 + int.from_bytes(elf.read(ef_views.EH_FRAME, 4), "little")
    title, lines = adapter.describe_at(elf, fde_addr, "fde")
    assert title == "FDE" and lines[0] == f"FDE at {fde_addr:#x}: 0x401130-0x401190" and lines[1] == "  LSDA 0x402100"
    assert lines[2].startswith("CIE at 0x402000:")
    title, lines = adapter.describe_at(elf, ef_views.EXCEPT_TABLE, "lsda")
    assert title == "LSDA" and lines[0] == "LSDA at 0x402100: region start 0x401130, LPStart 0x401130"
    with pytest.raises(ParseError, match=r"call-site encoding cannot be omit \(at 0x402180\)"):
        adapter.describe_at(elf, ef_views.BAD_LSDA, "lsda")
    no_frame = ef_views.elf_x64()
    no_frame._sections.pop(".eh_frame")
    lines = adapter.describe_at(no_frame, ef_views.EXCEPT_TABLE, "lsda")[1]
    assert lines[0] == "no FDE points at this LSDA: call-site offsets are shown from 0"
    assert lines[1].startswith("LSDA at 0x402100: region start 0x0")


def test_fh4_function_start_lookup_edge_cases():
    fh4 = ef_views.pe_x64_fh4()
    fh4._sections.pop(".pdata")
    lines = adapter.describe_at(fh4, B + 0x22074, "funcinfo4")[1]
    assert lines[0] == ("no .pdata entry references this FuncInfo4, so its function start is unknown: IP-to-state "
                        "entries and function-relative catch continuations are shown as offsets (+0x...) from the "
                        "function start (RVA-encoded continuations are still shown as addresses)")  # fmt: skip
    assert lines[1] == "FuncInfo4 at 0x140022074, header 0x38, function start unknown"
    # offsets from the unknown function start are not dressed up as addresses; table RVAs still are
    assert lines[-3:] == ["2 IP-to-state entries", "  +0xb3: state 2", "  +0xce: state -1"]
    assert "    catch (...) -> 0x1400184a8 (adjectives 0x40, object 0x0, continues at +0x58)" in lines
    assert not any("0x1400000" in line for line in lines)
    known = adapter.describe_at(ef_views.pe_x64_fh4(), B + 0x22074, "funcinfo4")[1]
    assert known[:2] == ["as used by the code at 0x140001150:", "FuncInfo4 at 0x140022074, header 0x38, function start 0x140001150"]
    assert "  0x140001203: state 2" in known  # with the function known the same entries are addresses
    broken = ef_views.pe_x64_fh4()
    broken.write(B + 0x22018, b"\x07")  # kat_seh's unwind info is skipped while searching
    assert adapter.describe_at(broken, B + 0x22074, "funcinfo4")[1][1].endswith("function start 0x140001150")
    huge = ef_views.pe_x64_fh4()
    huge._sections[".pdata"] = bn.FakeSection(".pdata", B + 0x26000, 0x7FFFFFFF)  # oversized: reads what exists
    assert adapter.describe_at(huge, B + 0x22074, "funcinfo4")[1][1].endswith("function start 0x140001150")


def test_view_helpers_tolerate_odd_views():
    class Odd:
        view_type = None
        image_base = "nope"
        start = 0x1000

        @property
        def arch(self) -> object:
            raise RuntimeError("no arch")

        @property
        def address_size(self) -> int:
            return 3

        @property
        def endianness(self) -> object:
            raise RuntimeError

        @property
        def sections(self) -> object:
            raise RuntimeError

        def read(self, addr: int, length: int) -> bytes:
            raise RuntimeError

        def get_segment_at(self, addr: int) -> object:
            raise RuntimeError

        def get_symbol_at(self, addr: int) -> object:
            raise RuntimeError

        def get_symbols(self) -> object:
            raise RuntimeError

        def get_functions_containing(self, addr: int) -> object:
            raise RuntimeError

        def get_sections_at(self, addr: int) -> object:
            raise RuntimeError

        segments = property(lambda self: (_ for _ in ()).throw(RuntimeError()))

    odd = Odd()
    assert adapter._arch_name(odd) == "" and adapter._view_type(odd) == "" and adapter._address_size(odd) == 8
    assert adapter._big_endian(odd) is False and adapter._image_base(odd) == 0x1000 and adapter._sections(odd) == {}
    assert adapter._read(odd, 0, 4) == b"" and adapter._read(odd, -1, 4) == b"" and not adapter._is_code(odd, 0)
    assert adapter._name_at(odd, 0) is None and adapter._all_symbols(odd) == []
    assert adapter._containing_function(odd, 0) is None and adapter._code_ranges(odd) == []
    assert adapter._SectionCache(odd).window(0) == (0, b"")
    with pytest.raises(ParseError, match="no segments"):
        adapter._image_bytes(odd, 0, 1 << 20)

    class Empty:
        symbol = None
        full_name = ""
        name = None
        short_name = "short"

    assert adapter._symbol_name(Empty()) == "short"

    class LegacySymbols:
        symbols = {"a": [Empty()]}

        def get_symbols(self) -> object:
            raise AttributeError

    assert len(adapter._all_symbols(LegacySymbols())) == 1

    class NoRanges:
        start = 0x500
        address_ranges = property(lambda self: (_ for _ in ()).throw(RuntimeError()))

    assert adapter._function_range(NoRanges()) == (0x500, 0x500)
    assert adapter.regions_for_function([TryRegion(0x500, 0x510, [], "", 0x500)], NoRanges())
