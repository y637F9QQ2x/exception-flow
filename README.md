# Exception Flow

Exception Flow reads the exception-handling metadata that compilers leave in an
executable and shows which code is protected and where control goes when an
exception is raised. It covers Windows x64 and ARM64 unwind data, 32-bit SEH
scope tables, MSVC C++ exception tables (both `__CxxFrameHandler3` and the
compressed `__CxxFrameHandler4` format), MinGW's GCC tables in PE files, DWARF
`.eh_frame` data with GCC/Itanium LSDAs, Mach-O compact unwind information and
32-bit ARM EHABI tables.

## Installation

Install it from the Extension Manager (**Plugins > Manage Extensions**) once it
is listed there, or clone this repository into the Binary Ninja user plugin
folder (**Plugins > Open Plugin Folder...**) and restart Binary Ninja. It needs
Binary Ninja build 10601 or newer with Python 3 and no other packages.

## Quick start

1. Open a binary and let the initial analysis finish (x86 ranges and DWARF catch
   blocks are read from the analysed code).
2. Run **Plugins > Exception Flow > Recover Exception Handlers**. It runs in the
   background (the progress is in the status bar and it can be cancelled), then
   annotates the view and opens a report.
   **Recover Exception Handlers (Report Only)** shows the same report without
   changing anything; its result is kept in memory (not in the view), so Show
   Last Report and Export Regions use it until the next Recover run. Only one
   recovery runs per view at a time.
3. Click any address in the report to go there. Right-click a function for
   **Exception Flow > Show Handlers for This Function** (the recovered regions that
   protect it or are handled in it) and **Show Exception Metadata for This
   Function** (its unwind entry decoded and followed to the scope table, FuncInfo
   or LSDA).

Running Recover again replaces the previous run: its comments, tags and code
references are removed first, and the new result replaces the stored one.
**Remove Annotations...** removes them without a new run and asks whether the
functions Exception Flow created should be deleted too.

## What it recovers

| Binary | Metadata | Result |
|---|---|---|
| PE x64 | the exception directory (`.pdata` `RUNTIME_FUNCTION` entries), `UNWIND_INFO` versions 1 and 2 (every unwind operation, chained unwind info, indirect entries) | the language handler of each function |
| PE ARM64 | 8-byte `.pdata` entries, packed unwind data and `.xdata` records (extended headers, epilog scopes, unwind codes) | the language handler of each function |
| PE x64, ARM64 | `__C_specific_handler` / `__GSHandlerCheck_SEH` scope tables | `__try` ranges with their `__except` filter and block or `__finally` handler |
| PE x64, ARM64 | `FuncInfo` of `__CxxFrameHandler3` / `__GSHandlerCheck_EH` and compressed `FuncInfo4` of `__CxxFrameHandler4` / `__GSHandlerCheck_EH4` (including separated-code segment tables) | C++ try ranges (from the IP-to-state map) with their catch clauses, declared types (`const`, `volatile`, `&`), catch-object offsets and continuation addresses; with *Include Cleanups*, the unwind actions (destructors and unwind funclets) and the code they protect |
| PE x64 (MinGW, clang and Rust `windows-gnu`) | the GCC LSDA stored as the handler data of `__gxx_personality_seh0` and the other GCC SEH personalities | call-site ranges with landing pads and catch types |
| PE x86 | `_except_handler3` and `_except_handler4` scope tables | the try levels of a function with their filters, handlers and `__finally` blocks, with their exact ranges when the try-level stores can be followed |
| PE x86 | `FuncInfo` of `__CxxFrameHandler3` | the try blocks of a function with their catch clauses (and unwind actions), with exact ranges from the code's EH-state stores |
| ELF, Mach-O, PE (any view with `.eh_frame`/`__eh_frame`, or `PT_GNU_EH_FRAME`) | CIE/FDE records, the `.eh_frame_hdr` lookup table and the LSDAs they point to | call-site ranges with their landing pads, catch types, `catch (...)`, exception specifications (with their types) and the personality routine; each catch clause is located behind the landing pad when the selector tests can be followed |
| Mach-O | `__TEXT,__unwind_info` compact unwind (regular and compressed second-level pages, personality array, LSDA index) | the same, for the functions whose FDE ld64 removed |
| ELF ARM (32-bit) | `.ARM.exidx` / `.ARM.extab` (or `PT_ARM_EXIDX`), generic-model entries with GCC LSDAs and `R_ARM_TARGET2` type tables | the same |

### How the tables are found

#### PE x64 and ARM64

The exception table is taken from the PE data directory (so merged or renamed
sections and dumps work), falling back to the `.pdata` section. Every entry is
decoded and each handler routine is identified, in this order: by its symbol
name, also through `jmp [import]`, `jmp rel32` and ARM64 `adrp`/`ldr`/`br`
thunks; by the routine it calls or jumps to (for example `__GSHandlerCheck_SEH`
forwarding to `__C_specific_handler`); and, when it has no usable name (a
stripped image with a static CRT), by the tables its users hold: each function's
handler data is read as a C scope table, `FuncInfo4`, `FuncInfo` and GCC LSDA,
every reading is checked against the function (ranges and targets inside it,
filters and handlers in code), and the reading most functions agree on wins.
`__GSHandlerCheck` (no EH tables) is recognised by its code.

#### PE x86

The code is scanned for `push table; call helper`, `push table; push handler`
and `mov eax, FuncInfo; jmp ...` sequences. Handler routines are known by name
(`_except_handler3/4`, `__SEH_prolog4[_GS]`, VC7 `__SEH_prolog`,
`__CxxFrameHandler3`, and the dynamic-CRT `_except_handler4` stub that calls
`_except_handler4_common`), from the SafeSEH table in the load configuration,
from their code (`__SEH_prolog4`-style helpers push their handler and `fs:[0]`),
or from an `fs:[0]` registration right after the push. A `FuncInfo` is accepted
by its magic number even when the jump target has no name. Whether an unnamed
table is EH3 or EH4 is decided by its layout. The owner of a C++ table is the
function that references its `__ehhandler$` stub. Exact ranges come from
following the stores to the try level or C++ state at `[ebp-4]` across the
function's basic blocks; the highest stored level also settles the scope table's
length.

#### DWARF

`.eh_frame` is parsed record by record; a malformed record is reported and
skipped, and FDEs listed in `.eh_frame_hdr` that the scan missed are parsed
individually. Files without section headers are handled through
`PT_GNU_EH_FRAME`. Pointer encodings `absptr`, `uleb128`, `udata2/4/8`,
`sleb128`, `sdata2/4/8`, `signed`, applied absolutely or `pcrel`, `textrel`,
`datarel`, `funcrel` or `aligned`, plus `omit`, are supported; the `datarel`
base is `_GLOBAL_OFFSET_TABLE_` (or `DT_PLTGOT`, `.got.plt`, `.got`), and the
bases used are listed in the report. Catch types are named from the symbols at
the type-table entries (following `DW.ref.` slots and relocations) or, in
stripped binaries, from the mangled name stored in the `std::type_info` object,
demangled. LSDAs of personality routines that do not use the GCC layout (DMD,
SjLj) are reported and skipped.

## What it does with the results

**Recover Exception Handlers** applies, as one undoable action:

* comments prefixed with `[exception-flow]` at each protected range, handler,
  filter and landing pad (existing comment text is kept);
* tags (**EH Try**, **EH Handler**, **EH Filter**) for the Tags sidebar;
* functions at handlers that are separate funclets and not yet known to Binary
  Ninja (x64/ARM64 SEH filters and `__finally` handlers, MSVC C++ catch blocks
  and unwind funclets), named like `__finally@parent`, `__except_filter@parent`,
  `catch$std::exception@parent` and `unwind@parent`;
* with *Make Handlers Reachable*, a named function at handler code that no
  function contains because nothing branches to it (x64 `__except` blocks, x86
  SEH blocks and filters, DWARF landing pads, named `__except@parent` and
  `landing_pad@parent`), and a code reference from each protected range to its
  handlers;
* the result in the view's metadata, so it is saved in the `.bndb`.

## Commands

All commands are under **Plugins > Exception Flow**; the function and Parse Here
commands are also in the right-click menu.

| Command | Does |
|---|---|
| Recover Exception Handlers | recovers, annotates (one undo step) and shows the report |
| Recover Exception Handlers (Report Only) | recovers and shows the report without changing the view |
| Show Last Report | reopens the newest result: the stored one of the last Recover run, or a Report Only result made after it |
| Export Regions... | saves the regions of that newest result as JSON (with the statistics and whether they were applied) or CSV (one row per handler; a function name, type or description cell that starts with `=`, `+`, `-`, `@`, a tab or a carriage return gets a leading `'` so spreadsheet programs keep it as text) |
| Remove Annotations... | removes every `[exception-flow]` comment line, the tags and the code references, and optionally the functions it created |
| Show Handlers for This Function | the regions of that newest result that protect the function, and those whose handler is in it (needs a Recover or Report Only run) |
| Show Exception Metadata for This Function | decodes the function's unwind entry (or FDE, `__unwind_info` entry, `.ARM.exidx` entry or x86 table, including the FuncInfo an x86 C++ function's `__ehhandler$` stub loads) and the tables it leads to |
| Parse Here > x64 UNWIND_INFO | put the cursor on a `.pdata` entry, in a function's code or on an `UNWIND_INFO`; follows chained entries and names the handler. Code that no `.pdata` entry covers (a leaf function) is reported as such, not decoded |
| Parse Here > ARM64 .xdata | the `.xdata` record at the cursor (where a `.pdata` UnwindData points), or the one of the function whose code the cursor is in |
| Parse Here > x64/ARM64 C Scope Table | a `__C_specific_handler` scope table (the handler data after the handler RVA) |
| Parse Here > x86 EH3 Scope Table | an `_except_handler3` scope table (the address the code pushes) |
| Parse Here > x86 EH4 Scope Table | an `_except_handler4` scope table and its cookie offsets |
| Parse Here > MSVC FuncInfo (FH3) | a `FuncInfo` and its tables (the structure itself, not the RVA that points to it) |
| Parse Here > MSVC FuncInfo4 (FH4) | a `FuncInfo4`, decoded for every `.pdata` entry that uses it (with none, IP-to-state entries and continuations are shown as `+offset` from the unknown function start) |
| Parse Here > DWARF FDE | an `.eh_frame` FDE (its length field) and its CIE |
| Parse Here > DWARF LSDA | an LSDA (its function is looked up in `.eh_frame`) |
| Parse Here > ARM .ARM.exidx Entry | an `.ARM.exidx` entry with its `.ARM.extab` entry and LSDA |

Every Parse Here report prints virtual addresses (with the RVA where useful), so
any value can be pasted into Go To. The handler routine is identified as
described under How the tables are found; for a stripped binary the report says
which evidence was used.
Parse Here, Show Exception Metadata for This Function and Remove Annotations
run in the background like Recover; Remove Annotations is unavailable while a
recovery runs on the view, and Recover while a removal runs.

## Reading the report

The report starts with notes that explain thin results (for example handler
routines that could not be identified, with their addresses, or x86 regions that
cover a whole function), then counts per source, the statistics found and
applied, and the regions grouped by function.

* The Range column holds the protected address range. *Whole function; exact
  range unknown* marks x86 levels and try blocks whose code could not be
  analysed (the x86 tables store no ranges); *table used at* marks a table that
  no function owns.
* The Scope column says what the number means: *scope #N* is the
  `__C_specific_handler` scope record, *level N* the x86 try level, *state N*
  the MSVC C++ EH state (a try block's lowest state, or the state an unwind
  action belongs to) and *call site N* the LSDA call-site index.
* The Handlers column lists, in match order, where control goes; *landing pad*
  is shown when a DWARF catch clause was located behind its pad, *object at
  frame+N* is the caught or destroyed object and *resumes at* the MSVC
  continuation address.

The report shows up to 2000 regions; Export Regions saves all of them. The view
keeps at most 200,000 regions of a run, so after the database is reopened Show
Last Report and Export Regions see at most that many (the report says so).

## Settings

The settings are under **Settings > Exception Flow**.

| Setting | Title | Default | Meaning |
|---|---|---|---|
| `exception_flow.defineFunctions` | Create Funclet Functions | on | create and name the funclet functions described above |
| `exception_flow.addComments` | Annotate With Comments | on | add the `[exception-flow]` comments |
| `exception_flow.addTags` | Add Tags | on | add the EH Try / EH Handler / EH Filter tags |
| `exception_flow.linkHandlers` | Make Handlers Reachable | on | make unreachable handler code a named function and add code references to handlers |
| `exception_flow.includeCleanups` | Include Cleanups | off | also report DWARF call sites whose landing pad only runs destructors and MSVC unwind actions |
| `exception_flow.analyseCode` | Analyse Code for Ranges and Catch Blocks | on | follow x86 try-level/state stores and DWARF selector tests |
| `exception_flow.showReport` | Show Report After Recovery | on | open the report when recovery finishes |
| `exception_flow.maxImageMegabytes` | Maximum Image Size (MiB) | 256 | PE images, and the DWARF (`.eh_frame`, `.eh_frame_hdr`), Mach-O `__unwind_info` and `.ARM.exidx` sections, larger than this are not loaded (recovery, Parse Here and the per-function commands) |

## Limitations

* x86 ranges come from the stores to `[ebp-4]` in the functions Binary Ninja
  has analysed; a level the analysed code never enters, or a function without
  basic blocks, falls back to the whole function and is marked so. Register
  stores are resolved through Binary Ninja's constant propagation.
* C++ ranges come from the IP-to-state map, which only describes code the
  compiler expects can throw. In optimised code a try range can therefore be
  smaller than the source-level `try` block.
* DWARF catch blocks are located by following equality tests on the selector
  register in the landing pad's LLIL; when the code tests the selector some other
  way, the handler stays at the landing pad. Landing pads that no function
  contains are located on the next run, after *Make Handlers Reachable* has made
  them functions.
* `DW_EH_PE_indirect` is accepted for personality pointers and type-table entries
  only.
* ARM EHABI compact-model entries (`__aeabi_unwind_cpp_pr1`/`pr2`) carry
  ARM-defined descriptors emitted by ARM Compiler 5; they are counted but not
  decoded (GCC and Clang always use the generic model, which is decoded).
* Not supported: ARM64EC/ARM64X hybrid images (their x64 code is not
  distinguished), 32-bit ARM PE (`ARMNT`) unwind data, `.debug_frame`, SjLj
  exception tables and .NET metadata.
* Delphi and C++Builder x86 binaries are not recognised: their RTL registers
  SEH frames inline (`push handler; push fs:[0]; mov fs:[0], esp`) with
  handlers such as `@HandleFinally`, `@HandleAnyException` and
  `@HandleOnException`, which this plugin does not decode.
* Hostile or damaged tables are bounded rather than followed to the end: see
  the limits listed under Development. When a limit cuts the work, the report
  says so in its notes and statistics.

## Prior art

Exception Flow is a modest, independent helper that brings part of this
information into Binary Ninja. The formats were designed and documented by
others, and established tools have decoded them for many years. With sincere
thanks to their authors:

* [IDA Pro](https://hex-rays.com/ida-pro) by Hex-Rays (proprietary)
  recognises MSVC C++ and SEH exception-handling data and marks try blocks and
  their handlers; since IDA 9.0 its decompiler also shows MSVC x64 C++
  exception handling as `try`/`catch`.
* [Ghidra](https://github.com/NationalSecurityAgency/ghidra) by the NSA
  (Apache-2.0) has analyzers for GCC `.eh_frame`/LSDA exception handlers and
  for MSVC exception-handling data.
* [llvm-readobj](https://llvm.org/docs/CommandGuide/llvm-readobj.html)
  (`--unwind`) and [llvm-dwarfdump](https://llvm.org/docs/CommandGuide/llvm-dwarfdump.html)
  (`--eh-frame`) from the LLVM Project (Apache-2.0 with LLVM exceptions) print
  Windows unwind data and `.eh_frame` records. The version 2 unwind `EPILOG`
  codes are read as the LLVM Project describes them.
* [angr](https://github.com/angr/angr) (BSD-2-Clause) parses the 32-bit MSVC
  `FuncInfo` and EH4 scope-table structures.
* [dumpbin /UNWINDINFO](https://learn.microsoft.com/en-us/cpp/build/reference/unwindinfo)
  from Microsoft (part of Visual Studio, proprietary) prints x64 unwind data;
  the tests compare against its output for the suite's own test program.

The formats are described in public documentation: Microsoft's
[x64](https://learn.microsoft.com/en-us/cpp/build/exception-handling-x64) and
[ARM64](https://learn.microsoft.com/en-us/cpp/build/arm64-exception-handling)
exception-handling pages, its PE Format specification and the C++ Team Blog
article [Making C++ Exception Handling Smaller On x64](https://devblogs.microsoft.com/cppblog/making-cpp-exception-handling-smaller-x64/)
(`FuncInfo4`); Igor Skochinsky's "Reversing Microsoft Visual C++" articles
(the 32-bit SEH and C++ tables); the [Itanium C++ ABI](https://itanium-cxx-abi.github.io/cxx-abi/);
the Linux Standard Base "Exception Frames" chapter; Arm's
[Exception Handling ABI for the Arm Architecture](https://github.com/ARM-software/abi-aa);
and Apple's compact unwind header as published in the LLVM Project's
libunwind. Some layouts have no formal specification (the `FuncInfo4` tables
beyond their header, the GCC LSDA tables and MSVC decorated names); for those
the decoding follows their publicly available descriptions, and the MSVC
tables were also checked against the compiler's own output for the suite's
test program.

No code from these projects is used; this implementation follows the public
Microsoft x64/ARM64 exception-handling documentation, the Itanium C++ ABI, the
LSB `.eh_frame` specification and the ARM EHABI. Exception Flow is not
affiliated with or endorsed by Hex-Rays, the NSA, the LLVM Project, the angr
project, Microsoft, Arm or Apple, and it is meant only as a small complement
to these tools inside Binary Ninja.

## Development

The parsers live in `exception_flow/core` and use only the Python standard
library; Binary Ninja is touched only by `bn_adapter.py` and `plugin.py`. The
test suite runs without Binary Ninja against a fake API and includes:

* known-answer vectors from a small test program written for this suite and
  compiled with MSVC 14.51 (x64 with FH4, x64 with FH3, x86): only the
  exception tables, unwind data and a few instructions of its own functions
  are kept (no runtime-library bytes), checked against the compiler's `/FAs`
  table listings and `dumpbin /unwindinfo`; the FH4 builder reproduces the
  compiler's bytes exactly; the same images are recovered with every symbol
  removed;
* hand-built fixtures for every structure, error path and limit, including
  hand-encoded x64 unwind info (every unwind operation, version 2 epilog codes
  and chained unwind info), ARM64 `.xdata`, Mach-O `__unwind_info`, ARM EHABI
  tables, `.eh_frame_hdr`, PE data directories, SafeSEH tables and ELF program
  headers;
* round trips (parse, build, parse) for every format;
* at least 2000 seeded (`random.Random(42)`) fuzz inputs per parser, checking that
  nothing but the parser's own `ParseError` is raised and that results are
  deterministic.

All reads go through a bounds-checked reader, and the work is capped. Caps
apply to the records of each table, chain depths and the records decoded for
one table, as well as the state runs that the try blocks and unwind or scope
chains of one MSVC table cover, the action records that the call sites of one
LSDA refer to, and the exception-specification entries that LSDA holds. The
other limits:

| Limit | Value |
|---|---|
| Demangled name length | 4096 characters |
| Regions one run collects | 500,000 |
| Handler entries of those regions | 2,000,000 |
| Characters of the type and personality names those regions refer to | 67,108,864 (the rest are dropped with a note) |
| Landing pads of one LSDA searched for catch blocks | 4096 |
| Size of the PE image and of the DWARF, Mach-O and EHABI sections that are read | the Maximum Image Size setting |
| Comments when a result is applied | 100,000 addresses, 16 lines per comment |
| Tags when a result is applied | 100,000 |
| Code references when a result is applied | 50,000 |
| Regions of a run stored in the view | 200,000 |
| Problems listed in the report | 200 |
| Notes listed in the report | 40, plus 40 more for notes about limits (the rest are counted in a "further note(s) not shown" line) |
| Parse Here rows per table | 256 |
| Parse Here lines per structure | 2000 |
| Report lines after which Show Exception Metadata stops decoding | 20,000 |
| Code scan window | 1 MiB |

Notes about a limit are also logged as warnings. A running recovery checks
for cancellation between tables. `tests/test_engineering_rules.py` checks that
the plugin imports no network or process modules (`socket`, `subprocess`,
`urllib`, `http` and others) and calls no `eval`, `exec` or `compile`.

Run the tests as CI does, from the repository root (Python 3.10 or newer):

```
python -m pip install pytest "coverage[toml]"
python -m coverage run -m pytest tests/ -v
python -m coverage report
```

`tests/test_api_conformance.py` compares the fake Binary Ninja API the tests
use with the Python sources of a local Binary Ninja installation; it is skipped
when none is found (set `BN_PYTHON_API` to the directory that contains
`binaryninja/` to choose one).

Opt-in environment variables:

| Variable | Effect |
|---|---|
| `EXCEPTION_FLOW_PERF=1` | also checks the elapsed time of the work-limit tests against a 30 second budget (off by default: shared CI runners are slower; the limits themselves are always checked) |

## License

Exception Flow bundles no third-party code or data. Its tests use only inputs
written for this project: hand-encoded structures, inputs the tests build
themselves, and the compiled exception tables of the suite's own test program.
[tests/PROVENANCE.md](tests/PROVENANCE.md) records where each comes from.

MIT, see [LICENSE](LICENSE).
