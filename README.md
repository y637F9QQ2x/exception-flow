# Exception Flow

Exception Flow reads the exception-handling metadata that compilers leave in an
executable and shows which code is protected and where control goes when an
exception is raised. It covers Windows x64 and ARM64 unwind data, 32-bit SEH
scope tables, MSVC C++ exception tables (both `__CxxFrameHandler3` and the
compressed `__CxxFrameHandler4` format), MinGW's GCC tables in PE files, DWARF
`.eh_frame` data with GCC/Itanium LSDAs, Mach-O compact unwind information and
32-bit ARM EHABI tables.

## Quick start

1. Open a binary and let the initial analysis finish (x86 ranges and DWARF catch
   blocks are read from the analysed code).
2. Run **Plugins > Exception Flow > Recover Exception Handlers**. It runs in the
   background (the progress is in the status bar and it can be cancelled), then
   annotates the view as one undoable action and opens a report.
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

* **PE x64/ARM64**: the exception table is taken from the PE data directory
  (so merged or renamed sections and dumps work), falling back to the `.pdata`
  section. Every entry is decoded and each handler routine is identified, in this
  order: by its symbol name, also through `jmp [import]`, `jmp rel32` and ARM64
  `adrp`/`ldr`/`br` thunks; by the routine it calls or jumps to (for example
  `__GSHandlerCheck_SEH` forwarding to `__C_specific_handler`); and, when it has
  no usable name (a stripped image with a static CRT), by the tables its users
  hold: each function's handler data is read as a C scope table, `FuncInfo4`,
  `FuncInfo` and GCC LSDA, every reading is checked against the function (ranges
  and targets inside it, filters and handlers in code), and the reading most
  functions agree on wins. `__GSHandlerCheck` (no EH tables) is recognised by its
  code.
* **PE x86**: the code is scanned for `push table; call helper`,
  `push table; push handler` and `mov eax, FuncInfo; jmp ...` sequences. Handler
  routines are known by name (`_except_handler3/4`, `__SEH_prolog4[_GS]`, VC7
  `__SEH_prolog`, `__CxxFrameHandler3`, and the dynamic-CRT `_except_handler4`
  stub that calls `_except_handler4_common`), from the SafeSEH table in the load
  configuration, from their code (`__SEH_prolog4`-style helpers push their
  handler and `fs:[0]`), or from an `fs:[0]` registration right after the push.
  A `FuncInfo` is accepted by its magic number even when the jump target has no
  name. Whether an unnamed table is EH3 or EH4 is decided by its layout. The
  owner of a C++ table is the function that references its `__ehhandler$` stub.
  Exact ranges come from following the stores to the try level or C++ state at
  `[ebp-4]` across the function's basic blocks; the highest stored level also
  settles the scope table's length.
* **DWARF**: `.eh_frame` is parsed record by record; a malformed record is
  reported and skipped, and FDEs listed in `.eh_frame_hdr` that the scan missed
  are parsed individually. Files without section headers are handled through
  `PT_GNU_EH_FRAME`. Pointer encodings `absptr`, `uleb128`, `udata2/4/8`,
  `sleb128`, `sdata2/4/8`, `signed`, applied absolutely or `pcrel`, `textrel`,
  `datarel`, `funcrel` or `aligned`, plus `omit`, are supported; the `datarel`
  base is `_GLOBAL_OFFSET_TABLE_` (or `DT_PLTGOT`, `.got.plt`, `.got`), and the
  bases used are listed in the report. Catch types are named from the symbols at
  the type-table entries (following `DW.ref.` slots and relocations) or, in
  stripped binaries, from the mangled name stored in the `std::type_info`
  object, demangled. LSDAs of personality routines that do not use the GCC
  layout (DMD, SjLj) are reported and skipped.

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
| Export Regions... | saves the regions of that newest result as JSON (with the statistics and whether they were applied) or CSV (one row per handler) |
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
any value can be pasted into Go To. The handler routine is identified the same
way Recover identifies it: by name, by what it calls or by the tables of the
`.pdata` entries that use it (the report says which, for stripped binaries).

## Reading the report

The report starts with notes that explain thin results (for example handler
routines that could not be identified, with their addresses, or x86 regions that
cover a whole function), then counts per source, the statistics found and
applied, and the regions grouped by function.

* **Range** is the protected address range. *Whole function; exact range
  unknown* marks x86 levels and try blocks whose code could not be analysed (the
  x86 tables store no ranges); *table used at* marks a table that no function
  owns.
* **Scope** says what the number means: *scope #N* is the `__C_specific_handler`
  scope record, *level N* the x86 try level, *state N* the MSVC C++ EH state (a
  try block's lowest state, or the state an unwind action belongs to) and *call
  site N* the LSDA call-site index.
* **Handlers** lists, in match order, where control goes; *landing pad* is shown
  when a DWARF catch clause was located behind its pad, *object at frame+N* is
  the caught or destroyed object and *resumes at* the MSVC continuation address.

The report shows up to 2000 regions; Export Regions saves all of them.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `exception_flow.defineFunctions` | on | create and name the funclet functions described above |
| `exception_flow.addComments` | on | add the `[exception-flow]` comments |
| `exception_flow.addTags` | on | add the EH Try / EH Handler / EH Filter tags |
| `exception_flow.linkHandlers` | on | make unreachable handler code a named function and add code references to handlers |
| `exception_flow.includeCleanups` | off | also report DWARF call sites whose landing pad only runs destructors and MSVC unwind actions |
| `exception_flow.analyseCode` | on | follow x86 try-level/state stores and DWARF selector tests |
| `exception_flow.showReport` | on | open the report when recovery finishes |
| `exception_flow.maxImageMegabytes` | 256 | PE images larger than this are not loaded (recovery, Parse Here and the per-function commands) |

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

## How it is tested

The parsers live in `exception_flow/core` and use only the Python standard
library; Binary Ninja is touched only by `bn_adapter.py` and `plugin.py`. The
test suite runs without Binary Ninja against a fake API and includes:

* known-answer vectors copied from executables built with MSVC 14.51 (x64 with
  FH4, x64 with FH3, x86), checked against the compiler's `/FAs` table listings
  and `dumpbin /unwindinfo`, including version 2 epilog codes and chained unwind
  info from the C runtime; the FH4 builder reproduces MSVC's bytes exactly; the
  same images are recovered with every symbol removed;
* hand-built fixtures for every structure, error path and limit, including ARM64
  `.xdata`, Mach-O `__unwind_info`, ARM EHABI tables, `.eh_frame_hdr`, PE data
  directories, SafeSEH tables and ELF program headers;
* round trips (parse, build, parse) for every format;
* at least 2000 seeded (`random.Random(42)`) fuzz inputs per parser, checking that
  nothing but the parser's own `ParseError` is raised and that results are
  deterministic.

All reads go through a bounds-checked reader, and counts, sizes, chain depths and
the total number of decoded records are capped. The plugin makes no network
connections, starts no processes and evaluates no data as code.

Run the tests with `python -m pytest` from the repository root (Python 3.10 or
newer).

## License

MIT, Copyright (c) 2026 Kazuma Matsumoto. See [LICENSE](LICENSE).
