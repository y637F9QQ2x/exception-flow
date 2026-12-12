# Test input provenance

Every input the tests use was written or generated for this project and is
covered by the repository's MIT license ([LICENSE](../LICENSE)). No file here
contains code or data taken from a compiler runtime, an operating system, a
third-party library, a malware sample or another tool. All inputs are small
(well under 64 KiB) and live in Python source, so no binary fixture files are
committed.

| Source | What it holds | Origin |
|---|---|---|
| `ef_vectors.py` | Known-answer bytes: the `.pdata` entries, unwind info, scope tables, MSVC C++ exception tables and the two `TypeDescriptor` records of the two functions of a small test program, plus their first instructions and the compiler-generated `__ehhandler$` stub of one of them (867 bytes in all) | The test program was written for this suite (its source is in the module docstring) and compiled with MSVC 14.51 for x64 (`__CxxFrameHandler4` and `/d2FH4-`) and x86. Only data generated for the program's own functions is kept; runtime and library routines appear only as the addresses the tables point to. Expected decodings were read from the compiler's `/FAs` listings of this program and from `dumpbin /unwindinfo`. Reproducing it needs MSVC, so the bytes are kept in the module rather than regenerated. |
| `ef_synthetic.py` | x64 `UNWIND_INFO` records (every unwind operation, version 2 epilog codes, chained unwind info) and a short handler routine with the shape of `__GSHandlerCheck` | Hand-encoded for these tests from the Microsoft "x64 exception handling" documentation and, for version 2 epilog codes, the LLVM Project's description of them; the expected listings were worked out by hand. The routine was assembled for the tests and is not the runtime's code. |
| `ef_hostile.py` | Generators of short mangled names that expand exponentially | Written for these tests from the Itanium C++ ABI and the MSVC decorated-name scheme. |
| `ef_views.py` | Fake Binary Ninja views (PE x64, x86, ARM64 and MinGW; ELF x64 and ARM; Mach-O) | Assembled by the tests from `ef_vectors.py`, hand-written values and the plugin's own structure builders (`build_*` in `exception_flow/core`). |
| `test_*.py` | Inline structures and seeded fuzz mutations | Built by the tests with `struct`, the plugin's builders and `random.Random(42)`. |
| `fake_binaryninja/` | A stand-in for the Binary Ninja Python API | Written for this project; it only repeats the public API's names, signatures and enum values so that the tests run without Binary Ninja. |
