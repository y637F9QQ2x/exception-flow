"""Pure-Python (standard library only) exception metadata parsers.

Modules:

* :mod:`.reader` - bounds-checked ``ByteReader`` and LEB128 codecs
* :mod:`.unwind_x64` - ``.pdata``, ``UNWIND_INFO``, ``__C_specific_handler`` scope tables
* :mod:`.seh_x86` - ``_except_handler3``/``_except_handler4`` scope tables
* :mod:`.cxx_eh` - MSVC ``FuncInfo`` (FH3) and compressed ``FuncInfo4`` (FH4)
* :mod:`.eh_frame` - ``.eh_frame`` CIE/FDE records and GCC LSDAs
* :mod:`.models`, :mod:`.recover`, :mod:`.describe`, :mod:`.report` - results and rendering

Nothing in this package imports ``binaryninja``.
"""
