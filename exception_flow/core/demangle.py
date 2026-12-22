"""Small, strict demanglers for the type names that appear in exception tables.

* :func:`msvc_type_name` reads the decorated names stored in MSVC RTTI
  ``TypeDescriptor`` objects (``.?AVexception@std@@``, ``.PEAVCException@@``,
  ``.?AV?$basic_string@DU?$char_traits@D@std@@V?$allocator@D@2@@std@@``).
* :func:`itanium_type_name` reads Itanium C++ ABI ``<type>`` encodings as
  stored after ``_ZTI``/``_ZTS`` and in ``std::type_info::__name``
  (``St9exception``, ``N3foo3BarE``, ``PKc``).
* :func:`catch_declarator` applies MSVC ``HandlerType`` adjectives.

They cover what compilers put in catch clauses; anything they do not fully
understand yields ``None`` so callers can fall back to the raw text.

Back-references and substitutions let a short name expand to a long one, so
every string the parsers build is capped at :data:`MAX_DEMANGLED` characters
(the longest type name a :class:`~.models.Handler` holds); a name that would
decode to more yields ``None``.
"""

from __future__ import annotations

import re
import types

__all__ = [
    "MAX_DEMANGLED",
    "MAX_MANGLED",
    "catch_declarator",
    "itanium_type_name",
    "msvc_type_name",
    "pretty_rtti_name",
]

MAX_MANGLED = 2048
MAX_DEMANGLED = 4096
"""Longest decoded name (equal to ``models.MAX_TYPE_NAME``, so a decoded name always fits a handler)."""
_MAX_DEPTH = 32

_MSVC_BASIC = types.MappingProxyType({
    "C": "signed char", "D": "char", "E": "unsigned char", "F": "short", "G": "unsigned short",
    "H": "int", "I": "unsigned int", "J": "long", "K": "unsigned long", "M": "float",
    "N": "double", "O": "long double", "X": "void", "_J": "__int64", "_K": "unsigned __int64",
    "_N": "bool", "_W": "wchar_t", "_S": "char16_t", "_U": "char32_t", "_Q": "char8_t",
    "_D": "__int8", "_E": "unsigned __int8", "_F": "__int16", "_G": "unsigned __int16",
    "_H": "__int32", "_I": "unsigned __int32", "_L": "__int128", "_M": "unsigned __int128",
    "$$T": "std::nullptr_t",
})  # fmt: skip
_MSVC_RECORDS = types.MappingProxyType({"V": "class", "U": "struct", "T": "union"})
_MSVC_POINTERS = types.MappingProxyType({
    "P": "*", "Q": "* const", "R": "* volatile", "S": "* const volatile", "A": "&", "B": "& volatile",
})  # fmt: skip
_MSVC_CV = types.MappingProxyType({"A": "", "B": "const", "C": "volatile", "D": "const volatile"})
_MSVC_IDENTIFIER = re.compile(r"[A-Za-z_$<>`'][A-Za-z0-9_$<>`' -]*")

_ITANIUM_BUILTIN = types.MappingProxyType({
    "v": "void", "w": "wchar_t", "b": "bool", "c": "char", "a": "signed char", "h": "unsigned char",
    "s": "short", "t": "unsigned short", "i": "int", "j": "unsigned int", "l": "long",
    "m": "unsigned long", "x": "long long", "y": "unsigned long long", "n": "__int128",
    "o": "unsigned __int128", "f": "float", "d": "double", "e": "long double", "g": "__float128",
    "z": "...",
})  # fmt: skip
_ITANIUM_D_BUILTIN = types.MappingProxyType({
    "Dn": "decltype(nullptr)", "Ds": "char16_t", "Di": "char32_t", "Du": "char8_t", "Dd": "decimal64",
    "De": "decimal128", "Df": "decimal32", "Dh": "half", "Da": "auto", "Dc": "decltype(auto)",
})  # fmt: skip
_ITANIUM_STD = types.MappingProxyType({
    "Sa": "std::allocator", "Sb": "std::basic_string",
    "Ss": "std::string", "Si": "std::istream", "So": "std::ostream", "Sd": "std::iostream",
})  # fmt: skip


class _Fail(Exception):
    """Internal: the input is not something this demangler understands."""


# ---------------------------------------------------------------------- MSVC


class _MsvcParser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0
        self.depth = 0

    def peek(self, count: int = 1) -> str:
        return self.text[self.pos : self.pos + count]

    def take(self, count: int = 1) -> str:
        if self.pos + count > len(self.text):
            raise _Fail
        piece = self.text[self.pos : self.pos + count]
        self.pos += count
        return piece

    def enter(self) -> None:
        self.depth += 1
        if self.depth > _MAX_DEPTH:
            raise _Fail

    def bounded(self, text: str) -> str:
        if len(text) > MAX_DEMANGLED:
            raise _Fail
        return text

    def number(self) -> int:
        """An encoded integer: ``0``-``9`` are 1-10, otherwise hex digits ``A``-``P`` ended by ``@``."""
        negative = self.peek() == "?"
        if negative:
            self.take()
        head = self.take()
        if head.isdigit():
            value = int(head) + 1
        else:
            value = 0
            digits = head
            while True:
                if digits == "@":
                    break
                if not "A" <= digits <= "P":
                    raise _Fail
                value = value * 16 + (ord(digits) - ord("A"))
                digits = self.take()
        return -value if negative else value

    def identifier(self) -> str:
        end = self.text.find("@", self.pos)
        if end <= self.pos:
            raise _Fail
        name = self.text[self.pos : end]
        if not _MSVC_IDENTIFIER.fullmatch(name):
            raise _Fail
        self.pos = end + 1
        return name

    def template(self, names: list[str]) -> str:
        self.enter()
        name = self.identifier()
        inner: list[str] = [name]
        args: list[str] = []
        arg_types: list[str] = []
        size = 0

        def add(value: str) -> None:
            nonlocal size
            size += len(value) + 1
            if size > MAX_DEMANGLED:
                raise _Fail
            args.append(value)

        while self.peek() != "@":
            if self.peek() == "":
                raise _Fail
            start = self.pos
            if self.peek(2) == "$0":
                self.take(2)
                add(str(self.number()))
                continue
            if self.peek().isdigit():
                index = int(self.take())
                if index >= len(arg_types):
                    raise _Fail
                add(arg_types[index])
                continue
            value = self.type(inner)
            if self.pos - start > 1 and len(arg_types) < 10:
                arg_types.append(value)
            add(value)
        self.take()
        self.depth -= 1
        text = ",".join(args)
        return f"{name}<{text}{' ' if text.endswith('>') else ''}>"

    def name(self, names: list[str]) -> str:
        """A qualified name: fragments up to the terminating ``@``, innermost first."""
        self.enter()
        parts: list[str] = []
        size = 0

        def add(fragment: str) -> None:
            nonlocal size
            size += len(fragment) + 2
            if size > MAX_DEMANGLED:
                raise _Fail
            parts.append(fragment)

        while True:
            head = self.peek()
            if head == "":
                raise _Fail
            if head == "@":
                self.take()
                break
            if head.isdigit():
                index = int(self.take())
                if index >= len(names):
                    raise _Fail
                add(names[index])
                continue
            if self.peek(2) == "?$":
                self.take(2)
                fragment = self.template(names)
            elif head == "?":
                raise _Fail  # special names (operators, anonymous namespaces) are left raw
            else:
                fragment = self.identifier()
            if fragment not in names and len(names) < 10:
                names.append(fragment)
            add(fragment)
        if not parts:
            raise _Fail
        self.depth -= 1
        return "::".join(reversed(parts))

    def type(self, names: list[str]) -> str:
        self.enter()
        head = self.peek()
        if self.peek(3) == "$$T":
            self.take(3)
            result = _MSVC_BASIC["$$T"]
        elif self.peek(2) in _MSVC_BASIC and head == "_":
            result = _MSVC_BASIC[self.take(2)]
        elif head in _MSVC_RECORDS:
            self.take()
            result = f"{_MSVC_RECORDS[head]} {self.name(names)}"
        elif head == "W":
            self.take()
            if self.take() != "4":
                raise _Fail
            result = f"enum {self.name(names)}"
        elif head in _MSVC_POINTERS:
            self.take()
            result = self.pointer(head, names)
        elif head in _MSVC_BASIC:
            self.take()
            result = _MSVC_BASIC[head]
        else:
            raise _Fail
        self.depth -= 1
        return self.bounded(result)

    def pointer(self, kind: str, names: list[str]) -> str:
        while self.peek() in ("E", "F", "I"):  # __ptr64, __unaligned, __restrict
            self.take()
        cv = self.take()
        if cv not in _MSVC_CV:
            raise _Fail
        pointee = self.type(names)
        qualifier = _MSVC_CV[cv]
        base = f"{qualifier} {pointee}" if qualifier else pointee
        return self.bounded(f"{base} {_MSVC_POINTERS[kind]}")


def msvc_type_name(raw: str | None) -> str | None:
    """Readable form of an MSVC RTTI type name, ``None`` when it cannot be decoded."""
    if not isinstance(raw, str) or not raw.startswith(".") or len(raw) > MAX_MANGLED:
        return None
    parser = _MsvcParser(raw)
    parser.pos = 1
    try:
        if parser.peek(2) == "?A":
            parser.take(2)
        result = parser.type([])
    except (_Fail, ValueError):
        return None
    if parser.pos != len(raw):
        return None
    return result


def pretty_rtti_name(raw: str | None) -> str | None:
    """:func:`msvc_type_name`, or ``raw`` unchanged when it cannot be decoded."""
    if raw is None:
        return None
    return msvc_type_name(raw) or raw


def catch_declarator(type_name: str | None, adjectives: int) -> str | None:
    """``type_name`` with the ``const``/``volatile``/``&`` adjectives of an MSVC ``HandlerType``."""
    if type_name is None:
        return None
    qualifiers = [word for bit, word in ((0x01, "const"), (0x02, "volatile")) if adjectives & bit]
    text = " ".join(qualifiers + [type_name])
    if adjectives & 0x08:
        text += " &"
    return text


# ------------------------------------------------------------------- Itanium


class _ItaniumParser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0
        self.depth = 0
        self.subs: list[str] = []

    def peek(self, count: int = 1) -> str:
        return self.text[self.pos : self.pos + count]

    def take(self, count: int = 1) -> str:
        if self.pos + count > len(self.text):
            raise _Fail
        piece = self.text[self.pos : self.pos + count]
        self.pos += count
        return piece

    def enter(self) -> None:
        self.depth += 1
        if self.depth > _MAX_DEPTH:
            raise _Fail

    def leave(self) -> None:
        self.depth -= 1

    def bounded(self, text: str) -> str:
        if len(text) > MAX_DEMANGLED:
            raise _Fail
        return text

    def remember(self, value: str) -> None:
        if len(self.subs) < 256:
            self.subs.append(value)

    def number(self) -> int:
        start = self.pos
        while self.peek().isdigit():
            self.pos += 1
        if self.pos == start or self.pos - start > 6:
            raise _Fail
        return int(self.text[start : self.pos])

    def source_name(self) -> str:
        length = self.number()
        if length <= 0:
            raise _Fail
        name = self.take(length)
        if name.startswith("_GLOBAL__N"):
            return "(anonymous namespace)"
        if not re.fullmatch(r"[A-Za-z_$][A-Za-z0-9_$.]*", name):
            raise _Fail
        return name

    def substitution(self) -> str:
        self.take()  # 'S'
        head = self.peek()
        if head == "_":
            self.take()
            index = 0
        elif head.isdigit() or "A" <= head <= "Z":
            value = 0
            while self.peek() != "_":
                char = self.take()
                if char.isdigit():
                    value = value * 36 + int(char)
                elif "A" <= char <= "Z":
                    value = value * 36 + ord(char) - ord("A") + 10
                else:
                    raise _Fail
            self.take()
            index = value + 1
        else:
            raise _Fail
        if index >= len(self.subs):
            raise _Fail
        return self.subs[index]

    def template_args(self) -> str:
        self.take()  # 'I'
        args = []
        size = 0
        while self.peek() != "E":
            if self.peek() == "":
                raise _Fail
            value = self.literal() if self.peek() == "L" else self.type()
            size += len(value) + 2
            if size > MAX_DEMANGLED:
                raise _Fail
            args.append(value)
        self.take()
        text = ", ".join(args)
        return f"<{text}{' ' if text.endswith('>') else ''}>"

    def literal(self) -> str:
        self.take()  # 'L'
        kind = self.type()
        negative = self.peek() == "n"
        if negative:
            self.take()
        value = self.number()
        if self.take() != "E":
            raise _Fail
        if kind == "bool":
            return "true" if value else "false"
        prefix = "-" if negative else ""
        suffix = {"unsigned int": "u", "long": "l", "unsigned long": "ul"}.get(kind, "")
        return f"{prefix}{value}{suffix}" if kind in ("int", "unsigned int", "long", "unsigned long") else f"({kind}){prefix}{value}"

    def unqualified(self, prefix: str | None) -> str:
        if self.peek().isdigit():
            name = self.source_name()
        else:
            raise _Fail
        return name if prefix is None else f"{prefix}::{name}"

    def nested(self) -> str:
        self.take()  # 'N'
        qualifiers = []
        while self.peek() in ("r", "V", "K"):
            qualifiers.append(self.take())
        prefix: str | None = None
        while self.peek() != "E":
            head = self.peek()
            if head == "":
                raise _Fail
            if head == "S" and self.peek(2) == "St":
                self.take(2)
                prefix = "std"
                continue
            if head == "S" and self.peek(2) in _ITANIUM_STD:
                prefix = _ITANIUM_STD[self.take(2)]  # an abbreviation is never a substitution candidate
                continue
            if head == "S":
                prefix = self.substitution()
                continue
            if head == "I":
                if prefix is None:
                    raise _Fail
                prefix = self.bounded(prefix + self.template_args())
                self.remember(prefix)
                continue
            prefix = self.bounded(self.unqualified(prefix))
            self.remember(prefix)
        self.take()
        if prefix is None:
            raise _Fail
        return prefix

    def type(self) -> str:
        self.enter()
        head = self.peek()
        result: str
        if head in _ITANIUM_BUILTIN:
            self.take()
            result = _ITANIUM_BUILTIN[head]
        elif self.peek(2) in _ITANIUM_D_BUILTIN:
            result = _ITANIUM_D_BUILTIN[self.take(2)]
        elif head in ("P", "R", "O"):
            self.take()
            inner = self.type()
            result = self.bounded(f"{inner} {'*' if head == 'P' else '&' if head == 'R' else '&&'}")
            self.remember(result)
        elif head in ("K", "V", "r"):
            qualifiers = []
            while self.peek() in ("r", "V", "K"):
                qualifiers.append({"r": "restrict", "V": "volatile", "K": "const"}[self.take()])
            inner = self.type()
            result = self.bounded(" ".join(sorted(qualifiers, key=["const", "volatile", "restrict"].index) + [inner]))
            self.remember(result)
        elif head == "N":
            result = self.nested()
        elif head == "S" and self.peek(2) == "St":
            self.take(2)
            result = self.unqualified("std")
            self.remember(result)
            if self.peek() == "I":
                result = self.bounded(result + self.template_args())
                self.remember(result)
        elif head == "S" and self.peek(2) in _ITANIUM_STD:
            result = _ITANIUM_STD[self.take(2)]  # an abbreviation is never a substitution candidate
            if self.peek() == "I":
                result = self.bounded(result + self.template_args())
                self.remember(result)
        elif head == "S":
            result = self.substitution()
            if self.peek() == "I":
                result = self.bounded(result + self.template_args())
                self.remember(result)
        elif head.isdigit():
            result = self.source_name()
            self.remember(result)
            if self.peek() == "I":
                result = self.bounded(result + self.template_args())
                self.remember(result)
        else:
            raise _Fail
        self.leave()
        return self.bounded(result)


def itanium_type_name(mangled: str | None) -> str | None:
    """Readable form of an Itanium ``<type>`` encoding (``N3foo3BarE`` -> ``foo::Bar``).

    A leading ``*`` (GCC's marker for types local to one translation unit) and
    a ``_ZTI``/``_ZTS`` prefix are accepted.  ``None`` when it cannot be decoded.
    """
    if not isinstance(mangled, str) or not mangled or len(mangled) > MAX_MANGLED:
        return None
    text = mangled.lstrip("*")
    for prefix in ("_ZTI", "_ZTS"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    parser = _ItaniumParser(text)
    try:
        result = parser.type()
    except (_Fail, ValueError):
        return None
    if parser.pos != len(text):
        return None
    return result
