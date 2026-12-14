"""TryRegion / Handler models and their (untrusted) JSON form."""

from __future__ import annotations

import json

import pytest

from exception_flow.core.errors import ParseError
from exception_flow.core.models import (
    HANDLER_KINDS,
    Handler,
    TryRegion,
    regions_from_json,
    regions_to_json,
    sort_regions,
)


def sample() -> list[TryRegion]:
    return [
        TryRegion(0x1010, 0x1020, [Handler(0x1030, "except", None, 0x2000)], "x64-seh", 0x1000, 1),
        TryRegion(0x1010, 0x1018, [Handler(0x2010, "finally")], "x64-seh", 0x1000, 0),
        TryRegion(0x3000, 0x3010, [Handler(0x4000, "catch", "class std::runtime_error"), Handler(0x4010, "catch_all")],
                  "msvc-fh4", 0x2F00, 1),  # fmt: skip
        TryRegion(0x5000, 0x5004, [Handler(0x5100, "cleanup"), Handler(0x5100, "exception_spec")], "dwarf-lsda"),
    ]


def test_describe():
    descriptions = [region.describe() for region in sample()]
    assert descriptions == [
        "0x1010-0x1020 (scope #1): __except (filter 0x2000) -> 0x1030",
        "0x1010-0x1018 (scope #0): __finally -> 0x2010",
        "0x3000-0x3010 (state 1): catch (class std::runtime_error) -> 0x4000; catch (...) -> 0x4010",
        "0x5000-0x5004: cleanup -> 0x5100; exception specification throw(nothing) -> 0x5100",
    ]
    assert Handler(1, "except").describe() == "__except (EXCEPTION_EXECUTE_HANDLER) -> 0x1"
    assert Handler(1, "catch").describe() == "catch (?) -> 0x1"


def test_region_geometry():
    region = sample()[0]
    assert region.size == 0x10 and region.contains(0x1010) and not region.contains(0x1020)
    assert region.overlaps(0x101F, 0x1030) and not region.overlaps(0x1020, 0x1030)
    assert TryRegion(5, 5).size == 0 and TryRegion(5, 5).handlers == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"addr": -1, "kind": "catch"},
        {"addr": 1 << 64, "kind": "catch"},
        {"addr": True, "kind": "catch"},
        {"addr": 1, "kind": "throw"},
        {"addr": 1, "kind": "catch", "type_name": 5},
        {"addr": 1, "kind": "catch", "type_name": "x" * 5000},
        {"addr": 1, "kind": "except", "filter_addr": "0x10"},
    ],
)
def test_handler_validation(kwargs):
    with pytest.raises(ParseError):
        Handler(**kwargs)


@pytest.mark.parametrize(
    "args",
    [
        (0x20, 0x10),
        (-1, 0x10),
        (0, 1, "not a list"),
        (0, 1, [object()]),
        (0, 1, [Handler(1, "catch")] * 5000),
        (0, 1, [], "elsewhere"),
        (0, 1, [], "", "0"),
        (0, 1, [], "", None, -3),
        (0, 1, [], "", None, 1 << 40),
    ],
)
def test_region_validation(args):
    with pytest.raises(ParseError):
        TryRegion(*args)


def test_dict_and_json_round_trip():
    regions = sample()
    assert [TryRegion.from_dict(r.to_dict()) for r in regions] == regions
    text = regions_to_json(regions)
    assert regions_from_json(text) == regions
    assert json.loads(text)[0]["handlers"][0] == {
        "addr": 0x1030, "kind": "except", "type_name": None, "filter_addr": 0x2000, "object_offset": None,
        "frame_offset": None, "continuations": [], "spec_types": [], "landing_pad": None,
    }  # fmt: skip
    assert regions_to_json(regions_from_json(text)) == text  # deterministic


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "{}",
        "[1]",
        "[" * 100000,
        json.dumps([{"start_addr": 1}]),
        json.dumps([{**sample()[0].to_dict(), "extra": 1}]),
        json.dumps([{**sample()[0].to_dict(), "handlers": "x"}]),
        json.dumps([{**sample()[0].to_dict(), "handlers": [{"addr": 1}]}]),
        json.dumps([{**sample()[0].to_dict(), "handlers": [1]}]),
        json.dumps([{**sample()[0].to_dict(), "source": 5}]),
        json.dumps([{**sample()[0].to_dict(), "start_addr": "1"}]),
        json.dumps([{**sample()[0].to_dict(), "end_addr": 0}]),
        json.dumps([{**sample()[0].to_dict(), "handlers": [{"addr": 1, "kind": ["catch"], "type_name": None, "filter_addr": None}]}]),
    ],
)
def test_malformed_json_is_rejected(text):
    with pytest.raises(ParseError):
        regions_from_json(text)


def test_json_limits():
    text = regions_to_json(sample())
    with pytest.raises(ParseError, match="more than 3"):
        regions_from_json(text, max_regions=3)
    with pytest.raises(ParseError):
        regions_from_json(b"[]")  # type: ignore[arg-type]
    assert regions_from_json("[]") == []


def test_sort_regions_is_deterministic_and_deduplicates():
    regions = sample()
    shuffled = [regions[3], regions[0], regions[2], regions[1], regions[0]]
    ordered = sort_regions(shuffled)
    assert ordered == sort_regions(list(reversed(shuffled)))
    assert len(ordered) == 4
    assert [(r.start_addr, r.end_addr) for r in ordered] == [(0x1010, 0x1018), (0x1010, 0x1020), (0x3000, 0x3010), (0x5000, 0x5004)]
    same_range = [TryRegion(1, 2, [Handler(9, "catch")], state=None), TryRegion(1, 2, [Handler(3, "catch")], state=None)]
    assert [r.handlers[0].addr for r in sort_regions(same_range)] == [3, 9]


def test_sort_regions_matches_the_text_keyed_order():
    """Ties on sort_key (regions differing only in personality, flags or enclosing) still order by JSON text."""
    import random

    rng = random.Random(7)
    regions = [
        TryRegion(rng.choice((0x10, 0x20)), 0x40, [Handler(rng.choice((1, 2)), "catch", rng.choice((None, "int")))],
                  "msvc-fh3", 0x10, rng.choice((None, 0, 1)), personality=rng.choice((None, "b", "a", "__gxx")),
                  flags=rng.choice(((), ("ehs",))), enclosing=rng.choice((None, 0)))
        for _ in range(400)
    ]  # fmt: skip
    old: dict[str, TryRegion] = {}
    for region in regions:
        old.setdefault(json.dumps(region.to_dict(), sort_keys=True), region)
    expected = [region for _, region in sorted(old.items(), key=lambda item: (item[1].sort_key(), item[0]))]
    assert sort_regions(regions) == expected and sort_regions(list(reversed(regions))) == expected


def test_sort_regions_does_not_keep_a_text_copy_per_region():
    """Many regions repeating one long shared type name: no full JSON text is kept per region."""
    import tracemalloc

    name = "N" * 4000  # one string, shared by every handler below
    regions = [TryRegion(0x1000 + 0x10 * index, 0x1008 + 0x10 * index, [Handler(0x2000 + h, "catch", name) for h in range(512)],
                         "msvc-fh3", 0x1000, index)
               for index in range(16)]  # fmt: skip
    tracemalloc.start()
    try:
        ordered = sort_regions(regions)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert ordered == regions
    assert peak < 12 * 1024 * 1024  # the old dictionary of JSON texts held about 16 x 2 MB


def test_handler_kinds_are_complete():
    assert set(HANDLER_KINDS) == {"except", "finally", "catch", "catch_all", "cleanup", "exception_spec"}
    for kind in HANDLER_KINDS:
        assert Handler(1, kind).describe().endswith("-> 0x1")


# ------------------------------------------------------ optional details (1.1)


def detailed() -> list[TryRegion]:
    catch = Handler(0x4000, "catch", "const class std::exception &", object_offset=0x28, frame_offset=0x38,
                    continuations=(0x1100, 0x1180))  # fmt: skip
    spec = Handler(0x5100, "exception_spec", spec_types=("int", "std::bad_alloc"))
    pad = Handler(0x5200, "catch", "int", landing_pad=0x5180)
    return [
        TryRegion(0x3000, 0x3010, [catch], "msvc-fh4", 0x2F00, 1, flags=("noexcept", "ehs")),
        TryRegion(0x5000, 0x5004, [spec, pad], "dwarf-lsda", 0x4F00, 2, "__gxx_personality_v0"),
        TryRegion(0x401000, 0x401100, [Handler(0x401050, "finally")], "x86-eh4", 0x401000, 0, flags=("approximate",)),
        TryRegion(0x401234, 0x401234, [Handler(0x401050, "finally")], "x86-eh3", None, 0, flags=("unattributed",)),
        TryRegion(0x401010, 0x401020, [Handler(0x401060, "finally")], "x86-eh4", 0x401000, 2, enclosing=0),
    ]


def test_details_describe_and_round_trip():
    regions = detailed()
    assert regions[0].flags == ("ehs", "noexcept")  # canonical order, duplicates removed
    assert [r.describe() for r in regions] == [
        "0x3000-0x3010 (state 1): catch (const class std::exception &) -> 0x4000 [object at frame+0x28; dispFrame 0x38; "
        "resumes at 0x1100, 0x1180]",
        "0x5000-0x5004 (call site 2): exception specification throw(int, std::bad_alloc) -> 0x5100; catch (int) -> "
        "0x5200 [landing pad 0x5180]",
        "0x401000-0x401100 (whole function; exact range unknown) (level 0): __finally -> 0x401050",
        "table used at 0x401234 (level 0): __finally -> 0x401050",
        "0x401010-0x401020 (level 2 inside level 0): __finally -> 0x401060",
    ]
    assert regions[2].approximate and not regions[2].unattributed and regions[3].unattributed
    assert regions_from_json(regions_to_json(regions)) == regions
    assert Handler(1, "catch", landing_pad=1).describe() == "catch (?) -> 0x1"  # a pad equal to the handler is not repeated
    assert regions[0].handlers[0].describe(lambda a: f"<{a:x}>").endswith("resumes at <1100>, <1180>]")


def test_version_1_0_dictionaries_are_accepted():
    old = {"start_addr": 1, "end_addr": 2, "source": "x64-seh", "function_addr": None, "state": 0,
           "handlers": [{"addr": 3, "kind": "finally", "type_name": None, "filter_addr": None}]}  # fmt: skip
    region = TryRegion.from_dict(old)
    assert region.personality is None and region.flags == () and region.handlers[0].continuations == ()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"object_offset": "8"},
        {"object_offset": 1 << 50},
        {"frame_offset": True},
        {"continuations": "0x10"},
        {"continuations": [-1]},
        {"continuations": list(range(300))},
        {"spec_types": [5]},
        {"spec_types": ["x" * 5000]},
        {"landing_pad": -5},
    ],
)
def test_handler_detail_validation(kwargs):
    with pytest.raises(ParseError):
        Handler(1, "catch", **kwargs)


@pytest.mark.parametrize("kwargs", [{"personality": 5}, {"flags": ["bogus"]}, {"flags": "approximate"}, {"flags": [3]},
                                    {"enclosing": "0"}, {"enclosing": -9}])  # fmt: skip
def test_region_detail_validation(kwargs):
    with pytest.raises(ParseError):
        TryRegion(0, 1, [], "x64-seh", **kwargs)


def test_state_labels_per_source():
    from exception_flow.core.models import state_label

    assert [state_label(source, 2) for source in ("x64-seh", "arm64-seh", "x86-eh3", "x86-eh4", "msvc-fh3",
                                                  "msvc-fh4", "dwarf-lsda", "gnu-seh-lsda", "")] == [  # fmt: skip
        "scope #2", "scope #2", "level 2", "level 2", "state 2", "state 2", "call site 2", "call site 2", "#2",
    ]
    assert state_label("x64-seh", None) == ""
