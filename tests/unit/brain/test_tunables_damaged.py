"""#838 10.1 and 7.6 (A-72): a ``tunables.toml`` that does not parse, a value of the wrong type, and the repair a yes runs.

The file is never written without the yes (``repair_from_copy``). Synthetic names only; ``KINDLED_HOME`` is a tmp dir.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import pytest

from brain import tunables
from brain.utils import toml_io
from tests.unit.brain.health.test_unreadable_838 import Locked

_FILE = "tunables.toml"
_COPY = "tunables.toml.bak1"
_NOTICE = "tunables.notice.json"
_MARK = "\ufffd".encode()

_REG = {"a.n": 1, "a.s": "d", "a.f": 1.5, "a.l": ["x"]}
_GOOD = b'# default: 1\n"a.n" = 7\n"a.s" = "mine"  # note\n"a.f" = 2.5\n"a.l" = ["y"]\n'
_SECTIONS = b'[a]\nn = 7\ns = "mine"\n[b]\nn = 3\n'
_SECTION_REG = {"a.n": 1, "a.s": "d", "b.n": 2}


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    tunables._reset_for_tests()
    yield tmp_path
    tunables._reset_for_tests()


@pytest.fixture
def persona(home):
    folder = home / "personas" / "bob"
    folder.mkdir(parents=True)
    return folder


def _register(registry):
    for key, default in registry.items():
        tunables.register(key, default)


def _kept(persona: Path) -> list[bytes]:
    return [p.read_bytes() for p in persona.glob("damaged_files/*/" + _FILE)]


def _line(text: bytes, old: bytes, new: bytes) -> bytes:
    assert old in text
    return text.replace(old, new, 1)


def _case(damaged, used, repaired, *, copy=_GOOD, registry=_REG, defaulted=()):
    """``used``: {name: (value, source)} for the names that are not ``("file", the good value)``."""
    return (registry, copy, damaged, used, repaired, set(defaulted))


_N = ("a.n", b'"a.n" = 7\n')
_CASES = {
    "one-bad-line": _case(
        _line(_line(_GOOD, _N[1], b'"a.n" = = 7\n'), b"2.5", b"9.5"),
        {"a.n": (7, "copy"), "a.f": (9.5, "file")},
        _line(_GOOD, b"2.5", b"9.5"),
    ),
    "crlf-and-bom": _case(
        b"\xef\xbb\xbf" + _line(_GOOD, _N[1], b'"a.n" = = 7\n').replace(b"\n", b"\r\n"),
        {"a.n": (7, "copy")},
        b"\xef\xbb\xbf" + _GOOD.replace(b"\n", b"\r\n"),
    ),
    "lost-quote": _case(
        _line(_GOOD, b'"mine"  # note', b'"mine  # note'),
        {"a.s": ("mine", "copy")},
        _line(_GOOD, b'"mine"  # note', b'"mine"'),
    ),
    "open-list": _case(_line(_GOOD, _N[1], b'"a.n" = [7\n'), {"a.n": (7, "copy")}, _GOOD),
    "open-triple-quote": _case(
        _line(_GOOD, b'"mine"  # note\n', b'"""mine\nmore of it\na.f = 9.5\n'),
        {"a.s": ("mine", "copy")},
        _line(_GOOD, b'"mine"  # note\n', b'"mine"\n# more of it\n# a.f = 9.5\n\n'),
    ),
    "copy-value-of-the-wrong-type": _case(
        _line(_GOOD, _N[1], b'"a.n" = = 7\n'),
        {"a.n": (1, "default")},
        _line(_GOOD, _N[1], b'"a.n" = 1\n'),
        copy=_line(_GOOD, _N[1], b'"a.n" = "x"\n'),
        defaulted=["a.n"],
    ),
    "given-twice": _case(
        _line(_GOOD, _N[1], b'"a.n" = 8\n"a.n" = 9\n'),
        {"a.n": (7, "copy")},
        _line(_GOOD, _N[1], b'"a.n" = 7\n# "a.n" = 9\n\n'),
    ),
    "twice-the-same-value": _case(
        _line(_GOOD, _N[1], b'"a.n" = 9\n"a.n" = 9\n'),
        {"a.n": (9, "file")},
        _line(_GOOD, _N[1], b'"a.n" = 9\n# "a.n" = 9\n\n'),
    ),
    "bad-byte-in-a-comment": _case(_line(_GOOD, b"# note", b"# no\xffte"), {}, _line(_GOOD, b"# note", b"# no" + _MARK + b"te")),
    "damaged-name-with-a-remark": _case(
        _line(_GOOD, _N[1], b'"a.\x00" = 7  # r\n'),
        {"a.n": (7, "copy")},
        _line(_GOOD, _N[1], b'# "a.' + _MARK + b'" = 7  # r\n\n') + b'\n# default: 1\n"a.n" = 7\n',
    ),
    "unknown-name": _case(_GOOD + b'"x.y" = = 1\n', {}, _GOOD + b'# "x.y" = = 1\n'),
    "setting-the-copy-lacks": _case(
        _line(_GOOD, b"2.5", b"2..5"),
        {"a.f": (1.5, "default")},
        _line(_GOOD, b"2.5", b"1.5"),
        copy=_line(_GOOD, b'"a.f" = 2.5\n', b""),
        defaulted=["a.f"],
    ),
    "a-line-lost-in-a-comment": _case(
        _line(_GOOD, b'# note\n"a.f" = 2.5\n', b"# no\x00\x00\x00\x00\n"),
        {"a.f": (1.5, "default")},
        _line(_GOOD, b'# note\n"a.f" = 2.5\n', b"# no" + _MARK + b"\n") + b'\n# default: 1.5\n"a.f" = 1.5\n',
        copy=_line(_GOOD, b'"a.f" = 2.5\n', b""),
        defaulted=["a.f"],
    ),
    "wiped-stretch": _case(
        _line(_GOOD, b'"a.n" = 7\n"a.s" = "mine"  # note\n', b"\x00\x00\x00\x00\x00"),
        {"a.n": (7, "copy"), "a.s": ("mine", "copy"), "a.f": (2.5, "copy")},
        b'# default: 1\n# ' + _MARK + b'"a.f" = 2.5\n\n"a.l" = ["y"]\n\n# default: 1\n"a.n" = 7\n'
        b'\n# default: "d"\n"a.s" = "mine"\n\n# default: 1.5\n"a.f" = 2.5\n',
    ),
    "name-reads-before-the-wiped-stretch": _case(
        _line(_GOOD, b'7\n"a.s" = "mine"  # note\n', b"\x00\x00\x00\x00\x00"),
        {"a.n": (7, "copy"), "a.s": ("mine", "copy"), "a.f": (2.5, "copy")},
        b'# default: 1\n"a.n" = 7\n"a.l" = ["y"]\n\n# default: "d"\n"a.s" = "mine"\n\n# default: 1.5\n"a.f" = 2.5\n',
    ),
    "nothing-reads": _case(
        b"\x00\x00\x00\x00", {"a.n": (7, "copy"), "a.s": ("mine", "copy"), "a.f": (2.5, "copy"), "a.l": (["y"], "copy")}, _GOOD
    ),
    "bad-byte-in-a-closed-list": _case(
        _line(_GOOD, b'["y"]', b'[\n  "y\xff",\n]'), {"a.l": (["y"], "copy")}, _GOOD
    ),
    "bad-byte-in-a-closed-text": _case(
        _line(_GOOD, b'"mine"  # note', b'"""mi\xffne\nmore"""'),
        {"a.s": ("mine", "copy")},
        _line(_GOOD, b'"mine"  # note', b'"mine"'),
    ),
    "white-space-is-tomls": _case(_GOOD + b"\x0c\n", {}, _GOOD + b"# \n"),  # not blank to TOML: a damaged line
    "arrays-of-tables-and-empty-tables-stay": _case(
        _line(_GOOD, _N[1], b'"a.n" = = 7\n') + b"z = {}\n[[x]]\nk = 1\n", {"a.n": (7, "copy")}, _GOOD + b"z = {}\n[[x]]\nk = 1\n"
    ),
    "broken-header": _case(
        _line(_SECTIONS, b"[b]", b"[b"),
        {"b.n": (3, "copy")},
        b'# default: 2\n"b.n" = 3\n\n[a]\nn = 7\ns = "mine"\n# [b\n# n = 3\n',
        copy=_SECTIONS,
        registry=_SECTION_REG,
    ),
    "zeroed-header": _case(
        _line(_SECTIONS, b"[b]", b"\x00\x00\x00"),
        {"b.n": (3, "copy")},
        b'# default: 2\n"b.n" = 3\n\n[a]\nn = 7\ns = "mine"\n# ' + _MARK + b"\n# n = 3\n",
        copy=_SECTIONS,
        registry=_SECTION_REG,
    ),
    "line-break-lost-before-a-header": _case(
        b'# hello\x00[a]\nn = 9\n"a.s" = "mine"\n',
        {"a.n": (7, "copy")},
        b"# hello" + _MARK + b'[a]\n# n = 9\n\n"a.s" = "mine"\n\n# default: 1\n"a.n" = 7\n',
        copy=b'[a]\nn = 7\ns = "mine"\n',
        registry={"a.n": 1, "a.s": "d"},
    ),
    "section-given-twice": _case(
        b'[a]\nn = 7\n[a]\ns = "mine"\n', {}, None, copy=b'[a]\nn = 7\ns = "mine"\n', registry={"a.n": 1, "a.s": "d"}
    ),
}


@pytest.mark.large_grid(reason="A-72 asks each damage with and without a startup copy", ids=48)
@pytest.mark.parametrize("with_copy", [True, False], ids=["copy", "no-copy"])
@pytest.mark.parametrize("case", _CASES)
def test_a_damaged_file_is_read_in_part_left_alone_and_repaired_only_on_a_yes(home, persona, case, with_copy):
    registry, copy, damaged, differing, repaired, defaulted = _CASES[case]
    _register(registry)
    (home / _FILE).write_bytes(damaged)
    if with_copy:
        (home / _COPY).write_bytes(copy)
    good = toml_io.flatten_toml(toml_io.parse_toml(copy.decode()))
    expected = {name: differing.get(name, (good.get(name), "file")) for name in registry}
    if not with_copy:
        expected = {name: (registry[name], "default") if e[1] == "copy" else e for name, e in expected.items()}

    for _start in range(3):
        tunables.sync_file(startup_copy=True)
        assert tunables.reading() == expected

    assert (home / _FILE).read_bytes() == damaged
    assert (home / _COPY).exists() == with_copy and (not with_copy or (home / _COPY).read_bytes() == copy)
    notice = tunables.current_notice()
    assert notice["kind"] == "unreadable" and notice["line"]
    assert notice["from_copy"] == sorted(name for name, e in expected.items() if e[1] == "copy")

    report = tunables.repair_from_copy(persona)

    if not with_copy or repaired is None:
        assert not report["changed"] and report["refused"] and report["line"]
        assert (home / _FILE).read_bytes() == damaged and _kept(persona) == []
        return
    assert (home / _FILE).read_bytes() == repaired
    assert _kept(persona) == [damaged]
    assert set(report.get("default", {})) == defaulted
    assert tunables.current_notice() is None


_APP_REG = {"a.n": 1, "a.s": "d", "a.f": 1.5}


def _app_file(home: Path) -> bytes:
    for key, default in _APP_REG.items():
        tunables.register(key, default, description=f"The {key} thing.")
    tunables.sync_file()
    tunables.set_values({"a.n": 7, "a.s": "mine", "a.f": 2.5})
    return (home / _FILE).read_bytes()


@pytest.mark.parametrize("part", range(8))
def test_one_damaged_character_anywhere_costs_no_setting(home, part):
    good = _app_file(home)
    values = toml_io.flatten_toml(toml_io.parse_toml(good.decode()))
    registry = {**_APP_REG, "chat.idle_lull_seconds": values["chat.idle_lull_seconds"]} if "chat.idle_lull_seconds" in values else _APP_REG
    for at in range(part, len(good), 8):
        damaged = good[:at] + b"\x00" + good[at + 1 :]
        data, report = toml_io.repair_toml(damaged, good, registry, lambda *_: [], lambda *_: True)
        assert data is not None, (at, report)
        assert toml_io.flatten_toml(toml_io.parse_toml(data.decode())) == values, at


def test_a_default_that_changed_since_the_copy_is_still_followed_after_the_repair(home, persona):
    copy = b'# default: 1\n"a.n" = 1\n'
    tunables.register("a.n", 5)
    (home / _FILE).write_bytes(b'# default: 1\n"a.n" = =\n')
    (home / _COPY).write_bytes(copy)

    tunables.repair_from_copy(persona)
    assert (home / _FILE).read_bytes() == copy

    tunables.sync_file()
    assert tunables.get_tunable("a.n", 5) == 5


def test_a_value_replaced_in_place_gets_the_copys_default_line(home, persona):
    tunables.register("a.n", 5)
    (home / _FILE).write_bytes(b'"a.n" = =\n')
    (home / _COPY).write_bytes(b'# default: 1\n"a.n" = 7\n')

    tunables.repair_from_copy(persona)

    assert (home / _FILE).read_bytes() == b'# default: 1\n"a.n" = 7\n'


def test_the_other_spelling_that_takes_over_is_named(home, persona):
    tunables.register("a.n", 0)
    (home / _COPY).write_bytes(b'"a.n" = 1\n[a]\nn = 2\n')
    (home / _FILE).write_bytes(b'"a\x00n" = 1\n[a]\nn = 2\n')

    report = tunables.repair_from_copy(persona)

    assert report["changed"] and report["took_over"] == ["a.n"]


def test_the_repair_says_what_it_did_in_the_log(home, persona, caplog):
    _register(_REG)
    (home / _FILE).write_bytes(_line(_GOOD, _N[1], b'"a.n" = = 7\n'))
    (home / _COPY).write_bytes(_GOOD)
    with caplog.at_level(logging.WARNING, logger="brain.tunables"):
        report = tunables.repair_from_copy(persona)
    said = caplog.records[-1].getMessage()
    assert "repaired" in said and "{'a.n': 7}" in said and report["kept"] in said


@pytest.mark.parametrize("linked", [False, True], ids=["plain", "linked"])
def test_a_file_that_cannot_be_read_gets_the_whole_copy_unless_it_is_a_link(home, persona, monkeypatch, linked):
    _register(_REG)
    newer = _line(_GOOD, b"2.5", b"9.5")
    if linked:
        (home / "elsewhere.toml").write_bytes(newer)
        (home / _FILE).symlink_to(home / "elsewhere.toml")
    else:
        (home / _FILE).write_bytes(newer)
    (home / _COPY).write_bytes(_GOOD)
    real = toml_io.read_bytes_stat

    def locked(path):
        if Path(path).name == _FILE:
            raise PermissionError(13, "locked", str(path))
        return real(path)

    monkeypatch.setattr(toml_io, "read_bytes_stat", locked)
    report = tunables.repair_from_copy(persona)

    assert report["changed"] is not linked
    assert (home / _FILE).read_bytes() == (newer if linked else _GOOD)
    assert _kept(persona) == ([] if linked else [newer])


def test_a_linked_damaged_file_keeps_the_damaged_bytes_not_a_link_to_the_repair(home, persona):
    _register(_REG)
    damaged = _line(_GOOD, _N[1], b'"a.n" = = 7\n')
    (home / "elsewhere.toml").write_bytes(damaged)
    (home / _FILE).symlink_to("elsewhere.toml")
    (home / _COPY).write_bytes(_GOOD)

    tunables.repair_from_copy(persona)

    assert (home / _FILE).is_symlink() and (home / "elsewhere.toml").read_bytes() == _GOOD
    assert _kept(persona) == [damaged]


def test_a_write_that_fails_changes_nothing_and_keeps_nothing(home, persona, monkeypatch):
    _register(_REG)
    damaged = _line(_GOOD, _N[1], b'"a.n" = = 7\n')
    (home / _FILE).write_bytes(damaged)
    (home / _COPY).write_bytes(_GOOD)

    def full(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(toml_io, "write_toml_text", full)
    report = tunables.repair_from_copy(persona)

    assert not report["changed"] and "disk full" in report["refused"]
    assert (home / _FILE).read_bytes() == damaged and _kept(persona) == []


def test_a_file_that_parses_again_by_the_time_of_the_yes_is_not_touched(home, persona):
    _register(_REG)
    (home / _FILE).write_bytes(b'"a.n" = 9\n')
    (home / _COPY).write_bytes(_GOOD)

    report = tunables.repair_from_copy(persona)

    assert not report["changed"]
    assert (home / _FILE).read_bytes() == b'"a.n" = 9\n' and _kept(persona) == []


def test_a_new_name_and_a_new_copy_are_seen_while_the_damaged_file_is_unchanged(home):
    (home / _FILE).write_bytes(b'"a.s" = """\n"a.n" = 3\n')
    assert tunables.get_tunable("a.s", "d") == "d"  # "a.n" is not registered yet, so its line does not count
    assert tunables.get_tunable("a.n", 1) == 3

    (home / _COPY).write_bytes(b'"a.s" = "mine"\n')
    assert tunables.get_tunable("a.s", "d") == "mine"


_BEFORE = b'"a.n" = 7\n"a.f" = 2.5\n"a.l" = ["y"]\n'
# (the wrong entry in place of the good one, the setting, whether the app can change it in place)
_WRONG = {
    "text-for-a-number": (b'"a.n" = 7', b'"a.n" = "seven"', "a.n", True),
    "bool-for-a-float": (b'"a.f" = 2.5', b'"a.f" = true', "a.f", True),
    "text-for-a-list": (b'"a.l" = ["y"]', b'"a.l" = "y"', "a.l", True),
    "empty-table": (b'"a.f" = 2.5', b'"a.f" = {}', "a.f", False),
    "inline-table": (b'"a.f" = 2.5', b'"a.f" = {z=1}', "a.f", False),
    "header-table": (b'"a.f" = 2.5\n"a.l" = ["y"]\n', b'"a.l" = ["y"]\n[a.f]\n', "a.f", False),
    "several-lines": (b'"a.n" = 7', b'"a.n" = [\n7]', "a.n", False),
    "two-spellings": (b'"a.n" = 7\n', b'"a.n" = "x"\n[a]\nn = 7\n', "a.n", False),
}


@pytest.mark.large_grid(reason="A-72 asks each wrong value with and without a startup copy", ids=16)
@pytest.mark.parametrize("with_copy", [True, False], ids=["copy", "no-copy"])
@pytest.mark.parametrize("case", _WRONG)
def test_a_wrong_value_reads_from_the_copy_and_never_replaces_the_good_one(home, persona, case, with_copy):
    old, new, name, editable = _WRONG[case]
    registry = {key: _REG[key] for key in ("a.n", "a.f", "a.l")}
    _register(registry)
    if with_copy:
        (home / _COPY).write_bytes(_BEFORE)
    good = toml_io.flatten_toml(toml_io.parse_toml(_BEFORE.decode()))
    other = "a.n" if name != "a.n" else "a.f"
    changed = {"a.n": (b'"a.n" = 7', b'"a.n" = 8'), "a.f": (b'"a.f" = 2.5', b'"a.f" = 8.5')}[other]
    (home / _FILE).write_bytes(_line(_line(_BEFORE, old, new), *changed))
    # With no copy, the first start makes one holding the default, where the entry can be changed in place.
    copied_here = with_copy or editable
    expected = (good[name] if with_copy else registry[name], "copy" if copied_here else "default")

    for _start in range(3):
        tunables.sync_file(startup_copy=True)
        assert tunables.reading()[name] == expected

    assert new.split(b"\n")[0] in (home / _FILE).read_bytes()
    notice = tunables.current_notice()
    assert notice["kind"] == "wrong_type" and notice["settings"] == [name]
    assert notice["from_copy"] == ([name] if copied_here else [])
    if editable:  # the copy takes the other change and keeps a good value here
        copied = toml_io.read_toml(home / _COPY)
        assert copied[name] == expected[0] and copied[other] in (8, 8.5)
    else:
        assert (home / _COPY).exists() == with_copy and (not with_copy or (home / _COPY).read_bytes() == _BEFORE)
    assert not tunables.repair_from_copy(persona)["changed"] and _kept(persona) == []

    (home / _FILE).write_bytes(_BEFORE)
    assert tunables.current_notice() is None
    assert tunables.reading()[name] == (good[name], "file")


def test_a_setting_a_parsing_file_does_not_have_is_its_default_not_the_copys(home):
    tunables.register("a.n", 1)
    (home / _COPY).write_bytes(_GOOD)
    (home / _FILE).write_bytes(b'"x.y" = 1\n')

    assert tunables.reading() == {"a.n": (1, "default")}


@pytest.mark.parametrize("emptied", [b"", b"# mine\n[a]\n"], ids=["zero-bytes", "comments-and-a-header"])
def test_a_file_with_no_settings_is_left_alone_until_a_yes_puts_the_copy_back(home, persona, emptied):
    tunables.register("a.n", 1)
    (home / _COPY).write_bytes(_GOOD)
    (home / _FILE).write_bytes(emptied)

    for _start in range(2):
        tunables.sync_file(startup_copy=True)

        assert tunables.reading() == {"a.n": (7, "copy")}
    assert ((home / _FILE).read_bytes(), (home / _COPY).read_bytes()) == (emptied, _GOOD)
    assert tunables.current_notice()["reason"] == "the file has no settings in it" and tunables.question_open()
    with pytest.raises(tunables.TunablesWriteError) as refused:
        tunables.set_values({"a.n": 3})
    assert str(refused.value) == f"{home / _FILE} has no settings in it; it was left as it is"
    tunables.refuse_question()  # a "no" is asked again at the next start
    tunables.look_at_question(at_start=True)
    assert tunables.question_open()

    assert tunables.repair_from_copy(persona)["changed"]
    assert (home / _FILE).read_bytes() == _GOOD and _kept(persona) == [emptied]


def test_a_copy_that_cannot_be_read_counts_as_holding_settings(home, monkeypatch):
    tunables.register("a.n", 1)
    (home / _COPY).write_bytes(_GOOD)
    (home / _FILE).write_bytes(b"")
    locked = Locked(monkeypatch)
    locked.lock(home / _COPY)

    for _start in range(2):
        tunables.sync_file(startup_copy=True)
        tunables.look_at_question(at_start=True)

        assert tunables.reading() == {"a.n": (1, "default")} and not tunables.question_open()
    words = tunables.repair_on_yes(home)[1]
    assert "no saved copy" in words and "by hand" not in words
    assert (home / _FILE).read_bytes() == b""
    locked.unlock()
    tunables.look_at_question(at_start=False)

    assert tunables.reading() == {"a.n": (7, "copy")} and tunables.question_open()
    assert (home / _COPY).read_bytes() == _GOOD


def test_a_wrong_value_typed_while_the_bridge_runs_gets_its_notice(home):
    tunables.register("a.n", 1)
    (home / _FILE).write_bytes(b'"a.n" = "x"\n')

    assert tunables.get_tunable("a.n", 1) == 1

    assert tunables.current_notice()["settings"] == ["a.n"]
    assert (home / _NOTICE).exists()

    tunables._reset_for_tests()  # a process that does not know the name keeps the notice
    tunables.sync_file()
    assert tunables.current_notice()["settings"] == ["a.n"]


def test_reading_the_notice_never_waits_for_the_settings_lock(home):
    """A read holds the settings lock while it takes the notice file's: the notice side must not want it (a deadlock)."""
    tunables.register("a.n", 1)
    (home / _FILE).write_bytes(b'"a.n" = "x"\n')
    tunables.get_tunable("a.n", 1)
    found = []
    reader = threading.Thread(target=lambda: found.append(tunables.current_notice()), daemon=True)

    with tunables._lock:
        reader.start()
        reader.join(1.5)
        assert found and found[0]["settings"] == ["a.n"]
