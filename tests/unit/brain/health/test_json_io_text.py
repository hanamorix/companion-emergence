"""#838 step 8 (spec 3.1, 3.10, 3.11): the heal takes the kind of file, the text read, the one ``.bakN`` function.

Synthetic files under a synthetic home (``KINDLED_HOME``) and persona "Nell"; no real persona is read.
"""

from __future__ import annotations

import ast
import io
import json
import logging
import os
from pathlib import Path

import pytest

from brain import dev_constants
from brain.health import adaptive
from brain.health import json_io as jio
from brain.utils import log_throttle
from tests.source_tree import brain_trees

LOG = dev_constants.HEARTBEAT_LOG_NAME
HEAL = jio.Recovery.HEAL
RESTORE = jio.Recovery.RESTORE
DEFAULT = "starter text\n"


@pytest.fixture(autouse=True)
def _fresh_throttle(monkeypatch):
    monkeypatch.setattr(log_throttle, "_last", {})


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    h = tmp_path / "home"
    (h / "personas" / "Nell").mkdir(parents=True)
    monkeypatch.setenv("KINDLED_HOME", str(h))
    return h


@pytest.fixture
def persona(home) -> Path:
    return home / "personas" / "Nell"


@pytest.fixture
def elsewhere(tmp_path, home) -> Path:
    """A folder under neither the persona folder nor the data home."""
    d = tmp_path / "elsewhere"
    d.mkdir()
    return d


def _text(path: Path, *, default: str = DEFAULT, reset: bool = True, persona: Path | None = None) -> jio.JsonRead:
    return jio.read_text_result(path, default=lambda: default, reset=reset, persona_dir=persona)


def _rows(folder: Path) -> list[dict]:
    log = folder / LOG
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


def _anomalies(folder: Path) -> list[dict]:
    return [a for row in _rows(folder) for a in row["anomalies"]]


def _kept(persona: Path) -> dict[str, bytes]:
    root = persona / "damaged_files"
    if not root.exists():
        return {}
    return {Path(*f.relative_to(root).parts[1:]).as_posix(): f.read_bytes() for f in sorted(root.rglob("*")) if f.is_file()}


def _names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def _stat(path: Path) -> tuple[bytes, int, int]:
    st = path.stat()
    return path.read_bytes(), st.st_mtime_ns, st.st_ino


DAMAGED = {
    "nul": b"before\x00after",
    "bad_utf8": b"caf\xe9 \xff\xfe",
    "empty": b"",
    "blank": b"  \n\t \n",
}


# ---------------------------------------------------------------------------------------------------------------------------
# C1, C2: what is damaged
# ---------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(DAMAGED))
def test_each_damage_is_healed_from_the_newest_valid_copy(persona, name):
    p = persona / "identity.md"
    p.write_bytes(DAMAGED[name])
    (persona / "identity.md.bak1").write_bytes(b"\x00 not valid")
    (persona / "identity.md.bak2").write_bytes(b"the good\rcopy\r\n")  # a lone CR: a rewrite in any newline mode would change these bytes
    res = _text(p)
    assert (res.outcome, res.data, res.kind) == ("restored", "the good\ncopy\n", DAMAGED_KIND[name])  # translated; the file keeps its bytes
    assert res.anomaly is not None and res.anomaly.action == "restored_from_bak2" and res.anomaly.kind == "json_parse_error"
    assert p.read_bytes() == b"the good\rcopy\r\n"  # renamed into place: the file keeps the backup's own bytes


DAMAGED_KIND = {"nul": "malformed", "bad_utf8": "encoding", "empty": "empty", "blank": "empty"}


@pytest.mark.parametrize("name", ["empty", "blank"])
def test_an_empty_file_is_not_damaged_where_the_default_is_empty(persona, name):
    p = persona / "voicecraft.md"
    p.write_bytes(DAMAGED[name])
    before = _stat(p)
    res = _text(p, default="")
    assert (res.outcome, res.data, res.anomaly) == ("ok", DAMAGED[name].decode(), None)
    assert _stat(p) == before and _names(persona) == ["voicecraft.md"]


@pytest.mark.parametrize("name", ["nul", "bad_utf8"])
def test_nul_and_bad_utf8_are_damaged_even_where_the_default_is_empty(persona, name):
    p = persona / "voicecraft.md"
    p.write_bytes(DAMAGED[name])
    res = _text(p, default="")
    assert (res.outcome, res.data) == ("reset", "")
    assert res.anomaly is not None and res.anomaly.action == "reset_to_default"
    assert p.read_bytes() == b""


def test_a_healthy_file_is_returned_translated_and_nothing_is_written(persona):
    p = persona / "identity.md"
    p.write_bytes("﻿line one\r\nline two\r\n".encode())
    before, listing = _stat(p), _names(persona)
    res = _text(p)
    assert res.outcome == "ok" and res.anomaly is None and res.sig is not None
    assert res.data == "﻿line one\nline two\n"  # the BOM stays, the newlines are translated
    assert _stat(p) == before and _names(persona) == listing  # the file keeps its CRLF bytes


# Every form of line break, written as bytes so the case is the same on Windows and POSIX. The expected text is the literal AND what
# Python's universal-newline text decode gives (what ``Path.read_text`` returned): only CRLF and a lone CR are translated.
NEWLINE_CASES = {
    "crlf": (b"a\r\nb\r\n", "a\nb\n"),
    "lone-cr": (b"a\rb\r", "a\nb\n"),
    "mixed": (b"a\r\nb\rc\nd", "a\nb\nc\nd"),
    "cr-crlf": (b"a\r\r\nb", "a\n\nb"),
    "trailing-cr": (b"a\r", "a\n"),
    "crlf-cr": (b"a\r\n\rb", "a\n\nb"),
    "u2028": ("a b\r\n".encode(), "a b\n"),
    "u2029": ("a b\r".encode(), "a b\n"),  # (the u2028 and u2029 cases hold the literal characters)
    "u0085": ("a\x85b\r".encode(), "a\x85b\n"),
    "vt-ff-fs": (b"a\x0bb\x0cc\x1cd\r\n", "a\x0bb\x0cc\x1cd\n"),
}


@pytest.mark.parametrize("name", sorted(NEWLINE_CASES))
def test_a_text_read_translates_every_newline_form(persona, name):
    raw, expected = NEWLINE_CASES[name]
    p = persona / "identity.md"
    p.write_bytes(raw)
    before, listing = _stat(p), _names(persona)
    res = _text(p)
    assert res.outcome == "ok" and res.anomaly is None and res.sig is not None
    assert res.data == expected == io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8").read()
    assert _stat(p) == before and _names(persona) == listing  # a read never rewrites the file


@pytest.mark.parametrize("raw", [b" \r\n\r ", b"\r", b"\r\n\r\n"], ids=["spaces", "lone-cr", "crlf"])
def test_a_file_of_line_breaks_only_is_empty_where_the_default_is_not_and_healthy_where_it_is(persona, raw):
    p = persona / "identity.md"
    p.write_bytes(raw)
    res = _text(p)  # a default that is not empty
    assert (res.outcome, res.kind, res.data) == ("reset", "empty", DEFAULT)
    p.write_bytes(raw)
    res = _text(p, default="")
    assert (res.outcome, res.anomaly, res.data) == ("ok", None, io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8").read())
    assert p.read_bytes() == raw


def test_the_first_and_later_loads_of_a_default_agree(persona):
    p = persona / "identity.md"
    first = _text(p)
    assert (first.outcome, first.data) == ("missing", DEFAULT)
    assert _text(p).data == DEFAULT  # read back from the file the first load wrote (platform newline mode)
    p.write_bytes(DEFAULT.replace("\n", "\r\n").encode())  # what a platform-mode write of the default holds on Windows
    assert _text(p).data == DEFAULT


@pytest.mark.parametrize("path_taken", ["missing", "reset", "in-memory"])
def test_a_default_with_a_cr_is_translated_on_every_path(persona, path_taken):
    default = "a\rb\r\nc"
    p = persona / "identity.md"
    if path_taken != "missing":
        p.write_bytes(DAMAGED["nul"])
    res = _text(p, default=default, reset=path_taken != "in-memory")
    assert res.data == "a\nb\nc"
    if path_taken == "in-memory":
        assert p.read_bytes() == DAMAGED["nul"]  # nothing is written: the damaged file stays as it is
    else:
        assert _text(p, default="other").data == "a\nb\nc"  # the next read returns what the first did


def test_the_default_is_called_only_for_a_blank_file(persona):
    p = persona / "identity.md"
    calls: list[int] = []

    def default() -> str:
        calls.append(1)
        return DEFAULT

    p.write_bytes(b"healthy")
    assert jio.read_text_result(p, default=default).outcome == "ok" and calls == []
    p.write_bytes(b"   ")
    jio.read_text_result(p, default=default)
    assert calls  # a blank file needs the default to say whether blank is damage


def test_a_blank_backup_is_a_valid_copy_for_an_empty_default_but_not_for_another(persona):
    """Spec 2.2 read literally (R2): the kind's check judges every copy. Pins a consequence reported to Planning: with default "" a
    blank ``.bak1`` is chosen ahead of a real ``.bak2``. No brain code writes voicecraft.md or keeps a chain for it."""
    p = persona / "voicecraft.md"
    p.write_bytes(b"\x00")
    (persona / "voicecraft.md.bak1").write_bytes(b"  \n")
    (persona / "voicecraft.md.bak2").write_bytes(b"real text")
    res = _text(p, default="")
    assert res.anomaly is not None and res.anomaly.action == "restored_from_bak1" and res.data == "  \n"
    p.write_bytes(b"\x00")
    (persona / "voicecraft.md.bak1").write_bytes(b"  \n")
    res = _text(p, default="D")
    assert res.anomaly is not None and res.anomaly.action == "restored_from_bak2" and res.data == "real text"


# ---------------------------------------------------------------------------------------------------------------------------
# C3: no valid copy, reset
# ---------------------------------------------------------------------------------------------------------------------------


def test_a_reset_writes_the_default_in_platform_text_mode_and_keeps_the_damaged_bytes_under_a_persona_folder(persona):
    p = persona / "identity.md"
    p.write_bytes(DAMAGED["nul"])
    (persona / "identity.md.bak1").write_bytes(b"\x00 corrupt copy")
    res = _text(p, persona=persona)
    assert (res.outcome, res.data) == ("reset", DEFAULT)
    reference = persona / "reference.md"
    reference.write_text(DEFAULT, encoding="utf-8")
    assert p.read_bytes() == reference.read_bytes()
    assert _kept(persona) == {"identity.md": DAMAGED["nul"], "identity.md.bak1": b"\x00 corrupt copy"}
    rows = _anomalies(persona)
    assert [(a["file"], a["kind"], a["action"]) for a in rows] == [("identity.md", "json_parse_error", "reset_to_default")]
    assert rows[0]["quarantine_path"].startswith("damaged_files/") and rows[0]["quarantine_path"].endswith("/identity.md")


def test_a_reset_with_no_persona_folder_keeps_nothing_and_writes_no_row(persona):
    p = persona / "identity.md"
    p.write_bytes(DAMAGED["nul"])
    res = _text(p)
    assert res.outcome == "reset" and not (persona / "damaged_files").exists() and not (persona / LOG).exists()


# ---------------------------------------------------------------------------------------------------------------------------
# C4: no valid copy, the file is not reset (voice.md)
# ---------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(DAMAGED))
def test_a_damaged_file_that_is_not_reset_is_left_exactly_as_it_is(persona, name, caplog):
    p = persona / "voice.md"
    p.write_bytes(DAMAGED[name])
    before, listing = _stat(p), _names(persona)
    with caplog.at_level(logging.WARNING, logger="brain.health.json_io"):
        res = _text(p, reset=False)
    assert (res.outcome, res.data, res.kind) == ("defaulted", DEFAULT, DAMAGED_KIND[name])
    assert res.anomaly is not None and (res.anomaly.action, res.anomaly.kind) == ("alarmed_unrecoverable", "json_parse_error")
    assert _stat(p) == before
    assert _names(persona) == sorted([*listing, "voice.md.heal.lock"])  # only the heal's own sidecar; no temp, no damaged_files
    assert [r.getMessage() for r in caplog.records if "left as it is" in r.getMessage()] == [
        f"{p}: {DAMAGED_KIND[name]} ({res.anomaly.detail}); no valid copy, left as it is, the default is used in memory"
    ]


def test_the_file_that_is_not_reset_is_one_failure_row_per_interval_with_a_persona_folder(persona, caplog):
    p = persona / "voice.md"
    p.write_bytes(DAMAGED["nul"])
    with caplog.at_level(logging.WARNING, logger="brain.health.json_io"):
        _text(p, reset=False, persona=persona)
        _text(p, reset=False, persona=persona)
    rows = _anomalies(persona)
    assert [(a["file"], a["action"], a["quarantine_path"]) for a in rows] == [("voice.md", "alarmed_unrecoverable", None)]
    assert len([r for r in caplog.records if "left as it is" in r.getMessage()]) == 1  # the app's log is throttled the same way
    assert not (persona / "damaged_files").exists()


def test_the_left_as_it_is_log_line_is_throttled_per_file_not_for_all_files(persona, caplog):
    for name in ("voice.md", "other.md"):
        (persona / name).write_bytes(DAMAGED["nul"])
    with caplog.at_level(logging.WARNING, logger="brain.health.json_io"):
        for name in ("voice.md", "other.md", "voice.md", "other.md"):
            _text(persona / name, reset=False)
    lines = [r.getMessage() for r in caplog.records if "left as it is" in r.getMessage()]
    # each line starts with the file's own path (a Windows path holds ":" and "\\", so it is matched whole, never split)
    assert len(lines) == 2
    assert sorted(name for name in ("voice.md", "other.md") for line in lines if line.startswith(f"{persona / name}:")) == [
        "other.md",
        "voice.md",
    ]


def test_a_file_that_is_not_reset_is_still_restored_from_a_valid_backup(persona):
    p = persona / "voice.md"
    p.write_bytes(DAMAGED["empty"])
    (persona / "voice.md.bak1").write_bytes(b"my voice")
    res = _text(p, reset=False)
    assert (res.outcome, res.data) == ("restored", "my voice") and p.read_bytes() == b"my voice"


# ---------------------------------------------------------------------------------------------------------------------------
# C5: a missing file (the #511 bounds)
# ---------------------------------------------------------------------------------------------------------------------------


class SimulatedKill(BaseException):
    """Not an Exception: no cleanup runs for it, as for a real kill."""


def _temps(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if p.name.endswith(".new"))


def _boom_fsync(monkeypatch, exc=None):
    def boom(fd):
        raise exc or OSError(28, "disk full")

    monkeypatch.setattr(os, "fsync", boom)


def test_a_missing_file_gets_its_default_atomically_with_no_chain_and_no_lock(persona):
    p = persona / "voice.md"
    for i, text in enumerate(("one", "two", "three"), 1):
        (persona / f"voice.md.bak{i}").write_text(text, encoding="utf-8")
    res = _text(p, default="default voice — é\n")
    assert (res.outcome, res.data, res.anomaly) == ("missing", "default voice — é\n", None)
    reference = persona / "reference.md"
    reference.write_text("default voice — é\n", encoding="utf-8")
    assert p.read_bytes() == reference.read_bytes()
    assert [(persona / f"voice.md.bak{i}").read_text(encoding="utf-8") for i in (1, 2, 3)] == ["one", "two", "three"]
    assert _temps(persona) == [] and not (persona / "voice.md.heal.lock").exists()


def test_a_failed_default_write_for_a_missing_file_leaves_it_absent_not_short(persona, monkeypatch):
    p = persona / "voice.md"
    _boom_fsync(monkeypatch)
    with pytest.raises(OSError):
        _text(p, default="x" * 5000)
    assert not p.exists() and _temps(persona) == []


def test_a_kill_during_the_default_write_leaves_no_short_file_and_the_next_call_sweeps_the_temp(persona, monkeypatch):
    p = persona / "voice.md"
    _boom_fsync(monkeypatch, SimulatedKill())
    with pytest.raises(SimulatedKill):
        _text(p, default="x" * 5000)
    assert not p.exists() and len(_temps(persona)) == 1
    monkeypatch.undo()
    res = _text(p, default="fresh")
    assert res.data == "fresh" and p.read_text(encoding="utf-8") == "fresh" and _temps(persona) == []


def test_a_failed_reset_leaves_the_damaged_file_in_place_not_absent_or_short(persona, monkeypatch):
    p = persona / "voice.md"
    p.write_bytes(DAMAGED["nul"])
    _boom_fsync(monkeypatch)
    with pytest.raises(OSError):
        _text(p, default="x" * 5000)
    assert p.read_bytes() == DAMAGED["nul"] and _temps(persona) == []


# ---------------------------------------------------------------------------------------------------------------------------
# C3 (V2): the install of each kind
# ---------------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def writes(monkeypatch):
    """Every ``save_with_backup_text`` call json_io makes: (name, keep_backups, newline)."""
    seen: list[tuple[str, object, object]] = []
    real = jio.save_with_backup_text

    def spy(path, text, *args, **kwargs):
        seen.append((Path(path).name, kwargs.get("keep_backups"), kwargs.get("newline", "<default>")))
        return real(path, text, *args, **kwargs)

    monkeypatch.setattr(jio, "save_with_backup_text", spy)
    return seen


def test_a_text_default_write_and_a_text_reset_use_the_platform_newline_and_no_chain(persona, writes):
    _text(persona / "missing.md")
    (persona / "bad.md").write_bytes(DAMAGED["nul"])
    _text(persona / "bad.md")
    assert writes == [("missing.md", False, "<default>"), ("bad.md", False, "<default>")]


def test_a_json_reset_and_a_json_fallback_install_write_a_unix_newline_and_no_chain(persona, writes):
    (persona / "a.json").write_bytes(b"{nope")
    jio.read_json_result(persona / "a.json", default=dict, recover=HEAL)
    (persona / "b.json").write_bytes(b"{nope")
    (persona / "b.json.tmp").write_bytes(b'{"from": "fallback"}')
    res = jio.read_json_result(persona / "b.json", default=dict, recover=HEAL, fallbacks=[persona / "b.json.tmp"])
    assert res.data == {"from": "fallback"}
    assert writes == [("a.json", False, "\n"), ("b.json", False, "\n")]


@pytest.fixture
def installed_texts(monkeypatch):
    """The text of every ``save_with_backup_text`` call json_io makes (each is passed through to the real writer)."""
    seen: list[tuple[str, str]] = []
    real = jio.save_with_backup_text

    def spy(path, text, *args, **kwargs):
        seen.append((Path(path).name, text))
        return real(path, text, *args, **kwargs)

    monkeypatch.setattr(jio, "save_with_backup_text", spy)
    return seen


@pytest.mark.parametrize(
    "raw",
    [b"a\r\nb\rc\n", "﻿x\r\ny\r".encode()],
    ids=["crlf-and-cr", "bom"],
)
def test_a_text_fallback_is_installed_as_the_translated_text(persona, installed_texts, raw):
    p = persona / "t.md"
    p.write_bytes(DAMAGED["nul"])
    fb = persona / "t.md.tmp"
    fb.write_bytes(raw)
    res = jio._read(p, lambda: DEFAULT, HEAL, jio._text_kind(lambda: DEFAULT, True), (fb,), False, persona_dir=persona)
    expected = io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8").read()
    assert res.data == expected and "\r" not in res.data
    assert installed_texts == [("t.md", expected)]  # what the read returned, so the installed file reads back the same (a BOM stays)
    assert jio.read_text_result(p, default=lambda: DEFAULT).data == res.data


@pytest.mark.no_base_failure(reason="pin: the JSON kind's fallback install is unchanged by B7, so this passes on the base; mutant M7 is its proof")
def test_a_json_fallback_installs_the_decoded_text_without_a_bom_and_keeps_its_newlines(persona, installed_texts):
    p = persona / "b.json"
    p.write_bytes(b"{nope")
    fb = persona / "b.json.tmp"
    fb.write_bytes(b'\xef\xbb\xbf{"a":\r\n1}')
    res = jio.read_json_result(p, default=dict, recover=HEAL, fallbacks=[fb])
    assert res.data == {"a": 1}
    assert installed_texts == [("b.json", '{"a":\r\n1}')]


# ---------------------------------------------------------------------------------------------------------------------------
# C6: the root order, an I/O fault
# ---------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("with_persona", [False, True], ids=["no_persona", "persona_passed"])
def test_a_damaged_text_file_under_neither_root_is_not_repaired(elsewhere, persona, with_persona):
    p = elsewhere / "t.md"
    p.write_bytes(DAMAGED["nul"])
    (elsewhere / "t.md.bak1").write_bytes(b"good")
    with pytest.raises(jio.JsonFileError) as exc:
        _text(p, persona=persona if with_persona else None)
    assert exc.value.kind == "io" and p.read_bytes() == DAMAGED["nul"] and _names(elsewhere) == ["t.md", "t.md.bak1"]


def test_an_unreadable_text_file_raises_io_and_never_the_default(persona, monkeypatch):
    p = persona / "voice.md"
    p.write_bytes(b"fine")
    real = jio.read_bytes_stat

    def deny(path):
        if Path(path) == p:
            raise PermissionError(13, "denied")
        return real(path)

    monkeypatch.setattr(jio, "read_bytes_stat", deny)
    with pytest.raises(jio.JsonFileError) as exc:
        _text(p, reset=False)
    assert exc.value.kind == "io" and isinstance(exc.value, OSError) and p.read_bytes() == b"fine"


# ---------------------------------------------------------------------------------------------------------------------------
# C7: the text heal is the JSON heal: its lock, its never-absent live path, its change guard
# ---------------------------------------------------------------------------------------------------------------------------


def test_the_text_heal_holds_the_heal_lock_and_the_live_path_is_never_absent(persona, monkeypatch):
    from brain.utils.file_lock import file_lock

    p = persona / "identity.md"
    p.write_bytes(DAMAGED["nul"])
    (persona / "identity.md.bak1").write_bytes(b"good")
    seen: list[tuple[str, bool, bool | None]] = []

    def seam(name: str, path: Path) -> None:
        held = None
        if name in ("before_quarantine", "inside_heal", "before_install"):
            with file_lock(persona / "identity.md.heal", blocking=False) as acquired:
                held = not acquired  # the heal holds it, so a second taker does not get it
        seen.append((name, p.exists(), held))

    monkeypatch.setattr(jio, "_seam", seam)
    res = _text(p, persona=persona)
    assert res.outcome == "restored"
    names = [n for n, _, _ in seen]
    assert {"before_heal", "before_quarantine", "inside_heal", "before_install"} <= set(names)
    assert all(exists for _, exists, _ in seen)
    assert all(held for n, _, held in seen if held is not None)


def test_a_text_file_changed_to_other_content_during_a_restore_is_judged_by_the_text_check(persona, monkeypatch):
    """``_after_change`` uses the kind's check: words that are valid text and not valid JSON come back as the file's text."""
    p = persona / "identity.md"
    p.write_bytes(DAMAGED["nul"])
    (persona / "identity.md.bak1").write_bytes(b"good")

    def seam(name: str, path: Path) -> None:
        if name == "before_install":
            p.write_bytes(b"someone else wrote\r\nplain words")

    monkeypatch.setattr(jio, "_seam", seam)
    res = _text(p, persona=persona)
    assert (res.outcome, res.data) == ("ok", "someone else wrote\nplain words")
    p.write_bytes(DAMAGED["nul"])

    def seam2(name: str, path: Path) -> None:
        if name == "before_install":
            p.write_bytes(b"still\x00bad")

    monkeypatch.setattr(jio, "_seam", seam2)
    with pytest.raises(jio.JsonFileError) as exc:
        _text(p, persona=persona)
    assert exc.value.kind == "malformed"


# ---------------------------------------------------------------------------------------------------------------------------
# C9: both kinds go through the SAME heal
# ---------------------------------------------------------------------------------------------------------------------------

KINDS = {
    "json": (jio._json_kind(None, None), "a.json", b"{nope", b'{"a": 1}', lambda: {"d": 1}),
    "text": (jio._text_kind(lambda: DEFAULT, True), "a.md", b"\x00", b"good", lambda: DEFAULT),
}


@pytest.mark.parametrize("which", sorted(KINDS))
def test_one_heal_serves_both_kinds(persona, which):
    kind, name, bad, good, default = KINDS[which]
    p = persona / name
    p.write_bytes(bad)
    (persona / f"{name}.bak1").write_bytes(good)
    res = jio._read(p, default, HEAL, kind, (), False, persona_dir=persona)
    assert (res.outcome, res.kind) == ("restored", "malformed")
    assert res.anomaly is not None and res.anomaly.action == "restored_from_bak1"
    assert p.read_bytes() == good and _kept(persona) == {name: bad}
    assert [(a["file"], a["action"]) for a in _anomalies(persona)] == [(name, "restored_from_bak1")]
    assert not os.path.lexists(persona / f"{name}.bak1")  # the backup was renamed into place: one copy, not two


def test_the_kinds_check_judges_every_candidate_and_its_install_runs_on_a_reset_and_a_fallback(persona):
    checked: list[bytes] = []
    installed: list[tuple[str, str]] = []

    def check(raw: bytes) -> str:
        checked.append(raw)
        if b"bad" in raw:
            raise jio._BadContentError("malformed", ValueError("bad"))
        return raw.decode()

    def install(path: Path, text: str) -> None:
        installed.append((path.name, text))
        path.write_text(text, encoding="utf-8")

    kind = jio._Kind(check, lambda data: f"[{data}]", install, True)
    p = persona / "k.dat"
    p.write_bytes(b"bad live")
    (persona / "k.dat.bak1").write_bytes(b"bad one")
    (persona / "k.dat.bak2").write_bytes(b"good two")
    res = jio._read(p, lambda: "D", HEAL, kind, (), False, persona_dir=persona)
    assert res.data == "good two" and res.anomaly.action == "restored_from_bak2"
    assert checked[0] == b"bad live" and b"bad one" in checked and checked.count(b"good two") >= 2  # pick, then install
    assert installed == []  # a backup is put back by rename, not by the kind's install
    # nothing valid: the kind's encode and install write the default
    checked.clear()
    p.write_bytes(b"bad again")
    assert not (persona / "k.dat.bak2").exists()  # renamed into place by the restore above
    (persona / "k.dat.bak1").unlink(missing_ok=True)
    res = jio._read(p, lambda: "D", HEAL, kind, (), False, persona_dir=persona)
    assert res.outcome == "reset" and installed == [("k.dat", "[D]")] and p.read_text(encoding="utf-8") == "[D]"
    # a valid fallback sibling is installed through the kind's install
    installed.clear()
    p.write_bytes(b"bad third")
    fb = persona / "k.dat.tmp"
    fb.write_bytes(b"good fallback")
    res = jio._read(p, lambda: "D", HEAL, kind, (fb,), False, persona_dir=persona)
    assert res.data == "good fallback" and installed == [("k.dat", "good fallback")]


# ---------------------------------------------------------------------------------------------------------------------------
# C10: the one function that builds the .bakN names
# ---------------------------------------------------------------------------------------------------------------------------


def test_backups_are_built_in_one_place_from_the_one_chain_length(tmp_path, monkeypatch):
    p = Path("/x/s.json")
    assert jio._backups(p) == tuple(Path(f"/x/s.json.bak{i}") for i in range(1, dev_constants.BACKUP_COPIES + 1))
    assert dev_constants.BACKUP_COPIES == 3
    # the writer's default depth and the heal's reach are one constant: change it and both follow
    monkeypatch.setattr(dev_constants, "BACKUP_COPIES", 5)
    assert len(jio._backups(p)) == 5
    assert adaptive.compute_treatment(tmp_path, "s.json").backup_count == 5


def _bak_name_sites(tree: ast.Module) -> set[str]:
    """The functions holding a string constant with ".bak" that is not a docstring (an f-string part, a concatenation, a
    ``%``/``.format`` template, a ``with_suffix`` argument: every one is a constant of the tree)."""
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            first = node.body[0] if node.body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                docstrings.add(id(first.value))
    sites: set[str] = set()

    def visit(node: ast.AST, scope: str) -> None:
        for child in ast.iter_child_nodes(node):
            inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else scope
            if isinstance(child, ast.Constant) and isinstance(child.value, str) and ".bak" in child.value and id(child) not in docstrings:
                sites.add(scope)
            visit(child, inner)

    visit(tree, "<module>")
    return sites


def test_only_the_backups_function_and_the_fallback_check_spell_a_bak_name_in_json_io():
    assert _bak_name_sites(brain_trees()["brain/health/json_io.py"]) == {"_backups", "_check_fallbacks"}


@pytest.mark.parametrize(
    "source",
    [
        'def f(p):\n    return p.with_name(f"{p.name}.bak1")\n',
        'def f(p):\n    return p.with_name(p.name + ".bak1")\n',
        'def f(p):\n    return p.with_suffix(".bak1")\n',
        'def f(p):\n    return "%s.bak1" % p.name\n',
        'def f(p):\n    return "{}.bak1".format(p.name)\n',
    ],
    ids=["fstring", "concat", "suffix", "percent", "format"],
)
def test_the_bak_name_scan_sees_each_way_to_spell_a_name(source):
    assert _bak_name_sites(ast.parse(source)) == {"f"}


def test_the_bak_name_scan_ignores_a_docstring():
    assert _bak_name_sites(ast.parse('def f():\n    """the .bak1 copy"""\n')) == set()


# ---------------------------------------------------------------------------------------------------------------------------
# C15: the vanished-file branch of the heal keeps its root (step 4b's finding), and a vanished text file is reset
# ---------------------------------------------------------------------------------------------------------------------------


def _vanish_at_before_heal(monkeypatch, path: Path) -> None:
    def seam(name: str, p: Path) -> None:
        if name == "before_heal" and path.exists():
            path.unlink()

    monkeypatch.setattr(jio, "_seam", seam)


@pytest.mark.no_base_failure(reason="the vanished-file branch of the heal exists since step 4; this adds the test step 4b found missing")
def test_a_file_that_vanishes_during_a_restore_is_restored_and_is_a_row_of_the_persona(persona, monkeypatch):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    (persona / "s.json.bak1").write_bytes(b'{"b": 2}')
    _vanish_at_before_heal(monkeypatch, p)
    res = jio.read_json_result(p, default=dict, recover=RESTORE, persona_dir=persona)
    assert (res.outcome, res.data) == ("restored", {"b": 2})
    rows = _anomalies(persona)
    assert [(a["file"], a["action"], a["detail"]) for a in rows] == [("s.json", "restored_from_bak1", "live file missing")]


@pytest.mark.no_base_failure(reason="the vanished-file branch of the heal exists since step 4; this adds the test step 4b found missing")
def test_a_file_that_vanishes_during_a_restore_with_no_persona_folder_writes_no_row(persona, monkeypatch):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    (persona / "s.json.bak1").write_bytes(b'{"b": 2}')
    _vanish_at_before_heal(monkeypatch, p)
    res = jio.read_json_result(p, default=dict, recover=RESTORE)
    assert res.outcome == "restored" and not (persona / LOG).exists()


@pytest.mark.no_base_failure(reason="pin: HEAL has always treated a file that vanished during the heal as a reset to the default, unwritten")
def test_a_json_file_that_vanishes_during_a_heal_is_the_default_and_nothing_is_written(persona, monkeypatch):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    _vanish_at_before_heal(monkeypatch, p)
    res = jio.read_json_result(p, default=lambda: {"d": 1}, recover=HEAL, persona_dir=persona)
    assert (res.outcome, res.data) == ("missing", {"d": 1}) and not p.exists() and not (persona / LOG).exists()


def test_a_text_file_that_vanishes_during_a_heal_gets_its_default_written(persona, monkeypatch):
    p = persona / "identity.md"
    p.write_bytes(DAMAGED["nul"])
    _vanish_at_before_heal(monkeypatch, p)
    res = _text(p, persona=persona)
    assert (res.outcome, res.data) == ("missing", DEFAULT) and p.read_text(encoding="utf-8") == DEFAULT
