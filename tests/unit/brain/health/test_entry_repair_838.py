"""A damaged file is repaired entry by entry (#838 spec 3.13 to 3.15, 6.1; acceptance A-66, A-67, A-68, A-70), with
``interests.json`` as the one file that declares its entries. The last tables declare shapes of their own, for the parts of the
step no shipped file uses yet."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from brain.engines import _interests
from brain.engines._interests import DEFAULT_INTERESTS_PATH, InterestSet
from brain.engines.heartbeat import HeartbeatConfig
from brain.health import entries as entry_repair
from brain.health import json_io, question_notice
from brain.health.entries import Items, Members, Parts, Value
from brain.persona_config import PersonaConfig
from brain.utils.damaged_files import until_words

SHAPE = _interests._ENTRIES


def entry(name: str, **changes) -> dict:
    out = {
        "id": name,
        "topic": f"topic {name}",
        "pull_score": 6.5,
        "scope": "either",
        "related_keywords": ["tide"],
        "notes": 'a "so" [and] }',
        "first_seen": "2026-12-01T10:00:00Z",
        "last_fed": "2026-12-02T10:00:00Z",
        "feed_count": 3,
        "source_types": ["sweep"],
    }
    out.update(changes)
    return {k: v for k, v in out.items() if v is not ...}


def doc(*items, **members) -> dict:
    return {"version": 1, "interests": [entry(i) if isinstance(i, str) else i for i in items], **members}


def text(value) -> bytes:
    return (json.dumps(value, indent=2) + "\n").encode()


def ids(data: dict) -> list[str]:
    return [i["id"] for i in data["interests"]]


# --------------------------------------------------------------------------------------------------
# A-66: the reading of a damaged file, at every position
# --------------------------------------------------------------------------------------------------

_OVERWRITE = {"zero": b"\0", "bad": b"\xff", "letter": b"x", "quote": b'"', "brace": b"}"}
def _changed(byte: bytes):
    return lambda a, n: (a + 1, byte)


# kind of damage -> (position, file length) -> (end of the damaged stretch, what stands there); None: missing bytes
_DAMAGE = {
    **{name: _changed(byte) for name, byte in _OVERWRITE.items()},
    "cut": lambda a, n: (n, b""),
    "zeros-40": lambda a, n: (min(a + 40, n), b"\0" * (min(a + 40, n) - a)),
    "zeros-400": lambda a, n: (min(a + 400, n), b"\0" * (min(a + 400, n) - a)),
    "lost": lambda a, n: (a + 1, None),
    "lost-30": lambda a, n: (a + 30, None),
}


def _spans(raw: bytes) -> dict[str, tuple[int, int]]:
    """Where each entry's object stands in ``raw``."""
    text_, out, at = raw.decode("ascii"), {}, raw.index(b"[")
    for name in ("e1", "e2", "e3"):
        at = text_.index("{", at)
        _value, end = json.JSONDecoder().raw_decode(text_, at)
        out[name], at = (at, end), end
    return out


@pytest.mark.large_grid(reason="A-66: each kind of damage, both layouts, every position; halves keep a test under the CPU budget", ids=40)
@pytest.mark.parametrize("first", [1, 2], ids=["odd", "even"])
@pytest.mark.parametrize("indent", [2, None], ids=["indented", "one-line"])
@pytest.mark.parametrize("kind", list(_DAMAGE))
def test_every_damaged_place_keeps_the_entries_it_did_not_touch(kind: str, indent: int | None, first: int):
    original = doc("e1", "e2", "e3")
    raw = json.dumps(original, indent=indent).encode()
    spans = _spans(raw)
    good = {e["id"]: e for e in original["interests"]}
    wrong: list[tuple[int, str]] = []
    for a in range(first, len(raw) - 1, 2):
        end, new = _DAMAGE[kind](a, len(raw))
        bad = raw[:a] + (new or b"") + raw[end:]
        try:
            json.loads(bad)
            continue  # a change the file's own syntax does not show is limit 2 of 3.14
        except ValueError:
            pass
        if not entry_repair.damaged(bad, SHAPE):
            wrong.append((a, "not counted as damaged"))
        repaired = entry_repair.repair(bad, {}, SHAPE)
        kept = [] if repaired is None else repaired.data["interests"]
        names = [e["id"] for e in kept]
        if len(names) != len(set(names)):
            wrong.append((a, "an entry doubled"))
        if new is None:
            continue  # missing bytes: joined halves and lost neighbours are limit 3, not failed
        hit = {name for name, (s, e) in spans.items() if not (end <= s or a >= e)}
        if lost := set(good) - hit - set(names):
            wrong.append((a, f"undamaged entries lost: {lost}"))
        for e in kept:
            if e != good.get(e["id"]) and not (e["id"] in hit or (e["id"] not in good and hit)):
                wrong.append((a, f"an entry that was not in the file: {e['id']}"))
    assert not wrong, wrong[:5]


# --------------------------------------------------------------------------------------------------
# A-67, A-68: what is left after a repair, through the file's own loader
# --------------------------------------------------------------------------------------------------


def _write(persona: Path, live, backups: tuple = ()) -> Path:
    path = persona / "interests.json"
    for n, content in enumerate((live, *backups)):
        target = path if n == 0 else path.with_name(f"{path.name}.bak{n}")
        if content == "unreadable":
            target.mkdir()
        elif content is not None:
            target.write_bytes(content if isinstance(content, bytes) else text(content))
    return path


def _load(persona: Path, **kwargs):
    return InterestSet.load_with_anomaly(
        persona / "interests.json", default_path=DEFAULT_INTERESTS_PATH, persona_dir=persona, **kwargs
    )


def _rows(persona: Path) -> list[dict]:
    log = persona / "heartbeats.log.jsonl"
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return [a for line in lines for a in json.loads(line)["anomalies"]]


_NO_TOPIC = entry("e2", topic=...)
_CUT = text(doc("e1", "e2", "e3")).split(b"{")  # a cut exactly between the second entry and the third
_BETWEEN = b"{".join(_CUT[:4])
_ALL = doc("e1", "e2", "e3")
_NEWER = doc("e1", "e2", "e3")  # the live file has e3, which the backup lacks
_OLDER = doc("e1", "e2")

_AFTER = [
    # A-67: a file that parses
    ("not-an-object", doc("e1", 5, "e3"), (_ALL,), ["e1", "e2", "e3"]),
    ("missing-field", doc("e1", _NO_TOPIC, "e3"), (_ALL,), ["e1", "e2", "e3"]),
    ("only-bak2-has-it", doc("e1", entry("e2", scope="x"), "e3"), (doc("e1", "e3"), _ALL), ["e1", "e2", "e3"]),
    ("nan-no-backup", doc("e1", entry("e2", pull_score=float("nan")), "e3"), (), ["e1", "e3"]),
    ("number-for-a-time", doc("e1", entry("e2", first_seen=5), "e3"), (), ["e1", "e3"]),
    ("key-twice", text(_ALL).replace(b'"id": "e2",', b'"id": "e2", "scope": "either",'), (), ["e1", "e3"]),
    ("list-missing", {"version": 1}, (_ALL,), ["e1", "e2", "e3"]),
    ("list-missing-no-backup", {"version": 1}, (), []),
    ("list-wrong-type", {"version": 1, "interests": {}}, (_ALL,), ["e1", "e2", "e3"]),
    ("list-misnamed", {"version": 1, "xnterests": _NEWER["interests"]}, (_OLDER,), ["e1", "e2", "e3"]),
    ("version-misnamed", {"xersion": 1, "interests": _NEWER["interests"]}, (_OLDER,), ["e1", "e2", "e3"]),
    ("version-wrong", {**_NEWER, "version": "1"}, (_OLDER,), ["e1", "e2", "e3"]),
    ("unknown-list-the-backup-has", {"version": 1, "other": [entry("o1")]}, (doc("e1", other=[entry("o1")]),), ["e1"]),
    ("unknown-empty-list", {"version": 1, "tags": []}, (_ALL,), ["e1", "e2", "e3"]),
    # a list named twice lost one of its two contents in the parse
    ("list-twice", b'{"version": 1, "interests": [%s], "interests": [%s]}' % (text(entry("e1")), text(entry("e2"))),
     (doc("e1", "e2"),), ["e1", "e2"]),
    # a newest backup whose only fault is outside every entry is still the one read, not an older one
    ("backup-with-a-key-twice", b"\0" * 40, (text(_ALL).replace(b"{", b'{"version": 1,', 1), _OLDER), ["e1", "e2", "e3"]),
    ("backup-with-an-unknown-nan", b"\0" * 40, (doc("e1", "e2", "e3", later=float("nan")), _OLDER), ["e1", "e2", "e3"]),
    ("live-cut-backup-unknown-nan", _BETWEEN, (doc("e1", "e2", "e3", later=float("nan")),), ["e1", "e2", "e3"]),
    ("deeply-nested-unknown", doc("e1", 5, later=json.loads("[" * 600 + "]" * 600)), (_ALL,), ["e1", "e2", "e3"]),
    # A-68: the fill
    ("readable-name-only", doc(_NO_TOPIC, "e3"), (_ALL,), ["e2", "e3"]),  # e1 was removed at the last save: stays out
    ("no-readable-name", doc(5, "e3"), (_ALL,), ["e1", "e2", "e3"]),
    ("cut-between-entries", _BETWEEN, (_ALL,), ["e1", "e2", "e3"]),
    ("damaged-bak1", _BETWEEN, (doc("e1", "e2", _NO_TOPIC), _ALL), ["e1", "e2"]),
    ("damaged-bak1-from-bak2", _BETWEEN, (doc("e1", "e2", entry("e3", scope="x")), _ALL), ["e1", "e2", "e3"]),
    ("unreadable-bak1", _BETWEEN, ("unreadable", _ALL), ["e1", "e2", "e3"]),
    ("order-of-the-backup", doc("e1", entry("e2", scope="x"), "e3"), (doc("e3", "e2", "e1"),), ["e1", "e3", "e2"]),
    ("nothing-readable", b"\0" * 40, (_ALL,), ["e1", "e2", "e3"]),
    ("nothing-readable-damaged-bak1", b"\0" * 40, (doc("e1", "e2", 5),), ["e1", "e2"]),
    ("nothing-anywhere", b"\0" * 40, (b"\0",), []),
]


@pytest.mark.parametrize(("live", "backups", "left"), [c[1:] for c in _AFTER], ids=[c[0] for c in _AFTER])
def test_the_repair_leaves_the_entries_a_copy_still_has(tmp_path: Path, live, backups, left):
    path = _write(tmp_path, live, backups)
    before = path.read_bytes()

    interests, anomaly = _load(tmp_path)

    assert [i.id for i in interests.interests] == left  # in the order of the file and of the backup
    assert anomaly is not None
    assert (tmp_path / anomaly.quarantine_path).read_bytes() == before
    again, second = _load(tmp_path)  # a healthy file now
    assert second is None and again == interests
    interests.save(path, persona_dir=tmp_path)
    assert _load(tmp_path)[0] == interests  # the save drops nothing


def test_an_entry_put_back_takes_its_place_and_the_newer_entry_stays(tmp_path: Path):
    newer = entry("e3", notes="newer than the backup")
    _write(tmp_path, doc("e1", entry("e2", scope="x"), newer), (_ALL,))
    interests, _ = _load(tmp_path)
    assert [i.id for i in interests.interests] == ["e1", "e2", "e3"]
    assert interests.interests[2].notes == "newer than the backup"


def test_unknown_names_are_written_back_by_the_next_save(tmp_path: Path):
    path = _write(tmp_path, doc(entry("e1", mood="low"), "e2", later={"k": 1}))
    interests, anomaly = _load(tmp_path)
    assert anomaly is None
    interests.bump("topic e2", amount=1.0, now=datetime.fromisoformat("2026-12-23T00:00:00+00:00")).save(
        path, persona_dir=tmp_path
    )
    saved = json.loads(path.read_bytes())
    assert saved["later"] == {"k": 1} and saved["interests"][0]["mood"] == "low"


def test_a_merge_that_fails_the_files_check_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = _write(tmp_path, doc("e1", 5), (_ALL,))
    real = entry_repair.repair

    def faulty(*args):
        out = real(*args)
        out.data["interests"].append(5)
        return out

    monkeypatch.setattr(json_io.entry_repair, "repair", faulty)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.name.startswith("interests")}
    with pytest.raises(json_io.JsonFileError):
        _load(tmp_path)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.name in before} == before
    assert not (tmp_path / "damaged_files").exists()
    assert path.exists() and _rows(tmp_path)[-1]["action"] == "alarmed_unrecoverable"


def test_a_file_that_is_healthy_is_not_touched(tmp_path: Path):
    path = _write(tmp_path, _ALL, (b"not json",))
    before = path.stat().st_mtime_ns
    interests, anomaly = _load(tmp_path)
    assert anomaly is None and len(interests.interests) == 3
    assert path.stat().st_mtime_ns == before and not (tmp_path / "damaged_files").exists() and not _rows(tmp_path)


def test_a_dry_run_reads_the_merge_writes_nothing_and_a_yes_repairs(tmp_path: Path):
    path = _write(tmp_path, doc("e1", 5), (_ALL,))
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    reads = json_io.DryRunReads(tmp_path)

    interests, _ = _load(tmp_path, dry_reads=reads)

    assert [i.id for i in interests.interests] == ["e1", "e2", "e3"]
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    assert [(d.path, d.state, d.copy) for d in reads.damaged] == [(path, "damaged", "merged")]
    reads.repair()
    assert ids(json.loads(path.read_bytes())) == ["e1", "e2", "e3"]


# --------------------------------------------------------------------------------------------------
# A-70: the row
# --------------------------------------------------------------------------------------------------

_NEWER_NOTE = "something newer than that backup may be missing"
_UNKNOWN_NOTE = "what stood in the damaged part is not known"
_NO_COMMA = text(_ALL).replace(b"},\n", b"}\n", 1)

_REPORTS = [
    ("named-replaced", doc("e1", _NO_TOPIC), (_ALL,), "entries_put_back", ["put back: interests/e2 (bak1)"], None),
    ("list-filled", doc("e1", 5), (_ALL,), "entries_put_back", ["interests/e2 (bak1)", "interests/e3 (bak1)"], _NEWER_NOTE),
    ("cut", _BETWEEN, (_ALL,), "entries_put_back", ["put back: interests/e3 (bak1)"], _NEWER_NOTE),
    ("only-a-comma", _NO_COMMA, (), "entries_put_back", ["nothing put back"], None),
    ("cut-no-backup", _BETWEEN, (), "entries_left_out", ["nothing put back"], _UNKNOWN_NOTE),
    ("wrong-no-backup", doc("e1", _NO_TOPIC), (), "entries_left_out", ["not put back: interests/e2"], _UNKNOWN_NOTE),
    ("nothing-readable", b"\0" * 9, (_ALL,), "restored_from_bak1", ["bak1 saved 2"], _NEWER_NOTE),
    ("unreadable-only-backup", b"\0" * 9, ("unreadable",), "reset_to_default", [], _UNKNOWN_NOTE),
]


@pytest.mark.parametrize(("live", "backups", "action", "says", "note"), [c[1:] for c in _REPORTS], ids=[c[0] for c in _REPORTS])
def test_the_row_says_what_came_back_and_what_may_be_lost(tmp_path: Path, live, backups, action, says, note):
    _write(tmp_path, live, backups)

    _load(tmp_path)

    (row,) = _rows(tmp_path)
    assert (row["action"], row["file"]) == (action, "interests.json")
    assert (tmp_path / row["quarantine_path"]).exists()
    for part in says:
        assert part in row["detail"]
    if action.startswith("entries") and backups:
        assert "backups: bak1 saved 2" in row["detail"]
    for sentence in (_NEWER_NOTE, _UNKNOWN_NOTE):
        assert (sentence in row["detail"]) == (sentence == note), row["detail"]


# --------------------------------------------------------------------------------------------------
# Shapes no shipped file declares yet
# --------------------------------------------------------------------------------------------------


def _word(value) -> None:
    if not (isinstance(value, str) and value.strip()):
        raise ValueError("not a word")


def _number(value) -> None:
    if type(value) not in (int, float):
        raise ValueError("not a number")


def _gap(value) -> None:
    if value is not None:
        _number(value["size"])


def _pair(value) -> None:
    _number(value["charge"])
    _word(value["at"])


_STYLE = Parts({"strong": Items(_word, name=str, item=str, kind="style"), "weak": Items(_word, name=str, item=str, kind="style")})
_GAPS = Parts(
    {
        "current": Value(_gap, default=lambda: None, name=lambda g: g["at"], kind="gap", spill="history"),
        "history": Items(_gap, name=lambda g: g["at"], kind="gap"),
    }
)
_DAYS = Members(_number)
_COUNTS = Members(lambda value: _number(value["n"]))
_CHARGE = Parts({"charge_and_time": Value(_pair, keys=("charge", "at")), "count": Value(_number)})
_SETTINGS = Parts(
    {
        "old": Value(_number),
        "added": Value(_number, always=False),
        "at_times": Value(_number, sometimes=True),
    }
)

_SYNTHETIC = [
    # a text moved to another list of the same kind since the backup is not doubled
    ("moved-between-lists", _STYLE, {"strong": 5, "weak": ["sea"]}, ({"strong": ["sea", "salt"], "weak": []},),
     {"strong": ["salt"], "weak": ["sea"]}),
    ("texts-cut", _STYLE, b'{"strong": ["sea"], "weak": ["ha', ({"strong": ["sea"], "weak": ["haste"]},),
     {"strong": ["sea"], "weak": ["haste"]}),
    # a gap just moved to the history and damaged there comes back in the history; the good current gap stays
    ("gap-into-history", _GAPS, {"current": {"at": "t9", "size": 9}, "history": [{"at": "t1", "size": 1}, {"at": "t5", "size": "x"}]},
     ({"current": {"at": "t5", "size": 5}, "history": [{"at": "t1", "size": 1}]},),
     {"current": {"at": "t9", "size": 9}, "history": [{"at": "t1", "size": 1}, {"at": "t5", "size": 5}]}),
    ("members", _DAYS, b'{"d1": 1, "d2": \0, "d3": 3}', ({"d1": 7, "d2": 2},), {"d1": 1, "d2": 2, "d3": 3}),
    # a number directly before a damaged byte may have lost its last digit (limit 1)
    ("number-beside-damage", _DAYS, b'{"d1": 1\0, "d2": 5}', ({"d1": 12, "d2": 4},), {"d1": 12, "d2": 5}),
    # a lost closing brace: the first member swallows the later ones and is the damaged one
    ("swallowing-member", _COUNTS, b'{"d1": {"n": 1, "d2": {"n": 2}, "d3": {"n": 3}}', ({"d1": {"n": 9}},),
     {"d1": {"n": 9}, "d2": {"n": 2}, "d3": {"n": 3}}),
    ("member-given-twice", _DAYS, b'{"d1": 1, "d2": 2, "d2": 3}', ({"d1": 1, "d2": 7},), {"d1": 1, "d2": 7}),
    ("a-group-of-keys-comes-from-one-copy", _CHARGE, {"charge": "x", "at": "new", "count": 4},
     ({"charge": 2, "at": "old", "count": 1},), {"charge": 2, "at": "old", "count": 4}),
    ("a-group-cut", _CHARGE, b'{"count": 4, "charge": 3, "at": "ne', ({"charge": 2, "at": "old", "count": 1},),
     {"charge": 2, "at": "old", "count": 4}),
    ("added-setting-the-backup-has", _SETTINGS, {"old": 1}, ({"old": 0, "added": 5, "at_times": 6},),
     {"old": 1, "added": 5, "at_times": 6}),
]


@pytest.mark.parametrize(("shape", "live", "backups", "left"), [c[1:] for c in _SYNTHETIC], ids=[c[0] for c in _SYNTHETIC])
def test_a_declared_shape_is_merged_by_its_names(shape, live, backups, left):
    raw = live if isinstance(live, bytes) else text(live)

    repaired = entry_repair.repair(raw, {n: text(b) for n, b in enumerate(backups, 1)}, shape)

    assert repaired is not None and repaired.data == left
    entry_repair.check(text(repaired.data), shape, lambda: text(backups[0]))


@pytest.mark.parametrize("older", [None, {"old": 1}], ids=["no-backup", "backup-lacks-it-too"])
def test_a_setting_no_copy_has_is_an_older_files_not_damage(older):
    assert entry_repair.check(text({"old": 1}), _SETTINGS, lambda: None if older is None else text(older)) == {"old": 1}


# B109: a settings line removed by hand takes its standard value
_BASE = {"provider": "ollama", "searcher": "noop"}
_LINK = {**_BASE, "kindled_link_enabled": True}
_OPENED = {**_LINK, "last_opened_at": "2026-01-01T00:00:00Z"}
_GONE = " These settings were missing and went back to their standard value: {}. Set them again if you want something else."
_OFF = _GONE.format("kindled_link_enabled")
_DAMAGED, _CHECK = " This settings file was damaged and the app repaired it.", " Check them, and set them again if you want something else."
_CHANGED = _DAMAGED + " These settings changed: {}." + _CHECK
_LOST = _DAMAGED + " Some settings may have been lost, and the app cannot tell which. Check your settings."
_PERSONA, _HEART = "persona_config.json", "heartbeat_config.json"
_REMOVED_LINES = [  # (file, backups, live, settings in the file afterwards, the notice between the file and the copy sentence)
    (_PERSONA, (_LINK,), _BASE, {"kindled_link_enabled": False}, _OFF),
    (_PERSONA, (_LINK,), {"kindled_link_enabled": True}, _BASE, _CHANGED.format('provider is now "ollama"; searcher is now "noop"')),
    (_PERSONA, ({**_LINK, "user_name": "Bob"},), {**_BASE, "user_name": 5}, {"kindled_link_enabled": False, "user_name": "Bob"},
     _CHANGED.format('user_name is now "Bob"') + _OFF),
    (_PERSONA, (_LINK,), b'{"provider": "ollama", "searcher": "noop", "user_pronouns": {}, "user_pronouns": {}}',
     {"kindled_link_enabled": False}, _LOST + _OFF),
    (_PERSONA, (_OPENED,), _LINK, {"last_opened_at": None}, None),
    (_PERSONA, ({**_LINK, "last_main_number": 7},), _LINK, {"last_main_number": 0}, None),
    # a backup that is merged from keeps its own values: the link comes from the second one, not from the standard
    (_PERSONA, ({**_BASE, "user_name": 5}, _LINK), b"\0" * 40, {"kindled_link_enabled": True}, ...),
    (_HEART, ({"reflex_enabled": False, "gc_threshold": 0.5},), {"gc_threshold": 0.5}, {"reflex_enabled": True},
     _GONE.format("reflex_enabled")),
]


@pytest.mark.parametrize(("name", "backups", "live", "after", "said"), _REMOVED_LINES,
                         ids=["link", "provider", "and-wrong-value", "and-lost", "last-opened", "main-number", "from-backups", "heartbeat"])
def test_a_removed_settings_line_takes_its_standard_value(tmp_path: Path, name, backups, live, after, said):
    path = tmp_path / name
    for n, content in enumerate((live, *backups)):
        (path.with_name(f"{name}.bak{n}") if n else path).write_bytes(content if isinstance(content, bytes) else text(content))
    load = PersonaConfig.load if name == _PERSONA else HeartbeatConfig.load

    for _ in range(2):  # the second read meets a healthy file
        load(path, persona_dir=tmp_path)

    saved = json.loads(path.read_bytes())
    assert {key: saved[key] for key in after} == after
    (row,) = _rows(tmp_path)
    notices = [n["why"] for n in question_notice.read(tmp_path).get("info", [])]
    if said is None:
        assert notices == []
    elif said is not ...:
        kept = tmp_path / row["quarantine_path"]
        copy = "The damaged file" if said.startswith(_DAMAGED) else "A copy of the file as it was"
        assert notices == [f"{path}:{said} {copy} is kept at {kept}{until_words(kept)}, then deleted."]
        if copy != "The damaged file":  # the row names the setting and no backup as its source
            assert "set to the standard value: " in row["detail"] and "bak" not in row["detail"]
