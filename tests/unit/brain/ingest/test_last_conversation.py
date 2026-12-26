"""`last_conversation_turns`: the messages of the conversation the user last wrote in, archived or not (#951)."""

from __future__ import annotations

from pathlib import Path

from brain.health.json_io import write_jsonl
from brain.ingest import buffer


def _row(speaker: object, text: object, minute: int, day: int = 14) -> dict:
    return {"speaker": speaker, "text": text, "ts": f"2026-06-{day}T10:{minute:02d}:00+00:00"}


def _active(persona_dir: Path, session_id: str, *rows: dict) -> None:
    folder = persona_dir / "active_conversations"
    folder.mkdir(exist_ok=True)
    write_jsonl(folder / f"{session_id}.jsonl", list(rows))


def test_the_active_conversation_with_the_users_last_message(tmp_path: Path) -> None:
    _active(tmp_path, "z", _row("user", "older", 0, day=13))
    _active(tmp_path, "a", _row("user", "hello", 0), _row("assistant", "hi", 1))
    assert [r["text"] for r in buffer.last_conversation_turns(tmp_path)] == ["hello", "hi"]


def test_an_archived_conversation_with_what_is_left_of_it(tmp_path: Path) -> None:
    """Oldest first over the legacy file, the segments and the active file; a row in two of them counts once."""
    folder = tmp_path / "archived_conversations"
    folder.mkdir()
    write_jsonl(folder / "s.jsonl", [_row("user", "one", 1)])
    write_jsonl(folder / "s.001.jsonl", [_row("assistant", "two", 2)])
    write_jsonl(folder / "s.002.jsonl", [_row("user", "three", 3), _row("assistant", "four", 4)])
    write_jsonl(folder / "other.jsonl", [_row("user", "older", 0, day=13)])
    _active(tmp_path, "s", _row("assistant", "four", 4), _row("assistant", "five", 5))
    _active(tmp_path, "t", _row("user", "older too", 0, day=12))
    assert [r["text"] for r in buffer.last_conversation_turns(tmp_path)] == ["one", "two", "three", "four", "five"]


def test_an_archived_conversation_that_goes_on_under_a_wrong_clock(tmp_path: Path) -> None:
    """Its last real message counts, although one from the future comes after it (#1025); with none, the latest from the future,
    also when the file was archived under the right clock again, or a second wrong clock was less far ahead."""
    folder = tmp_path / "archived_conversations"
    folder.mkdir()
    ahead = [{"speaker": "user", "text": year, "ts": f"{year}-01-01T00:00:00+00:00"} for year in ("2101", "2100")]
    write_jsonl(folder / "s.jsonl", ahead)
    assert [r["text"] for r in buffer.last_conversation_turns(tmp_path)] == ["2101", "2100"]
    write_jsonl(folder / "s.jsonl", [_row("user", "real", 1), *ahead])
    write_jsonl(folder / "other.jsonl", [_row("user", "older", 0)])
    assert [r["text"] for r in buffer.last_conversation_turns(tmp_path)] == ["real", "2101", "2100"]


def test_only_usable_messages(tmp_path: Path) -> None:
    """No summary or image row, and none whose speaker or text is damaged."""
    _active(
        tmp_path, "s", _row("summary", "so far", 0), _row("user", "hello", 1), _row(["x"], "a", 2), _row("user", {"a": 1}, 3),
        _row("image", "[image opened]", 4), _row("user", "  ", 5), {"speaker": "assistant", "text": "hi", "ts": 5},
    )
    assert [r["text"] for r in buffer.last_conversation_turns(tmp_path)] == ["hello", "hi"]


def test_an_unreadable_file_does_not_hide_the_others(tmp_path: Path) -> None:
    _active(tmp_path, "good", _row("user", "hello", 1))
    # A number too long for the JSON parser: the reader raises on it.
    (tmp_path / "active_conversations" / "bad.jsonl").write_text('{"ts": ' + "1" * 5000 + "}\n", encoding="utf-8")
    assert [r["text"] for r in buffer.last_conversation_turns(tmp_path)] == ["hello"]


def test_nothing_saved_yet(tmp_path: Path) -> None:
    assert buffer.last_conversation_turns(tmp_path) == []
    assert list(tmp_path.iterdir()) == []


def test_a_conversation_archived_while_it_is_read_is_still_found(tmp_path: Path, monkeypatch) -> None:
    folder = tmp_path / "archived_conversations"
    folder.mkdir()
    _active(tmp_path, "s", _row("user", "hello", 1))
    listed = buffer.archived_files_written_since

    def then_archive(persona_dir: Path, since) -> list[Path]:
        files = listed(persona_dir, since)
        write_jsonl(folder / "s.jsonl", [_row("user", "hello", 1)])
        (tmp_path / "active_conversations" / "s.jsonl").unlink(missing_ok=True)
        return files

    monkeypatch.setattr(buffer, "archived_files_written_since", then_archive)
    assert [r["text"] for r in buffer.last_conversation_turns(tmp_path)] == ["hello"]


def test_only_that_conversations_archive_is_read_in_full(tmp_path: Path, monkeypatch) -> None:
    """After a restore every archive is a new file."""
    folder = tmp_path / "archived_conversations"
    folder.mkdir()
    for day in (10, 11, 12):
        write_jsonl(folder / f"old{day}.jsonl", [_row("user", "older", 0, day=day)])
    write_jsonl(folder / "s.jsonl", [_row("user", "hello", 1)])
    read, read_jsonl = [], buffer.read_jsonl
    monkeypatch.setattr(buffer, "read_jsonl", lambda path, **kw: read.append(path.name) or read_jsonl(path, **kw))
    assert [r["text"] for r in buffer.last_conversation_turns(tmp_path)] == ["hello"]
    assert read == ["s.jsonl"]
