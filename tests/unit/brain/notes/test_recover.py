"""The update that writes the notes lost to a real line break (#1058)."""
import gzip
import json

import pytest

from brain.health.log_rotation import archive_path
from brain.health.parse_failures import PARSE_FAILURE_LOG
from brain.notes.recover import recover_lost_notes
from brain.update_errors import IndependentUpdateError

NAME = "2026-03-04 — the sea.md"
TEXT = "# the sea\n\n_2026-03-04_\n\nI dreamt\nof you.\n"


def _row(site: str, raw: str) -> str:
    return json.dumps({"ts": "2026-03-04T05:06:07+00:00", "site": site, "raw": raw}) + "\n"


def _persona(tmp_path):
    persona, folder = tmp_path / "persona", tmp_path / "notes"
    persona.mkdir()
    folder.mkdir()
    (persona / "persona_config.json").write_text(json.dumps({"notes_enabled": True, "notes_folder": str(folder)}))
    raw = '{"subject": "the sea", "body": "I dreamt\nof you."}'
    log = persona / PARSE_FAILURE_LOG
    archive_path(log, 1).write_bytes(gzip.compress(_row("notes", raw).encode()))
    log.write_text(_row("notes", raw.replace("sea", "cut")[:-5]) + _row("maker", raw.replace("sea", "sky")))
    return persona, folder


@pytest.mark.parametrize(
    ("held", "written"),
    [(None, NAME), ("Bob's own words", "2026-03-04 — the sea-2.md"), (TEXT.replace("\n", "\r\n"), None)],
    ids=["free", "name-taken", "already-there"],
)
def test_a_lost_note_is_written_once(tmp_path, held, written) -> None:
    persona, folder = _persona(tmp_path)
    if held:
        (folder / NAME).write_bytes(held.encode())

    recover_lost_notes(persona)

    files = {path.name: path.read_text(encoding="utf-8") for path in folder.iterdir()}
    assert files == ({NAME: held.replace("\r", "")} if held else {}) | ({written: TEXT} if written else {})
    if written:  # the user deletes it: it does not come back
        (folder / written).unlink()
        recover_lost_notes(persona)
        assert not (folder / written).exists()


def test_a_missing_folder_is_not_made_and_a_cut_reply_is_skipped(tmp_path) -> None:
    persona, folder = _persona(tmp_path)
    folder.rmdir()
    with pytest.raises(IndependentUpdateError, match="the notes folder is not there"):
        recover_lost_notes(persona)
    assert not folder.exists()

    folder.mkdir()
    draft = '{"subject": "draft", "body": "first try"} and then {"subject": "final", "body": "cut her'
    cut = json.loads(_row("notes", draft)) | {"raw_len": len(draft) + 1}
    (persona / PARSE_FAILURE_LOG).write_text(json.dumps(cut) + "\n")
    archive_path(persona / PARSE_FAILURE_LOG, 1).unlink()
    recover_lost_notes(persona)
    assert list(folder.iterdir()) == []


def test_a_note_that_fails_does_not_stop_the_ones_after_it(tmp_path) -> None:
    persona, folder = _persona(tmp_path)
    archive_path(persona / PARSE_FAILURE_LOG, 1).unlink()
    titles = ["locked", "\U00020000" * 60]  # the second is 240 bytes of title
    rows = [_row("notes", json.dumps({"subject": title, "body": "hi"})) for title in titles]
    (persona / PARSE_FAILURE_LOG).write_text("".join(rows))
    (folder / "2026-03-04 — locked.md").mkdir()  # the first one's name is taken by a folder
    (folder / "2026-03-04 — locked-2.md").symlink_to(tmp_path / "outside.md")  # and the next leads out of the folder

    with pytest.raises(IndependentUpdateError, match="notes_audit.jsonl says why"):
        recover_lost_notes(persona)

    assert (folder / f"2026-03-04 — {titles[1][:57]}.md").is_file()
