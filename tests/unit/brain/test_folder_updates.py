"""The step that runs the due one-time updates of a folder and records main's number there (#594)."""

from __future__ import annotations

import json

import pytest

from brain import folder_updates


@pytest.mark.parametrize(
    ("app", "config", "updates", "ran", "written"),
    [
        pytest.param(9, 4, [None, 4, 5, 3, 8], [None, 5, 8], 9, id="due-only"),
        pytest.param(5, 9, [7, None], [None], 5, id="lower-written"),
        pytest.param(5, 5, [None, 5], [None], None, id="equal"),
        pytest.param(9, 4, [None, "fail", 8], [None], None, id="failed"),
        pytest.param(None, 4, [None], [], None, id="app-unknown"),
        pytest.param(9, "absent", [None, 1], [None, 1], None, id="no-config"),
        pytest.param(9, "unreadable", [None], [], None, id="unreadable"),
    ],
)
def test_run_due_updates(tmp_path, monkeypatch, caplog, app, config, updates, ran, written) -> None:
    path = tmp_path / "persona_config.json"
    if config == "unreadable":
        path.mkdir()
    elif config != "absent":
        path.write_text(json.dumps({"last_main_number": config}))
    before = path.read_bytes() if path.is_file() else None
    seen = []

    def make(number):
        def update(persona_dir):
            assert persona_dir == tmp_path
            if number == "fail":
                raise RuntimeError("made-up failure")
            seen.append(number)
            # Where a record is expected, the update changes the config too: the change must survive the record.
            if written is not None and path.is_file():
                path.write_text(json.dumps({**json.loads(path.read_text()), "user_name": "Bob"}))

        return (8 if number == "fail" else number, update)

    monkeypatch.setattr(folder_updates, "APP_NUMBER", app)
    monkeypatch.setattr(folder_updates, "UPDATES", [make(number) for number in updates])

    folder_updates.run_due_updates(tmp_path)

    assert seen == ran
    if written is not None:
        data = json.loads(path.read_text())
        assert (data["last_main_number"], data["user_name"]) == (written, "Bob")
    elif config == "absent":
        assert not path.exists()
    elif before is not None:
        assert path.read_bytes() == before  # nothing written
    failed = "fail" in updates or config == "unreadable"
    assert ("did not finish" in caplog.text) == failed
