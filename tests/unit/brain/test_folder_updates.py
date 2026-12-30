"""The step that runs the due one-time updates of a folder and records main's number there (#594)."""

from __future__ import annotations

import json
import os

import pytest

from brain import folder_updates, paths, tunables
from brain.bridge.model_tier import model_for_tier
from brain.model_migration import migrate_persona_models
from brain.update_errors import IndependentUpdateError


@pytest.mark.parametrize(
    ("app", "config", "updates", "ran", "written"),
    [
        pytest.param(9, 4, [None, 4, 5, 3, 8], [None, 5, 8], 9, id="due-only"),
        pytest.param(5, 9, [7, None], [None], 5, id="lower-written"),
        pytest.param(5, 5, [None, 5], [None], None, id="equal"),
        pytest.param(9, 4, [None, "fail", 8], [None], None, id="failed"),
        pytest.param(9, 4, [None, "independent", 8], [None, 8], None, id="independent"),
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
        path.write_text(json.dumps({"provider": "fake", "searcher": "noop", "last_main_number": config}))
    before = path.read_bytes() if path.is_file() else None
    seen = []
    error_text = "made-up failure"  # a variable: the logged trace quotes source lines, never messages

    def make(number):
        def update(persona_dir):
            assert persona_dir == tmp_path
            if number == "fail":
                raise RuntimeError(error_text)
            if number == "independent":
                raise IndependentUpdateError("its own words") from RuntimeError(error_text)
            seen.append(number)
            # Where a record is expected, the update changes the config too: the change must survive the record.
            if written is not None and path.is_file():
                path.write_text(json.dumps({**json.loads(path.read_text()), "user_name": "Bob"}))

        return (8 if isinstance(number, str) else number, update)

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
    failed = bool({"fail", "independent"} & set(updates)) or config == "unreadable"
    assert ("did not finish" in caplog.text) == failed
    assert error_text not in caplog.text  # no error text in the log (#1058)


@pytest.mark.parametrize("settings", [None, "not [ toml"], ids=["started-wins", "settings-unreadable"])
def test_the_model_migration_decides_before_the_step_writes(monkeypatch, caplog, settings) -> None:
    """The step's save gives a file a new modified time, which the decision goes by when there is no last_opened_at."""

    def persona(name, **config):
        persona_dir = paths.get_persona_dir(name)
        persona_dir.mkdir(parents=True)
        (persona_dir / "persona_config.json").write_text(json.dumps({"provider": "claude-cli", "searcher": "ddgs", **config}))
        return persona_dir

    persona("started", model="claude-sonnet-4-6", last_opened_at="2026-01-01T00:00:00Z")
    never = persona("never-started", model="opus")
    os.utime(never / "persona_config.json", (1_600_000_000, 1_600_000_000))  # older than the other's last start
    if settings is not None:
        tunables._file_path().write_text(settings)
    monkeypatch.setattr(folder_updates, "APP_NUMBER", 9)

    folder_updates.run_due_updates(never)
    migrate_persona_models(paths.get_home(), never)  # a brain start comes after the step

    number = json.loads((never / "persona_config.json").read_text()).get("last_main_number")
    if settings is None:
        assert (model_for_tier("interactive-chat"), number) == ("claude-sonnet-4-6", 9)
    else:
        assert number is None
        assert "did not finish" in caplog.text
