"""One golden fixture set for the watcher files and `status --json` (C48).

tests/fixtures/bridge_watcher_files/ holds the progress record, the hard-exit request, the stop intent (pending and
committed) and `nell supervisor status --json`; tests/fixtures/damage_note/ holds the damage note, and
tests/fixtures/question_notice/ the question notice with the answer file the app writes. The Python writers' output must equal
them; the Rust and TypeScript readers parse the same files in CI. A format change is made here and in every reader together.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from brain import process_identity
from brain.bridge import daemon, shutdown_progress, state_file
from brain.emotion import engine_files
from brain.health import damage_note, question_notice, unreadable

FIX = Path(__file__).resolve().parents[3] / "fixtures" / "bridge_watcher_files"
TOKEN = "linux:0b9c2f4e-1111-2222-3333-444455556666:4242:123456"


def _fixture(name: str) -> dict:
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def test_the_damage_note_the_app_reads_matches_the_fixture(tmp_path):
    """The app's Rust reader reads tests/fixtures/damage_note/ (#838 spec 8.5); the file name and shape are the brain's."""
    assert damage_note.write_note_once(tmp_path, ["memories.db", "hebbian.db"], "hourly copy")
    written = damage_note.note_path(tmp_path)
    rec = json.loads(written.read_text(encoding="utf-8"))
    fixture = json.loads((FIX.parent / "damage_note" / written.name).read_text(encoding="utf-8"))
    assert rec | {"found_at": fixture["found_at"]} == fixture


def test_the_question_notice_and_answer_the_app_shares_match_the_fixtures(tmp_path, monkeypatch):
    """The app's Rust code reads questions.json and writes an answer file equal to answer.json (#838 spec 6.5); the notice is
    the brain's own writing and the answer is one the brain carries out."""
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    persona = tmp_path / "personas" / "bob"
    persona.mkdir(parents=True)
    shared = FIX.parent / "question_notice"
    notice = json.loads((shared / "questions.json").read_text(encoding="utf-8"))
    offers = {name: entry for name, entry in notice["files"].items() if entry["question"] != "replace"}
    for name, entry in offers.items():
        question_notice.offer(persona, entry["question"], name, entry["why"])
    for name in notice["files"]:
        question_notice.note(persona / name)
    for name in ("interests.json", "memories.db", "persona_config.json"):
        unreadable._set_question(persona, name, True)
    unreadable._could_not(persona, "interests.json", "it could not be replaced: the disk is full")
    written = question_notice.read(persona)
    written["info"][0]["at"] = notice["info"][0]["at"]
    assert written == notice

    answer = json.loads((shared / "answer.json").read_text(encoding="utf-8"))
    request = persona / "question_request_0000000000001.json"
    for reply in ("no", "close"):
        files = answer["files"] if reply == "no" else ["interests.json"]
        request.write_text(json.dumps(answer | {"answer": reply, "files": files}), encoding="utf-8")
        unreadable.answer_requests(persona)
        assert not request.exists()
    after = question_notice.read(persona)
    assert [after["files"][name]["state"] for name in answer["files"]] == ["no", "no"] and after["info"] == []


def test_progress_record_matches_the_fixture(tmp_path):
    rec = shutdown_progress.progress_record(
        pid=4242, pid_token=TOKEN, persona="nell", requested_at="2026-10-19T21:00:00.000000+00:00",
        reason="user_stop", tasks=["background job: compaction", "chat reply"],
        updated_at="2026-10-19T21:00:01.000000+00:00",
    )
    assert rec == _fixture("progress.json")
    shutdown_progress.write_record(tmp_path, shutdown_progress.PROGRESS_FILENAME, rec)
    assert shutdown_progress.read_record(tmp_path, shutdown_progress.PROGRESS_FILENAME) == _fixture("progress.json")


def test_hard_exit_request_matches_the_fixture():
    rec = shutdown_progress.hard_exit_request(pid=4242, pid_token=TOKEN,
                                              requested_at="2026-10-19T21:03:00.000000+00:00")
    assert rec == _fixture("hard_exit_request.json")


@pytest.mark.parametrize("state", ["pending", "committed"])
def test_stop_intent_matches_the_fixture(state):
    rec = shutdown_progress.stop_intent(pid=4242, pid_token=TOKEN, state=state, nonce="a1b2c3d4e5f60718",
                                        at="2026-10-19T21:04:00.000000+00:00",
                                        boot="0b9c2f4e-1111-2222-3333-444455556666", legacy=False,
                                        helper_pid=5151,
                                        helper_token="linux:0b9c2f4e-1111-2222-3333-444455556666:5151:654321")
    assert rec == _fixture(f"stop_intent_{state}.json")


def test_status_json_matches_the_fixture(tmp_path, monkeypatch):
    pd = tmp_path / "nell"
    pd.mkdir()
    state_file.write(pd, state_file.BridgeState(
        persona="nell", pid=4242, port=5000, started_at="t", stopped_at=None, shutdown_clean=False,
        client_origin="tauri", pid_token=TOKEN, identity="token", phase="stopping", stop_reason="user_stop",
        stop_requested_at="2026-10-19T21:00:00.000000+00:00",
        supervisor={"state": "running", "restarts": 0, "last_error": None, "last_error_at": None}))
    shutdown_progress.write_record(pd, shutdown_progress.PROGRESS_FILENAME, _fixture("progress.json"))
    shutdown_progress.write_record(pd, shutdown_progress.INTENT_FILENAME, _fixture("stop_intent_pending.json"))
    engine_files.progress_path(pd).write_text(json.dumps(_fixture("engine_progress.json")), encoding="utf-8")
    monkeypatch.setattr(state_file, "bridge_liveness", lambda st, p: state_file.ALIVE)
    monkeypatch.setattr(process_identity, "holder_alive", lambda pid, token: True)
    assert daemon.status_dict(pd) == _fixture("status.json")


def test_engine_progress_record_matches_the_fixture(tmp_path):
    """HR5: the rebuild's progress record; the status field above carries it as written."""
    rec = engine_files.progress_record(
        pid=4242, pid_token=TOKEN, persona="nell", phase="rebuilding", done=1200, total=4800,
        updated_at="2026-10-19T21:00:30.000000+00:00",
    )
    assert rec == _fixture("engine_progress.json")
    assert engine_files.progress_path(tmp_path) == tmp_path / "engine_progress.json"
    shutdown_progress.write_record(tmp_path, "engine_progress.json", rec)
    assert engine_files.read_progress(tmp_path) == _fixture("engine_progress.json")


@pytest.mark.real_rebuild_step(reason="calls the real register_command_run, which the conftest otherwise makes a no-op")
def test_command_run_record_matches_the_fixture(tmp_path, monkeypatch):
    """HS3: the run record of a command (`<persona>/command_runs/<pid>.json`), as `register_command_run` writes it."""
    rec = engine_files.command_run_record(pid=4242, pid_token=TOKEN, persona="nell")
    assert rec == _fixture("command_run.json")
    assert engine_files.command_run_path(tmp_path, 4242) == tmp_path / "command_runs" / "4242.json"
    monkeypatch.setattr(process_identity, "own_pid", lambda: 4242)
    monkeypatch.setattr(process_identity, "own_token", lambda: TOKEN)
    monkeypatch.setattr(engine_files.atexit, "register", lambda *a, **k: None)  # no exit step left behind for the test run
    persona = tmp_path / "nell"
    persona.mkdir()
    engine_files.register_command_run(persona)
    assert json.loads((persona / "command_runs" / "4242.json").read_text(encoding="utf-8")) == _fixture("command_run.json")


def test_rebuild_notice_record_matches_the_fixture(tmp_path):
    """Point 5 of Hana's 11-18 review of #633: the notice of a switch-over that did not complete, as the one writer leaves it."""
    rec = engine_files.rebuild_notice_record(
        pid=4242, pid_token="linux:boot:4242:99", reason="the update stopped before it finished"
    )
    assert rec == _fixture("rebuild_notice.json")
    assert engine_files.rebuild_notice_path(tmp_path) == tmp_path / "rebuild_notice.json"
    shutdown_progress.write_record(tmp_path, "rebuild_notice.json", rec)
    assert engine_files.read_rebuild_notice(tmp_path) == _fixture("rebuild_notice.json")
    engine_files.settle_rebuild_notice(tmp_path, "the update stopped before it finished")
    assert set(json.loads(engine_files.rebuild_notice_path(tmp_path).read_text(encoding="utf-8"))) == set(_fixture("rebuild_notice.json"))


def test_status_has_no_engine_progress_without_a_record(tmp_path, monkeypatch):
    pd = tmp_path / "nell"
    pd.mkdir()
    monkeypatch.setattr(state_file, "bridge_liveness", lambda st, p: state_file.ALIVE)
    assert daemon.status_dict(pd)["engine_progress"] is None


def test_readers_ignore_a_record_of_another_bridge(tmp_path, monkeypatch):
    """C43 (a): the progress record of an earlier process is not this bridge's (no `remaining` in status)."""
    pd = tmp_path / "nell"
    pd.mkdir()
    state_file.write(pd, state_file.BridgeState(
        persona="nell", pid=4242, port=5000, started_at="t", stopped_at=None, shutdown_clean=False,
        client_origin="tauri", pid_token="linux:other:4242:9", identity="token", phase="running"))
    shutdown_progress.write_record(pd, shutdown_progress.PROGRESS_FILENAME, _fixture("progress.json"))
    monkeypatch.setattr(state_file, "bridge_liveness", lambda st, p: state_file.ALIVE)
    assert daemon.status_dict(pd)["remaining"] is None
