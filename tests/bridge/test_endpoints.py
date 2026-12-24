"""Bridge endpoints — sync TestClient against an in-memory FastAPI app."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from brain.bridge.server import build_app
from brain.ingest.buffer import ingest_turn


def _make_client(persona_dir: Path) -> TestClient:
    """Build the FastAPI app pinned to a tmp persona and return a TestClient."""
    app = build_app(persona_dir=persona_dir, client_origin="tests")
    return TestClient(app)


def _patch_fake_provider(monkeypatch, reply: str = "default reply", extraction: str = "[]"):
    """Replace get_provider so the lifespan returns a stub that yields `reply`.

    Must be called BEFORE opening a TestClient so the lifespan picks up the
    stub at app startup.

    Patches brain.bridge.provider.get_provider (the SOURCE module).
    `build_tier_provider` (the `/sessions/close` route's housekeeping-tier
    extraction, and server.py's live `/chat` provider) does a fresh,
    function-scoped `from brain.bridge.provider import get_provider` on every
    call, so patching the source module reaches every site. server.py itself
    does not import `get_provider`.
    """
    import brain.bridge.provider as provider_module
    from brain.bridge.chat import ChatResponse

    class _Fake:
        def name(self):
            return "fake"

        def chat(self, messages, *, tools=None, options=None):
            return ChatResponse(content=reply, tool_calls=[])

        def generate(self, prompt, *, system=None):
            return extraction

    _fake_factory = lambda _name, **_kw: _Fake()  # noqa: E731
    monkeypatch.setattr(provider_module, "get_provider", _fake_factory)


def test_health_returns_ok(persona_dir: Path):
    with _make_client(persona_dir) as c:
        r = c.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["liveness"] == "ok"
        assert body["persona"] == persona_dir.name
        assert "uptime_s" in body
        assert body["sessions_active"] == 0
        assert "pending_alarms" in body  # from walk_persona/compute_pending_alarms
        assert body["supervisor_thread"] in ("not-started", "alive", "dead")
        assert body["health_scan"] == "ok"
        assert body["health_error"] is None


def test_health_counts_recent_parse_failures_per_site(persona_dir: Path):
    """#364: the parse-failure log's reader. A site whose replies stop parsing
    shows up here instead of failing quietly behind its fallback."""
    from brain.health.parse_failures import record_parse_failure

    record_parse_failure(persona_dir, site="extractor", raw="```json\n{", error="bad")
    record_parse_failure(persona_dir, site="extractor", raw="nope", error="bad")
    record_parse_failure(persona_dir, site="attunement", raw="nope", error="bad")
    with _make_client(persona_dir) as c:
        body = c.get("/health").json()
    assert body["parse_failures_24h"] == {"extractor": 2, "attunement": 1}


def test_health_counts_a_quarantine_flood_as_a_pending_alarm(persona_dir: Path):
    """#470 review item 5: the gate's quarantine file is read. A gate bug that quarantines everything raises a pending alarm."""
    import json
    from datetime import UTC, datetime, timedelta

    now = datetime.now(UTC)
    rows = [json.dumps({"quarantined_at": (now - timedelta(minutes=i)).isoformat(), "entry": {"id": f"c{i}"}}) for i in range(6)]
    (persona_dir / "consolidation_quarantine.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    with _make_client(persona_dir) as c:
        body = c.get("/health").json()
    assert body["health_scan"] == "ok"
    assert body["pending_alarms"] == 1


def test_health_reports_scan_failure(persona_dir: Path, monkeypatch):
    import brain.bridge.server as srv

    def boom(_persona_dir):
        raise OSError("scan broke")

    monkeypatch.setattr(srv, "walk_persona", boom)

    with _make_client(persona_dir) as c:
        r = c.get("/health")

    assert r.status_code == 200
    body = r.json()
    assert body["liveness"] == "ok"
    assert body["health_scan"] == "failed"
    assert "scan broke" in body["health_error"]


def test_session_new_returns_uuid_and_tracks_state(persona_dir: Path):
    with _make_client(persona_dir) as c:
        r = c.post("/session/new", json={"client": "tests"})
        assert r.status_code == 200
        body = r.json()
        sid = body["session_id"]
        assert len(sid) == 36  # uuid4 string
        assert body["persona"] == persona_dir.name
        assert "created_at" in body

        # /state/{sid} should now find it
        r2 = c.get(f"/state/{sid}")
        assert r2.status_code == 200
        s = r2.json()
        assert s["session_id"] == sid
        assert s["turns"] == 0
        assert s["history_len"] == 0
        assert s["in_flight"] is False


def test_state_returns_404_for_unknown_session(persona_dir: Path):
    with _make_client(persona_dir) as c:
        r = c.get("/state/00000000-0000-0000-0000-000000000000")
        assert r.status_code == 404


def test_state_rejects_malformed_path_session_id(persona_dir: Path):
    with _make_client(persona_dir) as c:
        assert c.get("/state/not-a-uuid").status_code == 422
        assert c.get("/state/../../etc/passwd").status_code == 404


def test_health_sessions_active_increments_after_new(persona_dir: Path):
    with _make_client(persona_dir) as c:
        c.post("/session/new", json={"client": "tests"})
        c.post("/session/new", json={"client": "tests"})
        r = c.get("/health")
        assert r.json()["sessions_active"] == 2


# ---------------------------------------------------------------------------
# Task 5 — /chat, /sessions/close, /stream
# ---------------------------------------------------------------------------


def test_chat_404_unknown_session(persona_dir: Path):
    with _make_client(persona_dir) as c:
        r = c.post(
            "/chat",
            json={"session_id": "00000000-0000-0000-0000-000000000000", "message": "hi"},
        )
        assert r.status_code == 404


def test_chat_rejects_invalid_session_id_shape(persona_dir: Path):
    with _make_client(persona_dir) as c:
        r = c.post("/chat", json={"session_id": "no-such-sid", "message": "hi"})
        assert r.status_code == 422


def test_chat_round_trip_with_fake_provider(persona_dir: Path, monkeypatch):
    """Mock provider returns a fixed reply; verify /chat returns it and history persists."""
    _patch_fake_provider(monkeypatch, reply="hello, hana")
    with _make_client(persona_dir) as c:
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        r = c.post("/chat", json={"session_id": sid, "message": "hi"})
        assert r.status_code == 200
        body = r.json()
        assert body["reply"] == "hello, hana"
        assert body["turn"] == 1
        assert "duration_ms" in body
        assert body["persistence_ok"] is True
        assert body["persistence_error"] is None
        assert body["metadata"]["persistence_ok"] is True

        s = c.get(f"/state/{sid}").json()
        assert s["turns"] == 1
        assert s["history_len"] == 2  # user + assistant


def test_chat_rejects_empty_and_oversized_messages(persona_dir: Path, monkeypatch):
    """HTTP chat should reject messages outside the supported size contract."""
    _patch_fake_provider(monkeypatch, reply="hello")
    with _make_client(persona_dir) as c:
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        assert c.post("/chat", json={"session_id": sid, "message": ""}).status_code == 422
        assert c.post("/chat", json={"session_id": sid, "message": "x" * 20001}).status_code == 422


def test_session_new_rejects_unknown_client_label(persona_dir: Path):
    with _make_client(persona_dir) as c:
        r = c.post("/session/new", json={"client": "surprise-browser"})
        assert r.status_code == 422


def test_sessions_close_returns_ingest_report(persona_dir: Path, monkeypatch):
    """Close after a chat: should return committed/enqueued/deduped/etc counts."""
    _patch_fake_provider(monkeypatch, reply="goodbye")
    with _make_client(persona_dir) as c:
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        c.post("/chat", json={"session_id": sid, "message": "see you"})
        r = c.post("/sessions/close", json={"session_id": sid})
        assert r.status_code == 200
        body = r.json()
        assert body["session_id"] == sid
        assert "committed" in body
        assert "enqueued" in body
        assert "deduped" in body
        assert "soul_queue_errors" in body
        assert "errors" in body


def test_sessions_close_gated_extraction_reports_enqueued_not_committed(
    persona_dir: Path, monkeypatch
):
    """#167 C5 (dynamic-success): a real gated-label extraction closes with
    committed=0 / enqueued=1 in the HTTP response body, not the old (wrong)
    committed=1 / enqueued=0."""
    _patch_fake_provider(
        monkeypatch,
        reply="goodbye",
        extraction='[{"text": "a gated fact from chat", "label": "fact", "importance": 5}]',
    )
    with _make_client(persona_dir) as c:
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        c.post("/chat", json={"session_id": sid, "message": "remember this"})
        r = c.post("/sessions/close", json={"session_id": sid})
        assert r.status_code == 200
        body = r.json()
        assert body["committed"] == 0
        assert body["enqueued"] == 1


def test_sessions_close_with_report_errors_stays_retryable(persona_dir: Path, monkeypatch):
    """A retryable ingest report must not remove the live session registry entry."""
    from brain.ingest.types import IngestReport

    calls = 0

    def fake_close(*args, **kwargs):
        nonlocal calls
        calls += 1
        report = IngestReport(session_id=args[1], reached_end=True)  # #523: a completed close reaches the end
        if calls == 1:
            report.errors = 1
            # #167 C5 (dynamic-error): a distinct, non-zero value chosen so a
            # copy-paste/typo bug referencing the wrong field on this branch
            # would be caught, not just "some number appeared".
            report.enqueued = 3
        return report

    monkeypatch.setattr("brain.bridge.server._close_session_blocking", fake_close)

    with _make_client(persona_dir) as c:
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        first = c.post("/sessions/close", json={"session_id": sid})
        assert first.status_code == 502
        detail = first.json()["detail"]
        assert detail["closed"] is False
        assert detail["errors"] == 1
        assert detail["enqueued"] == 3

        # The same session id is still known and can be retried.
        assert c.get(f"/state/{sid}").status_code == 200
        second = c.post("/sessions/close", json={"session_id": sid})
        assert second.status_code == 200
        assert second.json()["closed"] is True


def test_sessions_close_exception_stays_retryable(persona_dir: Path, monkeypatch):
    calls = 0

    def fake_close(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("extractor exploded")
        from brain.ingest.types import IngestReport

        return IngestReport(session_id=args[1], reached_end=True)  # #523: a completed close reaches the end

    monkeypatch.setattr("brain.bridge.server._close_session_blocking", fake_close)

    with _make_client(persona_dir) as c:
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        first = c.post("/sessions/close", json={"session_id": sid})
        assert first.status_code == 502
        detail = first.json()["detail"]
        assert detail["closed"] is False
        # #167: the outer exception handler runs before any IngestReport exists,
        # so both counters are the constant 0 — never mistaken for "0 gated items".
        assert detail["committed"] == 0
        assert detail["enqueued"] == 0

        second = c.post("/sessions/close", json={"session_id": sid})
        assert second.status_code == 200
        assert second.json()["closed"] is True


def test_stream_rejects_malformed_path_session_id(persona_dir: Path, monkeypatch):
    monkeypatch.setenv("NELL_STREAM_CHUNK_DELAY_MS", "0")
    _patch_fake_provider(monkeypatch, reply="hello")
    with _make_client(persona_dir) as c:
        with c.websocket_connect("/stream/not-a-uuid") as ws:
            frame = ws.receive_json()
            assert frame == {"type": "error", "code": "invalid_session_id", "done": True}


def test_stream_round_trip(persona_dir: Path, monkeypatch):
    """WS /stream/{sid} sends started, reply_chunks, done."""
    monkeypatch.setenv("NELL_STREAM_CHUNK_DELAY_MS", "0")  # no artificial delay in tests
    _patch_fake_provider(monkeypatch, reply="hello world from nell")
    with _make_client(persona_dir) as c:
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        with c.websocket_connect(f"/stream/{sid}") as ws:
            ws.send_json({"message": "hi"})
            frames = []
            while True:
                f = ws.receive_json()
                frames.append(f)
                if f.get("type") == "done":
                    break

    types = [f["type"] for f in frames]
    assert types[0] == "started"
    assert types[-1] == "done"
    assert "reply_chunk" in types
    assert frames[-1]["metadata"]["persistence_ok"] is True
    assert frames[-1]["persistence_ok"] is True
    assert frames[-1]["persistence_error"] is None
    chunked = "".join(f["text"] for f in frames if f.get("type") == "reply_chunk")
    assert chunked == "hello world from nell"


def test_stream_chunks_survive_a_worker_that_finishes_before_the_loop_resumes(
    persona_dir: Path, monkeypatch
):
    """The end-of-reply sentinel must queue BEHIND every chunk the worker thread pushed.

    The proxy pushes chunks with `loop.call_soon_threadsafe(put_nowait, ...)`. When the
    worker finishes before the loop thread gets back to the `await asyncio.to_thread(...)`
    (a short reply), the await returns without yielding and those callbacks are still
    pending in the loop's ready queue; a direct `chunk_q.put_nowait(None)` in the handler's
    `finally` overtook them, the forwarder stopped early and the client - which builds the
    reply only from reply_chunk frames - showed a truncated reply (the persisted turn was
    complete). This forces that ordering: the stand-in runs the worker to completion before
    it returns, without yielding to the loop.
    """
    import asyncio
    import threading

    monkeypatch.setenv("NELL_STREAM_CHUNK_DELAY_MS", "0")
    _patch_fake_provider(monkeypatch, reply="hello world from nell")

    async def _to_thread_that_finishes_first(fn, /, *args, **kwargs):
        box: dict = {}

        def _run() -> None:
            try:
                box["result"] = fn(*args, **kwargs)
            except BaseException as exc:  # noqa: BLE001 - re-raised below, as to_thread would
                box["error"] = exc

        worker = threading.Thread(target=_run)
        worker.start()
        worker.join()  # the loop thread is parked here, so every callback the worker queued is pending
        if "error" in box:
            raise box["error"]
        return box["result"]

    with _make_client(persona_dir) as c:
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        monkeypatch.setattr(asyncio, "to_thread", _to_thread_that_finishes_first)
        with c.websocket_connect(f"/stream/{sid}") as ws:
            ws.send_json({"message": "hi"})
            frames = []
            while True:
                f = ws.receive_json()
                frames.append(f)
                if f.get("type") == "done":
                    break

    chunked = "".join(f["text"] for f in frames if f.get("type") == "reply_chunk")
    assert chunked == "hello world from nell", [f.get("type") for f in frames]


def test_stream_emits_keepalive_during_silent_provider_stretch(persona_dir: Path, monkeypatch):
    """A silent provider stretch (first-token latency / tool round-trip) must
    produce server keepalive frames so the client's 60s idle timer never fires
    mid-turn. Regression for the 2026-06-04 live-validation 'stream idle
    timeout': the forward loop only sent reply_chunk frames, so any gap longer
    than the client idle budget killed the WS (WebSocketDisconnect 1006)."""
    import time as _time

    import brain.bridge.provider as provider_module
    from brain import paths
    from brain.bridge.chat import ChatResponse

    # Short keepalive interval so the test doesn't sleep for the real 15s. The settings file holds every setting, so the
    # interval is set the way a user would set it (in the file), not by patching the code default. One second is the
    # smallest interval an override may set (#524 raises anything lower to it), so the silent stretch below is longer.
    from tests.tunables_file import write_values

    write_values(paths.get_home(), {"bridge.stream_keepalive_seconds": 1.0})
    monkeypatch.setenv("NELL_STREAM_CHUNK_DELAY_MS", "0")

    class _SlowFake:
        def name(self):
            return "slow-fake"

        def chat(self, messages, *, tools=None, options=None):
            # Simulate the model going silent (no streamed deltas) for well
            # over the keepalive interval before the reply lands.
            _time.sleep(1.5)
            return ChatResponse(content="late reply", tool_calls=[])

        def generate(self, prompt, *, system=None):
            return "[]"

    # server.py's lifespan calls model_tier.build_tier_provider (a
    # function-scoped import of get_provider from the SOURCE module), not a
    # module-level `server.get_provider`: patch the source.
    monkeypatch.setattr(provider_module, "get_provider", lambda _name, **_kw: _SlowFake())

    with _make_client(persona_dir) as c:
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        with c.websocket_connect(f"/stream/{sid}") as ws:
            ws.send_json({"message": "hi"})
            frames = []
            while True:
                f = ws.receive_json()
                frames.append(f)
                if f.get("type") == "done":
                    break

    types = [f["type"] for f in frames]
    assert "keepalive" in types, f"expected ≥1 keepalive frame during silence; got {types}"
    assert types[-1] == "done"
    chunked = "".join(f["text"] for f in frames if f.get("type") == "reply_chunk")
    assert chunked == "late reply"


def test_stream_accepts_bearer_websocket_subprotocol(persona_dir: Path, monkeypatch):
    """WS auth should not require putting the bearer token in the URL query string."""
    monkeypatch.setenv("NELL_STREAM_CHUNK_DELAY_MS", "0")
    _patch_fake_provider(monkeypatch, reply="hello")
    app = build_app(persona_dir=persona_dir, client_origin="tests", auth_token="secret-token")
    with TestClient(app) as c:
        sid = c.post(
            "/session/new",
            json={"client": "tests"},
            headers={"Authorization": "Bearer secret-token"},
        ).json()["session_id"]
        with c.websocket_connect(f"/stream/{sid}", subprotocols=["bearer", "secret-token"]) as ws:
            assert ws.accepted_subprotocol == "bearer"
            ws.send_json({"message": "hi"})
            frames = []
            while True:
                frame = ws.receive_json()
                frames.append(frame)
                if frame.get("type") == "done":
                    break

    assert frames[-1]["type"] == "done"


def test_persona_state_endpoint_returns_aggregated_shape(persona_dir: Path):
    """GET /persona/state returns the aggregated panel data — emotions, body,
    interior, soul_highlight, mode. Auth-required like every other surface."""
    with _make_client(persona_dir) as c:
        r = c.get("/persona/state")
        assert r.status_code == 200
        body = r.json()
        # All five top-level fields present
        for k in ("persona", "emotions", "body", "interior", "soul_highlight", "mode"):
            assert k in body
        # Mode is "live" by default (provider-failover not yet wired)
        assert body["mode"] == "live"
        # Interior keys preserved even on a fresh persona
        for k in ("dream", "research", "heartbeat", "reflex"):
            assert k in body["interior"]


def test_persona_state_endpoint_requires_auth(persona_dir: Path):
    """No bearer token → 401, matches every other authed endpoint."""
    from brain.bridge.server import build_app

    app = build_app(persona_dir=persona_dir, client_origin="tests", auth_token="secret")
    with TestClient(app) as c:
        r = c.get("/persona/state")  # no auth header
        assert r.status_code in (401, 403)


# ---------------------------------------------------------------------------
# image_shas — multimodal chat threading
# ---------------------------------------------------------------------------

import hashlib  # noqa: E402 — late import groups with the image-tests block below

_TINY_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c63606060600000000400015e36b8c80000000049454e44ae426082"
)


def test_chat_accepts_shared_files_and_surfaces_path(persona_dir: Path, monkeypatch):
    """POST /chat with shared_files: the buffer user turn carries the surfaced
    path (plain text), and NO image_shas transport metadata is written."""
    _patch_fake_provider(monkeypatch, reply="I see you.")
    with _make_client(persona_dir) as c:
        # Upload a real image first so the sha resolves.
        up = c.post(
            "/upload",
            files={"file": ("p.png", _TINY_PNG, "image/png")},
        )
        assert up.status_code == 200
        sha = up.json()["sha"]
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        r = c.post(
            "/chat",
            json={
                "session_id": sid,
                "message": "look at this",
                "shared_files": [{"kind": "image", "sha": sha, "media_type": "image/png"}],
            },
        )
        assert r.status_code == 200, r.text
        from brain.ingest.buffer import read_session

        turns = read_session(persona_dir, sid)
        user_turn = next(t for t in turns if t["speaker"] == "user")
        # New behaviour: the path rides the user text as plain text; no image_shas.
        assert "the user shared a file" in user_turn["text"]
        assert sha in user_turn["text"]
        assert "image_shas" not in user_turn


def test_chat_rejects_too_many_shared_files(persona_dir: Path, monkeypatch):
    _patch_fake_provider(monkeypatch, reply="ok")
    with _make_client(persona_dir) as c:
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        r = c.post(
            "/chat",
            json={
                "session_id": sid,
                "message": "lots",
                "shared_files": [
                    {"kind": "image", "sha": hashlib.sha256(str(i).encode()).hexdigest()}
                    for i in range(9)
                ],
            },
        )
        assert r.status_code == 422


def test_chat_image_shas_default_empty_works(persona_dir: Path, monkeypatch):
    """No image_shas key — backward compat, behaves like text-only chat."""
    _patch_fake_provider(monkeypatch, reply="ok")
    with _make_client(persona_dir) as c:
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        r = c.post("/chat", json={"session_id": sid, "message": "no images"})
        assert r.status_code == 200
        from brain.ingest.buffer import read_session

        turns = read_session(persona_dir, sid)
        user_turn = next(t for t in turns if t["speaker"] == "user")
        assert "image_shas" not in user_turn


def test_chat_with_missing_shared_file_still_completes(persona_dir: Path, monkeypatch):
    """A shared image whose bytes aren't on disk — chat still completes.

    The engine resolves the path (image_path doesn't require existence), and
    the model would simply get a read error if it tried to read it; the chat
    turn itself must not break.
    """
    _patch_fake_provider(monkeypatch, reply="ok")
    with _make_client(persona_dir) as c:
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        ghost = "f" * 64
        r = c.post(
            "/chat",
            json={
                "session_id": sid,
                "message": "ghost image",
                "shared_files": [{"kind": "image", "sha": ghost, "media_type": "image/png"}],
            },
        )
        assert r.status_code == 200


def test_stream_accepts_shared_files_in_request_frame(persona_dir: Path, monkeypatch):
    """WS /stream/{sid} accepts shared_files alongside message; the buffer user
    turn carries the surfaced path (plain text), not image_shas."""
    monkeypatch.setenv("NELL_STREAM_CHUNK_DELAY_MS", "0")
    _patch_fake_provider(monkeypatch, reply="seen")
    with _make_client(persona_dir) as c:
        up = c.post(
            "/upload",
            files={"file": ("p.png", _TINY_PNG, "image/png")},
        )
        sha = up.json()["sha"]
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        with c.websocket_connect(f"/stream/{sid}") as ws:
            ws.send_json(
                {
                    "message": "look",
                    "shared_files": [{"kind": "image", "sha": sha, "media_type": "image/png"}],
                }
            )
            while True:
                f = ws.receive_json()
                if f.get("type") == "done":
                    break
        from brain.ingest.buffer import read_session

        turns = read_session(persona_dir, sid)
        user_turn = next(t for t in turns if t["speaker"] == "user")
        assert "the user shared a file" in user_turn["text"]
        assert sha in user_turn["text"]
        assert "image_shas" not in user_turn


def test_stream_rejects_invalid_shared_files_field(persona_dir: Path, monkeypatch):
    """WS frame with too many shared_files closes with an error frame."""
    monkeypatch.setenv("NELL_STREAM_CHUNK_DELAY_MS", "0")
    _patch_fake_provider(monkeypatch, reply="ok")
    with _make_client(persona_dir) as c:
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        with c.websocket_connect(f"/stream/{sid}") as ws:
            ws.send_json(
                {"message": "x", "shared_files": [{"kind": "image", "sha": "a" * 64}] * 9}
            )
            f = ws.receive_json()
            assert f.get("type") == "error"
            assert f.get("code") == "invalid_shared_files"


def test_stream_with_reply_to_audit_id_transitions_audit_to_replied_explicit(
    persona_dir: Path,
    monkeypatch,
):
    """Bundle A #4: WS /stream payload with ``reply_to_audit_id`` triggers a
    server-side audit transition + memory re-render atomically with the chat
    turn — no renderer-side POST /initiate/state needed.
    """
    monkeypatch.setenv("NELL_STREAM_CHUNK_DELAY_MS", "0")
    _patch_fake_provider(monkeypatch, reply="ack")
    _seed_audit_row(persona_dir, audit_id="ia_streamreply", state="delivered")

    with _make_client(persona_dir) as c:
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        with c.websocket_connect(f"/stream/{sid}") as ws:
            ws.send_json(
                {"message": "yes, I felt it too", "reply_to_audit_id": "ia_streamreply"},
            )
            while True:
                f = ws.receive_json()
                if f.get("type") == "done":
                    break

    rows = _read_audit_rows(persona_dir)
    target = next(r for r in rows if r["audit_id"] == "ia_streamreply")
    assert target["delivery"]["current_state"] == "replied_explicit"


def test_stream_without_reply_to_audit_id_leaves_audit_untouched(
    persona_dir: Path,
    monkeypatch,
):
    """Sanity: a chat turn without ``reply_to_audit_id`` doesn't mutate any
    audit row. Prevents the server-side transition from over-firing.
    """
    monkeypatch.setenv("NELL_STREAM_CHUNK_DELAY_MS", "0")
    _patch_fake_provider(monkeypatch, reply="ok")
    _seed_audit_row(persona_dir, audit_id="ia_untouched", state="delivered")

    with _make_client(persona_dir) as c:
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        with c.websocket_connect(f"/stream/{sid}") as ws:
            ws.send_json({"message": "regular message"})
            while True:
                f = ws.receive_json()
                if f.get("type") == "done":
                    break

    rows = _read_audit_rows(persona_dir)
    target = next(r for r in rows if r["audit_id"] == "ia_untouched")
    assert target["delivery"]["current_state"] == "delivered"


def test_stream_rejects_non_string_reply_to_audit_id(persona_dir: Path, monkeypatch):
    """Invalid ``reply_to_audit_id`` (non-string) closes with a typed error."""
    monkeypatch.setenv("NELL_STREAM_CHUNK_DELAY_MS", "0")
    _patch_fake_provider(monkeypatch, reply="ok")
    with _make_client(persona_dir) as c:
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        with c.websocket_connect(f"/stream/{sid}") as ws:
            ws.send_json({"message": "x", "reply_to_audit_id": 42})
            f = ws.receive_json()
            assert f.get("type") == "error"
            assert f.get("code") == "invalid_reply_to_audit_id"


def test_stream_closes_cleanly_after_done(persona_dir: Path, monkeypatch):
    """The WS Close frame after `done` carries code 1000 (not 1006).

    Regression guard for the 2026-05-07 wizard-validation finding:
    Hana saw 'ws closed (1006): unknown' in the chat panel after every
    successful chat round-trip because the bridge handler returned
    without explicitly closing the WS, so FastAPI tore down the
    underlying TCP without sending a Close frame and the browser
    reported abnormal closure.
    """
    monkeypatch.setenv("NELL_STREAM_CHUNK_DELAY_MS", "0")
    _patch_fake_provider(monkeypatch, reply="all good")
    with _make_client(persona_dir) as c:
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        with c.websocket_connect(f"/stream/{sid}") as ws:
            ws.send_json({"message": "hi"})
            saw_done = False
            while True:
                f = ws.receive_json()
                if f.get("type") == "done":
                    saw_done = True
                    break
            assert saw_done, "stream never sent the done frame"
            # After done the server should close cleanly. Starlette's
            # TestClient surfaces this via WebSocketDisconnect with the
            # close code on .code.
            from starlette.websockets import WebSocketDisconnect

            try:
                # Any further receive should raise with the close code.
                ws.receive_json()
                raise AssertionError("server did not close after done")
            except WebSocketDisconnect as exc:
                assert exc.code == 1000, f"expected clean close 1000, got {exc.code}"


# ---------------------------------------------------------------------------
# F-201 Phase B — /sessions/active + hydrate-on-miss
# ---------------------------------------------------------------------------


def _seed_buffer(persona_dir: Path, sid: str, *, last_age_hours: float, pairs: int = 1) -> None:
    """Seed an active_conversations/<sid>.jsonl with ``pairs`` user+assistant
    turns whose last ts is ``last_age_hours`` in the past."""
    now = datetime.now(UTC)
    last_ts = now - timedelta(hours=last_age_hours)
    for i in range(pairs):
        # Stamp earlier turns slightly before the last one — order matters
        # because /sessions/active reads the *last* line.
        u_ts = last_ts - timedelta(seconds=(pairs - i) * 2)
        a_ts = last_ts - timedelta(seconds=(pairs - i) * 2 - 1)
        if i == pairs - 1:
            a_ts = last_ts  # final assistant turn anchors the age window
        ingest_turn(
            persona_dir,
            {
                "session_id": sid,
                "speaker": "user",
                "text": f"u{i}",
                "ts": u_ts.isoformat(),
            },
        )
        ingest_turn(
            persona_dir,
            {
                "session_id": sid,
                "speaker": "assistant",
                "text": f"a{i}",
                "ts": a_ts.isoformat(),
            },
        )


def test_sessions_active_returns_null_when_no_buffers(persona_dir: Path):
    with _make_client(persona_dir) as c:
        r = c.get("/sessions/active")
        assert r.status_code == 200
        assert r.json() == {"session_id": None}


def test_sessions_active_returns_youngest_recent_session(persona_dir: Path):
    """Two recent buffers — return the one with the most recent last turn."""
    old_recent = "11111111-1111-1111-1111-111111111111"
    young_recent = "22222222-2222-2222-2222-222222222222"
    _seed_buffer(persona_dir, old_recent, last_age_hours=2.0)
    _seed_buffer(persona_dir, young_recent, last_age_hours=0.5)
    with _make_client(persona_dir) as c:
        r = c.get("/sessions/active")
        assert r.status_code == 200
        assert r.json() == {"session_id": young_recent}


def test_sessions_active_skips_stale_over_24h(persona_dir: Path):
    """Buffer older than 24h is not attach-eligible."""
    stale = "33333333-3333-3333-3333-333333333333"
    _seed_buffer(persona_dir, stale, last_age_hours=25.0)
    with _make_client(persona_dir) as c:
        r = c.get("/sessions/active")
        assert r.json() == {"session_id": None}


def test_sessions_active_picks_recent_over_stale(persona_dir: Path):
    stale = "44444444-4444-4444-4444-444444444444"
    recent = "55555555-5555-5555-5555-555555555555"
    _seed_buffer(persona_dir, stale, last_age_hours=48.0)
    _seed_buffer(persona_dir, recent, last_age_hours=1.0)
    with _make_client(persona_dir) as c:
        r = c.get("/sessions/active")
        assert r.json() == {"session_id": recent}


def test_state_hydrates_from_buffer_on_unknown_session(persona_dir: Path):
    """F-201 Phase B: /state/<sid> hydrates a session whose buffer exists
    on disk but whose in-memory entry was lost (bridge restart simulation)."""
    sid = "66666666-6666-6666-6666-666666666666"
    _seed_buffer(persona_dir, sid, last_age_hours=0.1, pairs=2)
    with _make_client(persona_dir) as c:
        r = c.get(f"/state/{sid}")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["session_id"] == sid
        assert body["persona"] == persona_dir.name
        # 2 user + 2 assistant turns -> 2 pairs.
        assert body["turns"] == 2
        # history_len is the in-memory history list, which is empty after
        # hydration (engine reads the buffer for prompt context).
        assert body["history_len"] == 0


def test_chat_hydrates_from_buffer_on_unknown_session(persona_dir: Path, monkeypatch):
    """F-201 Phase B: /chat hydrates instead of 404 when a buffer survives a restart."""
    _patch_fake_provider(monkeypatch, reply="welcome back")
    sid = "77777777-7777-7777-7777-777777777777"
    _seed_buffer(persona_dir, sid, last_age_hours=0.1, pairs=1)
    with _make_client(persona_dir) as c:
        r = c.post("/chat", json={"session_id": sid, "message": "still here"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["session_id"] == sid
        assert body["reply"] == "welcome back"


def test_sessions_close_hydrates_from_buffer_on_unknown_session(persona_dir: Path, monkeypatch):
    """F-201 Phase B: /sessions/close drains a buffer left over from a restart."""
    _patch_fake_provider(monkeypatch)
    sid = "88888888-8888-8888-8888-888888888888"
    _seed_buffer(persona_dir, sid, last_age_hours=0.1, pairs=1)
    with _make_client(persona_dir) as c:
        r = c.post("/sessions/close", json={"session_id": sid})
        assert r.status_code == 200, r.text
        assert r.json()["closed"] is True


# ── /initiate/state — renderer-driven state transitions ─────────────────────


def _seed_audit_row(
    persona_dir: Path,
    *,
    audit_id: str,
    state: str,
    subject: str = "the dream",
    tone_rendered: str = "the dream landed somewhere this morning",
) -> None:
    """Append one AuditRow with delivery.current_state preset."""
    from brain.initiate.audit import append_audit_row
    from brain.initiate.schemas import AuditRow

    row = AuditRow(
        audit_id=audit_id,
        candidate_id=f"ic_{audit_id}",
        ts="2026-05-11T14:47:09+00:00",
        kind="message",
        subject=subject,
        tone_rendered=tone_rendered,
        decision="send_quiet",
        decision_reasoning="resonance is real",
        gate_check={"allowed": True, "reason": None},
        delivery={
            "delivered_at": "2026-05-11T14:47:09+00:00",
            "state_transitions": [
                {"to": "delivered", "at": "2026-05-11T14:47:09+00:00"},
            ],
            "current_state": state,
        },
    )
    append_audit_row(persona_dir, row)


def _read_audit_rows(persona_dir: Path) -> list[dict]:
    """Read initiate_audit.jsonl as raw dicts (for asserting current_state)."""
    import json

    path = persona_dir / "initiate_audit.jsonl"
    out: list[dict] = []
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            out.append(json.loads(stripped))
    return out


def test_post_initiate_state_transition_records_audit_and_memory(
    persona_dir: Path,
) -> None:
    """POST /initiate/state — renderer reports a state event (read/dismissed)."""
    _seed_audit_row(persona_dir, audit_id="ia_001", state="delivered")

    with _make_client(persona_dir) as c:
        r = c.post(
            "/initiate/state",
            json={"audit_id": "ia_001", "new_state": "read"},
        )
    assert r.status_code == 200, r.text
    assert r.json() == {"ok": True, "new_state": "read"}

    rows = _read_audit_rows(persona_dir)
    target = next(r for r in rows if r["audit_id"] == "ia_001")
    assert target["delivery"]["current_state"] == "read"


def test_post_initiate_state_rejects_unknown_state(persona_dir: Path) -> None:
    _seed_audit_row(persona_dir, audit_id="ia_001", state="delivered")
    with _make_client(persona_dir) as c:
        r = c.post(
            "/initiate/state",
            json={"audit_id": "ia_001", "new_state": "garbage"},
        )
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# /initiate/voice-edit/accept and /reject
# ---------------------------------------------------------------------------


def _seed_voice_edit_audit(
    persona_dir: Path,
    *,
    audit_id: str,
    old_text: str,
    new_text: str,
) -> None:
    """Append a voice_edit_proposal audit row with a one-line unified diff."""
    from brain.initiate.audit import append_audit_row
    from brain.initiate.schemas import AuditRow

    diff = f"- {old_text}\n+ {new_text}\n"
    row = AuditRow(
        audit_id=audit_id,
        candidate_id=f"ic_{audit_id}",
        ts="2026-05-11T14:47:09+00:00",
        kind="voice_edit_proposal",
        subject="a small edit to my voice",
        tone_rendered=(f"Proposing to change my voice: {old_text!r} -> {new_text!r}."),
        decision="send_quiet",
        decision_reasoning="the pattern showed up three times",
        gate_check={"allowed": True, "reason": None},
        delivery={
            "delivered_at": "2026-05-11T14:47:09+00:00",
            "state_transitions": [
                {"to": "delivered", "at": "2026-05-11T14:47:09+00:00"},
            ],
            "current_state": "delivered",
        },
        diff=diff,
    )
    append_audit_row(persona_dir, row)


def test_post_voice_edit_accept_applies_diff_and_writes_three_places(
    persona_dir: Path,
) -> None:
    """Accept writes audit + memory + voice_evolution AND modifies voice.md."""
    voice_path = persona_dir / "voice.md"
    voice_path.write_text("line A\nold line\nline C\n")
    _seed_voice_edit_audit(
        persona_dir,
        audit_id="ia_ve_001",
        old_text="old line",
        new_text="new line",
    )
    with _make_client(persona_dir) as c:
        r = c.post(
            "/initiate/voice-edit/accept",
            json={"audit_id": "ia_ve_001", "with_edits": None},
        )
    assert r.status_code == 200, r.text
    body = voice_path.read_text()
    assert "new line" in body
    assert "old line" not in body

    from brain.soul.store import SoulStore

    store = SoulStore(str(persona_dir / "crystallizations.db"))
    try:
        evolutions = store.list_voice_evolution()
    finally:
        store.close()
    assert len(evolutions) == 1
    assert evolutions[0].audit_id == "ia_ve_001"
    assert evolutions[0].new_text == "new line"
    assert evolutions[0].user_modified is False


@pytest.mark.no_base_failure(reason="pin: the raw read found no old text in a damaged file either; the move to the text read must not change that")
def test_post_voice_edit_accept_never_writes_the_starter_template_over_a_damaged_voice(persona_dir: Path) -> None:
    """A damaged voice.md with no valid copy reads as the starter template; an edit of that text must not replace the file."""
    from brain.chat.voice import DEFAULT_VOICE_TEMPLATE

    voice_path = persona_dir / "voice.md"
    voice_path.write_bytes(b"\x00")
    starter_line = DEFAULT_VOICE_TEMPLATE.format(persona_name=persona_dir.name).splitlines()[0]
    _seed_voice_edit_audit(persona_dir, audit_id="ia_ve_001", old_text=starter_line, new_text="new line")
    with _make_client(persona_dir) as c:
        r = c.post("/initiate/voice-edit/accept", json={"audit_id": "ia_ve_001", "with_edits": None})
    assert r.status_code == 409, r.text
    assert voice_path.read_bytes() == b"\x00"


def test_post_voice_edit_accept_with_edits_records_user_modified(
    persona_dir: Path,
) -> None:
    voice_path = persona_dir / "voice.md"
    voice_path.write_text("line A\nold line\nline C\n")
    _seed_voice_edit_audit(
        persona_dir,
        audit_id="ia_ve_001",
        old_text="old line",
        new_text="new line proposed",
    )
    with _make_client(persona_dir) as c:
        r = c.post(
            "/initiate/voice-edit/accept",
            json={
                "audit_id": "ia_ve_001",
                "with_edits": "hana's tweaked line",
            },
        )
    assert r.status_code == 200, r.text
    assert "hana's tweaked line" in voice_path.read_text()

    from brain.soul.store import SoulStore

    store = SoulStore(str(persona_dir / "crystallizations.db"))
    try:
        ev = store.list_voice_evolution()[0]
    finally:
        store.close()
    assert ev.user_modified is True
    assert ev.new_text == "hana's tweaked line"


def test_post_voice_edit_reject_records_dismissed_no_voice_write(
    persona_dir: Path,
) -> None:
    voice_path = persona_dir / "voice.md"
    voice_path.write_text("line A\nold line\nline C\n")
    _seed_voice_edit_audit(
        persona_dir,
        audit_id="ia_ve_001",
        old_text="old line",
        new_text="new line",
    )
    with _make_client(persona_dir) as c:
        r = c.post(
            "/initiate/voice-edit/reject",
            json={"audit_id": "ia_ve_001"},
        )
    assert r.status_code == 200, r.text
    assert "old line" in voice_path.read_text()  # unchanged

    from brain.soul.store import SoulStore

    store = SoulStore(str(persona_dir / "crystallizations.db"))
    try:
        evolutions = store.list_voice_evolution()
    finally:
        store.close()
    assert evolutions == []


def test_sessions_snapshot_preserves_buffer(persona_dir: Path, monkeypatch):
    _patch_fake_provider(monkeypatch, reply="snapshot memory")
    with _make_client(persona_dir) as c:
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        c.post("/chat", json={"session_id": sid, "message": "remember this"})

        buffer_path = persona_dir / "active_conversations" / f"{sid}.jsonl"
        assert buffer_path.exists()

        r = c.post("/sessions/snapshot", json={"session_id": sid})

        assert r.status_code == 200
        body = r.json()
        assert body["session_id"] == sid
        assert body["closed"] is False
        assert buffer_path.exists(), "snapshot must preserve replay buffer"


@pytest.mark.slow(reason='1.1 s of CPU in its call phase on ubuntu in CI (wall 1.4 s); #540, J12')
def test_health_reports_brain_version(persona_dir: Path):
    """The version handshake (spec 2026-06-12) — frontend compares this
    against the app version to detect a stale pre-update bridge."""
    import brain

    with _make_client(persona_dir) as c:
        r = c.get("/health")
    assert r.status_code == 200
    assert r.json()["version"] == brain.__version__


def test_health_reports_the_build(persona_dir: Path):
    """#594: beside `version`, which the app's handshake parses and which stays as it is."""
    from brain import build_identity

    with _make_client(persona_dir) as c:
        assert c.get("/health").json()["build"] == str(build_identity.current())


def test_health_reports_no_overlay_for_the_release_brain(persona_dir: Path):
    """#286: the version handshake reads this — null means the release brain."""
    with _make_client(persona_dir) as c:
        r = c.get("/health")
    assert r.status_code == 200
    assert r.json()["overlay"] is None


def test_health_reports_the_running_overlay(persona_dir: Path, monkeypatch):
    import brain.bridge.server as server

    monkeypatch.setattr(server, "loaded_overlay", lambda: {
        "dir": "abc123def456-0123abcd", "commit": "a" * 40, "brain_version": "0.0.43",
        "bundle_match": True})
    with _make_client(persona_dir) as c:
        r = c.get("/health")
    assert r.json()["overlay"] == {"commit": "a" * 40, "brain_version": "0.0.43", "bundle_match": True}


def test_health_reports_whether_the_overlay_escape_is_set(persona_dir: Path, monkeypatch):
    """#335: with KINDLED_NO_OVERLAY set the bridge ignores any overlay on purpose, so the
    app must not keep restarting it to 'finish' an update at every launch."""
    monkeypatch.delenv("KINDLED_NO_OVERLAY", raising=False)
    with _make_client(persona_dir) as c:
        assert c.get("/health").json()["overlay_disabled"] is False
    monkeypatch.setenv("KINDLED_NO_OVERLAY", "1")
    with _make_client(persona_dir) as c:
        assert c.get("/health").json()["overlay_disabled"] is True


def test_health_survives_a_failing_overlay_probe(persona_dir: Path, monkeypatch):
    """/health is the restart poll: an overlay probe error must never 500 it."""
    import brain.bridge.server as server

    def boom():
        raise RuntimeError("probe exploded")

    monkeypatch.setattr(server, "loaded_overlay", boom)
    with _make_client(persona_dir) as c:
        r = c.get("/health")
    assert r.status_code == 200
    assert r.json()["overlay"] is None
