"""Floor bootstraps, off the reply path (name-recall fix S85 revised, S91, S92;
spec §2).

The COSINE floor and the RERANK floor both have a derived bootstrap value that
serves until the daily tick persists a calibrated row. Neither is ever
computed while a reply is being built: `MemoryStore.get_cosine_floor` /
`get_reranker_floor` only PEEK the process caches. Instead:

* COSINE (S91): once per process, at process start, `compute_missing_floors`
  computes it if it is missing (no calibrated row, not yet cached). In the bridge it
  first builds the embedding model when that is not built, whether or not a floor row
  is saved (#833: the download runs on this one background thread, `ensure_embedder_built`;
  every other bridge caller gets "not ready" at once and uses its keyword fallback). Two entry
  points call it: the bridge's startup background thread
  (`brain.bridge.server` lifespan) and `nell chat --no-bridge` session start
  (`brain.cli`), so the no-rerank path "works from the first message" except
  for the moments before this finishes;
* RERANK (S91): computed on FIRST NEED, in the background. A turn that would
  rerank but finds no rerank floor takes the cosine path for that turn and
  calls `request_rerank_bootstrap`, which flags the need and starts the
  bootstrap on a daemon thread (never on the reply path). Nothing loads the
  reranker at boot for a session that never reranks;
* RETRY (S92): a failed bootstrap (either floor) is retried in the background,
  off the reply path, on each incoming chat message until it succeeds
  (`on_incoming_message`, called by `respond()`), and also by the central
  cadence jobs `cosine_floor_bootstrap` / `rerank_floor_bootstrap` at the next
  lull (due again only after chat activity since the failure), and, for the
  embedding model, by a caller that finds it not built (`request_embedding_build`,
  same rule: due again only after chat activity). The cosine retry (message, lull,
  caller) always starts the background thread; it never builds on the supervisor
  thread. No time constants;
* RAM FIGURE (S201, S210): `nell chat --no-bridge` has no lull cadence, so a turn that would rerank
  with no RAM figure flags the need (`request_ram_figure` records it) and the REPL, once that reply
  is finished, calls `start_requested_ram_figure`, which runs the RAM ladder (S200, S208, S220:
  single pairs at falling lengths, then batches of increasing size) on a daemon thread; never while the flagged reply is being built. The bridge relies
  on its lull job. S218: that thread's sample never spans a reply (a reply that starts while it
  runs abandons it, the running call is stopped where the provider allows (S223), the sample is
  discarded, and it runs again once that reply has ended);
* never more than ONE bootstrap in flight per floor: every start (startup
  thread, first-need request, message retry, cadence job) goes through
  `try_begin(kind)` / `end(kind)`.

`compute_missing_floors`, `request_rerank_bootstrap` and `on_incoming_message`
never raise: a failure is logged and recorded as a failed attempt. The
`run_*_floor` helpers are fail-soft too; only their tiny id lookups could raise,
and every caller sits inside a guard.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path

from brain.memory import floor_calibration

logger = logging.getLogger(__name__)

# Kinds ("cosine" / "rerank") with a bootstrap in flight in this process, from
# ANY starter: the startup thread, the first-need request, the message retry or
# the cadence job. One at a time per floor (S91/S92).
_inflight: set[str] = set()
_inflight_lock = threading.Lock()

# Test seam: True stops `start_background`, `request_rerank_bootstrap` and
# `on_incoming_message` from spawning threads (the flag/failure bookkeeping
# still happens). The test suite's autouse fixture sets it so a recall or a
# `respond()` in an unrelated test never leaks a background thread; production
# never touches it.
_background_inhibited = False

# The chat-activity marker the background starters record on a failure (the
# cadence job's retry rule compares it); set at process start by the bridge and
# the direct chat. Default: no marker.
def _no_marker() -> object:
    return None


_marker_provider: Callable[[], object] = _no_marker


def set_activity_marker_provider(provider: Callable[[], object]) -> None:
    """Register the chat-activity marker source (`cli_throttle.chat_activity_marker`)."""
    global _marker_provider
    _marker_provider = provider


# #833: the persona dir the bridge enabled the background embedding build with (None: this process builds the model on the
# caller's own thread and waits, as `nell embed backfill`, `nell chat --no-bridge` and the one-shot commands do).
_background_build_persona_dir: Path | None = None


def enable_background_embedding_build(persona_dir: Path) -> None:
    """The bridge's lifespan: from now on a caller that finds the embedding model not built gets
    `EmbeddingNotReadyError` at once (`embeddings.get_ready_embedding_provider`) and the build runs on the background
    thread. A no-op while background threads are inhibited (tests): nothing could build it."""
    global _background_build_persona_dir
    if _background_inhibited:
        return
    _background_build_persona_dir = Path(persona_dir)


def background_embedding_build_enabled() -> bool:
    """True once the bridge has enabled the background embedding build in this process."""
    return _background_build_persona_dir is not None


def _current_marker() -> object:
    try:
        return _marker_provider()
    except Exception:  # noqa: BLE001
        return None


def try_begin(kind: str) -> bool:
    """Claim the single in-flight slot of the `kind` floor; False when taken."""
    with _inflight_lock:
        if kind in _inflight:
            return False
        _inflight.add(kind)
        return True


def end(kind: str) -> None:
    """Release the `kind` floor's in-flight slot."""
    with _inflight_lock:
        _inflight.discard(kind)


def inflight(kind: str) -> bool:
    """True while a `kind` bootstrap is running in this process."""
    with _inflight_lock:
        return kind in _inflight


def startup_compute_active() -> bool:
    """True while the cosine bootstrap is in flight (a convenience alias of
    `inflight("cosine")`)."""
    return inflight("cosine")


def embedder_model_id() -> str:
    """The embedder id the cosine bootstrap and the recall lookup key on: the
    tier's model string, which is also what `FastEmbedProvider.model_id()`
    returns in production (pinned by a test)."""
    from brain.memory.embeddings import resolve_embedding_model_id

    return resolve_embedding_model_id()


def reranker_model_id() -> str:
    """The runtime reranker id the rerank bootstrap and the recall lookup key
    on (`reranker.resolve_reranker_model_id`): cheap, loads nothing."""
    from brain.memory.reranker import resolve_reranker_model_id

    return resolve_reranker_model_id()


def cosine_floor_due(store, *, activity_marker: object = None) -> bool:
    """A cosine bootstrap is worth (re)computing: not cached in this process, not already tried since the last chat
    activity, and either no calibrated row or (the bridge) the embedding model is not built yet."""
    from brain.memory import embeddings as embeddings_mod

    model_id = embedder_model_id()
    if not floor_calibration.cosine_bootstrap_due(model_id, activity_marker=activity_marker):
        return False
    # The bridge's background thread also owes the model itself when it is not built (#833), floor row or not.
    return embeddings_mod.embedding_provider_not_ready() or store.get_persisted_cosine_floor(model_id) is None


def rerank_floor_due(store, *, activity_marker: object = None) -> bool:
    """A rerank bootstrap is worth (re)computing (same rule as the cosine one)."""
    model_id = reranker_model_id()
    if not floor_calibration.rerank_bootstrap_due(model_id, activity_marker=activity_marker):
        return False
    return store.get_persisted_reranker_floor(model_id) is None


def run_cosine_floor(*, activity_marker: object = None) -> dict | None:
    """Compute the cosine bootstrap for the runtime embedder (never raises)."""
    return floor_calibration.run_cosine_bootstrap(
        embedder_model_id(), activity_marker=activity_marker
    )


def run_rerank_floor(*, activity_marker: object = None) -> dict | None:
    """Compute the rerank bootstrap for the runtime reranker (never raises).

    `reranker.build_reranker_provider()` runs first: it registers the fp16
    model and caches the provider for the runtime model id, which the bootstrap
    (`_bootstrap_reranker_provider`) then reuses. S253, S257: before it, the free memory
    must be at least the model file's size plus the first rung's bound unless the provider's model is already
    loaded (`reranker.model_load_blocked_by_memory`); below it nothing is built and a
    failed attempt is recorded, so the floor is retried at the next lull and message.

    Stopping: asked before the memory check and the build. A reranker download that is already running when the bridge's
    stop begins is a counted task and the stop waits for it (the owner's rule: a task already working is finished). One
    that has not started does not start: when the stop has begun and this process holds no reranker provider yet, this
    returns None, building nothing and recording nothing (it is not a failed attempt; the next start retries)."""
    from brain.bridge import cli_throttle

    model_id = reranker_model_id()
    try:
        from brain.memory import reranker as reranker_mod

        # The refusal at thread registration (`_register_task`) covers a thread that would START after the stop began; this
        # covers a rerank run already going (a floor thread, or the supervisor's lull job) that has not reached the download
        # yet. A provider already held means no download on this call, so the floor is computed as before (same rule as
        # `ensure_embedder_built`). A stop that begins in the few instructions after this check finds a build that has
        # started, and waits for it like any running task.
        if cli_throttle.shutdown_requested() and reranker_mod._provider_cache.get(model_id) is None:  # noqa: SLF001
            logger.info("floor_startup: the reranker model download is not started, the bridge is stopping")
            return None
        blocked = reranker_mod.model_load_blocked_by_memory()
    except Exception:  # noqa: BLE001 - the check never raises by contract; if it did, nothing loads
        logger.exception("floor_startup: the free-memory check before the model load failed for %s", model_id)
        blocked = True
    if blocked:
        # S253, S257: less free memory than the model file plus the first rung (or its size is unknown): nothing is built or
        # loaded; a failed attempt is recorded, so the next lull and the next message retry it.
        floor_calibration._record_attempt(  # noqa: SLF001
            "rerank", model_id, False, activity_marker
        )
        return None
    try:
        reranker_mod.build_reranker_provider()
    except Exception:  # noqa: BLE001 — recorded as a failed attempt below
        logger.exception("floor_startup: reranker provider build failed for %s", model_id)
        floor_calibration._record_attempt(  # noqa: SLF001
            "rerank", model_id, False, activity_marker
        )
        return None
    return floor_calibration.run_rerank_bootstrap(model_id, activity_marker=activity_marker)


def ensure_embedder_built(marker: object) -> bool:
    """Build the embedding model on this (background) thread when the bridge left it to the background thread and it is
    not built (#833): the download waits here, never on a reply or supervisor thread. A failure is recorded in the
    existing note under the "cosine" key with `marker`, exactly like a failed floor (the retry rules are
    unchanged) and returns False, so the caller stops and never starts a second download; success clears that
    note and returns True. A no-op returning True in every process that builds the model on the caller's own
    thread (they wait, as before).

    Stopping: a download that is already running when the bridge's stop begins is a counted task and the stop waits for
    it (the owner's rule: a task already working is finished). One that has not started yet does not start: when the stop
    has begun this returns False before the download, recording nothing (it is not a failed attempt; the next start
    builds the model). Never raises."""
    from brain.bridge import cli_throttle
    from brain.memory import embeddings as embeddings_mod

    try:
        if not embeddings_mod.embedding_provider_not_ready():
            return True
        model_id = embedder_model_id()
    except Exception:  # noqa: BLE001
        logger.exception("floor_startup: could not tell whether the embedding model is built")
        return True
    # The refusal at thread registration (`_register_task`) covers a thread that would START after the stop began; this
    # covers one that was already running (counted) and has not reached the download yet. A stop that begins in the few
    # instructions after this check still finds this thread's counted task, so the stop waits for it and its download.
    if cli_throttle.shutdown_requested():
        logger.info("floor_startup: the embedding model download is not started, the bridge is stopping")
        return False
    try:
        embeddings_mod.build_embedding_provider()
    except Exception:  # noqa: BLE001 - recorded as a failed attempt below
        logger.exception("floor_startup: building the embedding model failed (%s)", model_id)
        floor_calibration._record_attempt("cosine", model_id, False, marker)  # noqa: SLF001
        return False
    floor_calibration.forget_failure("cosine", model_id)
    return True


def _record_failure(kind: str, marker: object) -> None:
    """Record a failed `kind` attempt that never reached the bootstrap function
    (store would not open, a due check or an id lookup raised), so the message
    retry (S92) still picks the floor up. Never raises."""
    try:
        model_id = embedder_model_id() if kind == "cosine" else reranker_model_id()
        floor_calibration._record_attempt(kind, model_id, False, marker)  # noqa: SLF001
    except Exception:  # noqa: BLE001
        logger.debug("floor_startup: could not record a %s failure", kind, exc_info=True)


def run_guarded(kind: str, run, *, activity_marker: object = None) -> bool:
    """Run `run(activity_marker=...)` under the `kind` in-flight slot; False
    (nothing run) when another bootstrap of that floor is already in flight."""
    if not try_begin(kind):
        return False
    try:
        run(activity_marker=activity_marker)
    finally:
        end(kind)
    return True


def compute_missing_floors(
    persona_dir: Path,
    *,
    activity_marker: Callable[[], object] = lambda: None,
    _registered: bool = False,
) -> None:
    """The process-start computation (S91): the COSINE bootstrap, if it is
    missing. Opens its own short-lived store to read the calibrated row and
    closes it before any model loads. In the bridge it first builds the embedding model when that is not built
    (`ensure_embedder_built`). Never raises. `_registered` = the caller already holds the cosine in-flight slot
    (`start_background`)."""
    if not _registered and not try_begin("cosine"):
        return
    try:
        if not ensure_embedder_built(activity_marker()):
            return
        try:
            from brain.memory.store import MemoryStore

            store = MemoryStore(Path(persona_dir) / "memories.db", integrity_check=False)
        except Exception:  # noqa: BLE001  # json-io: ok -- #838 6.4, the shared open reports a refusal
            logger.exception("floor_startup: could not open the store; floor not computed")
            _record_failure("cosine", activity_marker())
            return
        try:
            cosine_needed = cosine_floor_due(store, activity_marker=activity_marker())
        except Exception:  # noqa: BLE001
            logger.exception("floor_startup: due check failed; floor not computed")
            _record_failure("cosine", activity_marker())
            return
        finally:
            store.close()
        if cosine_needed:
            try:
                run_cosine_floor(activity_marker=activity_marker())
            except Exception:  # noqa: BLE001
                logger.exception("floor_startup: the cosine bootstrap raised")
                _record_failure("cosine", activity_marker())
    finally:
        end("cosine")


def start_background(
    persona_dir: Path,
    *,
    activity_marker: Callable[[], object] = lambda: None,
    name: str = "floor-bootstrap",
) -> threading.Thread | None:
    """Run `compute_missing_floors` on a daemon thread and return it (started),
    or `None` when inhibited (tests) or when a cosine bootstrap is already in
    flight. The thread is a counted bridge task (`_register_task`): a stop waits for it
    while it runs, download included (the hard-exit offer is the way out), and a stop
    that has begun starts none. Daemon only so a hard exit or a crash never leaves it
    behind at a normal exit; whatever it did not finish it computes again next start. Registers the
    process's activity-marker source for the background starters, also when inhibited."""
    set_activity_marker_provider(activity_marker)
    if _background_inhibited:
        return None
    # Claim the slot BEFORE the thread exists, so the cadence job can never win
    # a race against the startup computation (`compute_missing_floors` ends it).
    if not try_begin("cosine"):
        return None
    handle = _register_task("floor bootstrap (cosine)")
    if handle is None:
        end("cosine")
        return None

    def _run() -> None:
        try:
            compute_missing_floors(persona_dir, activity_marker=activity_marker, _registered=True)
        finally:
            _unregister_task(handle)

    thread = threading.Thread(target=_run, name=name, daemon=True)
    try:
        thread.start()
    except Exception:
        _unregister_task(handle)
        end("cosine")
        raise
    return thread


def _register_task(label: str) -> int | None:
    """#456 (C9): a floor computation is a counted bridge task while it runs (the stop waits for it, the model download
    inside it too), and none starts once the bridge is stopping (None = do not start). A thread already running when the
    stop begins is not asked again: `ensure_embedder_built` and `run_rerank_floor` hold back their downloads."""
    from brain.bridge import cli_throttle, shutdown_progress

    try:
        return shutdown_progress.registry.register(label, spawner=True)
    except cli_throttle.ShutdownDeferred:
        logger.info("floor_startup: %s not started, the bridge is stopping", label)
        return None


def _unregister_task(handle: int) -> None:
    from brain.bridge import shutdown_progress

    shutdown_progress.registry.unregister(handle)


def _spawn(kind: str, body: Callable[[], object], *, name: str) -> threading.Thread | None:
    """Start `body` on a daemon thread under the `kind` in-flight slot; `None`
    when inhibited (tests) or another `kind` bootstrap is already in flight."""
    if _background_inhibited or not try_begin(kind):
        return None
    handle = _register_task(f"floor {kind}")
    if handle is None:
        end(kind)
        return None

    def _run() -> None:
        try:
            body()
        except Exception:  # noqa: BLE001 — a background bootstrap never raises into the void
            logger.exception("floor_startup: background %s bootstrap raised", kind)
        finally:
            end(kind)
            _unregister_task(handle)

    thread = threading.Thread(target=_run, name=name, daemon=True)
    try:
        thread.start()
    except Exception:
        _unregister_task(handle)
        end(kind)
        raise
    return thread


def request_rerank_bootstrap() -> threading.Thread | None:
    """First-need request (S91): a turn that would rerank found no rerank floor.
    Flags the need and starts the rerank bootstrap in the background, one at a
    time, and returns immediately (never on the reply path). Returns the thread
    started, or `None` (already in flight, or inhibited). Never raises."""
    try:
        model_id = reranker_model_id()
        floor_calibration.note_bootstrap_needed("rerank", model_id)
        if floor_calibration.bootstrap_failed("rerank", model_id):
            # A bootstrap already failed: retries belong to the next incoming
            # MESSAGE (`on_incoming_message`, S92) and the cadence job, not to
            # every reranked turn or paragraph.
            return None
        return _spawn(
            "rerank",
            lambda: run_rerank_floor(activity_marker=_current_marker()),
            name="floor-bootstrap-rerank",
        )
    except Exception:  # noqa: BLE001
        logger.exception("floor_startup: could not request the rerank bootstrap")
        return None


# S201: `nell chat --no-bridge` has no lull cadence, so it runs the RAM ladder itself on first
# need. The direct chat registers its persona dir here; the bridge never does (its lull job,
# `rerank_ram_figure`, measures the figure). None = no background measurement in this process.
_ram_figure_persona_dir: Path | None = None
# S210: the flagged reply only RECORDS the need here; the measurement starts after that reply has
# finished (`start_requested_ram_figure`), never while it is being built.
_ram_figure_requested = False
_ram_figure_request_lock = threading.Lock()


def enable_background_ram_figure(persona_dir: Path | None) -> None:
    """Register (or, with `None`, clear) the persona dir whose store the background RAM-figure
    measurement (`start_requested_ram_figure`) opens, and forget any recorded need. Called by
    `nell chat --no-bridge` at session start."""
    global _ram_figure_persona_dir, _ram_figure_requested
    with _ram_figure_request_lock:
        _ram_figure_persona_dir = None if persona_dir is None else Path(persona_dir)
        _ram_figure_requested = False


def _ram_figure_body(persona_dir: Path) -> None:
    """The background measurement: the lull job's own functions (`ram_figure_due`, once per chat
    activity marker, then `run_ram_figure`: the RAM ladder, S200/S220), on this thread, with
    a store of its own that it closes. Provider exceptions are logged by `_spawn`.

    S218: this thread never STARTS a measurement while a reply is in flight, and its sample never
    spans a reply (S223: the call already running when a reply starts is stopped where the
    provider allows, otherwise it finishes; either way its sample is discarded).
    It first waits until none is
    (`cli_throttle.wait_for_no_reply_in_flight`, a condition wait: no polling, no time constant),
    takes a `reply_watch` snapshot, and runs. If a reply starts while the run is in progress the
    run is abandoned (`RamMeasurementAbandoned`; its sample is discarded, nothing is recorded) and
    the loop waits for that reply to end and runs again. Every repeat follows a reply start and the
    next wait blocks until that reply ends, so the loop cannot spin; the "ram-figure" in-flight
    slot is held for the whole loop (one thread). A run that is not abandoned (a figure, a
    refusal, no growth, or no longer due) ends the loop."""
    import contextlib

    from brain.bridge import cli_throttle
    from brain.memory import reranker as reranker_mod
    from brain.memory.store import MemoryStore

    @contextlib.contextmanager
    def _store():
        store = MemoryStore(Path(persona_dir) / "memories.db", integrity_check=False)
        try:
            yield store
        finally:
            store.close()

    while True:
        cli_throttle.wait_for_no_reply_in_flight()
        watch = cli_throttle.reply_watch()
        marker = _current_marker()
        if not reranker_mod.ram_figure_due(marker, _store):
            return
        try:
            with _store() as store:
                reranker_mod.run_ram_figure(marker, store, watch=watch)
        except reranker_mod.RamMeasurementAbandoned:
            continue
        return


def request_ram_figure() -> bool:
    """First-need request (S201, S210): a turn that would rerank found no usable memory model. When the
    direct chat has registered its persona dir, record the need and return True; start NOTHING
    (S210: the measurement must not run while the reply that flagged it is being built; the REPL
    calls `start_requested_ram_figure` once that reply is finished). Returns False when no persona
    dir is registered (the bridge, the one-shot form). Never raises."""
    global _ram_figure_requested
    with _ram_figure_request_lock:
        if _ram_figure_persona_dir is None:
            return False
        _ram_figure_requested = True
        return True


def start_requested_ram_figure() -> threading.Thread | None:
    """S210: called by the direct chat's REPL right after a reply has been returned. When a turn
    recorded the need (`request_ram_figure`), consume it and start the RAM ladder (S200, S220)
    on a daemon thread, one at a time (S91 pattern), returning immediately. Returns the thread
    started, or `None` (nothing recorded, not registered, already in flight, or inhibited). Never
    raises."""
    global _ram_figure_requested
    with _ram_figure_request_lock:
        persona_dir = _ram_figure_persona_dir
        if persona_dir is None or not _ram_figure_requested:
            return None
        _ram_figure_requested = False
    try:
        return _spawn("ram-figure", lambda: _ram_figure_body(persona_dir), name="ram-figure-measure")
    except Exception:  # noqa: BLE001
        logger.exception("floor_startup: could not start the RAM-figure measurement")
        return None


def _retry_body(kind: str, persona_dir: Path) -> None:
    """The retry body (message, lull or a caller that found the model not built): in the bridge, first build the
    embedding model when it is not built (a failure ends the body); then skip when a calibrated row exists (the floor
    then exists and the failed record is moot), else run the bootstrap."""
    from brain.memory.store import MemoryStore

    if kind == "cosine" and not ensure_embedder_built(_current_marker()):
        return

    store = MemoryStore(Path(persona_dir) / "memories.db", integrity_check=False)
    try:
        if kind == "cosine":
            calibrated = store.get_persisted_cosine_floor(embedder_model_id()) is not None
        else:
            calibrated = store.get_persisted_reranker_floor(reranker_model_id()) is not None
    finally:
        store.close()
    if calibrated:
        # The floor exists (a calibrated row): the failed record is moot, so
        # later messages stop spawning this retry.
        floor_calibration.forget_failure(
            kind, embedder_model_id() if kind == "cosine" else reranker_model_id()
        )
        return
    run = run_cosine_floor if kind == "cosine" else run_rerank_floor
    run(activity_marker=_current_marker())


def on_incoming_message(persona_dir: Path) -> list[threading.Thread]:
    """S92: called for each incoming chat message (`respond()`). For each floor
    whose last bootstrap FAILED (the cosine one also when only the embedding
    model's build failed, #833), retry it in the
    background, off the reply path, unless one is already in flight for that
    floor. No time constants: the message itself is the trigger, and it repeats
    on every message until a bootstrap succeeds. Returns the threads started.
    Never raises, never blocks."""
    started: list[threading.Thread] = []
    try:
        for kind, model_id in (("cosine", embedder_model_id()), ("rerank", reranker_model_id())):
            if not floor_calibration.bootstrap_failed(kind, model_id):
                continue
            thread = _start_retry(kind, persona_dir)
            if thread is not None:
                started.append(thread)
    except Exception:  # noqa: BLE001
        logger.exception("floor_startup: on-message bootstrap retry failed")
    return started


def _start_retry(kind: str, persona_dir: Path) -> threading.Thread | None:
    """The one starter of a `kind` retry (#833): `_retry_body` on a daemon thread under the `kind` in-flight claim; `None`
    when inhibited or one is already in flight. Used by the message retry, the lull job and a caller that found the
    embedding model not built."""
    return _spawn(
        kind,
        lambda: _retry_body(kind, persona_dir),
        name=f"floor-bootstrap-{kind}-retry",
    )


def start_cosine_retry(persona_dir: Path) -> threading.Thread | None:
    """The lull job's cosine retry (`cosine_floor_bootstrap`): starts the background thread and returns at once, so the
    supervisor thread never waits for a model download. `None` when one is already in flight or inhibited."""
    return _start_retry("cosine", persona_dir)


def request_embedding_build() -> threading.Thread | None:
    """A bridge caller found the embedding model not built (`embeddings.get_ready_embedding_provider`): start the
    background build, one at a time, under the same rule as every other cosine retry (due once chat activity has changed
    the marker since a failed attempt; `floor_calibration.cosine_bootstrap_due`). Returns the thread started, or `None`.
    Never raises, never waits: it runs on a reply or supervisor thread."""
    persona_dir = _background_build_persona_dir
    if persona_dir is None:
        return None
    try:
        if not floor_calibration.cosine_bootstrap_due(embedder_model_id(), activity_marker=_current_marker()):
            return None
        return _start_retry("cosine", persona_dir)
    except Exception:  # noqa: BLE001
        logger.exception("floor_startup: could not request the embedding model build")
        return None


def embedding_download_notice() -> dict | None:
    """What the app tells the user about the embedding model (#833): `{"state": "downloading" | "failed", "size_gb":
    float | None}`, or None. Read-only: nothing is stored.

    "downloading" = the cosine claim is held, the model is not built and its files are not on this computer;
    "failed" = no claim is held, the model is not built, the cosine failure note exists and the files are not on this
    computer. Cheap checks first. `reranker._model_file_cached` (extended to the embedding model and every file) decides
    "on this computer"; when it cannot decide (None) nothing is shown. The size is the registry's own `size_in_GB`."""
    from brain.memory import embeddings as embeddings_mod
    from brain.memory import reranker as reranker_mod
    from brain.paths import get_cache_dir

    if not embeddings_mod.embedding_provider_not_ready():
        return None
    model_id = embedder_model_id()
    if inflight("cosine"):
        state = "downloading"
    elif floor_calibration.bootstrap_failed("cosine", model_id):
        state = "failed"
    else:
        return None
    # Two accepted edges of this check (#833), both left as they are:
    # 1. It reads only fastembed's hub-layout paths. A model fastembed fetched through its tarball fallback is not seen,
    #    so the notice says "downloading" while a later build runs (the files are there, the check does not see them).
    # 2. "On this computer" (or undecidable) gives no notice at all, so a build that failed with the files already on
    #    disk shows nothing: the failure was not the download.
    if reranker_mod._model_file_cached(model_id, get_cache_dir()) is not False:  # noqa: SLF001
        return None
    size_gb: float | None = None
    try:
        entry = reranker_mod._registry_entry(model_id)  # noqa: SLF001
        size_gb = reranker_mod._positive_finite((entry or {}).get("size_in_GB"))  # noqa: SLF001
    except Exception:  # noqa: BLE001 - the size is optional
        logger.debug("floor_startup: could not read the embedding model's size", exc_info=True)
    return {"state": state, "size_gb": size_gb}
