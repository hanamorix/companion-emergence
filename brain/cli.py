"""Entry point CLI for companion-emergence.

Invoked as `nell <subcommand> [options]`. All Week-1 framework stubs have
since shipped — see the resolved-stubs note below `_build_args_from_config`.
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from brain import (
    __version__,
    dev_constants,
    folder_updates,  # noqa: F401 - imported early, see APP_NUMBER there
    prompt_strings,
)
from brain.bridge import state_file, stop_watch
from brain.bridge.provider import get_provider
from brain.emotion import engine as emotion_engine
from brain.emotion import engine_files, vocabulary_access, vocabulary_file
from brain.emotion.engine_utils import feelings_of
from brain.emotion.persona_loader import load_persona_vocabulary
from brain.emotion.vocabulary import VOCABULARY_FILENAME
from brain.engines._interests import InterestSet
from brain.engines.dream import DreamEngine
from brain.engines.heartbeat import HeartbeatConfig, HeartbeatEngine
from brain.engines.reflex import ReflexEngine
from brain.engines.research import ResearchEngine
from brain.health import damage_note
from brain.health.alarm import compute_pending_alarms
from brain.health.anomaly import BrainIntegrityError
from brain.health.json_io import (
    DATABASE_STATES,
    DamagedRead,
    DryRunReads,
    JsonFileError,
    Recovery,
    dry_kwargs,
    iter_jsonl,
    quiet_reads,
    read_jsonl,
)
from brain.health.report import report_row
from brain.health.walker import walk_persona
from brain.memory.hebbian import HebbianMatrix
from brain.memory.judge_lora import champion_dir
from brain.memory.store import Memory, MemoryStore
from brain.migrator.cli import build_parser as _build_migrate_parser
from brain.paths import (
    _PERSONA_NAME_RE,
    get_home,
    get_log_dir,
    get_persona_dir,
    home_override,
    kindled_name,
    list_persona_names,
)
from brain.persona_config import PersonaConfig
from brain.search.factory import get_searcher
from brain.setup import (
    VOICE_TEMPLATES,
    current_voice_template_name,
    install_voice_template,
    validate_persona_name,
    write_persona_config,
)
from brain.utils.damaged_files import queue_file_of
from brain.utils.time import iso_utc

# Text externalized to prompt_strings.toml [cli] (issue #129 stage 2b).
_DREAM_SYSTEM_PROMPT_SEGMENTS = prompt_strings.register_segments("cli.dream_system_prompt_segments")
_HEARTBEAT_SYSTEM_PROMPT_SEGMENTS = prompt_strings.register_segments("cli.heartbeat_system_prompt_segments")
_REFLEX_SYSTEM_PROMPT_SEGMENTS = prompt_strings.register_segments("cli.reflex_system_prompt_segments")
_RESEARCH_SYSTEM_PROMPT_SEGMENTS = prompt_strings.register_segments("cli.research_system_prompt_segments")


def _resolve_routing(
    persona_dir: Path, args: argparse.Namespace, dry_reads: DryRunReads | None = None
) -> tuple[str, str]:
    """Resolve provider + searcher: CLI flag overrides persona file overrides default.

    The brain owns provider/searcher; CLI flags are developer overrides only,
    never written back. Per principle audit 2026-04-25 (PR-B). ``dry_reads``: a ``--dry-run`` command's collector.
    """
    config = PersonaConfig.load(persona_dir / "persona_config.json", persona_dir=persona_dir, **dry_kwargs(dry_reads))
    provider = getattr(args, "provider", None) or config.provider
    searcher = getattr(args, "searcher", None) or config.searcher
    return provider, searcher


def _damaged_label(found: DamagedRead, persona_dir: Path) -> str:
    """The file as the report names it: relative to the persona folder when it is inside, else its full path."""
    try:
        return str(found.path.relative_to(persona_dir))
    except ValueError:
        return str(found.path)


def offer_dry_run_repairs(reads: DryRunReads, persona_dir: Path, *, ask: bool) -> None:
    """The end of a ``--dry-run`` command (#838 S99): name each file its reads found damaged (which copy was read, and that it was
    not repaired) and each thing the dry run skipped, on stderr; then ask once whether to repair what a repair can fix. ``ask`` is
    False for a command with JSON output or without a terminal: no question is printed, so its last line of output stays its own.

    Yes: each is repaired by the repairing read of its own reader (restored from the newest valid backup or reset, the damaged copy
    kept aside under ``damaged_files/``). No, end of input, or no question: nothing is written. A file that could not be read
    (an I/O fault) is named and is not repaired by a yes.
    """
    for note in reads.notes:
        print(note, file=sys.stderr)
    damaged = reads.damaged
    if not damaged:
        return
    for found in damaged:
        label = _damaged_label(found, persona_dir)
        if found.state == "lost_changes":
            print(f"{label}: damaged, some saved changes are missing. Not repaired.", file=sys.stderr)
        elif found.state == "damaged_database":
            print(f"{label}: damaged, not repaired.", file=sys.stderr)
        elif found.state == "unreadable":
            print(f"{label}: could not be read. Not repaired.", file=sys.stderr)
        elif found.copy is None:
            print(
                f"{label}: damaged and no backup of it can be used, so the standard content was used. Not repaired.",
                file=sys.stderr,
            )
        elif found.copy == "merged":
            print(
                f"{label}: damaged, so its good entries were read together with those in the backups. Not repaired.",
                file=sys.stderr,
            )
        else:
            print(f"{label}: damaged, so the copy {found.copy} was read. Not repaired.", file=sys.stderr)
    if not ask or not any(found.repair is not None for found in damaged):
        return
    try:
        stops = {Path(name).name for name in damage_note.STOPPING_DATABASES}
        stop = any(found.state in DATABASE_STATES and found.path.name in stops for found in damaged)
        warning = " If you say yes, the app stops while a database is repaired, then starts again by itself." if stop else ""
        paired = any(found.state in DATABASE_STATES and found.path.name in damage_note.PAIR_DATABASES for found in damaged)
        if paired:
            warning += " The memories (memories.db) and the links between them (hebbian.db) are always replaced together."
        answer = _prompt_yes_no(
            "Repair the damaged files now? Anything that cannot be recovered will be gone for good. Damaged files from "
            f"{kindled_name(persona_dir)}'s folder are kept in {persona_dir / dev_constants.DAMAGED_FILES_DIRNAME} for "
            f"{dev_constants.DAMAGED_FILES_MAX_AGE_DAYS} days and then deleted.{warning}"
        )
    except (OSError, ValueError, RuntimeError):  # no terminal to read from (stdin captured, closed or gone): the same as end of input, no
        answer = False
    if not answer:
        return
    for found, result in reads.repair():
        label = _damaged_label(found, persona_dir)
        if isinstance(result, OSError):
            print(f"{label}: could not be repaired ({result}).", file=sys.stderr)
        elif found.state == "lost_changes" or result is False:  # False: a damaged database whose open was refused
            print(f"{label}: repair started.", file=sys.stderr)
        else:
            print(f"{label}: repaired.", file=sys.stderr)


def _offers_repair(handler: Callable[[argparse.Namespace], int]) -> Callable[[argparse.Namespace], int]:
    """Make a handler a ``--dry-run`` command that reports and offers (#838 S99): with ``args.dry_run`` it gets a collector
    (``args.dry_reads``) that every read it makes is given, and when it ends the command names what its reads found damaged or
    could not read and offers to repair the damaged. It ends with a return (a refusal included) or with a stop: an error or an
    exit, which goes on after the report."""

    @functools.wraps(handler)
    def wrapper(args: argparse.Namespace) -> int:
        if not getattr(args, "dry_run", False):
            return handler(args)
        persona_dir = get_persona_dir(args.persona)
        args.dry_reads = DryRunReads(persona_dir)

        def report_and_offer() -> None:
            ask = not getattr(args, "json_out", False) and stop_watch._interactive()  # noqa: SLF001 - the shared terminal check
            offer_dry_run_repairs(args.dry_reads, persona_dir, ask=ask)

        try:
            with quiet_reads(args.dry_reads):  # a dry run writes nothing: an unreadable file goes to its report instead
                try:
                    code = handler(args)
                except BrainIntegrityError as exc:
                    # A damaged database (#838 spec 3.6) or one that lost changes (8.6) refuses its open; the dry run still reports
                    # it and offers the repair.
                    if not any(found.state in DATABASE_STATES for found in args.dry_reads.damaged):
                        raise
                    print(str(exc), file=sys.stderr)
                    code = 1
                except damage_note.NoteUnseenError as exc:  # it cannot be told whether there is a note (8.5): said, nothing offered for it
                    print(str(exc), file=sys.stderr)
                    code = 1
        except (Exception, SystemExit):
            report_and_offer()
            raise
        report_and_offer()
        return code

    return wrapper


def _resolve_persona_or_exit(arg: str | None) -> str:
    """Resolve the persona name for a CLI command.

    - If ``arg`` is given, validate the name grammar and return it. Downstream
      code (e.g., ``nell init``) decides whether the persona dir must exist.
    - If ``arg`` is None and exactly one persona is installed, return its name
      silently. This is the common single-persona case.
    - If ``arg`` is None and zero or 2+ personas exist, print a helpful
      message to stderr and ``sys.exit`` non-zero. Callers receive a clean
      exit-with-error path, not an exception to unwind.

    The grammar is shared with ``validate_persona_name``; we re-validate
    here so that the explicit-arg path can't smuggle in invalid names.
    """
    if arg is not None:
        # Grammar check — match list_persona_names()'s filter.
        if not _PERSONA_NAME_RE.fullmatch(arg):
            print(
                f"error: persona name {arg!r} is invalid. "
                f"Allowed characters: A-Z, a-z, 0-9, _ and -. Length 1-40.",
                file=sys.stderr,
            )
            sys.exit(2)
        return arg

    names = list_persona_names()
    if len(names) == 1:
        return names[0]

    if len(names) == 0:
        print(
            "error: no personas found under <KINDLED_HOME>/personas/. "
            "Run `nell init <name>` to create one.",
            file=sys.stderr,
        )
        sys.exit(2)

    # Multiple personas — list them.
    print(
        "error: multiple personas installed. Pass --persona <name> to pick one.",
        file=sys.stderr,
    )
    print("Installed personas:", file=sys.stderr)
    for n in names:
        print(f"  {n}", file=sys.stderr)
    sys.exit(2)


# All Week-1 framework stubs have been resolved:
# - `nell supervisor` shipped 2026-05-04
# - `nell rest` removed 2026-05-04 (rest is body-state physiology, not a command)
# - `nell works` shipped 2026-05-04


def _usage_handler(args: argparse.Namespace) -> int:
    """`nell usage`: background model calls per day for today and the 13 days before, from the counter (#799).

    Reads ``<KINDLED_HOME>/usage/background_calls.json`` (never writes it). Each day shows its home-wide total and a row
    per (persona, label, model). ``--hours`` adds today's 24 hourly totals.
    """
    from datetime import timedelta

    from brain.bridge import call_counter

    days = call_counter.read_counts().get("days", {})
    today = call_counter._now().date()
    print("background model calls (today and the 13 days before)")
    for back in range(14):
        day = (today - timedelta(days=back)).isoformat()
        entry = days.get(day, {})
        print(f"{day}  total {sum(entry.get('hours', []))}")
        for persona, labels in sorted(entry.get("counts", {}).items()):
            for label, models in sorted(labels.items()):
                for model, n in sorted(models.items()):
                    print(f"  {persona}  {label}  {model}  {n}")
    if getattr(args, "hours", False):
        hours = days.get(today.isoformat(), {}).get("hours", [0] * 24)
        print(f"today's hours ({today.isoformat()})")
        for hour, n in enumerate(hours):
            print(f"  {hour:02d}:00  {n}")
    return 0


def _status_handler(args: argparse.Namespace) -> int:
    """Print local persona/bridge status without making provider calls or writes."""
    persona_dir = get_persona_dir(args.persona)
    persona_exists = persona_dir.exists()

    from brain import build_identity

    print(f"companion-emergence {__version__}")
    print(f"build: {build_identity.current()}")
    print(f"home: {get_home()}")
    print(f"persona: {args.persona}")
    print(f"persona_dir: {persona_dir}")
    print(f"persona_exists: {'yes' if persona_exists else 'no'}")

    state = state_file.read(persona_dir)
    if not persona_exists:
        _print_bridge_status(state, persona_dir)
        return 1

    config = PersonaConfig.load(persona_dir / "persona_config.json", persona_dir=persona_dir)
    print(f"provider: {config.provider}")
    print(f"searcher: {config.searcher}")
    print(f"mcp_audit_log_level: {config.mcp_audit_log_level}")

    memory_path = persona_dir / "memories.db"
    if memory_path.exists():
        store = MemoryStore(memory_path, integrity_check=False)
        try:
            print(f"memories_active: {store.count(active_only=True)}")
        finally:
            store.close()
    else:
        print("memories_active: missing")

    _print_bridge_status(state, persona_dir)
    for at, build in build_identity.recent_starts(persona_dir, 3):
        print(f"bridge_start: {at} {build}")
    return 0


def _supervisor_status_handler(args: argparse.Namespace) -> int:
    """`nell supervisor status`; with --json, one machine-readable object for the desktop app (#456)."""
    from brain.bridge import daemon

    if getattr(args, "json", False):
        print(json.dumps(daemon.status_dict(get_persona_dir(args.persona))))  # json-io: ok -- CLI output, not a file
        return 0
    return daemon.cmd_status(args)


def _supervisor_repair_handler(args: argparse.Namespace) -> int:
    """`nell supervisor repair`: the repair process of a damaged database (#838 spec 8.5, 8.7). Internal: the stop spawns it.

    It marks the note as running (the finder waits for that) and then runs the repair (``brain.bridge.db_repair``), which
    ends every other command and the bridge before it touches a database.
    """
    from brain.bridge import daemon, db_repair
    from brain.health import damage_note

    persona_dir = get_persona_dir(args.persona)
    with daemon._runtime_log(persona_dir):  # noqa: SLF001 - the one transient attach of the runtime log
        damage_note.mark_repair_started(persona_dir)
        db_repair.run_repair(persona_dir)
    return 0


def _supervisor_rebuild_handler(args: argparse.Namespace) -> int:
    """`nell supervisor rebuild`: the one-shot rebuild as its own process (S107, HS1 of #633). Internal: the start spawns it.

    In order: (1) the first progress record ("rebuilding") before anything slow, removed in a `finally`, so a waiting start and the
    window show the child at once; (2) the runtime log, as `cmd_run` sets it up (its bridge-stack import comes after the record);
    (3) no store and no vocabulary are opened here: `ensure_engine_ready` opens its own and the rebuild reads half-lives from the
    persona's vocabulary file; (4) `ensure_engine_ready`, which is the x10 step and the first rebuild, or a switched persona's
    roll-forward check and rebuild, which waits for an engine lock another process holds until it comes (no stop check, no
    limit: S101). Nothing catches a failure: `main()` logs it to cli-crash.log and the process exits 1. Exit 0 on
    success, on S61's skip (an unreadable state and a failing integrity check) and on a roll-forward failure the engine logs.
    Each way the switch-over does not complete (the exit-1 failures and the skips that exit 0) also leaves the rebuild notice
    (`engine_files.settle_rebuild_notice`) while the persona is not switched over, so the window can say so (Hana's point 5 on #633);
    a failed roll-forward of a switched persona leaves none. When the ready step returns, the handler itself clears the notice
    (`settle_rebuild_notice` with no reason, which deletes it only once the persona is switched over), so a hand run that completes
    clears it as the start's child does; a failure the step raises leaves it. A delete that fails is logged and leaves the notice
    until the next start's or command's need check clears it; running the handler again is safe (the call is idempotent).

    A missing persona directory is refused before anything is written, as the other supervisor actions refuse it (`daemon.cmd_start`,
    `cmd_run`, `cmd_tail_log`): a hand-run on a mistyped name makes no folder and rebuilds nothing. A bridge recorded running
    (`state_file.is_running`) is refused next, still before the first record and any engine call: one plain line on stderr, nothing
    written, exit 2 (a hand run only; the product never spawns this process beside a bridge).
    """
    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        print(f"persona directory not found: {persona_dir}", file=sys.stderr)
        return 1
    # Hana's 11-18 review of #633, point 3 (Planning's HRV answer): a hand run beside a live bridge would read the bridge's
    # committed-but-unapplied rows as a roll-forward and rebuild under it. The product spawns this process from `cmd_start`,
    # `cmd_run` and `run_rebuild_step` only when no bridge runs (each holds the start lock, which a live bridge holds too), so
    # only a hand run reaches this refusal. The start lock cannot be the check here: the parent holds it while its child runs.
    # Accepted edge (P4, R2): `is_running` answers False for a bridge whose identity cannot be read and for a bridge that is
    # still starting (the runner takes the lock before it writes the state file), so a hand run in either case is not refused and
    # runs beside the bridge as it did before, with edge (i) of `engine.EmotionEngine._roll_forward`'s losses. It needs a hand run
    # and one of those two states at once.
    if state_file.is_running(persona_dir):
        print("A bridge is running for this persona, so the rebuild was not run.", file=sys.stderr)
        return 2
    progress = engine_files.EngineProgress(persona_dir, "rebuilding")
    progress.write()
    try:
        from brain.bridge import runner

        runner._setup_runtime_logging(persona_dir)
        # One of the two noted exceptions to "only the bridge writes her vocabulary" (#801 section 9): this rebuild step, which runs
        # only with no bridge (the check above), takes any core feeling out of her vocabulary file through the shared writer before
        # its replay, because the replay must use the framework's definitions of the core feelings (#801 section 8). It writes
        # nothing else to her vocabulary. A failure is logged and the rebuild goes on: the engine takes a core feeling's half-life
        # from the framework whether or not the file still holds an entry for it, and the next start retries the removal.
        try:
            vocabulary_file.remove_core_entries(vocabulary_file.vocabulary_path(persona_dir), persona_dir=persona_dir)
        except Exception as exc:  # noqa: BLE001 - a bug in the removal must not stop the rebuild
            logging.getLogger(__name__).warning(
                "the removal of core feelings from her vocabulary file stopped on %s: %s; the rebuild goes on", type(exc).__name__, exc, exc_info=True
            )
        emotion_engine.ensure_engine_ready(persona_dir)
        # Hana's 11-18b point 4: the ready step returned (a completed switch-over, no rebuild needed, or a skip or logged failure
        # that returns), so the notice an earlier attempt left is cleared here, whichever process completed the switch-over. The
        # writer deletes it only once the persona is switched over, so on any other ending this call changes nothing; it never raises.
        engine_files.settle_rebuild_notice(persona_dir, None)
    finally:
        progress.remove()
    return 0


def _print_bridge_status(state: state_file.BridgeState | None, persona_dir: Path) -> None:
    """Print bridge status while never exposing bearer tokens."""
    if state is None or state.pid is None:
        print("bridge: not running")
        if state is not None and state_file.recovery_needed(persona_dir):
            # C33 (#471): a record whose pid was cleared but whose stop was not clean.
            print("recovery: needed on next bridge start")
        return

    live = state_file.bridge_liveness(state, persona_dir)
    if live == state_file.UNKNOWN:
        print("bridge: unknown (its process identity could not be read)")
        print(f"pid: {state.pid}")
        return
    if live == state_file.ALIVE:
        print("bridge: running")
        print(f"pid: {state.pid}")
        print(f"port: {state.port or 'unknown'}")
        print(f"started_at: {state.started_at}")
        print(f"client_origin: {state.client_origin}")
        return

    if not state.shutdown_clean:
        print("bridge: crashed-dirty")
        print(f"pid: {state.pid}")
        print("recovery: needed on next bridge start")
        return

    print("bridge: stopped")
    print(f"stopped_at: {state.stopped_at or 'unknown'}")


def _service_unsupported_message(action: str) -> int:
    """Print the dispatcher's UnsupportedPlatformError message and return 1.

    Surfaces the friendly "this OS isn't wired yet" hint instead of
    letting users hit the launchctl-not-found / SCM-missing failure
    deeper in the call stack. Returns 1 so unsupported shells signal
    failure cleanly.
    """
    return 1 if _service_backend(action) is None else 0


def _service_backend(action: str):
    """Return the current OS service backend or print a clean CLI error."""
    from brain.service import UnsupportedPlatformError, current_backend

    try:
        return current_backend()
    except UnsupportedPlatformError as exc:
        print(f"service {action}: {exc}", file=sys.stderr)
        return None


def _service_persona_refused(action: str, persona: str) -> bool:
    """Print one error line for a persona name the service commands cannot use (#924)."""
    from brain.paths import validate_persona_name

    try:
        validate_persona_name(persona)
    except ValueError as exc:
        print(f"service {action}: {exc}", file=sys.stderr)
        return True
    return False


def _service_backend_errors(backend: object) -> tuple[type[BaseException], ...]:
    """Return the backend's configuration/command exception types."""
    names = (
        "ConfigError",
        "CommandError",
        "LaunchdConfigError",
        "LaunchdCommandError",
        "SystemdConfigError",
        "SystemdCommandError",
        "WindowsServiceConfigError",
        "WindowsServiceCommandError",
    )
    found = tuple(
        exc
        for name in names
        if isinstance((exc := getattr(backend, name, None)), type)
        and issubclass(exc, BaseException)
    )
    # #456: an install refused while the bridge runs is reported like any other service error.
    from brain.service.lifecycle import BridgeRunningError

    # A config file that cannot be written or removed, and a service manager that does not answer (#924).
    return (*(found or (ValueError, RuntimeError)), BridgeRunningError, OSError, subprocess.TimeoutExpired)


def _render_service_config(
    backend: object,
    *,
    persona: str,
    nell_path: Path,
    env_path: str,
    nellbrain_home: str | None,
) -> str:
    """Render a dry-run service config for the current backend."""
    if hasattr(backend, "render_service_config"):
        return backend.render_service_config(  # type: ignore[attr-defined]
            persona=persona,
            nell_path=nell_path,
            env_path=env_path,
            nellbrain_home=nellbrain_home,
        )
    if hasattr(backend, "build_launchd_plist_xml"):
        return backend.build_launchd_plist_xml(  # type: ignore[attr-defined]
            persona=persona,
            nell_path=nell_path,
            env_path=env_path,
            nellbrain_home=nellbrain_home,
        )
    if hasattr(backend, "build_systemd_unit_text"):
        return backend.build_systemd_unit_text(  # type: ignore[attr-defined]
            persona=persona,
            nell_path=nell_path,
            env_path=env_path,
            nellbrain_home=nellbrain_home,
        )
    if hasattr(backend, "build_task_xml"):
        return backend.build_task_xml(  # type: ignore[attr-defined]
            persona=persona,
            nell_path=nell_path,
            env_path=env_path,
            nellbrain_home=nellbrain_home,
        )
    raise RuntimeError("service backend does not expose a dry-run renderer")


def _service_status_field(status: object, *names: str, default: object = None) -> object:
    for name in names:
        if hasattr(status, name):
            return getattr(status, name)
    return default


def _service_home(args: argparse.Namespace) -> str | None:
    """The data folder to write into the service: ``--nellbrain-home``, else the one this process was given (#1091).

    A service does not inherit this process's environment, so without this it looks in the default folder. None (the
    default folder) leaves the service config as it is without a custom folder."""
    return args.nellbrain_home if args.nellbrain_home is not None else home_override()


def _service_print_plist_handler(args: argparse.Namespace) -> int:
    """Print the macOS LaunchAgent plist for a persona without installing it."""
    from brain import service as _service

    if _service.current_platform() != "darwin":
        print(
            "service print-plist: macOS launchd plist output is only supported on macOS",
            file=sys.stderr,
        )
        return 1
    from brain.service.launchd import (
        LaunchdConfigError,
        build_launchd_plist_xml,
        resolve_nell_path,
    )

    try:
        nell_path = resolve_nell_path(args.nell_path)
        xml = build_launchd_plist_xml(
            persona=args.persona,
            nell_path=nell_path,
            env_path=args.env_path,
            nellbrain_home=_service_home(args),
        )
    except LaunchdConfigError as exc:
        print(f"service print-plist: {exc}", file=sys.stderr)
        return 1
    print(xml, end="")
    return 0


def _service_doctor_handler(args: argparse.Namespace) -> int:
    """Run non-mutating preflight checks for service install."""
    backend = _service_backend("doctor")
    if backend is None:
        return 1
    checks = backend.doctor_checks(
        persona=args.persona,
        nell_path=args.nell_path,
        env_path=args.env_path,
    )
    for check in checks:
        status = "ok" if check.ok else "FAIL"
        print(f"{status:4} {check.name}: {check.detail}")
    return 0 if all(check.ok for check in checks) else 1


def _service_install_handler(args: argparse.Namespace) -> int:
    """Install/bootstrap the OS service for one persona."""
    backend = _service_backend("install")
    if backend is None or _service_persona_refused("install", args.persona):
        return 1

    # #456 (C58 d): on a terminal, an install over a running bridge first stops it through the stop watcher.
    from brain.bridge import daemon as _daemon
    from brain.service import lifecycle as _lifecycle

    _lifecycle.interactive_stop = lambda persona: _daemon._stop_before_service_change(persona, 180.0)
    # not on a dry run: the look at bridge.json repairs a damaged one, and a dry run writes nothing (#838 3.6)
    was_running = not args.dry_run and _lifecycle.bridge_running(args.persona)

    try:
        nell_path = backend.resolve_nell_path(args.nell_path)
        if args.dry_run:
            # #924: a dry run refuses what the real install refuses (only the systemd backend has such a check).
            if refuse := getattr(backend, "refuse_unstable_nell_path", None):
                refuse(args.persona, nell_path)
            print(
                _render_service_config(
                    backend,
                    persona=args.persona,
                    nell_path=nell_path,
                    env_path=args.env_path,
                    nellbrain_home=_service_home(args),
                ),
                end="",
            )
            return 0
        service_path = backend.install_service(
            persona=args.persona,
            nell_path=nell_path,
            env_path=args.env_path,
            nellbrain_home=_service_home(args),
        )
    except _service_backend_errors(backend) as exc:
        print(f"service install: {exc}", file=sys.stderr)
        _say_if_stopped_for_nothing(args.persona, was_running)
        return 1
    print(f"service installed: {service_path}")
    return 0


def _say_if_stopped_for_nothing(persona: str, was_running: bool) -> None:
    """A failed install or uninstall may have stopped the bridge first. It stopped cleanly, so nothing starts it again
    before the next login or the next start of the app (#924)."""
    from brain.service import lifecycle

    if was_running and not lifecycle.bridge_running(persona):
        print(
            # Not `nell supervisor start`: with a service installed it asks the same service manager that just failed.
            # A failed install can leave its config file behind; the app would then ask that manager as well.
            "The brain was stopped for this and is not running. Open the app to start it again. "
            f"If that does not work, run: nell service uninstall --persona {persona}",
            file=sys.stderr,
        )


def _service_uninstall_handler(args: argparse.Namespace) -> int:
    """Stop/remove the persona OS service.

    #456 (C54): a running bridge is first asked to stop (the shutdown request and the stop watcher, with the hard-exit
    offer on a terminal); without a terminal, a bridge still stopping after --timeout leaves the service installed.
    """
    backend = _service_backend("uninstall")
    if backend is None or _service_persona_refused("uninstall", args.persona):
        return 1

    from brain.bridge import daemon as _daemon
    from brain.service import lifecycle as _lifecycle

    was_running = _lifecycle.bridge_running(args.persona)
    if was_running:
        if not _daemon._stop_before_service_change(args.persona, float(getattr(args, "timeout", 180.0))):
            print(
                "service uninstall: the bridge is still stopping; the service stays installed. "
                "Once it has stopped, open the app to start it again",
                file=sys.stderr,
            )
            return 1
    try:
        service_path = backend.uninstall_service(persona=args.persona, keep_config=args.keep_plist)
    except _service_backend_errors(backend) as exc:
        print(f"service uninstall: {exc}", file=sys.stderr)
        _say_if_stopped_for_nothing(args.persona, was_running)
        return 1
    action = "kept" if args.keep_plist else "removed"
    print(f"service uninstalled: config {action} at {service_path}")
    return 0


def _service_status_handler(args: argparse.Namespace) -> int:
    """Print service status without changing service state."""
    backend = _service_backend("status")
    if backend is None or _service_persona_refused("status", args.persona):
        return 1

    try:
        status = backend.service_status(persona=args.persona)
    except _service_backend_errors(backend) as exc:
        print(f"service status: {exc}", file=sys.stderr)
        return 1
    label = _service_status_field(status, "label", "unit_name", "task_name", default="unknown")
    path = _service_status_field(status, "plist_path", "unit_path", "xml_path", default="unknown")
    print(f"label: {label}")
    print(f"config: {path}")
    print(f"installed: {'yes' if status.installed else 'no'}")
    print(f"loaded: {'yes' if status.loaded else 'no'}")
    if status.detail:
        print(f"detail: {status.detail}")
    return 0


def _daemon_state_refresh_handler(args: argparse.Namespace) -> int:
    """Rewrite daemon_state.json's last_<type> entries from active memories.

    Useful when a constant change (e.g. summary cap bump) means existing
    daemon_state.json entries were truncated under the old rules but
    the underlying memory in memories.db is intact. Walks each daemon
    type, finds the most recent active memory of the matching type,
    and overwrites the corresponding ``last_<type>.summary`` field.

    Idempotent: re-running with the same memories produces the same
    output. Engine fires write fresh entries on next tick anyway, so
    this is a recovery tool, not part of the normal flow.
    """
    from brain.engines.daemon_state import load_daemon_state, update_daemon_state

    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        print(f"No persona directory at {persona_dir}.", file=sys.stderr)
        return 1

    store = MemoryStore(persona_dir / "memories.db", integrity_check=False)
    try:
        state, _ = load_daemon_state(persona_dir)
        # Memory-type keyed by daemon_type. The engine's writer functions
        # use the same names; keep this in sync if a new daemon_type lands.
        type_map = {
            "dream": "dream",
            "reflex": "reflex_journal",
            "research": "research",
            # Heartbeat memories exist but the daemon_state writer for
            # heartbeat synthesizes its summary from dominant_emotion +
            # intensity rather than copying the memory content, so
            # there's nothing to refresh from a memory row.
            "heartbeat": None,
        }
        refreshed = 0
        for daemon_type, memory_type in type_map.items():
            existing = getattr(state, f"last_{daemon_type}", None)
            if existing is None or memory_type is None:
                continue
            mems = store.list_by_type(memory_type, active_only=True, limit=1)
            if not mems:
                continue
            mem = mems[0]
            old_len = len(existing.summary)
            new_len = len(mem.content)
            if old_len == new_len and existing.summary == mem.content:
                continue  # Already in sync — nothing to refresh.
            update_daemon_state(
                persona_dir,
                daemon_type=daemon_type,  # type: ignore[arg-type]
                dominant_emotion=existing.dominant_emotion,
                intensity=existing.intensity,
                theme=existing.theme,
                summary=mem.content,
                trigger=existing.trigger,
            )
            print(f"refreshed last_{daemon_type}: {old_len} → {new_len} chars")
            refreshed += 1
        if refreshed == 0:
            print("daemon_state already in sync with memories")
        return 0
    finally:
        store.close()


def _dedup_sweep_handler(args: argparse.Namespace) -> int:
    """Run the one-time retroactive duplicate cleanup (P3 retention rework,
    Change 4) over a persona's corpus.

    Deterministic exact-normalize merge only (no provider/near-dup layer from
    the CLI). Loss-preserving: every removed row's pre-image is archived to
    consolidation_archive.jsonl (reason "dedup_sweep") before removal.
    Idempotent — safe to re-run.
    """
    from brain.engines.dedup_sweep import run_dedup_sweep
    from brain.forgetting import SoulExemptionsUnavailableError

    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        print(f"No persona directory at {persona_dir}.", file=sys.stderr)
        return 1

    store = MemoryStore(persona_dir / "memories.db", integrity_check=False)
    try:
        report = run_dedup_sweep(store, persona_dir)
    except SoulExemptionsUnavailableError as exc:
        # The sweep fails closed (#392): it touched nothing. The loader has logged a failed soul read;
        # a failed queue read is printed here and has its row in the alarm log.
        print(f"dedup-sweep stopped, nothing was deleted: {exc}.", file=sys.stderr)
        return 1
    finally:
        store.close()

    print(f"groups merged: {report.groups_merged}")
    print(f"rows removed:  {report.rows_removed}")
    print(f"archive:       {report.archive_path}")
    if args.json:
        print(json.dumps(report.as_log(), indent=2))
    return 0


def _open_memory_store_for_cli(persona: str) -> tuple[MemoryStore | None, int]:
    """Open a persona memory store for read-only CLI inspection."""
    persona_dir = get_persona_dir(persona)
    if not persona_dir.exists():
        print(f"No persona directory at {persona_dir}.", file=sys.stderr)
        return None, 1

    memory_path = persona_dir / "memories.db"
    if not memory_path.exists():
        print(f"No memory store at {memory_path}.", file=sys.stderr)
        return None, 1

    return MemoryStore(memory_path, integrity_check=False), 0


def _memory_preview(content: str, *, limit: int = 72) -> str:
    """Return a compact single-line memory preview."""
    single_line = " ".join(content.split())
    if len(single_line) <= limit:
        return single_line
    return single_line[: limit - 1].rstrip() + "…"


def _positive_int(value: str) -> int:
    """Parse a positive integer CLI argument."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _print_memory_rows(title: str, memories: list[Memory]) -> None:
    """Print compact memory rows for list/search output."""
    print(title)
    if not memories:
        print("(none)")
        return

    for memory in memories:
        print(
            f"{memory.id[:8]}  {memory.created_at.date().isoformat()}  "
            f"{memory.memory_type}/{memory.domain}  "
            f"importance={memory.importance:.2f}  {_memory_preview(memory.content)}"
        )


def _format_mapping(mapping: dict[str, object]) -> str:
    """Format small dicts deterministically for CLI output."""
    if not mapping:
        return "(none)"
    return ", ".join(f"{key}={float(value):.2f}" for key, value in sorted(mapping.items()))


def _memory_list_handler(args: argparse.Namespace) -> int:
    """List recent active memories for a persona."""
    store, rc = _open_memory_store_for_cli(args.persona)
    if store is None:
        return rc
    try:
        memories = store.list_active(limit=args.limit)
    finally:
        store.close()

    _print_memory_rows(f"active memories for {args.persona}", memories)
    return 0


def _memory_search_handler(args: argparse.Namespace) -> int:
    """Search active memories by non-empty text query."""
    query = args.query.strip()
    if not query:
        print("query must not be empty", file=sys.stderr)
        return 2

    store, rc = _open_memory_store_for_cli(args.persona)
    if store is None:
        return rc
    try:
        memories = store.search_text(query, limit=args.limit)
    finally:
        store.close()

    _print_memory_rows(f"memory search for {args.persona}: {query}", memories)
    return 0


def _memory_show_handler(args: argparse.Namespace) -> int:
    """Show one full memory record by id."""
    store, rc = _open_memory_store_for_cli(args.persona)
    if store is None:
        return rc
    try:
        memory = store.get(args.memory_id)
        engine = store.emotion_engine()
    finally:
        store.close()

    if memory is None:
        print(f"unknown memory id: {args.memory_id}", file=sys.stderr)
        return 1

    felt = feelings_of(memory, engine)
    print(f"id: {memory.id}")
    print(f"type: {memory.memory_type}")
    print(f"domain: {memory.domain}")
    print(f"created_at: {memory.created_at.isoformat()}")
    print(
        f"last_accessed_at: {memory.last_accessed_at.isoformat() if memory.last_accessed_at else '(never)'}"
    )
    print(f"importance: {memory.importance:.2f}")
    print(f"score: {felt.score:.2f}")
    print(f"active: {'yes' if memory.active else 'no'}")
    print(f"tags: {', '.join(memory.tags) if memory.tags else '(none)'}")
    print(f"emotions: {_format_mapping(felt.feelings)}")
    print(f"metadata: {json.dumps(memory.metadata, sort_keys=True)}")
    print("content:")
    print(memory.content)
    return 0


@_offers_repair
def _memory_backfill_extraction_handler(args: argparse.Namespace) -> int:
    """`nell memory backfill-extraction` (#523): re-extract conversation text the old extraction's tail cut never showed.

    Default mode: the lost starts of long spans (``heads``); ``--all``: everything archived (no soul candidates). A plan keeps
    its mode; the other mode needs ``--restart``. ``--dry-run`` prints both modes' sizes and writes nothing. ``--background``
    arms the plan for the bridge, which runs one chunk per lull pass. Default: with no bridge running, run it here through the
    same central-cadence job until done or until it stops (chat active, a deferral, ...); with a bridge running, arm it for the
    bridge (this process cannot see the bridge's chat state). ``--status``, ``--stop``. See
    ``brain/ingest/extraction_backfill.py``.

    Every path that starts spending model calls (foreground, ``--background``, and arming for a running bridge, which spends at
    lulls with no further prompt) prints the number of calls still to make and starts only with ``--yes``; without it nothing is
    planned or armed and the exit code is 1. A plan with nothing to run (already complete, or the other mode, which is refused)
    needs no ``--yes``, nor do ``--status``, ``--stop`` and ``--dry-run``.
    """
    from brain.ingest import extraction_backfill as eb
    from brain.service import lifecycle as _lifecycle

    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        print(f"No persona directory at {persona_dir}.", file=sys.stderr)
        return 1
    mode = "all" if args.all else "heads"
    if args.restart and (args.status or args.stop or args.dry_run):
        print("--restart cannot be combined with --status, --stop or --dry-run", file=sys.stderr)
        return 2
    if args.status:
        print(eb.status_text(persona_dir))
        return 0
    if args.stop:
        print(eb.stop(persona_dir))
        return 0
    if args.dry_run:
        print(eb.dry_run_text(persona_dir, dry_reads=DryRunReads.of(True, getattr(args, "dry_reads", None), persona_dir)))
        return 0

    calls = eb.planned_calls(persona_dir, mode, restart=args.restart)
    if calls:
        print(f"mode {mode}: about {calls} model call(s) to make (one per chunk of extracted text; an over-long exchange takes several).")
        if not args.yes:
            print(
                "Not started: this spends model calls. Run the same command again with --yes to start "
                "(--dry-run shows what each mode would extract).",
                file=sys.stderr,
            )
            return 1

    restart_note = "a bridge started before this update must be restarted to have the backfill job"
    outcome, message = eb.restart(persona_dir, mode) if args.restart else eb.arm(persona_dir, mode)
    print(message)
    if outcome == "refused":
        return 1
    if outcome == "complete":
        return 0  # nothing to run: the plan is done (or planned nothing)

    if args.background:
        print(
            "armed: the bridge runs it one chunk per lull; with no bridge running nothing happens until one runs "
            f"({restart_note})."
        )
        return 0
    if _lifecycle.bridge_running(args.persona):
        print(
            "the persona's bridge is running, so the plan is armed for it: it runs one chunk per lull "
            f"({restart_note})."
        )
        return 0

    from brain.bridge.model_tier import TIER_BACKGROUND_HOUSEKEEPING, build_tier_provider

    store = MemoryStore(db_path=persona_dir / "memories.db")
    try:
        # No bridge is running here, so nothing has registered the persona's own emotions in this process: without this the
        # extraction would drop every emotion that is not in the baseline vocabulary (524-1).
        vocabulary_access.load_read_only(persona_dir)
        hebbian = HebbianMatrix(db_path=persona_dir / "hebbian.db")
        try:
            eb.run_foreground(
                persona_dir,
                store=store,
                hebbian=hebbian,
                provider=build_tier_provider(persona_dir, TIER_BACKGROUND_HOUSEKEEPING),
                bridge_running=lambda: _lifecycle.bridge_running(args.persona),
            )
        except KeyboardInterrupt:
            print("\ninterrupted: progress is kept (written after each chunk); run the command again to continue.")
        finally:
            hebbian.close()
    finally:
        store.close()
    return 0


def _format_backfill_eta(seconds: float | None) -> str:
    """Format a remaining-time estimate for the backfill ticker. `None`
    means "not yet estimable" (no completed embeds to derive a rate from
    yet)."""
    if seconds is None:
        return "unknown"
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, secs = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m{secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def _embed_backfill_handler(args: argparse.Namespace) -> int:
    """Drain the embedding backlog to completion in one pass — `nell embed
    backfill` (F1 #259 increment 6, spec §5b / S12). The operator escape
    hatch for the idle-gated embedding backfill
    (`brain/memory/embedding_backfill.py`): reuses that module's own tick
    machinery (row-NULL/model-mismatch backlog, `embed_row` writes, cursor
    skip-and-log on a permanently-failing row) but loops it flat-out with no
    idle gate and no inter-tick sleep, since this command is
    operator-initiated, not the background supervisor cadence.

    Cross-process note (flag-4 resolution — documented here, not signalled):
    this CLI runs in a SEPARATE process from the bridge.
      - Cleanest: run it with the bridge STOPPED first
        (`nell supervisor stop --persona <name>`). The bridge rebuilds its
        warm vector matrix lazily, straight from the finished `memories`
        columns, on its next start — no cross-process staleness, no IPC
        needed.
      - Also supported: running it while the bridge is LIVE. The rows this
        command embeds only become recall-visible after the NEXT bridge
        restart — there is no live matrix-rebuild signal in this build. A
        live IPC rebuild signal is explicitly OUT of F1 scope (new
        bridge-lifecycle plumbing, adjacent to #177's crash-recovery work);
        it is not built here.
    """
    from brain.memory.embedding_backfill import (
        MIN_CHARS_TO_EMBED,
        run_embedding_backfill_to_completion,
    )
    from brain.memory.embeddings import resolve_embedding_model_id

    # `_open_memory_store_for_cli` is documented as opening for "read-only
    # CLI inspection" (its other 3 call sites only ever read) — `MemoryStore`
    # itself has no separate read-only mode, so the SAME open is reused here
    # even though this command intentionally writes (`embed_row` persists
    # the row's embedding column), rather than duplicating its existence
    # checks in a second near-identical helper.
    store, rc = _open_memory_store_for_cli(args.persona)
    if store is None:
        return rc

    persona_dir = get_persona_dir(args.persona)
    try:
        # The id only: no provider is built here (constructing one downloads
        # the model when uncached, even for an empty backlog); the drain builds
        # its own when there are rows to embed.
        model_id = resolve_embedding_model_id()
        total_backlog = store.count_unembedded(
            current_model_id=model_id, min_chars=MIN_CHARS_TO_EMBED
        )

        if total_backlog == 0:
            print(f"embedding backlog for '{args.persona}' is already empty — nothing to do.")
            return 0

        print(
            f"embedding backfill for '{args.persona}': {total_backlog} row(s) to "
            f"embed (model={model_id!r})"
        )

        start = time.monotonic()
        quiet = args.quiet

        def _progress(embedded: int, failed: int, _scanned: int) -> None:
            if quiet:
                return
            elapsed = time.monotonic() - start
            rate = embedded / elapsed if elapsed > 0 else 0.0
            # `failed` here is a live running total (may slightly over-count
            # a row retried across ticks before a stall is detected — see
            # run_embedding_backfill_to_completion's docstring); clamped so
            # a transient over-count never drives "remaining" negative.
            remaining = max(total_backlog - embedded - failed, 0)
            eta = _format_backfill_eta(remaining / rate) if rate > 0 else _format_backfill_eta(None)
            print(
                f"\rembedded {embedded}/{total_backlog}  failed {failed}  "
                f"({rate:.2f}/s, ETA {eta})",
                end="",
                flush=True,
            )

        result = run_embedding_backfill_to_completion(persona_dir, store, progress_cb=_progress)
        if not quiet:
            print()  # close out the in-place ticker line

        elapsed = time.monotonic() - start
        print(
            f"done: embedded={result.embedded} failed={result.failed} "
            f"scanned={result.scanned} ticks={result.ticks} "
            f"stopped={result.stopped_reason} elapsed={elapsed:.1f}s"
        )
        if result.failed:
            print(
                f"note: {result.failed} row(s) could not be embedded (permanently "
                "failing on this content — see the persona log for per-row "
                "errors) and will keep falling back to lexical recall.",
                file=sys.stderr,
            )
        return 0 if result.failed == 0 else 1
    finally:
        store.close()


def _works_list_handler(args: argparse.Namespace) -> int:
    """List recent brain-authored creative artifacts."""
    from brain.paths import get_persona_dir
    from brain.tools.impls.list_works import list_works

    persona_dir = get_persona_dir(args.persona)
    works_list = list_works(type=args.type, limit=args.limit, persona_dir=persona_dir)
    if not works_list:
        print("(no works)")
        return 0
    for w in works_list:
        summary = f" — {w['summary']}" if w["summary"] else ""
        print(f"{w['id']} | {w['type']:<8} | {w['created_at']} | {w['title']}{summary}")
    return 0


def _works_search_handler(args: argparse.Namespace) -> int:
    """Search brain-authored creative artifacts by title/summary/content."""
    from brain.paths import get_persona_dir
    from brain.tools.impls.search_works import search_works

    persona_dir = get_persona_dir(args.persona)
    matches = search_works(
        query=args.query, type=args.type, limit=args.limit, persona_dir=persona_dir
    )
    if not matches:
        print("(no matches)")
        return 0
    for w in matches:
        summary = f" — {w['summary']}" if w["summary"] else ""
        print(f"{w['id']} | {w['type']:<8} | {w['created_at']} | {w['title']}{summary}")
    return 0


def _works_read_handler(args: argparse.Namespace) -> int:
    """Print one work's frontmatter header followed by its full content."""
    from brain.paths import get_persona_dir
    from brain.tools.impls.read_work import read_work

    persona_dir = get_persona_dir(args.persona)
    result = read_work(id=args.id, persona_dir=persona_dir)
    if "error" in result:
        print(result["error"], file=sys.stderr)
        return 1
    print("---")
    print(f"id: {result['id']}")
    print(f"title: {result['title']}")
    print(f"type: {result['type']}")
    print(f"created_at: {result['created_at']}")
    if result.get("summary"):
        print(f"summary: {result['summary']}")
    print(f"word_count: {result['word_count']}")
    print("---")
    print()
    print(result["content"])
    return 0


@_offers_repair
def _dream_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell dream` to the DreamEngine.

    Developer-only entry point — production dreams fire from the heartbeat.
    Mechanism knobs (seed, depth, decay, limit, lookback) are constructor-level
    calibration, not CLI flags. Per principle audit 2026-04-25.
    """
    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        raise FileNotFoundError(
            f"No persona directory at {persona_dir}. "
            "If you're porting existing OG NellBrain data, run `nell migrate "
            f"--input /path/to/og/data --install-as {args.persona}`. "
            f"Otherwise create {persona_dir} manually to start a fresh persona."
        )
    # Nested try/finally so a HebbianMatrix open failure still closes the
    # already-open MemoryStore connection. Inline contextmanager would be
    # prettier but stores don't implement __enter__/__exit__ yet.
    from brain.engines.dream import NoSeedAvailable

    if (refused := _update_folder_or_refuse(persona_dir, args.dry_run)) is not None:
        return refused
    reads = DryRunReads.of(args.dry_run, getattr(args, "dry_reads", None), persona_dir)  # a dry run reads without repairing (#838 S99)
    provider_name, _ = _resolve_routing(persona_dir, args, reads)
    store = MemoryStore(db_path=persona_dir / "memories.db", dry_reads=reads)
    result = None
    skipped_reason: str | None = None
    try:
        from brain.soul.store import SoulStore

        vocabulary_access.load_read_only(persona_dir, **dry_kwargs(reads))
        refused = _engine_ready_or_refuse(persona_dir, args.dry_run)
        if refused is not None:
            return refused
        hebbian = HebbianMatrix(db_path=persona_dir / "hebbian.db", dry_reads=reads)
        soul_store = None
        try:
            soul_store = SoulStore(str(persona_dir / "crystallizations.db"), dry_reads=reads)
            provider = get_provider(provider_name)
            engine = DreamEngine(
                store=store,
                hebbian=hebbian,
                provider=provider,
                log_path=persona_dir / "dreams.log.jsonl",
                persona_dir=persona_dir,
                persona_name=args.persona,
                persona_system_prompt=(
                    _DREAM_SYSTEM_PROMPT_SEGMENTS[0] + args.persona
                    + _DREAM_SYSTEM_PROMPT_SEGMENTS[1]
                ),
                soul_store=soul_store,
            )
            try:
                result = engine.run_cycle(dry_run=args.dry_run)
            except NoSeedAvailable as exc:
                # Fresh personas with no conversation memories yet hit this.
                # Audit 2026-05-10 P2: a bare traceback was confusing on
                # first-run smoke. Surface a friendly message instead.
                skipped_reason = str(exc)
        finally:
            hebbian.close()
            if soul_store is not None:
                soul_store.close()
    finally:
        store.close()

    if skipped_reason is not None:
        print(f"Dream skipped: {skipped_reason}")
        return 0

    if args.dry_run:
        print("Dry run — no writes.")
        print(f"Seed: {result.seed.id}  ({result.seed.content[:80]})")
        print(f"Neighbours: {len(result.neighbours)}")
        print(f"Prompt preview:\n{result.prompt[:400]}")
    else:
        print(result.dream_text or "")
    return 0


def _drain_emotion_engine(persona_dir: Path) -> None:
    """Run the emotion engine's drain and day close now (spec 3.1 S4); it catches and logs its own failures and never raises.

    Called by the commands that run in their own process (`nell heartbeat`, `nell chat --no-bridge`) after the work that
    queues or writes emotions, since no bridge supervisor is running to do it. The module is imported as `emotion_engine`
    (a local named `engine` exists in several handlers here), and a patch of the module reaches this call.
    """
    from datetime import UTC, datetime

    emotion_engine.engine_for(persona_dir).note_active(datetime.now(UTC))


def _update_folder_or_refuse(persona_dir: Path, dry_run: bool) -> int | None:
    """None to go on, or an exit code. Call before the folder is first read or written; a dry run runs no update."""
    if dry_run:
        return None
    from brain.bridge import daemon

    return daemon.run_update_step(persona_dir)


def _engine_ready_or_refuse(persona_dir: Path, dry_run: bool) -> int | None:
    """Make the emotion engine ready before a command's work (Engine 6, spec 3.1 S6, S107): None to go on, or an exit code to return.

    Called by the six commands that touch the engine, right after their own vocabulary load. A real run does not rebuild
    in-process: it registers the command (`engine_files.register_command_run`, so a
    start that needs a rebuild can end it) and runs the rebuild step (`daemon.run_rebuild_step`): with no bridge running and a
    rebuild needed it takes the start lock, ends every other running command and runs the rebuild as its own process
    (`nell supervisor rebuild`, which first takes any core feeling out of her vocabulary file), then goes on. Its code
    is returned: 1 when another command could not be ended, 2 when a start or another rebuild holds the start lock (nothing was
    run). A dry run writes nothing, so it cannot do the switch-over: on a persona that is
    not live (not switched yet, or its emotion state file cannot be read: the fail-safe answer is "not switched") it prints a
    plain message on stderr (a different one for each of the two causes, since the advice differs), runs no reader and returns 2;
    on a switched persona it goes on as today.
    """
    if not dry_run:
        from brain.bridge import daemon

        engine_files.register_command_run(persona_dir)  # through the module: the tests' fixture replaces the name
        return daemon.run_rebuild_step(persona_dir)
    if emotion_engine.engine_for(persona_dir).is_live():
        return None
    if engine_files.switch_over_state(engine_files.read_state(persona_dir)) is None:
        message = (
            f"This persona's emotion state file ({engine_files.state_path(persona_dir)}) cannot be read, so its emotion engine "
            "counts as not switched, and a dry run writes nothing. Nothing was run. Check that the file and its folder are "
            "readable, then try again."
        )
    else:
        message = (
            "This persona's emotion engine is not switched on yet, and a dry run writes nothing, so it cannot switch it on. "
            "Nothing was run. The switch-over happens at the persona's first start: the bridge, or any of these commands "
            "without --dry-run."
        )
    print(message, file=sys.stderr)
    return 2


@_offers_repair
def _heartbeat_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell heartbeat` to the HeartbeatEngine."""
    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        raise FileNotFoundError(
            f"No persona directory at {persona_dir}. "
            "If you're porting existing OG NellBrain data, run `nell migrate "
            f"--input /path/to/og/data --install-as {args.persona}`. "
            f"Otherwise create {persona_dir} manually to start a fresh persona."
        )
    default_arcs_path = Path(__file__).parent / "engines" / "default_reflex_arcs.json"
    if (refused := _update_folder_or_refuse(persona_dir, args.dry_run)) is not None:
        return refused
    reads = DryRunReads.of(args.dry_run, getattr(args, "dry_reads", None), persona_dir)
    provider_name, searcher_name = _resolve_routing(persona_dir, args, reads)
    searcher = get_searcher(searcher_name)

    store = MemoryStore(db_path=persona_dir / "memories.db", dry_reads=reads)
    try:
        vocabulary_access.load_read_only(persona_dir, **dry_kwargs(reads))
        refused = _engine_ready_or_refuse(persona_dir, args.dry_run)
        if refused is not None:
            return refused
        hebbian = HebbianMatrix(db_path=persona_dir / "hebbian.db", dry_reads=reads)
        try:
            provider = get_provider(provider_name)
            engine = HeartbeatEngine(
                store=store,
                hebbian=hebbian,
                provider=provider,
                state_path=persona_dir / "heartbeat_state.json",
                config_path=persona_dir / "heartbeat_config.json",
                dream_log_path=persona_dir / "dreams.log.jsonl",
                heartbeat_log_path=persona_dir / dev_constants.HEARTBEAT_LOG_NAME,
                reflex_arcs_path=persona_dir / "reflex_arcs.json",
                reflex_log_path=persona_dir / "reflex_log.json",
                reflex_default_arcs_path=default_arcs_path,
                searcher=searcher,
                interests_path=persona_dir / "interests.json",
                research_log_path=persona_dir / "research_log.json",
                default_interests_path=_default_interests_path(),
                persona_name=args.persona,
                persona_system_prompt=(
                    _HEARTBEAT_SYSTEM_PROMPT_SEGMENTS[0] + args.persona
                    + _HEARTBEAT_SYSTEM_PROMPT_SEGMENTS[1]
                ),
            )
            result = engine.run_tick(trigger=args.trigger, dry_run=args.dry_run, **dry_kwargs(reads))
        finally:
            hebbian.close()
    finally:
        store.close()
    if not args.dry_run:  # a dry run writes nothing, so it drains nothing
        _drain_emotion_engine(persona_dir)

    if result.initialized:
        if args.dry_run:
            print("Heartbeat would initialize on first real tick — work deferred.")
        else:
            print("Heartbeat initialized — work deferred until next tick.")
    elif args.dry_run:
        print("Heartbeat dry-run — no writes.")
        print(f"  elapsed: {result.elapsed_seconds / 3600:.2f}h")
        print(f"  would prune: {result.edges_pruned} edges")
        # `or "gated"` defends against any future engine refactor that could
        # leave dream_gated_reason=None — prevents literal "dream: None" output.
        print(
            f"  dream: {'would fire' if result.dream_id else (result.dream_gated_reason or 'gated')}"
        )
    else:
        verbose = getattr(args, "verbose", False)

        # Health banner — printed BEFORE engine status lines so it's visible
        # at the top. Only shown when there are unacknowledged alarms.
        if result.pending_alarms_count > 0:
            print(
                f"⚠️  Brain alarm — needs your attention. "
                f"Run `nell health show --persona {args.persona}` for details."
            )

        print(f"Heartbeat tick complete ({args.trigger}).")
        print(f"  elapsed: {result.elapsed_seconds / 3600:.2f}h")
        print(f"  pruned {result.edges_pruned} edges")

        # Dream: show fires + interesting gates. Suppress "not_due" by default.
        if result.dream_id:
            print(f"  dream fired: {result.dream_id}")
        elif verbose or (result.dream_gated_reason and result.dream_gated_reason != "not_due"):
            print(f"  dream gated: {result.dream_gated_reason or 'gated'}")

        # Reflex: show fires. Suppress "evaluated, nothing fired" unless --verbose.
        if result.reflex_fired:
            print(f"  reflex fired: {', '.join(result.reflex_fired)}")
        elif verbose and result.reflex_skipped_count > 0:
            print(f"  reflex evaluated ({result.reflex_skipped_count} arc(s) skipped)")

        # Research: show fires + interesting gates (no_eligible_interest,
        # no_interests_defined, research_raised). Suppress not_due + reflex_won_tie
        # by default.
        if result.research_fired:
            print(f"  research fired: {result.research_fired}")
        elif result.research_gated_reason and (
            verbose or result.research_gated_reason not in ("not_due", "reflex_won_tie")
        ):
            print(f"  research gated: {result.research_gated_reason}")

        # Interest bumps: show only if > 0 (already compact). Verbose adds zero.
        if result.interests_bumped > 0:
            print(f"  interests bumped: {result.interests_bumped}")
        elif verbose:
            print("  interests bumped: 0")

        # Self-treatment line — shown when anomalies were healed but no pending alarms.
        # Appears after engine status, before the trailing newline.
        if result.anomalies and result.pending_alarms_count == 0:
            distinct_files = list(dict.fromkeys(a.file for a in result.anomalies))
            count = len(distinct_files)
            if count <= 2:
                files_desc = ", ".join(distinct_files)
            else:
                files_desc = ", ".join(distinct_files[:2]) + ", ..."
            print(
                f"  \U0001fa79 brain self-treated {count} file"
                f"{'s' if count != 1 else ''} ({files_desc})"
                f" — see `nell health show` for details"
            )
    return 0


@_offers_repair
def _reflex_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell reflex` to the ReflexEngine."""
    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        raise FileNotFoundError(
            f"No persona directory at {persona_dir}. "
            "If you're porting existing OG NellBrain data, run `nell migrate "
            f"--input /path/to/og/data --install-as {args.persona}`. "
            f"Otherwise create {persona_dir} manually to start a fresh persona."
        )

    default_arcs_path = Path(__file__).parent / "engines" / "default_reflex_arcs.json"
    if (refused := _update_folder_or_refuse(persona_dir, args.dry_run)) is not None:
        return refused
    reads = DryRunReads.of(args.dry_run, getattr(args, "dry_reads", None), persona_dir)
    provider_name, _ = _resolve_routing(persona_dir, args, reads)

    store = MemoryStore(db_path=persona_dir / "memories.db", dry_reads=reads)
    try:
        vocabulary_access.load_read_only(persona_dir, **dry_kwargs(reads))
        refused = _engine_ready_or_refuse(persona_dir, args.dry_run)
        if refused is not None:
            return refused
        provider = get_provider(provider_name)
        engine = ReflexEngine(
            store=store,
            provider=provider,
            persona_name=args.persona,
            persona_system_prompt=(
                _REFLEX_SYSTEM_PROMPT_SEGMENTS[0] + args.persona
                + _REFLEX_SYSTEM_PROMPT_SEGMENTS[1]
            ),
            arcs_path=persona_dir / "reflex_arcs.json",
            log_path=persona_dir / "reflex_log.json",
            default_arcs_path=default_arcs_path,
        )
        result = engine.run_tick(trigger=args.trigger, dry_run=args.dry_run, **dry_kwargs(reads))
    finally:
        store.close()

    if result.dry_run:
        if result.would_fire is not None:
            print(f"Reflex dry-run — would fire: {result.would_fire}.")
        else:
            print("Reflex dry-run — no arc eligible.")
    elif result.arcs_fired:
        fired = result.arcs_fired[0]
        print(f"Reflex fired: {fired.arc_name}")
        print(f"  Memory id: {fired.output_memory_id}")
    else:
        print("Reflex evaluated — no arc fired.")

    if result.arcs_skipped:
        skip_strs = [f"{s.arc_name} ({s.reason})" for s in result.arcs_skipped if s.arc_name]
        if skip_strs:
            print(f"  Skipped: {', '.join(skip_strs)}")

    return 0


def _default_interests_path() -> Path:
    return Path(__file__).parent / "engines" / "default_interests.json"


@_offers_repair
def _research_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell research` to the ResearchEngine."""
    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        raise FileNotFoundError(
            f"No persona directory at {persona_dir}. "
            "If you're porting existing OG NellBrain data, run `nell migrate "
            f"--input /path/to/og/data --install-as {args.persona}`. "
            f"Otherwise create {persona_dir} manually to start a fresh persona."
        )

    if (refused := _update_folder_or_refuse(persona_dir, args.dry_run)) is not None:
        return refused
    reads = DryRunReads.of(args.dry_run, getattr(args, "dry_reads", None), persona_dir)
    provider_name, searcher_name = _resolve_routing(persona_dir, args, reads)
    store = MemoryStore(db_path=persona_dir / "memories.db", dry_reads=reads)
    try:
        vocabulary_access.load_read_only(persona_dir, **dry_kwargs(reads))
        refused = _engine_ready_or_refuse(persona_dir, args.dry_run)
        if refused is not None:
            return refused
        provider = get_provider(provider_name)
        searcher = get_searcher(searcher_name)
        heartbeat_config = HeartbeatConfig.load(
            persona_dir / "heartbeat_config.json", persona_dir=persona_dir, **dry_kwargs(reads)
        )
        engine = ResearchEngine(
            store=store,
            provider=provider,
            searcher=searcher,
            persona_name=args.persona,
            persona_system_prompt=(
                _RESEARCH_SYSTEM_PROMPT_SEGMENTS[0] + args.persona
                + _RESEARCH_SYSTEM_PROMPT_SEGMENTS[1]
            ),
            interests_path=persona_dir / "interests.json",
            research_log_path=persona_dir / "research_log.json",
            default_interests_path=_default_interests_path(),
            research_days_since_human_min=heartbeat_config.research_days_since_human_min,
        )
        result = engine.run_tick(
            trigger=args.trigger,
            dry_run=args.dry_run,
            **dry_kwargs(reads),
        )
    finally:
        store.close()

    if result.dry_run:
        if result.would_fire is not None:
            print(f"Research dry-run — would fire: {result.would_fire}.")
        else:
            print(f"Research dry-run — {result.reason or 'no eligible interest'}.")
    elif result.fired is not None:
        print(f"Research fired: {result.fired.topic}")
        print(f"  Memory id: {result.fired.output_memory_id}")
        print(
            f"  Web: {result.fired.web_result_count} results via "
            f"{searcher.name() if result.fired.web_used else 'memory-only'}"
        )
    else:
        print(f"Research evaluated — {result.reason or 'no fire'}.")
    return 0


def _interest_list_handler(args: argparse.Namespace) -> int:
    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        raise FileNotFoundError(f"No persona directory at {persona_dir}")
    # Listing only needs the names (#708): no store, so no rebuild from memories; a corrupt vocabulary file is repaired like any other read (#838 S99).
    try:
        load_persona_vocabulary(vocabulary_file.vocabulary_path(persona_dir), read_only=True, persona_dir=persona_dir)
    except JsonFileError as exc:
        print(f"Warning: the emotion vocabulary could not be read and was left as it is ({exc}).", file=sys.stderr)
    interests = InterestSet.load(
        persona_dir / "interests.json", default_path=_default_interests_path(), persona_dir=persona_dir
    )
    print(f"Interests for persona {args.persona!r} ({len(interests.interests)}):")
    for i in interests.interests:
        last = (
            i.last_researched_at.isoformat().replace("+00:00", "Z")
            if i.last_researched_at
            else "never"
        )
        print(
            f"  - {i.topic:<40} pull={i.pull_score:.1f}  scope={i.scope:<8}  last_researched={last}"
        )
        print(f"    keywords: {', '.join(i.related_keywords)}")
    return 0


def _growth_log_handler(args: argparse.Namespace) -> int:
    """`nell growth log` — read-only inspection of the brain's growth biography.

    Per Phase 2a §8: read-only. No add/approve/reject/force. The user
    reads what the brain decided; if they want to override, they edit
    `emotion_vocabulary.json` directly.
    """
    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        raise FileNotFoundError(
            f"No persona directory at {persona_dir}. Persona {args.persona!r} does not exist."
        )

    from brain.growth.log import read_growth_log

    log_path = persona_dir / "emotion_growth.log.jsonl"
    events = read_growth_log(log_path, limit=args.limit, persona_dir=persona_dir)
    if args.type:
        events = [e for e in events if e.type == args.type]

    print(f"Growth log for persona {args.persona!r} ({len(events)} events shown):")
    if not events:
        print("  (empty)")
        return 0

    for e in events:
        ts = e.timestamp.isoformat().replace("+00:00", "Z")
        print(f"\n  {ts}  {e.type:<20} {e.name}")
        print(f'    "{e.description}"')
        decay = (
            "identity-level (no decay)"
            if e.decay_half_life_days is None
            else f"{e.decay_half_life_days:.1f} days"
        )
        print(f"    decay: {decay}  score: {e.score:.2f}")
        print(f"    reason: {e.reason}")
        if e.relational_context:
            print(f"    relational: {e.relational_context}")
        if e.evidence_memory_ids:
            preview = ", ".join(e.evidence_memory_ids[:3])
            extra = (
                f", ... ({len(e.evidence_memory_ids)} total)"
                if len(e.evidence_memory_ids) > 3
                else ""
            )
            print(f"    evidence: {preview}{extra}")
    return 0


def _health_show_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell health show` — pending alarms + recent self-treatments (read-only)."""
    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        raise FileNotFoundError(
            f"No persona directory at {persona_dir}. Persona {args.persona!r} does not exist."
        )

    from datetime import UTC, datetime, timedelta

    audit_path = persona_dir / dev_constants.HEARTBEAT_LOG_NAME
    cutoff = datetime.now(UTC) - timedelta(days=7)

    # Collect recent anomaly records from the audit log.
    recent_treatments: list[dict] = []
    for entry in iter_jsonl(audit_path, recover=Recovery.RAISE, persona_dir=persona_dir):
        try:
            from brain.utils.time import parse_iso_utc

            ts = parse_iso_utc(entry["timestamp"])
        except (KeyError, ValueError, TypeError):
            continue
        if ts < cutoff:
            continue
        for a in entry.get("anomalies") or []:
            if isinstance(a, dict):
                recent_treatments.append(a)

    alarms = compute_pending_alarms(persona_dir)

    print(f"Health for persona {args.persona!r}:\n")

    print(f"  Pending alarms: {len(alarms)}")
    for alarm in alarms:
        date_str = alarm.first_seen_at.strftime("%Y-%m-%d")
        print(
            f"    {alarm.file}: {alarm.kind} {date_str} "
            f"({'at least ' if alarm.at_least else ''}{alarm.occurrences_in_window} occurrences in window)"
        )

    print(f"  Recent self-treatments (last 7 days): {len(recent_treatments)}")
    for t in recent_treatments:
        try:
            from brain.utils.time import parse_iso_utc

            ts = parse_iso_utc(t["timestamp"])
            ts_str = iso_utc(ts)
        except (KeyError, ValueError, TypeError):
            ts_str = "unknown"
        f = t.get("file", "?")
        action = t.get("action", "?")
        cause = t.get("likely_cause", "unknown")
        qpath = t.get("quarantine_path")
        print(f"    {ts_str}  {f}  {action}  (cause: {cause})")
        if qpath:
            found = Path(qpath)  # a judge folder that could not be moved is set aside beside itself, and goes the same way
            kept = dev_constants.DAMAGED_FILES_DIRNAME in found.parts or found.name.startswith(f"{champion_dir(persona_dir).name}.")
            said = f" (kept for {dev_constants.DAMAGED_FILES_MAX_AGE_DAYS} days)" if kept else ""
            if found.parent.name == dev_constants.DAMAGED_FILES_DIRNAME and queue_file_of(found.name) is None:
                said = " (kept)"  # a record's copy, straight in the folder: never deleted (#838 B110)
            print(f"             forensic: {qpath}{said}")

    return 0


def _health_check_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell health check` — run walk_persona, print per-file status."""
    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        raise FileNotFoundError(
            f"No persona directory at {persona_dir}. Persona {args.persona!r} does not exist."
        )

    anomalies = walk_persona(persona_dir)

    # Classify anomalies: unhealable vs self-treated.
    unhealable = [a for a in anomalies if a.action == "alarmed_unrecoverable"]
    healed = [a for a in anomalies if a.action != "alarmed_unrecoverable"]

    # Gather all checked file names (from anomalies only — healthy files print OK below).
    anomaly_files = {a.file for a in anomalies}

    # Print per-file status for anomalies.
    for a in healed:
        print(f"⚠️  {a.file}: {a.action} ({a.kind})")
    for a in unhealable:
        if a.kind == "io_fault":  # not read, or not repaired (an I/O fault, a lock timeout): not known to be damaged beyond repair
            print(f"❌  {a.file}: could not be read or repaired ({a.detail})")
        else:
            print(f"❌  {a.file}: {a.kind} — unrecoverable")

    # Healthy files: any JSON file in the walker's default set not in anomalies.
    walker_files = [
        "user_preferences.json",
        "persona_config.json",
        "heartbeat_config.json",
        "heartbeat_state.json",
        "interests.json",
        "reflex_arcs.json",
        VOCABULARY_FILENAME,
        "memories.db",
        "hebbian.db",
    ]
    for fname in walker_files:
        if fname not in anomaly_files and (persona_dir / fname).exists():
            print(f"✅  {fname}: OK")

    n_healed = len(healed)
    n_unhealable = len(unhealable)
    is_alarming = n_unhealable > 0
    state = "alarming" if is_alarming else "healthy"
    print(f"\n{n_healed} file(s) healed, {n_unhealable} unhealable. Brain is {state}.")

    return 2 if is_alarming else 0


def _health_acknowledge_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell health acknowledge` — append user_acknowledged entry to audit log."""
    from datetime import UTC, datetime

    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        raise FileNotFoundError(
            f"No persona directory at {persona_dir}. Persona {args.persona!r} does not exist."
        )

    # Validate: at most one of --file / --all may be set. Default to --all.
    has_file = getattr(args, "ack_file", None) is not None
    has_all = getattr(args, "ack_all", False)

    if has_file and has_all:
        print("Error: --file and --all are mutually exclusive.", file=sys.stderr)
        return 1

    if has_file:
        files_to_ack = [args.ack_file]
    else:
        # Default: --all — acknowledge every pending alarm.
        alarms = compute_pending_alarms(persona_dir)
        files_to_ack = [alarm.file for alarm in alarms]

    entry = {
        "timestamp": iso_utc(datetime.now(UTC)),
        "user_acknowledged": files_to_ack,
    }
    report_row(persona_dir / dev_constants.HEARTBEAT_LOG_NAME, entry)

    n = len(files_to_ack)
    if n == 0:
        print("No pending alarms to acknowledge.")
    else:
        desc = ", ".join(files_to_ack[:3])
        if n > 3:
            desc += f", ... ({n} total)"
        print(f"Acknowledged {n} alarm(s): {desc}")
    return 0


def _soul_list_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell soul list` — list active crystallizations."""
    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        raise FileNotFoundError(
            f"No persona directory at {persona_dir}. Persona {args.persona!r} does not exist."
        )

    from brain.soul.store import SoulStore

    soul_store = SoulStore(str(persona_dir / "crystallizations.db"))
    try:
        active = soul_store.list_active()
    finally:
        soul_store.close()

    limit = getattr(args, "limit", None)
    if limit is not None:
        active = active[-limit:]

    print(f"Soul crystallizations for persona {args.persona!r} ({len(active)} active):")
    if not active:
        print("  (none yet)")
        return 0

    for c in active:
        ts = c.crystallized_at.isoformat().replace("+00:00", "Z")
        moment_preview = c.moment[:80].replace("\n", " ")
        print(f"\n  {c.id[:8]}…  [{c.love_type}]  resonance={c.resonance}  {ts}")
        print(f"    {moment_preview}")
    return 0


def _soul_revoke_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell soul revoke` — revoke a crystallization."""
    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        raise FileNotFoundError(
            f"No persona directory at {persona_dir}. Persona {args.persona!r} does not exist."
        )

    from brain.soul.revoke import revoke_crystallization
    from brain.soul.store import SoulStore

    soul_store = SoulStore(str(persona_dir / "crystallizations.db"))
    try:
        result = revoke_crystallization(soul_store, args.id, args.reason)
    finally:
        soul_store.close()

    if result is None:
        print(f"Crystallization {args.id!r} not found.", file=sys.stderr)
        return 1

    print(f"Revoked: {result.id}")
    print(f"  moment: {result.moment[:80]}")
    print(f"  reason: {result.revoked_reason}")
    return 0


def _soul_candidates_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell soul candidates` — list pending soul_candidates.jsonl entries."""
    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        raise FileNotFoundError(
            f"No persona directory at {persona_dir}. Persona {args.persona!r} does not exist."
        )

    candidates_path = persona_dir / "soul_candidates.jsonl"
    records = read_jsonl(candidates_path, recover=Recovery.RAISE, persona_dir=persona_dir)
    pending = [r for r in records if r.get("status", "auto_pending") == "auto_pending"]

    limit = getattr(args, "limit", None)
    if limit is not None:
        pending = pending[-limit:]

    print(f"Pending soul candidates for persona {args.persona!r} ({len(pending)}):")
    if not pending:
        print("  (none)")
        return 0

    for c in pending:
        text_preview = str(c.get("text", ""))[:80].replace("\n", " ")
        queued = str(c.get("queued_at", "?"))[:19].replace("T", " ")
        label = c.get("label", "?")
        print(f"\n  {c.get('id', '?')[:8]}…  [{label}]  queued={queued}")
        print(f"    {text_preview}")
    return 0


def _soul_audit_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell soul audit` — tail soul_audit.jsonl.

    Default: shows the last ``--limit`` entries from the active log only.
    With ``--full``: walks active + every yearly archive
    (``soul_audit.YYYY.jsonl.gz``) in chronological order so every decision
    Nell has ever made about her own soul is visible. Hana's call
    2026-05-11: "soul memories need to be accessible at every point."
    """
    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        raise FileNotFoundError(
            f"No persona directory at {persona_dir}. Persona {args.persona!r} does not exist."
        )

    full = getattr(args, "full", False)
    if full:
        from brain.soul.audit import iter_audit_full

        entries = list(iter_audit_full(persona_dir))
        header = (
            f"Soul audit log for persona {args.persona!r} "
            f"(full history — {len(entries)} entries across active + archives):"
        )
    else:
        from brain.soul.audit import read_audit_log

        limit = getattr(args, "limit", 20)
        entries = read_audit_log(persona_dir, limit=limit)
        header = f"Soul audit log for persona {args.persona!r} (last {len(entries)} entries):"

    print(header)
    if not entries:
        print("  (empty)")
        return 0

    for e in entries:
        ts = str(e.get("ts", "?"))[:19].replace("T", " ")
        decision = e.get("decision", "?")
        cid = str(e.get("candidate_id", "?"))[:8]
        confidence = e.get("confidence", "?")
        love_type = e.get("love_type", "?")
        dry = " (dry-run)" if e.get("dry_run") else ""
        print(
            f"\n  {ts}  {decision:<8}  cid={cid}…  confidence={confidence}  type={love_type}{dry}"
        )
        reasoning = str(e.get("reasoning", ""))[:120]
        if reasoning:
            print(f"    {reasoning}")
        if e.get("parse_error"):
            print(f"    parse_error: {e['parse_error']}")
        if e.get("forced_defer_reason"):
            print(f"    forced_defer: {e['forced_defer_reason']}")
    return 0


def _initiate_audit_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell initiate audit` — tail or full walk."""
    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        raise FileNotFoundError(f"No persona directory at {persona_dir}")

    if getattr(args, "full", False):
        from brain.initiate.audit import iter_initiate_audit_full

        rows = list(iter_initiate_audit_full(persona_dir))
        header = f"Initiate audit (full history — {len(rows)} entries across active + archives):"
    else:
        from brain.initiate.audit import read_recent_audit

        rows = list(read_recent_audit(persona_dir, window_hours=24 * 7))
        limit = getattr(args, "limit", 20)
        rows = rows[-limit:]
        header = f"Initiate audit (last {len(rows)} entries):"

    print(header)
    if not rows:
        print("  (empty)")
        return 0
    for r in rows:
        ts = str(r.ts)[:19].replace("T", " ")
        state = (r.delivery.get("current_state") if r.delivery else "n/a") or "n/a"
        print(f"\n  {ts}  {r.decision:<14}  audit_id={r.audit_id}  state={state}")
        if r.subject:
            print(f"    subject: {r.subject[:100]}")
        if r.decision_reasoning:
            print(f"    reason:  {r.decision_reasoning[:100]}")
    return 0


def _initiate_candidates_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell initiate candidates` — read the pending queue."""
    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        raise FileNotFoundError(f"No persona directory at {persona_dir}")
    from brain.initiate.emit import read_candidates

    candidates = read_candidates(persona_dir)
    print(f"Initiate candidates queue ({len(candidates)} pending):")
    if not candidates:
        print("  (empty)")
        return 0
    for c in candidates:
        print(f"\n  {c.ts}  source={c.source}  kind={c.kind}  source_id={c.source_id}")
    return 0


def _initiate_voice_evolution_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell initiate voice-evolution` — list accepted voice changes."""
    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        raise FileNotFoundError(f"No persona directory at {persona_dir}")
    from brain.soul.store import SoulStore

    store = SoulStore(str(persona_dir / "crystallizations.db"))
    try:
        evolutions = store.list_voice_evolution()
    finally:
        store.close()
    print(f"Voice evolution ({len(evolutions)} accepted changes):")
    if not evolutions:
        print("  (empty)")
        return 0
    for v in evolutions:
        ts = v.accepted_at[:19].replace("T", " ")
        marker = " (with your edits)" if v.user_modified else ""
        print(f"\n  {ts}{marker}")
        print(f"    {v.old_text!r}")
        print(f"    -> {v.new_text!r}")
        if v.rationale:
            print(f"    {v.rationale}")
    return 0


def _initiate_d_stats_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell initiate d-stats` — render D-reflection telemetry."""
    import re
    from datetime import UTC, datetime

    from brain.initiate.audit import read_recent_d_calls

    persona_dir = get_persona_dir(args.persona)

    m = re.fullmatch(r"(\d+)([dh])", args.window)
    if not m:
        print(f"invalid --window: {args.window!r} (expected e.g. 24h or 7d)")
        return 2
    n, unit = int(m.group(1)), m.group(2)
    hours = n * 24 if unit == "d" else n
    now = datetime.now(UTC)
    rows = list(read_recent_d_calls(persona_dir, window_hours=hours, now=now))

    if not rows:
        print(f"no D calls in last {args.window}")
        return 0

    total_in = sum(r.candidates_in for r in rows)
    total_promoted = sum(r.promoted_out for r in rows)
    total_filtered = sum(r.filtered_out for r in rows)
    failures = sum(1 for r in rows if r.failure_type)
    avg_latency = sum(r.latency_ms for r in rows) // max(1, len(rows))

    print(f"D-reflection stats (last {args.window}):")
    print(f"  ticks={len(rows)}")
    print(f"  candidates_in={total_in}")
    print(f"  promoted_out={total_promoted}")
    print(f"  filtered_out={total_filtered}")
    print(f"  failures={failures}")
    print(f"  avg_latency_ms={avg_latency}")
    return 0




def _kindled_call(
    s, path: str, *, method: str = "POST", payload: dict | None = None, timeout: float = 30.0
) -> dict | None:
    """One call to the persona's bridge on the loopback address, straight to it (never through an HTTP proxy, #475).

    Returns the decoded JSON reply, or None after printing the error ("bridge returned <status>" or "could not reach bridge").
    """
    import json

    from brain.bridge.loopback import direct_request

    headers = {"Content-Type": "application/json"}
    if s.auth_token:
        headers["Authorization"] = f"Bearer {s.auth_token}"
    body = None if method == "GET" else json.dumps(payload or {}).encode("utf-8")
    try:
        status, raw = direct_request(
            method, f"http://127.0.0.1:{s.port}{path}", headers=headers, body=body, timeout=timeout
        )
    except OSError as exc:
        print(f"error: could not reach bridge: {exc}", file=sys.stderr)
        return None
    if status >= 400:
        print(f"error: bridge returned {status}: {raw.decode('utf-8', errors='replace')}", file=sys.stderr)
        return None
    return json.loads(raw)  # json-io: ok -- HTTP response from the local bridge, not a file


def _kindled_bridge_state(args: argparse.Namespace):
    """The running bridge's state for `nell kindled ...`, or None after printing the "not running" error."""
    s = state_file.read(get_persona_dir(args.persona))
    if s is None:
        print("error: bridge is not running. Start it with `nell service start`.", file=sys.stderr)
    return s


def _kindled_rotate_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell kindled rotate-key` — rotate local identity key."""
    s = _kindled_bridge_state(args)
    if s is None:
        return 1
    data = _kindled_call(s, "/kindled-link/identity/rotate")
    if data is None:
        return 1
    print(f"Key rotated. New key ID: {data['new_key_id']}")
    print(f"New fingerprint phrase: {data['fingerprint_phrase']}")
    print("Rotation notices queued for paired peers — will deliver on next tick.")
    return 0


def _kindled_my_code_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell kindled my-code` — print this persona's connect-code."""
    s = _kindled_bridge_state(args)
    if s is None:
        return 1
    data = _kindled_call(s, "/kindled-link/my-code", method="GET")
    if data is None:
        return 1
    print("Your connect-code (share it with the other person over a channel you trust):\n")
    print(data["code"])
    print(f"\nFingerprint (optional cross-check): {data['fingerprint_phrase']}")
    return 0


def _kindled_connect_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell kindled connect <code>` — pair with a peer via their code."""
    s = _kindled_bridge_state(args)
    if s is None:
        return 1
    data = _kindled_call(s, "/kindled-link/connect", payload={"code": args.code})
    if data is None:
        return 1
    print(f"Connected to {data['peer_id']} ({data['consent_state']}).")
    print(f"Relay: {data['relay_url']}")
    print("Enable Kindled-link in the Connection panel (or it stays dormant until you do).")
    return 0


def _kindled_self_test_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell kindled self-test` — run the in-process connection self-test."""
    s = _kindled_bridge_state(args)
    if s is None:
        return 1
    data = _kindled_call(s, "/kindled-link/self-test", timeout=60.0)
    if data is None:
        return 1
    for st in data.get("stages", []):
        mark = "PASS" if st["ok"] else "FAIL"
        line = f"  [{mark}] {st['name']}"
        if st.get("detail"):
            line += f" — {st['detail']}"
        print(line)
    overall = "PASS" if data.get("ok") else "FAIL"
    print(f"\nSelf-test: {overall}  (relay: {data.get('relay_url', '?')})")
    return 0 if data.get("ok") else 1


@_offers_repair
def _soul_review_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell soul review` — run autonomous soul review pass."""
    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        raise FileNotFoundError(
            f"No persona directory at {persona_dir}. Persona {args.persona!r} does not exist."
        )

    if (refused := _update_folder_or_refuse(persona_dir, args.dry_run)) is not None:
        return refused
    reads = DryRunReads.of(args.dry_run, getattr(args, "dry_reads", None), persona_dir)
    provider_name, _ = _resolve_routing(persona_dir, args, reads)
    store = MemoryStore(db_path=persona_dir / "memories.db", dry_reads=reads)
    try:
        vocabulary_access.load_read_only(persona_dir, **dry_kwargs(reads))
        refused = _engine_ready_or_refuse(persona_dir, args.dry_run)
        if refused is not None:
            return refused
        provider = get_provider(provider_name)
        if reads is not None:
            try:
                provider._usage_dry_reads = reads  # the model-call counter is read without repair in a dry run (#838 B11 Q4)
            except AttributeError:  # a slotted or frozen provider (a test double) is left as it is
                pass

        from brain.soul.review import review_pending_candidates
        from brain.soul.store import SoulStore

        soul_store = SoulStore(str(persona_dir / "crystallizations.db"), dry_reads=reads)
        try:
            report = review_pending_candidates(
                persona_dir,
                store=store,
                soul_store=soul_store,
                provider=provider,
                max_decisions=getattr(args, "max", 5),
                confidence_threshold=getattr(args, "confidence_threshold", 7),
                dry_run=args.dry_run,
            )
        finally:
            soul_store.close()
    finally:
        store.close()

    if args.dry_run:
        print("Soul review dry-run — no writes.")
    print(
        f"Soul review complete: {report.pending_at_start} pending, "
        f"{report.examined} examined, {report.accepted} accepted, "
        f"{report.rejected} rejected, {report.deferred} deferred, "
        f"{report.parse_failures} parse failures."
    )
    if report.crystallization_ids:
        print(f"  New crystallizations: {', '.join(report.crystallization_ids)}")
    return 0


def _install_kind() -> str:
    """'source' when brain/ sits inside a checkout (pyproject.toml beside it), else 'bundled'."""
    import brain

    pkg = Path(brain.__file__).resolve().parent
    return "source" if (pkg.parent / "pyproject.toml").exists() else "bundled"


def _update_handler(args: argparse.Namespace) -> int:
    from brain.update import install, overlay
    from brain.update.overlay_hook import BUNDLE_ID_FILE

    root = overlay.overlay_root()
    kind = _install_kind()
    site = install.bundle_site_dir()
    if args.status:
        state = overlay.read_state(root)
        print(json.dumps({"supported": kind == "bundled" and (site / BUNDLE_ID_FILE).is_file(),
                          "install_kind": kind, "bundle_id": overlay.current_bundle_id(),
                          **state}, indent=2))
        return 0
    try:
        if args.revert or args.rollback:
            with overlay.overlay_lock(root):
                (overlay.revert if args.revert else overlay.rollback)(root)
            print(json.dumps(overlay.read_state(root), indent=2))
            return 0
        if args.confirm:
            with overlay.overlay_lock(root):
                overlay.confirm(root, args.confirm)
            print(json.dumps(overlay.read_state(root), indent=2))
            return 0
        if kind == "source" and args.wheel is None:
            import brain

            script = Path(brain.__file__).resolve().parent.parent / "scripts" / "update.sh"
            if os.name == "nt" or not script.is_file():
                print(f"nell update: no bash updater for this install ({script})", file=sys.stderr)
                return 2
            rest = [a for a in args.script_args if a != "--"]
            bash = shutil.which("bash") or "/bin/bash"  # NixOS has no /bin/bash
            os.execv(bash, ["bash", str(script), *rest])
            return 0
        if not (args.wheel and args.requirements and args.commit):
            print("nell update: pass --wheel, --requirements and --commit "
                  "(the app or scripts/update.sh supplies them)", file=sys.stderr)
            return 2
        entry = install.apply_update(wheel=args.wheel, requirements=args.requirements,
                                     commit=args.commit, site_dir=site, root=root)
    except (install.UpdateError, overlay.OverlayBusy, OSError) as exc:
        print(f"nell update: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(entry, indent=2))
    return 0


def _paths_for_persona(persona: str) -> dict[str, Path]:
    """Build the key → path map for the given persona."""
    from brain.paths import get_cache_dir, get_log_dir
    from brain.update.overlay import overlay_root, read_state

    home = get_home()
    pd = get_persona_dir(persona)
    _overlay_root = overlay_root()
    _active = read_state(_overlay_root)["active"]
    return {
        # Global
        "home": home,
        "cache": get_cache_dir(),
        "logs": get_log_dir(),
        "personas_root": home / "personas",
        # The settings file, the only ops-settings surface, and it lives under the platformdirs
        # home — undiscoverable unless `paths` says where it is (#63).
        "tunables": home / "tunables.toml",
        # Code location (#179) — an updater must find the install, not just the data.
        # install_kind is a bare word wrapped in Path so the str()/exists() plumbing
        # below stays uniform; its "exists" is meaningless and always False.
        "install_root": Path(sys.prefix),
        "brain_package": Path(__import__("brain").__file__).resolve().parent,
        "install_kind": Path(_install_kind()),
        # Per-persona
        "persona_dir": pd,
        "bridge_json": pd / "bridge.json",
        "memories_db": pd / "memories.db",
        "hebbian_db": pd / "hebbian.db",
        "crystallizations_db": pd / "crystallizations.db",
        "soul_candidates": pd / "soul_candidates.jsonl",
        "active_conversations": pd / "active_conversations",
        "voice_template": pd / "voice.md",
        "persona_config": pd / "persona_config.json",
        "felt_time_state": pd / "felt_time_state.json",
        "d_mode": pd / "d_mode.json",
        "dreams_log": pd / "dreams.log.jsonl",
        "heartbeats_log": pd / dev_constants.HEARTBEAT_LOG_NAME,
        "forgotten_memories": pd / "forgotten_memories.jsonl",
        # #286: the user-writable overlay; overlay_active is the folder current.json
        # names (what the next start loads) or the bare word "none".
        "overlay_dir": _overlay_root,
        "overlay_active": _overlay_root / _active["dir"]
        if isinstance(_active, dict) and isinstance(_active.get("dir"), str) else Path("none"),
    }


def _print_paths(persona: str, *, json_mode: bool) -> None:
    paths = _paths_for_persona(persona)
    if json_mode:
        payload = {key: {"path": str(p), "exists": p.exists()} for key, p in paths.items()}
        print(json.dumps(payload, indent=2))
        return
    width = max(len(k) for k in paths)
    for key, p in paths.items():
        marker = "  (missing)" if key not in ("install_kind", "overlay_active") and not p.exists() else ""
        print(f"{key:<{width}}  {p}{marker}")


def _paths_handler(args: argparse.Namespace) -> int:
    if args.all:
        names = list_persona_names()
        if not names:
            print("no persona installed — run `nell init`.", file=sys.stderr)
            return 2
        for n in names:
            print(f"[ {n} ]")
            _print_paths(n, json_mode=args.json)
            print()
        return 0

    persona = _resolve_persona_or_exit(args.persona)

    if args.key:
        paths = _paths_for_persona(persona)
        if args.key not in paths:
            print(
                f"unknown key '{args.key}' — valid keys: {', '.join(sorted(paths))}",
                file=sys.stderr,
            )
            return 2
        print(str(paths[args.key]))
        return 0

    _print_paths(persona, json_mode=args.json)
    return 0


def _personas_handler(args: argparse.Namespace) -> int:
    names = list_persona_names()
    if args.json:
        rows = []
        for n in names:
            pd = get_persona_dir(n)
            st = state_file.read(pd)
            running = st is not None and state_file.bridge_liveness(st, pd) == state_file.ALIVE
            rows.append({"name": n, "bridge_running": running})
        print(json.dumps(rows, indent=2))
        return 0

    if not names:
        print("no personas installed — run `nell init` to create one.")
        return 0

    width = max(len(n) for n in names)
    print(f"{'persona':<{width}}  bridge")
    print(f"{'-' * width}  ------")
    for n in names:
        pd = get_persona_dir(n)
        st = state_file.read(pd)
        running = st is not None and state_file.bridge_liveness(st, pd) == state_file.ALIVE
        marker = "running" if running else "not running"
        print(f"{n:<{width}}  {marker}")
    return 0


def _flush_cost_series_at_exit(store: MemoryStore) -> None:
    """`nell chat --no-bridge` exit (name-recall fix S146, S164): this process
    has no lull cadence to save the cost-series samples it buffered, so it
    saves them here, in its own try and BEFORE the pass-2 exit drain (which can
    run for a while and is not wrapped), so the shared series reaches the bridge
    and later sessions whatever the drain does. Prints nothing; fail-soft."""
    try:
        from brain.memory import cost_series

        cost_series.flush(store)
    except Exception:  # noqa: BLE001 - never let a timing save break an exit
        logging.getLogger(__name__).warning("cost-series flush at exit failed", exc_info=True)
    # Name-recall fix S189: records the diagnostics append buffered while the log's
    # lock was held (same exit, same reason; the call never waits and never raises).
    try:
        from brain.memory import recall_diagnostics

        recall_diagnostics.flush_pending(
            recall_diagnostics.diagnostics_path(Path(store.db_path).parent)
        )
    except Exception:  # noqa: BLE001 - never let a diagnostics save break an exit
        logging.getLogger(__name__).warning("recall diagnostics flush at exit failed", exc_info=True)


def _drain_pass2_at_exit(persona_dir: Path) -> None:
    """`nell chat --no-bridge` exit-drain (S78/S80): this process has no
    later lull to wait for (S78 — the round-3 fix's throttle-gated
    `drain_pending()` call was found INERT here by round-4's cold red-team,
    since `respond()` re-stamps the exact anchor the throttle gate reads),
    so this calls the new no-lull entrypoint directly instead: takes the
    cross-process drain lock, drains with no `should_pause` (S78) but a
    bounded `time_budget_s` and CLI progress output (S80 — closes round-6's
    MAJOR: an unbounded exit-drain could hang the terminal for hours on a
    near-cap backlog with zero feedback). Anything left when the budget
    trips stays in the durable, persisted queue (S64) for the next bridge.
    """
    from brain.chat import pass2_queue

    def _print_progress(done: int, total: int) -> None:
        print(f"pass-2: {done} of {total} done")

    from brain.bridge.cli_throttle import ThrottleDeferred

    try:
        pass2_queue.drain_all_locked(
            persona_dir,
            on_progress=_print_progress,
            time_budget_s=dev_constants.PASS2_NOBRIDGE_DRAIN_BUDGET_S,
        )
    except (ThrottleDeferred, OSError) as exc:  # json-io: ok -- #838 2.3, B72: the queue fault is reported; the exit goes on
        # #473: a refused call ("not now", e.g. an expired login) leaves the rest queued for a later drain. So does a queue
        # that cannot be saved: an item that cannot be taken out must not run again here.
        print(f"pass-2: stopped early ({exc}); the rest stays queued")


def _start_floor_bootstrap_for_direct_chat(persona_dir: Path, *, blocking: bool) -> None:
    """`nell chat --no-bridge` session start (name-recall fix S85 revised, S91):
    compute the COSINE bootstrap floor ONCE for this process, off the per-turn
    path (recall only peeks the caches; there is no supervisor here to run the
    retry job, so the rerank floor is computed on first need and a failed
    bootstrap retried on each message, both in the background: `respond()`).

    The interactive REPL starts it on a daemon thread so the prompt appears at
    once (its first turn may be keyword-only if the thread is still running);
    the one-shot form (`blocking`) computes before its single turn, because
    that turn is the only one there will be. Fail-soft: never blocks or breaks
    the chat."""
    try:
        from brain.bridge import cli_throttle
        from brain.memory import floor_startup

        floor_startup.set_activity_marker_provider(cli_throttle.chat_activity_marker)
        # S201: this process has no lull cadence, so a turn that would rerank with no usable memory model
        # measures it in the background (the REPL only: the one-shot form's single turn takes the
        # cosine path and the process ends, a thread would be cut off mid-measurement).
        floor_startup.enable_background_ram_figure(None if blocking else persona_dir)
        if blocking:
            floor_startup.compute_missing_floors(
                persona_dir, activity_marker=cli_throttle.chat_activity_marker
            )
        else:
            floor_startup.start_background(
                persona_dir,
                activity_marker=cli_throttle.chat_activity_marker,
                name="floor-bootstrap-direct-chat",
            )
    except Exception as exc:  # noqa: BLE001 — never break the chat
        print(f"note: floor bootstrap not started ({exc})", file=sys.stderr)


def _chat_direct_mode(args: argparse.Namespace) -> int:
    """Dispatch `nell chat` to the chat engine (in-process, no bridge).

    One-shot mode (message provided): `nell chat --persona X "message"`
    Interactive REPL mode: `nell chat --persona X`

    The REPL keeps a single SessionState across turns.  On exit (EOF / 'exit' /
    'quit') it flushes the conversation through the ingest pipeline best-effort
    and prints a summary.
    """
    from brain.chat.engine import respond
    from brain.chat.session import create_session
    from brain.ingest.pipeline import close_session, extract_session_snapshot
    from brain.memory import floor_startup

    # #203: default exit is a NON-destructive snapshot (matches the GUI, which
    # only ever calls /sessions/snapshot). close_session archives the whole
    # buffer and then deletes it, which starves cascade-compaction and
    # rollover of a buffer to work on. --close opts in.
    flush_session = close_session if getattr(args, "close", False) else extract_session_snapshot

    persona_dir = get_persona_dir(args.persona)
    if not persona_dir.exists():
        raise FileNotFoundError(
            f"No persona directory at {persona_dir}. "
            "If you're porting existing OG NellBrain data, run `nell migrate "
            f"--input /path/to/og/data --install-as {args.persona}`. "
            f"Otherwise create {persona_dir} manually to start a fresh persona."
        )

    if (refused := _update_folder_or_refuse(persona_dir, False)) is not None:
        return refused
    provider_name, _ = _resolve_routing(persona_dir, args)

    one_shot = bool(getattr(args, "message", None))
    if one_shot:
        # Synchronous: it finishes before the store opens, so nothing overlaps it.
        _start_floor_bootstrap_for_direct_chat(persona_dir, blocking=True)

    store = MemoryStore(db_path=persona_dir / "memories.db")
    try:
        if not one_shot:
            # The REPL's bootstrap runs on a thread that opens memories.db itself and runs the
            # schema script. Start it only now that the main thread has created and
            # integrity-checked the file, so the two never create the file and schema at once
            # (#414).
            _start_floor_bootstrap_for_direct_chat(persona_dir, blocking=False)
        vocabulary_access.load_read_only(persona_dir)
        refused = _engine_ready_or_refuse(persona_dir, False)  # no dry run here, but the rebuild step can still refuse (1 or 2)
        if refused is not None:
            return refused
        hebbian = HebbianMatrix(db_path=persona_dir / "hebbian.db")
        try:
            provider = get_provider(provider_name)

            # One-shot mode
            message = getattr(args, "message", None)
            if message:
                try:
                    result = respond(
                        persona_dir,
                        message,
                        store=store,
                        hebbian=hebbian,
                        provider=provider,
                    )
                except BaseException:
                    # A failed turn still saves the timings it buffered (S164).
                    _flush_cost_series_at_exit(store)
                    raise
                print(result.content)
                _drain_emotion_engine(persona_dir)  # the reply is printed: fold what it queued
                # Flush conversation through ingest pipeline (best-effort).
                # Mirrors the REPL's finally block — without this, every
                # one-shot reply orphans its buffer file and no memories
                # ever commit (live-exercise 2026-04-27 surfaced the bug).
                try:
                    flush_session(
                        persona_dir,
                        result.session_id,
                        store=store,
                        hebbian=hebbian,
                        provider=provider,
                    )
                except Exception as exc:  # noqa: BLE001
                    import warnings

                    warnings.warn(
                        f"Session ingest flush failed: {exc}",
                        RuntimeWarning,
                        stacklevel=1,
                    )
                _flush_cost_series_at_exit(store)
                _drain_pass2_at_exit(persona_dir)
                _drain_emotion_engine(persona_dir)  # the pass-2 drain can queue changes of its own
                return 0

            # Interactive REPL mode
            session = create_session(args.persona)
            total_tool_calls = 0
            try:
                while True:
                    try:
                        user_input = input("> ")
                    except EOFError:
                        break
                    user_input = user_input.strip()
                    if user_input.lower() in ("exit", "quit"):
                        break
                    if not user_input:
                        continue
                    vocabulary_access.start_turn(persona_dir)  # a new turn: ask the bridge again after a timeout (#803 step 9)
                    result = respond(
                        persona_dir,
                        user_input,
                        store=store,
                        hebbian=hebbian,
                        provider=provider,
                        session=session,
                    )
                    print(result.content)
                    print()
                    _drain_emotion_engine(persona_dir)  # after each reply
                    total_tool_calls += len(result.tool_invocations)
                    # S210: the reply is finished and printed; only now may the RAM
                    # ladder (S220) a flagged turn asked for start (its sample never spans a reply, S218).
                    floor_startup.start_requested_ram_figure()
            finally:
                # Accepted edge (#803 step 9): this exit save does not call `vocabulary_access.start_turn`, so it keeps the last turn's
                # skip flag. If the bridge timed out in that turn, the new feeling names this save checks are discarded (the
                # read-only file path). The exit save is the end of that turn, and the flag clears only at the start of a turn.
                # Flush conversation through ingest pipeline (best-effort)
                try:
                    flush_session(
                        persona_dir,
                        session.session_id,
                        store=store,
                        hebbian=hebbian,
                        provider=provider,
                    )
                except Exception as exc:  # noqa: BLE001
                    import warnings

                    warnings.warn(
                        f"Session ingest flush failed: {exc}",
                        RuntimeWarning,
                        stacklevel=1,
                    )
                _flush_cost_series_at_exit(store)
                _drain_pass2_at_exit(persona_dir)
                _drain_emotion_engine(persona_dir)  # after the pass-2 drain
                # Summary
                print(
                    f"\nSession ended. {session.turns} turn(s), "
                    f"{total_tool_calls} tool call(s) used."
                )
        finally:
            hebbian.close()
    finally:
        store.close()

    return 0


def _chat_via_bridge(args: argparse.Namespace, persona_dir: Path, *, readiness=None) -> int:
    """Chat with a persona via the bridge daemon's WebSocket streaming API.

    `readiness` (BridgeReadiness): the verified port + auth_token captured
    by `_chat_handler` from cmd_start's out= dict. Using this instead of
    re-reading state_file closes the race window where state_file could
    rotate or the bridge could die between /health verification and our
    read. Falls back to state_file for legacy callers (e.g. tests that
    instantiate this directly).
    """
    import json
    import sys as _sys
    import time as _time

    import httpx
    from websockets.exceptions import InvalidStatus

    from brain.bridge import state_file
    from brain.bridge.loopback import direct_ws_connect as connect  # never through a proxy (#475)

    if readiness is not None:
        port = readiness.port
        auth_token = readiness.auth_token
    else:
        s = state_file.read(persona_dir)
        port = s.port
        auth_token = s.auth_token
    base = f"http://127.0.0.1:{port}"
    # H-C: read the bridge's ephemeral auth token from bridge.json and
    # send it on every HTTP/WS request. None when running against a
    # legacy/dev bridge with auth disabled.
    http_headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else {}
    # WS auth is via Sec-WebSocket-Protocol: bearer, <token> — the only
    # auth path the server accepts. Same fix as cmd_tail (audit-2 I-1).
    ws_subprotocols = ["bearer", auth_token] if auth_token else None

    sid_arg = getattr(args, "session", None)
    if sid_arg:
        sid = sid_arg
    else:
        sid = httpx.post(
            f"{base}/session/new",
            json={"client": "cli"},
            headers=http_headers,
            trust_env=False,  # the loopback bridge is never reached through a proxy (#475)
        ).json()["session_id"]

    print(f"chat session {sid} (Ctrl-D to exit)")
    while True:
        try:
            line = input("you: ").strip()
        except EOFError:
            break
        if not line:
            continue
        # WS connect with retry-with-backoff. Defends against a transient
        # port-binding window after auto-spawn — uvicorn's port may close
        # and reopen during the bind handshake. Three attempts, 200ms
        # apart. ConnectionRefusedError is the typical symptom.
        ws_cm = None
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                ws_cm = connect(
                    f"ws://127.0.0.1:{port}/stream/{sid}",
                    subprotocols=ws_subprotocols,
                )
                break
            except (ConnectionRefusedError, OSError, InvalidStatus) as exc:
                last_exc = exc
                if attempt < 2:
                    _time.sleep(0.2)
        if ws_cm is None:
            print(
                f"\n[error: could not connect to bridge after 3 attempts: "
                f"{last_exc.__class__.__name__}: {last_exc}]",
                file=_sys.stderr,
            )
            return 1
        with ws_cm as ws:
            ws.send(json.dumps({"message": line}))
            print(f"{args.persona}: ", end="", flush=True)
            while True:
                msg = json.loads(ws.recv())
                if msg.get("type") == "reply_chunk":
                    print(msg["text"], end="", flush=True)
                elif msg.get("type") == "done":
                    print()
                    break
                elif msg.get("type") == "error":
                    print(
                        f"\n[error: {msg.get('detail', msg.get('code'))}]",
                        file=_sys.stderr,
                    )
                    return 1
    # /sessions/close runs the full ingest pipeline (extract via Claude CLI,
    # commit memories, dedupe, soul candidates). On long sessions this can
    # take 30s+. Default httpx timeout (5s) reliably trips. 120s leaves
    # plenty of headroom; if the server is slower than that, the bridge
    # has bigger problems than this client missing.
    try:
        httpx.post(
            f"{base}/sessions/close",
            json={"session_id": sid},
            headers=http_headers,
            timeout=120.0,
            trust_env=False,  # never through a proxy (#475)
        )
    except (httpx.TimeoutException, httpx.HTTPError) as exc:
        # Bridge keeps running; ingest may still complete server-side. We
        # don't surface as an error to the user since the chat itself
        # succeeded — but flag it so they know.
        print(
            f"\n[note: session close call timed out ({exc.__class__.__name__}); "
            f"ingest may complete in the background]",
            file=_sys.stderr,
        )
    return 0


def _chat_handler(args: argparse.Namespace) -> int:
    """Dispatch `nell chat` — auto-spawns bridge unless --no-bridge is set."""
    # Note: auto-spawn imports brain.bridge.daemon directly; it does
    # NOT shell out to `nell supervisor`, so this path is unaffected
    # by CLI surface changes.
    from brain.bridge import daemon, state_file
    from brain.paths import get_persona_dir

    persona_dir = get_persona_dir(args.persona)
    if args.no_bridge:
        # #854: the job that compares learned patterns is the bridge's, so none runs here. They stay unchecked until a
        # bridge runs.
        return _chat_direct_mode(args)

    # Bug B (2026-05-05 audit-3): we capture cmd_start's verified
    # BridgeReadiness via the out= dict pattern. _chat_via_bridge then
    # uses that directly instead of re-reading state_file — eliminates
    # the race where state_file could rotate or the bridge could die
    # between /health verification and the caller's read.
    readiness_out: dict = {}
    if not state_file.is_running(persona_dir):
        if args.bridge_only:
            print("bridge not running (--bridge-only set)", file=sys.stderr)
            return 1

        # Auto-spawn
        class _StartArgs:
            persona = args.persona
            idle_shutdown = 30
            client_origin = "cli"
            attach = True  # a bridge that appears after the check above is refused, never stopped for a rebuild (S107)

        rc = daemon.cmd_start(_StartArgs(), out=readiness_out)
        if rc != 0:
            return rc
    else:
        # Bridge already running — capture its readiness so the chat REPL
        # uses the same handoff-not-re-read path. cmd_start populates the
        # readiness even when returning 2 (already-running) for this case.
        class _NoOpStartArgs:
            persona = args.persona
            idle_shutdown = 30
            client_origin = "cli"
            attach = True  # a start over a running bridge only fetches its readiness: never stops it for a rebuild (S107)

        daemon.cmd_start(_NoOpStartArgs(), out=readiness_out)

    return _chat_via_bridge(args, persona_dir, readiness=readiness_out.get("readiness"))


def _prompt(question: str, default: str | None = None) -> str:
    """Interactive prompt with optional default. EOFError → default or "".

    Test seam: monkeypatched in unit tests via input() since this calls it
    directly. Behavior is intentionally minimal — no readline, no
    coloring; the wizard is short.
    """
    suffix = f" [{default}]" if default is not None else ""
    try:
        raw = input(f"{question}{suffix}: ").strip()
    except EOFError:
        return default if default is not None else ""
    return raw if raw else (default if default is not None else "")


def _prompt_yes_no(question: str, default: bool = False) -> bool:
    suffix = "Y/n" if default else "y/N"
    raw = _prompt(f"{question} [{suffix}]").lower()
    if not raw:
        return default
    return raw in {"y", "yes"}


def _prompt_choice(label: str, choices: list[str], default: str, help: str = "") -> str:
    """Interactive prompt restricted to an allowlist of choices.

    Loops until a valid choice is entered. EOFError (non-interactive)
    returns the default without looping. `help` is printed before the
    prompt when non-empty.
    """
    while True:
        if help:
            print(help)
        raw = _prompt(f"{label} [{'/'.join(choices)}]", default=default)
        if raw in choices:
            return raw
        print(f"  (must be one of: {', '.join(choices)})", file=sys.stderr)


def _prompt_model(current: str, help: str = "") -> str:
    """Interactive model prompt: a word or a full model id; loops until valid.

    Blank (or EOF) returns "": the model setting is left as it is. ``current`` is the id the chat job runs now,
    shown so the user knows what blank keeps.
    """
    from brain.bridge.model_tier import MODEL_ID_RULE, is_valid_model

    while True:
        if help:
            print(help)
        raw = _prompt(f"model [sonnet/opus/haiku or a full id; blank keeps {current}]")
        if not raw or is_valid_model(raw):
            return raw
        print(f"  ({MODEL_ID_RULE})", file=sys.stderr)


def _model_arg(value: str) -> str:
    """argparse type for --model: a word or a full model id (syntax only, no Claude CLI call)."""
    from brain.bridge.model_tier import MODEL_ID_RULE, is_valid_model

    if not is_valid_model(value):
        raise argparse.ArgumentTypeError(f"{value!r} is not a valid model: {MODEL_ID_RULE}")
    return value


def _init_handler(args: argparse.Namespace) -> int:
    """Set up a new persona — interactive wizard or flag-driven.

    Three things this command guarantees:
      1. <KINDLED_HOME>/personas/<name>/ exists
      2. persona_config.json is written with user_name set (closes Bug A
         attribution drift — extractor needs to know who the user is)
      3. voice.md is written from the chosen template (or absent, in
         which case the framework's DEFAULT_VOICE_TEMPLATE applies)

    Optionally migrates OG NellBrain data when --migrate-from is given.

    Non-interactive when all required flags are supplied; otherwise
    prompts for what's missing.
    """
    persona = args.persona
    user_name = args.user_name
    user_pronouns = getattr(args, "user_pronouns", None)
    migrate_from = args.migrate_from
    voice_template = args.voice_template
    force = bool(getattr(args, "force", False))
    model = getattr(args, "model", None)

    # ----- interactive fill-in for missing flags -----
    if not persona:
        while True:
            persona = _prompt(
                "persona name (e.g. 'nell', 'siren', 'mira') — yours to choose",
                default=None,
            )
            if persona:
                break
            print("persona name is required — please enter a name", file=sys.stderr)
    try:
        validate_persona_name(persona)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    _run_model_migration()  # a saved per-persona model moves into the install-wide setting before anything changes it

    if user_name is None:  # explicit empty string allowed (means "leave unset")
        user_name = (
            _prompt(
                "your name (the human's — used so the brain knows who's talking to her)",
                default="",
            )
            or None
        )

    if migrate_from is None and not getattr(args, "fresh", False):
        if _prompt_yes_no("migrate from OG NellBrain data?", default=False):
            migrate_from = _prompt("path to OG data dir") or None
            if not migrate_from:
                print("no path given — skipping migration", file=sys.stderr)

    if voice_template is None:
        print()
        print("voice template options:")
        for key, desc in VOICE_TEMPLATES.items():
            print(f"  {key}: {desc}")
        voice_template = _prompt("voice template", default="default")
    voice_template = current_voice_template_name(voice_template)
    if voice_template not in VOICE_TEMPLATES:
        print(
            f"error: unknown voice template {voice_template!r} — must be "
            f"one of {sorted(VOICE_TEMPLATES.keys())}",
            file=sys.stderr,
        )
        return 1

    if model is None:
        from brain.bridge.model_tier import TIER_INTERACTIVE_CHAT, model_for_tier

        print()
        model = _prompt_model(
            current=model_for_tier(TIER_INTERACTIVE_CHAT),
            help=(
                "  sonnet — fast, smart, ~$3 per million input tokens (recommended)\n"
                "  opus   — smartest, ~$15 per million input tokens (best for deep writing)\n"
                "  haiku  — fastest, cheapest, less capable\n"
                "  or a full model id (a full id starts with claude-; it is checked when first used)\n"
                "  This setting is shared by every persona on this install."
            ),
        )

    persona_dir = get_persona_dir(persona)

    # ----- guard against clobbering an existing persona -----
    if persona_dir.exists() and any(persona_dir.iterdir()) and not force:
        if migrate_from:
            print(
                f"persona '{persona}' already exists at {persona_dir}.\n"
                f"to re-migrate over an existing persona, run:\n"
                f"  uv run nell migrate --input {migrate_from} "
                f"--install-as {persona} --force",
                file=sys.stderr,
            )
            return 1
        # Fresh-init over existing persona — refuse unless --force; we
        # don't want a wizard run to accidentally overwrite a live
        # voice.md or persona_config.
        print(
            f"persona '{persona}' already exists at {persona_dir}.\n"
            f"re-run with --force to overwrite the persona_config.json + "
            f"voice.md (existing memories/soul/etc are preserved).",
            file=sys.stderr,
        )
        return 1

    # ----- migration path -----
    if migrate_from:
        from brain.migrator.cli import MigrateArgs, run_migrate

        try:
            run_migrate(
                MigrateArgs(
                    input_dir=Path(migrate_from).expanduser(),
                    output_dir=None,
                    install_as=persona,
                    force=force,
                )
            )
        except Exception as exc:  # noqa: BLE001 — migration failure is operator-actionable
            print(f"migration failed: {exc}", file=sys.stderr)
            return 1

    # ----- always: write persona_config + voice.md -----
    persona_dir.mkdir(parents=True, exist_ok=True)
    config_path = write_persona_config(persona_dir, user_name=user_name, user_pronouns=user_pronouns)
    voice_path = install_voice_template(persona_dir, voice_template)

    from brain import app_config as _app_config
    _app_config.write_if_missing(persona)

    print()
    # Keep CLI status text encodable on Windows' legacy cp1252 consoles.
    # GitHub Actions Windows caught this: a leading "✓" raised
    # UnicodeEncodeError during bundled `nell init` smoke.
    print(f"OK persona '{persona}' ready at {persona_dir}")
    print(f"  - {config_path.name}: user_name={user_name!r}, user_pronouns={user_pronouns!r}")
    model_saved = True
    if model:
        model_saved = _init_save_model(model)
    if voice_path is not None:
        print(f"  - {voice_path.name}: copied from '{voice_template}' template")
        if voice_template == "example":
            print("    edit it before chatting: replace the example identity content with your own")
    else:
        print("  - voice.md: not written; framework's DEFAULT_VOICE_TEMPLATE applies on first chat")
    if migrate_from:
        print(f"  - migrated from {migrate_from}")
    print()
    print(f"next: uv run nell chat --persona {persona}")
    return 0 if model_saved else 1


def _init_save_model(model: str) -> bool:
    """`nell init --model`: write the install-wide chat model setting (no Claude call, so a full id is checked when
    first used). The pick is written as the entry's value: a word as the id it means, a full id exactly as given (nothing
    is written when the value already equals it). False after printing why when the settings file could not be changed."""
    from brain.bridge.model_tier import TIER_INTERACTIVE_CHAT, model_for_tier, set_job_models
    from brain.tunables import TunablesWriteError

    try:
        set_job_models({TIER_INTERACTIVE_CHAT: model})
    except TunablesWriteError as exc:
        print(f"error: the model setting could not be saved: {exc}", file=sys.stderr)
        return False
    print(f"  - chat model for this install: {model_for_tier(TIER_INTERACTIVE_CHAT)} (shared by every persona)")
    return True


def _model_tier_arg(value: str) -> str:
    """argparse type for a job name: the job's name with dashes or underscores (``background-generative``)."""
    from brain.bridge.model_tier import CLAUDE_TIERS

    name = value.replace("_", "-")
    if name not in CLAUDE_TIERS:
        raise argparse.ArgumentTypeError(f"{value!r} is not a job: choose one of {', '.join(CLAUDE_TIERS)}")
    return name


def _model_show_handler(args: argparse.Namespace) -> int:
    """Read-only: the model each job is configured with, whether that is the shipped default or the user's setting."""
    from brain.bridge.model_tier import (
        CLAUDE_TIERS,
        configured_job_models,
        model_for_tier,
        shipped_default,
        unusable_setting_text,
    )

    configured = configured_job_models()
    print("models by job (job: model, shipped default or your setting); one setting for every persona on this install:")
    for tier in CLAUDE_TIERS:
        default = shipped_default(tier)
        source = "your setting" if configured[tier] != default else "shipped default"
        line = f"  {tier}: {configured[tier]} ({source})"
        running = model_for_tier(tier)
        if running != configured[tier]:
            line += f"; running {running} now, because Claude rejected {configured[tier]}"
        print(line)
        invalid = unusable_setting_text(tier)
        if invalid is not None:
            print(
                f"warning: the setting {invalid!r} for {tier} in tunables.toml is not a usable model, so "
                f"{default} is used instead"
            )
    print("this shows the saved settings; runtime fallbacks appear in the app (connection panel)")
    from brain.model_migration import pending_legacy
    from brain.paths import get_home
    from brain.tunables_migration import LEGACY_FILE_NAME

    if (get_home() / LEGACY_FILE_NAME).exists():
        print(
            f"note: an old {LEGACY_FILE_NAME} is still in the data folder. Its settings are moved into tunables.toml the "
            "next time a kindled's brain starts. Some `nell` commands do it earlier."
        )
    if pending_legacy():
        print(
            "note: a kindled still holds a model from before this setting was shared. It is moved into the shared "
            "setting the next time that kindled's brain starts, if the setting is still at its standard value. Some "
            "`nell` commands do it earlier."
        )
    return 0


def _run_model_migration() -> bool:
    """Bring older settings forward before anything is changed (each step is a no-op once done). The old JSON settings fold
    is all-or-nothing from here (this command registers only the keys it imported, so the bridge finishes a fold it
    cannot). True while the model move's decision is still owed."""
    from brain.model_migration import migrate_persona_models
    from brain.paths import get_home
    from brain.tunables import sync_file
    from brain.tunables_migration import migrate_legacy_json

    migrate_legacy_json(get_home(), complete_registry=False)
    sync_file()  # a model setting nobody changed is at today's default when the decision compares it
    return migrate_persona_models(get_home(), None)


def _model_write(updates: dict[str, str | None]) -> dict[str, str] | None:
    """Run the migrations, then ``set_job_models``. The ids written (empty when nothing changed), or None (after
    printing why, exit non-zero) when the file cannot be changed."""
    from brain.bridge.model_tier import set_job_models
    from brain.tunables import TunablesWriteError

    _run_model_migration()
    try:
        return set_job_models(updates)
    except TunablesWriteError as exc:
        from brain import tunables

        print(f"error: the model setting could not be saved: {exc} (file: {tunables._file_path()})", file=sys.stderr)
        return None
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return None


def _model_set_tier_handler(args: argparse.Namespace) -> int:
    """Syntax-only: no Claude CLI call. A model Claude rejects shows up in the bridge log and in the app."""
    from brain.bridge.model_tier import (
        MODEL_ID_RULE,
        is_valid_model,
        model_for_tier,
        shipped_default,
    )

    if not is_valid_model(args.model):
        print(f"error: {args.model!r} is not a valid model: {MODEL_ID_RULE}", file=sys.stderr)
        return 1
    written = _model_write({args.tier: args.model})
    if written is None:
        return 1
    running = model_for_tier(args.tier)
    is_default = running == shipped_default(args.tier)
    if args.tier in written:
        print(f"{args.tier} now uses {running} ({'the shipped default' if is_default else 'checked when first used'})")
    else:
        print(f"{args.tier} already uses {running}" + (", which is already the default" if is_default else ""))
    return 0


def _model_set_handler(args: argparse.Namespace) -> int:
    """`nell model set <model>`: set the chat model with the picker's rules and the picker's save-time check.

    A word (sonnet, opus, haiku) or a full ``claude-`` id (64 cap). The setting is install-wide: it is written to
    the settings file directly (no bridge round trip: every bridge reads the file on every call), after the same
    one-call check the picker runs on a newly chosen id (``brain.bridge.server._apply_chat_model`` is the one
    implementation of both).
    """
    import asyncio

    from brain.bridge import server as server_mod
    from brain.bridge.model_tier import (
        MODEL_ID_RULE,
        TIER_INTERACTIVE_CHAT,
        is_valid_model,
        setting_would_change,
    )

    if not is_valid_model(args.model):
        print(f"error: {args.model!r} is not a valid model: {MODEL_ID_RULE}", file=sys.stderr)
        return 1
    _run_model_migration()
    # Judged on what the settings file holds, not on the model that runs now: a file holding a rejected or unusable id runs
    # the shipped default, and picking that default is still a change.
    unchanged = not setting_would_change(TIER_INTERACTIVE_CHAT, args.model)
    status, body = asyncio.run(server_mod._apply_chat_model(args.model, check=True, lock=asyncio.Lock()))
    return _model_set_report(args.model, status, body, unchanged=unchanged)


def _model_set_report(model: str, status: int, body: dict, *, unchanged: bool = False) -> int:
    from brain.bridge.model_tier import MODEL_ID_RULE, TIER_INTERACTIVE_CHAT, shipped_default

    if status != 200:
        if status == 400 and body.get("error") == "model_unavailable":
            print(
                f'error: Claude rejected the model "{model}". It may not exist, or your account may not have '
                "access to it. Nothing was changed.",
                file=sys.stderr,
            )
        elif status == 400 and body.get("error") == "unknown_model":
            print(f"error: {model!r} is not a valid model: {MODEL_ID_RULE}", file=sys.stderr)
        else:
            from brain import tunables

            detail = body.get("detail", body.get("error", body))
            print(f"error: the model setting could not be saved: {detail} (file: {tunables._file_path()})", file=sys.stderr)
        return 1
    effective = body.get("model")
    if body.get("checked") is False:
        print(
            f"chat model is now {effective}. Couldn't check it right now, so it was saved unchecked; "
            "any problem will show in the app and the bridge log."
        )
    elif body.get("checked") is True:
        print(f"chat model is now {effective} (checked with Claude).")
    elif unchanged and effective == shipped_default(TIER_INTERACTIVE_CHAT):
        print(f"chat model is already the default ({effective}).")
    elif unchanged:
        print(f"chat model is already {effective}.")
    else:
        print(f"chat model is now {effective}.")
    print("this is the setting for every persona on this install; running bridges use it from their next call.")
    return 0


def _model_clear_tier_handler(args: argparse.Namespace) -> int:
    from brain.bridge.model_tier import model_for_tier

    if _model_write({args.tier: None}) is None:
        return 1
    print(f"{args.tier} uses its shipped default again ({model_for_tier(args.tier)})")
    return 0


class _VersionAction(argparse.Action):
    """`nell --version`. Stdout stays the one line it has always been, because copies of `scripts/update.sh` already out
    there check it word for word; the build (#594) goes to stderr."""

    def __call__(self, parser, namespace, values, option_string=None):
        from brain import build_identity

        print(f"companion-emergence {__version__}")
        print(f"build: {build_identity.current()}", file=sys.stderr)
        parser.exit()


def _build_parser() -> argparse.ArgumentParser:
    """Construct the top-level argparse parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="nell",
        description=("companion-emergence — CLI for building emotionally aware AI companions"),
    )
    parser.add_argument(
        "--version",
        action=_VersionAction,
        nargs=0,
        help="show the version (and, on stderr, the build) and exit",
    )
    subparsers = parser.add_subparsers(dest="command", title="subcommands")

    # nell init — interactive setup wizard for new personas (both fresh and
    # OG-migration paths). Closes the user-experience gap where forkers
    # had to hand-edit persona_config.json + voice.md.
    init_sub = subparsers.add_parser(
        "init",
        help="Set up a new persona (interactive wizard, with non-interactive flags).",
    )
    init_sub.add_argument(
        "--persona",
        default=None,
        help="Persona name. Prompts if omitted.",
    )
    init_sub.add_argument(
        "--user-name",
        default=None,
        help=(
            "Your name (the human's). Used by the ingest extractor so the "
            "brain doesn't conflate you with historical figures referenced "
            "in soul context. Prompts if omitted; pass empty string ('') "
            "to leave unset."
        ),
    )
    init_sub.add_argument(
        "--user-pronouns",
        default=None,
        choices=["she/her", "he/him", "they/them"],
        help=(
            "How the Kindled refers to you in its inner life "
            "(she/her, he/him, they/them). Defaults to they/them until set."
        ),
    )
    src_group = init_sub.add_mutually_exclusive_group()
    src_group.add_argument(
        "--migrate-from",
        default=None,
        help="Path to OG NellBrain data dir to migrate from. Prompts if omitted.",
    )
    src_group.add_argument(
        "--fresh",
        action="store_true",
        help="Skip the migrate prompt — start from a clean persona dir.",
    )
    init_sub.add_argument(
        "--voice-template",
        default=None,
        type=current_voice_template_name,  # runs before the choices check, so a former name is accepted
        choices=sorted(VOICE_TEMPLATES.keys()),
        help="Voice.md starter. Prompts if omitted.",
    )
    init_sub.add_argument(
        "--model",
        default=None,
        type=_model_arg,
        help=(
            "Claude model for the chat (a setting shared by every persona on this install): sonnet, opus, haiku "
            "or a full model id that starts with claude-. A full id is not checked now; it is checked when first "
            "used. Omitted or blank keeps the current setting. Prompts if omitted and running interactively."
        ),
    )
    init_sub.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing persona's persona_config.json + voice.md.",
    )
    init_sub.set_defaults(func=_init_handler)

    status_sub = subparsers.add_parser(
        "status",
        help="Show local persona, memory, and bridge status without contacting providers.",
    )
    status_sub.add_argument(
        "--persona",
        default=None,
        help="Persona name to inspect. If omitted and exactly one is installed, that one is used.",
    )
    status_sub.set_defaults(func=_status_handler)

    usage_sub = subparsers.add_parser(
        "usage",
        help="Show background model calls per day (today and the 13 days before), by job, model and persona.",
    )
    usage_sub.add_argument("--hours", action="store_true", help="Also show today's hourly totals.")
    usage_sub.set_defaults(func=_usage_handler)

    memory_sub = subparsers.add_parser(
        "memory",
        help="Inspect local persona memories safely.",
    )
    memory_actions = memory_sub.add_subparsers(dest="action", required=True)

    memory_list = memory_actions.add_parser("list", help="List recent active memories.")
    memory_list.add_argument(
        "--persona",
        default=None,
        help="Persona name. If omitted and exactly one is installed, that one is used.",
    )
    memory_list.add_argument(
        "--limit",
        type=_positive_int,
        default=20,
        help="Maximum active memories to show (default 20).",
    )
    memory_list.set_defaults(func=_memory_list_handler)

    memory_search = memory_actions.add_parser("search", help="Search active memories by text.")
    memory_search.add_argument("query", help="Non-empty text to search for.")
    memory_search.add_argument(
        "--persona",
        default=None,
        help="Persona name. If omitted and exactly one is installed, that one is used.",
    )
    memory_search.add_argument(
        "--limit",
        type=_positive_int,
        default=20,
        help="Maximum matching memories to show (default 20).",
    )
    memory_search.set_defaults(func=_memory_search_handler)

    memory_show = memory_actions.add_parser("show", help="Show one full memory by id.")
    memory_show.add_argument("memory_id", help="Memory UUID to inspect.")
    memory_show.add_argument(
        "--persona",
        default=None,
        help="Persona name. If omitted and exactly one is installed, that one is used.",
    )
    memory_show.set_defaults(func=_memory_show_handler)

    # nell memory backfill-extraction — #523: re-extract conversation text the old extraction cut never
    # showed the extractor. See _memory_backfill_extraction_handler's docstring.
    memory_backfill = memory_actions.add_parser(
        "backfill-extraction",
        help=(
            "Re-extract conversation text that older versions never extracted (the starts of long stretches; "
            "--all for everything). Runs one chunk at a time during lulls; resumable; --dry-run to see the size first; "
            "prints the number of model calls and starts only with --yes."
        ),
    )
    memory_backfill.add_argument(
        "--persona",
        default=None,
        help="Persona name. If omitted and exactly one is installed, that one is used.",
    )
    memory_backfill.add_argument(
        "--all",
        action="store_true",
        help="Re-extract everything archived, not only the lost starts (more calls; no soul candidates).",
    )
    memory_backfill.add_argument(
        "--restart",
        action="store_true",
        help="Discard the existing plan and plan afresh (the cutoff is recomputed; done targets are extracted again).",
    )
    memory_backfill.add_argument(
        "--yes",
        action="store_true",
        help="Confirm the model calls the plan will make; without it the command prints the count and does not start.",
    )
    backfill_action = memory_backfill.add_mutually_exclusive_group()
    backfill_action.add_argument(
        "--dry-run", action="store_true", help="Print what each mode would extract; write nothing, call no model."
    )
    backfill_action.add_argument(
        "--background", action="store_true", help="Arm the plan for the bridge, which runs it during lulls, and return."
    )
    backfill_action.add_argument("--status", action="store_true", help="Print the plan's state and counters.")
    backfill_action.add_argument("--stop", action="store_true", help="Stop the plan; progress is kept.")
    memory_backfill.set_defaults(func=_memory_backfill_extraction_handler)

    # nell embed backfill — F1 #259 increment 6: the manual one-go backfill
    # CLI (spec §5b / S12), the operator escape hatch for the idle-gated
    # embedding backfill. See _embed_backfill_handler's docstring for the
    # bridge-stopped-vs-live flag-4 resolution.
    embed_sub = subparsers.add_parser(
        "embed",
        help="Embedding-backfill commands (F1 #259).",
    )
    embed_actions = embed_sub.add_subparsers(dest="action", required=True)

    embed_backfill = embed_actions.add_parser(
        "backfill",
        help=(
            "Drain the embedding backfill to completion in one pass, with a "
            "live progress ticker. Operator-initiated escape hatch — runs "
            "flat-out (no idle gate). Cleanest run is with the bridge "
            "STOPPED first (`nell supervisor stop --persona <name>`); it "
            "rebuilds its warm vector matrix lazily on next start. Running "
            "it while the bridge is LIVE also works, but the newly-written "
            "vectors only become recall-visible after the next bridge "
            "restart (no live matrix-rebuild signal in this build)."
        ),
    )
    embed_backfill.add_argument(
        "--persona",
        default=None,
        help="Persona name. If omitted and exactly one is installed, that one is used.",
    )
    embed_backfill.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress the live progress ticker; print only the final summary.",
    )
    embed_backfill.set_defaults(func=_embed_backfill_handler)

    _build_migrate_parser(subparsers)
    from brain.recovery.cli import build_parser as _build_recover_parser
    _build_recover_parser(subparsers, _offers_repair)

    dream_sub = subparsers.add_parser(
        "dream",
        help=(
            "(developer) Run one dream cycle against a persona's memory store. "
            "Production dreams fire from the heartbeat — this is for debugging."
        ),
    )
    dream_sub.add_argument(
        "--persona",
        required=True,
        help=(
            "Persona name (required). "
            "To port existing OG NellBrain data: `nell migrate --input /path/to/og/data --install-as <name>`. "
            "To start fresh: create personas/<name>/ manually."
        ),
    )
    dream_sub.add_argument(
        "--provider",
        default=None,
        help=(
            "(developer override) LLM provider — claude-cli, fake, ollama. "
            "Defaults to the value in {persona}/persona_config.json."
        ),
    )
    dream_sub.add_argument("--dry-run", action="store_true", help="Skip LLM call and store writes.")
    dream_sub.set_defaults(func=_dream_handler)

    hb_sub = subparsers.add_parser(
        "heartbeat",
        help="Run one heartbeat orchestrator tick against a persona.",
    )
    hb_sub.add_argument(
        "--persona",
        required=True,
        help=(
            "Persona name (required). "
            "To port existing OG NellBrain data: `nell migrate --input /path/to/og/data --install-as <name>`. "
            "To start fresh: create personas/<name>/ manually."
        ),
    )
    hb_sub.add_argument(
        "--trigger",
        choices=["open", "close", "manual"],
        default="manual",
    )
    hb_sub.add_argument(
        "--provider",
        default=None,
        help=(
            "(developer override) LLM provider — claude-cli, fake, ollama. "
            "Defaults to the value in {persona}/persona_config.json."
        ),
    )
    hb_sub.add_argument(
        "--searcher",
        default=None,
        choices=["ddgs", "noop"],
        help=(
            "(developer override) Web searcher for research engine — ddgs, noop, "
            "Defaults to the value in {persona}/persona_config.json."
        ),
    )
    hb_sub.add_argument("--dry-run", action="store_true")
    hb_sub.add_argument(
        "--verbose",
        action="store_true",
        help="Show all engine outcomes including gated reasons + zero-count engines. "
        "Default output is compact — events shown, non-events hidden.",
    )
    hb_sub.set_defaults(func=_heartbeat_handler)

    rf_sub = subparsers.add_parser(
        "reflex",
        help="Run one reflex evaluation tick against a persona.",
    )
    rf_sub.add_argument(
        "--persona",
        required=True,
        help=(
            "Persona name (required). "
            "To port existing OG NellBrain data: `nell migrate --input /path/to/og/data --install-as <name>`. "
            "To start fresh: create personas/<name>/ manually."
        ),
    )
    rf_sub.add_argument(
        "--trigger",
        choices=["open", "close", "manual"],
        default="manual",
    )
    rf_sub.add_argument(
        "--provider",
        default=None,
        help=(
            "(developer override) LLM provider — claude-cli, fake, ollama. "
            "Defaults to the value in {persona}/persona_config.json."
        ),
    )
    rf_sub.add_argument("--dry-run", action="store_true")
    rf_sub.set_defaults(func=_reflex_handler)

    # nell research
    r_sub = subparsers.add_parser(
        "research",
        help="Run one research evaluation tick against a persona.",
    )
    r_sub.add_argument(
        "--persona",
        required=True,
        help=(
            "Persona name (required). "
            "To port existing OG NellBrain data: `nell migrate --input /path/to/og/data --install-as <name>`. "
            "To start fresh: create personas/<name>/ manually."
        ),
    )
    r_sub.add_argument(
        "--trigger",
        choices=["manual", "emotion_high", "days_since_human", "open", "close"],
        default="manual",
    )
    r_sub.add_argument(
        "--provider",
        default=None,
        help=(
            "(developer override) LLM provider — claude-cli, fake, ollama. "
            "Defaults to the value in {persona}/persona_config.json."
        ),
    )
    r_sub.add_argument(
        "--searcher",
        default=None,
        choices=["ddgs", "noop"],
        help=(
            "(developer override) Web searcher — ddgs, noop. "
            "Defaults to the value in {persona}/persona_config.json."
        ),
    )
    r_sub.add_argument("--dry-run", action="store_true")
    r_sub.set_defaults(func=_research_handler)

    # nell interest list — read-only inspection. The brain develops its own
    # interests; the user does not add or bump them. Per principle audit
    # 2026-04-25.
    i_sub = subparsers.add_parser(
        "interest",
        help="Inspect persona interests (read-only).",
    )
    i_actions = i_sub.add_subparsers(dest="action", required=True)

    i_list = i_actions.add_parser("list", help="List current interests.")
    i_list.add_argument(
        "--persona",
        required=True,
        help=(
            "Persona name (required). "
            "To port existing OG NellBrain data: `nell migrate --input /path/to/og/data --install-as <name>`. "
            "To start fresh: create personas/<name>/ manually."
        ),
    )
    i_list.set_defaults(func=_interest_list_handler)

    # Daemon handlers — shared by `supervisor` (canonical) and `bridge` (deprecated alias).
    from brain.bridge.daemon import (
        cmd_restart,
        cmd_run,
        cmd_start,
        cmd_stop,
        cmd_tail,
        cmd_tail_log,
    )

    # nell supervisor — canonical bridge lifecycle command.
    s_sub = subparsers.add_parser(
        "supervisor",
        help="Manage the per-persona bridge daemon — canonical lifecycle command.",
    )
    s_actions = s_sub.add_subparsers(dest="action", required=True)

    def _add_persona_arg(p: argparse.ArgumentParser) -> None:
        p.add_argument("--persona", required=True)

    def _nonneg_int(v: str) -> int:
        iv = int(v)
        if iv < 0:
            raise argparse.ArgumentTypeError("must be a non-negative integer")
        return iv

    client_origin_choices = ["cli", "tauri", "tests", "launchd", "systemd", "task-scheduler"]

    s_start = s_actions.add_parser("start", help="Start the bridge daemon.")
    _add_persona_arg(s_start)
    s_start.add_argument(
        "--idle-shutdown",
        type=float,
        default=30,
        help="Idle-shutdown threshold in minutes (0 = never).",
    )
    s_start.add_argument("--client-origin", default="cli", choices=client_origin_choices)
    s_start.set_defaults(func=cmd_start)

    s_run = s_actions.add_parser(
        "run",
        help="Run the bridge in the foreground for launchd/system service managers.",
    )
    _add_persona_arg(s_run)
    s_run.add_argument(
        "--idle-shutdown",
        type=float,
        default=0,
        help="Idle-shutdown threshold in minutes (0 = never, default for service mode).",
    )
    s_run.add_argument("--client-origin", default="launchd", choices=client_origin_choices)
    s_run.set_defaults(func=cmd_run)

    s_stop = s_actions.add_parser("stop", help="Stop the bridge daemon.")
    _add_persona_arg(s_stop)
    s_stop.add_argument("--timeout", type=float, default=180.0)
    s_stop.add_argument("--force", action="store_true", help="end a bridge whose stop request fails (Windows last resort; uses the same kill as --kill)")
    s_stop.add_argument(
        "--kill",
        action="store_true",
        help="end the bridge and every process it started without waiting for running work (identity-checked; a "
        "bridge run by an OS service is first asked to hard-exit and given up to --timeout seconds before its service "
        "manager stops it; the next start picks up anything left unfinished)",
    )
    s_stop.add_argument(
        "--skip-hard-exit-request",
        action="store_true",
        help="with --kill: do not ask a service-run bridge for a hard exit first (used after a hard exit was ignored)",
    )
    s_stop.add_argument(
        "--expect-pid",
        type=int,
        default=None,
        help="with --kill: end the bridge only if it is still this pid (with --expect-token); used by the desktop app",
    )
    s_stop.add_argument(
        "--expect-token",
        default=None,
        help="with --kill and --expect-pid: the identity token the bridge must still carry",
    )
    s_stop.set_defaults(func=cmd_stop)

    s_status = s_actions.add_parser("status", help="Show bridge daemon status.")
    _add_persona_arg(s_status)
    s_status.add_argument(
        "--json",
        action="store_true",
        help="print the status as one JSON object from the state files and process checks (no HTTP); "
        "used by the desktop app",
    )
    s_status.set_defaults(func=_supervisor_status_handler)

    s_rebuild = s_actions.add_parser(
        "rebuild",
        help="Internal: run the one-shot emotion rebuild for a persona (the start runs it before the bridge).",
    )
    _add_persona_arg(s_rebuild)
    s_rebuild.set_defaults(func=_supervisor_rebuild_handler)

    s_repair = s_actions.add_parser(
        "repair",
        help="Used by the app to repair a damaged database. You do not need to run it.",
    )
    _add_persona_arg(s_repair)
    s_repair.set_defaults(func=_supervisor_repair_handler)

    s_restart = s_actions.add_parser(
        "restart",
        help="Stop and start — gated on stop success.",
    )
    _add_persona_arg(s_restart)
    s_restart.add_argument("--idle-shutdown", type=float, default=30)
    s_restart.add_argument("--client-origin", default="cli", choices=client_origin_choices)
    s_restart.add_argument("--timeout", type=float, default=180.0)
    s_restart.add_argument("--force", action="store_true", help="end a bridge whose stop request fails (Windows last resort; uses the same kill as --kill)")
    s_restart.set_defaults(func=cmd_restart)

    s_tail_events = s_actions.add_parser("tail-events", help="Tail /events as JSON lines.")
    _add_persona_arg(s_tail_events)
    s_tail_events.set_defaults(func=cmd_tail)

    s_tail_log = s_actions.add_parser(
        "tail-log",
        help="Tail the bridge's runtime log, runtime-<persona>.log (cross-platform).",
    )
    _add_persona_arg(s_tail_log)
    s_tail_log.add_argument(
        "-n",
        "--lines",
        dest="lines",
        type=_nonneg_int,
        default=50,
        help="Print the last N lines (default 50; 0 = none, useful with -f).",
    )
    s_tail_log.add_argument(
        "-f",
        "--follow",
        dest="follow",
        action="store_true",
        default=False,
        help="Follow the log: emit new lines as written. Ctrl-c to exit.",
    )
    s_tail_log.set_defaults(func=cmd_tail_log)

    # nell service — OS integration surface. First slice is deliberately
    # non-mutating: generate the LaunchAgent plist and run doctor checks
    # before install/bootstrap commands are exposed.
    svc_sub = subparsers.add_parser(
        "service",
        help="Inspect OS service integration for the per-persona supervisor.",
    )
    svc_actions = svc_sub.add_subparsers(dest="action", required=True)

    def _add_service_common(p: argparse.ArgumentParser) -> None:
        # Lazy-import so the CLI default tracks the launchd library's
        # current default — without this they drifted (the library
        # added ``~/.local/bin`` for claude lookup, the CLI kept the
        # OG path string, and ``nell service doctor`` reported
        # ``claude not found in launchd PATH`` even though the plist
        # builder would have included it).
        from brain.service.launchd import DEFAULT_LAUNCHD_PATH

        p.add_argument("--persona", required=True)
        p.add_argument(
            "--nell-path",
            default=None,
            help="Absolute path to the nell executable for launchd ProgramArguments[0].",
        )
        p.add_argument(
            "--env-path",
            default=DEFAULT_LAUNCHD_PATH,
            help="PATH value launchd should provide to the service (ignored on Windows).",
        )

    svc_print = svc_actions.add_parser(
        "print-plist",
        help="Print the LaunchAgent plist XML without installing it.",
    )
    _add_service_common(svc_print)
    svc_print.add_argument(
        "--nellbrain-home",
        default=None,
        help="Data folder the service uses. Default: this command's own KINDLED_HOME "
        "(or the older NELLBRAIN_HOME), else the standard folder.",
    )
    svc_print.set_defaults(func=_service_print_plist_handler)

    svc_install = svc_actions.add_parser(
        "install",
        help="Write and bootstrap the LaunchAgent for a persona.",
    )
    _add_service_common(svc_install)
    svc_install.add_argument(
        "--nellbrain-home",
        default=None,
        help="Data folder the service uses. Default: this command's own KINDLED_HOME "
        "(or the older NELLBRAIN_HOME), else the standard folder.",
    )
    svc_install.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plist that would be installed; do not write or bootstrap.",
    )
    svc_install.set_defaults(func=_service_install_handler)

    svc_uninstall = svc_actions.add_parser(
        "uninstall",
        help="Stop the background service and remove its config file.",
    )
    svc_uninstall.add_argument("--persona", required=True)
    svc_uninstall.add_argument(
        "--keep-plist",
        action="store_true",
        help="Stop the service but leave its config file (plist, systemd unit or task XML) in place.",
    )
    svc_uninstall.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="how long to wait for a running bridge to stop before giving up (no terminal) or escalating",
    )
    svc_uninstall.set_defaults(func=_service_uninstall_handler)

    svc_status = svc_actions.add_parser(
        "status",
        help="Show LaunchAgent installed/loaded state.",
    )
    svc_status.add_argument("--persona", required=True)
    svc_status.set_defaults(func=_service_status_handler)

    svc_doctor = svc_actions.add_parser(
        "doctor",
        help="Run non-mutating launchd service preflight checks.",
    )
    _add_service_common(svc_doctor)
    svc_doctor.set_defaults(func=_service_doctor_handler)

    # nell daemon-state — recovery + maintenance for daemon_state.json.
    # This file holds the cross-process residue (last_dream / last_reflex /
    # last_research / last_heartbeat) that the chat layer reads to colour
    # its responses. When a constant or format changes (e.g. summary cap
    # bump), existing entries can be stale-by-truncation; refresh rebuilds
    # them from active memories instead of waiting for the next engine fire.
    ds_sub = subparsers.add_parser(
        "daemon-state",
        help="Maintain daemon_state.json (residue cache for engine fires).",
    )
    ds_actions = ds_sub.add_subparsers(dest="action", required=True)

    ds_refresh = ds_actions.add_parser(
        "refresh",
        help=(
            "Rewrite last_dream / last_reflex / last_research summaries from "
            "the most recent active memory of each type. Useful after a "
            "summary-cap or format change so existing entries pick up the new "
            "cap without waiting for the next engine fire."
        ),
    )
    ds_refresh.add_argument("--persona", required=True, help="Persona name (required).")
    ds_refresh.set_defaults(func=_daemon_state_refresh_handler)

    # nell dedup-sweep — P3 retention rework, Change 4: one-time retroactive
    # duplicate cleanup over an existing corpus.
    dd_sub = subparsers.add_parser(
        "dedup-sweep",
        help="One-time retroactive duplicate cleanup (exact-normalize merge, loss-preserving).",
    )
    dd_sub.add_argument("--persona", required=True, help="Persona name (required).")
    dd_sub.add_argument(
        "--json", action="store_true", help="Also print the full report as JSON."
    )
    dd_sub.set_defaults(func=_dedup_sweep_handler)

    # nell works — read-only inspection of brain-authored creative artifacts.
    # Saving is brain-territory via the save_work MCP tool, not a CLI command.
    w_sub = subparsers.add_parser(
        "works",
        help="Inspect brain-authored creative artifacts (read-only).",
    )
    w_actions = w_sub.add_subparsers(dest="action", required=True)

    w_list = w_actions.add_parser("list", help="List recent works.")
    w_list.add_argument("--persona", required=True)
    w_list.add_argument(
        "--type",
        default=None,
        help="Filter by type (story/code/planning/idea/role_play/letter/other).",
    )
    w_list.add_argument("--limit", type=int, default=20)
    w_list.set_defaults(func=_works_list_handler)

    w_search = w_actions.add_parser("search", help="Search works by title/summary/content.")
    w_search.add_argument("--persona", required=True)
    w_search.add_argument("--query", required=True)
    w_search.add_argument("--type", default=None)
    w_search.add_argument("--limit", type=int, default=20)
    w_search.set_defaults(func=_works_search_handler)

    w_read = w_actions.add_parser("read", help="Read one work's full content.")
    w_read.add_argument("--persona", required=True)
    w_read.add_argument("--id", required=True)
    w_read.set_defaults(func=_works_read_handler)

    # nell growth log — read-only inspection of brain growth biography.
    # Per Phase 2a §8: only `log` action ships; no add/approve/reject/force.
    g_sub = subparsers.add_parser(
        "growth",
        help="Inspect the brain's autonomous growth biography (read-only).",
    )
    g_actions = g_sub.add_subparsers(dest="action", required=True)

    g_log = g_actions.add_parser("log", help="Print the growth log.")
    g_log.add_argument(
        "--persona",
        required=True,
        help="Persona name (required).",
    )
    g_log.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Show only the most-recent N events.",
    )
    g_log.add_argument(
        "--type",
        default=None,
        help="Filter by event type (e.g. 'emotion_added').",
    )
    g_log.set_defaults(func=_growth_log_handler)

    # nell health show/check/acknowledge — read-only inspection + append-only audit.
    # Per Task 13: no restore/add/delete/approve/reject actions are wired.
    h_sub = subparsers.add_parser(
        "health",
        help="Inspect and acknowledge brain health alarms (read-only + audit-append).",
    )
    h_actions = h_sub.add_subparsers(dest="action", required=True)

    h_show = h_actions.add_parser("show", help="Print pending alarms + recent self-treatments.")
    h_show.add_argument("--persona", required=True, help="Persona name (required).")
    h_show.set_defaults(func=_health_show_handler)

    h_check = h_actions.add_parser(
        "check", help="Run a full file integrity walk; exit 2 if unhealable alarms exist."
    )
    h_check.add_argument("--persona", required=True, help="Persona name (required).")
    h_check.set_defaults(func=_health_check_handler)

    h_ack = h_actions.add_parser(
        "acknowledge",
        help="Acknowledge pending alarms (appends to audit log; no destructive changes).",
    )
    h_ack.add_argument("--persona", required=True, help="Persona name (required).")
    h_ack.add_argument(
        "--file",
        dest="ack_file",
        default=None,
        help="Acknowledge a specific file. Mutually exclusive with --all.",
    )
    h_ack.add_argument(
        "--all",
        dest="ack_all",
        action="store_true",
        default=False,
        help="Acknowledge all pending alarms (default if neither --file nor --all is given).",
    )
    h_ack.set_defaults(func=_health_acknowledge_handler)

    # nell soul — autonomous soul management (SP-5)
    soul_sub = subparsers.add_parser(
        "soul",
        help="Manage the persona's permanent soul (crystallizations).",
    )
    soul_actions = soul_sub.add_subparsers(dest="action", required=True)

    # nell soul list
    sl_list = soul_actions.add_parser("list", help="List active crystallizations.")
    sl_list.add_argument("--persona", required=True, help="Persona name (required).")
    sl_list.add_argument("--limit", type=int, default=None, help="Show only the last N.")
    sl_list.set_defaults(func=_soul_list_handler)

    # nell soul revoke
    sl_revoke = soul_actions.add_parser("revoke", help="Revoke a crystallization.")
    sl_revoke.add_argument("--persona", required=True, help="Persona name (required).")
    sl_revoke.add_argument("--id", required=True, help="Crystallization UUID to revoke.")
    sl_revoke.add_argument("--reason", required=True, help="Reason for revocation.")
    sl_revoke.set_defaults(func=_soul_revoke_handler)

    # nell soul candidates
    sl_cands = soul_actions.add_parser(
        "candidates", help="List pending soul_candidates.jsonl entries."
    )
    sl_cands.add_argument("--persona", required=True, help="Persona name (required).")
    sl_cands.add_argument("--limit", type=int, default=None, help="Show only the last N.")
    sl_cands.set_defaults(func=_soul_candidates_handler)

    # nell soul audit
    sl_audit = soul_actions.add_parser("audit", help="Tail soul_audit.jsonl entries.")
    sl_audit.add_argument("--persona", required=True, help="Persona name (required).")
    sl_audit.add_argument(
        "--limit", type=int, default=20, help="Show only the last N entries (default 20)."
    )
    sl_audit.add_argument(
        "--full",
        action="store_true",
        help="Walk active + every yearly archive (.YYYY.jsonl.gz) chronologically. "
        "Use to see every decision Nell has ever made about her own soul.",
    )
    sl_audit.set_defaults(func=_soul_audit_handler)

    # nell initiate ...
    initiate_sub = subparsers.add_parser(
        "initiate", help="Inspect Nell's autonomous-outbound state."
    )
    initiate_actions = initiate_sub.add_subparsers(dest="initiate_action", required=True)

    # nell initiate audit
    il_audit = initiate_actions.add_parser("audit", help="Tail initiate_audit.jsonl entries.")
    il_audit.add_argument("--persona", required=True)
    il_audit.add_argument("--limit", type=int, default=20)
    il_audit.add_argument(
        "--full",
        action="store_true",
        help="Walk active + every yearly archive chronologically.",
    )
    il_audit.set_defaults(func=_initiate_audit_handler)

    # nell initiate candidates
    il_cands = initiate_actions.add_parser(
        "candidates", help="List pending initiate_candidates.jsonl entries."
    )
    il_cands.add_argument("--persona", required=True)
    il_cands.set_defaults(func=_initiate_candidates_handler)

    # nell initiate voice-evolution
    il_ve = initiate_actions.add_parser(
        "voice-evolution",
        help="List voice-template changes Nell has accepted.",
    )
    il_ve.add_argument("--persona", required=True)
    il_ve.set_defaults(func=_initiate_voice_evolution_handler)

    # nell initiate d-stats
    il_ds = initiate_actions.add_parser(
        "d-stats", help="D-reflection telemetry over a time window."
    )
    il_ds.add_argument(
        "--window",
        default="7d",
        help="Window like '7d' or '24h' (default: 7d)",
    )
    il_ds.add_argument("--persona", required=True)
    il_ds.set_defaults(func=_initiate_d_stats_handler)

    # nell chat — keystone chat engine (SP-6)
    chat_sub = subparsers.add_parser(
        "chat",
        help="Chat with a persona. One-shot or interactive REPL.",
    )
    chat_sub.add_argument(
        "--persona",
        required=True,
        help=(
            "Persona name (required). "
            "To port existing OG NellBrain data: `nell migrate --input /path/to/og/data "
            "--install-as <name>`. To start fresh: create personas/<name>/ manually."
        ),
    )
    chat_sub.add_argument(
        "--provider",
        default=None,
        help=(
            "(developer override) LLM provider — claude-cli, fake, ollama. "
            "Defaults to the value in {persona}/persona_config.json."
        ),
    )
    chat_sub.add_argument(
        "message",
        nargs="?",
        default=None,
        help="Single message for one-shot mode. Omit for interactive REPL.",
    )
    chat_sub.add_argument(
        "--no-bridge",
        action="store_true",
        default=False,
        help="Bypass the bridge daemon and call engine.respond() in-process.",
    )
    chat_sub.add_argument(
        "--close",
        action="store_true",
        default=False,
        help=(
            "On exit, finalise the session, archive its conversation buffer and delete it. "
            "Default is a non-destructive snapshot that preserves the buffer "
            "for compaction / rollover (same as the GUI)."
        ),
    )
    chat_sub.add_argument(
        "--bridge-only",
        action="store_true",
        default=False,
        help="Error out if bridge isn't running; do not auto-spawn.",
    )
    chat_sub.set_defaults(func=_chat_handler)

    # nell soul review
    sl_review = soul_actions.add_parser(
        "review",
        help="Run an autonomous soul review pass — brain decides on pending candidates.",
    )
    sl_review.add_argument("--persona", required=True, help="Persona name (required).")
    sl_review.add_argument(
        "--max", type=int, default=5, help="Maximum candidates to evaluate (default 5)."
    )
    sl_review.add_argument(
        "--confidence-threshold",
        type=int,
        default=7,
        dest="confidence_threshold",
        help="Minimum confidence to accept/reject; below this → defer (default 7).",
    )
    sl_review.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate + audit log but skip all writes.",
    )
    sl_review.add_argument(
        "--provider",
        default=None,
        help="(developer override) LLM provider — claude-cli, fake, ollama.",
    )
    sl_review.set_defaults(func=_soul_review_handler)

    # nell update — brain updates into the overlay (#286 slice 2, closes #256)
    update_sub = subparsers.add_parser(
        "update",
        help="Update the brain: bundled installs from a built wheel into the overlay; "
        "source installs via scripts/update.sh.",
    )
    update_sub.add_argument("--wheel", type=Path, help="Built companion_emergence wheel (bundled).")
    update_sub.add_argument("--requirements", type=Path, help="Locked requirements export (bundled).")
    update_sub.add_argument("--commit", help="Commit the wheel was built from (names the overlay folder).")
    update_mode = update_sub.add_mutually_exclusive_group()
    update_mode.add_argument("--status", action="store_true", help="Print the overlay state as JSON.")
    update_mode.add_argument(
        "--revert", action="store_true",
        help="Use the release brain again. If the overlay brain can't start, run with "
        "KINDLED_NO_OVERLAY=1 first.",
    )
    update_mode.add_argument("--rollback", action="store_true", help="Go back to the previous overlay.")
    update_mode.add_argument(
        "--confirm", metavar="COMMIT",
        help="Mark the active overlay as proven to run (the app does this after a healthy restart).",
    )
    update_sub.add_argument("script_args", nargs=argparse.REMAINDER,
                            help="Source installs: arguments passed to scripts/update.sh (after --).")
    update_sub.set_defaults(func=_update_handler)

    # nell paths — filesystem introspection (alpha.4)
    paths_sub = subparsers.add_parser(
        "paths",
        help="Show resolved filesystem paths for a persona.",
    )
    paths_sub.add_argument(
        "key",
        nargs="?",
        default=None,
        help="If given, print only this path (script-friendly one-liner).",
    )
    paths_sub.add_argument(
        "--persona",
        default=None,
        help="Persona name. If omitted and exactly one is installed, that one is used.",
    )
    paths_sub.add_argument(
        "--json",
        action="store_true",
        help="Output as JSON with path + exists fields.",
    )
    paths_sub.add_argument(
        "--all",
        action="store_true",
        help="Show paths for every installed persona.",
    )
    paths_sub.set_defaults(func=_paths_handler)

    # nell personas — installed-persona inventory (alpha.4)
    personas_sub = subparsers.add_parser(
        "personas",
        help="List installed personas and bridge running state.",
    )
    personas_sub.add_argument(
        "--json",
        action="store_true",
        help="Output as JSON array.",
    )
    personas_sub.set_defaults(func=_personas_handler)

    # nell model: which model each job runs (one install-wide setting per job, in tunables.toml)
    model_sub = subparsers.add_parser(
        "model",
        help="Show or set the model each job runs (one setting for every persona on this install).",
    )
    model_actions = model_sub.add_subparsers(dest="model_action", required=True)

    m_show = model_actions.add_parser("show", help="Show the model each job is configured with.")
    m_show.set_defaults(func=_model_show_handler)

    m_set = model_actions.add_parser(
        "set-tier",
        help="Set one job's model (sonnet, opus, haiku or a full id that starts with claude-).",
    )
    m_set.add_argument("tier", type=_model_tier_arg, help="The job, for example background-generative.")
    m_set.add_argument("model")
    m_set.set_defaults(func=_model_set_tier_handler)

    m_chat = model_actions.add_parser(
        "set",
        help="Set the chat model (sonnet, opus, haiku or a full id that starts with claude-), checked like the picker does.",
    )
    m_chat.add_argument("model")
    m_chat.set_defaults(func=_model_set_handler)

    m_clear = model_actions.add_parser(
        "clear-tier", help="Put a job back on its shipped default model."
    )
    m_clear.add_argument("tier", type=_model_tier_arg, help="The job, for example interactive-chat.")
    m_clear.set_defaults(func=_model_clear_tier_handler)

    # nell kindled — Kindled-link identity management (Task 7)
    kindled_sub = subparsers.add_parser(
        "kindled",
        help="Kindled-link identity commands.",
    )
    kindled_actions = kindled_sub.add_subparsers(dest="kindled_action", required=True)

    k_rotate = kindled_actions.add_parser(
        "rotate-key",
        help="Rotate this Kindled's Ed25519 identity key and notify paired peers.",
    )
    k_rotate.add_argument("--persona", required=True, help="Persona name (required).")
    k_rotate.set_defaults(func=_kindled_rotate_handler)

    k_mycode = kindled_actions.add_parser("my-code", help="Print this persona's connect-code.")
    k_mycode.add_argument("--persona", required=True, help="Persona name (required).")
    k_mycode.set_defaults(func=_kindled_my_code_handler)

    k_connect = kindled_actions.add_parser("connect", help="Pair with a peer via their connect-code.")
    k_connect.add_argument("--persona", required=True, help="Persona name (required).")
    k_connect.add_argument("code", help="The peer's kindled1: connect-code.")
    k_connect.set_defaults(func=_kindled_connect_handler)

    k_selftest = kindled_actions.add_parser("self-test", help="Run the Kindled-link connection self-test.")
    k_selftest.add_argument("--persona", required=True, help="Persona name (required).")
    k_selftest.set_defaults(func=_kindled_self_test_handler)

    return parser


def _harden_std_streams() -> None:
    """Under pythonw.exe (Windows, no console) sys.stdout/sys.stderr are None;
    any write — including a bare ``print()`` in the bridge boot path — raises and
    kills the process before logging is configured or the server binds. Point a
    None stream at os.devnull so boot-path writes are harmless no-ops. A real
    console stream is left untouched. (Bug 1, v0.0.36 Task Scheduler failure.)"""
    import io

    for name in ("stdout", "stderr"):
        if getattr(sys, name, None) is None:
            try:
                setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))  # noqa: SIM115
            except OSError:
                setattr(sys, name, io.StringIO())


def _run_main(argv: list[str] | None = None) -> int:
    """CLI body — wrapped by main() for std-stream hardening + crash logging."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 1
    # Post-parse persona resolution: any subcommand that declared --persona with
    # default=None will have args.persona == None when the user omits the flag.
    # _resolve_persona_or_exit() handles the three cases: explicit arg (pass
    # through), single installed persona (silent pick), zero/multi (exit with
    # helpful message). Subcommands that use required=True on --persona are
    # unaffected because argparse exits before we reach this point.
    #
    # `nell init` is excluded: it is the bootstrapping command that creates the
    # first persona, so it may legitimately run with no personas installed. Its
    # handler prompts interactively for the persona name when --persona is absent.
    # `nell paths` and `nell personas` are excluded because they call
    # _resolve_persona_or_exit() themselves (paths) or don't need it at all
    # (personas lists every persona). Pre-resolving here would cause a double-call
    # for paths and a spurious exit-on-no-persona for personas.
    _persona_resolver_skip = {"init", "paths", "personas"}
    if (
        hasattr(args, "persona")
        and args.persona is None
        and args.command not in _persona_resolver_skip
    ):
        args.persona = _resolve_persona_or_exit(None)
    return args.func(args)


def _log_crash(exc: BaseException, argv: list[str] | None) -> None:
    """Append a traceback to cli-crash.log — the diagnostic that was missing when
    the pythonw boot died silently with no console + no log line (Bug 1)."""
    import traceback

    try:
        # Imported here, inside the try: the crash path imports as little as it can, and an import failure must not
        # mask the crash.
        from brain.health.json_io import append_text

        log_dir = get_log_dir()
        log_dir.mkdir(parents=True, exist_ok=True)
        text = f"\n=== crash argv={argv} ===\n" + "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        append_text(log_dir / "cli-crash.log", text)  # one locked, fsynced write (#781)
    except Exception:
        pass  # never let crash-logging mask the original failure


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Hardens std streams (pythonw) + logs crashes to a file."""
    _harden_std_streams()
    from brain import cli_logging

    cli_logging.install()  # logged warnings: one line each on stderr, tracebacks in cli.log (#611)
    try:
        return _run_main(argv)
    except SystemExit:
        raise  # argparse / explicit sys.exit pass through untouched
    except BaseException as exc:
        _log_crash(exc, argv)
        raise


if __name__ == "__main__":
    sys.exit(main())
