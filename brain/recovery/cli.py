"""`nell recover` — restore wrongly-forgotten memories."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from brain.bridge.state_file import pid_is_alive
from brain.health.anomaly import BrainIntegrityError
from brain.health.json_io import DATABASE_STATES, DryRunReads, read_json
from brain.paths import get_persona_dir
from brain.recovery.engine import run_recovery
from brain.recovery.report import format_report
from brain.utils.file_ops import stat_path
from brain.utils.sqlite_open import DatabaseFile, database_file_state


@dataclass(frozen=True)
class RecoverArgs:
    persona: str
    source_dir: Path | None
    force: bool
    dry_run: bool
    json_out: bool
    dry_reads: DryRunReads | None = None  # a dry run's collector, for its report and offer


def _bridge_is_live(persona_dir: Path) -> bool:
    """True if a bridge may be running for this persona, so recovery must not race its forgetting pass.

    Errs toward "live": ALIVE, an UNKNOWN identity, and a pre-PR / identity-unavailable record whose pid is alive but
    whose command line does not prove it (the user has --force). A missing or unreadable bridge.json reads as
    not-live."""
    from brain.bridge import state_file

    bridge = persona_dir / "bridge.json"
    if not bridge.is_file():
        return False
    try:
        st = state_file.read(persona_dir)
    except (TypeError, ValueError):
        # A partial / foreign-shaped bridge.json: fall back to its raw pid and err toward "live".
        try:
            pid = int(read_json(bridge, default=dict, expect=dict, persona_dir=persona_dir).get("pid", 0))
        except (TypeError, ValueError):
            return False
        return pid_is_alive(pid)
    if st is None or st.pid is None:
        return False
    live = state_file.bridge_liveness(st, persona_dir)
    if live in (state_file.ALIVE, state_file.UNKNOWN):
        return True
    return not st.pid_token and pid_is_alive(st.pid)


def run_recover_cli(args: RecoverArgs) -> int:
    persona_dir = get_persona_dir(args.persona)
    db = persona_dir / "memories.db"
    # A dry run also goes on to a memories.db that is damaged by being missing (its copy or its -wal is there), so that the
    # open names it (#838 spec 3.6).
    if not (
        db.is_file()
        or args.dry_run
        and (database_file_state(db) is not DatabaseFile.NEW or stat_path(db.with_name(db.name + "-wal")) is not None)
    ):
        sys.exit(f"No companion-emergence persona named {args.persona!r} at {persona_dir}")
    if not args.dry_run and not args.force and _bridge_is_live(persona_dir):
        sys.exit(
            "Bridge appears to be running — stop it or pass --force "
            "(recovery must not race the forgetting pass)."
        )
    as_json = args.json_out or not sys.stdout.isatty()
    try:
        report = run_recovery(persona_dir, source_dir=args.source_dir, dry_run=args.dry_run, dry_reads=args.dry_reads)
    except BrainIntegrityError:
        # A dry run whose database refused its open has no report: its JSON output names the damaged ones (#838 spec 3.6).
        reads = args.dry_reads
        damaged = [found for found in reads.damaged if found.state in DATABASE_STATES] if reads else []
        if as_json and damaged:
            names = [found.path.relative_to(persona_dir).as_posix() for found in damaged]
            print(json.dumps({"kind": "DamagedReport", "damaged": names}))  # json-io: ok -- a line on stdout, no file
        raise
    if as_json:
        print(report.to_json())
    else:
        print(format_report(report))
    return 0


def build_parser(
    subparsers: argparse._SubParsersAction,  # type: ignore[type-arg]
    offers_repair: Callable[[Callable[[argparse.Namespace], int]], Callable[[argparse.Namespace], int]],
) -> None:
    """``offers_repair`` is `nell`'s wrapper for a ``--dry-run`` command that reports and offers (#838 S99)."""
    p = subparsers.add_parser("recover", help="Restore memories wrongly forgotten after a migration.")
    p.add_argument("--persona", required=True, help="Persona to recover.")
    p.add_argument("--from", dest="source_dir", type=Path, default=None,
                   help="Original source persona dir.")
    p.add_argument("--force", action="store_true", help="Proceed even if a bridge looks live.")
    p.add_argument("--dry-run", action="store_true", help="Report what would change; write nothing.")
    p.add_argument("--json", dest="json_out", action="store_true",
                   help="Emit RecoveryReport JSON.")
    p.set_defaults(func=offers_repair(_dispatch))


def _dispatch(args: argparse.Namespace) -> int:
    return run_recover_cli(RecoverArgs(
        persona=args.persona,
        source_dir=args.source_dir,
        force=args.force,
        dry_run=args.dry_run,
        json_out=getattr(args, "json_out", False),
        dry_reads=getattr(args, "dry_reads", None),
    ))
