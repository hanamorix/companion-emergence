"""Generic per-job pause/resume progress store (ram-spike-fix INC-10, spec §4).

A pausable gated job that has no cursor/state file of its own (today: only
the forgetting sub-step and the JSONL pass of the maintenance job; forgetting's file holds a completion
record after a clean finish, see ``brain.forgetting`` — every other pausable job
reuses an existing cursor file named in 2-plan.md's S32 table, e.g.
the embedding-backfill cursor, the
``calibration_log`` table itself, or a session's own extraction cursor)
saves how far it got here: ``<persona_dir>/cadence/<job>_progress.json``,
written atomically (temp file + rename — same pattern as
``persisted_cadence.save_cadence``, C31: a concurrent reader sees either the
old complete JSON or the new complete JSON, never a torn write).

The SAME file is the crash-resume point (S36): a killed process leaves
whatever was last saved here, and the next lull resumes from it — there is
no separate crash-recovery code path.
"""
from __future__ import annotations

import contextlib
import logging
from pathlib import Path

from brain.health.json_io import read_json, write_json
from brain.paths import cadence_state_path

logger = logging.getLogger(__name__)


def _progress_path(persona_dir: Path, job: str) -> Path:
    return cadence_state_path(persona_dir, f"{job}_progress.json")


def save_progress(persona_dir: Path, job: str, progress: dict) -> None:
    """Atomically persist ``progress`` for ``job`` (temp file + rename).

    Best-effort + fail-soft, mirroring ``persisted_cadence.save_cadence``: a
    failed save only means the job resumes further back (or from scratch)
    on the next lull, never a crash of the caller.
    """
    write_json(
        _progress_path(persona_dir, job),
        progress,
        indent=None,
        fsync=False,
        on_error="log",
        nonfinite="null",
    )


def load_progress(persona_dir: Path, job: str) -> dict:
    """Load ``job``'s saved progress. Missing/corrupt -> ``{}`` (fail toward
    redoing a little work from scratch, never toward silently skipping
    some)."""
    # Accepted (#838 B72, P4): a read that fails starts the cursor anew; not saving would stop the job with the fault.
    return read_json(_progress_path(persona_dir, job), default=dict, expect=dict, persona_dir=persona_dir)


def clear_progress(persona_dir: Path, job: str) -> None:
    """Remove ``job``'s saved progress on completion, so a finished pass
    never leaves a stale resume point for the next one to misread."""
    path = _progress_path(persona_dir, job)
    with contextlib.suppress(OSError):
        path.unlink()
