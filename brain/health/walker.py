"""Proactive walk over every persona file — used by `nell health check`
and triggered automatically when a heartbeat tick produces >=2 anomalies."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from brain.emotion.vocabulary import VOCABULARY_FILENAME
from brain.health import question_notice
from brain.health.anomaly import BrainAnomaly, BrainIntegrityError
from brain.health.integrity_retry import DATABASE_FAULTS, is_damage
from brain.health.json_io import (
    JsonFileError,
    _classify_cause,
    _short_detail,
    anomaly_kind_for,
    system_error,
)
from brain.utils.file_ops import is_link, stat_path
from brain.utils.sqlite_open import (
    check_database_file,
    check_failed,
    is_lock_error,
    look_before_connect,
)

logger = logging.getLogger(__name__)

# The JSON files this walker checks are read through each file's own loader (#838 step 8, spec 3.11, L2-7): the loader owns the
# file's default and its validator, so there is one read path per file. See `walk_persona`. Her vocabulary file keeps its own
# branch (`_read_vocabulary`).


# Text identity files checked separately (plain-text, not JSON).
# Two semantics:
#   _AUTO_CREATE_TEXT_FILES — auto-generated from default template if missing.
#     Currently only voice.md (chat engine relies on it being present after
#     first call). Walker delegates to load_voice() which owns the template.
#   voicecraft.md and d_mode.json — optional files the persona's author writes by hand
#     (:func:`read_hand_written`): no auto-create. A damaged one is repaired as its own read says (#838 3.10).
_AUTO_CREATE_TEXT_FILES: tuple[str, ...] = ("voice.md",)
_VOICECRAFT = "voicecraft.md"
_D_MODE = "d_mode.json"


def read_hand_written(persona_dir: Path, name: str) -> BrainAnomaly | None:
    """Check ``voicecraft.md`` or ``d_mode.json``, as ``name`` says, through that file's own read; the anomaly, if any. A damaged
    ``voicecraft.md`` with no valid backup is asked about like ``voice.md``; an empty one is no damage. ``d_mode.json`` is put back
    or reset, and told (#838 3.10, B69). ``OSError`` when it cannot be read.

    One file is left as it is and only told: a ``voicecraft.md`` that is a link, behind which nothing is changed (#838 B33)."""
    path = persona_dir / name
    linked = name == _VOICECRAFT and is_link(path)
    if not linked:
        # An entry that only told of the damage goes before the read: it would keep the question out, and an unreadable file
        # from being listed. It does nothing to any other entry. Accepted edge (#838 B38): should a repair's notice then fail
        # to be written, the old box is gone too; the log row and the kept copy tell of it.
        _tell_while_damaged(persona_dir, name, None)
    anomaly = None
    if stat_path(path) is not None:  # optional; the text read would create a missing voicecraft.md
        try:
            if name == _VOICECRAFT:
                from brain.chat.voice import load_voice

                anomaly = load_voice(persona_dir, name)[1]
            else:
                from brain.initiate.adaptive import read_d_mode

                anomaly = read_d_mode(persona_dir).anomaly
        except JsonFileError as exc:  # json-io: ok -- #838 spec 2.3: an I/O fault is noted, and raised on
            if linked and exc.kind == "io":  # it cannot be read: another problem, which takes the notice's entry
                _tell_while_damaged(persona_dir, name, None)
                question_notice.note(path, persona_dir)
            raise
    if linked:
        why = None
        if anomaly is not None and anomaly.action == "alarmed_unrecoverable":
            why = f"{path} is damaged ({anomaly.detail}). It is left as it is for you to put right."  # wording: owner, end of build
        _tell_while_damaged(persona_dir, name, why)
    return anomaly


def _tell_while_damaged(persona_dir: Path, name: str, why: str | None) -> None:
    """Bring the window's notice about ``name`` up to date. Never raises for a notice it cannot read or write."""
    try:
        question_notice.tell_while_damaged(persona_dir, name, why)
    except (OSError, ValueError) as exc:  # json-io: ok -- #838 spec 6.5: the read has its own row; the next walk tells again
        logger.warning("could not tell the user about %s (%s)", persona_dir / name, exc)


def _not_recovered(path: Path, exc: Exception, detail: object) -> BrainAnomaly:
    """The walk's anomaly for a file whose read or repair raised ``exc``."""
    kind = exc.kind if isinstance(exc, JsonFileError) else "io"
    return BrainAnomaly(
        timestamp=datetime.now(UTC),
        file=path.name,
        kind="io_fault" if kind == "io" else anomaly_kind_for(kind),  # type: ignore[arg-type]
        action="alarmed_unrecoverable",
        quarantine_path=None,
        likely_cause=_classify_cause(path),
        detail=_short_detail(detail),
        row_written=isinstance(exc, JsonFileError) and exc.row_written,  # else the caller writes the row (B5Q3)
    )


def _read_vocabulary(path: Path, *, persona_dir: Path | None = None) -> BrainAnomaly | None:
    """Check her vocabulary file; the anomaly, if any.

    Any process hands a damaged file to its accessor (`vocabulary_file.repair_and_clean`: restore a backup or reset, and in the owner
    the clean-up after it), and the anomaly says what was done (#838 spec 3.9, S99). One that cannot be read or repaired is
    reported as `_checked` says.
    """
    from brain.emotion import vocabulary_file

    return _checked(path, lambda: vocabulary_file.repair_and_clean(path, persona_dir=persona_dir).anomaly)


def _checked(path: Path, check: Callable[[], BrainAnomaly | None]) -> BrainAnomaly | None:
    """Run the check of the file at ``path``; the anomaly, if any.

    A file that cannot be read or repaired (an I/O fault such as a held file or no rights, a lock wait that times out, a failed
    repair) is logged and returned as `alarmed_unrecoverable`, so it is not reported as healthy or healed and the walk goes on
    to every other check.
    """
    try:
        return check()
    except (OSError, ValueError) as exc:  # JsonFileError is both; LockTimeoutError is an OSError
        logger.warning("walk_persona: %s could not be read or repaired (%s: %s)", path.name, type(exc).__name__, exc)
        return _not_recovered(path, exc, system_error(exc, path))


def walk_persona(persona_dir: Path) -> list[BrainAnomaly]:
    """Check every persona file. Heal what's healable; report anomalies.

    Reads each atomic-rewrite JSON file through that file's own loader (captures corruption + repairs in one shot), then the text
    files through the shared text read (and, with the hand-written ``voicecraft.md``, ``d_mode.json``), then opens each SQLite store so the constructor's PRAGMA integrity_check runs. Returns an
    empty list when everything is healthy. Her vocabulary file (named by `VOCABULARY_FILENAME`) goes through its own accessor and is
    read first: see `_read_vocabulary`.
    """
    anomalies: list[BrainAnomaly] = []

    # Her vocabulary file is read before the loaders: `ReflexArcSet.load_with_anomaly` looks her vocabulary up on every load (its
    # trigger-name check; from a process that is not the bridge that can post to the bridge for a name outside the baseline), and that
    # lookup repairs a damaged file, so the walk would find it healthy and report nothing (#838 spec 3.9, B13Q1).
    # Accepted edge (#838 B13Q1, P4): when the first read fails, that lookup tries the repair again, so one walk can wait out the
    # vocabulary lock's timeout twice.
    anomaly = _read_vocabulary(persona_dir / VOCABULARY_FILENAME, persona_dir=persona_dir)
    if anomaly is not None:
        anomalies.append(anomaly)

    # Imported here: `brain.engines.heartbeat` imports this module, and the loaders import json_io, the health package and the
    # engines. `heartbeat_config.json` is read by the loader's own read of that file, without the merge of the preferences file
    # that `HeartbeatConfig.load_with_anomaly` adds: each file is reported under its own name, and a preferences file that cannot
    # be read must not be reported as this one. The loaders also log their own per-file lines on
    # every walk (an arc whose trigger names her vocabulary lacks, a reflex file not found at INFO): the walk runs at each `/health`
    # poll and each heartbeat walk, and none of these lines is throttled here.
    from brain.engines._interests import DEFAULT_INTERESTS_PATH, InterestSet
    from brain.engines.heartbeat import HeartbeatConfig, HeartbeatState
    from brain.engines.reflex import DEFAULT_ARCS_PATH, ReflexArcSet
    from brain.persona_config import PersonaConfig
    from brain.user_preferences import UserPreferences

    loaders = (
        ("user_preferences.json", lambda p: UserPreferences.load_with_anomaly(p, persona_dir=persona_dir)[1]),
        ("persona_config.json", lambda p: PersonaConfig.load_with_anomaly(p, persona_dir=persona_dir)[1]),
        ("heartbeat_config.json", lambda p: HeartbeatConfig._load_internal_with_anomaly(p, persona_dir=persona_dir)[1]),
        ("heartbeat_state.json", lambda p: HeartbeatState.load_with_anomaly(p, persona_dir=persona_dir)[1]),
        (
            "interests.json",
            lambda p: InterestSet.load_with_anomaly(p, default_path=DEFAULT_INTERESTS_PATH, persona_dir=persona_dir)[1],
        ),
        (
            "reflex_arcs.json",
            lambda p: ReflexArcSet.load_with_anomaly(p, default_path=DEFAULT_ARCS_PATH, persona_dir=persona_dir)[1],
        ),
    )
    for name, load in loaders:
        path = persona_dir / name
        anomaly = _checked(path, partial(load, path))
        if anomaly is not None:
            anomalies.append(anomaly)

    # Auto-creating text identity scan (voice.md). load_voice() owns the
    # default template and the shared text read.
    for name in _AUTO_CREATE_TEXT_FILES:
        path = persona_dir / name
        from brain.chat.voice import load_voice

        # Missing voice.md is fine — created on first chat turn. stat_path raises for a link into a folder that cannot be
        # searched, on every Python version.
        anomaly = _checked(path, lambda p=path: load_voice(persona_dir)[1] if stat_path(p) else None)
        if anomaly is not None:
            anomalies.append(anomaly)
        break  # load_voice checks voice.md by name; only one auto-create file

    for name in (_VOICECRAFT, _D_MODE):
        anomaly = _checked(persona_dir / name, partial(read_hand_written, persona_dir, name))
        if anomaly is not None:
            anomalies.append(anomaly)

    # SQLite integrity — constructors run PRAGMA integrity_check where available;
    # works.db is checked explicitly because WorksStore is optimized for hot
    # request paths and does not deep-scan on every init. Its path comes from the one
    # resolver (#606), so this checks the file the store actually uses.
    from brain.works.location import works_db_path

    works_name = works_db_path(persona_dir).relative_to(persona_dir).as_posix()
    for db_name in ("memories.db", "hebbian.db", "crystallizations.db", works_name):
        db_path = persona_dir / db_name
        try:
            if stat_path(db_path) is None:
                continue
            if db_name == "memories.db":
                from brain.memory.store import MemoryStore

                MemoryStore(db_path=db_path).close()
            elif db_name == "hebbian.db":
                from brain.memory.hebbian import HebbianMatrix

                HebbianMatrix(db_path=db_path).close()
            else:  # crystallizations.db
                if db_name == "crystallizations.db":
                    from brain.soul.store import SoulStore

                    SoulStore(db_path=db_path).close()
                else:  # works.db
                    # The check reads (mode=ro), outside the shared open: it is how damage is found (#838 spec 8.5). Like an
                    # open's, it first mends an index that is only wrong (8.7).
                    if look_before_connect(db_path, "health walker"):
                        try:
                            check_database_file(db_path, caller="health walker", read_only=True, mends=db_path)
                        except BrainIntegrityError as exc:
                            check_failed(db_path, exc, finder="health walker")
                            raise
                    from brain.works.store import WorksStore

                    WorksStore(db_path).schema_version()
        except (BrainIntegrityError, OSError, *DATABASE_FAULTS) as exc:  # json-io: ok -- #838 6.4, a refusal is reported at the open
            detail = exc.detail if isinstance(exc, BrainIntegrityError) else str(exc)
            fault = exc.__cause__ if isinstance(exc, BrainIntegrityError) else exc
            damaged = is_damage(exc)
            if not damaged and fault is not None and is_lock_error(fault):
                # Accepted (#838 build answer B28, P4): a database another process held for the whole wait is no finding,
                # so the check passes over it, and `nell health check` prints it as OK.
                continue
            anomalies.append(
                BrainAnomaly(
                    timestamp=datetime.now(UTC),
                    file=db_name,
                    kind="sqlite_integrity_fail" if damaged else "io_fault",
                    action="alarmed_unrecoverable",
                    quarantine_path=None,
                    likely_cause="disk",
                    detail=detail[:500],
                )
            )

    return anomalies
