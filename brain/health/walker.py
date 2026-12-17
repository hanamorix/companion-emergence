"""Proactive walk over every persona file — used by `nell health check`
and triggered automatically when a heartbeat tick produces >=2 anomalies."""

from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from brain.emotion.vocabulary import VOCABULARY_FILENAME
from brain.health.anomaly import BrainAnomaly, BrainIntegrityError
from brain.health.json_io import (
    JsonFileError,
    Recovery,
    _classify_cause,
    anomaly_kind_for,
    read_json_result,
    read_text_result,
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
#   _OPTIONAL_TEXT_FILES — optional reference docs. Skip silently if missing,
#     heal-from-bak if damaged (NUL byte, bad UTF-8), no auto-create. Used for files like
#     voicecraft.md that exist only when the persona's author chose to write
#     them.
_AUTO_CREATE_TEXT_FILES: tuple[str, ...] = ("voice.md",)
_OPTIONAL_TEXT_FILES: tuple[str, ...] = ("voicecraft.md",)


def _read_vocabulary(path: Path) -> BrainAnomaly | None:
    """Check her vocabulary file; the anomaly, if any (#803 step 16, VC1).

    Only the owner of her vocabulary (the bridge: `/health`, the supervisor's heartbeat) repairs it, through the accessor
    (`vocabulary_file.repair`, which ends with the owner's copy matching the file). Any other process (`nell health check`,
    `nell heartbeat`) reads it with `Recovery.CONTENT`: the default in memory, no quarantine, no write; it builds the anomaly itself,
    `alarmed_unrecoverable` (the file is damaged and this process does not repair it), with the kind json_io's heal gives the same
    damage. The bridge repairs it at its next read of its copy or at its next start. A file that cannot be read at all (kind io)
    builds no anomaly: it is logged and the walk goes on.

    Since #838 B6 any process's lookup of her vocabulary (the reflex arcs' trigger names, the growth tick) repairs a damaged file
    through the accessor before this runs, so a non-owner's walk usually finds it repaired already; this branch is step 6's to move.
    """
    from brain.emotion import vocabulary, vocabulary_file

    if vocabulary.is_bridge_owner():
        # Accepted edge (#803 step 16, Q3): this raises on an unreadable file (as before) and, new in step 16, on a timeout waiting for
        # the vocabulary lock. Either raise ends this walk, so /health or the heartbeat's walk loses its later checks for that run.
        return vocabulary_file.repair(path)[0].anomaly
    try:
        res = read_json_result(
            path, default=vocabulary_file.default_vocabulary, recover=Recovery.CONTENT, validate=vocabulary_file.validate_schema
        )
    except JsonFileError as exc:
        logger.warning("walk_persona: %s could not be read (%s); no anomaly is built for it", path.name, exc)
        return None
    if res.outcome != "defaulted":
        return None
    kind = res.kind or "malformed"
    return BrainAnomaly(
        timestamp=datetime.now(UTC),
        file=path.name,
        kind=anomaly_kind_for(kind),  # type: ignore[arg-type]
        action="alarmed_unrecoverable",
        quarantine_path=None,
        likely_cause=_classify_cause(path),
        detail=f"{kind}: damaged, and this process does not repair her vocabulary file (the bridge does)",
    )


def walk_persona(persona_dir: Path) -> list[BrainAnomaly]:
    """Check every persona file. Heal what's healable; report anomalies.

    Reads each atomic-rewrite JSON file through that file's own loader (captures corruption + repairs in one shot), then the text
    files through the shared text read, then opens each SQLite store so the constructor's PRAGMA integrity_check runs. Returns an
    empty list when everything is healthy. The one exception is her vocabulary file (named by `VOCABULARY_FILENAME`), which only
    the bridge repairs (#803 step 16): see `_read_vocabulary`.
    """
    anomalies: list[BrainAnomaly] = []

    # Imported here: `brain.engines.heartbeat` imports this module, and the loaders import json_io, the health package and the
    # engines. The order is the order the files were always walked in; `heartbeat_config.json` comes after `user_preferences.json`
    # because `HeartbeatConfig.load_with_anomaly` merges the preferences file through `UserPreferences.load` (a read that heals once
    # step 10 turns DEFAULT reads into heals), and the walk's own read of that file must be the first one, so it is the one that
    # reports. `ReflexArcSet.load_with_anomaly` also reads her vocabulary names through the accessor on every load (its trigger-name
    # check): from a process that is not the bridge that can post to the bridge for a name outside the baseline. The loaders also log
    # their own per-file lines on every walk (an arc whose trigger names her vocabulary lacks, a reflex file not found at INFO): the
    # walk runs at each `/health` poll and each heartbeat walk, and none of these lines is throttled here.
    from brain.engines._interests import DEFAULT_INTERESTS_PATH, InterestSet
    from brain.engines.heartbeat import HeartbeatConfig, HeartbeatState
    from brain.engines.reflex import DEFAULT_ARCS_PATH, ReflexArcSet
    from brain.persona_config import PersonaConfig
    from brain.user_preferences import UserPreferences

    loaders = (
        ("user_preferences.json", lambda p: UserPreferences.load_with_anomaly(p)[1]),
        ("persona_config.json", lambda p: PersonaConfig.load_with_anomaly(p)[1]),
        ("heartbeat_config.json", lambda p: HeartbeatConfig.load_with_anomaly(p)[1]),
        ("heartbeat_state.json", lambda p: HeartbeatState.load_with_anomaly(p)[1]),
        ("interests.json", lambda p: InterestSet.load_with_anomaly(p, default_path=DEFAULT_INTERESTS_PATH)[1]),
        ("reflex_arcs.json", lambda p: ReflexArcSet.load_with_anomaly(p, default_path=DEFAULT_ARCS_PATH)[1]),
    )
    for name, load in loaders:
        anomaly = load(persona_dir / name)
        if anomaly is not None:
            anomalies.append(anomaly)
    anomaly = _read_vocabulary(persona_dir / VOCABULARY_FILENAME)
    if anomaly is not None:
        anomalies.append(anomaly)

    # Auto-creating text identity scan (voice.md). load_voice() owns the
    # default template and the shared text read.
    for name in _AUTO_CREATE_TEXT_FILES:
        path = persona_dir / name
        if not path.exists():
            continue  # Missing voice.md is fine — created on first chat turn.
        from brain.chat.voice import load_voice

        _, anomaly = load_voice(persona_dir)
        if anomaly is not None:
            anomalies.append(anomaly)
        break  # load_voice checks voice.md by name; only one auto-create file

    # Optional text reference scan (voicecraft.md, future doc files) through the shared text read.
    # Skip silently if missing (the text read would create an empty file). Heal from .bak if damaged (a NUL byte or bad UTF-8: an
    # empty file is not damaged where the default is empty, #838 spec 2.2); no auto-create.
    for name in _OPTIONAL_TEXT_FILES:
        path = persona_dir / name
        if not path.exists():
            continue  # Optional file; absence is not an anomaly.
        # Pass an empty-string default: when no backup is valid, the heal resets the file to empty rather than fabricating
        # content. The anomaly signals the loss; the user can restore the original from VCS. The persona folder is not passed
        # yet (step 9, one alarm-log row per anomaly, B5Q3), so until then no damaged copy is kept: a voicecraft.md with a NUL
        # byte or invalid UTF-8 and no valid backup is reset to empty (today it is left alone). #838 step 8, P4.
        anomaly = read_text_result(path, default=lambda: "").anomaly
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
        if not db_path.exists():
            continue
        try:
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
                    # closing(): the connection's own `with` only commits; an open handle blocks a rename on Windows (#779)
                    with closing(sqlite3.connect(str(db_path))) as conn:
                        result = conn.execute("PRAGMA integrity_check").fetchall()
                    if result != [("ok",)]:
                        detail = "; ".join(str(row[0]) for row in result)
                        raise BrainIntegrityError(str(db_path), detail)
                    from brain.works.store import WorksStore

                    WorksStore(db_path).schema_version()
        except (BrainIntegrityError, sqlite3.DatabaseError) as exc:
            detail = exc.detail if isinstance(exc, BrainIntegrityError) else str(exc)
            anomalies.append(
                BrainAnomaly(
                    timestamp=datetime.now(UTC),
                    file=db_name,
                    kind="sqlite_integrity_fail",
                    action="alarmed_unrecoverable",
                    quarantine_path=None,
                    likely_cause="disk",
                    detail=detail[:500],
                )
            )

    return anomalies
