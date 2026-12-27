"""Learned patterns that mean the same (#854): the closest standing pattern is found by embedding, and one model
call judges the pairs that are very close. `check_stored` is the job over the stored ones."""
from __future__ import annotations

import logging
import re
import sqlite3
from collections.abc import Callable
from pathlib import Path

import numpy as np

from brain import dev_constants, prompt_strings
from brain.attunement.store import (
    job_rows,
    mark_checked,
    merge_patterns,
    patterns_db_path,
    save_vector,
)
from brain.health.parse_failures import record_parse_failure
from brain.memory import embeddings
from brain.memory.embedding_matrix import EmbeddingMatrix
from brain.utils.llm_output import find_json_object_block, loads_json_object

log = logging.getLogger(__name__)

_PROMPT = prompt_strings.register("attunement.same.judge_system_prompt")

# The ids whose embedding failed: skipped until restart.
_FAILED: set[str] = set()


def _text(row: sqlite3.Row) -> str:
    """What is embedded and shown to the judge: the key's words and the first description."""
    words = re.sub(r"^[a-z_-]+:", "", row["canonical_key"]).replace("-", " ").replace("_", " ")
    return " ".join(f"{words}: {row['first_description']}".split())


def _embed(persona_dir: Path, provider: embeddings.EmbeddingProvider, should_pause: Callable[[], bool]) -> bool:
    """Every active pattern without a vector of this model gets one, none while a reply is in flight. False when
    paused."""
    from brain.bridge import cli_throttle

    model_id = provider.model_id()
    for row in job_rows(persona_dir, model_id):
        if row["embedded"] or row["id"] in _FAILED:
            continue
        if should_pause():
            return False
        cli_throttle.wait_for_no_reply_in_flight()
        if cli_throttle.shutdown_requested():  # a closing app does not wait for vectors
            raise cli_throttle.ShutdownDeferred("stopping: no more patterns are embedded")
        try:
            vector = np.asarray(provider.embed(_text(row)), dtype=np.float32)
        except Exception:  # noqa: BLE001
            log.warning("attunement: embedding a pattern failed; skipped until restart", exc_info=True)
            _FAILED.add(row["id"])
            continue
        save_vector(persona_dir, row, model_id, vector.tobytes())
    return True


def _ask(persona_dir: Path, pairs: list[tuple[sqlite3.Row, sqlite3.Row]]) -> dict[str, str]:
    """One call over ``pairs``: {new id: old id} of those judged the same. Whatever cannot be read is "new"."""
    if not pairs:
        return {}
    from brain.bridge.model_tier import TIER_BACKGROUND_CLASSIFIER, build_tier_provider

    user = "\n\n".join(
        f"PAIR {n} ({new['category']}):\nNEW: {_text(new)}\nOLD: {_text(old)}" for n, (new, old) in enumerate(pairs, 1)
    )
    reply = build_tier_provider(persona_dir, TIER_BACKGROUND_CLASSIFIER).generate(user, system=_PROMPT)
    try:
        answers = loads_json_object(find_json_object_block(reply, prefer_key="answers") or "")["answers"]
        same = {int(a["n"]) for a in answers if str(a["verdict"]).strip().lower() == "same"}
    except (ValueError, KeyError, TypeError, OverflowError) as exc:  # OverflowError: int(inf)
        record_parse_failure(persona_dir, site="attunement_same_pattern", raw=reply, error=f"unreadable: {exc}")
        return {}
    return {new["id"]: old["id"] for n, (new, old) in enumerate(pairs, 1) if n in same}


def check_stored(persona_dir: Path, *, should_pause: Callable[[], bool]) -> bool:
    """One run of the job: first the missing vectors, then the unchecked patterns, newest first, each against the
    closest earlier one of its category, until one call is full. False when paused. A call that is refused or fails
    raises and leaves its pairs unchecked."""
    from brain.bridge import cli_throttle

    provider = embeddings.get_ready_embedding_provider()
    if not _embed(persona_dir, provider, should_pause):
        return False
    model_id = provider.model_id()
    matrix = EmbeddingMatrix(patterns_db_path(persona_dir), model_id=model_id, table="patterns")
    ids, unit = matrix.stacked()
    place = {pid: i for i, pid in enumerate(ids)}
    standing = [row for row in job_rows(persona_dir, model_id) if row["id"] in place]
    pairs: list[tuple[sqlite3.Row, sqlite3.Row]] = []
    below: set[str] = set()
    paused = False
    for i in reversed(range(len(standing))):
        new = standing[i]
        if new["checked"]:
            continue
        if should_pause():
            paused = True
            break
        earlier = [old for old in standing[:i] if old["category"] == new["category"]]
        scores = unit @ unit[place[new["id"]]]
        old = max(earlier, key=lambda row: scores[place[row["id"]]], default=None)
        if old is None or scores[place[old["id"]]] < dev_constants.ATTUNEMENT_SAME_PATTERN_CUT:
            below.add(new["id"])
            continue
        pairs.append((new, old))
        if len(pairs) == dev_constants.ATTUNEMENT_SAME_PATTERN_PAIRS:
            break
    mark_checked(persona_dir, below)
    if paused:
        return False
    if not pairs:
        return True
    with cli_throttle.background_slot() as slot:
        if not slot:
            raise cli_throttle.ThrottleDeferred("no background slot for the same-pattern call")
        same = _ask(persona_dir, pairs)
    for new_id, old_id in same.items():
        merge_patterns(persona_dir, new_id, old_id)  # follows `merged_into`, so a merge made in this run holds
    mark_checked(persona_dir, {new["id"] for new, _ in pairs} - same.keys())
    return True
