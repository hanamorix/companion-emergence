"""Learned patterns that mean the same (#854): the closest standing pattern is found by embedding, and one model
call judges the pairs that are very close. `check_stored` is the job over the stored ones."""
from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import NamedTuple

from brain import dev_constants, prompt_strings
from brain.attunement.schemas import LearnedPattern
from brain.attunement.store import checked_ids, mark_checked, merge_patterns, read_learned_patterns
from brain.health.parse_failures import record_parse_failure
from brain.memory import embeddings
from brain.utils.llm_output import find_json_object_block, loads_json_object

log = logging.getLogger(__name__)

_PROMPT = prompt_strings.register("attunement.same.judge_system_prompt")


class _Note(NamedTuple):
    id: str
    category: str
    text: str


# Process memory only. None = the embedding failed: skipped until restart.
_VECTORS: dict[tuple[str, str], object] = {}


def _note(pattern: LearnedPattern) -> _Note:
    words = re.sub(r"^[a-z_-]+:", "", pattern.canonical_key).replace("-", " ").replace("_", " ")
    return _Note(pattern.id, pattern.category, " ".join(f"{words}: {pattern.description}".split()))


def _vectors(provider: embeddings.EmbeddingProvider, notes: Iterable[_Note]) -> dict:
    """The vectors of ``notes`` that have one, the missing ones computed, none while a reply is in flight."""
    from brain.bridge import cli_throttle

    found = {}
    for note in notes:
        key = (note.id, note.text)
        if key not in _VECTORS:
            cli_throttle.wait_for_no_reply_in_flight()
            if cli_throttle.shutdown_requested():  # a closing app does not wait for vectors
                raise cli_throttle.ShutdownDeferred("stopping: no more patterns are embedded")
            try:
                _VECTORS[key] = provider.embed(note.text)
            except Exception:  # noqa: BLE001
                log.warning("attunement: embedding a pattern failed; skipped until restart", exc_info=True)
                _VECTORS[key] = None
        if _VECTORS[key] is not None:
            found[note] = _VECTORS[key]
    return found


def _closest(provider, note: _Note, pool: list[_Note]) -> tuple[float, _Note | None]:
    vectors = _vectors(provider, [note, *pool])
    if note not in vectors:
        return 0.0, None
    scored = ((embeddings.cosine_similarity(vectors[note], vectors[o]), o) for o in pool if o in vectors)
    return max(scored, key=lambda s: s[0], default=(0.0, None))


def _collect(provider, walk: Iterable[tuple[_Note, list[_Note]]]) -> tuple[list[tuple[_Note, _Note]], set[str]]:
    """Walk (note, patterns it may match) until the call is full: the pairs at or above the cut, and the ids below it."""
    pairs: list[tuple[_Note, _Note]] = []
    below: set[str] = set()
    for note, pool in walk:
        if not _vectors(provider, [note]):
            continue
        score, other = _closest(provider, note, pool)
        if score < dev_constants.ATTUNEMENT_SAME_PATTERN_CUT:
            below.add(note.id)
            continue
        pairs.append((note, other))
        if len(pairs) == dev_constants.ATTUNEMENT_SAME_PATTERN_PAIRS:
            break
    return pairs, below


def _ask(persona_dir: Path, pairs: list[tuple[_Note, _Note]]) -> dict[str, str]:
    """One call over ``pairs``: {new id: old id} of those judged the same. Whatever cannot be read is "new"."""
    if not pairs:
        return {}
    from brain.bridge.model_tier import TIER_BACKGROUND_CLASSIFIER, build_tier_provider

    user = "\n\n".join(
        f"PAIR {n} ({new.category}):\nNEW: {new.text}\nOLD: {old.text}" for n, (new, old) in enumerate(pairs, 1)
    )
    reply = build_tier_provider(persona_dir, TIER_BACKGROUND_CLASSIFIER).generate(user, system=_PROMPT)
    try:
        answers = loads_json_object(find_json_object_block(reply, prefer_key="answers") or "")["answers"]
        same = {int(a["n"]) for a in answers if str(a["verdict"]).strip().lower() == "same"}
    except (ValueError, KeyError, TypeError, OverflowError) as exc:  # OverflowError: int(inf)
        record_parse_failure(persona_dir, site="attunement_same_pattern", raw=reply, error=f"unreadable: {exc}")
        return {}
    return {new.id: old.id for n, (new, old) in enumerate(pairs, 1) if n in same}


def check_stored(persona_dir: Path, *, should_pause: Callable[[], bool]) -> bool:
    """One run of the job: unchecked patterns, newest first, each against the closest earlier one, until one call is
    full. False when paused. A call that is refused or fails raises and leaves its pairs unchecked."""
    from brain.bridge import cli_throttle

    standing = [_note(p) for p in read_learned_patterns(persona_dir)]
    checked = checked_ids(persona_dir)
    paused = False
    provider = embeddings.get_ready_embedding_provider()

    def walk():
        nonlocal paused
        for i in reversed(range(len(standing))):
            note = standing[i]
            if note.id in checked:
                continue
            if should_pause():
                paused = True
                return
            pool = [o for o in standing[:i] if o.category == note.category]
            for other in (note, *pool):  # embedded here, so a pause or a stop is seen between two embeddings
                if (other.id, other.text) not in _VECTORS and should_pause():
                    paused = True
                    return
                _vectors(provider, [other])
            yield note, pool

    pairs, below = _collect(provider, walk())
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
        merge_patterns(persona_dir, new_id, old_id)
    mark_checked(persona_dir, {new.id for new, _ in pairs} - same.keys())
    return True
