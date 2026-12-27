"""Learned patterns that mean the same (#854): the closest standing pattern is found by embedding, and one model
call judges the pairs that are very close. `check_candidates` runs before new patterns are stored, `check_stored` is
the job over the stored ones."""
from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import NamedTuple

from brain import dev_constants, prompt_strings
from brain.attunement.schemas import LearnedPattern, PatternCandidate, pattern_id
from brain.attunement.store import merge_patterns, read_learned_patterns
from brain.health.parse_failures import record_parse_failure
from brain.memory import embeddings
from brain.utils.llm_output import find_json_object_block, loads_json_object

log = logging.getLogger(__name__)

_PROMPT = prompt_strings.register("attunement.same.judge_system_prompt")
_JOB = "attunement_same_pattern"


class _Note(NamedTuple):
    id: str
    category: str
    text: str


# Process memory only. None = the embedding failed: skipped until restart.
_VECTORS: dict[tuple[str, str], object] = {}


def _note(pid: str, pattern: LearnedPattern | PatternCandidate) -> _Note:
    words = re.sub(r"^[a-z_-]+:", "", pattern.canonical_key).replace("-", " ").replace("_", " ")
    return _Note(pid, pattern.category, " ".join(f"{words}: {pattern.description}".split()))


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


def _checked(persona_dir: Path) -> set[str]:
    from brain.bridge.job_progress import load_progress

    return set(load_progress(persona_dir, _JOB).get("checked", []))


def _save_checked(persona_dir: Path, ids: set[str]) -> None:
    """Add ``ids`` to the checked ones, read again here: both callers write the file."""
    from brain.bridge.job_progress import save_progress

    if ids:
        save_progress(persona_dir, _JOB, {"checked": sorted(_checked(persona_dir) | ids)})


def check_candidates(persona_dir: Path, candidates: list[PatternCandidate]) -> dict[str, str]:
    """Before the new ones among ``candidates`` are stored: {candidate pattern id: stored pattern it is the same as},
    the ``same_as`` of `merge_into_learned`. Never raises: a check that cannot run leaves them unchecked."""
    try:
        stored = read_learned_patterns(persona_dir, include_absorbed=True)
        have = {p.id for p in stored}
        new = {
            pid: _note(pid, c)
            for c in candidates
            if (pid := pattern_id(c.category, c.canonical_key)) not in have
        }
        if not new:
            return {}
        standing = [_note(p.id, p) for p in stored if p.merged_into is None]
        provider = embeddings.get_ready_embedding_provider()
        pairs, below = _collect(
            provider, ((n, [o for o in standing if o.category == n.category]) for n in new.values())
        )
        # A later candidate very close to an earlier one of this pass stays unchecked, so the job compares the two.
        notes = list(new.values())
        twins = {
            n.id
            for i, n in enumerate(notes)
            if _closest(provider, n, [o for o in notes[:i] if o.category == n.category])[0]
            >= dev_constants.ATTUNEMENT_SAME_PATTERN_CUT
        }
        # Accepted (#854): an id saved here stays checked when `merge_into_learned` then drops the candidate as
        # ungrounded; if the same key is stored later while the check cannot run, the job does not compare it.
        _save_checked(persona_dir, below - twins)
        same = _ask(persona_dir, pairs)
        _save_checked(persona_dir, {new.id for new, _ in pairs} - same.keys() - twins)
        return same
    except Exception as exc:  # noqa: BLE001  never costs the detector's result
        log.warning("attunement: same-pattern check did not run (%s: %s); stored unchecked", type(exc).__name__, exc)
        return {}


def check_stored(persona_dir: Path, *, should_pause: Callable[[], bool]) -> bool:
    """One run of the job: unchecked patterns, newest first, each against the closest earlier one, until one call is
    full. False when paused. A call that is refused or fails raises and leaves its pairs unchecked."""
    from brain.bridge import cli_throttle

    standing = [_note(p.id, p) for p in read_learned_patterns(persona_dir)]
    checked = _checked(persona_dir)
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
    _save_checked(persona_dir, below)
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
    _save_checked(persona_dir, {new.id for new, _ in pairs} - same.keys())
    return True
