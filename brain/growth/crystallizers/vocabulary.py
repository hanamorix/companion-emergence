"""Vocabulary crystallizer.

Mines active memories for recurring emotional configurations that are strong,
repeated, and not already named in the current vocabulary. This deliberately
uses a deterministic local heuristic instead of LLM naming so growth ticks are
safe, testable, and cheap in private/local development.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from typing import TYPE_CHECKING

from brain.emotion import vocabulary
from brain.emotion.engine_utils import feelings_of, half_life_of
from brain.emotion.vocabulary import canonical_name
from brain.growth.proposal import EmotionProposal
from brain.memory.store import Memory, MemoryStore

if TYPE_CHECKING:
    from brain.emotion.engine import EmotionEngine

logger = logging.getLogger(__name__)

VOCABULARY_CRYSTALLIZER_STATUS = "implemented"
_FALLBACK_LOGGED = False  # the narrower read's failure is logged once per process
_MIN_EVIDENCE_MEMORIES = 3
_MIN_EMOTION_INTENSITY = 6.0
_MAX_EVIDENCE_MEMORIES = 5


@dataclass
class _Cluster:
    key: frozenset[str]
    display_order: tuple[str, str]
    memories: list[Memory]
    scores: list[float]


def crystallize_vocabulary(
    store: MemoryStore,
    *,
    current_vocabulary_names: set[str],
    eng: EmotionEngine | None,
) -> list[EmotionProposal]:
    """Mine memory + relational dynamics for novel emotional configurations.

    The first implementation detects a repeated two-emotion blend: at least
    three active memories whose two strongest emotions are both intense. It
    returns at most one proposal per tick, matching the growth rate limit.
    ``eng`` is the live emotion engine, whose faded values pick and score the
    two strongest emotions, or None for the stored values.
    """
    clusters = _cluster_active_memories(_candidate_memories(store), eng=eng)
    current_names = {canonical_name(name) for name in current_vocabulary_names}

    proposals: list[EmotionProposal] = []
    for cluster in sorted(clusters.values(), key=_cluster_rank, reverse=True):
        if len(cluster.memories) < _MIN_EVIDENCE_MEMORIES:
            continue
        first, second = cluster.display_order
        # #174: mint the canonical spelling so a reversed pair can never be a new name.
        name = canonical_name(f"{first}_{second}_blend")
        if name in current_names:
            continue
        evidence = tuple(mem.id for mem in sorted(cluster.memories, key=_oldest_first))[
            :_MAX_EVIDENCE_MEMORIES
        ]
        score = min(1.0, sum(cluster.scores) / len(cluster.scores) / 10.0)
        proposals.append(
            EmotionProposal(
                name=name,
                description=(
                    f"A recurring blend of {first} and {second}: moments where both "
                    "emotions are strongly present together rather than appearing alone."
                ),
                decay_half_life_days=(_half_life(first, eng) + _half_life(second, eng)) / 2.0,
                evidence_memory_ids=evidence,
                score=score,
                relational_context="recurring emotional configuration in us memories",
            )
        )
        break

    return proposals


def _cluster_active_memories(
    memories: list[Memory], *, eng: EmotionEngine | None
) -> dict[frozenset[str], _Cluster]:
    clusters: dict[frozenset[str], _Cluster] = {}
    for memory in sorted(memories, key=_oldest_first):
        top = sorted(feelings_of(memory, eng).feelings.items(), key=lambda item: item[1], reverse=True)[:2]
        if len(top) < 2:
            continue
        if top[0][1] < _MIN_EMOTION_INTENSITY or top[1][1] < _MIN_EMOTION_INTENSITY:
            continue
        order = (top[0][0].lower(), top[1][0].lower())
        key = frozenset(order)
        cluster = clusters.get(key)
        if cluster is None:
            cluster = _Cluster(key=key, display_order=order, memories=[], scores=[])
            clusters[key] = cluster
        cluster.memories.append(memory)
        cluster.scores.append((float(top[0][1]) + float(top[1][1])) / 2.0)
    return clusters


def _oldest_first(memory: Memory) -> tuple:
    """Oldest first, tied times by id: the order the store's read gives, so the clustering never depends on the order rows come in
    (`list_active` is newest first; a coarse Windows clock ties times)."""
    return memory.created_at, memory.id


def _candidate_memories(store: MemoryStore) -> list[Memory]:
    """The memories that can join a cluster (#784 A4 item 4): those with two stored feelings at the intensity floor.

    Nothing usable is left out: a stored value is never below its faded value, and two merged spellings carry their mean, which is
    never above the larger one. A SQLite without `json_each` (before 3.38) raises `OperationalError`: logged once, then every active
    memory is read, as before.
    """
    global _FALLBACK_LOGGED
    try:
        return store.list_active_with_strong_feelings(_MIN_EMOTION_INTENSITY, 2)
    except sqlite3.OperationalError as exc:
        if not _FALLBACK_LOGGED:
            _FALLBACK_LOGGED = True
            logger.warning("vocabulary crystallizer: the narrower read failed (%s); reading every active memory instead", exc)
        return store.list_active()


def _half_life(name: str, eng: EmotionEngine | None) -> float:
    """A parent feeling's half-life in days (#784 A4 item 3): the engine's, or without one the same order on this process's copy of
    her vocabulary (her number, a null going on to the table, then the default)."""
    if eng is not None:
        return eng.half_life(name)
    entry = vocabulary.get(name)
    return half_life_of(canonical_name(name), None if entry is None else entry.decay_half_life_days)


def _cluster_rank(cluster: _Cluster) -> tuple[int, float]:
    mean_score = sum(cluster.scores) / len(cluster.scores) if cluster.scores else 0.0
    return len(cluster.memories), mean_score
