"""Reflex — autonomous emotional-threshold creative expression.

Its design (the 2026-04-24 week-4 reflex design) was never committed and is lost (#797).
This module ships the types, loaders, and engine scaffold. run_tick
evaluation + firing logic lands in Task 2.
"""

from __future__ import annotations

import logging
import string
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from brain.bridge.provider import LLMProvider
from brain.dev_constants import MONOLOGUE_UNRETRIEVED_TYPES
from brain.emotion import engine
from brain.emotion.vocabulary import canonical_name, pool_by_canonical_name
from brain.emotion.vocabulary import get as registered_emotion
from brain.health.entries import Items, Parts
from brain.health.json_io import (
    DryRunReads,
    JsonRead,
    Recovery,
    dry_kwargs,
    read_json,
    read_json_result,
    write_json,
)
from brain.memory.store import Memory, MemoryStore
from brain.utils.emotion import format_emotion_summary
from brain.utils.memory import days_since_human
from brain.utils.time import iso_utc, parse_iso_utc, within_cooldown

if TYPE_CHECKING:
    from brain.health.anomaly import BrainAnomaly

logger = logging.getLogger(__name__)

# The reflex arcs file shipped with the package: a persona with none starts from it, and a reset of a damaged one writes it. The
# health walker passes it to `ReflexArcSet.load_with_anomaly` (#838 step 8; the older spellings of this path are not moved).
DEFAULT_ARCS_PATH = Path(__file__).parent / "default_reflex_arcs.json"

_ALLOWED_CREATED_BY = ("og_migration", "brain_emergence", "user_authored")

# How many of the newest active memories an arc prompt's `memory_summary` prints. The tick loads exactly this many
# rows, and `_format_memory_summary` keeps exactly this many.
_MEMORY_SUMMARY_COUNT = 3


# ---------- Types ----------


@dataclass(frozen=True)
class ReflexArc:
    """Definition of one emotional-threshold-triggered arc."""

    name: str
    description: str
    trigger: Mapping[str, float]
    days_since_human_min: float
    cooldown_hours: float
    action: str
    output_memory_type: str
    prompt_template: str
    created_by: Literal["og_migration", "brain_emergence", "user_authored"] = "og_migration"
    created_at: datetime = field(default_factory=lambda: datetime(1970, 1, 1, tzinfo=UTC))

    # No `extra` for unknown member names: nothing saves a loaded arc, so the file itself keeps them.

    @classmethod
    def from_dict(cls, data: dict) -> ReflexArc:
        """Construct an arc from a dict. Raises KeyError/ValueError on invalid input."""
        required = (
            "name",
            "description",
            "trigger",
            "days_since_human_min",
            "cooldown_hours",
            "action",
            "output_memory_type",
            "prompt_template",
        )
        for key in required:
            if key not in data:
                raise KeyError(f"ReflexArc missing required key: {key!r}")

        trigger_raw = data["trigger"]
        if not isinstance(trigger_raw, dict) or not trigger_raw:
            raise ValueError(f"ReflexArc {data.get('name')!r}: trigger must be non-empty dict")
        # Keys are canonical emotion names, the key space of the engine's read. Two spellings of one
        # emotion keep the higher threshold: every threshold must be met, so "above both" is "above the higher".
        # Only this in-memory arc is canonical; the file it was read from is not rewritten.
        trigger = pool_by_canonical_name({str(k): float(v) for k, v in trigger_raw.items()})

        created_by = data.get("created_by", "og_migration")
        if created_by not in _ALLOWED_CREATED_BY:
            raise ValueError(
                f"ReflexArc {data.get('name')!r}: created_by must be one of "
                f"{_ALLOWED_CREATED_BY}, got {created_by!r}"
            )

        created_at_raw = data.get("created_at")
        if created_at_raw is None:
            created_at = datetime(1970, 1, 1, tzinfo=UTC)
        else:
            created_at = parse_iso_utc(str(created_at_raw))

        return cls(
            name=str(data["name"]),
            description=str(data["description"]),
            trigger=trigger,
            days_since_human_min=float(data["days_since_human_min"]),
            cooldown_hours=float(data["cooldown_hours"]),
            action=str(data["action"]),
            output_memory_type=str(data["output_memory_type"]),
            prompt_template=str(data["prompt_template"]),
            created_by=created_by,
            created_at=created_at,
        )

    def to_dict(self) -> dict:
        """Serialize for writing back to reflex_arcs.json."""
        return {
            "name": self.name,
            "description": self.description,
            "trigger": dict(self.trigger),
            "days_since_human_min": self.days_since_human_min,
            "cooldown_hours": self.cooldown_hours,
            "action": self.action,
            "output_memory_type": self.output_memory_type,
            "prompt_template": self.prompt_template,
            "created_by": self.created_by,
            "created_at": iso_utc(self.created_at),
        }


@dataclass(frozen=True)
class ArcFire:
    """Record of one arc firing."""

    arc_name: str
    fired_at: datetime  # tz-aware UTC
    trigger_state: Mapping[str, float]
    output_memory_id: str | None  # None for dry_run
    extra: tuple[tuple[str, object], ...] = ()  # members this app does not know, written back as read (#838 3.13)

    def to_dict(self) -> dict:
        return {
            **dict(self.extra),
            "arc": self.arc_name,
            "fired_at": iso_utc(self.fired_at),
            "trigger_state": dict(self.trigger_state),
            "output_memory_id": self.output_memory_id,
        }

    @classmethod
    def from_dict(cls, data: dict) -> ArcFire:
        return cls(
            arc_name=str(data["arc"]),
            fired_at=parse_iso_utc(data["fired_at"]),
            trigger_state={str(k): float(v) for k, v in data.get("trigger_state", {}).items()},
            output_memory_id=data.get("output_memory_id"),
            extra=tuple((k, v) for k, v in data.items() if k not in ("arc", "fired_at", "trigger_state", "output_memory_id")),
        )


# The entries of reflex_arcs.json and reflex_log.json (#838 3.13, 3.16). An arc is named by its name, a fire by arc and time.
_ARC_ENTRIES = Parts({"arcs": Items(ReflexArc.from_dict, name=lambda raw: raw["name"])})
_FIRE_ENTRIES = Parts({"fires": Items(ArcFire.from_dict, name=lambda raw: (raw["arc"], raw["fired_at"]))})


def read_reflex_arcs(
    path: Path,
    *,
    default_path: Path,
    dry_reads: DryRunReads | None = None,
    persona_dir: Path | None = None,
) -> JsonRead:
    """The one read of a persona's reflex_arcs.json: a damaged one is repaired arc by arc; a reset writes the bundled default."""

    def _default_factory() -> dict:
        # The bundled default: an absent or corrupt package file is an install bug, so it raises.
        return read_json(default_path, recover=Recovery.RAISE)  # json-io: ok -- 3.12 (bundled default)

    return read_json_result(
        path, default=_default_factory, recover=Recovery.HEAL, entries=_ARC_ENTRIES, dry_reads=dry_reads, persona_dir=persona_dir
    )


@dataclass(frozen=True)
class ArcSkipped:
    """Record of one arc evaluated-but-not-fired."""

    arc_name: str
    # trigger_not_met | days_since_human_too_low | cooldown_active | single_fire_cap | no_arcs_defined
    # | template_emotion_absent (the prompt template names an emotion with no value)
    reason: str


@dataclass(frozen=True)
class ReflexResult:
    """Outcome of a single reflex evaluation pass."""

    arcs_fired: tuple[ArcFire, ...]
    arcs_skipped: tuple[ArcSkipped, ...]
    would_fire: str | None  # dry-run only
    dry_run: bool
    evaluated_at: datetime


# ---------- Storage ----------


def _arcs_with_known_names(
    arcs: list[ReflexArc], persona_dir: Path, dry_reads: DryRunReads | None = None
) -> tuple[ReflexArc, ...]:
    """The arcs whose trigger names her vocabulary can hold (spec section 6: trigger names are checked when read), in one batch.

    A name her vocabulary has passes; reading a trigger adds no name (`names_known`: a default arc names a feeling a persona may
    not have grown, and that must not mint an entry). An arc with a trigger name her vocabulary lacks is left out of this load
    with one warning: dropping only the name would make the arc fire on fewer conditions than the file says. Such an arc could
    not fire anyway (the engine's read hides a name outside her vocabulary). The file is not rewritten.
    """
    from brain.emotion import vocabulary_access

    used = vocabulary_access.names_known(
        persona_dir, [name for arc in arcs for name in arc.trigger], **dry_kwargs(dry_reads)
    )
    kept: list[ReflexArc] = []
    for arc in arcs:
        refused = sorted(name for name in arc.trigger if used.get(name) is None)
        if refused:
            logger.warning("reflex arc %r left out: its trigger names %s are not in her vocabulary and cannot be added", arc.name, ", ".join(refused))
            continue
        kept.append(arc)
    return tuple(kept)


@dataclass(frozen=True)
class ReflexArcSet:
    """Loaded set of ReflexArc definitions."""

    arcs: tuple[ReflexArc, ...]

    @classmethod
    def load_with_anomaly(
        cls, path: Path, *, default_path: Path, dry_reads: DryRunReads | None = None, persona_dir: Path | None = None
    ) -> tuple[ReflexArcSet, BrainAnomaly | None]:
        """Load arcs with self-healing from .bak rotation if corrupt.

        With ``dry_reads`` (a ``--dry-run`` command's collector) nothing is healed (the anomaly is None), a damaged file is recorded in
        the collector, and the reads of ``bridge.json`` and her vocabulary file the trigger names need are read without repair.

        Returns (instance, anomaly_or_None).
          - Missing file → load from default_path, no anomaly.
          - Damaged file (a bad arc included) → repaired arc by arc (``read_reflex_arcs``), the damaged one kept under
            damaged_files/ of ``persona_dir``.
        """
        if not path.exists():
            logger.info(
                "reflex arcs file %s not found, using defaults (created automatically as the persona evolves)",
                path,
            )
        res = read_reflex_arcs(path, default_path=default_path, dry_reads=dry_reads, persona_dir=persona_dir)
        data, anomaly = res.data, res.anomaly

        arcs = [ReflexArc.from_dict(raw) for raw in data["arcs"]]
        return cls(arcs=_arcs_with_known_names(arcs, path.parent, dry_reads)), anomaly

    @classmethod
    def load(
        cls, path: Path, *, default_path: Path, dry_reads: DryRunReads | None = None, persona_dir: Path | None = None
    ) -> ReflexArcSet:
        """Load arcs from path; on corrupt file, heal (restore or reset), log WARNING. ``dry_reads``: see ``load_with_anomaly``."""
        instance, anomaly = cls.load_with_anomaly(
            path, default_path=default_path, dry_reads=dry_reads, persona_dir=persona_dir
        )
        if anomaly is not None:
            logger.warning(
                "ReflexArcSet anomaly detected: %s action=%s file=%s",
                anomaly.kind,
                anomaly.action,
                anomaly.file,
            )
        return instance


@dataclass(frozen=True)
class ReflexLog:
    """Fire-history log for one persona.

    Stored as a single JSON object ``{"version": 1, "fires": [...]}`` —
    atomic-rewrite, not append-only JSONL.  Corruption recovery delegates
    to ``read_json_result`` (HEAL) + ``.bak`` rotation; ``write_json`` keeps up
    to three rolling backups for the adaptive-treatment layer.
    """

    fires: tuple[ArcFire, ...] = field(default_factory=tuple)
    extra: tuple[tuple[str, object], ...] = ()  # the file's members this app does not know, written back as read

    @classmethod
    def load(cls, path: Path, *, dry_reads: DryRunReads | None = None, persona_dir: Path | None = None) -> ReflexLog:
        """Load the log; a damaged one is repaired fire by fire, log WARNING. With ``dry_reads`` (a ``--dry-run`` command's collector)
        nothing is written or healed: a damaged file is read from its backups and recorded in the collector."""
        def _default_factory() -> dict:
            return {"version": 1, "fires": []}

        _res = read_json_result(
            path,
            default=_default_factory,
            recover=Recovery.HEAL,
            entries=_FIRE_ENTRIES,
            dry_reads=dry_reads,
            persona_dir=persona_dir,
        )
        data, anomaly = _res.data, _res.anomaly
        if anomaly is not None:
            logger.warning(
                "ReflexLog anomaly detected: %s action=%s file=%s",
                anomaly.kind,
                anomaly.action,
                anomaly.file,
            )
        fires = tuple(ArcFire.from_dict(f) for f in data["fires"])
        return cls(fires=fires, extra=tuple((k, v) for k, v in data.items() if k not in ("version", "fires")))

    def save(self, path: Path, *, persona_dir: Path | None = None) -> None:
        """Atomic save via .bak rotation (write_json)."""
        from brain.health.adaptive import compute_treatment
        payload = {
            **dict(self.extra),
            "version": 1,
            "fires": [f.to_dict() for f in self.fires],
        }
        treatment = compute_treatment(path.parent, path.name)
        write_json(path, payload, backups=treatment.backup_count, persona_dir=persona_dir)

    def last_fire_for_arc(self, arc_name: str) -> datetime | None:
        """Return the most recent fired_at for the given arc, or None."""
        most_recent: datetime | None = None
        for fire in self.fires:
            if fire.arc_name != arc_name:
                continue
            if most_recent is None or fire.fired_at > most_recent:
                most_recent = fire.fired_at
        return most_recent

    def appended(self, fire: ArcFire) -> ReflexLog:
        """Return a new ReflexLog with `fire` appended."""
        return replace(self, fires=self.fires + (fire,))


# ---------- Engine ----------


@dataclass
class ReflexEngine:
    """Autonomous emotional-threshold creative expression engine."""

    store: MemoryStore
    provider: LLMProvider
    persona_name: str
    persona_system_prompt: str
    arcs_path: Path
    log_path: Path
    default_arcs_path: Path

    def run_tick(
        self, *, trigger: str = "manual", dry_run: bool = False, dry_reads: DryRunReads | None = None
    ) -> ReflexResult:
        """Evaluate arcs against current state, fire at most one per tick. A dry run reads without repairing (#838 S99):
        ``dry_reads`` is the command's collector (a dry run called without one makes its own)."""
        now = datetime.now(UTC)
        reads = DryRunReads.of(dry_run, dry_reads, self.log_path.parent)

        arc_set = ReflexArcSet.load(
            self.arcs_path, default_path=self.default_arcs_path, persona_dir=self.arcs_path.parent, **dry_kwargs(reads)
        )
        log = ReflexLog.load(self.log_path, persona_dir=self.log_path.parent, **dry_kwargs(reads))

        if not arc_set.arcs:
            return ReflexResult(
                arcs_fired=(),
                arcs_skipped=(ArcSkipped(arc_name="", reason="no_arcs_defined"),),
                would_fire=None,
                dry_run=dry_run,
                evaluated_at=now,
            )

        live_engine = engine.engine_for(self.log_path.parent)
        # Readers show absent while a recovery rebuild is pending. Accepted edge: while a recovery rebuild is
        # pending or retrying, read() returns nothing and no arc fires.
        emotions = engine.short_values(live_engine.read())
        # log_path lives at the persona dir root, so its parent IS the
        # persona dir — same pattern used at line 450 below for prompt
        # composition. days_since_human reads the user's last turn from the
        # conversation files under it (the later of the active buffers and the archive).
        days_since = days_since_human(now, persona_dir=self.log_path.parent, read_only=dry_run)

        eligible, skipped = self._evaluate(
            arc_set.arcs,
            emotions,
            days_since,
            log,
            now,
            feels_high=live_engine.feels_high,
        )

        if not eligible:
            return ReflexResult(
                arcs_fired=(),
                arcs_skipped=tuple(skipped),
                would_fire=None,
                dry_run=dry_run,
                evaluated_at=now,
            )

        winner = self._rank(eligible, emotions, log, now)
        losers = [a for a in eligible if a.name != winner.name]
        skipped.extend(ArcSkipped(arc_name=a.name, reason="single_fire_cap") for a in losers)

        if dry_run:
            return ReflexResult(
                arcs_fired=(),
                arcs_skipped=tuple(skipped),
                would_fire=winner.name,
                dry_run=True,
                evaluated_at=now,
            )

        from brain.bridge import (
            cli_throttle,  # local import: avoids a circular dependency on brain.bridge
        )

        with cli_throttle.background_slot() as slot:
            if not slot:
                return ReflexResult(
                    arcs_fired=(),
                    arcs_skipped=tuple(skipped),
                    would_fire=None,
                    dry_run=False,
                    evaluated_at=now,
                )

            # Only the rows the prompt prints, and only now that a prompt is about to be rendered.
            recent_memories = self.store.list_active(limit=_MEMORY_SUMMARY_COUNT, exclude_types=MONOLOGUE_UNRETRIEVED_TYPES)
            fire = self._fire(winner, emotions, days_since, recent_memories, now)
            new_log = log.appended(fire)
            new_log.save(self.log_path, persona_dir=self.log_path.parent)

            return ReflexResult(
                arcs_fired=(fire,),
                arcs_skipped=tuple(skipped),
                would_fire=None,
                dry_run=False,
                evaluated_at=now,
            )

    def _evaluate(
        self,
        arcs: tuple[ReflexArc, ...],
        emotions: Mapping[str, float],
        days_since_human: float,
        log: ReflexLog,
        now: datetime,
        *,
        feels_high: Callable[[str], bool],
    ) -> tuple[list[ReflexArc], list[ArcSkipped]]:
        eligible: list[ReflexArc] = []
        skipped: list[ArcSkipped] = []

        for arc in arcs:
            if not _trigger_met(arc, emotions, feels_high=feels_high):
                skipped.append(ArcSkipped(arc_name=arc.name, reason="trigger_not_met"))
                continue
            absent = _template_emotions_absent(arc, emotions)
            if absent:
                logger.debug(
                    "reflex arc %s does not fire: its template names emotions with no value: %s",
                    arc.name,
                    ", ".join(absent),
                )
                skipped.append(ArcSkipped(arc_name=arc.name, reason="template_emotion_absent"))
                continue
            if days_since_human < arc.days_since_human_min:
                skipped.append(ArcSkipped(arc_name=arc.name, reason="days_since_human_too_low"))
                continue
            # Every fire, not only the latest: one written while the clock ran ahead must not hide a real one (#1002).
            if any(f.arc_name == arc.name and within_cooldown(f.fired_at, now, arc.cooldown_hours) for f in log.fires):
                skipped.append(ArcSkipped(arc_name=arc.name, reason="cooldown_active"))
                continue
            eligible.append(arc)

        return eligible, skipped

    def _rank(
        self,
        eligible: list[ReflexArc],
        emotions: Mapping[str, float],
        log: ReflexLog,
        now: datetime,
    ) -> ReflexArc:
        """Highest aggregate threshold-excess wins; ties broken by longest-since-fire.

        The sum of each trigger emotion's value minus the arc's own threshold. The thresholds are used only to order
        eligible arcs; what makes an arc eligible is `engine.feels_high`, and every trigger emotion of an eligible
        arc is present in `emotions`.
        """

        def key(arc: ReflexArc) -> tuple[float, float]:
            excess = sum(emotions[e] - t for e, t in arc.trigger.items())
            last = log.last_fire_for_arc(arc.name)
            seconds_since = (now - last).total_seconds() if last is not None else float("inf")
            return (excess, seconds_since)

        return max(eligible, key=key)

    def _fire(
        self,
        arc: ReflexArc,
        emotions: Mapping[str, float],
        days_since_human: float,
        recent_memories: list,
        now: datetime,
        *,
        dry_run: bool = False,
    ) -> ArcFire:
        """Render prompt → call LLM → write memory → return ArcFire."""
        context = _PromptContext(emotions)
        context["persona_name"] = self.persona_name
        context["days_since_human"] = f"{days_since_human:.1f}"
        context["emotion_summary"] = format_emotion_summary(emotions)
        context["memory_summary"] = _format_memory_summary(recent_memories)

        prompt = arc.prompt_template.format_map(context)
        raw = self.provider.generate(prompt, system=self.persona_system_prompt)

        trigger_state = {e: emotions[e] for e in arc.trigger}

        # P3 retention rework, Change 1: reflex arc output is reflexive
        # self-behavior with moderate retention value, not the ~0.0 the
        # emotions={} default would otherwise produce. A journal-shaped arc
        # output gets the journal_entry importance (6.0) for parity with
        # add_journal's direct-write path.
        reflex_importance = 6.0 if arc.output_memory_type == "journal_entry" else 4.0
        mem = Memory.create_new(
            content=raw,
            memory_type=arc.output_memory_type,
            domain="us",
            emotions={},
            importance=reflex_importance,
            metadata={
                "arc_name": arc.name,
                "trigger_state": trigger_state,
                "fired_at": iso_utc(now),
                "provider": self.provider.name(),
            },
        )
        from brain.memory.pending import route_write

        # route_write self-classifies by memory_type: a journal_entry arc output
        # bypasses the gate (deliberate type → direct to memories.db); other arc
        # output types are gated (enqueued).
        route_write(self.store, mem, source="reflex")

        # Spec §3.4: when reflex fires a journal-shaped arc, emit
        # journal_entry_added to behavioral_log so the brain sees the trajectory.
        # Best-effort: log failure does NOT prevent the reflex fire (memory
        # write is the load-bearing operation).
        if arc.output_memory_type == "journal_entry" and not dry_run:
            from brain.behavioral.log import append_behavioral_event

            persona_dir = self.log_path.parent
            try:
                append_behavioral_event(
                    persona_dir / "behavioral_log.jsonl",
                    kind="journal_entry_added",
                    name=mem.id,
                    timestamp=now,
                    source="reflex_arc",
                    reflex_arc_name=arc.name,
                    emotional_state=dict(emotions),
                )
            except (OSError, ValueError) as exc:
                logger.warning("reflex fire: behavioral_log append failed: %s", exc)

        # D-reflection Task 17: emit reflex_firing initiate candidate (gated).
        # Best-effort: gate/emit failure does NOT prevent the reflex fire.
        if not dry_run:
            _emit_reflex_candidate(
                persona_dir=self.log_path.parent,
                arc=arc,
                trigger_state=trigger_state,
                mem_id=mem.id,
                now=now,
            )

        return ArcFire(
            arc_name=arc.name,
            fired_at=now,
            trigger_state=trigger_state,
            output_memory_id=mem.id,
        )


class _PromptContext(dict):
    """Format context for an arc's prompt template.

    A placeholder naming an emotion resolves by canonical name, so ``{comfort-seeking}`` reads the
    ``comfort_seeking`` channel of the engine's read; any other missing placeholder renders "0".
    """

    def __init__(self, emotions: Mapping[str, float]) -> None:
        super().__init__()
        self._emotion_text = {
            name: f"{value:.1f}" for name, value in pool_by_canonical_name(emotions).items()
        }

    def __missing__(self, key: str) -> str:
        return self._emotion_text.get(canonical_name(key), "0")


def _trigger_met(
    arc: ReflexArc,
    emotions: Mapping[str, float],
    *,
    feels_high: Callable[[str], bool],
) -> bool:
    """Whether every emotion the arc's trigger names is present in `emotions` and high by `feels_high`
    (`engine.feels_high`); the arc's threshold numbers are not compared."""
    for name in arc.trigger:
        # Accepted edge: a hand-edited arc with a threshold of 0 or below used to fire on a missing emotion because
        # a missing value read as 0.0. A missing emotion fails the trigger, so such an arc waits
        # until the emotion has a value and is high. The crystallizer refuses thresholds below 5.0, so only
        # hand-edited arc files are affected.
        if name not in emotions or not feels_high(name):
            return False
    return True


def _template_emotions_absent(arc: ReflexArc, emotions: Mapping[str, float]) -> list[str]:
    """The emotions the arc's prompt template names that have no value in `emotions`.

    A placeholder names an emotion when its canonical name is in the vocabulary registry, the test `read()` applies.
    It has a value when the pooled emotions hold that canonical name, which is the lookup `_PromptContext` renders by,
    so `{Love}` while `love` is present has a value. Other placeholders are not looked at: they render "0".
    A template that does not parse names no emotion here; it fails where it fails today, at `format_map`.
    """
    try:
        fields = [f for _, f, _, _ in string.Formatter().parse(arc.prompt_template) if f]
    except ValueError:
        return []
    pooled = pool_by_canonical_name(emotions)
    absent: list[str] = []
    for placeholder in fields:
        name = placeholder.split(".")[0].split("[")[0]
        canonical = canonical_name(name)
        if registered_emotion(canonical) is not None and canonical not in pooled:
            absent.append(canonical)
    return absent


def _format_memory_summary(memories: list) -> str:
    top = list(memories)[:_MEMORY_SUMMARY_COUNT]
    return "\n".join(f"- {m.content[:140]}" for m in top)


def _emit_reflex_candidate(
    *,
    persona_dir: Path,
    arc: ReflexArc,
    trigger_state: dict[str, float],
    mem_id: str,
    now: datetime,
) -> None:
    """Gate-check and emit a reflex_firing initiate candidate.

    Builds a minimal Protocol-satisfying adapter from the arc fire data.
    Best-effort: any exception is logged at WARNING; the reflex fire
    already succeeded before this is called.

    Field mapping for ReflexFiringLike:
    - pattern_id                  = arc.name
    - confidence                  = 1.0 (threshold-based firing is deterministic)
    - flinch_intensity            = max trigger_state value (highest emotional intensity)
    - linked_memory_ids           = [mem_id] (the output memory just written)
    - triggered_by_companion_outbound = False (reflex is autonomously triggered)
    - ts                          = now
    """
    try:
        from brain.initiate.new_sources import (
            check_shared_meta_gates,
            emit_reflex_firing_candidate,
            gate_reflex_firing,
            load_gate_thresholds,
            write_gate_rejection,
        )

        # Build a minimal Protocol-conformant adapter.
        @dataclass
        class _ReflexFiringAdapter:
            pattern_id: str
            confidence: float
            flinch_intensity: float
            linked_memory_ids: list[str]
            triggered_by_companion_outbound: bool
            ts: datetime

        flinch = max(trigger_state.values(), default=0.0)
        firing = _ReflexFiringAdapter(
            pattern_id=arc.name,
            confidence=1.0,
            flinch_intensity=flinch,
            linked_memory_ids=[mem_id],
            triggered_by_companion_outbound=False,
            ts=now,
        )

        thresholds = load_gate_thresholds(persona_dir)

        gate_ok, gate_reason = gate_reflex_firing(persona_dir, firing=firing, thresholds=thresholds)
        if not gate_ok:
            write_gate_rejection(
                persona_dir,
                ts=now,
                source="reflex_firing",
                source_id=mem_id,
                gate_name=gate_reason or "unknown",
                threshold_value=0.0,
                observed_value=0.0,
            )
            return

        meta_ok, meta_reason = check_shared_meta_gates(
            persona_dir,
            source="reflex_firing",
            now=now,
            is_rest_state=False,
            thresholds=thresholds,
        )
        if not meta_ok:
            write_gate_rejection(
                persona_dir,
                ts=now,
                source="reflex_firing",
                source_id=mem_id,
                gate_name=meta_reason or "unknown",
                threshold_value=0.0,
                observed_value=0.0,
            )
            return

        emit_reflex_firing_candidate(persona_dir, firing=firing, firing_log_id=mem_id, now=now)

    except Exception as exc:  # noqa: BLE001
        logger.warning("reflex fire: initiate candidate emit failed: %s", exc)
