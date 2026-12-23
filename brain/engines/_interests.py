"""Interest dataclass + InterestSet persistence.

Shared by brain.engines.research AND the interest-ingestion hook in
brain.engines.heartbeat, so it lives in its own module rather than
inside research.py.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from brain.health.entries import Items, Parts, Value
from brain.health.json_io import DryRunReads, Recovery, read_json, read_json_result, write_json
from brain.utils.file_lock import file_lock
from brain.utils.time import iso_utc, parse_iso_utc

if TYPE_CHECKING:
    from brain.health.anomaly import BrainAnomaly

logger = logging.getLogger(__name__)

# The interests file shipped with the package: a persona with none starts from it, and a reset of a damaged one writes it. The
# health walker passes it to `InterestSet.load_with_anomaly` (#838 step 8; the older spellings of this path are not moved).
DEFAULT_INTERESTS_PATH = Path(__file__).parent / "default_interests.json"

_VALID_SCOPES = ("internal", "external", "either")
Scope = Literal["internal", "external", "either"]

# The member names an entry and the file have that this app knows. Any other is carried through a save as it was read.
_ENTRY_KEYS = frozenset(
    {
        "id", "topic", "pull_score", "scope", "related_keywords", "notes", "first_seen", "last_fed", "last_researched_at",
        "feed_count", "source_types", "status", "origin",
    }
)
_FILE_KEYS = frozenset({"version", "interests"})


@contextmanager
def interests_lock(path: Path) -> Iterator[None]:
    """Hold the lock every writer of ``interests.json`` takes around its read..save (pass 2's spawn, the heartbeat's keyword
    bump, the voice seed, and the final apply of the research step and the weekly sweep). It is the shared ``file_lock``
    sidecar ``interests.json.lock``, not re-entrant, and never held across a model call: a writer that calls a model between
    its first read and its save re-reads under this lock and applies its own change to that fresh copy."""
    with file_lock(path):
        yield


@dataclass(frozen=True)
class Interest:
    """One persona-level curiosity — topic + pull_score + scope + keywords."""

    id: str
    topic: str
    pull_score: float
    scope: Scope
    related_keywords: tuple[str, ...]
    notes: str
    first_seen: datetime  # tz-aware UTC
    last_fed: datetime  # tz-aware UTC
    last_researched_at: datetime | None
    feed_count: int
    source_types: tuple[str, ...]
    status: str = "active"  # "active" | "dormant"
    origin: str = "bootstrap"  # bootstrap | conversation | side_quest | sweep
    extra: tuple[tuple[str, object], ...] = ()  # members this app does not know, written back as read (#838 3.13)

    @classmethod
    def from_dict(cls, data: dict) -> Interest:
        required = (
            "id",
            "topic",
            "pull_score",
            "scope",
            "related_keywords",
            "notes",
            "first_seen",
            "last_fed",
            "feed_count",
            "source_types",
        )
        for key in required:
            if key not in data:
                raise KeyError(f"Interest missing required key: {key!r}")

        scope = data["scope"]
        if scope not in _VALID_SCOPES:
            raise ValueError(
                f"Interest {data.get('topic')!r}: scope must be one of {_VALID_SCOPES}, got {scope!r}"
            )

        last_researched_raw = data.get("last_researched_at")
        last_researched = parse_iso_utc(last_researched_raw) if last_researched_raw else None

        status = str(data.get("status", "active"))
        if status not in ("active", "dormant"):
            raise ValueError(
                f"Interest {data.get('topic')!r}: status must be active|dormant, got {status!r}"
            )

        return cls(
            id=str(data["id"]),
            topic=str(data["topic"]),
            pull_score=float(data["pull_score"]),
            scope=scope,
            related_keywords=tuple(str(k) for k in data["related_keywords"]),
            notes=str(data["notes"]),
            first_seen=parse_iso_utc(data["first_seen"]),
            last_fed=parse_iso_utc(data["last_fed"]),
            last_researched_at=last_researched,
            feed_count=int(data["feed_count"]),
            source_types=tuple(str(s) for s in data["source_types"]),
            status=status,
            origin=str(data.get("origin", "bootstrap")),
            extra=tuple((k, v) for k, v in data.items() if k not in _ENTRY_KEYS),
        )

    def to_dict(self) -> dict:
        return {
            **dict(self.extra),
            "id": self.id,
            "topic": self.topic,
            "pull_score": self.pull_score,
            "scope": self.scope,
            "related_keywords": list(self.related_keywords),
            "notes": self.notes,
            "first_seen": iso_utc(self.first_seen),
            "last_fed": iso_utc(self.last_fed),
            "last_researched_at": (
                iso_utc(self.last_researched_at) if self.last_researched_at else None
            ),
            "feed_count": self.feed_count,
            "source_types": list(self.source_types),
            "status": self.status,
            "origin": self.origin,
        }


def _check_version(value: object) -> None:
    if type(value) is not int:
        raise ValueError(f"interests version must be a number, got {value!r}")


# The entries of interests.json (#838 3.13, 3.16): each item of `interests`, named by its `id`, and the two parts every version
# of the app wrote. Every read of the file goes through `InterestSet`, which passes this.
_ENTRIES = Parts(
    {
        "version": Value(_check_version, default=lambda: 1),
        "interests": Items(Interest.from_dict, name=lambda raw: raw["id"]),
    }
)


@dataclass(frozen=True)
class InterestSet:
    """Loaded set of Interest records, with atomic save + helper queries."""

    interests: tuple[Interest, ...] = field(default_factory=tuple)
    extra: tuple[tuple[str, object], ...] = ()  # the file's members this app does not know, written back as read

    @classmethod
    def load_with_anomaly(
        cls, path: Path, *, default_path: Path, dry_reads: DryRunReads | None = None, persona_dir: Path | None = None
    ) -> tuple[InterestSet, BrainAnomaly | None]:
        """Load with self-healing from .bak rotation if corrupt. With ``dry_reads`` (a ``--dry-run`` command's collector) nothing
        is healed: the walk's copy is read and a damaged file is recorded in the collector.

        Returns (instance, anomaly_or_None).
          - Missing file → load from default_path, no anomaly.
          - Damaged file (a bad entry, a part missing, or bytes that do not parse) → repaired entry by entry: the good entries
            stay, a damaged one comes from the newest backup that has it, else it is left out; the file is restored or reset
            whole only when nothing in it can be read. The damaged file is kept under damaged_files/ of ``persona_dir``.
        """
        def _default_factory() -> dict:
            # The bundled default: an absent or corrupt package file is an install bug, so it raises.
            return read_json(default_path, recover=Recovery.RAISE)  # json-io: ok -- 3.12 (bundled default)

        res = read_json_result(
            path,
            default=_default_factory,
            recover=Recovery.HEAL,
            entries=_ENTRIES,
            dry_reads=dry_reads,
            persona_dir=persona_dir,
        )
        return cls._from_data(res.data), res.anomaly

    @classmethod
    def _from_data(cls, data: dict) -> InterestSet:
        return cls(
            interests=tuple(Interest.from_dict(raw) for raw in data["interests"]),
            extra=tuple((k, v) for k, v in data.items() if k not in _FILE_KEYS),
        )

    @classmethod
    def load(
        cls, path: Path, *, default_path: Path, dry_reads: DryRunReads | None = None, persona_dir: Path | None = None
    ) -> InterestSet:
        """Load interests; on a damaged file, repair it (``load_with_anomaly``), log WARNING. ``dry_reads``: see there."""
        source_path = path if path.exists() else default_path
        if source_path != path:
            logger.info(
                "interests file %s not found, using defaults (created automatically as the persona evolves)",
                path,
            )
            return cls._from_data(read_json(default_path, recover=Recovery.RAISE))  # json-io: ok -- 3.12 (bundled default)

        instance, anomaly = cls.load_with_anomaly(
            path, default_path=default_path, dry_reads=dry_reads, persona_dir=persona_dir
        )
        if anomaly is not None:
            logger.warning(
                "InterestSet anomaly detected: %s action=%s file=%s",
                anomaly.kind,
                anomaly.action,
                anomaly.file,
            )
        return instance

    def save(self, path: Path, *, persona_dir: Path | None = None) -> None:
        """Atomic save via .bak rotation (write_json)."""
        from brain.health.adaptive import compute_treatment

        payload = {**dict(self.extra), "version": 1, "interests": [i.to_dict() for i in self.interests]}
        treatment = compute_treatment(path.parent, path.name)
        write_json(path, payload, backups=treatment.backup_count, persona_dir=persona_dir)

    def find_by_topic(self, topic: str) -> Interest | None:
        lower = topic.lower()
        for i in self.interests:
            if i.topic.lower() == lower:
                return i
        return None

    def bump(
        self, topic: str, *, amount: float, now: datetime, revive_threshold: float = 6.0
    ) -> InterestSet:
        """Return a new InterestSet with topic's pull_score nudged.

        Unknown topics return self unchanged (caller decides whether to add).

        If the interest is dormant and its new pull_score >= revive_threshold,
        it will be revived to active status.
        """
        out: list[Interest] = []
        matched = False
        lower = topic.lower()
        for i in self.interests:
            if i.topic.lower() == lower:
                matched = True
                new_score = i.pull_score + amount
                new_status = i.status
                if i.status == "dormant" and new_score >= revive_threshold:
                    new_status = "active"
                out.append(
                    replace(
                        i,
                        pull_score=new_score,
                        last_fed=now,
                        feed_count=i.feed_count + 1,
                        status=new_status,
                    )
                )
            else:
                out.append(i)
        if not matched:
            return self
        return replace(self, interests=tuple(out))

    def list_eligible(
        self, *, pull_threshold: float, cooldown_hours: float, now: datetime
    ) -> list[Interest]:
        """Return interests past pull_threshold + past cooldown.

        Sorted by pull_score desc, then by last_researched_at ascending
        (never-researched beats ever-researched on equal pull_score).
        """
        out: list[Interest] = []
        for i in self.interests:
            if i.status != "active":
                continue
            if i.pull_score < pull_threshold:
                continue
            if i.last_researched_at is not None:
                hours_since = (now - i.last_researched_at).total_seconds() / 3600.0
                if hours_since < cooldown_hours:
                    continue
            out.append(i)

        def sort_key(i: Interest) -> tuple[float, float]:
            last = i.last_researched_at
            # never-researched: very old effective timestamp
            ts = last.timestamp() if last is not None else 0.0
            return (-i.pull_score, ts)

        return sorted(out, key=sort_key)

    def upsert(self, interest: Interest) -> InterestSet:
        """Return a new InterestSet with interest added or replaced (by id)."""
        out = [i for i in self.interests if i.id != interest.id]
        out.append(interest)
        return replace(self, interests=tuple(out))


def spawn_interest(
    interests: InterestSet,
    *,
    topic: str,
    keywords: tuple[str, ...],
    why: str,
    origin: str,
    now: datetime,
    pull_threshold: float = 6.0,
) -> tuple[InterestSet, bool]:
    """Dedup-guarded interest creation. Returns (new_set, created).

    Casefold topic match vs ALL existing (active + dormant): a dormant match
    is bumped (revive path) instead of duplicated; an active match is a no-op
    (returns created=False). New interests seed at pull_threshold - 1.0 so
    they need organic bumps before firing.
    """
    key = topic.strip().casefold()
    if not key:
        return interests, False
    for i in interests.interests:
        if i.topic.strip().casefold() == key:
            if i.status == "dormant":
                return interests.bump(i.topic, amount=0.1, now=now,
                                      revive_threshold=pull_threshold), False
            return interests, False
    new = Interest(
        id=f"{origin}-{abs(hash(key)):016x}",
        topic=topic.strip(),
        pull_score=pull_threshold - 1.0,
        scope="either",
        related_keywords=tuple(k.strip() for k in keywords if k.strip())[:5],
        notes=why.strip()[:280],
        first_seen=now, last_fed=now, last_researched_at=None,
        feed_count=0, source_types=(origin,), status="active", origin=origin,
    )
    return replace(interests, interests=interests.interests + (new,)), True
