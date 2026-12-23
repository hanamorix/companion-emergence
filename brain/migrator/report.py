"""Migration report formatting + source-manifest writer."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from brain.health.json_io import write_json
from brain.migrator.install_swap import INSTALL_AS_NEEDS_FORCE
from brain.migrator.left_out import LeftOut
from brain.migrator.og import FileManifest
from brain.migrator.transform import SkippedMemory

SourceKind = Literal["nellbrain", "emergence-kit", "companion-emergence"]

# PLACEHOLDER WORDING (#838): the final texts are the owner's.
_COMPLETE_HEADLINE = "Migration complete."
_INCOMPLETE_HEADLINE = "Import incomplete: part of the source could not be read or could not be used."
_ADVICE_AFTER_INSTALL = (
    "A new import builds the kindled anew, so put these files right and run the same command again with --force. The "
    "kindled installed now is then replaced and kept as a backup beside it."
)
_ADVICE_AFTER_OUTPUT = (
    "A new import starts over, so put these files right and run the same command again with --force. The output folder "
    "written now is then replaced and kept as a backup beside it."
)


def _count(value: int | None) -> str:
    return "not counted" if value is None else f"{value:,}"  # PLACEHOLDER WORDING (#838)


@dataclass(frozen=True)
class MigrationReport:
    """Aggregated outcome of a single migrator run."""

    memories_migrated: int | None  # None here and below: the database's rows could not be counted (`uncounted`)
    memories_skipped: list[SkippedMemory]
    edges_migrated: int | None
    edges_skipped: int
    elapsed_seconds: float
    source_manifest: list[FileManifest]
    next_steps_inspect_cmds: list[str]
    next_steps_install_cmd: str
    reflex_arcs_migrated: int = 0
    reflex_arcs_skipped_reason: str | None = None
    interests_migrated: int = 0
    interests_skipped_reason: str | None = None
    vocabulary_emotions_migrated: int = 0
    vocabulary_skipped_reason: str | None = None
    crystallizations_migrated: int | None = 0
    crystallizations_skipped_reason: str | None = None
    creative_dna_migrated: bool = False
    creative_dna_skipped_reason: str | None = None
    journal_memories_retagged: int = 0
    journal_memories_skipped_reason: str | None = None
    legacy_files_preserved: int = 0
    legacy_files_missing: int = 0
    legacy_skipped_reason: str | None = None
    legacy_integrity_issues: list[str] = field(default_factory=list)
    soul_candidates_migrated: int = 0
    soul_candidates_skipped_missing_memory_id: int = 0
    soul_candidates_skipped_reason: str | None = None
    reflex_log_fires_migrated: int = 0
    reflex_log_skipped_reason: str | None = None
    # NEW in v0.0.18 — kept at end for backwards-compat positional construction:
    bytes_copied: int = 0
    source_kind: SourceKind = "nellbrain"
    left_out: list[LeftOut] = field(default_factory=list)  # any item makes the import incomplete
    uncounted: list[LeftOut] = field(default_factory=list)  # copied as they are, their rows not countable
    output_run: bool = False  # written to an `--output` folder, not installed

    @property
    def headline(self) -> str:
        return _INCOMPLETE_HEADLINE if self.left_out else _COMPLETE_HEADLINE

    @property
    def advice(self) -> str | None:
        """What to do about an incomplete import; None for a complete one."""
        if not self.left_out:
            return None
        return _ADVICE_AFTER_OUTPUT if self.output_run else _ADVICE_AFTER_INSTALL

    def to_json(self) -> str:
        """Serialise the report to a JSON string suitable for machine parsing.

        The payload includes a kind discriminator key ("MigrationReport")
        so consumers can detect the message type without inspecting the shape.
        Nested dataclasses (e.g. SkippedMemory) are recursively converted
        to dicts by dataclasses.asdict.
        """
        payload = asdict(self)
        payload["kind"] = "MigrationReport"
        payload["headline"] = self.headline
        payload["advice"] = self.advice
        return json.dumps(payload, default=str)


def format_report(report: MigrationReport) -> str:
    """Return the human-readable report text (printed + written to migration-report.md)."""
    lines: list[str] = []
    lines.append(report.headline)
    lines.append("")
    lines.append(
        f"  Memories:       {_count(report.memories_migrated)} migrated, "
        f"{len(report.memories_skipped):,} skipped"
    )
    lines.append(
        f"  Hebbian edges:  {_count(report.edges_migrated)} migrated, {report.edges_skipped:,} skipped"
    )
    lines.append(
        f"  Reflex arcs:    {report.reflex_arcs_migrated:,} migrated"
        + (
            f" (skipped: {report.reflex_arcs_skipped_reason})"
            if report.reflex_arcs_skipped_reason
            else ""
        )
    )
    lines.append(
        f"  Vocabulary:     {report.vocabulary_emotions_migrated:,} emotions migrated"
        + (
            f" (skipped: {report.vocabulary_skipped_reason})"
            if report.vocabulary_skipped_reason
            else ""
        )
    )
    lines.append(
        f"  Interests:      {report.interests_migrated:,} migrated"
        + (
            f" (skipped: {report.interests_skipped_reason})"
            if report.interests_skipped_reason
            else ""
        )
    )
    lines.append(
        f"  Crystallizations: {_count(report.crystallizations_migrated)} migrated"
        + (
            f" (skipped: {report.crystallizations_skipped_reason})"
            if report.crystallizations_skipped_reason
            else ""
        )
    )
    lines.append(
        "  Creative DNA:   "
        + ("migrated" if report.creative_dna_migrated else "not migrated")
        + (
            f" (skipped: {report.creative_dna_skipped_reason})"
            if report.creative_dna_skipped_reason
            else ""
        )
    )
    lines.append(
        f"  Journal:        {report.journal_memories_retagged:,} memories retagged"
        + (
            f" (skipped: {report.journal_memories_skipped_reason})"
            if report.journal_memories_skipped_reason
            else ""
        )
    )
    lines.append(
        f"  Legacy files:   {report.legacy_files_preserved:,} preserved, "
        f"{report.legacy_files_missing:,} missing"
        + (f" (skipped: {report.legacy_skipped_reason})" if report.legacy_skipped_reason else "")
    )
    if report.legacy_integrity_issues:
        lines.append(
            f"  ⚠ Legacy integrity: {len(report.legacy_integrity_issues)} "
            f"file(s) byte-mismatched after copy:"
        )
        for issue in report.legacy_integrity_issues:
            lines.append(f"      {issue}")
    lines.append(
        f"  Soul candidates: {report.soul_candidates_migrated:,} migrated"
        + (
            f", {report.soul_candidates_skipped_missing_memory_id:,} skipped (missing memory_id)"
            if report.soul_candidates_skipped_missing_memory_id
            else ""
        )
        + (
            f" (error: {report.soul_candidates_skipped_reason})"
            if report.soul_candidates_skipped_reason
            else ""
        )
    )
    lines.append(
        f"  Reflex fires:   {report.reflex_log_fires_migrated:,} migrated"
        + (
            f" (skipped: {report.reflex_log_skipped_reason})"
            if report.reflex_log_skipped_reason
            else ""
        )
    )
    lines.append(f"  Elapsed:        {report.elapsed_seconds:.1f}s")
    lines.append("")

    if report.memories_skipped:
        lines.append(f"Skipped memories ({len(report.memories_skipped)}):")
        counts = Counter(s.reason for s in report.memories_skipped)
        for reason, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"  - {n} {reason}")
        lines.append("")

    if report.source_manifest:
        lines.append("Source manifest:")
        for m in report.source_manifest:
            lines.append(
                f"  {m.relative_path:<32} {m.size_bytes:>12,} bytes  sha256={m.sha256[:12]}..."
            )
        lines.append("")

    if report.next_steps_inspect_cmds or report.next_steps_install_cmd:
        lines.append("Next steps:")
        step = 1
        if report.next_steps_inspect_cmds:
            lines.append(f"  {step}. Inspect the output:")
            for cmd in report.next_steps_inspect_cmds:
                lines.append(f"       {cmd}")
            step += 1
        if report.next_steps_install_cmd:
            if step > 1:
                lines.append("")
            # A kindled that was installed is started; anything else is still to be installed.  # wording: owner, end of build
            started = "nell chat " in report.next_steps_install_cmd
            lines.append(f"  {step}. Start it:" if started else f"  {step}. When satisfied, install as a persona:")
            lines.append(f"       {report.next_steps_install_cmd}")
            if "--install-as" in report.next_steps_install_cmd:
                lines.append(f"       {INSTALL_AS_NEEDS_FORCE}")

    if report.uncounted:
        lines.append("")
        lines.append("Databases whose rows could not be counted:")  # PLACEHOLDER WORDING (#838)
        lines.extend(f"  - {item.file}: {item.reason}" for item in report.uncounted)

    if report.left_out:
        lines.append("")
        lines.append("Left out because it could not be read or could not be used:")  # PLACEHOLDER WORDING (#838)
        lines.extend(f"  - {item.file}: {item.reason}" for item in report.left_out)
        lines.append("")
        lines.append(report.advice)

    return "\n".join(lines) + "\n"


def write_source_manifest(
    path: Path,
    manifest: list[FileManifest],
    *,
    migrated_at_utc: str | None = None,
    lived_age_hours_at_migration: float = 0.0,
    persona_dir: Path | None = None,
) -> None:
    """Write source-manifest.json with every FileManifest entry + a generation timestamp."""
    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "migrated_at_utc": migrated_at_utc or datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "lived_age_hours_at_migration": lived_age_hours_at_migration,
        "files": [
            {
                "relative_path": m.relative_path,
                "size_bytes": m.size_bytes,
                "sha256": m.sha256,
                "mtime_utc": m.mtime_utc,
            }
            for m in manifest
        ],
    }
    write_json(path, payload, backups=3, persona_dir=persona_dir)
