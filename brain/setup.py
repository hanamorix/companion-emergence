"""Persona setup — testable pure functions used by `nell init`.

The `nell init` CLI subcommand wraps these in an interactive wizard.
The functions themselves are pure (no input(), no print() except via
provided callbacks) so they unit-test cleanly without a tty.

Three things every persona needs to start working correctly:

  1. A persona directory at <KINDLED_HOME>/personas/<name>/.
  2. A persona_config.json with user_name set so the ingest extractor
     can disambiguate the user from historical figures (Bug A from the
     2026-05-05 audit-3).
  3. A voice.md (optional but recommended). When absent, the chat
     engine falls back to brain.chat.voice.DEFAULT_VOICE_TEMPLATE.

This module exposes:

  - validate_persona_name(name) — refuses path-traversal etc.
  - write_persona_config(persona_dir, user_name, ...) — writes the
    config preserving any existing fields.
  - install_voice_template(persona_dir, choice) — copies a starter
    voice.md (the example template) or leaves the file absent
    so the default applies.
  - VOICE_TEMPLATES — the catalogue of available starters.

`brain.cli._init_handler` orchestrates these from argparse + tty I/O.
"""

from __future__ import annotations

from pathlib import Path

from brain.paths import validate_persona_name as validate_persona_name
from brain.utils.atomic_write import save_with_backup_text

VOICE_TEMPLATE_DEFAULT = "default"
VOICE_TEMPLATE_EXAMPLE = "example"
VOICE_TEMPLATE_SKIP = "skip"

VOICE_TEMPLATES = {
    VOICE_TEMPLATE_DEFAULT: (
        "Use the framework's generic DEFAULT_VOICE_TEMPLATE on first "
        "chat. You can author voice.md later by writing your own file."
    ),
    VOICE_TEMPLATE_EXAMPLE: (
        "Copy the example voice.md as a starting point. Edit it to replace "
        "the example identity with your persona's own."
    ),
    VOICE_TEMPLATE_SKIP: (
        "Same as 'default' — no voice.md will be written. Provided for "
        "scripts that want to be explicit."
    ),
}

# The names a template had before: an older app's wizard and existing scripts still send them (#853).
_FORMER_VOICE_TEMPLATE_NAMES = {"nell-example": VOICE_TEMPLATE_EXAMPLE}


def current_voice_template_name(name: str) -> str:
    """The template's current name for `name`, which may be a former one. Any other name comes back unchanged."""
    return _FORMER_VOICE_TEMPLATE_NAMES.get(name, name)


def write_persona_config(
    persona_dir: Path,
    *,
    user_name: str | None,
    provider: str | None = None,
    searcher: str | None = None,
    mcp_audit_log_level: str | None = None,
    user_pronouns: str | None = None,
) -> Path:
    """Write or update <persona_dir>/persona_config.json with user_name.

    Preserves any existing fields when the file is already present —
    this lets `nell init` run safely after `nell migrate --install-as`,
    or be re-run to change just the user_name.

    user_pronouns: a preset key ("she/her", "he/him", "they/them").
    Unknown keys are silently ignored — the field is left at its current
    value rather than storing a bad dict.

    Returns the config path.
    """
    from brain.persona_config import PersonaConfig

    persona_dir.mkdir(parents=True, exist_ok=True)
    config_path = persona_dir / "persona_config.json"
    cfg = PersonaConfig.load(config_path, persona_dir=persona_dir)
    if user_name is not None:
        cfg.user_name = user_name.strip() or None
    if provider is not None:
        cfg.provider = provider
    if searcher is not None:
        cfg.searcher = searcher
    if mcp_audit_log_level is not None:
        cfg.mcp_audit_log_level = mcp_audit_log_level
    if user_pronouns is not None:
        from brain.pronouns import PRESETS, to_dict

        if user_pronouns in PRESETS:
            cfg.user_pronouns = to_dict(PRESETS[user_pronouns])
    cfg.save(config_path, persona_dir=persona_dir)
    return config_path


def install_voice_template(
    persona_dir: Path,
    template: str,
) -> Path | None:
    """Drop a starter voice.md into the persona dir based on `template`.

    Returns the written voice.md path, or None when no file is written
    (the framework's DEFAULT_VOICE_TEMPLATE applies on first chat).

    Args:
        persona_dir: Target persona's dir.
        template: One of VOICE_TEMPLATES keys ("default" / "skip" leave
            no file; "example" copies the example voice.md as a
            starting point, which the user is expected to edit), or a
            former name of one ("nell-example").

    The example template is packaged inside the brain wheel at
    ``brain/voice_templates/example-voice.md`` and read via
    :mod:`importlib.resources`, so this works whether the framework
    is installed from source, from a wheel, or from inside the
    Phase 7 bundled NellFace.app.
    """
    template = current_voice_template_name(template)
    if template not in VOICE_TEMPLATES:
        raise ValueError(
            f"unknown voice template {template!r} — must be one of {sorted(VOICE_TEMPLATES.keys())}"
        )

    persona_dir.mkdir(parents=True, exist_ok=True)
    voice_path = persona_dir / "voice.md"

    if template in (VOICE_TEMPLATE_DEFAULT, VOICE_TEMPLATE_SKIP):
        return None

    if template == VOICE_TEMPLATE_EXAMPLE:
        from importlib.resources import files

        try:
            content = (
                files("brain.voice_templates").joinpath("example-voice.md").read_text(encoding="utf-8")
            )
        except (FileNotFoundError, ModuleNotFoundError) as exc:
            raise FileNotFoundError(
                "The example voice template is not packaged with this install of brain. "
                "Reinstall from a recent wheel, or use template='default'."
            ) from exc
        # The shared atomic text writer with its chain, so a voice.md that is already there (a re-run of `nell init`) is
        # kept as `voice.md.bak1` (#838 spec 7.4). Same bytes as the old `write_text` (utf-8, platform newlines).
        # [#838 E9] A symlinked voice.md is replaced by a regular file, as the bridge's accept endpoint has done since #477.
        save_with_backup_text(voice_path, content, persona_dir=persona_dir)
        return voice_path

    # Defensive — the membership check above should make this unreachable
    raise ValueError(f"unhandled voice template {template!r}")
