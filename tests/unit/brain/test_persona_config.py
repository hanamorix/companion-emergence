"""Tests for brain.persona_config — provider + searcher routing file."""

from __future__ import annotations

from pathlib import Path

import pytest

from brain.persona_config import DEFAULT_PROVIDER, DEFAULT_SEARCHER, PersonaConfig
from tests.home_support import home_is_tmp_path  # noqa: F401  (a fixture, used by name)

pytestmark = pytest.mark.usefixtures("home_is_tmp_path")  # a heal applies 5.1's root order: the test's files are under the data home

# ---- Task 9: json_io HEAL wiring ----


def test_persona_config_load_corrupt_file_quarantines_and_resets(tmp_path: Path, caplog) -> None:
    """Corrupt JSON → defaults returned, the file reset (no damaged copy is kept until a persona folder is passed); the public `load` returns the
    defaults too and logs the anomaly."""
    path = tmp_path / "persona_config.json"
    path.write_text("{this is not json", encoding="utf-8")

    cfg, anomaly = PersonaConfig.load_with_anomaly(path)

    assert cfg.provider == DEFAULT_PROVIDER
    assert cfg.searcher == DEFAULT_SEARCHER
    assert anomaly is not None
    assert anomaly.kind == "json_parse_error"
    # Original replaced by the reset default
    assert not path.exists() or path.read_text().strip().startswith("{")  # reset default written
    # no persona folder is passed yet (#838 5.1): nothing is kept aside, and nothing beside the file
    assert not list(tmp_path.glob("persona_config.json.corrupt-*")) and not (tmp_path / "damaged_files").exists()

    public = tmp_path / "public" / "persona_config.json"
    public.parent.mkdir()
    public.write_text("{this is not json", encoding="utf-8")
    with caplog.at_level("WARNING"):
        loaded = PersonaConfig.load(public)
    assert loaded.provider == DEFAULT_PROVIDER and loaded.searcher == DEFAULT_SEARCHER
    assert any("PersonaConfig anomaly detected" in r.getMessage() for r in caplog.records)


def test_persona_config_load_corrupt_file_restores_from_bak(tmp_path: Path) -> None:
    """A valid .bak1 + corrupt live file → .bak1 content returned."""
    path = tmp_path / "persona_config.json"
    bak1 = tmp_path / "persona_config.json.bak1"
    bak1.write_text('{"provider": "ollama", "searcher": "noop"}\n', encoding="utf-8")
    path.write_text("{corrupt", encoding="utf-8")

    cfg, anomaly = PersonaConfig.load_with_anomaly(path)

    assert cfg.provider == "ollama"
    assert cfg.searcher == "noop"
    assert anomaly is not None
    assert "bak1" in anomaly.action


def test_load_missing_file_returns_defaults(tmp_path: Path) -> None:
    """No persona_config.json → defaults."""
    cfg = PersonaConfig.load(tmp_path / "nope.json")
    assert cfg.provider == DEFAULT_PROVIDER
    assert cfg.searcher == DEFAULT_SEARCHER


def test_load_well_formed_file_returns_values(tmp_path: Path) -> None:
    path = tmp_path / "persona_config.json"
    path.write_text('{"provider": "ollama", "searcher": "noop"}\n', encoding="utf-8")
    cfg = PersonaConfig.load(path)
    assert cfg.provider == "ollama"
    assert cfg.searcher == "noop"


def test_load_non_object_payload_returns_defaults(tmp_path: Path) -> None:
    path = tmp_path / "persona_config.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    cfg = PersonaConfig.load(path)
    assert cfg.provider == DEFAULT_PROVIDER
    assert cfg.searcher == DEFAULT_SEARCHER


def test_load_wrong_field_types_falls_back_per_field(tmp_path: Path) -> None:
    path = tmp_path / "persona_config.json"
    path.write_text('{"provider": 42, "searcher": "noop"}', encoding="utf-8")
    cfg = PersonaConfig.load(path)
    assert cfg.provider == DEFAULT_PROVIDER
    assert cfg.searcher == "noop"


def test_load_claude_tool_searcher_heals_to_default(tmp_path: Path) -> None:
    """Regression anchor: 'claude-tool' was a Phase-1 stub removed in the
    2026-05-07 audit P2 round (F-004). PersonaConfig's allowlist must not
    re-admit it without a corresponding implementation, otherwise the
    factory would raise NotImplementedError on dispatch. If you intentionally
    re-add 'claude-tool' as a real searcher, update KNOWN_SEARCHERS *and*
    re-implement the factory branch — then delete this test."""
    path = tmp_path / "persona_config.json"
    path.write_text('{"provider": "ollama", "searcher": "claude-tool"}', encoding="utf-8")
    cfg = PersonaConfig.load(path)
    assert cfg.searcher == DEFAULT_SEARCHER


def test_save_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "persona_config.json"
    PersonaConfig(provider="ollama", searcher="noop").save(path)

    cfg = PersonaConfig.load(path)
    assert cfg.provider == "ollama"
    assert cfg.searcher == "noop"


def test_save_is_atomic(tmp_path: Path) -> None:
    """save() writes via .new + os.replace — no partial file on crash mid-write.

    Verified indirectly: after save() returns, no per-save temp (*.new) file remains.
    """
    path = tmp_path / "persona_config.json"
    PersonaConfig(provider="claude-cli", searcher="ddgs").save(path)
    assert path.exists()
    assert not list(path.parent.glob("*.new"))


# ---- Bug A (audit-3): user_name field ----


def test_persona_config_user_name_defaults_to_none(tmp_path: Path) -> None:
    """user_name is None when not set in the config file (backward-compat
    for forkers who haven't migrated yet)."""
    cfg = PersonaConfig.load(tmp_path / "persona_config.json")
    assert cfg.user_name is None


def test_persona_config_user_name_loads_from_file(tmp_path: Path) -> None:
    import json

    p = tmp_path / "persona_config.json"
    p.write_text(json.dumps({"provider": "claude-cli", "user_name": "Hana"}))
    cfg = PersonaConfig.load(p)
    assert cfg.user_name == "Hana"


def test_persona_config_user_name_round_trips(tmp_path: Path) -> None:
    p = tmp_path / "persona_config.json"
    PersonaConfig(user_name="Hana").save(p)
    loaded = PersonaConfig.load(p)
    assert loaded.user_name == "Hana"


def test_persona_config_user_name_strips_whitespace_and_treats_empty_as_none(
    tmp_path: Path,
) -> None:
    """Whitespace-only or empty user_name → None (treated as unset)."""
    import json

    p = tmp_path / "persona_config.json"
    p.write_text(json.dumps({"user_name": "  Hana  "}))
    assert PersonaConfig.load(p).user_name == "Hana"
    p.write_text(json.dumps({"user_name": "   "}))
    assert PersonaConfig.load(p).user_name is None
    p.write_text(json.dumps({"user_name": ""}))
    assert PersonaConfig.load(p).user_name is None
    p.write_text(json.dumps({"user_name": 42}))  # wrong type
    assert PersonaConfig.load(p).user_name is None


# ---- Task 2 (user-pronouns): user_pronouns field ----


def test_user_pronouns_round_trip(tmp_path: Path) -> None:
    from brain.pronouns import PRESETS, resolve, to_dict

    path = tmp_path / "persona_config.json"
    cfg = PersonaConfig(user_pronouns=to_dict(PRESETS["he/him"]))
    cfg.save(path)
    loaded = PersonaConfig.load(path)
    assert resolve(loaded.user_pronouns) == PRESETS["he/him"]


def test_user_pronouns_malformed_falls_back_without_crash(tmp_path: Path) -> None:
    import json

    from brain.pronouns import PRESETS, resolve

    path = tmp_path / "persona_config.json"
    path.write_text(json.dumps({"user_pronouns": "not-a-dict-or-known-key"}))
    loaded = PersonaConfig.load(path)  # must not raise
    assert resolve(loaded.user_pronouns) == PRESETS["they/them"]
