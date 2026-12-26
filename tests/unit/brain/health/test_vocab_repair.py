"""Tests for brain.health.vocab_repair — one-time vocab stub decay fix.

TDD: one test at a time.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from brain.health.reconstruct import PLACEHOLDER_DESCRIPTION
from brain.memory.store import Memory, MemoryStore
from tests.home_support import home_is_tmp_path  # noqa: F401  (a fixture, used by name)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(str(tmp_path / "memories.db"), integrity_check=False)


def _write_vocab(tmp_path: Path, entries: list[dict]) -> Path:
    """Write a well-formed emotion_vocabulary.json to tmp_path."""
    path = tmp_path / "emotion_vocabulary.json"
    data = {"version": 1, "emotions": entries}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def _stub_entry(name: str) -> dict:
    """An entry with the OLD bad shape: placeholder desc + 1.0 half-life."""
    return {
        "name": name,
        "description": PLACEHOLDER_DESCRIPTION,
        "category": "persona_extension",
        "decay_half_life_days": 1.0,
        "intensity_clamp": 10.0,
    }


def _proper_entry(name: str, desc: str = "a real description") -> dict:
    """An entry with a real description and proper half-life."""
    return {
        "name": name,
        "description": desc,
        "category": "persona_extension",
        "decay_half_life_days": 45.0,
        "intensity_clamp": 10.0,
    }


# ---------------------------------------------------------------------------
# should_run_vocab_repair
# ---------------------------------------------------------------------------

def test_should_run_false_when_no_vocab_file(tmp_path: Path) -> None:
    """No vocab file → nothing to repair → should_run returns False."""
    from brain.health.vocab_repair import should_run_vocab_repair

    assert should_run_vocab_repair(tmp_path) is False


def test_should_run_true_when_stubs_present_no_state(tmp_path: Path) -> None:
    """Vocab with stub entries and no state file → should_run returns True."""
    from brain.health.vocab_repair import should_run_vocab_repair

    _write_vocab(tmp_path, [_stub_entry("emergence"), _proper_entry("love")])
    assert should_run_vocab_repair(tmp_path) is True


def test_should_run_true_when_state_complete_but_placeholder_remains(tmp_path: Path) -> None:
    """Complete state file no longer silences should_run while a placeholder
    description remains (#173). The old assertion ("False regardless of vocab")
    was the bug: nothing ever backfilled placeholders minted after the one-time
    repair."""
    from brain.health.vocab_repair import should_run_vocab_repair

    _write_vocab(tmp_path, [_stub_entry("emergence")])
    state = {
        "status": "complete",
        "repaired": 1,
        "described": 0,
        "completed_at": "2026-06-10T00:00:00Z",
    }
    (tmp_path / "vocab_repair_state.json").write_text(json.dumps(state), encoding="utf-8")
    assert should_run_vocab_repair(tmp_path) is True


def test_should_run_false_when_no_stubs(tmp_path: Path) -> None:
    """Vocab with zero stubs → should_run returns False."""
    from brain.health.vocab_repair import should_run_vocab_repair

    _write_vocab(tmp_path, [_proper_entry("love"), _proper_entry("joy")])
    assert should_run_vocab_repair(tmp_path) is False


# ---------------------------------------------------------------------------
# run_vocab_repair — Step 1 (half-life bump)
# ---------------------------------------------------------------------------

def test_repair_bumps_only_stub_entries(tmp_path: Path) -> None:
    """Stub entries (placeholder desc + 1.0 half-life) → bumped to 14.0.
    Proper entry (real desc, 45.0) → untouched.
    State file written with status=='complete', repaired==2.
    """
    from brain.health.vocab_repair import run_vocab_repair

    _write_vocab(tmp_path, [
        _stub_entry("emergence"),
        _stub_entry("creative_hunger"),
        _proper_entry("love"),
    ])

    store = _make_store(tmp_path)
    try:
        report = run_vocab_repair(tmp_path, store=store, provider=None)
    finally:
        store.close()

    assert report.repaired == 2
    assert report.status == "complete"

    data = json.loads((tmp_path / "emotion_vocabulary.json").read_text(encoding="utf-8"))
    by_name = {e["name"]: e for e in data["emotions"]}

    assert by_name["emergence"]["decay_half_life_days"] == 14.0
    assert by_name["creative_hunger"]["decay_half_life_days"] == 14.0
    assert by_name["love"]["decay_half_life_days"] == 45.0
    assert by_name["love"]["description"] == "a real description"

    state = json.loads((tmp_path / "vocab_repair_state.json").read_text(encoding="utf-8"))
    assert state["status"] == "complete"
    assert state["repaired"] == 2


def test_repair_idempotent(tmp_path: Path) -> None:
    """Complete state + no provider → run_vocab_repair returns early without
    touching the vocab file (Step 1 is done; Step 2 needs a provider)."""
    from brain.health.vocab_repair import run_vocab_repair

    _write_vocab(tmp_path, [_stub_entry("emergence")])
    state = {
        "status": "complete",
        "repaired": 1,
        "described": 0,
        "completed_at": "2026-06-10T00:00:00Z",
    }
    state_path = tmp_path / "vocab_repair_state.json"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    orig_vocab_mtime = (tmp_path / "emotion_vocabulary.json").stat().st_mtime

    store = _make_store(tmp_path)
    try:
        report = run_vocab_repair(tmp_path, store=store, provider=None)
    finally:
        store.close()

    assert report.status == "complete"
    assert report.repaired == 1  # from state file, not re-run

    new_mtime = (tmp_path / "emotion_vocabulary.json").stat().st_mtime
    assert new_mtime == orig_vocab_mtime


# ---------------------------------------------------------------------------
# Step 2 — fail-soft
# ---------------------------------------------------------------------------

class _FakeProvider:
    """Minimal provider stub that records calls and returns a canned response."""

    def __init__(self, response: str | None = None, raises: bool = False):
        self.calls: list[dict] = []
        self._response = response
        self._raises = raises

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        persona_dir: Path | None = None,
    ) -> str:
        self.calls.append({"prompt": prompt, "system": system})
        if self._raises:
            raise RuntimeError("simulated provider failure")
        if self._response is not None:
            return self._response
        return "{}"


def test_repair_descriptions_fail_soft(tmp_path: Path) -> None:
    """Provider raises → placeholders kept, half-life still bumped, status complete, described==0."""
    from brain.health.vocab_repair import run_vocab_repair

    _write_vocab(tmp_path, [_stub_entry("emergence"), _stub_entry("creative_hunger")])
    provider = _FakeProvider(raises=True)

    store = _make_store(tmp_path)
    try:
        report = run_vocab_repair(tmp_path, store=store, provider=provider)
    finally:
        store.close()

    assert report.repaired == 2
    assert report.described == 0
    assert report.status == "complete"

    data = json.loads((tmp_path / "emotion_vocabulary.json").read_text(encoding="utf-8"))
    by_name = {e["name"]: e for e in data["emotions"]}
    assert by_name["emergence"]["decay_half_life_days"] == 14.0
    assert by_name["creative_hunger"]["decay_half_life_days"] == 14.0
    assert by_name["emergence"]["description"] == PLACEHOLDER_DESCRIPTION
    assert by_name["creative_hunger"]["description"] == PLACEHOLDER_DESCRIPTION

    state = json.loads((tmp_path / "vocab_repair_state.json").read_text(encoding="utf-8"))
    assert state["status"] == "complete"
    assert state["described"] == 0


def test_repair_derives_descriptions(tmp_path: Path) -> None:
    """Provider returns valid JSON → placeholder descriptions are replaced.
    Proper entries are left untouched. described count == number of stubs replaced.
    """
    from brain.health.vocab_repair import run_vocab_repair

    stub_names = ["emergence", "creative_hunger"]
    _write_vocab(tmp_path, [
        _stub_entry("emergence"),
        _stub_entry("creative_hunger"),
        _proper_entry("love"),
    ])

    canned_json = json.dumps({
        "emergence": "the physical weight of grief",
        "creative_hunger": "deep drive to make something new",
    })
    provider = _FakeProvider(response=canned_json)

    store = _make_store(tmp_path)
    for name in stub_names:
        store.create(Memory.create_new(
            content=f"memory referencing {name}",
            memory_type="conversation",
            domain="us",
            emotions={name: 5.0},
        ))
    try:
        report = run_vocab_repair(tmp_path, store=store, provider=provider)
    finally:
        store.close()

    assert report.repaired == 2
    assert report.described == 2
    assert report.status == "complete"
    assert len(provider.calls) >= 1

    data = json.loads((tmp_path / "emotion_vocabulary.json").read_text(encoding="utf-8"))
    by_name = {e["name"]: e for e in data["emotions"]}

    assert by_name["emergence"]["description"] == "the physical weight of grief"
    assert by_name["creative_hunger"]["description"] == "deep drive to make something new"
    assert by_name["emergence"]["decay_half_life_days"] == 14.0
    assert by_name["love"]["description"] == "a real description"
    assert by_name["love"]["decay_half_life_days"] == 45.0


class _NoPersonaDirProvider:
    """Provider whose generate signature does NOT accept persona_dir.

    Used to verify F1: vocab_repair falls back gracefully via TypeError retry
    instead of crashing when a non-Cli provider is passed.
    """

    def __init__(self, response: str) -> None:
        self.calls: list[str] = []
        self._response = response

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        self.calls.append(prompt)
        return self._response


def test_repair_provider_without_persona_dir_kwarg(tmp_path: Path) -> None:
    """A provider whose generate() lacks persona_dir → TypeError retry → descriptions derived."""
    from brain.health.vocab_repair import run_vocab_repair

    canned = json.dumps({"emergence": "physical weight of loss"})
    provider = _NoPersonaDirProvider(response=canned)

    _write_vocab(tmp_path, [_stub_entry("emergence")])

    store = _make_store(tmp_path)
    try:
        report = run_vocab_repair(tmp_path, store=store, provider=provider)
    finally:
        store.close()

    assert report.repaired == 1
    assert report.described == 1
    assert len(provider.calls) == 1  # exactly one generate call via the fallback

    data = json.loads((tmp_path / "emotion_vocabulary.json").read_text(encoding="utf-8"))
    by_name = {e["name"]: e for e in data["emotions"]}
    assert by_name["emergence"]["description"] == "physical weight of loss"


def test_repair_no_stubs_noop(tmp_path: Path) -> None:
    """Vocab with zero stubs → state written complete, repaired==0, no LLM call."""
    from brain.health.vocab_repair import run_vocab_repair

    _write_vocab(tmp_path, [_proper_entry("love"), _proper_entry("joy")])
    provider = _FakeProvider()

    store = _make_store(tmp_path)
    try:
        report = run_vocab_repair(tmp_path, store=store, provider=provider)
    finally:
        store.close()

    assert report.repaired == 0
    assert report.status == "complete"
    assert provider.calls == [], "no LLM call when there are no stubs"

    state = json.loads((tmp_path / "vocab_repair_state.json").read_text(encoding="utf-8"))
    assert state["repaired"] == 0


# ---------------------------------------------------------------------------
# #173 — placeholders minted AFTER the one-time repair are never backfilled
# ---------------------------------------------------------------------------

def _new_placeholder_entry(name: str) -> dict:
    """An entry as reconstruct.py / persona_loader.py mint it TODAY: placeholder
    description with the already-correct 14.0 half-life."""
    return {
        "name": name,
        "description": PLACEHOLDER_DESCRIPTION,
        "category": "persona_extension",
        "decay_half_life_days": 14.0,
        "intensity_clamp": 10.0,
    }


def _complete_state(tmp_path: Path, *, repaired: int = 1, described: int = 0) -> None:
    state = {
        "status": "complete",
        "repaired": repaired,
        "described": described,
        "completed_at": "2026-06-10T00:00:00Z",
    }
    (tmp_path / "vocab_repair_state.json").write_text(json.dumps(state), encoding="utf-8")


def test_should_run_true_for_new_placeholder_after_state_complete(tmp_path: Path) -> None:
    """A 14.0-half-life placeholder minted after the one-time repair completed
    still needs a description — should_run must say so."""
    from brain.health.vocab_repair import should_run_vocab_repair

    _write_vocab(tmp_path, [_new_placeholder_entry("quiet_dread"), _proper_entry("love")])
    _complete_state(tmp_path)
    assert should_run_vocab_repair(tmp_path) is True


def test_repair_describes_new_placeholders_after_state_complete(tmp_path: Path) -> None:
    """Step 2 (describe) runs for every placeholder regardless of half-life or
    prior completion; Step 1 (the 1.0 → 14.0 bump) stays one-time."""
    from brain.health.vocab_repair import run_vocab_repair

    _write_vocab(tmp_path, [_new_placeholder_entry("quiet_dread"), _proper_entry("love")])
    _complete_state(tmp_path, repaired=1, described=1)
    provider = _FakeProvider(response=json.dumps({"quiet_dread": "a low hum of unease"}))

    store = _make_store(tmp_path)
    store.create(Memory.create_new(
        content="memory referencing quiet_dread",
        memory_type="conversation",
        domain="us",
        emotions={"quiet_dread": 5.0},
    ))
    try:
        report = run_vocab_repair(tmp_path, store=store, provider=provider)
    finally:
        store.close()

    assert report.repaired == 1  # unchanged — Step 1 did not re-run
    assert report.described == 2  # prior 1 + this run's 1
    data = json.loads((tmp_path / "emotion_vocabulary.json").read_text(encoding="utf-8"))
    by_name = {e["name"]: e for e in data["emotions"]}
    assert by_name["quiet_dread"]["description"] == "a low hum of unease"
    assert by_name["quiet_dread"]["decay_half_life_days"] == 14.0
    assert by_name["love"]["description"] == "a real description"


# ---------------------------------------------------------------------------
# #174 retroactive merge + #173 parse hardening
# ---------------------------------------------------------------------------


def test_repair_merges_variant_entries_keeping_the_described_one(tmp_path: Path) -> None:
    """#174 reopen, #801 section 3: permutation and hyphen/case twins collapse to one entry under the spelling that comes
    first in the file. The entry with a real description gives the fields; a placeholder twin is dropped."""
    from brain.health.vocab_repair import run_vocab_repair

    _write_vocab(tmp_path, [
        _stub_entry("love_grief_blend"),
        _proper_entry("grief_love_blend", "braided"),
        _proper_entry("anticipatory-grief", "dread ahead"),
        _stub_entry("Anticipatory_Grief"),
        _proper_entry("love"),
    ])
    store = _make_store(tmp_path)
    try:
        run_vocab_repair(tmp_path, store=store, provider=None)
    finally:
        store.close()

    data = json.loads((tmp_path / "emotion_vocabulary.json").read_text(encoding="utf-8"))
    by_name = {e["name"]: e for e in data["emotions"]}
    assert [e["name"] for e in data["emotions"]] == ["love_grief_blend", "anticipatory-grief", "love"]
    assert by_name["love_grief_blend"]["description"] == "braided"
    assert by_name["anticipatory-grief"]["description"] == "dread ahead"


def test_a_merge_deletes_the_heal_marker(tmp_path: Path) -> None:
    """#784 A4 item 2: a merge removes entries from her file, so it deletes the final heal's marker and the next store-carrying load
    heals again."""
    from brain.emotion import vocab_heal_marker
    from brain.health.vocab_repair import run_vocab_repair

    vocab_path = _write_vocab(tmp_path, [_proper_entry("love_grief_blend", "braided"), _stub_entry("grief_love_blend")])
    vocab_heal_marker.mark_healed(vocab_path, 0)
    store = _make_store(tmp_path)
    try:
        run_vocab_repair(tmp_path, store=store, provider=None)
    finally:
        store.close()
    assert not vocab_heal_marker.is_healed(vocab_path)


def test_repair_merges_a_stray_underscore_blend_key_with_its_twin(tmp_path: Path) -> None:
    """#800: a vocabulary file already holding `_grief_love_blend` (the old canonical_name output) is
    merged with `grief_love_blend` on the next repair run; the described entry wins, the stray key goes."""
    from brain.health.vocab_repair import run_vocab_repair

    _write_vocab(tmp_path, [
        _stub_entry("grief_love_blend"),
        _proper_entry("_grief_love_blend", "braided"),
        _proper_entry("love"),
    ])
    store = _make_store(tmp_path)
    try:
        run_vocab_repair(tmp_path, store=store, provider=None)
    finally:
        store.close()

    data = json.loads((tmp_path / "emotion_vocabulary.json").read_text(encoding="utf-8"))
    by_name = {e["name"]: e for e in data["emotions"]}
    assert set(by_name) == {"grief_love_blend", "love"}
    assert by_name["grief_love_blend"]["description"] == "braided"


def test_repair_keeps_the_spelling_of_a_lone_entry(tmp_path: Path) -> None:
    """#801 section 3: with no twin, an entry keeps the spelling in her file (it is no longer renamed to its tidied key)."""
    from brain.health.vocab_repair import run_vocab_repair

    # Parts out of sorted order: the old repair renamed this lone entry to "_grief_love_blend".
    _write_vocab(tmp_path, [_proper_entry("_love_grief_blend", "braided"), _stub_entry("emergence")])
    store = _make_store(tmp_path)
    try:
        run_vocab_repair(tmp_path, store=store, provider=None)
    finally:
        store.close()

    data = json.loads((tmp_path / "emotion_vocabulary.json").read_text(encoding="utf-8"))
    by_name = {e["name"]: e for e in data["emotions"]}
    assert set(by_name) == {"_love_grief_blend", "emergence"}
    assert by_name["_love_grief_blend"]["description"] == "braided"


def test_repair_leaves_a_nameless_placeholder_entry_out_and_bumps_the_rest(tmp_path: Path) -> None:
    """#801 step 3: a dict that carries the placeholder description but no name used to raise KeyError in Step 1. It is a
    damaged entry of her file, which the read's repair takes out (#838 3.13)."""
    from brain.health.vocab_repair import run_vocab_repair

    nameless = {"description": PLACEHOLDER_DESCRIPTION, "category": "persona_extension"}
    _write_vocab(tmp_path, [nameless, _stub_entry("emergence")])
    store = _make_store(tmp_path)
    try:
        report = run_vocab_repair(tmp_path, store=store, provider=None)
    finally:
        store.close()
    assert report.repaired == 1
    data = json.loads((tmp_path / "emotion_vocabulary.json").read_text(encoding="utf-8"))
    (kept,) = data["emotions"]
    assert kept["name"] == "emergence" and kept["decay_half_life_days"] == 14.0


def test_repair_patches_a_stub_spelled_otherwise_when_the_reply_names_it_tidied(tmp_path: Path) -> None:
    """#801 step 3: the reply is matched by tidied name, so a provider echoing `quiet_dread` describes `Quiet Dread`."""
    from brain.health.vocab_repair import run_vocab_repair

    _write_vocab(tmp_path, [_stub_entry("Quiet Dread")])
    provider = _FakeProvider(response='{"quiet_dread": "the held breath before bad news"}')
    store = _make_store(tmp_path)
    try:
        report = run_vocab_repair(tmp_path, store=store, provider=provider)
    finally:
        store.close()
    assert report.described == 1
    data = json.loads((tmp_path / "emotion_vocabulary.json").read_text(encoding="utf-8"))
    assert [(e["name"], e["description"]) for e in data["emotions"]] == [("Quiet Dread", "the held breath before bad news")]


@pytest.mark.usefixtures("home_is_tmp_path")  # a heal applies 5.1's root order: the test's files are under the data home
def test_repair_finishes_quietly_on_a_file_without_an_emotions_list(tmp_path: Path) -> None:
    """A file without the list is damaged: it is repaired (here reset, no backup) and there is nothing to work on."""
    from brain.health.vocab_repair import run_vocab_repair

    path = tmp_path / "emotion_vocabulary.json"
    path.write_text(json.dumps({"version": 1}), encoding="utf-8")
    store = _make_store(tmp_path)
    try:
        report = run_vocab_repair(tmp_path, store=store, provider=None)
    finally:
        store.close()
    assert report.status == "complete" and report.repaired == 0
    assert json.loads(path.read_text(encoding="utf-8")) == {"version": 1, "emotions": []}


@pytest.mark.usefixtures("home_is_tmp_path")
@pytest.mark.parametrize("call", ["should_run", "run"])
def test_a_damaged_vocabulary_is_repaired_and_cleaned_before_the_vocabulary_repair_works_on_it(call: str, tmp_path: Path) -> None:
    """#838 spec 3.9: both reads go through the accessor (the copy follows the restored file) and the owner's clean-up runs."""
    from brain.emotion import vocabulary
    from brain.health.vocab_repair import run_vocab_repair, should_run_vocab_repair
    from brain.utils import file_ops

    path = _write_vocab(tmp_path, [_stub_entry("emergence"), _stub_entry("Emergence"), _proper_entry("joy")])
    path.rename(path.with_name(path.name + ".bak1"))
    path.write_text("{ not json", encoding="utf-8")
    vocabulary.set_bridge_owner(True)  # tests/conftest.py puts the flag back
    if call == "should_run":
        assert should_run_vocab_repair(tmp_path) is True
    else:
        provider = _FakeProvider(response="{}")
        store = _make_store(tmp_path)
        try:
            assert run_vocab_repair(tmp_path, store=store, provider=provider).repaired == 1
        finally:
            store.close()
        assert provider.calls[0]["prompt"].count("- ") == 1  # it worked from the cleaned file: the twin is not asked about

    assert [e["name"] for e in json.loads(path.read_text(encoding="utf-8"))["emotions"]] == ["emergence"]  # the core entry is gone
    assert vocabulary.copy_matches(path, file_ops.stat_path(path).key)


@pytest.mark.no_base_failure(reason="the old repair merged in memory and so never prompted for a dropped twin; the merge now writes the file first, and this pins that the prompt still holds one name")
def test_repair_does_not_describe_a_twin_that_the_merge_dropped(tmp_path: Path) -> None:
    """The steps after the merge work from the merged file: the dropped twin is not in the provider's prompt."""
    from brain.health.vocab_repair import run_vocab_repair

    _write_vocab(tmp_path, [_stub_entry("Quiet Dread"), _stub_entry("quiet_dread")])
    provider = _FakeProvider(response='{"Quiet Dread": "held breath"}')
    store = _make_store(tmp_path)
    try:
        run_vocab_repair(tmp_path, store=store, provider=provider)
    finally:
        store.close()
    assert provider.calls[0]["prompt"].count("- ") == 1


def test_repair_raises_and_retires_nothing_when_the_half_life_bump_cannot_be_written(tmp_path: Path, monkeypatch) -> None:
    """A write the shared writer could not make must not retire Step 1: it raises, and no state file is written."""
    from brain.emotion import vocabulary_file
    from brain.health.vocab_repair import run_vocab_repair

    path = _write_vocab(tmp_path, [_stub_entry("emergence")])
    before = path.read_bytes()

    def disk_full(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(vocabulary_file, "write_json", disk_full)
    store = _make_store(tmp_path)
    try:
        with pytest.raises(OSError, match="half-life bump"):
            run_vocab_repair(tmp_path, store=store, provider=None)
    finally:
        store.close()
    assert path.read_bytes() == before
    assert not (tmp_path / "vocab_repair_state.json").exists()


def test_repair_never_overwrites_a_description_another_writer_set_since_it_looked(tmp_path: Path, monkeypatch) -> None:
    from brain.emotion import vocabulary_file
    from brain.health.vocab_repair import run_vocab_repair

    path = _write_vocab(tmp_path, [_stub_entry("emergence")])
    real = vocabulary_file.replace_fields

    def another_writer_first(vocab_path, changes, *, only_if=None, **kwargs):
        if "description" in next(iter(changes.values())):  # the description step: someone described it meanwhile
            real(vocab_path, {"emergence": {"description": "described by someone else"}})
        return real(vocab_path, changes, only_if=only_if, **kwargs)

    monkeypatch.setattr(vocabulary_file, "replace_fields", another_writer_first)
    provider = _FakeProvider(response='{"emergence": "the repair\'s words"}')
    store = _make_store(tmp_path)
    try:
        report = run_vocab_repair(tmp_path, store=store, provider=provider)
    finally:
        store.close()
    assert report.described == 0
    assert json.loads(path.read_text(encoding="utf-8"))["emotions"][0]["description"] == "described by someone else"


def test_repair_accepts_fenced_json_from_provider(tmp_path: Path) -> None:
    """#173: a ```json-fenced reply must still describe the stubs (shared extract_json_object)."""
    from brain.health.vocab_repair import run_vocab_repair

    _write_vocab(tmp_path, [_stub_entry("emergence")])
    provider = _FakeProvider(response='```json\n{"emergence": "the weight of it"}\n```')
    store = _make_store(tmp_path)
    try:
        report = run_vocab_repair(tmp_path, store=store, provider=provider)
    finally:
        store.close()

    assert report.described == 1
    data = json.loads((tmp_path / "emotion_vocabulary.json").read_text(encoding="utf-8"))
    assert data["emotions"][0]["description"] == "the weight of it"


def test_excerpt_evidence_counts_a_non_finite_valued_emotion_and_logs_no_drop(tmp_path: Path, caplog) -> None:
    """A memory whose stored value for the name is NaN still names that emotion, so it is evidence and nothing is logged.

    `create_new` drops non-finite values, so the memory is built the way a loaded row is.
    """
    import logging
    from datetime import UTC, datetime

    from brain.health.vocab_repair import _excerpts_for_name

    # The repair describes a name her vocabulary holds (a stub entry). The entry is in her file, not only in the registry: the memory
    # check of a process that is not the owner reads her file and its copy follows it (#803 step 15), so a registry-only entry is dropped.
    (tmp_path / "emotion_vocabulary.json").write_text(
        json.dumps({"version": 1, "emotions": [{"name": "ache_of_nan", "description": "d", "category": "persona_extension", "decay_half_life_days": 5.0}]}),
        encoding="utf-8",
    )
    store = _make_store(tmp_path)
    try:
        store.create(
            Memory.from_stored_row(
                id="nan-valued-row",
                content="a long ache_of_nan evening",
                memory_type="conversation",
                domain="us",
                created_at=datetime.now(UTC),
                emotions={"Ache-Of-Nan": float("nan")},
            ),
            fold=False,
        )
        with caplog.at_level(logging.DEBUG):
            excerpts = _excerpts_for_name("ache_of_nan", store)
    finally:
        store.close()

    assert excerpts == ["a long ache_of_nan evening"]
    assert not [r for r in caplog.records if "dropping emotion" in r.getMessage()]


def test_reading_excerpts_is_not_a_recall(tmp_path: Path) -> None:
    """#784 A4 item 5: the repair's excerpt search is bookkeeping, so it leaves the memories' recall count and last access alone."""
    from brain.health.vocab_repair import _excerpts_for_name

    _write_vocab(tmp_path, [_stub_entry("emergence")])
    store = _make_store(tmp_path)
    try:
        mem = Memory.create_new(content="emergence at dusk", memory_type="conversation", domain="us", emotions={"emergence": 5.0})
        store.create(mem)
        before = store.get(mem.id, bump=False)
        assert _excerpts_for_name("emergence", store) == ["emergence at dusk"]
        after = store.get(mem.id, bump=False)
    finally:
        store.close()
    assert after.recall_count == before.recall_count
    assert after.last_accessed_at == before.last_accessed_at


def _row_with_an_unregistered_name(store: MemoryStore, name: str) -> None:
    from datetime import UTC, datetime

    store.create(
        Memory.from_stored_row(
            id="row-with-unregistered-name",
            content=f"a quiet {name} evening",
            memory_type="conversation",
            domain="us",
            created_at=datetime.now(UTC),
            emotions={name: 3.0},
        ),
        fold=False,
        check_names=False,  # the row is stored as a legacy row would be: with a name her vocabulary does not hold
    )


def test_a_name_the_excerpt_search_meets_goes_through_the_check_and_is_added_as_a_stub(tmp_path: Path) -> None:
    """Spec section 6: a name read is checked; one that passes the gate and is not in her vocabulary is added as a placeholder stub."""
    from brain.emotion import vocabulary
    from brain.health.reconstruct import PLACEHOLDER_DESCRIPTION
    from brain.health.vocab_repair import _excerpts_for_name

    store = _make_store(tmp_path)  # file-backed: the check answers for her persona folder
    vocabulary.set_bridge_owner(True)  # tests/conftest.py puts the flag back
    try:
        _row_with_an_unregistered_name(store, "tidepool_wonder")
        assert vocabulary.get("tidepool_wonder") is None and not (tmp_path / "emotion_vocabulary.json").exists()
        excerpts = _excerpts_for_name("tidepool_wonder", store)
    finally:
        vocabulary.set_bridge_owner(False)
        store.close()
    assert excerpts == ["a quiet tidepool_wonder evening"]
    entries = json.loads((tmp_path / "emotion_vocabulary.json").read_text(encoding="utf-8"))["emotions"]
    added = [e for e in entries if e["name"] == "tidepool_wonder"]
    assert len(added) == 1
    assert added[0]["description"] == PLACEHOLDER_DESCRIPTION


def test_a_name_that_fails_the_gate_is_not_added_by_the_excerpt_search(tmp_path: Path) -> None:
    """One row carries a name that passes the gate and one over the length limit: the first is added, the second is discarded."""
    from datetime import UTC, datetime

    from brain.dev_constants import EMOTION_NAME_MAX_CHARS
    from brain.emotion import vocabulary
    from brain.health.vocab_repair import _excerpts_for_name

    too_long = "w" * (EMOTION_NAME_MAX_CHARS + 1)
    store = _make_store(tmp_path)
    vocabulary.set_bridge_owner(True)
    try:
        store.create(
            Memory.from_stored_row(
                id="row-with-two-names",
                content="a quiet tidepool_wonder evening",
                memory_type="conversation",
                domain="us",
                created_at=datetime.now(UTC),
                emotions={"tidepool_wonder": 3.0, too_long: 2.0},
            ),
            fold=False,
            check_names=False,
        )
        excerpts = _excerpts_for_name("tidepool_wonder", store)
    finally:
        vocabulary.set_bridge_owner(False)
        store.close()
    assert excerpts == ["a quiet tidepool_wonder evening"]
    names = [e["name"] for e in json.loads((tmp_path / "emotion_vocabulary.json").read_text(encoding="utf-8"))["emotions"]]
    assert "tidepool_wonder" in names  # the passing name was added by the check
    assert too_long not in names  # the failing name was discarded, not added


@pytest.mark.no_base_failure(reason="a control: a name her vocabulary already holds is found by the check on base too; this pins that the revert to the check keeps it")
def test_the_excerpt_search_in_the_owner_still_finds_a_row_for_a_name_her_vocabulary_holds(tmp_path: Path) -> None:
    from brain.emotion import vocabulary, vocabulary_file
    from brain.health.vocab_repair import _excerpts_for_name

    _write_vocab(tmp_path, [_proper_entry("tidepool_wonder")])
    store = _make_store(tmp_path)
    vocabulary.set_bridge_owner(True)
    try:
        vocabulary_file.reload(tmp_path / "emotion_vocabulary.json")
        _row_with_an_unregistered_name(store, "tidepool_wonder")
        excerpts = _excerpts_for_name("tidepool_wonder", store)
    finally:
        vocabulary.set_bridge_owner(False)
        store.close()
    assert excerpts == ["a quiet tidepool_wonder evening"]


@pytest.mark.usefixtures("home_is_tmp_path")
def test_repair_finishes_quietly_when_the_file_loses_its_emotions_list_after_the_merge(tmp_path: Path, monkeypatch) -> None:
    from brain.emotion import vocabulary_file
    from brain.health.vocab_repair import run_vocab_repair

    path = _write_vocab(tmp_path, [_stub_entry("emergence")])

    def merge_then_a_hand_edit(vocab_path, names=None, **_kwargs):
        vocab_path.write_text(json.dumps({"version": 1, "emotions": None}), encoding="utf-8")
        return vocabulary_file.MergeResult([("dropped", "kept")])

    monkeypatch.setattr(vocabulary_file, "merge", merge_then_a_hand_edit)
    store = _make_store(tmp_path)
    try:
        report = run_vocab_repair(tmp_path, store=store, provider=None)
    finally:
        store.close()
    assert report.status == "complete" and report.repaired == 0
    assert json.loads(path.read_text(encoding="utf-8")) == {"version": 1, "emotions": []}


def test_repair_warns_when_provider_json_matches_no_stub(tmp_path: Path, caplog) -> None:
    """#173: a parseable reply whose keys match nothing must not fail silently."""
    import logging

    from brain.health.vocab_repair import run_vocab_repair

    _write_vocab(tmp_path, [_stub_entry("emergence")])
    provider = _FakeProvider(response=json.dumps({"descriptions": {"emergence": "x"}}))
    store = _make_store(tmp_path)
    try:
        with caplog.at_level(logging.WARNING, logger="brain.health.vocab_repair"):
            report = run_vocab_repair(tmp_path, store=store, provider=provider)
    finally:
        store.close()

    assert report.described == 0
    assert any("matched no stub" in r.getMessage() for r in caplog.records)


def test_repair_records_an_unparseable_reply(tmp_path: Path) -> None:
    """#364: the batch keeps its placeholders, and the reply is kept as evidence."""
    from brain.health.parse_failures import PARSE_FAILURE_LOG
    from brain.health.vocab_repair import run_vocab_repair

    _write_vocab(tmp_path, [_stub_entry("emergence")])
    store = _make_store(tmp_path)
    try:
        run_vocab_repair(tmp_path, store=store, provider=_FakeProvider(response="I can't describe that."))
    finally:
        store.close()
    rows = [json.loads(line) for line in (tmp_path / PARSE_FAILURE_LOG).read_text(encoding="utf-8").splitlines()]
    assert [(r["site"], r["raw"]) for r in rows] == [("vocab_repair", "I can't describe that.")]


def test_repair_records_a_non_object_reply_and_keeps_placeholders(tmp_path: Path) -> None:
    """#364 review: a JSON list used to parse, then crash on mapping.get outside the batch try."""
    from brain.health.parse_failures import PARSE_FAILURE_LOG
    from brain.health.vocab_repair import run_vocab_repair

    _write_vocab(tmp_path, [_stub_entry("emergence")])
    store = _make_store(tmp_path)
    try:
        report = run_vocab_repair(tmp_path, store=store, provider=_FakeProvider(response='["emergence"]'))
    finally:
        store.close()
    assert report.described == 0
    rows = [json.loads(line) for line in (tmp_path / PARSE_FAILURE_LOG).read_text(encoding="utf-8").splitlines()]
    assert [r["site"] for r in rows] == ["vocab_repair"]
