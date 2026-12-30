"""Main's number (#594): the file in the package, and the folder's entry."""

from pathlib import Path

import pytest

import brain
from brain.build_identity import MAIN_NUMBER_FILE, read_main_number
from brain.persona_config import PersonaConfig


@pytest.mark.parametrize(
    ("written", "number"), [("12", 12), (None, None), ("true", None), ('"12"', None), ("0", None), ("-3", None)]
)
def test_only_a_whole_number_above_0_counts(tmp_path: Path, written: str | None, number: int | None) -> None:
    config = tmp_path / "persona_config.json"
    entry = "" if written is None else f', "last_main_number": {written}'
    config.write_text(f'{{"provider": "fake", "searcher": "noop"{entry}}}', encoding="utf-8")
    if written is not None:
        (tmp_path / MAIN_NUMBER_FILE).write_text(written, encoding="utf-8")
    assert read_main_number(tmp_path) == number
    PersonaConfig.load(config, persona_dir=tmp_path).save(config, persona_dir=tmp_path)
    assert PersonaConfig.load(config, persona_dir=tmp_path).last_main_number == (number or 0)


def test_the_tree_holds_a_number() -> None:
    assert read_main_number(Path(brain.__file__).parent) is not None
