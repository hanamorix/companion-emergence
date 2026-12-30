"""`scripts/main_number.py`: what the job on main writes (#594)."""

import ast
import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("main_number", REPO / "scripts" / "main_number.py")
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)


def test_adds_1_and_numbers_only_the_unnumbered_lines(tmp_path: Path) -> None:
    (tmp_path / "brain").mkdir()
    (tmp_path / "brain" / "main_number.txt").write_text("4\n", encoding="utf-8")
    updates = tmp_path / "brain" / "folder_updates.py"
    updates.write_text("x = None\nUPDATES = [\n    (3, a),\n    (None, b),\n]\n", encoding="utf-8")
    assert script.bump(tmp_path) == 5
    assert (tmp_path / "brain" / "main_number.txt").read_text(encoding="utf-8") == "5\n"
    filled = updates.read_text(encoding="utf-8")
    assert filled == "x = None\nUPDATES = [\n    (3, a),\n    (5, b),\n]\n"


def test_every_line_of_the_real_list_has_the_form_the_job_fills() -> None:
    source = (REPO / "brain" / "folder_updates.py").read_text(encoding="utf-8")
    (updates,) = [
        node.value
        for node in ast.parse(source).body
        if isinstance(node, ast.AnnAssign) and node.target.id == "UPDATES"
    ]
    lines = source.splitlines()
    assert all(script.LIST_LINE.fullmatch(lines[entry.lineno - 1]) for entry in updates.elts)
    # No line in that form anywhere else (a docstring, a comment): the job would fill it too.
    assert len(script.LIST_LINE.findall(source)) == len(updates.elts)
