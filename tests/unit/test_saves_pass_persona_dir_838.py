"""Every production save of a file with backups passes its persona folder to the save's check (#838 spec 7.1, row 4a).

Without the folder a damaged current file cannot be set aside, so it becomes ``.bak1``. Checked here: each call of a shared
saver that keeps a chain, and each call of a function that only passes the folder on to one, has ``persona_dir=``; a bytes
save that keeps a chain also has ``damage_of=``, without which nothing is checked.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator

from tests.source_tree import brain_trees

#: (file, enclosing function) of the chained saves that pass no folder, each with why.
ALLOWED = {
    ("brain/health/attempt_heal.py", "save_with_backup"): "felt-time's save: until step 31 puts it on write_json",
}

#: Functions whose ``persona_dir`` only reaches a chained save through them, so every caller must give it.
PASSES_ON = {
    "_heal_referenced_but_unregistered",
    "_load_followed",
    "_merge_into_year_archive",
    "_rebuild_from_memories",
    "_rebuild_missing_file",
    "_write_archive",
    "_write_kit_source_manifest",
    "adopt_copy",
    "clean_owner_file",
    "load_persona_vocabulary",
    "load_persona_vocabulary_with_anomaly",
    "remove_core_entries",
    "reload_copy",
    "rotate_age_archive_yearly",
    "write_source_manifest",
}
#: The vocabulary writers whose names are too common to match alone: matched as ``vocabulary_file.<name>`` and, inside that
#: module, by the bare name.
VOCABULARY_WRITERS = {"_remove_where", "_transact", "add", "merge", "remove", "replace_fields"}


def _name(node: ast.expr) -> str:
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""


def _keeps_chain(name: str, call: ast.Call) -> bool:
    kw = {k.arg: k.value for k in call.keywords}

    def off(arg: str, value: object) -> bool:
        return isinstance(kw.get(arg), ast.Constant) and kw[arg].value == value

    if name in ("write_json", "write_jsonl"):
        return "backups" in kw and not off("backups", 0)
    if name == "save_with_backup_text":
        return not off("keep_backups", False)
    if name == "save_bytes_atomic":
        return "keep_backups" in kw and not off("keep_backups", False)
    return False


def _needs_folder(path: str, call: ast.Call) -> bool:
    func, args = call.func, call.args
    if _name(func) == "partial" and args:  # partial(f, ...) is a call of f made later
        func, args = args[0], args[1:]
    name = _name(func)
    if _keeps_chain(name, call) or name in PASSES_ON:
        return True
    if name in VOCABULARY_WRITERS:
        if isinstance(func, ast.Name):
            return path == "brain/emotion/vocabulary_file.py"
        return _name(func.value) == "vocabulary_file"
    # the `.save(path)` methods of the state classes: one positional argument that names a path
    return isinstance(func, ast.Attribute) and name == "save" and len(args) == 1 and "path" in ast.unparse(args[0])


def _calls(tree: ast.AST, function: str = "<module>") -> Iterator[tuple[str, ast.Call]]:
    for child in ast.iter_child_nodes(tree):
        inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else function
        if isinstance(child, ast.Call):
            yield function, child
        yield from _calls(child, inner)


def _absent(value: ast.expr | None) -> bool:
    return value is None or (isinstance(value, ast.Constant) and value.value is None)


def _missing(path: str, tree: ast.AST) -> list[tuple[str, str, int]]:
    out = []
    for function, call in _calls(tree):
        kw = {k.arg: k.value for k in call.keywords}
        unjudged = (
            _name(call.func) == "save_bytes_atomic"
            and _keeps_chain("save_bytes_atomic", call)
            and _absent(kw.get("damage_of"))
        )
        if unjudged or (_absent(kw.get("persona_dir")) and _needs_folder(path, call)):
            out.append((path, function, call.lineno))
    return out


def test_every_chained_save_passes_its_persona_folder():
    found = [hit for path, tree in brain_trees().items() for hit in _missing(path, tree)]
    assert [hit for hit in found if hit[:2] not in ALLOWED] == []
    assert {hit[:2] for hit in found} == set(ALLOWED), "an allowance with nothing left to allow is removed"
