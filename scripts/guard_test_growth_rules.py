"""Counts and grid rules of the test-growth guard (#746): pure functions, no I/O."""

from __future__ import annotations

import ast
import copy
import difflib
import io
import tokenize
from collections.abc import Iterable
from dataclasses import dataclass, field

_SKIP_TOKENS = {
    tokenize.NEWLINE,
    tokenize.NL,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.COMMENT,
    tokenize.ENDMARKER,
}


def function_of(nodeid: str) -> str:
    """The node id without a trailing ``[...]`` parameter suffix."""
    if nodeid.endswith("]") and "[" in nodeid:
        return nodeid[: nodeid.index("[")]
    return nodeid


@dataclass(frozen=True)
class FileCount:
    path: str
    base_functions: int
    head_functions: int
    base_ids: int
    head_ids: int
    added_ids: int
    removed_ids: int


def count_files(files: list[str], base_ids: set[str], head_ids: set[str]) -> list[FileCount]:
    """Per-file function and id counts at base and head; ids are already on head paths."""
    out = []
    for path in files:
        prefix = path + "::"
        base = {i for i in base_ids if i.startswith(prefix)}
        head = {i for i in head_ids if i.startswith(prefix)}
        out.append(
            FileCount(
                path,
                len({function_of(i) for i in base}),
                len({function_of(i) for i in head}),
                len(base),
                len(head),
                len(head - base),
                len(base - head),
            )
        )
    return out


def axes(rows: list[dict]) -> dict[str, int]:
    """Per axis, the number of distinct values across the rows (read from ``params``, never the id text).

    An axis is one ``parametrize`` decorator: its names (the row's ``groups``) count once, by their distinct value
    combinations, so a written-out table of 7 ``(kind, path)`` pairs is one axis of 7, not a 3x3 cross. A param no
    decorator names (a parametrized fixture's) is its own axis, as is every param of a row without ``groups``.
    """
    seen: dict[str, set] = {}
    for row in rows:
        params = row.get("params", {})
        grouped: set[str] = set()
        for group in row.get("groups", []):
            names = [name for name in group if name in params]
            if names:
                seen.setdefault(",".join(names), set()).add(tuple(params[name] for name in names))
                grouped.update(names)
        for name, value in params.items():
            if name not in grouped:
                seen.setdefault(name, set()).add(value)
    return {name: len(values) for name, values in seen.items()}


def is_cross_product(ids: int, axis_sizes: dict[str, int]) -> bool:
    """At least two axes and more ids than the sum of the axis sizes."""
    return len(axis_sizes) >= 2 and ids > sum(axis_sizes.values())


PRODUCT_SUFFIXES = (".py", ".ts", ".tsx", ".rs")


def is_product_path(path: str) -> bool:
    """A product source file: .py/.ts/.tsx/.rs, outside tests/, *.test.* files and __tests__/ dirs."""
    if not path.endswith(PRODUCT_SUFFIXES):
        return False
    parts = path.split("/")
    if parts[0] == "tests" or "__tests__" in parts[:-1]:
        return False
    return ".test." not in parts[-1]


_C_ESCAPES = {"a": 7, "b": 8, "f": 12, "n": 10, "r": 13, "t": 9, "v": 11, "\\": 92, '"': 34}


def _unquote_c(text: str) -> str:
    """Decode a git C-quoted path body (octal bytes and simple escapes) to text."""
    out = bytearray()
    i = 0
    while i < len(text):
        ch = text[i]
        if ch != "\\" or i + 1 >= len(text):
            out += ch.encode("utf-8")
            i += 1
        elif text[i + 1] in _C_ESCAPES:
            out.append(_C_ESCAPES[text[i + 1]])
            i += 2
        elif text[i + 1 : i + 4].isdigit():
            out.append(int(text[i + 1 : i + 4], 8) & 0xFF)
            i += 4
        else:
            out += text[i : i + 2].encode("utf-8")
            i += 2
    return out.decode("utf-8", errors="replace")


def _header_path(line: str, marker: str, prefix: str) -> str | None:
    """The path of a ``--- ``/``+++ `` header line (plain or C-quoted), without its a/ or b/ prefix."""
    rest = line[len(marker) :]
    if rest.startswith('"'):
        end = rest.rfind('"')
        path = _unquote_c(rest[1:end] if end > 0 else rest[1:])
    else:
        path = rest.rstrip("\t")
    return path[len(prefix) :] if path.startswith(prefix) else None


def product_lines(diff_u0: str) -> int:
    """Non-blank added/removed lines in product files of a ``git diff -U0`` text."""
    total = 0
    path = ""
    in_hunk = False
    for line in diff_u0.splitlines():
        if line.startswith("diff --git "):
            path, in_hunk = "", False
        elif line.startswith("@@"):
            in_hunk = True
        elif not in_hunk:
            for marker, prefix in (("--- ", "a/"), ("+++ ", "b/")):
                if line.startswith(marker):
                    found = _header_path(line, marker, prefix)
                    if found is not None:
                        path = found
        elif line[:1] in "+-" and line[1:].strip() and is_product_path(path):
            total += 1
    return total


SCANNER_CALLS = frozenset({"glob", "rglob", "iterdir", "listdir", "scandir", "walk"})


# The calls that start a subprocess: an ``ls-files`` among their arguments is a ``git ls-files`` scan.
SUBPROCESS_CALLS = frozenset({"run", "check_output", "check_call", "call", "Popen", "getoutput", "getstatusoutput"})


def _call_name(func: ast.expr) -> str | None:
    return func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)


def _has_ls_files(node: ast.AST) -> bool:
    """A string anywhere in the subtree (an f-string's text, a ``.split()`` receiver) contains ``ls-files``."""
    return any(isinstance(s, ast.Constant) and isinstance(s.value, str) and "ls-files" in s.value for s in ast.walk(node))


def _names_ls_files(arg: ast.expr, assigns: dict[str, ast.expr]) -> bool:
    """A subprocess argument that holds ``ls-files``, written in place or through a module-level name."""
    if _has_ls_files(arg):
        return True
    return any(isinstance(s, ast.Name) and s.id in assigns and _has_ls_files(assigns[s.id]) for s in ast.walk(arg))


PATH_TYPES = frozenset({"Path", "PurePath", "PosixPath", "WindowsPath"})


def _builds_path(node: ast.AST, assigns: dict[str, ast.expr]) -> bool:
    """The expression calls ``Path(...)`` (or a sibling type), in place or through a module-level name."""

    def calls_path(n: ast.AST) -> bool:
        return any(isinstance(s, ast.Call) and _call_name(s.func) in PATH_TYPES for s in ast.walk(n))

    if calls_path(node):
        return True
    return any(isinstance(s, ast.Name) and s.id in assigns and calls_path(assigns[s.id]) for s in ast.walk(node))


def _scans_by_walk(func: ast.expr, assigns: dict[str, ast.expr], os_names: frozenset[str]) -> bool:
    """``os.walk`` (under any import name), a bare ``walk`` (``from os import walk``), or ``Path.walk``.

    ``ast.walk`` and other ``.walk`` methods (a graph's, a tree's) don't scan the repository.
    """
    if isinstance(func, ast.Name):
        return True
    receiver = func.value if isinstance(func, ast.Attribute) else None
    if receiver is None:
        return False
    if isinstance(receiver, ast.Name) and receiver.id in os_names:
        return True
    return _builds_path(receiver, assigns)


def _os_names(tree: ast.Module) -> frozenset[str]:
    """``os`` and every name the module imports it under (``import os as _os``)."""
    names = {"os"}
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            names.update(alias.asname for alias in stmt.names if alias.name == "os" and alias.asname)
    return frozenset(names)


def _is_scan(node: ast.AST, assigns: dict[str, ast.expr], os_names: frozenset[str] = frozenset({"os"})) -> bool:
    """True when the subtree calls a filesystem scanner, or runs a ``git ls-files`` subprocess."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            func = sub.func
            name = _call_name(func)
            if name == "walk":
                if _scans_by_walk(func, assigns, os_names):
                    return True
            elif name in SCANNER_CALLS:
                return True
            if name in SUBPROCESS_CALLS and any(
                _names_ls_files(arg, assigns) for arg in [*sub.args, *(kw.value for kw in sub.keywords)]
            ):
                return True
    return False


def _parametrize_values(dec: ast.expr) -> ast.expr | None:
    """The values argument of a ``*.parametrize(...)`` decorator, else None."""
    if not isinstance(dec, ast.Call):
        return None
    func = dec.func
    if not (
        getattr(func, "attr", None) == "parametrize"
        or (isinstance(func, ast.Name) and func.id == "parametrize")
    ):
        return None
    if len(dec.args) >= 2:
        return dec.args[1]
    for kw in dec.keywords:
        if kw.arg == "argvalues":
            return kw.value
    return None


_LITERALS = (ast.List, ast.Tuple, ast.Set)


def _roots(expr: ast.expr) -> list[ast.expr]:
    """A literal list, tuple or set contributes only its ``*unpacked`` elements; anything else is itself."""
    if isinstance(expr, _LITERALS):
        return [e.value for e in expr.elts if isinstance(e, ast.Starred)]
    return [expr]


def _resolved(
    values: ast.expr, assigns: dict[str, ast.expr], funcs: dict[str, ast.AST]
) -> list[tuple[ast.AST, dict[str, ast.expr]]]:
    """The values expression and everything it reaches in the same file, each with the names to read it under.

    Names bound in scope (``assigns``) and same-file functions called by bare name are followed to any depth; a
    visited set ends a cycle. A followed function's own top-level assignments shadow the enclosing scope's, so
    ``found = sorted(ROOT.rglob(...)); return found`` is seen. A literal list, tuple or set is written-out data,
    whether inline or bound to a name: only its ``*unpacked`` elements are looked at, since
    ``[*Path().glob(...)]`` grows by one id per file like a bare ``glob``.
    """
    out: list[tuple[ast.AST, dict[str, ast.expr]]] = []
    seen: set[int] = set()
    work: list[tuple[ast.AST, dict[str, ast.expr]]] = [(root, assigns) for root in _roots(values)]
    while work:
        node, scope = work.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        out.append((node, scope))
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and sub.id in scope:
                work.extend((root, scope) for root in _roots(scope[sub.id]))
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in funcs:
                callee = funcs[sub.func.id]
                work.append((callee, {**assigns, **_scope(callee.body)[0]}))
    return out


def _scope(body: list[ast.stmt]) -> tuple[dict[str, ast.expr], dict[str, ast.AST]]:
    """The assignments (plain and annotated) and function defs directly in a body."""
    assigns: dict[str, ast.expr] = {}
    funcs: dict[str, ast.AST] = {}
    for stmt in body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs[stmt.name] = stmt
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    assigns[target.id] = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            if isinstance(stmt.target, ast.Name):
                assigns[stmt.target.id] = stmt.value
    return assigns, funcs


def _call_arg(call: ast.Call, index: int, keyword: str) -> ast.expr | None:
    """The call's positional argument at ``index``, else its ``keyword`` argument, else None."""
    if len(call.args) > index:
        return call.args[index]
    return next((kw.value for kw in call.keywords if kw.arg == keyword), None)


def _literal_argnames(expr: ast.expr | None) -> list[str] | None:
    """Argnames written as a literal: ``"a,b"``, or a list or tuple of strings. Anything else is None."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return [name.strip() for name in expr.value.split(",") if name.strip()]
    if isinstance(expr, (ast.List, ast.Tuple)) and all(
        isinstance(e, ast.Constant) and isinstance(e.value, str) for e in expr.elts
    ):
        return [e.value.strip() for e in expr.elts]
    return None


def _scanning_args(
    tree: ast.Module, assigns: dict[str, ast.expr], funcs: dict[str, ast.AST], os_names: frozenset[str]
) -> set[str]:
    """Argnames whose values scan: from the module-level ``pytest_generate_tests`` hook, and fixture names.

    A fixture counts when it is defined at module or class level with ``@pytest.fixture(params=...)`` and its
    params scan.
    """
    out: set[str] = set()

    def scans(values: ast.expr, scope: dict[str, ast.expr]) -> bool:
        return any(_is_scan(n, s, os_names) for n, s in _resolved(values, scope, funcs))

    def fixtures(body: list[ast.stmt], scope: dict[str, ast.expr]) -> None:
        for stmt in body:
            if isinstance(stmt, ast.ClassDef):
                fixtures(stmt.body, {**scope, **_scope(stmt.body)[0]})
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in stmt.decorator_list:
                    if isinstance(dec, ast.Call) and _call_name(dec.func) == "fixture":
                        params = next((kw.value for kw in dec.keywords if kw.arg == "params"), None)
                        if params is not None and scans(params, scope):
                            out.add(stmt.name)

    fixtures(tree.body, assigns)
    for stmt in tree.body:
        if not (isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == "pytest_generate_tests"):
            continue
        scope = {**assigns, **_scope(stmt.body)[0]}
        for call in ast.walk(stmt):
            if not (isinstance(call, ast.Call) and _call_name(call.func) == "parametrize"):
                continue
            names = _literal_argnames(_call_arg(call, 0, "argnames"))
            values = _call_arg(call, 1, "argvalues")
            if names and values is not None and scans(values, scope):
                out.update(names)
    return out


def scanner_tests(source: str) -> set[str]:
    """Qualnames (``func`` or ``Class::func``) of tests whose parametrize values scan the filesystem.

    A test also counts when it takes an argument that the file's ``pytest_generate_tests`` hook parametrizes with
    scanned values.
    """
    tree = ast.parse(source)
    module_assigns, module_funcs = _scope(tree.body)
    os_names = _os_names(tree)
    scanning_args = _scanning_args(tree, module_assigns, module_funcs, os_names)
    found: set[str] = set()

    def visit(body: list[ast.stmt], prefix: str, assigns: dict, funcs: dict) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                class_assigns, class_funcs = _scope(node.body)
                # The enclosing class body is looked up first, then the module.
                visit(
                    node.body,
                    f"{prefix}{node.name}::",
                    {**module_assigns, **class_assigns},
                    {**module_funcs, **class_funcs},
                )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("test") and {a.arg for a in node.args.args} & scanning_args:
                    found.add(f"{prefix}{node.name}")
                for dec in node.decorator_list:
                    values = _parametrize_values(dec)
                    if values is not None and any(
                        _is_scan(n, scope, os_names) for n, scope in _resolved(values, assigns, funcs)
                    ):
                        found.add(f"{prefix}{node.name}")

    visit(tree.body, "", module_assigns, module_funcs)
    return found


def _normalised_tokens(func: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    body = copy.deepcopy(func.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    names: dict[str, str] = {}

    def rename(ident: str) -> str:
        return names.setdefault(ident, f"v{len(names)}")

    tokens: list[str] = []
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name):
                node.id = rename(node.id)
            elif isinstance(node, ast.arg):
                node.arg = rename(node.arg)
            elif isinstance(node, ast.Attribute):
                node.attr = rename(node.attr)
            elif isinstance(node, ast.keyword) and node.arg is not None:
                node.arg = rename(node.arg)
            elif isinstance(node, ast.Constant):
                node.value = f"c:{type(node.value).__name__}"
        readline = io.StringIO(ast.unparse(stmt) + "\n").readline
        tokens += [t.string for t in tokenize.generate_tokens(readline) if t.type not in _SKIP_TOKENS]
    return tokens


def test_bodies(source: str) -> dict[str, list[str]]:
    """Qualname to normalised body tokens for every ``test*`` function or method."""
    tree = ast.parse(source)
    out: dict[str, list[str]] = {}

    def visit(body: list[ast.stmt], prefix: str) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                visit(node.body, f"{prefix}{node.name}::")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
                out[f"{prefix}{node.name}"] = _normalised_tokens(node)

    visit(tree.body, "")
    return out


def likely_duplicates(
    new: dict[str, list[str]],
    pool: dict[str, list[str]],
    *,
    threshold: float = 0.9,
    min_tokens: int = 20,
) -> list[tuple[str, str, float]]:
    """Pairs of tests (keys ``path::qualname``) whose normalised bodies match at least ``threshold``."""
    found = []
    done: set[str] = set()
    for a, a_tokens in new.items():
        if len(a_tokens) < min_tokens:
            continue
        # A done test already met this one only if this one is in the pool and long enough there.
        a_in_pool = a in pool and len(pool[a]) >= min_tokens
        for b, b_tokens in pool.items():
            if a == b or (a_in_pool and b in done) or len(b_tokens) < min_tokens:
                continue
            # a is the new body, b the pool body: ratio() is not symmetric, so the order is fixed. The two quick
            # ratios are upper bounds of ratio(), so a pair under either can't reach the threshold.
            sm = difflib.SequenceMatcher(None, a_tokens, b_tokens, autojunk=False)
            if sm.real_quick_ratio() < threshold or sm.quick_ratio() < threshold:
                continue
            ratio = sm.ratio()
            if ratio >= threshold:
                found.append((a, b, ratio))
        done.add(a)
    return sorted(found, key=lambda t: -t[2])


def pair_renames(
    vanished: dict[str, list[str]],
    fresh: dict[str, list[str]],
    *,
    threshold: float = 0.9,
    min_tokens: int = 20,
) -> list[tuple[str, str, float]]:
    """``(vanished, fresh, ratio)`` for each test that was renamed or moved, matched by body.

    Keys are ``path::qualname``. A pair needs a ratio of at least ``threshold``, both bodies at least ``min_tokens``
    long, and each to be the other's single best match: a tie leaves both unpaired, and there is no second choice.
    """
    ratios: dict[tuple[str, str], float] = {}
    for v, v_tokens in vanished.items():
        if len(v_tokens) < min_tokens:
            continue
        for f, f_tokens in fresh.items():
            if len(f_tokens) < min_tokens:
                continue
            # Fresh first, as likely_duplicates puts the new body first; the quick ratios bound ratio() above.
            sm = difflib.SequenceMatcher(None, f_tokens, v_tokens, autojunk=False)
            if sm.real_quick_ratio() < threshold or sm.quick_ratio() < threshold:
                continue
            ratio = sm.ratio()
            if ratio >= threshold:
                ratios[(v, f)] = ratio

    def unique_best(side: int, key: str) -> str | None:
        scored = [(r, pair[1 - side]) for pair, r in ratios.items() if pair[side] == key]
        if not scored:
            return None
        top = max(r for r, _ in scored)
        winners = [other for r, other in scored if r == top]
        return winners[0] if len(winners) == 1 else None

    pairs = []
    for v in sorted({v for v, _ in ratios}):
        f = unique_best(0, v)
        if f is not None and unique_best(1, f) == v:
            pairs.append((v, f, ratios[(v, f)]))
    return pairs


def remap_functions(base_ids: set[str], pairs: list[tuple[str, str, float]]) -> set[str]:
    """Base ids with each paired vanished function renamed to its fresh name, ``[...]`` suffix kept."""
    renamed = {v: f for v, f, _ in pairs}
    out: set[str] = set()
    for node in base_ids:
        function = function_of(node)
        out.add(renamed[function] + node[len(function):] if function in renamed else node)
    return out


def is_not_compared(path: str, not_compared: Iterable[str]) -> bool:
    """The path failed to collect at base, itself or through the ``conftest.py`` of a folder above it.

    pytest names a sub-folder ``conftest.py`` that fails to import by its folder (``ERROR tests/unit``), so an
    entry that isn't a ``.py`` file covers everything under that folder.
    """
    for entry in not_compared:
        if path == entry:
            return True
        if not entry.endswith(".py") and path.startswith(entry.rstrip("/") + "/"):
            return True
        folder, sep, name = entry.rpartition("/")
        if name == "conftest.py" and (path.startswith(folder + "/") if sep else True):
            return True
    return False


def is_single_axis_over_budget(new_ids: int, axis_sizes: dict[str, int], budget: int) -> bool:
    """Exactly one axis, at least two new ids, and more new ids than the budget (changed product lines)."""
    return len(axis_sizes) == 1 and new_ids >= 2 and new_ids > budget


@dataclass
class Flag:
    function: str
    rule: str  # "scanner", "cross-product" or "single-axis"
    detail: str


@dataclass
class Report:
    counts: list[FileCount]
    flags: list[Flag]
    exempt: list[tuple[Flag, str]]
    problems: list[str]
    duplicates: list[tuple[str, str, float]]
    budget: int
    renames: list[tuple[str, str, float]] = field(default_factory=list)
    not_compared: list[str] = field(default_factory=list)
    judged: bool = True


def build_report(
    *,
    counts: list[FileCount],
    head_rows: list[dict],
    new_ids: set[str],
    scanners: set[str],
    budget: int,
    duplicates: list[tuple[str, str, float]],
    renames: Iterable[tuple[str, str, float]] = (),
    not_compared: Iterable[str] = (),
    judged: bool = True,
) -> Report:
    """Flag the functions that gained ids in ``new_ids``; large_grid-marked ones move to ``exempt``.

    With ``judged`` false (the PR changes no file under ``tests/``), nothing is flagged, exempted or reported as a
    marker problem: the growth is only counted.
    """
    extra = {"renames": list(renames), "not_compared": list(not_compared), "judged": judged}
    if not judged:
        return Report(counts, [], [], [], duplicates, budget, **extra)
    by_function: dict[str, list[dict]] = {}
    for row in head_rows:
        by_function.setdefault(function_of(row["nodeid"]), []).append(row)

    flags: list[Flag] = []
    exempt: list[tuple[Flag, str]] = []
    problems: list[str] = []
    for function, rows in by_function.items():
        new_rows = [r for r in rows if r["nodeid"] in new_ids]
        if not new_rows:
            continue
        for row in sorted(rows, key=lambda r: r["nodeid"]):
            for problem in row.get("problems", []):
                # Each problem starts with its item's node id; naming the function instead gives one line per
                # function and problem, however many parametrized ids share the mark.
                head = f"{row['nodeid']}: "
                text = f"{function}: {problem[len(head):]}" if problem.startswith(head) else problem
                if text not in problems:
                    problems.append(text)
        axis_sizes = axes(new_rows)
        found: list[Flag] = []
        if function in scanners:
            count = f"{len(new_rows)} new id" + ("" if len(new_rows) == 1 else "s")
            found.append(
                Flag(function, "scanner", f"its parametrize values are built by scanning the repository ({count})")
            )
        if is_cross_product(len(new_rows), axis_sizes):
            sizes = ", ".join(f"{k}={v}" for k, v in sorted(axis_sizes.items()))
            detail = f"{len(new_rows)} ids from axes {sizes} (sum {sum(axis_sizes.values())})"
            found.append(Flag(function, "cross-product", detail))
        if not found and is_single_axis_over_budget(len(new_rows), axis_sizes, budget):
            detail = f"{len(new_rows)} new ids against {budget} changed product lines"
            found.append(Flag(function, "single-axis", detail))
        # The grant needs both a reason and a valid ids; a mark missing either is a marker problem and exempts nothing.
        grant = next(
            (
                (r["large_grid"][0], r["large_grid_ids"][0])
                for r in sorted(rows, key=lambda r: r["nodeid"])
                if r.get("large_grid") and r.get("large_grid_ids")
            ),
            None,
        )
        for flag in found:
            if grant is None:
                flags.append(flag)
                continue
            reason, granted = grant
            if len(rows) <= granted:
                flag.detail += f"; {len(rows)} of {granted} ids"
                exempt.append((flag, reason))
            else:
                flag.detail += f"; large_grid grants {granted} ids, it has {len(rows)}"
                flags.append(flag)
    flags.sort(key=lambda f: (f.function, f.rule))
    exempt.sort(key=lambda e: (e[0].function, e[0].rule))
    return Report(counts, flags, exempt, problems, duplicates, budget, **extra)


_TRIM = "trim it, or add @pytest.mark.large_grid(reason=..., ids=N)"


NOT_JUDGED_NOTE = "No file under tests/ changed, so this growth is reported and not flagged."


def render_summary(report: Report) -> str:
    """Markdown for the PR step summary: counts table, then a section for each non-empty list."""
    lines = [
        "| File | Functions base → head | Ids base → head | +added | −removed |",
        "| --- | --- | --- | --- | --- |",
    ]
    for c in report.counts:
        lines.append(
            f"| {c.path} | {c.base_functions} → {c.head_functions} | {c.base_ids} → {c.head_ids}"
            f" | +{c.added_ids} | −{c.removed_ids} |"
        )
    totals = report.counts
    lines.append(
        f"| **Total** | {sum(c.base_functions for c in totals)} → {sum(c.head_functions for c in totals)}"
        f" | {sum(c.base_ids for c in totals)} → {sum(c.head_ids for c in totals)}"
        f" | +{sum(c.added_ids for c in totals)} | −{sum(c.removed_ids for c in totals)} |"
    )

    if report.renames:
        lines += ["", "### Renamed or moved (matched by body)", ""]
        lines += [f"- `{old}` → `{new}` (ratio {ratio:.2f})" for old, new, ratio in report.renames]
    if report.not_compared:
        lines += ["", "### Not compared (failed to collect at base)", ""]
        lines += [f"- `{path}`" for path in report.not_compared]

    def flag_line(flag: Flag) -> str:
        return f"- `{flag.function}` [{flag.rule}]: {flag.detail}; {_TRIM}"

    blocking = [f for f in report.flags if f.rule in ("scanner", "cross-product")]
    reported = [f for f in report.flags if f.rule == "single-axis"]
    if blocking:
        lines += ["", "### Flagged (blocks)", ""] + [flag_line(f) for f in blocking]
    if reported:
        lines += ["", "### Reported (never blocks)", ""] + [flag_line(f) for f in reported]
    if report.exempt:
        lines += ["", "### Justified with large_grid", ""]
        lines += [f"- `{f.function}` [{f.rule}]: {f.detail}; reason: {why}" for f, why in report.exempt]
    if report.problems:
        lines += ["", "### Marker problems", ""] + [f"- {p}" for p in report.problems]
    if report.duplicates:
        lines += ["", "### Likely duplicates", ""]
        lines += [f"- `{a}` and `{b}` (ratio {ratio:.2f})" for a, b, ratio in report.duplicates]
    if not report.judged:
        lines += ["", NOT_JUDGED_NOTE]
    elif not (report.flags or report.exempt or report.problems or report.duplicates):
        lines += ["", "Nothing was flagged."]
    return "\n".join(lines) + "\n"


def exit_status(report: Report, *, enforce: bool) -> int:
    """0 unless enforcing; enforcing, 1 on an unexempted scanner or cross-product flag or any problem."""
    if not enforce:
        return 0
    if report.problems or any(f.rule in ("scanner", "cross-product") for f in report.flags):
        return 1
    return 0
