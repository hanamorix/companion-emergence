"""Ratchet: no new direct JSON file I/O in brain/ outside ``brain.health.json_io`` (#438).

The app is moving every JSON and JSONL file read and write onto ``brain.health.json_io``. This test fails when
``brain/`` gains a direct file read or write of JSON, or a new caller of a legacy helper, that is not in
``tests/unit/json_io_allowlist.txt``. The allowlist is today's unmigrated sites; each migration PR deletes the
sites it moves in the same diff.

Allowlist lines: ``path::kind::count   # tag``. ``kind`` is ``read``, ``write``, ``not-file-io`` (a json call that is not
file I/O: a model reply, an HTTP body, a sqlite column, a prompt string), ``legacy:<helper>`` (a call of
``attempt_heal`` and the other legacy helpers json_io replaces) or ``skip`` (#838: a ``try`` whose body calls a shared
reader or store opener, and whose ``except`` handler neither always raises, nor always calls a repair hand-off, nor carries
a ``# json-io: ok -- <spec section>`` marker on its ``except`` line or the continuation lines of its header; one count per
handler; every one is ``held: #838 level 2``
and the #838 build clears them, so the count only goes down) or ``recover:<function>`` (#838 B1: a read that hands a damaged
file to its caller: a call passing ``recover=Recovery.RAISE`` or ``Recovery.RESTORE`` to any callee except the JSONL readers
in ``JSONL_READERS``; a call to one of those readers passing ``strict=True``; a ``recover=Recovery.RAISE``/``RESTORE``
default in a ``def``, ``async def`` or ``lambda`` signature. ``<function>`` is the dotted qualified name of the enclosing classes and functions,
``<module>`` at module level, so a second match in a listed function raises its count; a lambda's own default is
``<enclosing>.<lambda>``, a call inside a lambda body takes the enclosing function's key. A ``# json-io: ok -- <section>``
marker on the first or last line of the call, or on the lines of the parameter and its default, exempts the site; a
middle line of a multi-line call does not. The value may also be a conditional with a raising branch, which goes beyond
B1's literal words and errs toward catching; no site is one today. Held ones are ``held: #838 level 2``). The count is a ceiling that must also be met exactly
unless the entry is tagged ``incoming: #N`` (a pending PR changes that file: slack either way is allowed, and a
``warnings.warn`` says to lower the ceiling and drop the tag once the PR has landed). An untagged entry above the
observed count FAILS with a message to lower it, so freed slack can never be reused silently (N-3). ``permanent: why``
marks a site that never migrates (it is replaced by an in-site ``# json-io: ok -- reason`` marker in the last
migration PR; the central file exists only because this phase could not edit call sites).

Reconciliation: every ``json.load/loads/dump/dumps`` call is put in exactly one category (read, write, not-file-io,
or ``indirect`` for a json function used as a value or fetched by ``__import__``), and each category has a ceiling, so a
new call cannot be unaccounted for. This is a ceiling check, not an oracle independent of the scanner.

Known limits (blind spots): names are followed within one function only; ``json.loads(self._slurp(p))`` (a one-hop
helper) is not followed; readers that parse through a domain constructor with no ``json`` call in the file
(``AuditRow.from_jsonl(line)``) are invisible and are listed in the call-site inventory instead; ``getattr(json,
"loads")``, ``from json import *``, ``json.JSONDecoder().decode(...)`` and other JSON libraries are not seen. Import
aliases are tracked per scope (a function-local ``import json as _json`` counts); a json function passed around as a
value (``map(json.loads, lines)``, ``loads = json.loads``) or fetched with ``__import__("json")`` /
``importlib.import_module("json")`` is counted as ``indirect``. The ``skip`` category sees only the reader names pinned in
``SHARED_READERS``, ``STORE_OPENERS`` and ``WRAPPER_READERS`` (matched on the callee text, so an alias, ``as`` or an assigned
reference is not seen), and no other wrapper around them (handlers around helpers such as ``load_or_recover`` are not
counted); a top-level ``raise`` clears a handler even after a conditional ``return``; a repair hand-off clears a handler
when any unconditional statement of it holds the call (a call inside a conditional expression or after a ``return`` still
clears); a reader call in a nested class body, a decorator or a default argument is not seen; a ``try`` that has handlers owns
its body, so an outer handler is not counted for a reader call the inner handlers already answer for (even when those
inner handlers re-raise only some faults); the handlers inside
``brain/health/json_io.py`` (``SKIP_FILES``) are not scanned, its line-judging functions are pinned instead
(``_JSON_IO_LINE_JUDGES``); the text read (``read_text_result``, #838 step 8) is a pinned reader.

Accepted edges of the ``recover:`` category (#838 B1; each is also in the commit message): calls are not followed, so a
swallowing handler around a helper that reads is not seen at the helper's callers (the helper's own literal value is);
a value passed through a variable at the outermost call (``recover=policy``), likewise ``strict=flag``, ``strict=1`` or a
``**kwargs`` pass, is not matched (a wrapper's own pass-through is not matched, its callers' literal values are);
``Recovery["RAISE"]``, a tuple or a ``getattr`` value, and a positional ``Recovery`` value are not matched; a wrapper whose
signature defaults ``strict=True`` is not matched; ``from m import *`` is not seen; ``functools.partial(iter_jsonl,
recover=Recovery.RAISE)`` is counted under the callee ``partial`` although the reader runs later; two same-named defs in one
scope share a key; a kept (marked) site whose caller later stops repairing stays marked; a valid-JSON line the parser cannot
load stays in the fail-closed set until #646 (S75); ``Recovery`` import names are file-wide, not per scope, and a default
set by assignment or a class-attribute default is not a signature; one match removed and another added in the same function
keeps the count. Also not handled (no site today): an aliased JSONL reader name is matched on its alias text; a marker
text inside a string exempts its line; one marker exempts every match on its line; boolean-operator, walrus and ``**``
dict values are not matched; two lambdas in one function share a key; calls in a decorator or a default argument take the
decorated function's key. Run ``python tests/unit/test_no_direct_json_io.py
--print`` to regenerate the observed counts in allowlist format.
"""

from __future__ import annotations

import ast
import functools
import re
import sys
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
ALLOWLIST = Path(__file__).with_name("json_io_allowlist.txt")

JSON_OPS = {"load", "loads", "dump", "dumps"}
READ_ATTRS = {"read_text", "read_bytes", "read", "readline", "readlines"}
WRITE_ATTRS = {"write_text", "write", "write_bytes", "writelines"}
WRITE_FUNCS = {"save_with_backup_text"}  # a legacy helper that writes the text it is given
OPEN_NAMES = {"open", "fdopen"}
PASS_THROUGH = {"enumerate", "reversed", "iter", "list", "tuple", "sorted"}
LEGACY = {
    "attempt_heal",
    "save_with_backup",
    "read_jsonl_skipping_corrupt",
    "iter_jsonl_skipping_corrupt",
    "iter_jsonl_streaming",
    "read_last_n_jsonl_lines",
}
# The module itself and the legacy helpers' own files are not call sites of what they define.
SKIP_FILES = {"brain/health/json_io.py"}
SKIP_LEGACY_IN = {
    "brain/health/attempt_heal.py",
    "brain/health/jsonl_reader.py",
    "brain/health/json_io.py",
}
# The `skip` category (#838 spec 11.2): a `try` whose body calls one of these and whose `except` handler neither re-raises
# nor hands the file to a repair path. Names are matched against the callee text: equal, or ending with "." plus the name.
# The key check (9.3) and the blob reads (9.2) do not exist yet; the step that adds each adds its name.
SHARED_READERS = {
    # brain/health/json_io.py
    "read_json",
    "read_json_result",
    "read_text_result",
    "read_json_walk",
    "iter_jsonl",
    "parse_jsonl",
    "read_jsonl",
    "iter_jsonl_raw",
    "read_jsonl_from",
    "read_jsonl_tail",
    "iter_jsonl_reversed",
    "read_keeping_damaged",  # #838 4.1: raises JsonFileError when a damaged line cannot be kept aside
    "keep_lines_aside",
    # brain/utils/toml_io.py
    "read_toml",
    "read_toml_result",
    "read_toml_cached",
}
STORE_OPENERS = {  # each one opens a SQLite file (test_cs2_i checks that it reaches the shared open or sqlite3.connect)
    "MemoryStore",
    "HebbianMatrix",
    "SoulStore",
    "WorksStore",
    "KindledLinkStore",
    "load_known_names",  # a function: KnownNames itself is a data class that opens nothing
    "MemoryActivationBaseline",
    "open_store_connection",
}
WRAPPER_READERS = {  # wrappers around the shared readers, one per row of L2-sites sections 9 and 12.4 that lists a handler around it
    "read_session",  # ingest/buffer.py; L2 section 9 (bridge/server.py:779, body/energy_inputs.py:107)
    "read_session_after",  # ingest/buffer.py; L2 section 9 (ingest/pipeline.py:777)
    "read_counts",  # bridge/call_counter.py; L2 section 12.4 (call_counter.py handlers)
}
# Calls that hand a damaged file to a repair path. Qualified, so an unrelated `.rebuild()` does not exempt. Provisional:
# the repair route of the #838 build steps 2 and 3 does not exist yet, so this exempts nothing today.
REPAIR_HANDOFFS = {
    "vocabulary_file.repair",
    "engine_rebuild.rebuild",
    "engine_rebuild.replay",
}
# The `recover` category (#838 B1): a call that hands a damaged file to its caller. The JSONL readers are the names a
# `recover=Recovery.RAISE` or `RESTORE` value is NOT counted on (a JSONL reader skips a damaged line whatever its `recover`);
# for them a `strict=True` is what counts.
JSONL_READERS = {
    "iter_jsonl",
    "read_jsonl",
    "iter_jsonl_raw",
    "read_jsonl_tail",
    "read_jsonl_from",
    "iter_jsonl_reversed",
    "parse_jsonl",
}
RAISING_RECOVERY = {"RAISE", "RESTORE"}
RECOVER_PREFIX = "recover:"
SKIP_HELD_TAG = "held: #838 level 2"
MARKER = re.compile(r"#\s*json-io:\s*ok\s*--\s*(\S.*)$")
NOT_FILE_CLASSES = (
    "model-reply",
    "prompt-or-log",
    "sqlite-or-wire",
    "string-codec",
    "subprocess",
)
TAG_OK = re.compile(
    r"^(G[1-9][\w,/\- ]*|permanent:\s*\S|held:\s*\S|incoming:\s*#\d+|legacy|not-file:\s*("
    + "|".join(NOT_FILE_CLASSES)
    + "))"
)


# ---------------------------------------------------------------------------------------------------------------
# Scanner
# ---------------------------------------------------------------------------------------------------------------


def _names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _has_read_call(node: ast.AST) -> bool:
    return any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in READ_ATTRS
        for n in ast.walk(node)
    )


def _roots(node: ast.AST) -> set[str]:
    """The names a value is *derived from by method chain*: ``text.splitlines()`` -> {text}; ``f(x)`` -> {f}.

    An argument of a call does not make the result derived from it (``provider.complete(prompt)`` is not a file read
    just because ``prompt`` embeds a file's text).
    """
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, (ast.Attribute, ast.Subscript)):
        return _roots(node.value)
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in PASS_THROUGH and node.args:
            return _roots(
                node.args[0]
            )  # enumerate(fh), reversed(lines), list(fh) iterate their argument
        return _roots(node.func)
    return set()


def _derived(node: ast.AST, file_vars: set[str]) -> bool:
    return _has_read_call(node) or _is_open_call(node) or bool(_roots(node) & file_vars)


def _is_open_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    return (isinstance(f, ast.Name) and f.id in OPEN_NAMES) or (
        isinstance(f, ast.Attribute) and f.attr in OPEN_NAMES
    )


_NESTED_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
_CONDITIONAL_STATEMENTS = (
    ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar, ast.Match,
)  # fmt: skip


def _callee_text(call: ast.Call) -> str:
    return ast.unparse(call.func)


def _callee_matches(text: str, names: set[str]) -> bool:
    """True when the callee text equals a name or ends with "." plus it (``json_io.read_json`` matches ``read_json``)."""
    return any(text == n or text.endswith("." + n) for n in names)


def _scope_walk(node: ast.AST, own_try_bodies: bool):
    """The nodes of one scope: a nested def, lambda or class is not entered.

    With ``own_try_bodies`` a nested ``try`` that has handlers owns its body (the body is not walked: its own
    handlers answer for it); its handlers, ``else`` and ``finally`` are. A ``try`` with only ``finally`` owns nothing.
    """
    if isinstance(node, _NESTED_SCOPES):
        return
    yield node
    owned = (
        node.body
        if own_try_bodies and isinstance(node, (ast.Try, ast.TryStar)) and node.handlers
        else []
    )
    for child in ast.iter_child_nodes(node):
        if child in owned:
            continue
        yield from _scope_walk(child, own_try_bodies)


def _scope_calls(stmts: list[ast.stmt], own_try_bodies: bool) -> list[ast.Call]:
    return [
        n for s in stmts for n in _scope_walk(s, own_try_bodies) if isinstance(n, ast.Call)
    ]


def _calls_a_reader(body: list[ast.stmt]) -> bool:
    names = SHARED_READERS | STORE_OPENERS | WRAPPER_READERS
    return any(_callee_matches(_callee_text(c), names) for c in _scope_calls(body, own_try_bodies=True))


def _always_raises(stmts: list[ast.stmt]) -> bool:
    """True when the statement list always ends in a raise. A conditional raise does not count; nested defs are ignored."""
    for s in stmts:
        if isinstance(s, ast.Raise):
            return True
        if isinstance(s, ast.If) and s.orelse and _always_raises(s.body) and _always_raises(s.orelse):
            return True
        if isinstance(s, (ast.With, ast.AsyncWith)) and _always_raises(s.body):
            return True
        if isinstance(s, (ast.Try, ast.TryStar)) and (
            _always_raises(s.finalbody)
            or (_always_raises(s.body) and all(_always_raises(h.body) for h in s.handlers))
        ):
            return True
    return False


class _FileScan(ast.NodeVisitor):
    def __init__(self, lines: list[str], count_legacy: bool) -> None:
        self.lines = lines
        self.count_legacy = count_legacy
        self.counts: Counter[str] = Counter()
        self.module_aliases: list[set[str]] = [set()]  # per-scope names bound to the json module
        self.func_aliases: list[dict[str, str]] = [
            {}
        ]  # per-scope name -> op for `from json import loads as x`
        self.fn_stack: list[ast.AST] = []
        self.scope_names: list[str] = []  # enclosing class and function names, for the `recover:` key
        self.recovery_names: set[str] = set()  # file-wide names bound by `from <module> import Recovery [as x]`
        self._recover_pending: list[tuple[str, set[int], ast.AST | None]] = []
        self.bad_markers: list[int] = []
        self._call_funcs: set[int] = set()

    # -- import aliases are tracked per scope -------------------------------------------------------------------
    def visit_Import(self, node: ast.Import) -> None:
        for a in node.names:
            if a.name == "json":
                self.module_aliases[-1].add(a.asname or "json")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for a in node.names:
            if a.name == "Recovery":
                self.recovery_names.add(a.asname or "Recovery")
        if node.module == "json":
            for a in node.names:
                if a.name in JSON_OPS:
                    self.func_aliases[-1][a.asname or a.name] = a.name

    def _scoped(self, node: ast.AST) -> None:
        self.module_aliases.append(set())
        self.func_aliases.append({})
        self.fn_stack.append(node)
        self.scope_names.append(node.name)  # type: ignore[attr-defined]
        saved = (getattr(self, "_flow", None), getattr(self, "_fn_node", None))
        self._analyse_function(node)
        self._recover_defaults(node.args, self._qualname())
        self.generic_visit(node)
        self.scope_names.pop()
        self._flow, self._fn_node = (
            saved  # a nested function must not replace the enclosing function's flow data
        )
        self.fn_stack.pop()
        self.module_aliases.pop()
        self.func_aliases.pop()

    def visit_FunctionDef(self, node: ast.AST) -> None:  # noqa: N802 - ast.NodeVisitor protocol
        self._scoped(node)

    def visit_AsyncFunctionDef(self, node: ast.AST) -> None:  # noqa: N802
        self._scoped(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:  # noqa: N802
        self.scope_names.append(node.name)
        self.generic_visit(node)
        self.scope_names.pop()

    def visit_Lambda(self, node: ast.Lambda) -> None:  # noqa: N802
        self._recover_defaults(node.args, self._qualname() + ".<lambda>")
        self.generic_visit(node)  # calls in a lambda body take the enclosing function's key

    def visit_Module(self, node: ast.Module) -> None:  # noqa: N802
        self.generic_visit(node)
        self._resolve_recover_sites()

    # -- per-function data flow (names only) -----------------------------------------------------------------
    def _analyse_function(self, fn: ast.AST) -> None:
        file_vars: set[str] = set()
        assigned: dict[str, list[ast.AST]] = defaultdict(list)
        for n in ast.walk(fn):
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    for name in _names(t):
                        assigned[name].append(n.value)
            elif isinstance(n, ast.With):
                for item in n.items:
                    if item.optional_vars is not None and (
                        _is_open_call(item.context_expr) or _has_read_call(item.context_expr)
                    ):
                        file_vars |= _names(item.optional_vars)
        changed = True
        while changed:
            changed = False
            for n in ast.walk(fn):
                targets: list[str] = []
                source: ast.AST | None = None
                if isinstance(n, ast.Assign):
                    targets, source = [x for t in n.targets for x in _names(t)], n.value
                elif isinstance(n, (ast.For, ast.comprehension)):
                    targets, source = list(_names(n.target)), n.iter
                if source is not None and _derived(source, file_vars):
                    for t in targets:
                        if t not in file_vars:
                            file_vars.add(t)
                            changed = True
        write_arg_names: set[str] = set()
        for n in ast.walk(fn):
            if isinstance(n, ast.Call) and self._is_write_call(n):
                for a in [*n.args, *[k.value for k in n.keywords]]:
                    write_arg_names |= _names(a)
        self._flow = (file_vars, assigned, write_arg_names)
        self._fn_node = fn

    @staticmethod
    def _is_write_call(call: ast.Call) -> bool:
        f = call.func
        return (isinstance(f, ast.Attribute) and f.attr in WRITE_ATTRS) or (
            isinstance(f, ast.Name) and f.id in WRITE_FUNCS
        )

    # -- calls ------------------------------------------------------------------------------------------------
    def _json_op(self, call: ast.Call) -> str | None:
        f = call.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.attr in JSON_OPS:
            if any(f.value.id in s for s in self.module_aliases):
                return f.attr
        if isinstance(f, ast.Name):
            for scope in reversed(self.func_aliases):
                if f.id in scope:
                    return scope[f.id]
        return None

    def _is_json_value(self, node: ast.AST) -> bool:
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.attr in JSON_OPS
        ):
            return any(node.value.id in s for s in self.module_aliases)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            return any(node.id in scope for scope in self.func_aliases)
        return False

    def visit_Attribute(self, node: ast.Attribute) -> None:  # noqa: N802 - ast.NodeVisitor protocol
        if id(node) not in self._call_funcs and self._is_json_value(node):
            self.counts["indirect"] += (
                1  # json.loads used as a value: map(json.loads, ...), loads = json.loads
            )
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:  # noqa: N802
        if id(node) not in self._call_funcs and self._is_json_value(node):
            self.counts["indirect"] += 1
        self.generic_visit(node)

    def _dynamic_import_of_json(self, node: ast.Call) -> bool:
        f = node.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
        return (
            name in ("__import__", "import_module")
            and bool(node.args)
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "json"
        )

    def visit_Call(self, node: ast.Call) -> None:
        self._call_funcs.add(id(node.func))
        if self._dynamic_import_of_json(node):
            self.counts["indirect"] += 1
        op = self._json_op(node)
        if op:
            self._classify(node, op)
        if self.count_legacy:
            f = node.func
            name = (
                f.id
                if isinstance(f, ast.Name)
                else f.attr
                if isinstance(f, ast.Attribute)
                else None
            )
            if name in LEGACY:
                self.counts[f"legacy:{name}"] += 1
        self._recover_call(node)
        self.generic_visit(node)

    # -- the `recover:` category (#838 B1): a read that leaves a damaged file for its caller -----------------------
    def _qualname(self) -> str:
        return ".".join(self.scope_names) or "<module>"

    def _recover_call(self, node: ast.Call) -> None:
        """Remember a call that may match: R1 (a raising `recover=` to a non-JSONL callee) or R2 (`strict=True` to a JSONL reader)."""
        callee = _callee_text(node)
        by_name = {k.arg: k.value for k in node.keywords if k.arg}
        span = {node.lineno, node.end_lineno or node.lineno}
        if _callee_matches(callee, JSONL_READERS):
            strict = by_name.get("strict")
            if isinstance(strict, ast.Constant) and strict.value is True:
                self._recover_pending.append((self._qualname(), span, None))
        elif "recover" in by_name:
            self._recover_pending.append((self._qualname(), span, by_name["recover"]))

    def _recover_defaults(self, args: ast.arguments, key_name: str) -> None:
        positional = [*args.posonlyargs, *args.args]
        pairs = list(zip(positional[len(positional) - len(args.defaults) :], args.defaults, strict=True))
        pairs += [(a, d) for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True) if d is not None]
        for arg, default in pairs:
            if arg.arg == "recover":
                span = set(range(arg.lineno, (default.end_lineno or default.lineno) + 1))
                self._recover_pending.append((key_name, span, default))

    def _raising(self, value: ast.AST | None) -> bool:
        """True for `Recovery.RAISE`/`RESTORE` (the file's own name for `Recovery`, or any `.Recovery.` chain), also under a conditional."""
        if value is None:  # an R2 strict call: already matched
            return True
        if isinstance(value, ast.IfExp):
            return self._raising(value.body) or self._raising(value.orelse)
        if isinstance(value, ast.Attribute) and value.attr in RAISING_RECOVERY:
            base = value.value
            if isinstance(base, ast.Name):
                return base.id in self.recovery_names
            return isinstance(base, ast.Attribute) and base.attr == "Recovery"
        return False

    def _resolve_recover_sites(self) -> None:
        # Resolved after the whole module is visited, so an import below its use, or inside another function, still resolves.
        for key, span, value in self._recover_pending:
            if self._raising(value) and not self._marked(span):
                self.counts[RECOVER_PREFIX + key] += 1

    # -- the `skip` category: a try around a shared reader whose handler swallows the fault -----------------------
    def visit_Try(self, node: ast.Try) -> None:  # noqa: N802 - ast.NodeVisitor protocol
        if _calls_a_reader(node.body):
            for handler in node.handlers:
                if not self._handler_is_cleared(handler):
                    self.counts["skip"] += 1
        self.generic_visit(node)

    visit_TryStar = visit_Try  # noqa: N815 - ast.NodeVisitor protocol; `except*` handlers count like `except`

    def _handler_is_cleared(self, handler: ast.ExceptHandler) -> bool:
        if _always_raises(handler.body):
            return True
        # a hand-off clears the handler only when it always runs: a call under an if, loop or inner try may not
        unconditional = [s for s in handler.body if not isinstance(s, _CONDITIONAL_STATEMENTS)]
        if any(
            _callee_matches(_callee_text(c), REPAIR_HANDOFFS)
            for c in _scope_calls(unconditional, own_try_bodies=False)
        ):
            return True
        # the marker may sit on the `except` line, or on a continuation line of a multi-line header, or (one-line handler) on the line of
        # its single statement; a marker on the first body line of a multi-line handler does not count
        type_end = handler.type.end_lineno if handler.type is not None else handler.lineno
        header_end = max(type_end or handler.lineno, handler.body[0].lineno - 1)
        return self._marked(set(range(handler.lineno, header_end + 1)))

    def _marked(self, span: set[int]) -> bool:
        for ln in span:
            m = MARKER.search(self.lines[ln - 1])
            if m:
                return True
        for ln in span:
            if re.search(r"#\s*json-io:\s*ok\b", self.lines[ln - 1]):
                self.bad_markers.append(ln)  # a marker with no reason does not exempt
        return False

    def _classify(self, node: ast.Call, op: str) -> None:
        if self._marked({node.lineno, node.end_lineno or node.lineno}):
            return
        file_vars, assigned, write_arg_names = getattr(self, "_flow", (set(), {}, set()))
        in_function = bool(self.fn_stack)
        kind = "not-file-io"
        if op == "load":
            kind = "read"
        elif op == "dump":
            kind = "write"
        elif op == "loads" and node.args:
            arg = node.args[0]
            if _has_read_call(arg) or (in_function and _roots(arg) & file_vars):
                kind = "read"
        elif op == "dumps":
            if self._dumps_flows_to_write(node, assigned, write_arg_names, in_function):
                kind = "write"
        self.counts[kind] += 1

    def _dumps_flows_to_write(
        self, node: ast.Call, assigned, write_arg_names, in_function: bool
    ) -> bool:
        fn = self._fn_node if in_function else None
        root = fn if fn is not None else None
        if root is None:
            return False
        # directly inside the arguments of a write call
        for n in ast.walk(root):
            if isinstance(n, ast.Call) and self._is_write_call(n):
                for a in [*n.args, *[k.value for k in n.keywords]]:
                    if any(c is node for c in ast.walk(a)):
                        return True
        # assigned to a name that is later passed to a write call
        for name, values in assigned.items():
            if name in write_arg_names and any(any(c is node for c in ast.walk(v)) for v in values):
                return True
        return False


def scan_source(source: str, rel: str, tree: ast.Module | None = None) -> Counter[str]:
    """The counts for one module; pass ``tree`` (parsed from ``source``) to skip parsing it again."""
    tree = ast.parse(source) if tree is None else tree
    scanner = _FileScan(source.splitlines(), rel not in SKIP_LEGACY_IN)
    scanner.visit(tree)
    return scanner.counts


def scan(root: Path) -> dict[str, Counter[str]]:
    out: dict[str, Counter[str]] = {}
    for path in sorted((root / "brain").rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel in SKIP_FILES or "__pycache__" in path.parts:
            continue
        counts = scan_source(path.read_text(encoding="utf-8"), rel)
        if counts:
            out[rel] = counts
    return out


def scan_repo() -> dict[str, Counter[str]]:
    """``scan`` of this repository, from the process-wide parsed copy of ``brain/`` (tests/source_tree.py)."""
    from tests.source_tree import (  # imported here: this file also runs as a script
        brain_sources,
        brain_trees,
    )

    trees = brain_trees()
    out: dict[str, Counter[str]] = {}
    for rel, source in brain_sources().items():
        if rel in SKIP_FILES:
            continue
        counts = scan_source(source, rel, trees[rel])
        if counts:
            out[rel] = counts
    return out


# ---------------------------------------------------------------------------------------------------------------
# Allowlist
# ---------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Entry:
    count: int
    tag: str
    incoming: str | None
    permanent: bool


def parse_allowlist(text: str) -> dict[tuple[str, str], Entry]:
    out: dict[tuple[str, str], Entry] = {}
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        body, _, comment = line.partition("#")
        parts = [p.strip() for p in body.split("::")]
        if len(parts) != 3 or not parts[2].isdigit():
            raise ValueError(
                f"allowlist line {n}: expected `path::kind::count  # tag`, got {raw!r}"
            )
        tag = comment.strip()
        if not TAG_OK.match(tag):
            raise ValueError(
                f"allowlist line {n}: needs a tag (G1-G9, permanent: why, incoming: #N), got {tag!r}"
            )
        key = (parts[0], parts[1])
        if key in out:
            raise ValueError(f"allowlist line {n}: duplicate entry {key}")
        m = re.search(r"incoming:\s*(#\d+)", tag)
        out[key] = Entry(int(parts[2]), tag, m.group(1) if m else None, tag.startswith("permanent"))
    return out


def _route_hint(kind: str) -> str:
    if kind.startswith(RECOVER_PREFIX):
        return (
            "this read hands a damaged file to its caller: move it to CONTENT, HEAL or the walk, or mark the site "
            "`# json-io: ok -- <spec section>` when its caller repairs or replaces the file"
        )
    if kind == "skip":
        return (
            "re-raise the fault, or mark the handler `# json-io: ok -- <spec section>`; "
            "a handler that only logs still counts until the read reports the fault itself"
        )
    return "route it through brain.health.json_io"


def compare(
    root: Path, observed: dict[str, Counter[str]], allow: dict[tuple[str, str], Entry]
) -> tuple[list[str], list[str]]:
    """(errors, warnings) of the observed counts against the allowlist; also the call-node oracle."""
    errors: list[str] = []
    warns: list[str] = []
    for (rel, kind), entry in sorted(allow.items()):
        obs = observed.get(rel, Counter()).get(kind, 0)
        exists = (root / rel).exists()
        if obs > entry.count:
            errors.append(
                f"{rel}: {obs} `{kind}` site(s), allowlist says {entry.count}: {_route_hint(kind)}"
            )
        elif obs < entry.count:
            if entry.incoming:
                if exists:
                    warns.append(
                        f"{rel}::{kind}: {obs} < ceiling {entry.count}; if {entry.incoming} has merged, lower the "
                        f"ceiling to {obs} and drop the tag"
                    )
            elif not exists or obs == 0:
                errors.append(f"{rel}::{kind}: no longer present; remove this allowlist entry")
            else:
                errors.append(
                    f"{rel}::{kind}: observed {obs}, ceiling {entry.count}: lower the ceiling to {obs}"
                )
    for rel, counts in observed.items():
        for kind, n in counts.items():
            if n > 0 and (rel, kind) not in allow:
                hint = (
                    _route_hint(kind)
                    if kind == "skip" or kind.startswith(RECOVER_PREFIX)
                    else "use brain.health.json_io (or `# json-io: ok -- reason`)"
                )
                errors.append(f"{rel}: {n} `{kind}` site(s) not in the allowlist: {hint}")
    return errors, warns


def format_observed(observed: dict[str, Counter[str]]) -> str:
    lines = []
    for rel in sorted(observed):
        for kind in sorted(observed[rel]):
            lines.append(f"{rel}::{kind}::{observed[rel][kind]}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.slow(reason='1.4 s of CPU in its call phase on a 4-core dev VM, 1.4 s wall (serial run for #540, J12)')
def test_cs2_a_the_tree_matches_the_allowlist() -> None:
    allow = parse_allowlist(ALLOWLIST.read_text(encoding="utf-8"))
    errors, warns = compare(REPO, scan_repo(), allow)
    _emit(warns)
    assert not errors, "\n".join(errors)


def _kinds(source: str, rel: str = "brain/x.py") -> dict[str, int]:
    return dict(scan_source(source, rel))


@pytest.mark.parametrize(
    "source,expected",
    [
        ("import json\ndef f(fh):\n    return json.load(fh)\n", {"read": 1}),
        (
            "import json\nfrom pathlib import Path\ndef f(p):\n    return json.loads(Path(p).read_text())\n",
            {"read": 1},
        ),
        (
            "import json\ndef f(p):\n    text = p.read_text()\n    return json.loads(text)\n",
            {"read": 1},
        ),
        (
            "import json\ndef f(p):\n    raw = p.read_bytes()\n    return json.loads(raw.decode('utf-8'))\n",
            {"read": 1},
        ),
        (
            "import json\ndef f(p):\n    with open(p) as fh:\n        for line in fh:\n            json.loads(line)\n",
            {"read": 1},
        ),
        (
            "import json\ndef f(p):\n    for n, line in enumerate(p.read_text().splitlines()):\n        json.loads(line)\n",
            {"read": 1},
        ),
        ("import json\ndef f(fh, d):\n    json.dump(d, fh)\n", {"write": 1}),
        ("import json\ndef f(p, d):\n    p.write_text(json.dumps(d))\n", {"write": 1}),
        ("import json\ndef f(fh, d):\n    fh.write(json.dumps(d) + '\\n')\n", {"write": 1}),
        (
            "import json\ndef f(fh, d):\n    line = json.dumps(d)\n    fh.write(line)\n",
            {"write": 1},
        ),
        ("import json as j\ndef f(p):\n    return j.loads(p.read_text())\n", {"read": 1}),
        ("from json import loads as l\ndef f(p):\n    return l(p.read_text())\n", {"read": 1}),
        (
            "def f(p):\n    import json as _json\n    return _json.loads(p.read_text())\n",
            {"read": 1},
        ),
        ("import json\ndef f(reply):\n    return json.loads(reply)\n", {"not-file-io": 1}),
        (
            "import json\ndef f(p, provider):\n    prompt = p.read_text()\n    return json.loads(provider.complete(prompt))\n",
            {"not-file-io": 1},
        ),
        ("import json\ndef f(d):\n    return json.dumps(d)\n", {"not-file-io": 1}),
        (
            "from brain.health.attempt_heal import attempt_heal\ndef f(p):\n    return attempt_heal(p, dict)\n",
            {"legacy:attempt_heal": 1},
        ),
        (
            "from brain.health import jsonl_reader as r\ndef f(p):\n    return r.read_jsonl_skipping_corrupt(p)\n",
            {"legacy:read_jsonl_skipping_corrupt": 1},
        ),
        (
            "from brain.health.attempt_heal import save_with_backup\ndef f(p, d):\n    save_with_backup(p, d)\n",
            {"legacy:save_with_backup": 1},
        ),
        (
            "import json\ndef outer(p, d):\n    def inner(x):\n        return x\n    p.write_text(json.dumps(d))\n",
            {"write": 1},
        ),
        # F8 (code review): the first-class and dynamic-import forms, and open() as a direct iteration source
        (
            "import json\ndef f(p):\n    return list(map(json.loads, p.read_text().splitlines()))\n",
            {"indirect": 1},
        ),
        (
            "import json\nloads = json.loads\ndef f(p):\n    return loads(p.read_text())\n",
            {"indirect": 1},
        ),
        (
            "from json import loads as l\ndef f(p):\n    return list(map(l, p.read_text().splitlines()))\n",
            {"indirect": 1},
        ),
        (
            "def f(p):\n    j = __import__('json')\n    return j.loads(p.read_text())\n",
            {"indirect": 1},
        ),
        (
            "import importlib\ndef f():\n    return importlib.import_module('json')\n",
            {"indirect": 1},
        ),
        ("import json\ndef f(p):\n    for l in open(p):\n        json.loads(l)\n", {"read": 1}),
        ("import json\ndef f(p):\n    return [json.loads(l) for l in open(p)]\n", {"read": 1}),
        ("import json\ndef f(p):\n    return [json.loads(l) for l in p.open()]\n", {"read": 1}),
    ],
)
def test_cs2_b_each_pattern_family_is_classified(source: str, expected: dict[str, int]) -> None:
    assert _kinds(source) == expected


def test_cs2_b_the_legacy_helper_files_do_not_count_their_own_definitions() -> None:
    src = "def attempt_heal(p, f):\n    return attempt_heal(p, f)\n"
    assert scan_source(src, "brain/health/attempt_heal.py") == Counter()


def _allow(text: str) -> dict:
    return parse_allowlist(text)


def _compare(tmp_path: Path, files: dict[str, str], allow_text: str):
    for rel, src in files.items():
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(
            src, encoding="utf-8"
        )  # a real brain/ file holds non-ASCII; the platform codec is not UTF-8
    return compare(tmp_path, scan(tmp_path), _allow(allow_text))


_ONE_READ = "import json\ndef f(p):\n    return json.loads(p.read_text())\n"


def test_cs2_c_a_site_above_its_ceiling_fails(tmp_path: Path) -> None:
    two = _ONE_READ + "def g(p):\n    return json.loads(p.read_text())\n"
    errors, _ = _compare(tmp_path, {"brain/x.py": two}, "brain/x.py::read::1   # G3\n")
    assert errors and "2" in errors[0] and "json_io" in errors[0]


def test_cs2_c_a_site_in_no_allowlist_entry_fails(tmp_path: Path) -> None:
    errors, _ = _compare(tmp_path, {"brain/x.py": _ONE_READ}, "")
    assert errors and "not in the allowlist" in errors[0]


def test_cs2_c_a_new_caller_of_a_legacy_helper_fails(tmp_path: Path) -> None:
    src = "from brain.health.attempt_heal import attempt_heal\ndef f(p):\n    return attempt_heal(p, dict)\n"
    errors, _ = _compare(tmp_path, {"brain/x.py": src}, "")
    assert errors and "legacy:attempt_heal" in errors[0]


def test_cs2_d_an_untagged_drop_below_the_ceiling_fails_with_a_message_to_lower_it(
    tmp_path: Path,
) -> None:
    errors, _ = _compare(tmp_path, {"brain/x.py": _ONE_READ}, "brain/x.py::read::3   # G3\n")
    assert len(errors) == 1 and "lower the ceiling to 1" in errors[0]


def test_cs2_d_a_tagged_drop_passes_and_emits_a_warning_that_the_test_run_shows(
    tmp_path: Path,
) -> None:
    errors, warns = _compare(
        tmp_path, {"brain/x.py": _ONE_READ}, "brain/x.py::read::3   # G3; incoming: #429\n"
    )
    assert (
        errors == []
        and len(warns) == 1
        and "#429" in warns[0]
        and "lower the ceiling to 1" in warns[0]
    )
    with pytest.warns(UserWarning, match="lower the ceiling to 1"):
        _emit(warns)


def _emit(warns: list[str]) -> None:
    for w in warns:
        warnings.warn(w, stacklevel=1)


def test_cs2_d_an_incoming_entry_for_a_file_that_does_not_exist_yet_passes_silently(
    tmp_path: Path,
) -> None:
    errors, warns = _compare(tmp_path, {}, "brain/health/new.py::write::1   # G6; incoming: #427\n")
    assert errors == [] and warns == []


def test_cs2_d_an_untagged_entry_for_a_file_that_is_gone_fails(tmp_path: Path) -> None:
    errors, _ = _compare(tmp_path, {}, "brain/gone.py::read::1   # G3\n")
    assert errors and "remove this allowlist entry" in errors[0]


def test_cs2_e_a_marker_with_a_reason_exempts_one_call_and_one_without_does_not() -> None:
    ok = "import json\ndef f(p):\n    return json.loads(p.read_text())  # json-io: ok -- bootstrap, must not import brain\n"
    assert _kinds(ok) == {}
    bare = "import json\ndef f(p):\n    return json.loads(p.read_text())  # json-io: ok\n"
    assert _kinds(bare) == {"read": 1}


def test_cs2_e_allowlist_lines_need_a_tag_and_a_count() -> None:
    with pytest.raises(ValueError):
        parse_allowlist("brain/x.py::read::1\n")
    with pytest.raises(ValueError):
        parse_allowlist("brain/x.py::read::one   # G3\n")
    with pytest.raises(ValueError):
        parse_allowlist("brain/x.py::read::1   # G3\nbrain/x.py::read::2   # G3\n")


def test_cs2_b_a_non_ascii_source_is_scanned_as_utf8(tmp_path: Path) -> None:
    source = (
        "# caf\u00e9 \u65e5\u672c\nimport json\ndef f(p):\n    return json.loads(p.read_text())\n"
    )
    errors, _ = _compare(tmp_path, {"brain/x.py": source}, "brain/x.py::read::1   # G3\n")
    assert errors == []


@pytest.mark.no_base_failure(
    reason="#540 rewrite of an existing test (new id from a rename or a new parameter) asserting what its predecessor asserted; the old code passes it"
)
def test_cs2_g_the_call_node_oracle_passes_at_its_own_counts_and_one_added_call_fails(
    tmp_path: Path,
) -> None:
    """A copy of a real file passes against an allowlist of its own counts, and one added json call fails it.

    The added call is a `not-file-io` site. If the file already lists that kind, the failure is "over the
    ceiling"; if it doesn't, the failure is "not in the allowlist". The assertion accepts either, so the test
    checks that the extra call is caught, not which of the two checks catches it.

    The file is the first one the real allowlist still holds a direct read or write for, so a migration that
    removes a file's last call moves the test to another file instead of leaving it with nothing to count.
    """
    allow = parse_allowlist(ALLOWLIST.read_text(encoding="utf-8"))
    held = sorted(path for path, kind in allow if kind in ("read", "write"))
    assert held, "the allowlist holds no direct read or write, so this oracle has no real file to copy"
    rel = held[0]
    real = (REPO / rel).read_text(encoding="utf-8")
    observed_real = scan_source(real, rel)
    total = sum(v for k, v in observed_real.items() if k in ("read", "write", "not-file-io"))
    allow_text = "".join(f"{rel}::{k}::{v}   # G3\n" for k, v in observed_real.items())
    errors, _ = _compare(tmp_path, {rel: real}, allow_text)
    assert errors == [] and total >= 1
    bumped = real + "\n\ndef _extra(blob):\n    import json\n    return json.loads(blob)\n"
    errors, _ = _compare(tmp_path, {rel: bumped}, allow_text)
    assert errors and "not-file-io" in errors[0]


def test_cs4_json_io_has_no_second_atomic_writer_or_backup_rotation() -> None:
    """One API: json_io.py writes through the shared save engine in brain.utils.atomic_write; the only deliberate duplicate is the heal (plan P11)."""
    src = (REPO / "brain" / "health" / "json_io.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {
        "os.replace",
        "os.rename",
        "shutil.move",
        "shutil.copy2",
        "shutil.copyfile",
        "tempfile.mkstemp",
    }
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Call):
                dotted = ast.unparse(node.func)
                assert dotted not in forbidden, f"{fn.name}: {dotted}"
                if dotted == "os.fsync":  # only the one append path (behind append_jsonl and append_text, #781) syncs a file itself
                    assert fn.name == "_append_payload", f"{fn.name}: a second atomic writer"
    assert ".bak{i + 1}" not in src, "a backup rotation loop"
    assert "save_with_backup_text(" in src


def test_cs6_importing_json_io_first_pulls_in_nothing_from_the_bridge() -> None:
    import subprocess

    code = (
        "import sys\n"
        "import brain.health.json_io\n"
        "bad = sorted(m for m in sys.modules if m == 'brain.bridge' or m.startswith('brain.bridge.'))\n"
        "print(bad)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        cwd=REPO,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


# ---------------------------------------------------------------------------------------------------------------
# Phase-2 end state (criteria PC1, PC2 of 1.5-criteria-phase2.md)
# ---------------------------------------------------------------------------------------------------------------

_DELETED_LEGACY_NAMES = {
    "attempt_heal",
    "_heal_from_baks",
    "_load_and_validate",
    "read_jsonl_skipping_corrupt",
    "iter_jsonl_streaming",
    "read_last_n_jsonl_lines",
}

# Frozen copies of what the held felt-time files still call, byte for byte (main's rulings, 2026-10-18).
_KEPT_SAVE_WITH_BACKUP = (
    "def save_with_backup(path: Path, data: Any, backup_count: int = 3) -> None:\n"
    '    """Atomic JSON save with .bak rotation. Delegates to save_with_backup_text."""\n'
    '    save_with_backup_text(path, json.dumps(data, indent=2) + "\\n", backup_count=backup_count)'
)


def _def_names(source: str) -> set[str]:
    """The names of the top-level defs and classes of a source text."""
    return set(_top_defs(ast.parse(source)))


def _top_defs(tree: ast.Module) -> dict[str, ast.AST]:
    return {
        n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }


def _defs(path: Path) -> dict[str, ast.AST]:
    return _top_defs(ast.parse(path.read_text(encoding="utf-8")))


# The one place a JSONL line is judged, below json_io (#643); a new function here changes `test_pc2` (#838 spec 11.1 (2)).
_JSONL_READER_DEFS = {
    "JsonlLineError",
    "UnloadableJsonlLineError",
    "LineVerdict",
    "classify_line",
    "_parse_lines",
    "iter_jsonl_skipping_corrupt",
    "first_damaged_line",  # the shared save's check before a rotation (#838 7.1)
}
# The functions of json_io.py that judge or parse a JSONL line; a new hand-written skip loop there changes this set
# (#838 spec 11.1 (3)).
_JSON_IO_LINE_JUDGES = {"_stream", "_stream_raw", "_reversed_rows"}
_LINE_JUDGING_CALLS = {"classify_line", "_parse_lines", "json.loads", "json.load"}


def _line_judges(source: str) -> set[str]:
    """The names of the functions in ``source`` whose own body (nested defs excluded) judges or parses a line."""
    return {
        fn.name
        for fn in ast.walk(ast.parse(source))
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
        and any(_callee_text(c) in _LINE_JUDGING_CALLS for c in _scope_calls(fn.body, own_try_bodies=False))
    }


def test_pc2_legacy_names_are_undefined_and_kept_helpers_are_exact() -> None:
    from tests.source_tree import brain_sources, brain_trees

    for rel, tree in brain_trees().items():
        defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        assert not (defined & _DELETED_LEGACY_NAMES), (rel, defined & _DELETED_LEGACY_NAMES)
    heal = REPO / "brain" / "health" / "attempt_heal.py"
    swb = _defs(heal)["save_with_backup"]
    assert ast.dump(swb) == ast.dump(ast.parse(_KEPT_SAVE_WITH_BACKUP).body[0]), "save_with_backup must stay byte-identical"
    # classify_line and LineVerdict are here on purpose (#643): the one place a JSONL line is judged, below json_io
    assert _def_names(brain_sources()["brain/health/jsonl_reader.py"]) == _JSONL_READER_DEFS
    # The only brain modules that still call the kept helpers are the held felt-time files.
    importers = set()
    for rel, text in brain_sources().items():
        if rel in ("brain/health/attempt_heal.py", "brain/health/jsonl_reader.py", "brain/health/json_io.py"):
            continue
        if re.search(r"import[^\n]*\b(save_with_backup|iter_jsonl_skipping_corrupt)\b", text):
            importers.add(rel)
    assert importers == {
        "brain/felt_time/state.py",
        "brain/felt_time/chat_log.py",
        "brain/felt_time/anchors.py",
    }, importers


def test_cs2_h_the_allowlist_end_state_has_only_not_file_io_and_held_entries() -> None:
    allow = parse_allowlist(ALLOWLIST.read_text(encoding="utf-8"))
    for (rel, kind), entry in sorted(allow.items()):
        if kind == "not-file-io":
            continue
        assert entry.tag.startswith("held:"), f"{rel}::{kind} is neither not-file-io nor held: {entry.tag!r}"
        assert not entry.permanent, f"{rel}::{kind}: permanent entries are in-site markers now"
        if kind == "skip" or kind.startswith(RECOVER_PREFIX):
            assert entry.tag == SKIP_HELD_TAG, f"{rel}::{kind}: {entry.tag!r}"
    assert not any(k == "indirect" for (_r, k) in allow)

    # A closed set: a new `held:` entry (or a new in-site marker file) is a decision, so it changes this test too.
    held = {rel for (rel, kind), entry in allow.items() if entry.tag.startswith("held:")}
    assert held == {
        "brain/body/energy_inputs.py",
        "brain/bridge/call_counter.py",
        "brain/bridge/cli_throttle.py",
        "brain/bridge/persona_state.py",
        "brain/bridge/provider.py",
        "brain/bridge/server.py",
        "brain/bridge/shutdown_progress.py",
        "brain/bridge/supervisor.py",
        "brain/chat/engine.py",
        "brain/emotion/engine_files.py",
        "brain/emotion/vocabulary_file.py",
        "brain/felt_time/anchors.py",
        "brain/felt_time/chat_log.py",
        "brain/felt_time/state.py",
        "brain/files/protected_memory.py",
        "brain/health/attempt_heal.py",
        "brain/health/soul_candidate_repair.py",
        "brain/ingest/pipeline.py",
        "brain/memory/recall_diagnostics.py",
        "brain/migrator/companion_emergence.py",
        "brain/model_migration.py",
        "brain/notes/runner.py",
        "brain/recovery/cli.py",
    }, held
    from tests.source_tree import brain_sources

    marked = {rel for rel, text in brain_sources().items() if "# json-io: ok --" in text}
    assert marked == {
        # #838 step 24 (6.4): store-open sites; the shared open reports a refused open
        "brain/bridge/feed.py",
        "brain/bridge/persona_state.py",
        "brain/bridge/server.py",
        "brain/bridge/supervisor.py",
        "brain/chat/prompt.py",
        "brain/engines/consolidation.py",
        "brain/felt_time/__init__.py",
        "brain/health/walker.py",
        "brain/initiate/review.py",
        "brain/initiate/tools.py",
        "brain/kindled_link/relationship.py",
        "brain/memory/floor_startup.py",
        "brain/memory/known_names.py",
        "brain/memory/relevance.py",
        "brain/self_model/resolve.py",
        "brain/bridge/db_repair.py",  # #838 step 24 (8.5): an unparseable damage note is rebuilt
        "brain/cli.py",
        "brain/creative/dna.py",  # #838 B1: the kept recover sites (bundled defaults, migration sources, repair and reload)
        "brain/emotion/engine_files.py",  # #838 step 15 (4.6): `read_changes`' repair of a change-log file; its two handlers
        "brain/emotion/persona_loader.py",  # #838 step 6 (3.9): the reload's I/O-fault handler keeps the held copy
        "brain/emotion/vocabulary_file.py",
        "brain/engines/_interests.py",
        "brain/engines/reflex.py",
        "brain/health/daily_copy.py",  # #838 step 29 (2.3): a `rolled_to` pointer that cannot be read stops that buffer's step
        "brain/chat/voice.py",  # #838 step 35 (6.5): a question that cannot be written never stops the reply's read
        "brain/recovery/engine.py",  # #838 step 35 (8.7): a damage note that cannot be read is taken for new damage
        "brain/health/damage_note.py",  # #838 step 23 (8.5): an unreadable damage note counts as a note
        "brain/health/question_notice.py",  # #838 step 30 (6.5): a note that cannot be written and an answer that cannot be read
        "brain/health/unreadable.py",  # #838 step 30 (6.5): a database copy or pair record that cannot be used
        "brain/health/log_rotation.py",
        "brain/ingest/buffer.py",
        "brain/ingest/extraction_backfill.py",  # #838 step 11b (2.3): a cursor that cannot be read, reported by the read
        "brain/memory/judge_lora.py",  # #838 step 11b (2.3): a judge pointer that cannot be read, reported by the read
        "brain/kindled_link/identity.py",  # #838 step 18 (9.3): a fingerprint record that cannot be read, reported by the read
        "brain/initiate/audit.py",  # #838 step 28 (4.1): a failed keep-aside has reported itself; the state change is not written
        "brain/initiate/emit.py",  # #838 step 26b (2.3): a set-aside queue file that fails to read or delete stays, reported
        "brain/memory/pending.py",  # #838 step 26b (2.3): the same for the pending queue's set-aside files
        "brain/initiate/reflection.py",  # #841: d_reason's string escape (owner decision 2026-11-28)
        "brain/migrator/companion_emergence.py",
        "brain/migrator/emergence_kit.py",
        "brain/migrator/og.py",
        "brain/migrator/og_interests.py",
        "brain/migrator/og_reflex.py",
        "brain/tunables.py",  # #838 step 7 (10.1): the settings reader's handlers
        "brain/tunables_migration.py",
        "brain/update/overlay_hook.py",
    }, marked


# ---------------------------------------------------------------------------------------------------------------
# The `skip` category (#838 step 1, spec 11.1 and 11.2)
# ---------------------------------------------------------------------------------------------------------------

_NO_BASE = (
    "the scanner and its pinned sets are new test code over unchanged product code, so the base passes by design; "
    "a scanner that counts nothing fails the positive cases of the skip table in this file"
)


def _try(call: str, handler: str, exc: str = "OSError") -> str:
    body = "".join(f"        {line}\n" for line in handler.splitlines())
    return f"def f(p):\n    try:\n        x = {call}\n    except {exc} as e:\n{body}"


_SKIP = {"skip": 1}
_SKIP_CASES = [
    # (a) the handler that returns, passes or logs, around each family
    pytest.param(_try("json_io.read_json(p)", "return None"), _SKIP, id="a-json-io-qualified"),
    pytest.param(_try("read_json(p)", "pass"), _SKIP, id="a-json-io-bare"),
    pytest.param(_try("read_jsonl_tail(p, 3)", "logger.warning('x')"), _SKIP, id="a-jsonl"),
    pytest.param(_try("read_toml(p)", "return {}"), _SKIP, id="a-toml"),
    pytest.param(_try("read_text_result(p, default=d)", "return None"), _SKIP, id="a-text"),
    pytest.param(_try("json_io.read_text_result(p, default=d)", "pass"), _SKIP, id="a-text-qualified"),
    pytest.param(_try("MemoryStore(p)", "return None"), _SKIP, id="a-store-class"),
    pytest.param(_try("load_known_names(p)", "return None"), _SKIP, id="a-store-function"),
    pytest.param(_try("open_store_connection(p)", "pass"), _SKIP, id="a-store-open"),
    pytest.param(_try("buffer.read_session(p, 's')", "return []"), _SKIP, id="a-wrapper"),
    pytest.param(_try("read_counts()", "return {}"), _SKIP, id="a-wrapper-bare"),
    # (b) one count per handler
    pytest.param(
        "def f(p):\n    try:\n        read_json(p)\n    except OSError:\n        pass\n    except ValueError:\n        pass\n",
        {"skip": 2},
        id="b-two-handlers",
    ),
    pytest.param(
        "def f(p):\n    try:\n        read_json(p)\n    except OSError:\n        pass\n    except ValueError:\n        raise\n",
        _SKIP,
        id="b-one-of-two-swallows",
    ),
    # (c) a raise at the top of the handler
    pytest.param(_try("read_json(p)", "raise"), {}, id="c-bare-raise"),
    pytest.param(_try("read_json(p)", "log.warning('x')\nraise Wrapped('x') from e"), {}, id="c-raise-from"),
    # (d) a conditional or hidden raise does not exempt
    pytest.param(_try("read_json(p)", "if strict:\n    raise\nreturn None"), _SKIP, id="d-conditional-raise"),
    pytest.param(_try("read_json(p)", "if strict:\n    raise A()\nelse:\n    raise B()"), {}, id="d-if-else-both-raise"),
    pytest.param(_try("read_json(p)", "if strict:\n    raise A()\nelse:\n    return None"), _SKIP, id="d-if-else-one-raises"),
    pytest.param(_try("read_json(p)", "def g():\n    raise\nreturn None"), _SKIP, id="d-raise-in-nested-def"),
    pytest.param(_try("read_json(p)", "try:\n    raise\nexcept Exception:\n    pass"), _SKIP, id="d-inner-try-swallows"),
    pytest.param(_try("read_json(p)", "with lock:\n    raise"), {}, id="d-raise-in-with"),
    pytest.param(_try("read_json(p)", "try:\n    pass\nfinally:\n    raise"), {}, id="d-finally-raises"),
    # (e) repair hand-offs are qualified
    pytest.param(_try("read_json(p)", "vocabulary_file.repair(p)"), {}, id="e-repair"),
    pytest.param(_try("read_json(p)", "engine_rebuild.rebuild(p)"), {}, id="e-rebuild"),
    pytest.param(_try("read_text_result(p, default=d)", "vocabulary_file.repair(p)"), {}, id="e-text-repair"),
    pytest.param(_try("read_json(p)", "engine_rebuild.replay(p)"), {}, id="e-replay"),
    pytest.param(_try("read_json(p)", "brain.emotion.vocabulary_file.repair(p)"), {}, id="e-repair-dotted"),
    pytest.param(_try("read_json(p)", "other.rebuild(p)"), _SKIP, id="e-other-rebuild"),
    pytest.param(_try("read_json(p)", "repair(p)"), _SKIP, id="e-bare-repair"),
    pytest.param(_try("read_json(p)", "my_vocabulary_file.repair(p)"), _SKIP, id="e-suffix-without-dot"),
    # (f) no reader call, or no handler
    pytest.param(_try("open_it(p)", "return None"), {}, id="f-no-reader"),
    pytest.param("def f(p):\n    try:\n        read_json(p)\n    finally:\n        done()\n", {}, id="f-finally-only"),
    # (g) a reader only inside a nested scope of the try body
    pytest.param(_try("(lambda: read_json(p))", "return None"), {}, id="g-lambda"),
    pytest.param(
        "def f(p):\n    try:\n        def g():\n            return read_json(p)\n    except OSError:\n        pass\n",
        {},
        id="g-nested-def",
    ),
    # (h) nested try: the innermost try with handlers owns its body
    pytest.param(
        "def f(p):\n    try:\n        try:\n            read_json(p)\n        except OSError:\n            raise\n"
        "    except ValueError:\n        pass\n",
        {},
        id="h-inner-body-not-outer",
    ),
    pytest.param(
        "def f(p):\n    try:\n        try:\n            read_json(p)\n        except OSError:\n            pass\n"
        "    except ValueError:\n        pass\n",
        _SKIP,
        id="h-inner-swallows-outer-quiet",
    ),
    pytest.param(
        "def f(p):\n    try:\n        try:\n            x = 1\n        except OSError:\n            read_json(p)\n"
        "    except ValueError:\n        pass\n",
        _SKIP,
        id="h-call-in-inner-handler-counts-for-outer",
    ),
    pytest.param(
        "def f(p):\n    try:\n        try:\n            read_json(p)\n        finally:\n            done()\n"
        "    except ValueError:\n        pass\n",
        _SKIP,
        id="h-finally-only-inner-does-not-own",
    ),
    pytest.param(
        "def f(p):\n    try:\n        try:\n            x = 1\n        finally:\n            read_json(p)\n"
        "    except ValueError:\n        pass\n",
        _SKIP,
        id="h-call-in-inner-finally-counts-for-outer",
    ),
    # (i) the in-site marker, on the except line or a continuation line of its header
    pytest.param(
        "def f(p):\n    try:\n        read_json(p)\n    except (OSError,\n            ValueError): return None  # json-io: ok -- 10.1\n",
        {},
        id="i-marker-on-the-last-header-line-of-a-one-line-handler",
    ),
    pytest.param(
        "def f(p):\n    try:\n        read_json(p)\n    except OSError:  # json-io: ok -- 10.1 settings read\n        pass\n",
        {},
        id="i-marker-on-except-line",
    ),
    pytest.param(
        "def f(p):\n    try:\n        read_json(p)\n    except OSError: return None  # json-io: ok -- 10.1 settings read\n",
        {},
        id="i-marker-one-line-handler",
    ),
    pytest.param(
        "def f(p):\n    try:\n        read_json(p)\n    except (OSError,\n            ValueError):  # json-io: ok -- 10.1\n        pass\n",
        {},
        id="i-marker-continuation-line",
    ),
    pytest.param(
        "def f(p):\n    try:\n        read_json(p)\n    except OSError:  # json-io: ok\n        pass\n",
        _SKIP,
        id="i-marker-without-reason",
    ),
    # the review's extra shapes: where a reader call sits, what always runs, how names match
    pytest.param(
        _try("read_json(p)", "if x:\n    vocabulary_file.repair(p)\nreturn None"), _SKIP, id="e-conditional-repair"
    ),
    pytest.param(
        "def f(p):\n    try:\n        x = 1\n    except OSError:\n        pass\n    else:\n        read_json(p)\n",
        {},
        id="f-reader-in-outer-else",
    ),
    pytest.param(
        "def f(p):\n    try:\n        x = 1\n    except OSError:\n        pass\n    finally:\n        read_json(p)\n",
        {},
        id="f-reader-in-outer-finally",
    ),
    pytest.param(
        "def f(p):\n    try:\n        try:\n            x = 1\n        except OSError:\n            raise\n        else:\n"
        "            read_json(p)\n    except ValueError:\n        pass\n",
        _SKIP,
        id="h-call-in-inner-else-counts-for-outer",
    ),
    pytest.param(
        "def f(p):\n    try:\n        try:\n            read_json(p)\n        except* OSError:\n            raise\n"
        "    except ValueError:\n        pass\n",
        {},
        id="h-inner-except-star-owns-its-body",
    ),
    pytest.param(
        "async def f(p):\n    try:\n        read_json(p)\n    except OSError:\n        async with lock:\n            raise\n",
        {},
        id="d-raise-in-async-with",
    ),
    pytest.param(
        _try("read_json(p)", "try:\n    raise\nexcept A:\n    raise\nexcept B:\n    pass"),
        _SKIP,
        id="d-try-with-one-swallowing-handler",
    ),
    pytest.param(
        "def f(p):\n    try:\n        read_json(p)\n    except OSError:\n        return None  # json-io: ok -- 10.1\n",
        _SKIP,
        id="i-marker-on-first-body-line-of-a-multi-line-handler",
    ),
    pytest.param(_try("my_read_json(p)", "pass"), {}, id="a-name-with-a-prefix-is-not-a-reader"),
    pytest.param(_try("read_json_extra(p)", "pass"), {}, id="a-name-with-a-suffix-is-not-a-reader"),
    # where a reader call can sit in the try body, and what a nested scope hides
    pytest.param("try:\n    read_json(p)\nexcept OSError:\n    pass\n", _SKIP, id="f-try-at-module-level"),
    pytest.param(
        "class C:\n    try:\n        read_json(p)\n    except OSError:\n        pass\n", _SKIP, id="f-try-in-a-class-body"
    ),
    pytest.param(
        "def f(p):\n    try:\n        with lock:\n            read_json(p)\n    except OSError:\n        pass\n",
        _SKIP,
        id="g-reader-under-with",
    ),
    pytest.param(_try("[read_json(q) for q in p]", "pass"), _SKIP, id="g-reader-in-comprehension"),
    pytest.param(_try("go(a=read_json(p))", "pass"), _SKIP, id="g-reader-as-keyword-argument"),
    pytest.param(_try("read_json(p) if p else None", "pass"), _SKIP, id="g-reader-in-conditional-expression"),
    pytest.param(
        "async def f(p):\n    try:\n        x = await read_json(p)\n    except OSError:\n        pass\n",
        _SKIP,
        id="g-reader-awaited",
    ),
    pytest.param(
        "def f(p):\n    try:\n        class K:\n            v = read_json(p)\n    except OSError:\n        pass\n",
        {},
        id="g-reader-in-a-nested-class-is-a-known-limit",
    ),
    pytest.param(
        "def f(p):\n    try:\n        async def g():\n            return read_json(p)\n    except OSError:\n        pass\n",
        {},
        id="g-nested-async-def",
    ),
    pytest.param(
        _try("read_json(p)", "for _ in range(1):\n    vocabulary_file.repair(p)\nreturn None"),
        _SKIP,
        id="e-repair-under-for",
    ),
    pytest.param(
        _try("read_json(p)", "while x:\n    engine_rebuild.rebuild(p)"), _SKIP, id="e-repair-under-while"
    ),
    pytest.param(
        _try("read_json(p)", "try:\n    vocabulary_file.repair(p)\nexcept ValueError:\n    pass"),
        _SKIP,
        id="e-repair-under-inner-try",
    ),
    pytest.param(
        _try("read_json(p)", "try:\n    raise A()\nexcept* B:\n    raise"), {}, id="d-except-star-in-handler-raises"
    ),
    # (j) except*
    pytest.param(
        "def f(p):\n    try:\n        read_json(p)\n    except* OSError:\n        pass\n",
        _SKIP,
        id="j-except-star",
    ),
    # (k) the other categories are still counted around a skip site
    pytest.param(
        "import json\ndef f(p):\n    try:\n        return json.loads(p.read_text())\n    except OSError:\n        read_json(p)\n",
        {"read": 1},
        id="k-read-without-reader-call-in-body",
    ),
    pytest.param(
        "import json\ndef f(p):\n    try:\n        read_json(p)\n    except OSError:\n        return json.loads(p.read_text())\n",
        {"skip": 1, "read": 1},
        id="k-read-inside-handler",
    ),
]


@pytest.mark.no_base_failure(reason=_NO_BASE)
@pytest.mark.large_grid(
    reason="one literal case per rule or shape of the skip category (spec 11.2); each case pins one scanner rule against one mutation, so none is redundant",
    ids=67,
)
@pytest.mark.parametrize("source,expected", _SKIP_CASES)
def test_cs2_i_skip_handlers_are_counted_per_handler(source: str, expected: dict[str, int]) -> None:
    assert _kinds(source) == expected


@pytest.mark.no_base_failure(reason=_NO_BASE)
def test_cs2_i_a_marker_without_a_reason_is_recorded_as_bad() -> None:
    src = "def f(p):\n    try:\n        read_json(p)\n    except OSError:  # json-io: ok\n        pass\n"
    scanner = _FileScan(src.splitlines(), True)
    scanner.visit(ast.parse(src))
    assert scanner.bad_markers == [4] and scanner.counts["skip"] == 1


@pytest.mark.no_base_failure(reason=_NO_BASE)
def test_cs2_i_the_skip_message_names_the_fix_for_a_handler_not_a_json_route(tmp_path: Path) -> None:
    src = _try("read_json(p)", "pass")
    errors, _ = _compare(tmp_path, {"brain/x.py": src}, "brain/x.py::skip::0   # held: #838 level 2\n")
    assert errors and "re-raise" in errors[0] and "json-io: ok" in errors[0] and "route it" not in errors[0]
    errors, _ = _compare(tmp_path, {"brain/x.py": src}, "")  # a site in a file with no entry says the same
    assert errors and "not in the allowlist" in errors[0] and "re-raise" in errors[0]
    assert "use brain.health.json_io" not in errors[0]


@pytest.mark.no_base_failure(reason=_NO_BASE)
def test_cs2_i_skip_sites_follow_the_ceiling_rules(tmp_path: Path) -> None:
    two = _try("read_json(p)", "pass") + "def g(p):\n    try:\n        read_json(p)\n    except OSError:\n        pass\n"
    held = "brain/x.py::skip::1   # held: #838 level 2\n"
    errors, _ = _compare(tmp_path, {"brain/x.py": two}, held)
    assert errors and "2" in errors[0] and "`skip`" in errors[0]  # above its ceiling
    errors, _ = _compare(tmp_path, {"brain/x.py": two}, "")
    assert errors and "not in the allowlist" in errors[0] and "skip" in errors[0]  # no entry
    errors, _ = _compare(tmp_path, {"brain/x.py": two}, "brain/x.py::skip::3   # held: #838 level 2\n")
    assert len(errors) == 1 and "lower the ceiling to 2" in errors[0]  # the count only goes down
    errors, warns = _compare(tmp_path, {"brain/x.py": two}, "brain/x.py::skip::2   # held: #838 level 2\n")
    assert errors == [] and warns == []  # a held tag is accepted on the skip kind


@pytest.mark.no_base_failure(reason=_NO_BASE)
def test_cs2_i_a_hand_written_jsonl_skip_loop_outside_json_io_is_a_read() -> None:
    src = (
        "import json\ndef f(p):\n    out = []\n    for line in p.read_text().splitlines():\n"
        "        try:\n            out.append(json.loads(line))\n        except ValueError:\n            continue\n"
        "    return out\n"
    )
    assert _kinds(src) == {"read": 1}


@pytest.mark.no_base_failure(reason=_NO_BASE)
def test_cs2_i_the_pinned_name_sets_are_closed() -> None:
    assert SHARED_READERS == {
        "read_json", "read_json_result", "read_text_result", "read_json_walk", "iter_jsonl", "parse_jsonl", "read_jsonl",
        "iter_jsonl_raw", "read_jsonl_from", "read_jsonl_tail", "iter_jsonl_reversed",
        "read_keeping_damaged", "keep_lines_aside",
        "read_toml", "read_toml_result", "read_toml_cached",
    }  # fmt: skip
    assert STORE_OPENERS == {
        "MemoryStore", "HebbianMatrix", "SoulStore", "WorksStore", "KindledLinkStore", "load_known_names",
        "MemoryActivationBaseline", "open_store_connection",
    }  # fmt: skip
    assert WRAPPER_READERS == {"read_session", "read_session_after", "read_counts"}
    assert REPAIR_HANDOFFS == {"vocabulary_file.repair", "engine_rebuild.rebuild", "engine_rebuild.replay"}


@functools.cache
def _brain_defs_by_name() -> dict[str, tuple[tuple[str, ast.Module, ast.AST], ...]]:
    """Every def or class of ``brain/`` by name, as ``(path, module tree, node)``: one walk of the shared parsed trees per process.

    Walking all of ``brain/`` once per looked-up name used 12 s of CPU in one test (CI's 2 s budget); the lookups share this index.
    """
    from tests.source_tree import brain_trees

    index: dict[str, list[tuple[str, ast.Module, ast.AST]]] = defaultdict(list)
    for rel, tree in brain_trees().items():
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                index[n.name].append((rel, tree, n))
    return {name: tuple(found) for name, found in index.items()}


def _defined_in_brain(name: str, module_stem: str | None = None):
    """The def or class nodes called ``name`` in ``brain/`` (only in ``<module_stem>.py`` when one is given)."""
    return [
        (tree, n)
        for rel, tree, n in _brain_defs_by_name().get(name, ())
        if module_stem is None or Path(rel).stem == module_stem
    ]


def _reaches_a_store_open(tree: ast.Module, node: ast.AST) -> bool:
    """True when ``node`` calls the shared open or ``sqlite3.connect``, directly or through a helper of the same module."""
    module_defs = {
        n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    pending, seen = [node], set()
    while pending:
        current = pending.pop()
        for c in ast.walk(current):
            if not isinstance(c, ast.Call):
                continue
            text = _callee_text(c)
            if text == "sqlite3.connect" or _callee_matches(text, {"open_store_connection"}):
                return True
            helper = text.rsplit(".", 1)[-1]
            if helper in module_defs and helper not in seen:
                seen.add(helper)
                pending.append(module_defs[helper])
    return False


@pytest.mark.no_base_failure(reason=_NO_BASE)
def test_cs2_i_every_pinned_name_is_defined_in_brain_and_every_store_opener_opens_a_store() -> None:
    plain = SHARED_READERS | STORE_OPENERS | WRAPPER_READERS
    for name in sorted(plain):
        assert _defined_in_brain(name), f"{name} is not defined in brain/: a rename blinded the skip category"
    for qualified in sorted(REPAIR_HANDOFFS):
        module, _, name = qualified.rpartition(".")
        assert _defined_in_brain(name, module), f"{qualified}: no `{name}` in a module named {module}.py"
    for name in sorted(STORE_OPENERS):
        assert any(_reaches_a_store_open(t, n) for t, n in _defined_in_brain(name)), (
            f"{name} does not reach open_store_connection or sqlite3.connect: it is not a store opener"
        )


@pytest.mark.no_base_failure(reason=_NO_BASE)
def test_cs2_j_jsonl_reader_def_set_is_pinned_and_one_more_function_changes_it() -> None:
    from tests.source_tree import brain_sources

    source = brain_sources()["brain/health/jsonl_reader.py"]
    assert _def_names(source) == _JSONL_READER_DEFS
    assert _def_names(source + "\n\ndef _skip_loop(lines):\n    return []\n") != _JSONL_READER_DEFS


@pytest.mark.no_base_failure(reason=_NO_BASE)
def test_cs2_j_each_line_judging_call_form_is_seen() -> None:
    for call in ("classify_line(x)", "_parse_lines(x)", "json.loads(x)", "json.load(x)"):
        assert _line_judges(f"def f(x):\n    return {call}\n") == {"f"}, call
    nested = "def outer(x):\n    def inner(y):\n        return json.loads(y)\n    return inner\n"
    assert _line_judges(nested) == {"inner"}  # a call belongs to the function that makes it, not to its parent


@pytest.mark.no_base_failure(reason=_NO_BASE)
def test_cs2_j_json_io_line_judging_functions_are_pinned_and_one_more_changes_the_set() -> None:
    from tests.source_tree import brain_sources

    source = brain_sources()["brain/health/json_io.py"]
    assert _line_judges(source) == _JSON_IO_LINE_JUDGES
    extra = "\n\ndef _my_skip_loop(lines):\n    for line in lines:\n        if classify_line(line).bad:\n            continue\n"
    assert _line_judges(source + extra) != _JSON_IO_LINE_JUDGES


# ---------------------------------------------------------------------------------------------------------------
# The `recover:` category (#838 step 1c, B1)
# ---------------------------------------------------------------------------------------------------------------

_NO_BASE_RECOVER = (
    "the recover: scanner, its key and its pinned reader set are new test code over unchanged product code, so the base "
    "passes by design; a scanner that counts nothing fails the positive cases of the recover table in this file"
)
_IMP = "from brain.health.json_io import Recovery, read_json\n"
_RK = "recover:"


def _rk(**keys: int) -> dict[str, int]:
    return {_RK + k.replace("__", "."): v for k, v in keys.items()}


_RECOVER_CASES = [
    # (a) R1: the value, to a json_io reader, a method, a bare local function
    pytest.param(_IMP + "def f(p):\n    return read_json(p, recover=Recovery.RAISE)\n", _rk(f=1), id="a-raise"),
    pytest.param(_IMP + "def f(p):\n    return read_json(p, recover=Recovery.RESTORE)\n", _rk(f=1), id="a-restore"),
    pytest.param(_IMP + "def f(self, p):\n    return self.read(p, recover=Recovery.RAISE)\n", _rk(f=1), id="a-method"),
    pytest.param(_IMP + "def f(p):\n    return helper(p, recover=Recovery.RESTORE)\n", _rk(f=1), id="a-local-function"),
    # (b) other values and no recover keyword
    pytest.param(_IMP + "def f(p):\n    return read_json(p, recover=Recovery.HEAL)\n", {}, id="b-heal"),
    pytest.param(_IMP + "def f(p):\n    return read_json(p, recover=Recovery.CONTENT)\n", {}, id="b-content"),
    pytest.param(_IMP + "def f(p):\n    return read_json(p, recover=Recovery.DEFAULT)\n", {}, id="b-default"),
    pytest.param(_IMP + "def f(p):\n    return read_json(p)\n", {}, id="b-no-recover"),
    pytest.param(_IMP + "def f(p):\n    return read_json(p, mode=Recovery.RAISE)\n", {}, id="b-other-keyword"),
    # (c) JSONL readers: recover does not count, strict=True does
    pytest.param(_IMP + "def f(p):\n    return read_jsonl(p, recover=Recovery.RAISE)\n", {}, id="c-jsonl-raise"),
    pytest.param(_IMP + "def f(p):\n    return read_jsonl(p, strict=False, recover=Recovery.RAISE)\n", {}, id="c-jsonl-strict-false"),
    pytest.param(_IMP + "def f(p):\n    return read_jsonl(p, strict=True)\n", _rk(f=1), id="c-jsonl-strict"),
    pytest.param(_IMP + "def f(p):\n    return jio.iter_jsonl(p, strict=True, recover=Recovery.RAISE)\n", _rk(f=1), id="c-jsonl-strict-raise-once"),
    pytest.param(_IMP + "def f(p):\n    return foo.read_jsonl_tail_x(p, strict=True)\n", {}, id="c-not-a-reader-name"),
    pytest.param(_IMP + "def f(p):\n    return foo.read_jsonl_tail(p, 1, strict=True)\n", _rk(f=1), id="c-qualified-reader"),
    pytest.param(_IMP + "def f(p, flag):\n    return read_jsonl(p, strict=flag)\n", {}, id="c-strict-variable-edge"),
    pytest.param(_IMP + "def f(p):\n    return read_jsonl(p, strict=1)\n", {}, id="c-strict-int-edge"),
    pytest.param(_IMP + "def f(p, kw):\n    return read_jsonl(p, **kw)\n", {}, id="c-kwargs-edge"),
    # (d) strict=True on a non-JSONL callee
    pytest.param(_IMP + "def f(p):\n    return read_json(p, strict=True)\n", {}, id="d-strict-non-jsonl"),
    # (e) R3: parameter defaults
    pytest.param(_IMP + "def f(p, recover=Recovery.RAISE):\n    return p\n", _rk(f=1), id="e-positional"),
    pytest.param(_IMP + "def f(p, *, recover=Recovery.RESTORE):\n    return p\n", _rk(f=1), id="e-kwonly"),
    pytest.param(_IMP + "async def f(p, recover=Recovery.RAISE):\n    return p\n", _rk(f=1), id="e-async"),
    pytest.param(_IMP + "class A:\n    def m(self, recover=Recovery.RAISE):\n        return 1\n", _rk(A__m=1), id="e-method"),
    pytest.param(_IMP + "def f(recover=Recovery.RAISE, /):\n    return 1\n", _rk(f=1), id="e-posonly"),
    pytest.param(_IMP + "def f(a, recover=Recovery.RAISE, b=3):\n    return 1\n", _rk(f=1), id="e-later-default"),
    pytest.param(_IMP + "def f(a=Recovery.RAISE, recover=None):\n    return 1\n", {}, id="e-pairing-not-off-by-one"),
    pytest.param(_IMP + "def f(*, recover, b=Recovery.RAISE):\n    return 1\n", {}, id="e-kwonly-without-default"),
    pytest.param(_IMP + "def f(p, recover=Recovery.HEAL):\n    return p\n", {}, id="e-heal-default"),
    pytest.param(_IMP + "def f(p, mode=Recovery.RAISE):\n    return p\n", {}, id="e-other-parameter"),
    pytest.param(_IMP + "g = lambda p, recover=Recovery.RAISE: p\n", {_RK + "<module>.<lambda>": 1}, id="e-lambda-module"),
    pytest.param(_IMP + "def f():\n    return lambda recover=Recovery.RAISE: 1\n", {_RK + "f.<lambda>": 1}, id="e-lambda-in-function"),
    pytest.param(_IMP + "class A:\n    recover = Recovery.RAISE\n", {}, id="e-class-attribute-edge"),
    pytest.param(_IMP + "def f(p):\n    policy = Recovery.RAISE\n    return read_json(p, recover=policy)\n", {}, id="e-assignment-edge"),
    # (f) aliases
    pytest.param("from brain.health.json_io import Recovery as R\ndef f(p):\n    return read(p, recover=R.RAISE)\n", _rk(f=1), id="f-alias"),
    pytest.param("from brain.health import json_io\ndef f(p):\n    return read(p, recover=json_io.Recovery.RAISE)\n", _rk(f=1), id="f-module-attribute"),
    pytest.param("import brain.health.json_io as jio\ndef f(p):\n    return read(p, recover=jio.Recovery.RESTORE)\n", _rk(f=1), id="f-module-alias"),
    pytest.param("def f(p):\n    return read(p, recover=Other.RAISE)\n", {}, id="f-no-recovery-import"),
    pytest.param("def f(p):\n    return read(p, recover=Recovery.RAISE)\n", {}, id="f-name-never-imported"),
    pytest.param("def f(p):\n    return read(p, recover=Recovery.RAISE)\nfrom x import Recovery\n", _rk(f=1), id="f-import-below-use"),
    pytest.param("def g():\n    from x import Recovery\ndef f(p):\n    return read(p, recover=Recovery.RAISE)\n", _rk(f=1), id="f-import-in-another-function-edge"),
    pytest.param(_IMP + "def f(p):\n    return read(p, recover=Recovery['RAISE'])\n", {}, id="f-subscript-edge"),
    pytest.param(_IMP + "def f(p):\n    return read(p, Recovery.RAISE)\n", {}, id="f-positional-edge"),
    pytest.param("from x import *\ndef f(p):\n    return read(p, recover=Recovery.RAISE)\n", {}, id="f-star-import-edge"),
    pytest.param(_IMP + "def f(p, strict=True):\n    return read_jsonl(p, strict=strict)\n", {}, id="f-wrapper-strict-default-edge"),
    pytest.param(_IMP + "import functools\ndef f(p):\n    return functools.partial(iter_jsonl, recover=Recovery.RAISE)\n", _rk(f=1), id="f-partial-counted"),
    pytest.param(_IMP + "def f(p, x):\n    return read(p, recover=Recovery.RAISE if x else Recovery.HEAL)\n", _rk(f=1), id="f-conditional-first"),
    pytest.param(_IMP + "def f(p, x):\n    return read(p, recover=Recovery.HEAL if x else Recovery.RESTORE)\n", _rk(f=1), id="f-conditional-second"),
    pytest.param(_IMP + "def f(p, x):\n    return read(p, recover=Recovery.HEAL if x else Recovery.CONTENT)\n", {}, id="f-conditional-none"),
    # (h) keys
    pytest.param(_IMP + "def f(p):\n    a = read(p, recover=Recovery.RAISE)\n    return read(p, recover=Recovery.RESTORE)\n", _rk(f=2), id="h-two-in-one-function"),
    pytest.param(_IMP + "def f(p):\n    return read(p, recover=Recovery.RAISE)\ndef g(p):\n    return read(p, recover=Recovery.RAISE)\n", _rk(f=1, g=1), id="h-two-functions"),
    pytest.param(_IMP + "class A:\n    def f(self, p):\n        return read(p, recover=Recovery.RAISE)\ndef f(p):\n    return read(p, recover=Recovery.RAISE)\n", _rk(A__f=1, f=1), id="h-method-and-function"),
    pytest.param(_IMP + "def f(p):\n    def g():\n        return read(p, recover=Recovery.RAISE)\n    return g\n", _rk(f__g=1), id="h-nested-function"),
    pytest.param(_IMP + "def f(p):\n    return 1\ndef f(p):\n    return read(p, recover=Recovery.RAISE)\ndef f(p):\n    return read(p, recover=Recovery.RAISE)\n", _rk(f=2), id="h-same-named-defs-share-a-key"),
    pytest.param(_IMP + "x = read(1, recover=Recovery.RAISE)\n", {_RK + "<module>": 1}, id="h-module-level"),
    # (i) positions the walk must reach
    pytest.param(_IMP + "def f(p):\n    try:\n        pass\n    except OSError:\n        return read(p, recover=Recovery.RAISE)\n", _rk(f=1), id="i-in-except"),
    pytest.param(_IMP + "def f(p):\n    try:\n        return read(p, recover=Recovery.RAISE)\n    finally:\n        pass\n", _rk(f=1), id="i-in-try"),
    pytest.param(_IMP + "def f(ps):\n    return [read(p, recover=Recovery.RAISE) for p in ps]\n", _rk(f=1), id="i-comprehension"),
    pytest.param(_IMP + "def f(p):\n    return (lambda: read(p, recover=Recovery.RAISE))()\n", _rk(f=1), id="i-lambda-body-takes-enclosing-key"),
    pytest.param(_IMP + "@deco(recover=Recovery.RAISE)\ndef f(p):\n    return 1\n", _rk(f=1), id="i-decorator-argument"),
    # (j) markers
    pytest.param(_IMP + "def f(p):\n    return read(p, recover=Recovery.RAISE)  # json-io: ok -- 3.12\n", {}, id="j-marker-same-line"),
    pytest.param(_IMP + "def f(p):\n    return read(  # json-io: ok -- 3.12\n        p, recover=Recovery.RAISE,\n    )\n", {}, id="j-marker-first-line"),
    pytest.param(_IMP + "def f(p):\n    return read(\n        p, recover=Recovery.RAISE,\n    )  # json-io: ok -- 3.12\n", {}, id="j-marker-last-line"),
    pytest.param(_IMP + "def f(p):\n    return read(\n        p,  # json-io: ok -- 3.12\n        recover=Recovery.RAISE,\n    )\n", _rk(f=1), id="j-marker-middle-line-does-not-exempt"),
    pytest.param(_IMP + "def f(p):\n    return read(p, recover=Recovery.RAISE)  # json-io: ok\n", _rk(f=1), id="j-marker-without-reason"),
    pytest.param(_IMP + "def f(p, recover=Recovery.RAISE):  # json-io: ok -- 3.12\n    return p\n", {}, id="j-marker-on-signature"),
    pytest.param(_IMP + "def f(p, recover=Recovery.RAISE):\n    return p  # json-io: ok -- 3.12\n", _rk(f=1), id="j-marker-on-body-line-does-not-exempt"),
    pytest.param(_IMP + "def f(\n    p,\n    recover=Recovery.RAISE,  # json-io: ok -- 3.12\n):\n    return p\n", {}, id="j-marker-on-multi-line-signature"),
    pytest.param(_IMP + "def f(\n    p,  # json-io: ok -- 3.12\n    recover=Recovery.RAISE,\n):\n    return p\n", _rk(f=1), id="j-marker-on-another-parameter-does-not-exempt"),
    pytest.param(_IMP + "def f(p):\n    return read(p, recover=a.b.RAISE)\n", {}, id="f-unrelated-attribute-base"),
    pytest.param(_IMP + "def f(p):\n    return strict(p)  # json-io: ok\n", {}, id="j-marker-on-a-non-match-is-ignored"),
    # (k) existing categories still count beside a recover site
    pytest.param(_IMP + "import json\ndef f(p):\n    a = json.loads(p.read_text())\n    return read(p, recover=Recovery.RAISE)\n", {"read": 1, _RK + "f": 1}, id="k-existing-categories-still-count"),
]


@pytest.mark.no_base_failure(reason=_NO_BASE_RECOVER)
@pytest.mark.large_grid(
    reason="one literal case per rule, shape, key rule or named edge of the recover category (B1); each pins one scanner rule against one mutation",
    ids=71,
)
@pytest.mark.parametrize("source,expected", _RECOVER_CASES)
def test_cs2_k_recover_sites_are_counted_per_call_and_default(source: str, expected: dict[str, int]) -> None:
    assert _kinds(source) == expected


@pytest.mark.no_base_failure(reason=_NO_BASE_RECOVER)
def test_cs2_k_a_marker_without_a_reason_is_recorded_once_and_only_on_a_match() -> None:
    src = _IMP + "def f(p):\n    read(p, recover=Recovery.RAISE)  # json-io: ok\n    other(p)  # json-io: ok\n"
    scanner = _FileScan(src.splitlines(), True)
    scanner.visit(ast.parse(src))
    assert scanner.bad_markers == [3] and scanner.counts[_RK + "f"] == 1


@pytest.mark.no_base_failure(reason=_NO_BASE_RECOVER)
def test_cs2_k_recover_sites_follow_the_ceiling_rules(tmp_path: Path) -> None:
    two = (
        _IMP
        + "def f(p):\n    read(p, recover=Recovery.RAISE)\n    return read(p, recover=Recovery.RESTORE)\n"
        + "def g(p):\n    return read(p, recover=Recovery.RAISE)\n"
    )
    held = "brain/x.py::recover:f::2   # held: #838 level 2\n"
    errors, _ = _compare(tmp_path, {"brain/x.py": two}, held)
    assert errors and "recover:g" in errors[0] and "not in the allowlist" in errors[0]  # an unlisted function of a listed file
    assert "CONTENT" in errors[0] and "json-io: ok" in errors[0] and "use brain.health.json_io" not in errors[0]
    errors, _ = _compare(tmp_path, {"brain/x.py": two}, held + "brain/x.py::recover:g::1   # held: #838 level 2\n")
    assert errors == []
    errors, _ = _compare(tmp_path, {"brain/x.py": two}, "brain/x.py::recover:f::1   # held: #838 level 2\nbrain/x.py::recover:g::1   # held: #838 level 2\n")
    assert len(errors) == 1 and "2" in errors[0] and "recover:f" in errors[0]  # a second match in a listed function: over its ceiling
    errors, _ = _compare(tmp_path, {"brain/x.py": two}, "")
    assert errors and all("not in the allowlist" in e for e in errors)  # a file with no entry
    errors, _ = _compare(
        tmp_path, {"brain/x.py": two}, "brain/x.py::recover:f::3   # held: #838 level 2\nbrain/x.py::recover:g::1   # held: #838 level 2\n"
    )
    assert len(errors) == 1 and "lower the ceiling to 2" in errors[0]


@pytest.mark.no_base_failure(reason=_NO_BASE_RECOVER)
def test_cs2_k_the_jsonl_reader_names_are_pinned_inside_the_shared_readers_and_defined_in_brain() -> None:
    assert JSONL_READERS == {
        "iter_jsonl", "read_jsonl", "iter_jsonl_raw", "read_jsonl_tail", "read_jsonl_from", "iter_jsonl_reversed", "parse_jsonl",
    }  # fmt: skip
    assert JSONL_READERS <= SHARED_READERS
    for name in sorted(JSONL_READERS):
        assert _defined_in_brain(name), f"{name} is not defined in brain/: a rename blinded the recover category"


@pytest.mark.no_base_failure(reason=_NO_BASE_RECOVER)
def test_cs2_k_stripping_the_markers_from_the_real_tree_raises_each_files_count_by_its_marked_calls() -> None:
    """The in-site marker is what keeps a site off the allowlist: without it, each file's match count rises by its marked calls."""
    from tests.source_tree import brain_sources

    checked = 0
    for rel, source in brain_sources().items():
        if rel in SKIP_FILES or "# json-io: ok --" not in source:
            continue
        stripped = "\n".join(MARKER.sub("", line) if MARKER.search(line) else line for line in source.splitlines())
        before = sum(v for k, v in scan_source(source, rel).items() if k.startswith(RECOVER_PREFIX))
        after = sum(v for k, v in scan_source(stripped, rel).items() if k.startswith(RECOVER_PREFIX))
        # an independent count: marker lines whose own text holds a raising `recover=` value or `strict=True`
        marked = sum(
            1
            for line in source.splitlines()
            if MARKER.search(line) and re.search(r"recover=[\w.]*Recovery\.(RAISE|RESTORE)\b|strict=True\b", line)
        )
        assert after - before == marked, f"{rel}: {after - before} more matches without markers, {marked} marked recover lines"
        if marked:
            checked += 1
    assert checked >= 1


if __name__ == "__main__":  # pragma: no cover
    if "--print" in sys.argv:
        print(
            format_observed(
                scan(Path(sys.argv[sys.argv.index("--root") + 1]) if "--root" in sys.argv else REPO)
            )
        )
