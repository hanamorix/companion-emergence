"""Reading and merging a damaged file entry by entry (#838 spec 3.13 to 3.15), for `json_io`'s one heal.

A text file of blocks that is only added to is repaired block by block instead (:class:`Blocks`, 3.10).

An **entry** is one item of a list or one named member of an object. A file kind declares its entries as data (the classes below,
kept beside the file's loader); a file that declares nothing is repaired whole. Everything here is pure: bytes in, a result out. The
locks, the reads and writes, the kept copy and the report row are `json_io`'s.

The reader of a file that does not parse is the port of the design's reading probe (`S123-probe/reader.py`), the merge of its fill
probe (`fill.py`). Accepted edges of the reading (spec 3.14, P4; a backup brings back what 1, 3, 4, 5 and 6 cost, as far as it has
it): (1) a number directly followed by a damaged byte counts as damaged, since that byte may have been its last digit; (2) a changed
letter or digit that still decodes and passes the check is not found, one byte turned into exactly a quote or a closing brace can
shorten an entry the same way, and in a file that still parses a changed letter in an entry's own name reads as another name; (3)
where bytes are missing two halves can join into one text or name, and an entry beside the gap can be lost; (4) a stretch of damage
over or beside list names can cost good entries whose list cannot be told; (5) the last text of a list is lost when exactly the byte
after it became a quote, and a byte directly before an entry's opening quote that became a backslash costs that entry; (6) an unknown
name standing after the damage with no known entry behind it is lost, since it could be an inner part of the damaged entry; (7) a
stray brace can move an unknown name to another level. Also accepted (16, S123 note 9): an older version of the app that meets a
newer version's value in a field it knows treats it as wrong; the kept copy has it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Any, NamedTuple

from brain.utils.atomic_write import BadContentError, parse_json_bytes

Path_ = tuple[str, ...]

# What a loader's own per-entry check raises on a wrong entry (16, S123 note 2), and AttributeError: `parse_iso_utc` of a number.
_REJECTS = (KeyError, ValueError, TypeError, OverflowError, AttributeError)
_WS = " \t\r\n"


# --------------------------------------------------------------------------------------------------
# Declarations
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Value:
    """A single value that is one entry. ``check`` raises to reject. ``default`` makes the value written when a part every version
    wrote is in no copy. ``name`` gives the entry's name (None: the part's own). Parts of one ``kind`` share names. ``spill`` names
    the list that takes a put-back value whose place is taken. ``keys`` makes several sibling keys one entry, whose value is the
    object of them. ``always``: every version of the app wrote it (else its absence is damage only when the newest backup has it);
    ``sometimes``: written only at times, filled from a backup in a repair and never itself damage. ``written`` lists the JSON types
    the app writes here: where ``check`` converts more than that (a flag takes anything), an unknown name is read as this part
    (3.14, "content fits") only when it holds one of them. For a group of ``keys``: ``may_lack`` names the keys a healthy file
    need not hold, and ``salvage`` builds the value, when no copy holds the group whole, from the keys that read: it is given
    one dict per copy that has any, the copy being repaired first, then the older backups (#838 10.2).

    ``standard`` marks a setting of the user's: absent from a live file that parses, while the newest backup holds it, it takes
    this value and nothing is put back (#838 B109). What that gives up: a line dropped by damage or by an older version of the
    app looks the same as one removed by hand, so the newer value is not put back and the old one stays in the backup only until
    later saves push it out; the window names the setting. A damaged name that could fit two settings ends the same way. A line
    renamed to switch it off can still be taken for a misnamed one, and a hand edit that stops the file parsing still brings the
    line back from the backup."""

    check: Callable[[Any], object]
    written: tuple[type, ...] = ()
    default: Callable[[], Any] | None = None
    name: Callable[[Any], object] | None = None
    kind: str | None = None
    spill: str | None = None
    keys: tuple[str, ...] = ()
    always: bool = True
    sometimes: bool = False
    may_lack: tuple[str, ...] = ()
    salvage: Callable[[list[dict]], Any] | None = None
    standard: Callable[[], Any] | None = None


@dataclass(frozen=True)
class Items:
    """A list whose items are entries: ``check`` raises to reject one, ``name`` gives its name, ``item`` is its JSON type."""

    check: Callable[[Any], object]
    name: Callable[[Any], object]
    item: type = dict
    kind: str | None = None
    always: bool = True
    sometimes: bool = False


@dataclass(frozen=True)
class Members:
    """An object whose members are entries, each named by its member name; ``keyok`` says which names are this object's entries."""

    check: Callable[[Any], object]
    keyok: Callable[[str], bool] = lambda key: True
    kind: str | None = None
    always: bool = True
    sometimes: bool = False


@dataclass(frozen=True)
class Parts:
    """An object with named parts: the top level of a file, or an object inside it. Part names are unique across the file.
    ``unset`` names a part of the top level written as null by a repair (the arcs' "last pass": null forces the replay of the
    log until a pass has saved again, also after a crash between the repair and that save; the heartbeat's faded-up-to time:
    null reads as now, so a backup's older time is not used again)."""

    parts: Mapping[str, Value | Items | Members | Parts]
    always: bool = True
    sometimes: bool = False
    unset: str | None = None


Shape = Parts | Items | Members


class Entry(NamedTuple):
    path: Path_  # the part that holds it (for an unknown name: its own place)
    name: str
    value: Any


def _part(shape: Any, path: Path_) -> Any:
    for name in path:
        shape = shape.parts[name]
    return shape


def _known(shape: Any, path: Path_ = ()) -> dict[str, tuple[Path_, Any]]:
    """Part name -> (the path of the object that holds it, the part), in declared order, nested parts after their object."""
    out: dict[str, tuple[Path_, Any]] = {}
    if isinstance(shape, Parts):
        for name, part in shape.parts.items():
            out[name] = (path, part)
            out.update(_known(part, (*path, name)))
    return out


def _accept(shape: Any, value: Any) -> bool:
    """Whether ``value`` passes the check of one entry of ``shape`` (an item of the wrong JSON type never reaches the check)."""
    if isinstance(shape, Items) and not isinstance(value, shape.item):
        return False
    try:
        shape.check(value)
    except _REJECTS:
        return False
    return True


def _name_of(shape: Any, value: Any, own: str = "") -> str | None:
    """The name of an entry of ``shape``, or ``own`` when the part gives none; None when the name does not read."""
    if shape.name is None:
        return own
    try:
        return str(shape.name(value))
    except _REJECTS:
        return own or None


# --------------------------------------------------------------------------------------------------
# A file that parses
# --------------------------------------------------------------------------------------------------


class _Twice(dict):
    """An object that had a key twice; ``names`` are those keys."""

    def __init__(self, items: list[tuple[str, Any]]) -> None:
        super().__init__(items)
        seen: set[str] = set()
        self.names = {k for k, _ in items if k in seen or seen.add(k)}


def _twice_inside(value: Any) -> bool:
    stack = [value]
    while stack:  # no recursion: the decoder accepts deeper nesting than a recursive walk
        item = stack.pop()
        if isinstance(item, _Twice):
            return True
        if isinstance(item, dict):
            stack += item.values()
        elif isinstance(item, list):
            stack += item
    return False


def writable(value: Any) -> bool:
    """The strict writer can write it (no NaN or Infinity) and no key stands twice in it."""
    try:
        json.dumps(value, allow_nan=False)  # asks whether the strict writer can write it; nothing is written
    except (ValueError, TypeError, RecursionError):
        return False
    return not _twice_inside(value)


@dataclass
class _Read:
    """What one copy of a file holds."""

    good: list[Entry] = field(default_factory=list)
    named: list[tuple[Path_, str]] = field(default_factory=list)  # wrong entries whose name reads
    nameless: list[Path_] = field(default_factory=list)  # lists holding a wrong entry with no name
    filled: list[Path_] = field(default_factory=list)  # parts missing, misnamed or of the wrong type
    absent: list[Path_] = field(default_factory=list)  # those of ``filled`` not in the file that have a ``standard`` value
    carried: list[Entry] = field(default_factory=list)  # unknown names, never judged
    after: set[Path_] = field(default_factory=set)  # unknown names standing after damage
    lost: list[Path_] = field(default_factory=list)  # not parsing: parts that were not found
    adopted: bool = False
    unwritable: bool = False  # parsing: a key stands twice, or a number that is not finite, anywhere in the file
    stretch: bool = False  # not parsing: a damaged stretch was met
    parsed: bool = True
    order: list[str] = field(default_factory=list)  # parsing: the file's own member names
    partial: dict[Path_, dict] = field(default_factory=dict)  # a wrong group with a ``salvage``: the keys of it that read

    @property
    def damaged(self) -> bool:
        return not self.parsed or bool(self.named or self.nameless or self.filled or self.adopted or self.unwritable)

    @property
    def reads(self) -> bool:
        """Whether any entry of the copy can be read (a parsing file of the right type always can)."""
        return self.parsed or bool(self.good) or bool(self.partial)


def _walk(value: Any, shape: Any, path: Path_, out: _Read, theirs: set[Path_], had: set[Path_], strict: bool) -> None:
    def ok(part: Any, item: Any) -> bool:
        return _accept(part, item) and (not strict or writable(item))

    if isinstance(shape, Items):
        for item in value:
            name = _name_of(shape, item) if isinstance(item, shape.item) else None
            if ok(shape, item):
                out.good.append(Entry(path, "" if name is None else name, item))
            elif name is None:
                out.nameless.append(path)
            else:
                out.named.append((path, name))
        return
    twice: set[str] = getattr(value, "names", set())
    if isinstance(shape, Members):
        for key, item in value.items():
            if not shape.keyok(key):
                out.carried.append(Entry((*path, key), key, item))
            elif key not in twice and ok(shape, item):
                out.good.append(Entry(path, key, item))
            else:
                out.named.append((path, key))
        return
    # a part named twice lost one of its two contents in the parse: its entries are filled from the backups as for a missing one
    out.filled += [
        (*path, n)
        for n, p in shape.parts.items()
        if n in twice or (isinstance(p, Value) and any(k in twice for k in p.keys))
    ]
    grouped = {k for p in shape.parts.values() if isinstance(p, Value) for k in p.keys}
    unknown = {k: v for k, v in value.items() if k not in shape.parts and k not in grouped}
    document = dict(value)
    for name, part in shape.parts.items():
        if isinstance(part, Value) and part.keys:
            group = {k: value[k] for k in part.keys if k in value}
            if group:
                document[name] = group
    missing = []
    for name, part in shape.parts.items():
        if name not in document:
            if not part.sometimes and (part.always or (*path, name) in had):
                missing.append(name)
        elif not isinstance(part, Value) and not isinstance(document[name], list if isinstance(part, Items) else dict):
            missing.append(name)

    def fits(part: Any, item: Any) -> bool:
        if isinstance(part, Items):
            return isinstance(item, list) and bool(item) and all(ok(part, x) for x in item)
        if isinstance(part, Members):
            return isinstance(item, dict) and any(part.keyok(k) and ok(part, x) for k, x in item.items())
        if isinstance(part, Parts):
            return isinstance(item, dict) and all(
                n in item and isinstance(item[n], list if isinstance(p, Items) else dict)
                for n, p in part.parts.items()
                if not isinstance(p, Value)
            )
        if part.written and type(item) not in part.written:
            return False
        return ok(part, item)

    # an unknown name whose content fits the one missing part is that part misnamed, unless the newest backup holds the name too
    found: dict[str, list[str]] = {}
    for key, item in unknown.items():
        fit = [n for n in missing if fits(shape.parts[n], item)]
        if len(fit) == 1 and (*path, key) not in theirs:
            found.setdefault(fit[0], []).append(key)
    for name, keys in found.items():
        if len(keys) == 1:
            document[name] = unknown.pop(keys[0])
            missing.remove(name)
            out.adopted = True
    out.filled += [(*path, name) for name in missing]
    out.absent += [(*path, n) for n in missing if isinstance(shape.parts[n], Value) and shape.parts[n].standard]
    for name, part in shape.parts.items():
        if name in missing or name not in document:
            continue
        item = document[name]
        if not isinstance(part, Value):
            _walk(item, part, (*path, name), out, theirs, had, strict)
        elif ok(part, item):
            out.good.append(Entry((*path, name), _name_of(part, item, name), item))
        else:
            out.named.append(((*path, name), _name_of(part, item, name)))
            if isinstance(part, Value) and part.salvage and item:
                out.partial[(*path, name)] = item
    out.carried += [Entry((*path, k), k, v) for k, v in unknown.items()]


def _parse(raw: bytes, shape: Shape) -> tuple[Any, bool]:
    """(the document of a file that parses into the declared top-level type, else None; whether each entry has to be asked
    whether the strict writer can write it, which a key given twice or a number that is not finite makes so)."""
    unwritable: list[bool] = []

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        out = dict(items)
        if len(out) == len(items):
            return out
        unwritable.append(True)
        return _Twice(items)

    def number(text: str) -> float:
        value = float(text)
        if value - value != 0.0:  # an exponent past a float's range reads as infinity
            unwritable.append(True)
        return value

    def constant(text: str) -> float:
        unwritable.append(True)
        return float(text)

    try:
        document = parse_json_bytes(raw, object_pairs_hook=pairs, parse_float=number, parse_constant=constant)
    except (BadContentError, RecursionError):
        return None, False
    if not isinstance(document, list if isinstance(shape, Items) else dict):
        return None, False
    return document, bool(unwritable)


def _read_parsed(document: Any, shape: Shape, theirs: set[Path_], had: set[Path_], strict: bool) -> _Read:
    out = _Read(order=list(document) if isinstance(document, dict) else [], unwritable=strict)
    _walk(document, shape, (), out, theirs, had, strict)
    return out


def check(raw: bytes, shape: Shape, newest_backup: Callable[[], bytes | None]) -> Any:
    """The document of a file with no damaged place, else :class:`BadContentError` (encoding, empty, malformed; "schema" for a file
    that parses). The newest backup is read only when a part some version did not write is absent (N9)."""
    document, strict = _parse(raw, shape)
    if document is None:
        value = parse_json_bytes(raw)  # raises what says why it does not parse
        raise BadContentError("schema", TypeError(f"the file's top level is a {type(value).__name__}"))
    had: set[Path_] = set()
    optional = [n for n, (_, p) in _known(shape).items() if not p.always and not p.sometimes]
    if optional and any(n not in document for n in optional):
        older = newest_backup()
        if older is not None:
            had = {e.path for e in _read(older, shape, set(), set()).good}
    read = _read_parsed(document, shape, set(), had, strict)
    if read.damaged:
        raise BadContentError("schema", ValueError(_why(read)))
    return document


def _why(read: _Read) -> str:
    wrong = [_label(path, name) for path, name in read.named] + [f"an item of {'/'.join(p)}" for p in read.nameless]
    missing = ["/".join(p) for p in read.filled]
    return "; ".join(
        text
        for text in (
            f"wrong entries: {', '.join(wrong[:5])}" if wrong else "",
            f"missing or wrong parts: {', '.join(missing)}" if missing else "",
            "a part stands under another name" if read.adopted else "",
            "a key is there twice, or a value cannot be written" if not (wrong or missing or read.adopted) else "",
        )
        if text
    )


# --------------------------------------------------------------------------------------------------
# A file that does not parse
# --------------------------------------------------------------------------------------------------


def _no_twice(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("a key twice")
    return out


_DECODE = json.JSONDecoder(object_pairs_hook=_no_twice)
_PLAIN = json.JSONDecoder()


def _skip(text: str, i: int) -> int:
    while i < len(text) and text[i] in _WS:
        i += 1
    return i


def _open_brackets(t: str, i: int, end: int) -> list[int]:
    """Where the objects and lists stand that are open at ``end``, reading from ``i``; the text between is valid JSON so far."""
    open_: list[int] = []
    quoted = False
    k = i
    while k < end:
        c = t[k]
        if quoted:
            if c == "\\":
                k += 1
            elif c == '"':
                quoted = False
        elif c == '"':
            quoted = True
        elif c in "[{":
            open_.append(k)
        elif c in "]}" and open_:
            open_.pop()
        k += 1
    return open_


def _value(t: str, i: int, *, name: bool = False, doomed: set[int] | None = None) -> tuple[Any, int] | None:
    """The value that stands whole and clean from ``i`` and that the strict writer can write, with its end; a text or a number also
    needs what follows to show that it had ended (16, S123 note 12). None otherwise.

    ``doomed`` bounds the failed decodes of a long damaged stretch (16, S123 note 5): a decode that fails at a byte also fails
    from every bracket before that byte that is still open there, so none of those is started again."""
    if doomed is not None and i in doomed:
        return None
    try:
        v, j = _DECODE.raw_decode(t, i)
    except json.JSONDecodeError as exc:
        if doomed is not None:
            doomed.update(_open_brackets(t, i, exc.pos))
        return None
    except (ValueError, RecursionError):
        return None
    s = t[i:j]
    if "\x00" in s:
        return None
    try:
        s.encode("utf-8")  # a byte that was not UTF-8 decodes to a lone surrogate
        json.dumps(v, allow_nan=False)  # the same question, of a value read from damaged text
    except (UnicodeEncodeError, ValueError):
        return None
    k = _skip(t, j)
    c = t[k] if k < len(t) else ""
    if isinstance(v, str):
        if name:
            return (v, j) if c == ":" else None
        if not _text_ends(t, j, k, c):
            return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        d = t[j] if j < len(t) else "x"  # a cut end may have cut the number
        if d not in _WS + ",]}":
            return None  # the next byte may have been its last digit
        n = j + 1 if d == "," else k
        if n < len(t) and t[n] in "0123456789.eE+-":
            return None
    return v, j


def _text_ends(t: str, j: int, k: int, c: str) -> bool:
    """False when the text ending before ``j`` may have run on past a lost quote."""
    if c == "" or c in ",]}" or c == "\x00" or "\ud800" <= c <= "\udfff":
        return True
    if c == ":":
        return False  # it is a name, or two texts run together
    if "\n" in t[j:k]:
        return True  # a text cannot hold a line break, so its quote was real
    if t[j] == '"':  # the comma after it became a quote: the next entry follows at once
        n = _skip(t, j + 1)
        if n < len(t) and t[n] in '"{':
            return True
    q = t.find('"', j)
    if q < 0:
        return True
    try:
        _, e = _PLAIN.raw_decode(t, q)
    except (ValueError, RecursionError):
        return False
    e = _skip(t, e)
    return e < len(t) and t[e] in ":,]}"


def _member(t: str, i: int) -> tuple[str, int] | None:
    """(name, where its value starts) of a member starting at ``i``."""
    r = _value(t, i, name=True) if i < len(t) and t[i] == '"' else None
    if r is None:
        return None
    return r[0], _skip(t, _skip(t, r[1]) + 1)


def _read_broken(raw: bytes, shape: Shape, theirs: set[str]) -> _Read:
    """The entries of a file that does not parse (spec 3.14). ``theirs``: the unknown names the newest backup holds too, which are
    never read as a misnamed part (N9)."""
    t = raw.decode("utf-8", "surrogateescape")
    if t[:1] == "\ufeff":
        t = t[1:]
    out = _Read(parsed=False)
    known = _known(shape)
    order = list(known)
    seen: set[str] = set()
    good: list[list[Any]] = []  # [path or None (its list name did not read), name, value]
    late: list[Entry] = []  # unknown names met after damage: carried once a known entry follows at their level
    prov: list[int] = []  # texts after damage, not yet shown to be their list's
    dropped: set[int] = set()
    loose: list[tuple[int, Path_, int]] = []
    stack: list[tuple[Path_, Any]] = [((), shape)]
    i = _skip(t, 0)
    sure = False
    junk = dmg_in = 0
    decode = partial(_value, t, doomed=set())
    if i < len(t) and t[i] in "[{":
        i += 1
        sure = True

    def goto(p: Path_) -> None:
        stack[:] = [(p[:k], _part(shape, p[:k])) for k in range(len(p) + 1)]

    def settle() -> None:
        nonlocal junk, sure
        if junk > 1:
            out.stretch = True
        out.carried.extend(late)
        out.after.update(e.path for e in late)
        late.clear()
        junk = 0
        sure = True

    def after(e: int) -> int:
        nonlocal sure
        k = _skip(t, e)
        if k < len(t) and t[k] not in ",]}":
            sure = False
        return e

    def swallowed(v: Any, c: Any) -> bool:
        """A member that holds, at any depth, another entry of the same object: a lost brace made it swallow the later ones."""
        stack = [v]
        while stack:  # no recursion: see `_twice_inside`
            inner = stack.pop()
            if not isinstance(inner, dict):
                continue
            if any(k in known for k in inner):
                return True
            if isinstance(c, Members) and any(c.keyok(k) and _accept(c, x) for k, x in inner.items()):
                return True
            stack += inner.values()
        return False

    def fits_one(c: Any, v: Any) -> bool:
        return (isinstance(c, Items) and _accept(c, v)) or (isinstance(v, dict) and isinstance(c, Value) and _accept(c, v))

    def open_part(name: str) -> None:
        nonlocal dmg_in
        p, c = known[name]
        settle()
        seen.add(name)
        goto(p)
        stack.append(((*p, name), c))
        dmg_in = 0

    while i < len(t):
        ch = t[i]
        if ch in _WS or ch == ",":
            i += 1
            continue
        path, cur = stack[-1] if stack else ((), None)
        if ch in "]}":
            if prov:  # texts after damage count only when their list ends where it should
                k = _skip(t, i + 1)
                m = _member(t, _skip(t, k + 1)) if k < len(t) and t[k] == "," else None
                if not (ch == "]" and ((m and m[0] in known) or t[k:].strip() == "}")):
                    dropped.update(prov)
                    out.stretch = True
                    sure = False
                prov.clear()
            b = i - 1
            while b >= 0 and t[b] in _WS:
                b -= 1
            k = _skip(t, i + 1)
            nx = t[k] if k < len(t) else ""
            if not sure:
                late.clear()
            fits = (
                ch == ("]" if isinstance(cur, Items) else "}")
                and b >= 0
                and t[b] not in ",:"
                and (nx == "" or nx in ",]}")
                and not (len(stack) == 1 and nx != "")
            )
            if sure and stack and fits:
                stack.pop()
                dmg_in = 0
            elif sure:
                sure = False
                junk += 1
            i += 1
            continue
        if ch == '"' and i and t[i - 1] == "\\":  # an escaped quote starts no text
            junk += 1
            sure = False
            i += 1
            continue
        if ch == '"' and (m := _member(t, i)):
            key, vi = m
            if key in known and key not in seen:
                if junk:
                    dropped.update(prov)
                prov.clear()
                p, c = known[key]
                if not isinstance(c, Value):
                    open_part(key)
                    i = vi
                    if i < len(t) and t[i] == ("[" if isinstance(c, Items) else "{"):
                        i += 1
                    else:
                        sure = False
                    continue
                seen.add(key)
                settle()
                goto(p)
                dmg_in = 0
                r = decode(vi)
                if r and not swallowed(r[0], None):
                    if _accept(c, r[0]):
                        good.append([(*p, key), _name_of(c, r[0], key), r[0]])
                    else:
                        out.named.append(((*p, key), _name_of(c, r[0], key)))
                    i = after(r[1])
                    continue
                out.named.append(((*p, key), key))
                out.stretch = True
                sure = False
                i = vi
                continue
            r = decode(vi)
            if key not in theirs and r and not isinstance(cur, (Members, Items)) and isinstance(r[0], (list, dict)) and r[0]:
                alike = [
                    n
                    for n, (_, c) in known.items()
                    if n not in seen
                    and (
                        (isinstance(c, Items) and isinstance(r[0], list) and all(_accept(c, x) for x in r[0]))
                        or (
                            isinstance(c, Members)
                            and isinstance(r[0], dict)
                            and any(c.keyok(k) and _accept(c, x) for k, x in r[0].items())
                        )
                    )
                ]
                if len(alike) == 1:  # a list or object under a misread name
                    open_part(alike[0])
                    i = vi + 1
                    continue
            if not isinstance(cur, Members) and r:  # a member under an object name that did not read
                holders = [
                    n for n, (_, c) in known.items() if isinstance(c, Members) and c.keyok(key) and _accept(c, r[0])
                ]
                if len(holders) == 1:
                    open_part(holders[0])
                    path, cur = stack[-1]
            if isinstance(cur, Members) and cur.keyok(key):
                if r and not swallowed(r[0], cur):
                    settle()
                    if _accept(cur, r[0]):
                        good.append([path, key, r[0]])
                    else:
                        out.named.append((path, key))
                    i = after(r[1])
                    continue
                out.named.append((path, key))
                out.stretch = True
                sure = False
                i = vi
                continue
            if r and not swallowed(r[0], cur) and not isinstance(cur, Items):
                if sure:
                    out.carried.append(Entry((*path, key), key, r[0]))
                else:
                    late.append(Entry((*path, key), key, r[0]))
                    junk += 2
                i = after(r[1])
                continue
            junk += 2
            sure = False
            i = r[1] if r and not isinstance(r[0], (list, dict)) else vi  # a field's own value is no entry
            continue
        if ch in '{"':
            r = decode(i)
            if r and not (isinstance(r[0], str) and r[0] in known):
                v = r[0]
                other = (
                    not sure
                    and isinstance(cur, Items)
                    and not _accept(cur, v)
                    and any(isinstance(c, Items) and _accept(c, v) for _, c in known.values())
                )
                if isinstance(cur, Items) and not other:
                    if isinstance(v, str):  # in a list of texts no name can follow
                        q = t.find('"', r[1])
                        k = _skip(t, r[1])
                        if k < len(t) and t[k] == "," and q == _skip(t, k + 1):
                            m = _member(t, q)
                            if m and m[0] not in known:
                                junk += 1
                                sure = False
                                i += 1
                                continue
                    if _accept(cur, v):
                        if junk and prov:
                            dropped.update(prov)
                            prov.clear()
                        if junk > 0 or (not dmg_in and not sure):
                            dmg_in += 1
                        settle()
                        name = _name_of(cur, v)
                        good.append([path, "" if name is None else name, v])
                        if dmg_in and isinstance(v, str):
                            prov.append(len(good) - 1)
                        if dmg_in:
                            loose.append((len(good) - 1, path, dmg_in))
                        i = after(r[1])
                        continue
                    if isinstance(v, dict) and sure:
                        name = _name_of(cur, v)
                        if name is None:
                            out.nameless.append(path)
                            out.stretch = True
                        else:
                            out.named.append((path, name))
                        junk = 0
                        i = after(r[1])
                        continue
                elif not isinstance(cur, Members) and not swallowed(v, None):  # an entry under a list name that did not read
                    if any(fits_one(c, v) for _, c in known.values()):
                        if isinstance(v, str):
                            q = t.find('"', r[1])
                            k = _skip(t, r[1])
                            if k < len(t) and (
                                t[k] not in ",]"
                                or (t[k] == "," and q == _skip(t, k + 1) and (m := _member(t, q)) and m[0] not in known)
                            ):
                                junk += 1
                                sure = False
                                i += 1
                                continue
                        if junk and prov:  # texts before more damage are not shown to be the list's
                            dropped.update(prov)
                            prov.clear()
                        settle()
                        good.append([None, None, v])
                        if isinstance(v, str):
                            prov.append(len(good) - 1)
                        i = after(r[1])
                        continue
            if ch == "{" and sure and isinstance(cur, Items):
                sure = False
                junk += 2
                i += 1
                continue
        if ch in "[{:":
            junk += 1
            i += 1
            continue
        junk += 1
        sure = False
        i += 1
    if stack or junk > 1:
        out.stretch = True

    # lists whose name did not read: the names missing, in declared order
    missing = [n for n in order if n not in seen and isinstance(known[n][1], (Items, Value))]

    def one(v: Any) -> str | None:
        fit = [n for n, (_, c) in known.items() if fits_one(c, v)]
        if len(fit) > 1:
            fit = [n for n in fit if n in missing]
        return fit[0] if len(fit) == 1 else None

    def place(index: int, name: str) -> None:
        p, c = known[name]
        good[index][0] = (*p, name)
        own = _name_of(c, good[index][2])
        good[index][1] = "" if own is None else own

    drop = set(dropped)
    if prov:
        drop.update(prov)
        out.stretch = True
    for index, (p, _n, v) in enumerate(good):
        if p is None:
            name = one(v)
            if name and not isinstance(known[name][1], Value):
                place(index, name)
            else:  # a setting whose own name did not read is damaged
                drop.add(index)
                out.stretch = True
    for index, p, depth in loose:  # after damage inside a list whose next list's name is missing
        if not p or p[-1] not in order:
            continue  # a file that is one list has no next list
        at = order.index(p[-1]) + 1
        nxt = order[at] if at < len(order) else None
        v = good[index][2]
        if nxt in missing and isinstance(known[nxt][1], Items) and _accept(known[nxt][1], v):
            if depth == 1 and one(v) == nxt:
                place(index, nxt)
            else:
                drop.add(index)
                out.stretch = True
    for entry in list(out.carried):  # a known list missing while an unknown name holds its entries
        if isinstance(entry.value, list) and entry.value and entry.name not in theirs:
            alike = [
                n for n in missing if isinstance(known[n][1], Items) and all(_accept(known[n][1], x) for x in entry.value)
            ]
            if len(alike) == 1:
                p, c = known[alike[0]]
                out.carried.remove(entry)
                out.adopted = True
                good.extend([(*p, alike[0]), _name_of(c, x), x] for x in entry.value)
    out.good = [Entry(*g) for index, g in enumerate(good) if index not in drop]
    return out


def _ungrouped(shape: Shape) -> Shape:
    """``shape`` with each group of keys declared as its separate keys, which is how a damaged text is read."""
    if not isinstance(shape, Parts):
        return shape
    parts: dict[str, Any] = {}
    for name, part in shape.parts.items():
        if isinstance(part, Value) and part.keys:
            parts.update({k: Value(lambda v: None, always=part.always, sometimes=part.sometimes) for k in part.keys})
        else:
            parts[name] = _ungrouped(part) if isinstance(part, Parts) else part
    return Parts(parts, shape.always, shape.sometimes)


def _regroup(read: _Read, shape: Shape, path: Path_ = ()) -> None:
    if not isinstance(shape, Parts):
        return
    for name, part in shape.parts.items():
        if isinstance(part, Parts):
            _regroup(read, part, (*path, name))
        if not (isinstance(part, Value) and part.keys):
            continue
        places = {(*path, k): k for k in part.keys}
        group = {places[e.path]: e.value for e in read.good if e.path in places}
        wrong = any(p in places for p, _ in read.named)
        read.good = [e for e in read.good if e.path not in places]
        read.named = [(p, n) for p, n in read.named if p not in places]
        if not wrong and all(k in group for k in part.keys if k not in part.may_lack) and _accept(part, group):
            read.good.append(Entry((*path, name), name, group))
        elif group or wrong:
            read.named.append(((*path, name), name))
            if part.salvage and group:
                read.partial[(*path, name)] = group


def _read(raw: bytes, shape: Shape, theirs: set[Path_], had: set[Path_]) -> _Read:
    """What one copy holds: the walk of a file that parses, else the reading of its text."""
    document, strict = _parse(raw, shape)
    if document is not None:
        return _read_parsed(document, shape, theirs, had, strict)
    flat = _ungrouped(shape)
    out = _read_broken(raw, flat, {p[-1] for p in theirs})
    _regroup(out, shape)
    found = {name for e in out.good for name in e.path} | {name for p, _ in out.named for name in p}
    out.lost = [
        (*parent, name)
        for name, (parent, part) in _known(shape).items()
        if name not in found and not part.sometimes and (part.always or (*parent, name) in had)
    ]
    return out


# --------------------------------------------------------------------------------------------------
# The merge
# --------------------------------------------------------------------------------------------------


@dataclass
class Repair:
    """The merged document and what a report of it says. Backups are numbered as their names are (1 is the newest)."""

    data: Any
    put_back: list[tuple[str, int]]  # (entry, the backup it came from)
    left_out: list[str]
    maybe_missing: bool  # something newer than the backup may be gone (6.1 cases 1 to 3), or what stood there is not known
    backup: int | None  # the newest backup in which anything reads; None: none
    consulted: set[int]  # backups that were read
    standard: list[str] = field(default_factory=list)  # settings that were not in the file and took their standard value


def _label(path: Path_, name: str) -> str:
    return "/".join(path if not name or (path and path[-1] == name) else (*path, name))


class _Merged(NamedTuple):
    """One copy filled from the older backups."""

    entries: list[tuple[Entry, int]]  # each with the number of the copy it came from
    unknown: list[Entry]
    read: _Read
    put_back: list[tuple[str, int]]
    left_out: list[str]
    maybe: bool
    newest: int | None
    standard: list[str]


class _Merge:
    def __init__(self, shape: Shape, backups: Mapping[int, bytes]) -> None:
        self.shape = shape
        self.backups = backups
        self.consulted: set[int] = set()
        self._copies: dict[int, _Read] = {}

    def copy(self, number: int) -> _Read:
        """What backup ``number`` holds on its own, read once."""
        if number not in self._copies:
            self.consulted.add(number)
            self._copies[number] = _read(self.backups[number], self.shape, set(), set())
        return self._copies[number]

    def key(self, path: Path_, name: str) -> tuple[Any, str]:
        return (_part(self.shape, path).kind or path), name

    def source(self, after: int) -> tuple[list[tuple[Entry, int]], list[Entry], int | None]:
        """(entries with their backup, unknown names, that backup's number) of the newest backup above ``after`` in which anything
        reads, itself repaired from the older ones when it is damaged."""
        for n in sorted(i for i in self.backups if i > after):
            read = self.copy(n)
            if not read.reads:
                continue
            if not read.damaged:
                return [(e, n) for e in read.good], read.carried, n
            merged = self.merge(self.backups[n], n)
            return merged.entries, merged.unknown, n
        return [], [], None

    def merge(self, raw: bytes, number: int) -> _Merged:
        """Fill copy ``number`` (0: the live file) from the backups older than it."""
        older, their_unknown, newest = self.source(number)
        theirs = {e.path for e in their_unknown}
        read = _read(raw, self.shape, theirs, {e.path for e, _ in older})
        entries = [(e, number) for e in read.good]
        if not read.parsed:  # one of two entries of one name counts (the tail of an older version after the end)
            first: dict[tuple[Any, str], tuple[Entry, int]] = {}
            for e, n in entries:
                first.setdefault(self.key(e.path, e.name), (e, n))
            entries = list(first.values())
        have = {self.key(e.path, e.name) for e, _ in entries}
        slots = {e.path for e, _ in entries if isinstance(_part(self.shape, e.path), Value)}
        put_back: list[tuple[Entry, int]] = []

        def put(entry: Entry, n: int) -> None:
            part = _part(self.shape, entry.path)
            if self.key(entry.path, entry.name) in have:
                return
            if isinstance(part, Value) and entry.path in slots:  # a good value is never overwritten
                if not (part.spill and isinstance(entry.value, dict)):
                    return
                entry = Entry((*entry.path[:-1], part.spill), entry.name, entry.value)
            have.add(self.key(entry.path, entry.name))
            if isinstance(part, Value):
                slots.add(entry.path)
            put_back.append((entry, n))

        absent = read.absent if number == 0 else []  # the live file only: a backup being merged from is filled as any copy
        fill = [f for f in (*read.filled, *read.nameless) if f not in absent]
        for e, n in older:
            if not read.parsed or any(e.path[: len(f)] == f for f in fill) or _part(self.shape, e.path).sometimes:
                put(e, n)
        for path, name in read.named:  # by name, however many backups back
            wanted = self.key(path, name)
            for n in sorted(i for i in self.backups if i > number):
                hit = [e for e in self.copy(n).good if self.key(e.path, e.name) == wanted]
                if hit:
                    put(Entry(path, name, hit[0].value), n)
                    break
        unknown = [e for e in read.carried if writable(e.value)]
        unwritable = [_label(e.path, "") for e in read.carried if not writable(e.value)]
        dropped: list[Entry] = []
        unknown_back: list[Entry] = []
        if not read.parsed and newest is not None:
            # after damage a name of nobody may be an inner part of the damaged entry: kept only when the backup has it too (N12)
            dropped = [e for e in unknown if (read.lost or e.path in read.after) and e.path not in theirs]
            unknown = [e for e in unknown if e not in dropped]
            present = {e.path for e in unknown}
            unknown_back = [e for e in their_unknown if e.path not in present]
            unknown += unknown_back
        left = [_label(p, n) for p, n in read.named if self.key(p, n) not in have] + unwritable
        covered = [e.path for e, _ in put_back] + [e.path for e in unknown_back]
        unfilled = [lost for lost in read.lost if not any(c[: len(lost)] == lost for c in covered)]
        if read.parsed:
            maybe = bool(fill) or (newest is None and bool(left))
        else:
            # a name kept after damage that the newest backup lacks may be an inner part of what was damaged (16, S123 note 27)
            odd = newest is not None and any(e.path not in theirs for e in unknown)
            maybe = bool(read.stretch or b"\0" in raw or not read.good or unfilled or dropped or put_back or unknown_back or odd)
        back = [(_label(e.path, e.name), n) for e, n in put_back]
        back += [(_label(e.path, ""), newest) for e in unknown_back]
        entries += [(Entry(p, p[-1], _part(self.shape, p).standard()), number) for p in absent]
        standard = [_label(p, "") for p in absent]
        return _Merged(entries + put_back, unknown, read, back, left + [_label(p, "") for p in unfilled], maybe, newest, standard)

    def assemble(self, shape: Any, path: Path_, entries: list[tuple[Entry, int]], number: int) -> Any:
        """The part at ``path``: the copy's own entries in their order, each put-back one after the nearest entry that stands
        before it in its backup."""
        mine = [(e, n) for e, n in entries if e.path == path]
        own = [(e, n) for e, n in mine if n == number]
        for source in dict.fromkeys(n for _, n in mine if n != number):
            back = {e.name: (e, n) for e, n in mine if n == source}
            here = {e.name for e, _ in own}
            after: dict[str | None, list[tuple[Entry, int]]] = {}  # each run of put-back entries, under the one before it
            anchor: str | None = None
            for name in self._order(source, path):
                if name in here:
                    anchor = name
                elif name in back:
                    after.setdefault(anchor, []).append(back.pop(name))
            placed = after.pop(None, [])
            for item in own:
                placed.append(item)
                placed += after.pop(item[0].name, [])
            own = placed
            for e, n in back.values():  # a value moved here from a single place: in its name's order (N15, a gap's time)
                at = next((i for i, (x, _) in enumerate(own) if x.name > e.name), len(own))
                own.insert(at, (e, n))
        if isinstance(shape, Items):
            return [e.value for e, _ in own]
        return {e.name: e.value for e, _ in own}

    def _order(self, number: int, path: Path_) -> list[str]:
        """The names of the part at ``path`` as backup ``number`` has them."""
        return [e.name for e in self.copy(number).good if e.path == path]

    def build(
        self, shape: Any, path: Path_, entries: list[tuple[Entry, int]], unknown: list[Entry], read: _Read, number: int
    ) -> Any:
        if not isinstance(shape, Parts):
            out = self.assemble(shape, path, entries, number)
            if isinstance(shape, Members):
                out.update({e.name: e.value for e in unknown if e.path[:-1] == path})
            return out
        document: dict[str, Any] = {}
        for name, part in shape.parts.items():
            at = (*path, name)
            here = [e for e, _ in entries if e.path[: len(at)] == at]
            held = here or any(e.path[: len(at)] == at for e in unknown)
            if isinstance(part, Value):
                if here:
                    if part.keys:
                        document.update(here[0].value)
                    else:
                        document[name] = here[0].value
                elif not part.sometimes and part.always and part.default is not None:
                    if part.keys:
                        document.update(part.default())
                    else:
                        document[name] = part.default()
            elif held or (part.always and not part.sometimes) or at in read.filled or (read.parsed and name in read.order):
                document[name] = self.build(part, at, entries, unknown, read, number)
        # a part's name met a second time in a damaged text reads as unknown: it never stands in for the part
        parts = set(shape.parts) | {k for p in shape.parts.values() if isinstance(p, Value) for k in p.keys}
        document.update({e.name: e.value for e in unknown if e.path[:-1] == path and e.name not in parts})
        if not path and read.parsed:  # the file's own order of names
            ordered = {k: document[k] for k in read.order if k in document}
            return {**ordered, **{k: v for k, v in document.items() if k not in ordered}}
        return document


# --------------------------------------------------------------------------------------------------
# Text files of blocks (#838 3.10, design S123 N32, N34)
# --------------------------------------------------------------------------------------------------

#: Stands for a zero byte or a byte that is not UTF-8. A lone surrogate, so no text of a healthy file holds it.
DAMAGE = "\udc00"
#: Any digit of a start line, damaged or not.
LOOSE_DIGIT = rf"[\d{DAMAGE}]"
_UNREADABLE = re.compile("[\0\udc80-\udcff]")


def loose(text: str) -> str:
    """A pattern for ``text`` in which any character may be a damaged one."""
    return "".join(f"(?:{re.escape(c)}|{DAMAGE})" for c in text)


@dataclass(frozen=True)
class Start:
    """One kind of line a block starts at. A damaged start line still ends the block before it when it is certain: one damaged
    character in it, or its opening ``sign`` still showing with ``witness`` (a digit of its date, a letter of its word), or ``whole``
    (that date or word) standing."""

    line: re.Pattern[str]  # the start line, any character of it possibly damaged
    sign: str
    witness: str
    whole: str

    def certain(self, found: str) -> bool:
        return (
            found.count(DAMAGE) < 2
            or (self.sign in found and re.search(self.witness, found) is not None)
            or re.search(self.whole, found) is not None
        )


@dataclass(frozen=True)
class Blocks:
    """A text file of blocks that is only ever added to: each block starts at one of ``starts`` (text before the first is a block
    of its own), and its name is its whole text. A damaged block is taken from the backups and left out when none has it.

    Accepted edges (#838 N32, N34, P4): without a backup that has them, both blocks at a start too damaged to be certain are left
    out, and so is a block whose very next byte is damaged."""

    starts: tuple[Start, ...]


def split_blocks(text: str, shape: Blocks) -> list[str]:
    """``text`` (with ``\\n`` line ends) cut where each block starts: the pieces join back into it."""
    cuts = {0}
    # a start is looked for after every line break, and after a damaged byte, since the line break itself can be what was damaged
    for i in [0, *(m.end() for m in re.finditer(f"[\n{DAMAGE}]", text))]:
        for start in shape.starts:
            found = start.line.match(text, i)
            if found and start.certain(found.group()):
                cuts.add(i)
    places = sorted(cuts) + [len(text)]
    return [text[a:b] for a, b in zip(places, places[1:], strict=False)]


def _blocks(raw: bytes, shape: Blocks) -> tuple[list[str], int]:
    """(the good blocks of ``raw`` without the empty lines around them, the number of damaged blocks). One damaged byte in the empty
    lines after a block costs nothing."""
    text = _UNREADABLE.sub(DAMAGE, raw.decode("utf-8", "surrogateescape")).replace("\r\n", "\n").replace("\r", "\n")
    out = [re.sub(rf"\n\n*{DAMAGE}?\n*$", "", piece).strip("\n") for piece in split_blocks(text, shape)]
    return [b for b in out if b and DAMAGE not in b], sum(DAMAGE in b for b in out)


def _repair_blocks(live: bytes | None, backups: Mapping[int, bytes], shape: Blocks) -> Repair | None:
    """:func:`repair` of a file of blocks: the live file's good blocks, and each block it lacks from the backups, newest first back
    to the first undamaged one, placed after the nearest earlier block that is there."""
    good, bad = ([], 0) if live is None else _blocks(live, shape)
    sources: list[tuple[int, list[str]]] = []
    consulted: set[int] = set()
    newest_healthy = False
    for n in sorted(backups) if bad or not good else []:
        consulted.add(n)
        found, damaged_blocks = _blocks(backups[n], shape)
        if found:
            newest_healthy = newest_healthy or (not sources and not damaged_blocks)
            sources.append((n, found))
        if not damaged_blocks:
            break
    if not good and (not sources or newest_healthy):
        return None
    merged = list(good)
    taken: list[tuple[str, int]] = []  # (block, the backup it came from)
    for n, theirs in sources:
        at = 0
        for block in theirs:
            if block in merged:
                at = merged.index(block) + 1
                continue
            merged.insert(at, block)
            at += 1
            taken.append((block, n))
    # A block is reported by its place, never its words: the row goes into a log people send along with a report (#838 B37).
    # The number is its place in the repaired file, counted once everything is back; text before the first start is block 1.
    put_back = [(f"block {merged.index(block) + 1}", n) for block, n in taken]
    left = bad - len(put_back)
    return Repair(
        "".join(f"{block}\n\n" for block in merged),
        put_back,
        [f"{left} damaged block(s)"] if left > 0 else [],
        bad > 0,
        sources[0][0] if sources else None,
        consulted,
    )


class Copy(NamedTuple):
    """One copy of a file, for an owner that puts the copies together itself (the emotion state's recovery, #838 3.8)."""

    good: list[Entry]
    named: list[tuple[Path_, str]]  # wrong entries whose name reads
    parsed: bool
    filled: list[Path_]  # parts missing or of the wrong type
    unknown: dict[str, Any]  # top-level names nobody declared, those the strict writer can write


def read_copy(raw: bytes, shape: Shape) -> Copy:
    read = _read(raw, shape, set(), set())
    unknown = {e.name: e.value for e in read.carried if len(e.path) == 1 and writable(e.value)}
    return Copy(read.good, read.named, read.parsed, read.filled, unknown)


def damaged(raw: bytes, shape: Shape | Blocks) -> bool:
    """Whether a backup copy has a damaged place of its own (a part only newer versions wrote is not one)."""
    if isinstance(shape, Blocks):
        return _blocks(raw, shape)[1] > 0
    return _read(raw, shape, set(), set()).damaged


def repair(live: bytes | None, backups: Mapping[int, bytes], shape: Shape | Blocks) -> Repair | None:
    """The merge of the live file's bytes and its backups' (``{number: bytes}``). None when the whole-file path serves: nothing of
    the live file reads and the newest backup in which anything reads is healthy (restored whole), or no copy reads (reset)."""
    if isinstance(shape, Blocks):
        return _repair_blocks(live, backups, shape)
    merger = _Merge(shape, backups)
    number = 0
    raw = live
    if live is None or not _read(live, shape, set(), set()).reads:
        newest = merger.source(0)[2]
        if newest is None or not damaged(backups[newest], shape):
            return None
        number, raw = newest, backups[newest]
    merged = merger.merge(raw, number)
    # No copy holds such a group whole: it is built from what reads of one copy. Only here, never inside the merge of an older
    # copy, so a group taken from a backup above is always a whole one.
    for name, (parent, part) in _known(shape).items():
        at = (*parent, name)
        if not (isinstance(part, Value) and part.salvage) or any(e.path == at for e, _ in merged.entries):
            continue
        older = [merger.copy(n) for n in sorted(backups) if n > number]
        partial_groups = [read.partial[at] for read in (merged.read, *older) if at in read.partial]
        if partial_groups:
            merged.entries.append((Entry(at, name, part.salvage(partial_groups)), number))
    data = merger.build(shape, (), merged.entries, merged.unknown, merged.read, number)
    unset = shape.unset if isinstance(shape, Parts) else None
    if unset is not None:
        data[unset] = None
    # nothing of the live file reads (``number``): all of it comes from that backup and the ones behind it
    put_back = [(_label(e.path, e.name), n) for e, n in merged.entries] if number else merged.put_back
    put_back = [(label, n) for label, n in put_back if label != unset]  # written as null, so not put back
    if not number:
        return Repair(data, put_back, merged.left_out, merged.maybe, merged.newest, merger.consulted, merged.standard)
    return Repair(data, put_back, merged.left_out, True, number, merger.consulted)
