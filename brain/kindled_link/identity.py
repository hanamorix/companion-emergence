"""Kindled-link local identity: an Ed25519 keypair, its fingerprint, and a
human-verifiable phrase. Identity keys ONLY sign; they never encrypt bodies
(crypto-decision doc §2). Private key persisted under the persona dir, 0600.

The key is kept twice (#838 9.3): the key file, a second copy beside it (the sibling) and a record of the key's
fingerprint. Every write of the key goes second copy, key file, record, under the key's lock. Every load checks them
under the same lock: a missing or damaged copy is written from the other one, the record says which of two differing
copies is right, and with neither copy usable the load raises. A new key is then made only on the user's yes to the
window's question (6.5).

One exception to the record: when it names the second copy but the key file is dated later than the record, the key file
wins. An older version of the app rotates by writing the key file alone, and so does a person who puts a key back by
hand, while a byte that changed on the disk leaves the date as it is. A load that ends with the same key in both files
and finds the key file dated later than the record, or one of those two dated later than now, writes all three anew."""
from __future__ import annotations

import contextlib
import hashlib
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from brain import dev_constants
from brain.health import question_notice
from brain.health.anomaly import AnomalyAction, BrainAnomaly
from brain.health.json_io import (
    JsonFileNotFound,
    Recovery,
    read_json,
    read_key,
    system_error,
    write_json,
)
from brain.health.report import report_anomaly, report_io_fault, reporting_io_fault
from brain.utils.atomic_write import BadContentError, save_bytes_atomic
from brain.utils.damaged_files import KeepAside, keep_aside_decision, link_aside
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import (
    delete_file,
    is_dangling_link,
    is_link,
    make_private,
    read_bytes_stat,
    stat_path,
)
from brain.utils.time import _filename_safe_timestamp, iso_utc, local_display


def _raw_pub(pub: Ed25519PublicKey) -> bytes:
    return pub.public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )


def fingerprint(pub_raw: bytes) -> str:
    """kid_ = "kid_" + sha256(pubkey)[:16 hex] (protocol §2)."""
    return "kid_" + hashlib.sha256(pub_raw).hexdigest()[:16]


def fingerprint_phrase(pub_raw: bytes) -> str:
    """Human-verifiable phrase: first 16 bytes of the sha256 as eight 4-hex
    groups. (Word-list / emoji rendering is a UI concern — deferred.)"""
    h = hashlib.sha256(pub_raw).hexdigest()
    return " ".join(h[i : i + 4] for i in range(0, 32, 4))


def verify(pub_raw: bytes, signature: bytes, data: bytes) -> bool:
    """True iff `signature` is a valid Ed25519 signature over `data`. Fail-soft."""
    try:
        Ed25519PublicKey.from_public_bytes(pub_raw).verify(signature, data)
        return True
    except Exception:
        return False


_KEY_DIRNAME = "kindled_link"
_KEY_FILENAME = "identity_ed25519.key"
# Not a ``.bakN`` name. The ``.key`` ending also keeps the model's file tool off it by name.
_SIBLING_FILENAME = "identity_ed25519.copy.key"
_RECORD_FILENAME = "identity_fingerprint.json"


def sibling_path(key_path: Path) -> Path:
    """The second copy of the key at ``key_path``."""
    return key_path.with_name(_SIBLING_FILENAME)


def check_key(raw: bytes) -> bytes:
    """``raw`` when it is a private key; :class:`BadContentError` when it is not (the damage check of 2.2). A flipped byte
    passes: only the fingerprint record can tell."""
    try:
        Ed25519PrivateKey.from_private_bytes(raw)
    except ValueError as exc:
        raise BadContentError("shape", exc) from exc
    return raw


def _equals(wanted: bytes) -> Callable[[bytes], bytes]:
    """The check that only the copy chosen as right passes, so that the heal replaces the other one."""

    def check(raw: bytes) -> bytes:
        if raw != wanted:  # the heal's row carries these words: both fingerprints, never the key
            raise BadContentError("shape", ValueError(f"holds {_key_id(raw) or 'no key'}, not {_key_id(wanted)}"))
        return raw

    return check


def _key_id(raw: bytes) -> str | None:
    """The fingerprint of the private key ``raw``; None when it is not one."""
    try:
        return KindledIdentity(Ed25519PrivateKey.from_private_bytes(raw)).key_id
    except ValueError:
        return None


def _report(persona_dir: Path, path: Path, action: AnomalyAction, detail: str, *, failure: bool = False) -> None:
    """One ``key_invalid`` row; a state that stays (``failure``) is written once per interval, not at every load."""
    report_anomaly(
        persona_dir,
        BrainAnomaly(
            timestamp=datetime.now(UTC),
            file=path.name,
            kind="key_invalid",
            action=action,
            quarantine_path=None,
            likely_cause="unknown",
            detail=detail,
        ),
        failure_of=path if failure else None,
    )


def _write_secret(path: Path, raw: bytes) -> None:
    # The shared atomic bytes writer (#44, #465): a unique temp created 0600 in the key's directory (never
    # world-readable, even briefly), fsynced, then one retried atomic replace. A mid-write failure (e.g. a full
    # disc) removes the temp and leaves ``path`` as it was, never a truncated key.
    save_bytes_atomic(path, raw, mode=0o600)
    make_private(path)


def _write_sibling(persona_dir: Path, key_path: Path, raw: bytes) -> bool:
    """Write the second copy; False when it could not be (reported), or is a link whose target is gone (B75: left alone)."""
    sibling = sibling_path(key_path)
    if question_notice.link_gone(sibling, persona_dir):
        return False
    try:
        _write_secret(sibling, raw)
        return True
    except OSError as exc:
        report_io_fault(persona_dir, sibling, exc)
        return False


def _write_record(persona_dir: Path, key_path: Path, raw: bytes) -> bool:
    record = key_path.with_name(_RECORD_FILENAME)
    if question_notice.link_gone(record, persona_dir):
        return False
    try:
        write_json(record, {"fingerprint": _key_id(raw)})
        return True
    except OSError as exc:
        report_io_fault(persona_dir, record, exc)
        return False


def _read_record(persona_dir: Path, key_path: Path) -> str | None:
    """The fingerprint on record: "" when there is none, None when the record cannot be read."""
    try:
        data = read_json(
            key_path.with_name(_RECORD_FILENAME),
            default=dict,
            recover=Recovery.HEAL,
            expect=dict,
            persona_dir=persona_dir,
        )
    except OSError:  # json-io: ok -- #838 9.3: reported by the read; the record never stops a good key
        return None
    value = data.get("fingerprint")
    return value if isinstance(value, str) else ""


def matches_record(key_path: Path, raw: bytes) -> bool:
    """Whether ``raw`` may be offered as a copy of the key at ``key_path``: False only when a record that can be read names
    another key (a flipped or stale copy).

    Accepted edge (#838 9.3, P4): a key file that an older version of the app rotated and that then cannot be read is still
    offered the older second copy the record names; it takes the user's yes, and the unreadable file is kept."""
    return _read_record(key_path.parent.parent, key_path) in (None, "", _key_id(raw))


def _key_is_newer(key_path: Path) -> bool:
    """Whether the key file is dated strictly later than the record, both there. Equal dates (a coarse file clock) are not."""
    key, record = stat_path(key_path), stat_path(key_path.with_name(_RECORD_FILENAME))
    return key is not None and record is not None and key.mtime_ns > record.mtime_ns


def write_key(key_path: Path, raw: bytes) -> bool:
    """Every write of the key, in 9.3's order: its second copy, the key file, the fingerprint record. The caller holds
    ``file_lock(key_path)``. A failure of the key write raises; one of the other two is reported and does not stop it, and
    the next load makes it good. A write killed after the second copy leaves the old key in use, which the peers know.
    Returns whether the record was written."""
    persona_dir = key_path.parent.parent
    copied = _write_sibling(persona_dir, key_path, raw)
    _write_secret(key_path, raw)
    if not copied:
        # A second copy left over holds another key and would be put over this one if it were damaged, so it is removed, now
        # that the key is written. Accepted edge (#838 9.3, P4; a failing disk): when it cannot be read or removed either and
        # the record write fails too, both name the old key; the new key file still wins by its date, and the old key comes
        # back only where the two dates are equal (a coarse file clock).
        sibling = sibling_path(key_path)
        with contextlib.suppress(OSError):  # the fault is reported by the write
            if read_bytes_stat(sibling)[0] != raw:
                delete_file(sibling)
    return _write_record(persona_dir, key_path, raw)


def _renewal_due(key_path: Path) -> bool:
    """Whether the dates of the key file and the record cannot be right: the key file is the later of the two, or one of them
    is dated later than now."""
    if _key_is_newer(key_path):
        return True
    now = time.time_ns()
    found = (stat_path(p) for p in (key_path, key_path.with_name(_RECORD_FILENAME)))
    return any(entry is not None and entry.mtime_ns > now for entry in found)


def _renew(persona_dir: Path, key_path: Path, raw: bytes) -> bool:
    """All three written anew with the key just read, so that each is dated now; whether the record was written. It never
    stops the load: a write that fails is reported, and the next load finds the dates as they are and tries again.

    Accepted edge (#838 9.3, B58K, P4; a failing disk): a second copy that cannot be written here does not stop the other
    two, as at every write of the key, so no later load tries it again for its date alone; it already holds this key."""
    try:
        return write_key(key_path, raw)
    except OSError as exc:  # the key file's write; the other two report their own
        report_io_fault(persona_dir, key_path, exc)
        return False


def _no_key_files(key_path: Path) -> bool:
    """Whether nothing of a key is there: no key, second copy or record, and no link in the place of one (B75: a link whose
    target is gone never causes a new key). ``stat_path`` raises on a fault: a file that cannot be looked at is never taken for
    one that is not there."""
    paths = (key_path, sibling_path(key_path), key_path.with_name(_RECORD_FILENAME))
    return all(stat_path(p) is None and not is_link(p) for p in paths)


def _damaged_copies(key_path: Path) -> list[Path] | None:
    """For a key with neither copy valid: the copies that are there, each damaged (none: both are missing and the record
    says there was a key). None when a copy is a key, or with the key, the copy and the record all missing. ``OSError`` when
    neither is seen to be a key and one cannot be read: it may still be good, so no new key is asked about or made (B44). A
    key file that is a link whose target is gone counts as one that cannot be read (B75). A second copy or record that is one
    counts as not there, so with no key file and only such a record link, linking stays off and nothing is asked."""
    damaged, unread = [], None
    for path in (key_path, sibling_path(key_path)):
        try:
            raw = read_bytes_stat(path)[0]
        except FileNotFoundError as exc:
            if path == key_path and is_dangling_link(path):
                unread = exc
            continue
        except OSError as exc:
            unread = exc
            continue
        try:
            check_key(raw)
        except BadContentError:
            damaged.append(path)
            continue
        return None
    if unread is not None:
        raise unread
    if not damaged and stat_path(key_path.with_name(_RECORD_FILENAME)) is None:
        return None
    return damaged


def _keep_copies_aside(persona_dir: Path, copies: list[Path]) -> None:
    """Keep the damaged copies under one folder of ``damaged_files/`` (9.3); ``OSError`` when one cannot be, or is reached
    through a link. Every copy is checked for a link before any is kept, so that the next load does not keep the other one
    again and again.

    Accepted edge (#838 9.3, P4; a failing disk): a second copy that cannot be kept for a disk fault leaves the first one
    kept once more at each load, until the clean-up deletes them."""
    stamp = _filename_safe_timestamp(datetime.now(UTC))
    for path in copies:
        if is_link(path) or keep_aside_decision(path, persona_dir) is not KeepAside.PERSONA:
            raise OSError(f"{path.name} is reached through a link, so no copy of it is kept")
    for path in copies:
        link_aside(path, persona_dir, stamp)


def _offer_new_key(persona_dir: Path, key_path: Path) -> None:
    """After a load that failed: with neither copy valid, keep the damaged ones aside and ask whether to make a new key (9.3,
    6.5). A load that finds the question does nothing. Never raises: the load's own error goes on to its caller."""
    name = f"{_KEY_DIRNAME}/{_KEY_FILENAME}"
    try:
        if name in question_notice.read(persona_dir)["files"]:
            return
        damaged = _damaged_copies(key_path)
    except (OSError, ValueError):  # json-io: ok -- #838 9.3: a copy or the notice that cannot be read; the load reports it
        return
    if damaged is None:
        return
    days = dev_constants.DAMAGED_FILES_MAX_AGE_DAYS
    try:
        copy = stat_path(sibling_path(key_path))
        if copy is None:
            backup = "There is no backup."
        else:
            made = local_display(iso_utc(datetime.fromtimestamp(copy.mtime_ns / 1e9, UTC)))
            backup = f"Its backup, from {made}, cannot be used."
        if key_path in damaged:
            key_is = f"The key that pairs this kindled with others ({key_path}) is damaged and cannot be repaired."
        else:
            key_is = "The key that pairs this kindled with others is missing and cannot be repaired."
        folder = persona_dir / dev_constants.DAMAGED_FILES_DIRNAME
        kept = f" The damaged files are kept in {folder} for {days} days and then deleted." if damaged else ""
        why = (
            f"{key_is} {backup} Make a new key? Everyone "
            "paired with this kindled will have to pair again. Until there is a new key, this kindled cannot connect to "
            f"others. If you say no, the app will ask again the next time it starts.{kept}"
        )
        _keep_copies_aside(persona_dir, damaged)
        question_notice.offer(persona_dir, question_notice.NEW_KEY, name, why)
    except (OSError, ValueError) as exc:  # json-io: ok -- #838 9.3: reported here, and the next load tries again
        # not report_io_fault: that would list the key to be replaced, and a listed key is not asked about
        report_anomaly(
            persona_dir,
            BrainAnomaly(
                timestamp=datetime.now(UTC),
                file=key_path.name,
                kind="io_fault",
                action="alarmed_unrecoverable",
                quarantine_path=None,
                likely_cause="unknown",
                detail=f"the pairing key cannot be used, and you could not be asked about a new one: {system_error(exc, key_path)}"[:500],
            ),
            failure_of=f"{key_path}:keep-aside",
        )


def look_new_key(persona_dir: Path, name: str, entry: dict) -> str | None:
    """The offer stands while neither copy is valid; ``OSError`` (the offer stays) while one cannot be read."""
    return None if _damaged_copies(persona_dir / name) is None else str(entry.get("why"))


def accept_new_key(persona_dir: Path, name: str) -> str:
    """A yes: the load check once more under the key's lock, so that a key that came back is never written over; only with
    neither copy valid even then, keep the damaged files aside again and make a new key. Raises, with no key made, when a
    copy cannot be read, a good second copy cannot be put back, or a damaged file cannot be kept."""
    key_path = persona_dir / name
    with file_lock(key_path):
        if _no_key_files(key_path):
            return ""  # nothing of a key is left: the next load makes one, as on a first start
        try:
            _checked_key(persona_dir, key_path)
            return ""
        except OSError:  # json-io: ok -- #838 9.3: the load check found no key to use; which case is looked at below
            damaged = _damaged_copies(key_path)
            if damaged is None:
                raise
        _keep_copies_aside(persona_dir, damaged)
        KindledIdentity._create_locked(key_path)
    return ""


def _checked_key(persona_dir: Path, key_path: Path) -> bytes:
    """The load check of 9.3 (the caller holds ``file_lock(key_path)``): the bytes of the right key, with the second copy
    and the record made to match. Raises when no copy can be used, or the key itself could not be repaired.

    Accepted edges (#838 9.3, P4): with no second copy, the key is taken as it is and copied, record included (the row
    names both fingerprints when the record named another one), so damage that keeps the length is then not caught; with
    every file of the three gone a new key is made, as on a first start; a copy that can never be read again, with the other
    one no key, keeps the link off (B44: the row says which file to put right).

    Accepted edges of the date rule (#838 9.3, B55, B58K, P4): a key file put back with its old date (most copying keeps it)
    loses against the second copy; a kindled's folder copied without its files' dates, with a byte flipped in the key file
    before the first load, takes the damaged key; a rotate killed after both files and before anybody is told leaves the
    others with the old key, as before. When an older version of the app rotates the key, or a person puts one back by hand,
    while the clock runs behind, or before the first load after a clock that ran ahead was put right, the second copy beats
    the new key, and those who heard it have to pair again, unless the kept key is put into both files (the key file and the
    second copy) within 14 days. It needs a wrong clock and such a change together. In a folder whose own clock runs ahead,
    on a network disk for example, the three small files are written at every load. A date that cannot be looked at stops the
    load (a failing disk)."""
    sibling = sibling_path(key_path)
    try:
        raw = read_key(key_path, check=check_key, fallback=sibling, persona_dir=persona_dir)
    except OSError as failed:
        unread = False
        try:  # a second copy that cannot be read is said so (2.3), not taken for one that is not there
            read_bytes_stat(sibling)
        except FileNotFoundError:
            pass
        except OSError as exc:
            unread = True
            report_io_fault(persona_dir, sibling, exc)
        if isinstance(failed, JsonFileNotFound) and not unread:
            _report(
                persona_dir,
                key_path,
                "alarmed_unrecoverable",
                "the pairing key is missing and there is no copy of it to use; no new key is made",
                failure=True,
            )
        _offer_new_key(persona_dir, key_path)
        raise
    try:
        other = read_bytes_stat(sibling)[0]
    except FileNotFoundError:
        named = _read_record(persona_dir, key_path)
        detail = "the second copy of the key was missing; it was written again from the key"
        another = bool(named) and named != _key_id(raw)
        if another:
            detail += f"; the record named {named} and is written again for {_key_id(raw)}"
        written = _write_sibling(persona_dir, key_path, raw)
        if written:
            _report(persona_dir, sibling, "key_restored", detail)
        # A record that names another key is the one witness against this one: it stays until the second copy is there (B44).
        if written and _renewal_due(key_path):
            _renew(persona_dir, key_path, raw)
        elif written or not another:
            _write_record(persona_dir, key_path, raw)
        return raw
    except OSError as exc:
        report_io_fault(persona_dir, sibling, exc)
        return raw

    recorded = _read_record(persona_dir, key_path)
    other_id = _key_id(other)
    if other != raw:
        if other_id is not None and recorded == other_id and not _key_is_newer(key_path):
            raw = read_key(key_path, check=_equals(other), fallback=sibling, persona_dir=persona_dir)
        elif other_id is None or recorded in (_key_id(raw), other_id):
            make_private(key_path)  # the key file that stays may be one a person put back, readable by others
            try:
                read_key(sibling, check=_equals(raw), fallback=key_path, persona_dir=persona_dir)
            except OSError:  # reported by the read; the key is good, so a second copy never stops it
                return raw
        else:
            _report(
                persona_dir,
                key_path,
                "alarmed_unrecoverable",
                f"{key_path.name} and {sibling.name} hold different keys and the record names neither; nothing is changed",
                failure=True,
            )
            return raw

    # Both files hold the key now. A key file dated later than the record (a heal just wrote it, or someone else did) would
    # win over the second copy after a later flipped byte, which keeps the date, and so would a date from a clock that ran
    # ahead: then all three are written anew. A record that cannot be read is left until it can be.
    if recorded is not None:
        if _renewal_due(key_path):
            written = _renew(persona_dir, key_path, raw)
        else:
            written = recorded != _key_id(raw) and _write_record(persona_dir, key_path, raw)
        if written and recorded not in ("", _key_id(raw), other_id):
            _report(persona_dir, key_path.with_name(_RECORD_FILENAME), "key_restored", "the record named neither copy; it was written again")
    return raw


class KindledIdentity:
    """This Kindled's long-term Ed25519 identity. `load_or_create` is idempotent:
    it checks and loads the persisted key (see the module docstring), and generates + persists one (0600) only when
    there is no key, no second copy and no record."""

    def __init__(self, priv: Ed25519PrivateKey) -> None:
        self._priv = priv
        self.public_bytes = _raw_pub(priv.public_key())
        self.key_id = fingerprint(self.public_bytes)

    @classmethod
    def load_or_create(cls, persona_dir: Path) -> KindledIdentity:
        key_path = persona_dir / _KEY_DIRNAME / _KEY_FILENAME
        key_path.parent.mkdir(parents=True, exist_ok=True)
        # Two callers can make the identity for the first time together (the bridge start and the supervisor both do). The
        # check-and-create runs under the key's lock, and the loser loads the winner's key instead of returning the keypair it
        # generated, which would not be the one on disk (#483). The load check runs under the same lock.
        with file_lock(key_path):
            with reporting_io_fault(persona_dir, key_path):
                first = _no_key_files(key_path)
            if first:
                return cls._create_locked(key_path)
            return cls(Ed25519PrivateKey.from_private_bytes(_checked_key(persona_dir, key_path)))

    @classmethod
    def _create_locked(cls, key_path: Path) -> KindledIdentity:
        priv = Ed25519PrivateKey.generate()
        write_key(
            key_path,
            priv.private_bytes(
                serialization.Encoding.Raw,
                serialization.PrivateFormat.Raw,
                serialization.NoEncryption(),
            ),
        )
        return cls(priv)

    def sign(self, data: bytes) -> bytes:
        return self._priv.sign(data)

    @classmethod
    def rotate(cls, persona_dir: Path) -> tuple[KindledIdentity, KindledIdentity]:
        """Generate a new keypair, write it atomically. Returns (new, old).

        The caller MUST use `old` to sign rotation notices before discarding it.
        The second copy, the key file and the record are overwritten through :func:`write_key`,
        as at creation. `old` remains valid in memory
        throughout the caller's lifetime — only the on-disk files change."""
        old = cls.load_or_create(persona_dir)  # before the lock: file_lock is not re-entrant
        key_path = persona_dir / _KEY_DIRNAME / _KEY_FILENAME
        with file_lock(key_path):
            return cls._create_locked(key_path), old
