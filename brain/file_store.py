"""General (non-image) content-addressable file store.

Shares :func:`brain.utils.atomic_write.save_blob_once` with :mod:`brain.images`
(idempotent atomic write + dedup), but for arbitrary (non-image) uploads that a user hands the
companion so she can read them via the ``read_file`` MCP tool.

Content-addressable layout: ``<persona_dir>/files/<sha256>``.

Security — path-traversal (P0 red-team Finding 2):

* The on-disk name is the **validated 64-hex sha ONLY**. No
  client-supplied filename or extension is ever a filesystem path
  component, so a crafted upload filename (``../../etc/x``, ``a/b``)
  cannot escape ``<persona_dir>/files/``.
* The original filename, when known, is display metadata only — it is
  surfaced to the model in the shared-file path line but never used to
  build the path.

Because the on-disk key is pure content sha, dedup is by content alone, and a stored file is damaged when the sha256 of its
bytes no longer equals its name (#838 spec 9.2): the writer checks an existing target, and :func:`open_stored_file` is the read
the ``read_file`` tool streams a stored file through. Both are in :mod:`brain.health.blob_repair`.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

from brain import tunables
from brain.health.blob_repair import CheckedReader, save_blob_checked
from brain.images import image_blob_sha
from brain.utils.file_ops import open_read

_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")

# The upload cap: the one size limit of POST /upload, for images and other
# files alike. read_file.py's image and PDF caps default to the same 20 MiB
# (they are separate settings), so an image or PDF uploaded at the default is readable.
_UPLOAD_MAX_BYTES = tunables.register(
    "files.upload_max_bytes", 20 * 1024 * 1024,
    description="Largest file you can upload, in bytes.",
)


def upload_max_bytes() -> int:
    """Current upload byte cap of POST /upload, for images and other files alike (a tunable).

    A setting that is not a finite number above 0 reads as the registered default.
    """
    return tunables.positive_or_default(
        "files.upload_max_bytes",
        tunables.get_tunable("files.upload_max_bytes", _UPLOAD_MAX_BYTES),
        _UPLOAD_MAX_BYTES,
    )


@dataclass(frozen=True)
class FileRecord:
    """Result of a successful non-image file save.

    Attributes
    ----------
    sha:
        64-character lowercase hex sha256 of the file bytes.
    size_bytes:
        Length of the saved file's bytes (== len(input)).
    """

    sha: str
    size_bytes: int


def compute_sha(data: bytes) -> str:
    """Compute a 64-char lowercase hex sha256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


def _validate_sha(sha: str) -> None:
    """Raise ``ValueError`` unless ``sha`` is 64 lowercase hex chars."""
    if not _SHA256_HEX.fullmatch(sha):
        raise ValueError(f"file sha must be 64 lowercase hex chars, got {sha!r}")


def file_path(persona_dir: Path, sha: str) -> Path:
    """Return the canonical on-disk path for ``sha`` under ``persona_dir``.

    The path is derived only from the validated sha — never from a
    client-supplied filename — so it always resolves under
    ``<persona_dir>/files/`` and nowhere else. Does not check existence.
    """
    _validate_sha(sha)
    return persona_dir / "files" / sha


def save_file_bytes(persona_dir: Path, data: bytes) -> FileRecord:
    """Save ``data`` content-addressably under ``persona_dir/files/``.

    Atomic through :func:`brain.utils.atomic_write.save_blob_once`. If the
    target already exists and its bytes hash to its name (deduplication), no
    write is performed and the existing record is returned; an existing target
    whose bytes do not is moved aside and replaced
    (:mod:`brain.health.blob_repair`, #838 9.2).
    """
    sha = compute_sha(data)
    target = file_path(persona_dir, sha)
    # The shared content-addressed blob writer (the same one brain.images uses): dedup by name (an existing target is checked
    # against it), a unique temp per writer, fsync, a retried atomic replace, and success when a concurrent writer of the same
    # content wins.
    save_blob_checked(persona_dir, target, data)
    return FileRecord(sha=sha, size_bytes=len(data))


def stored_blob_sha(persona_dir: Path, path: Path) -> str | None:
    """The sha a stored blob's name carries when ``path`` is this persona's ``files/<64 hex>`` or ``images/<64 hex>.<image ext>``, else None.

    The parent folder is identified by FILE IDENTITY (``os.path.samefile``: stat both and compare device and inode, the test
    ``brain.files.path_identity`` makes for the read guard), so a persona folder spelled in another case on a case-insensitive volume or
    reached through a symlink still counts. A blob is exactly one level down, so the exact-parent test is the stdlib's. The two
    name shapes are the ones this package writes: no extension in ``files/``, a whitelisted image extension in ``images/``.
    """
    in_files = path.name if _SHA256_HEX.fullmatch(path.name) else None
    for folder, sha in (("files", in_files), ("images", image_blob_sha(path.name))):
        if sha is None:
            continue
        try:
            if os.path.samefile(path.parent, persona_dir / folder):
                return sha
        except OSError:  # one of the two folders does not exist
            continue
    return None


def open_stored_file(persona_dir: Path, path: Path) -> CheckedReader:
    """Open ``path`` for the ``read_file`` tool to stream. A stored blob (:func:`stored_blob_sha`) is read through a
    :class:`~brain.health.blob_repair.CheckedReader` that judges its hash at the end of the stream (the new read of spec 9.2: the tool's own
    loop reads the file once and the check costs no extra read); any other file is a plain pass-through. The caller closes it (``with``)."""
    return CheckedReader(open_read(path), path, stored_blob_sha(persona_dir, path))
