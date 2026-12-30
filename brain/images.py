"""Image storage helpers for multimodal personas.

Content-addressable layout: ``<persona_dir>/images/<sha256>.<ext>``.

The bridge ``/upload`` endpoint hands bytes to :func:`save_image_bytes`;
the bridge's ``GET /images/{sha}`` route reads them back with
:func:`read_image_bytes` (which checks the bytes against the name, #838 9.2),
and the chat engine builds the path with :func:`image_path` when composing
multimodal turns. Buffers,
memories, and soul records reference images by sha only — no bytes are
inlined anywhere off-disk.

Validation:

* sha values are 64 lowercase hex characters; anything else raises
  ``ValueError`` (defends against path traversal and untrusted input).
* media_type must be one of the four whitelisted MIME types — same set
  as :data:`brain.bridge.chat._ALLOWED_MEDIA_TYPES`.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from brain.health.blob_repair import (
    BlobCheck,
    BlobState,
    move_damaged_blob_aside,
    name_sha,
    read_blob_bytes,
    save_blob_checked,
)
from brain.health.report import report_io_fault

# The four kinds `sniff_media_type` can recognise and `_MEDIA_TYPE_TO_EXT` can store. Not the `files.image_types`
# setting, which says which images the read_file tool opens and can only narrow this set.
_ALLOWED_MEDIA_TYPES = frozenset({"image/png", "image/jpeg", "image/webp", "image/gif"})
_MEDIA_TYPE_TO_EXT = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
}
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ImageRecord:
    """Result of a successful image save.

    Attributes
    ----------
    sha:
        64-character lowercase hex sha256 of the image bytes.
    media_type:
        Validated MIME type the file was saved as.
    size_bytes:
        Length of the saved file's bytes (== len(input)).
    """

    sha: str
    media_type: str
    size_bytes: int


def compute_sha(data: bytes) -> str:
    """Compute a 64-char lowercase hex sha256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


def media_type_to_ext(media_type: str) -> str:
    """Map MIME type → filesystem extension.

    Raises ``ValueError`` on unsupported media types.
    """
    try:
        return _MEDIA_TYPE_TO_EXT[media_type]
    except KeyError as exc:
        raise ValueError(
            f"unsupported media_type {media_type!r}; must be one of {sorted(_ALLOWED_MEDIA_TYPES)}"
        ) from exc


def _validate_sha(sha: str) -> None:
    """Raise ``ValueError`` unless ``sha`` is 64 lowercase hex chars."""
    if not _SHA256_HEX.fullmatch(sha):
        raise ValueError(f"image_sha must be 64 lowercase hex chars, got {sha!r}")


def image_path(persona_dir: Path, sha: str, media_type: str) -> Path:
    """Return the canonical on-disk path for ``sha`` under ``persona_dir``.

    Does not check existence — use :func:`read_image_bytes` for that.
    """
    _validate_sha(sha)
    ext = media_type_to_ext(media_type)
    return persona_dir / "images" / f"{sha}.{ext}"


def save_image_bytes(
    persona_dir: Path,
    data: bytes,
    media_type: str,
) -> ImageRecord:
    """Save ``data`` content-addressably under ``persona_dir/images/``.

    Atomic through :func:`brain.utils.atomic_write.save_blob_once`. If the target
    already exists and its bytes hash to its name (deduplication), no write is
    performed and the existing record is returned; an existing target whose bytes
    do not is moved aside and replaced (:mod:`brain.health.blob_repair`, #838 9.2).

    Raises
    ------
    ValueError
        If ``media_type`` is not in the supported set.
    """
    if media_type not in _ALLOWED_MEDIA_TYPES:
        raise ValueError(
            f"unsupported media_type {media_type!r}; must be one of {sorted(_ALLOWED_MEDIA_TYPES)}"
        )
    # Defense in depth: the bridge /upload endpoint already sniffs at the
    # network boundary, but library callers (migration tools, internal
    # workers, tests) shouldn't be trusted to honour the contract. If the
    # bytes don't match a known signature — or don't match the declared
    # media_type — refuse before writing anything to disk.
    sniffed = sniff_media_type(data)
    if sniffed is None:
        raise ValueError(
            "image bytes match no supported signature; "
            "expected one of PNG, JPEG, WebP, GIF magic bytes"
        )
    if sniffed != media_type:
        raise ValueError(f"declared media_type {media_type!r} but bytes' signature is {sniffed!r}")
    sha = compute_sha(data)
    target = image_path(persona_dir, sha, media_type)
    # The shared content-addressed blob writer: dedup by name (the sha is the name, an existing target is checked against it), a
    # unique temp per writer so identical concurrent uploads cannot clobber each other, fsync, a retried atomic replace, and a
    # final-state check when a concurrent writer wins the race (b557882d).
    save_blob_checked(persona_dir, target, data)
    return ImageRecord(sha=sha, media_type=media_type, size_bytes=len(data))


# Magic-byte signatures for the four allowed image types. Trusting the
# multipart `Content-Type` header alone lets a local client store
# arbitrary bytes under an image extension; sniffing closes that gap.
_IMAGE_MAGIC_BYTES: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)


def sniff_media_type(data: bytes) -> str | None:
    """Return the inferred media_type for ``data`` or None if unknown.

    Recognises PNG, JPEG, GIF, and WebP (the four allowed types).
    Unknown/corrupt bytes return None — the caller should treat that as
    "reject this upload at the boundary."
    """
    for prefix, media_type in _IMAGE_MAGIC_BYTES:
        if data.startswith(prefix):
            return media_type
    # WebP: 'RIFF' + 4 size bytes + 'WEBP'
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


_EXT_TO_MEDIA_TYPE = {ext: mt for mt, ext in _MEDIA_TYPE_TO_EXT.items()}
_IMAGE_BLOB_SUFFIXES = frozenset(f".{ext}" for ext in _MEDIA_TYPE_TO_EXT.values())


def image_blob_sha(name: str) -> str | None:
    """The sha a stored image's file name carries (``<64 hex>.<png|jpg|webp|gif>``, the names this module writes), else None."""
    sha = name_sha(Path(name))
    return sha if sha is not None and name[len(sha) :] in _IMAGE_BLOB_SUFFIXES else None


def media_type_for_sha(persona_dir: Path, sha: str) -> str:
    """Look up the on-disk file for ``sha`` and return its media_type.

    Walks the allowed extensions; first match wins. Useful when a caller
    only has the sha (e.g. from a chat request body) and needs to
    construct an ImageBlock without round-tripping the media_type.

    Raises
    ------
    ValueError
        If ``sha`` is malformed.
    FileNotFoundError
        If no file exists for the sha under any allowed extension.
    """
    _validate_sha(sha)
    images_dir = persona_dir / "images"
    for ext, media_type in _EXT_TO_MEDIA_TYPE.items():
        if (images_dir / f"{sha}.{ext}").exists():
            return media_type
    raise FileNotFoundError(f"no image found for sha {sha} in {images_dir}")


def read_image_bytes(persona_dir: Path, sha: str, media_type: str) -> bytes:
    """Read image bytes for ``sha`` from ``persona_dir/images/``.

    The bytes are hashed against the name (one hash of one file). A damaged image is moved aside and reported
    (:mod:`brain.health.blob_repair`, #838 9.2) and, when the uploads backup holds it, put back and returned. Without a copy it
    raises ``FileNotFoundError`` like a missing one, so a later read does not hash it again.

    Raises
    ------
    ValueError
        If ``sha`` is malformed or ``media_type`` is unsupported.
    FileNotFoundError
        If the file does not exist on disk, or its bytes do not match its name.
    OSError
        If the file exists and cannot be read (also reported as an I/O fault, throttled).
    """
    target = image_path(persona_dir, sha, media_type)
    if not target.exists():
        raise FileNotFoundError(f"no image at {target}")
    try:
        data, checked = read_blob_bytes(target)
    except FileNotFoundError:
        raise FileNotFoundError(f"no image at {target}") from None
    except OSError as exc:
        report_io_fault(persona_dir, target, exc)
        raise
    if checked.state is not BlobState.OK:
        move_damaged_blob_aside(persona_dir, target, checked)
        try:
            data, checked = read_blob_bytes(target)  # put back from the uploads backup, when it holds it
        except FileNotFoundError:
            checked = BlobCheck(BlobState.MISSING)
        if checked.state is not BlobState.OK:
            raise FileNotFoundError(f"the image at {target} does not match its name")
    return data
