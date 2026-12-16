"""Tests for brain.images — sha-addressable image storage helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from brain.images import (
    ImageRecord,
    compute_sha,
    image_blob_sha,
    image_path,
    media_type_to_ext,
    read_image_bytes,
    save_image_bytes,
)

# A minimal 1x1 transparent PNG. Plenty for round-trip tests.
_TINY_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c63606060600000000400015e36b8c80000000049454e44ae426082"
)
_TINY_PNG_SHA = hashlib.sha256(_TINY_PNG).hexdigest()


# ---------------------------------------------------------------------------
# compute_sha
# ---------------------------------------------------------------------------


def test_compute_sha_returns_64_hex() -> None:
    sha = compute_sha(_TINY_PNG)
    assert len(sha) == 64
    assert all(c in "0123456789abcdef" for c in sha)


def test_compute_sha_is_deterministic() -> None:
    assert compute_sha(_TINY_PNG) == compute_sha(_TINY_PNG)


def test_compute_sha_distinct_for_distinct_bytes() -> None:
    assert compute_sha(b"a") != compute_sha(b"b")


# ---------------------------------------------------------------------------
# media_type_to_ext
# ---------------------------------------------------------------------------


def test_media_type_to_ext_png() -> None:
    assert media_type_to_ext("image/png") == "png"


def test_media_type_to_ext_jpeg() -> None:
    assert media_type_to_ext("image/jpeg") == "jpg"


def test_media_type_to_ext_webp() -> None:
    assert media_type_to_ext("image/webp") == "webp"


def test_media_type_to_ext_gif() -> None:
    assert media_type_to_ext("image/gif") == "gif"


def test_media_type_to_ext_unknown_raises() -> None:
    with pytest.raises(ValueError, match="media_type"):
        media_type_to_ext("application/pdf")


# ---------------------------------------------------------------------------
# image_path
# ---------------------------------------------------------------------------


def test_image_path_uses_persona_dir(tmp_path: Path) -> None:
    p = image_path(tmp_path, _TINY_PNG_SHA, "image/png")
    assert p == tmp_path / "images" / f"{_TINY_PNG_SHA}.png"


def test_image_path_validates_sha(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="image_sha"):
        image_path(tmp_path, "../etc/passwd", "image/png")


def test_image_path_rejects_short_sha(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="image_sha"):
        image_path(tmp_path, "a" * 63, "image/png")


# ---------------------------------------------------------------------------
# save_image_bytes
# ---------------------------------------------------------------------------


def test_save_image_bytes_returns_record(tmp_path: Path) -> None:
    record = save_image_bytes(tmp_path, _TINY_PNG, "image/png")
    assert isinstance(record, ImageRecord)
    assert record.sha == _TINY_PNG_SHA
    assert record.media_type == "image/png"
    assert record.size_bytes == len(_TINY_PNG)


def test_save_image_bytes_writes_file(tmp_path: Path) -> None:
    record = save_image_bytes(tmp_path, _TINY_PNG, "image/png")
    target = tmp_path / "images" / f"{record.sha}.png"
    assert target.exists()
    assert target.read_bytes() == _TINY_PNG


def test_save_image_bytes_creates_images_dir(tmp_path: Path) -> None:
    save_image_bytes(tmp_path, _TINY_PNG, "image/png")
    assert (tmp_path / "images").is_dir()


def test_save_image_bytes_dedupes_identical_content(tmp_path: Path) -> None:
    """Same bytes saved twice — single file, single sha, no .new residue."""
    r1 = save_image_bytes(tmp_path, _TINY_PNG, "image/png")
    r2 = save_image_bytes(tmp_path, _TINY_PNG, "image/png")
    assert r1.sha == r2.sha
    files = list((tmp_path / "images").iterdir())
    assert len(files) == 1
    assert all(not f.name.endswith(".new") for f in files)


def test_save_image_bytes_distinct_content_distinct_files(tmp_path: Path) -> None:
    # Use two valid-signature PNGs with different trailing bytes so the sha
    # differs but the magic-byte sniff in save_image_bytes still passes.
    png_a = _TINY_PNG
    png_b = _TINY_PNG[:-4] + b"\x00\x00\x00\x00"
    save_image_bytes(tmp_path, png_a, "image/png")
    save_image_bytes(tmp_path, png_b, "image/png")
    files = list((tmp_path / "images").iterdir())
    assert len(files) == 2


def test_save_image_bytes_rejects_unsupported_media_type(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="media_type"):
        save_image_bytes(tmp_path, _TINY_PNG, "application/pdf")


def test_save_image_bytes_rejects_mismatched_bytes(tmp_path: Path) -> None:
    """Declared media_type must match the magic-byte signature.

    Defense in depth — the bridge /upload endpoint already sniffs at the
    boundary, but library callers (migration scripts, internal workers)
    shouldn't be able to write bytes whose signature contradicts the
    extension they'll be stored under.
    """
    gif_bytes = b"GIF89a" + b"\x00" * 20
    with pytest.raises(ValueError, match="signature|magic|bytes"):
        save_image_bytes(tmp_path, gif_bytes, "image/png")


def test_save_image_bytes_rejects_unrecognized_bytes(tmp_path: Path) -> None:
    """Bytes that match no known image signature are refused."""
    with pytest.raises(ValueError, match="signature|magic|bytes"):
        save_image_bytes(tmp_path, b"not an image at all", "image/png")


def test_save_image_bytes_no_new_residue_on_success(tmp_path: Path) -> None:
    save_image_bytes(tmp_path, _TINY_PNG, "image/png")
    new_files = list((tmp_path / "images").glob("*.new"))
    assert new_files == []


# ---------------------------------------------------------------------------
# read_image_bytes
# ---------------------------------------------------------------------------


def test_read_image_bytes_round_trip(tmp_path: Path) -> None:
    record = save_image_bytes(tmp_path, _TINY_PNG, "image/png")
    out = read_image_bytes(tmp_path, record.sha, record.media_type)
    assert out == _TINY_PNG


def test_read_image_bytes_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_image_bytes(tmp_path, _TINY_PNG_SHA, "image/png")


def test_read_image_bytes_validates_sha(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="image_sha"):
        read_image_bytes(tmp_path, "../escape", "image/png")


def test_read_image_bytes_refuses_bytes_that_do_not_match_the_name(tmp_path: Path) -> None:
    """#838 9.2: a damaged stored image reads as a missing one (the full cases are in test_blob_repair_838.py)."""
    rec = save_image_bytes(tmp_path, _TINY_PNG, "image/png")
    (tmp_path / "images" / f"{rec.sha}.png").write_bytes(_TINY_PNG + b"!")
    with pytest.raises(FileNotFoundError):
        read_image_bytes(tmp_path, rec.sha, "image/png")


@pytest.mark.parametrize(
    ("name", "sha"),
    [
        (f"{_TINY_PNG_SHA}.png", _TINY_PNG_SHA),
        (f"{_TINY_PNG_SHA}.jpg", _TINY_PNG_SHA),
        (f"{_TINY_PNG_SHA}.webp", _TINY_PNG_SHA),
        (f"{_TINY_PNG_SHA}.gif", _TINY_PNG_SHA),
        (f"{_TINY_PNG_SHA}.txt", None),
        (f"{_TINY_PNG_SHA}.jpeg", None),
        (_TINY_PNG_SHA, None),
        (f"{_TINY_PNG_SHA.upper()}.png", None),
        (f"{_TINY_PNG_SHA[:-1]}.png", None),
    ],
    ids=["png", "jpg", "webp", "gif", "txt", "jpeg", "no-ext", "upper", "short"],
)
def test_image_blob_sha_reads_exactly_the_names_this_module_writes(name: str, sha: str | None) -> None:
    assert image_blob_sha(name) == sha


# ---------------------------------------------------------------------------
# media_type_for_sha
# ---------------------------------------------------------------------------


def test_media_type_for_sha_finds_png(tmp_path):
    from brain.images import media_type_for_sha, save_image_bytes

    save_image_bytes(tmp_path, _TINY_PNG, "image/png")
    assert media_type_for_sha(tmp_path, _TINY_PNG_SHA) == "image/png"


def test_media_type_for_sha_missing_raises(tmp_path):
    from brain.images import media_type_for_sha

    with pytest.raises(FileNotFoundError):
        media_type_for_sha(tmp_path, _TINY_PNG_SHA)


def test_media_type_for_sha_validates_sha(tmp_path):
    from brain.images import media_type_for_sha

    with pytest.raises(ValueError, match="image_sha"):
        media_type_for_sha(tmp_path, "../escape")


# ---------------------------------------------------------------------------
# sniff_media_type — magic-byte detection
# ---------------------------------------------------------------------------


def test_sniff_media_type_png():
    from brain.images import sniff_media_type

    assert sniff_media_type(_TINY_PNG) == "image/png"


def test_sniff_media_type_jpeg():
    from brain.images import sniff_media_type

    # Minimal JPEG SOI marker.
    assert sniff_media_type(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00") == "image/jpeg"


def test_sniff_media_type_gif87():
    from brain.images import sniff_media_type

    assert sniff_media_type(b"GIF87a\x01\x00\x01\x00") == "image/gif"


def test_sniff_media_type_gif89():
    from brain.images import sniff_media_type

    assert sniff_media_type(b"GIF89a\x01\x00\x01\x00") == "image/gif"


def test_sniff_media_type_webp():
    from brain.images import sniff_media_type

    # 'RIFF' + size + 'WEBP'
    assert sniff_media_type(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "image/webp"


def test_sniff_media_type_unknown_returns_none():
    from brain.images import sniff_media_type

    assert sniff_media_type(b"%PDF-1.7\n") is None
    assert sniff_media_type(b"not an image at all") is None
    assert sniff_media_type(b"") is None
