"""#838 step 17 (spec 9.2, A-29, 16 notes): the ``read_file`` tool over this persona's stored blobs (``files/<sha>``, ``images/<sha>.<ext>``).

A stored blob is hashed against its name as the tool reads it (text: through the stream the loop already reads, no extra read; image and
PDF: the bytes already read), a mismatch is moved aside, reported and refused with none of its content, and a file that is not a
stored blob is never hashed. Synthetic personas under ``tmp_path`` only; ``KINDLED_HOME`` is set by the fixture, never together with
``tests.home_support.home_is_tmp_path``.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import pytest

import brain.tools.impls.read_file as rf
from brain import dev_constants, file_store, images
from brain.health import blob_repair
from brain.tools.impls import _read_cache
from brain.utils import log_throttle
from tests.unit.brain.tools.test_read_file_pdf import _make_pdf

PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 8
TEXT = "".join(f"line {i}\n" for i in range(50)).encode()
ZIPLIKE = b"PK\x03\x04" + bytes(range(128, 256)) * 3  # not UTF-8
LOG_NAME = dev_constants.HEARTBEAT_LOG_NAME
MOVED = rf._DAMAGED_BLOB_MOVED
KEPT = rf._DAMAGED_BLOB_KEPT


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(log_throttle, "_last", {})
    _read_cache.reset()
    yield
    _read_cache.reset()


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    folder = tmp_path / "home"
    (folder / "personas" / "Nell").mkdir(parents=True)
    monkeypatch.setenv("KINDLED_HOME", str(folder))
    return folder


@pytest.fixture
def persona(home) -> Path:
    return home / "personas" / "Nell"


def _file(persona: Path, data: bytes) -> Path:
    return file_store.file_path(persona, file_store.save_file_bytes(persona, data).sha)


def _image(persona: Path, data: bytes = PNG) -> Path:
    rec = images.save_image_bytes(persona, data, "image/png")
    return persona / "images" / f"{rec.sha}.png"


def _flip(data: bytes, at: int = 100) -> bytes:
    return data[:at] + bytes([data[at] ^ 0x01]) + data[at + 1 :]


def _rows(persona: Path) -> list[dict]:
    log = persona / LOG_NAME
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


def _kept(persona: Path) -> dict[str, bytes]:
    root = persona / dev_constants.DAMAGED_FILES_DIRNAME
    return {p.relative_to(root).as_posix().split("/", 1)[1]: p.read_bytes() for p in root.rglob("*") if p.is_file()} if root.exists() else {}


def _read(persona: Path, path: Path, **kw) -> dict:
    return rf.read_file(str(path), persona_dir=persona, **kw)


def _without_path(out: dict) -> dict:
    return {k: v for k, v in out.items() if k != "path"}


# ---- text branch -------------------------------------------------------------------------------------------------------------


def test_c4_a_good_stored_text_file_reads_exactly_as_a_plain_file_does(persona, tmp_path):
    blob = _file(persona, TEXT)
    plain = tmp_path / "plain.txt"
    plain.write_bytes(TEXT)
    for kw in ({}, {"max_lines": 5}, {"offset": 10, "max_lines": 5}):
        _read_cache.reset()
        stored = _without_path(_read(persona, blob, **kw))
        _read_cache.reset()
        assert stored == _without_path(_read(persona, plain, **kw))
    assert _rows(persona) == [] and blob.read_bytes() == TEXT


def test_c4_the_text_branch_opens_the_blob_once_and_reads_it_no_further_than_the_loop_does(persona, monkeypatch):
    blob = _file(persona, TEXT)
    opens: list[Path] = []
    total = [0]
    real_open = file_store.open_read

    class Spy:
        def __init__(self, fh):
            self._fh = fh

        def read(self, n=-1):
            chunk = self._fh.read(n)
            total[0] += len(chunk)
            return chunk

        def __getattr__(self, name):
            return getattr(self._fh, name)

    def spy_open(path):
        opens.append(Path(path))
        return Spy(real_open(path))

    monkeypatch.setattr(file_store, "open_read", spy_open)
    monkeypatch.setattr(blob_repair, "check_blob", lambda *a: pytest.fail("no separate pass over the file"))
    monkeypatch.setattr(blob_repair, "read_blob_bytes", lambda *a: pytest.fail("no separate read of the file"))
    out = _read(persona, blob)
    assert out["total_lines"] == 50
    assert opens == [blob.resolve()] and total[0] == len(TEXT)


def test_c4_a_damaged_utf8_stored_file_is_refused_with_none_of_its_content_and_moved_aside(persona):
    blob = _file(persona, TEXT)
    damaged = TEXT.replace(b"line 7\n", b"line X\n")
    blob.write_bytes(damaged)
    out = _read(persona, blob)
    assert out == {"error": MOVED}  # the whole answer: none of the file's own text came back
    assert not blob.exists() and _kept(persona) == {f"files/{blob.name}": damaged}
    rows = _rows(persona)
    assert len(rows) == 1 and rows[0]["anomalies"][0]["action"] == "blob_moved_aside"
    again = _read(persona, blob)  # a second call finds a missing file: the ordinary error, no second row
    assert again["error"].startswith("not a readable file") and len(_rows(persona)) == 1


def test_c14_the_refusal_says_what_was_wrong_in_plain_words_with_no_dash():
    for text in (MOVED, KEPT):
        assert "no longer match its name" in text and "damaged" in text and "not shown" in text
        assert "—" not in text and "–" not in text and " - " not in text
    assert "set aside" in MOVED and "could not be set aside" in KEPT


def test_c4_a_good_non_utf8_stored_file_still_gets_the_binary_note(persona):
    blob = _file(persona, ZIPLIKE)
    out = _read(persona, blob)
    assert "binary file" in out["note"] and "error" not in out
    assert blob.read_bytes() == ZIPLIKE and _rows(persona) == []


def test_c4_a_damaged_non_utf8_stored_file_is_decided_before_the_binary_note(persona):
    blob = _file(persona, ZIPLIKE)
    damaged = _flip(ZIPLIKE, 200)
    blob.write_bytes(damaged)
    assert _read(persona, blob) == {"error": MOVED}
    assert _kept(persona) == {f"files/{blob.name}": damaged}


def test_c4_a_stored_image_with_a_damaged_header_lands_in_the_text_branch_and_is_still_judged(persona):
    blob = _image(persona)
    damaged = _flip(PNG, 1)  # the magic bytes: the sniff no longer sees a PNG
    blob.write_bytes(damaged)
    assert _read(persona, blob) == {"error": MOVED}
    assert _kept(persona) == {f"images/{blob.name}": damaged}


def test_c4_a_stored_image_the_setting_does_not_open_is_judged_in_the_text_branch(persona, monkeypatch):
    monkeypatch.setattr(rf, "_image_types", lambda: [])
    good = _image(persona)
    assert "binary file" in _read(persona, good)["note"]
    blob = _image(persona, PNG + b"2")
    damaged = _flip(PNG + b"2", 500)
    blob.write_bytes(damaged)
    assert _read(persona, blob) == {"error": MOVED}


def test_c4_a_read_error_while_the_rest_of_a_non_utf8_blob_is_read_is_a_read_failure_not_damage(persona, monkeypatch):
    blob = _file(persona, ZIPLIKE + b"x" * 200_000)
    real_open = file_store.open_read

    class Dies:
        def __init__(self, fh):
            self._fh, self._reads = fh, 0

        def read(self, n=-1):
            self._reads += 1
            if self._reads > 1:
                raise OSError(5, "Input/output error")
            return self._fh.read(n)

        def __getattr__(self, name):
            return getattr(self._fh, name)

    monkeypatch.setattr(file_store, "open_read", lambda path: Dies(real_open(path)))
    out = _read(persona, blob)
    assert out["error"].startswith("read failed")
    assert blob.exists() and _rows(persona) == [] and _kept(persona) == {}


# ---- image and PDF branches ----------------------------------------------------------------------------------------------------


def test_c4_a_good_stored_image_is_returned_unchanged_and_is_not_stored_again(persona, monkeypatch):
    blob = _image(persona)
    monkeypatch.setattr(rf, "save_image_bytes", lambda *a, **k: pytest.fail("a stored image is not stored again"))
    out = _read(persona, blob)
    sha = hashlib.sha256(PNG).hexdigest()
    assert out["image"]["media_type"] == "image/png" and out["image"]["size_bytes"] == len(PNG)
    assert out["stored_image"] == {"sha": sha, "media_type": "image/png", "rel_path": f"images/{sha}.png"}
    assert _rows(persona) == []


def test_c4_an_image_outside_the_store_is_still_stored_as_before(persona, tmp_path):
    plain = tmp_path / "photo.png"
    plain.write_bytes(PNG)
    out = _read(persona, plain)
    sha = hashlib.sha256(PNG).hexdigest()
    assert out["stored_image"]["rel_path"] == f"images/{sha}.png" and (persona / "images" / f"{sha}.png").read_bytes() == PNG


def test_c4_a_stored_image_stored_under_files_is_still_copied_into_the_image_store(persona):
    blob = _file(persona, PNG)  # an image uploaded as a plain file: files/<sha>, no extension
    out = _read(persona, blob)
    sha = hashlib.sha256(PNG).hexdigest()
    assert out["stored_image"]["rel_path"] == f"images/{sha}.png"
    assert (persona / "images" / f"{sha}.png").read_bytes() == PNG and _rows(persona) == []


def test_c4_a_damaged_stored_image_is_refused_and_moved_aside(persona):
    blob = _image(persona)
    damaged = _flip(PNG, 500)  # the magic bytes survive: this is the image branch
    blob.write_bytes(damaged)
    out = _read(persona, blob)
    assert out == {"error": MOVED}
    assert _kept(persona) == {f"images/{blob.name}": damaged} and not blob.exists()


def test_c4_a_good_stored_pdf_reads_once_through_the_checked_bytes(persona, monkeypatch):
    import pypdf

    pdf = _make_pdf(["Hello PDF world"])
    blob = _file(persona, pdf)
    given: list[type] = []
    real_reader = pypdf.PdfReader
    monkeypatch.setattr(pypdf, "PdfReader", lambda source, *a, **k: (given.append(type(source)), real_reader(source, *a, **k))[1])
    out = _read(persona, blob)
    assert "Hello PDF world" in out["content"] and out["pages"] == 1
    assert given == [io.BytesIO]  # the PDF was read once, hashed, and handed over as bytes: pypdf never reopens the path
    given.clear()
    plain = persona.parent.parent.parent / "plain.pdf"  # beside the data home, outside every persona
    plain.write_bytes(pdf)
    assert "Hello PDF world" in _read(persona, plain)["content"]
    assert given == [str]  # a PDF outside the store is read from its path as before


def test_c4_a_damaged_stored_pdf_is_refused_and_moved_aside(persona):
    pdf = _make_pdf(["Hello PDF world"])
    blob = _file(persona, pdf)
    damaged = pdf.replace(b"Hello PDF world", b"Hello PDF WORLD")
    assert len(damaged) == len(pdf)
    blob.write_bytes(damaged)
    assert _read(persona, blob) == {"error": MOVED}
    assert _kept(persona) == {f"files/{blob.name}": damaged}


def test_c4_a_pdf_outside_the_store_is_read_from_its_path_and_never_hashed(persona, tmp_path, monkeypatch):
    monkeypatch.setattr(blob_repair, "_judge", lambda *a: pytest.fail("a plain file is never hashed"))
    f = tmp_path / "doc.pdf"
    f.write_bytes(_make_pdf(["Plain"]))
    assert "Plain" in _read(persona, f)["content"]


# ---- what is a stored blob ------------------------------------------------------------------------------------------------------


def test_c4_only_this_personas_exact_blob_shapes_are_hashed(persona, tmp_path, monkeypatch):
    monkeypatch.setattr(blob_repair, "_judge", lambda *a: pytest.fail("not a stored blob: must never be hashed"))
    sha = hashlib.sha256(b"whatever").hexdigest()
    (persona / "files").mkdir(exist_ok=True)
    (persona / "images").mkdir(exist_ok=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    not_blobs = [
        persona / "files" / f"{sha}.txt",  # an extension in files/
        persona / "files" / f"{sha}.lock",
        persona / "files" / "notes.txt",  # a normal name in files/
        persona / "images" / sha,  # no extension in images/
        persona / "images" / f"{sha}.txt",  # an extension no image has
        elsewhere / sha,  # a blob name outside this persona
        persona / f"{sha}",  # the persona root
    ]
    for p in not_blobs:
        p.write_bytes(b"plain text, not the content of its name\n")
        assert file_store.stored_blob_sha(persona, p) is None
        assert _read(persona, p)["content"] == "plain text, not the content of its name\n"
    assert _rows(persona) == []


def test_c4_a_blob_is_recognised_by_file_identity_through_a_symlinked_persona_folder(persona, tmp_path):
    blob = _file(persona, TEXT)
    link = tmp_path / "link_to_persona"
    try:
        link.symlink_to(persona, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not available here")
    assert file_store.stored_blob_sha(link, link / "files" / blob.name) == blob.name
    assert file_store.stored_blob_sha(persona, link / "files" / blob.name) == blob.name


def test_c4_a_files_folder_that_is_a_symlink_out_of_the_persona_is_refused_when_damaged_and_never_moved(persona, tmp_path, caplog):
    outside = tmp_path / "outside_files"
    outside.mkdir()
    try:
        (persona / "files").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not available here")
    data = b"file bytes\n"
    blob = outside / hashlib.sha256(data).hexdigest()
    blob.write_bytes(_flip(data * 4, 3)[: len(data)])  # not the content its name says
    assert file_store.stored_blob_sha(persona, blob) == blob.name  # recognised by identity...
    with caplog.at_level("WARNING"):
        out = _read(persona, persona / "files" / blob.name)
    assert out == {"error": KEPT}  # ...refused, but the root decision (by spelling) does not hold it: left where it is
    assert blob.exists() and _rows(persona) == [] and _kept(persona) == {}
    assert any("left where it is" in r.getMessage() for r in caplog.records)


def test_c4_a_persona_folder_spelled_in_another_case_still_identifies_its_blobs(persona):
    swapped = persona.with_name(persona.name.swapcase())
    if not swapped.exists():
        pytest.skip("this volume is case-sensitive: a differently spelled folder is a different folder")
    blob = _file(persona, TEXT)
    assert file_store.stored_blob_sha(swapped, blob) == blob.name


@pytest.mark.skipif(os.name == "nt", reason="Windows has no POSIX permission bits to keep")
def test_c4_the_move_keeps_the_mode_of_the_damaged_blob(persona):
    blob = _file(persona, TEXT)
    blob.write_bytes(TEXT + b"x")
    blob.chmod(0o640)
    assert _read(persona, blob) == {"error": MOVED}
    kept = next((persona / dev_constants.DAMAGED_FILES_DIRNAME).rglob(blob.name))
    assert kept.stat().st_mode & 0o777 == 0o640
