"""A real SQLite row whose text is not valid UTF-8, for tests that its text stays out of the logs (#930)."""

from __future__ import annotations

import sqlite3

SECRET = "zqsecret"
# Quotes, several kinds of line break, and lines that look like a traceback's: nothing in the message says where the text ends.
DAMAGED = b"zqsecret 'one' and \"two\"\nTraceback (most recent call last):\n  File \"zqsecret\", line 1\r\n\x0c| zqsecret' \xff\nzqsecret"


def select_damaged(raw: bytes = DAMAGED, column: str = "content") -> None:
    """Read such a row through the real driver, which raises ``sqlite3.OperationalError`` quoting the text."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE memories (content TEXT)")
        conn.execute("INSERT INTO memories VALUES (CAST(? AS TEXT))", (raw,))
        conn.execute(f"SELECT content AS {column} FROM memories").fetchall()
    finally:
        conn.close()
    raise AssertionError("the damaged row was read without an error")


def damaged_error(raw: bytes = DAMAGED, column: str = "content") -> sqlite3.OperationalError:
    try:
        select_damaged(raw, column)
    except sqlite3.OperationalError as exc:
        assert raw is not DAMAGED or str(exc).endswith("zqsecret'"), str(exc)  # the whole text is in the message
        return exc
    raise AssertionError
