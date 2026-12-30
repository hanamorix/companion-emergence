# Shared utilities

The helpers that any part of `brain/` may call, so the existing function for a job can be found without searching the whole codebase. One row per function: its name, where it is, and what it is for. Classes are marked `(class)`.

Maintained by hand: a PR that adds, moves or removes a shared function, or changes what one is for, updates this list in the same PR. Line numbers were last refreshed by the shared file accessors change (#643) and drift as files change; the path and name are what to search for.

New code uses these instead of writing its own copy. Where none fits, extend the shared one rather than working around it.

## File access: JSON and JSONL

Use these for every JSON/JSONL read or write; do not call json.load/open/os.replace directly.

### `brain/health/json_io.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `Recovery` (class) | brain/health/json_io.py:155 | Enum of what a JSON read does with a bad file: DEFAULT (use the default), CONTENT (default for bad content, raise on I/O faults), RAISE, RESTORE (from the .bak chain), HEAL (restore and record an anomaly). |
| `JsonFileError` (class) | brain/health/json_io.py:167 | Exception for an unusable JSON file; `.kind` is missing, io, empty, malformed, encoding, shape, schema or line; is both an OSError and a ValueError. |
| `JsonFileNotFound` (class) | brain/health/json_io.py:195 | The `kind == "missing"` JsonFileError; also a FileNotFoundError. |
| `JsonRead` (class) | brain/health/json_io.py:204 | Result record of read_json_result: `data`, `outcome` (ok, missing, defaulted, restored, reset), `kind` and any `anomaly`. |
| `read_json` | brain/health/json_io.py:273 | Read a whole JSON file under a Recovery policy (default factory, expected type, validator, fallback files, and `persona_dir=` the persona folder that holds the file) and return its data. |
| `read_key` | brain/health/json_io.py | The private-key read under the one heal: a damaged key is kept aside owner-only and replaced by its other copy, a missing one restored from it, the other copy stays; used by `kindled_link/identity.py` (#838 9.3). |
| `read_json_result` | brain/health/json_io.py:293 | Same read as read_json but returns a JsonRead, so the caller can see whether the file was missing, defaulted or restored; with `persona_dir=` a heal keeps the damaged bytes under `damaged_files/<stamp>/` and writes a row of the persona's alarm log. |
| `write_json` | brain/health/json_io.py:766 | Atomically write data as JSON: strict encoding (no NaN), optional .bak1..N chain, file mode, read-back verify, create-only, and log-instead-of-raise; returns True if written. |
| `encode_jsonl` | brain/health/json_io.py:884 | The one JSONL encoder: dict records to ASCII lines (newline terminated) as bytes; raises before anything is written. |
| `parse_jsonl` | brain/health/json_io.py:912 | Parse JSONL text or bytes already in memory, skipping bad lines (or raising when strict); a line the JSON parser cannot load stops the read. |
| `iter_jsonl` | brain/health/json_io.py:942 | Yield the dict records of a JSONL file (.gz by suffix), skipping bad lines with a warning (a line the JSON parser cannot load stops the read); a missing file yields nothing. |
| `read_jsonl` | brain/health/json_io.py:977 | iter_jsonl collected into a list. |
| `iter_jsonl_raw` | brain/health/json_io.py:983 | Like iter_jsonl but yields (line_text, record), for callers that must rewrite the lines exactly as read or still see unparsable lines. |
| `read_keeping_damaged` | brain/health/json_io.py | Read a JSONL file for a caller that then rewrites or empties it: each damaged line is kept aside first (a failure raises and nothing has changed); returns the good entries and whether any line was damaged. Takes the persona folder; the pending queue's reads go through it. |
| `keep_lines_aside` | brain/health/json_io.py | The keep-aside step itself: appends the damaged `(position, text)` lines (raw bytes, source file, position, time) to one file under `damaged_files/<stamp>/` of the persona folder, after `keep_aside_decision`, and writes the `kept_aside` alarm-log row; a failure raises `JsonFileError` kind io with a throttled failure row. |
| `read_jsonl_tail` | brain/health/json_io.py:1113 | Return the records on the last n non-blank lines, reading backwards in byte chunks so the I/O is bounded. |
| `iter_jsonl_reversed` | brain/health/json_io.py:1187 | Yield the dict records of a .jsonl file from the last line back, reading only as far back as the caller goes (for "the newest row that matches"); a bad line is skipped with a throttled warning naming its position from the end; a missing file yields nothing; a .gz path raises ValueError. |
| `append_jsonl` | brain/health/json_io.py:1247 | Append dict records as JSONL in one write under the file lock; starts with a newline if the file ends in a torn line; returns bytes written. |
| `write_jsonl` | brain/health/json_io.py:1314 | Atomically replace a JSONL file with the given records (same writer as write_json). |
| `write_jsonl_bytes` | brain/health/json_io.py | Atomically replace a JSONL file with bytes written exactly as given (lines kept as `iter_jsonl_raw` read them, valid UTF-8 or not); must end in a newline; takes the new file's permission bits (`mode`); raises on a fault with the file as it was. |
| `rewrite_jsonl_lines` | brain/health/json_io.py | Replace a JSONL file with the lines a caller kept (text as `iter_jsonl_raw` yields it, each plus a newline, original bytes back): keeps the file's permission bits, returns False and creates nothing for a file that is gone; the one rewrite of the JSONL pass and of the emotion engine's change-log repair (spec 4.1 step 2, 4.6). |
| `is_fail_closed_jsonl` | brain/utils/damaged_files.py | The one list of the JSONL files in which the JSONL pass leaves a line the parser cannot load in place (#646: their reader's abort is relied on); beside `is_skipped_dir_name`, the one list of folders the JSONL pass and the database walk skip. |
| `LineVerdict.unloadable` | brain/health/jsonl_reader.py | Whether a `classify_line` verdict is a line that is valid JSON the parser cannot load (over-long integer, nesting deeper than the parser accepts): the one test of the abort `_parse_lines` makes (#646) and of the lines the JSONL pass leaves in place in the fail-closed files. |
| `QUEUE_FILE_NAMES` | brain/memory/pending.py | The pending queue's four files at the persona root, one tuple: the JSONL pass skips each (the queue keeps its own damaged lines). |
| `read_jsonl_from` | brain/health/json_io.py:1079 | Read a JSONL file from a line position: skip the first `start_line` complete lines, return each later complete line as a `JsonlRecord` (line number, object or bad-line reason) and `end_line`, the position to pass next time; a torn last line is left for the next read. Streams the file line by line (one pass; only the returned records are held). |
| `JsonlRecord` (class) | brain/health/json_io.py:1059 | One line from read_jsonl_from: `line` (1-based), `data` (the object, or None for a bad line) and `reason` (why it is bad, never the line's content), and `text` (the line's content for a bad line only, so a caller can keep its bytes aside). |
| `JsonlRead` (class) | brain/health/json_io.py:1072 | Result of read_jsonl_from: `records` and `end_line` (the number of complete lines in the file). |

### `brain/health/jsonl_reader.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `JsonlLineError` (class) | brain/health/jsonl_reader.py:25 | ValueError for a bad line met in strict mode: carries `line` (1-based), `reason` and `path`; json_io turns it into `JsonFileError(kind="line")`. |
| `UnloadableJsonlLineError` (class) | brain/health/jsonl_reader.py:38 | ValueError (stable `code` "jsonl_unloadable_line", plus `path`, `line`, `reason`; `line` is None for `read_jsonl_tail` on a plain file, whose `reason` gives the position in the window of the last lines) that stops a read at a line the JSON parser cannot load (integer past the digit limit, nesting too deep); a known abort, see #646. |
| `classify_line` | brain/health/jsonl_reader.py:92 | The one place a JSONL line is judged: a usable object, a blank line, or a bad line (invalid UTF-8, unparsable JSON, not an object) with the reason; every JSONL reader calls it. |
| `LineVerdict` (class) | brain/health/jsonl_reader.py:65 | What classify_line returns: the line's text, its object, the kind of fault and a `reason` property. |
| `first_damaged_line` | brain/health/jsonl_reader.py | The first unparsable line (invalid UTF-8 or not JSON) of a JSONL file's bytes, or None; the shared save's check before a rotation. |

## File access: atomic writes, locks, TOML, SQLite

### `brain/utils/file_ops.py`

Use these for retried replace and delete, whole-file byte reads, folder listing and path checks; do not call `os.replace`, `unlink`, `os.listdir` or `os.stat` directly in new code. The retry schedule is `FILE_RETRY_ATTEMPTS`, `FILE_RETRY_SLEEP_S` and `FILE_READ_ATTEMPTS` in `brain/dev_constants.py`; the update overlay's folder rename passes its own (`OVERLAY_RENAME_ATTEMPTS`, `OVERLAY_RENAME_SLEEP_S`) to `retry_transient`.

| function | where (path:line) | what it is for |
|---|---|---|
| `retry_transient` | brain/utils/file_ops.py:32 | The one retry loop: call a function again after a Windows `PermissionError` (sharing violation) on a short growing sleep, and raise if it persists; `windows_only=True` makes one attempt elsewhere. |
| `stat_key` | brain/utils/file_ops.py:64 | The `(inode, mtime_ns, size)` triple a cache compares to see that a file has not changed; the one definition. |
| `handle_key` | brain/utils/file_ops.py | `stat_key` of the file an open handle holds, so the key of bytes just read compares with `stat_path(path).key` (used by `read_bytes_stat` and the blob check). |
| `read_bytes_stat` | brain/utils/file_ops.py:75 | Read a whole file and return its bytes with the stat key taken from the open handle; retries a Windows sharing violation. |
| `open_read` | brain/utils/file_ops.py:85 | Open a file for reading bytes (for a caller that streams it) with the read retry: a Windows sharing violation is retried, one attempt elsewhere; the caller closes it. |
| `safetensors_damage` | brain/utils/file_ops.py | What the safetensors library's own reader says is wrong with a file (header and size, nothing loaded), or None when it opens; the library is imported only when called, and any other error raises. |
| `write_bytes_at` | brain/utils/file_ops.py | Write bytes over a file in place at an offset (no temp file, no fsync), for a caller that owns the file, such as a working copy of a damaged database. |
| `replace_file` | brain/utils/file_ops.py:95 | `os.replace` of a file or folder with the transient-failure retry. |
| `delete_file` | brain/utils/file_ops.py:100 | Delete a file with the retry; a missing file is not an error, a failure that persists raises, a folder raises IsADirectoryError at once on every system (never retried). |
| `make_private` | brain/utils/file_ops.py | Best-effort owner-only mode (0o600) for a file that holds a secret; never raises; no effect on who may read it on Windows. |
| `delete_tree` | brain/utils/file_ops.py:121 | Delete a folder and its content with the retry; a missing folder is not an error; a file or a symbolic link is refused, never followed. |
| `is_link` | brain/utils/file_ops.py | Whether a path is itself a symbolic link (`stat_path` follows links). |
| `is_dangling_link` | brain/utils/file_ops.py | Whether a path is a symbolic link whose target is gone; nothing is written there just because a read found nothing (#838 B75). |
| `make_dirs` | brain/utils/file_ops.py | Make a folder and its missing parents if it is not there; a file in the way raises. |
| `is_writable` | brain/utils/file_ops.py | Whether this process may write a path (True when it is not there); for a caller that must know before SQLite opens a file read-only. |
| `list_dir` | brain/utils/file_ops.py:131 | The sorted names of the entries in a folder; a missing folder is `[]` and is not created. |
| `PathStat` (class) | brain/utils/file_ops.py:139 | One `os.stat` of a path: inode, mtime_ns, size, is_file, is_dir, and a `key` property equal to stat_key. |
| `stat_path` | brain/utils/file_ops.py:154 | One `os.stat` of a path as a PathStat, or None if the path is missing; any other OSError raises. The accessor for exists, size, file-or-folder, the permission bits (`mode`) and a cache's currency key. |

### `brain/utils/atomic_write.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `fsync_dir` | brain/utils/atomic_write.py:224 | fsync a directory so a new or renamed entry is durable; POSIX only, best effort, never fails a save. |
| `save_with_backup_text` | brain/utils/atomic_write.py:276 | Atomic raw-text save with a rotating .bak1..N chain; the live path always holds a complete file. A damaged current file is set aside under `persona_dir`'s `damaged_files/` instead of being rotated, so pass `persona_dir`. |
| `parse_json_bytes`, `decode_text`, `BadContentError` (class) | brain/utils/atomic_write.py | The parse-only tests of a damaged file: a JSON file's bytes to its value, a text file's bytes to text with no NUL; the error says which kind (`encoding`, `empty`, `malformed`). `json_io`'s readers and the save's check use them. |
| `save_bytes_atomic` | brain/utils/atomic_write.py:334 | Atomic raw-bytes save: unique temp in the same directory, optional mode and fsync, one retried replace; the .bak1..N chain of `save_with_backup_text` on request (`keep_backups`, `backup_count`, `backup_mode`), none by default. With a chain, pass `damage_of` (a check of the file's own kind) and `persona_dir`: a damaged current file is set aside instead of rotated. |
| `copy_synced` | brain/utils/atomic_write.py | Copy a file, fsynced, to the caller's own temp name, for a caller that then changes and publishes the copy; with `should_stop` it copies in pieces, and a stop between two removes the copy. |
| `save_blob_once` | brain/utils/atomic_write.py:368 | Write a content-addressed blob once; an existing target is skipped only when the required `on_existing(target)` check says its bytes hash to its name, and a concurrent writer of the same content is tolerated. Call it through `blob_repair.save_blob_checked` (used by images and file_store). |
| `move_aside` | brain/utils/damaged_files.py | The one mover into `damaged_files/<stamp>/`: one atomic rename of a damaged file (a corrupt backup, a damaged blob, a damaged database set via `sqlite_open.move_database_aside`) to `kept_aside_path`, a taken name gets `-<n>`; `flat=True` (queue files only) puts it at `damaged_files/<name>.<stamp>`; the caller has run `keep_aside_decision` first. |
| `queue_file_of` | brain/utils/damaged_files.py | The one reading of a set-aside queue file's name (`<name>.<stamp>[-n]`): `(queue file name, date)` or None; the take-ins and the clean-up use it. |
| `link_aside` | brain/utils/damaged_files.py | The one linker into `damaged_files/<stamp>/`: keeps a file's bytes by a hard link (a copy with times and mode where links are unsupported) WITHOUT moving it, so the live path is never absent; a taken name gets `-<n>`; `FileNotFoundError` for a vanished file. |
| `relative_to_persona` | brain/utils/damaged_files.py | A file's path relative to the persona folder (both resolved): the kept-aside path is built from it and report rows name a file by it (build answer B5 Q4). |
| `stamp_folders` | brain/utils/damaged_files.py | The dated folders of `damaged_files/` with their dates; queue files are not among them. |
| `kept_until` | brain/utils/damaged_files.py | The day a set-aside entry is deleted; with `folder=` the later of the name's date and the stamp folder's own (`folder_date`), which a database repair moves forward (build answer B66). |
| `database_is_held` | brain/health/unreadable.py | Whether a fault met on a database says that another program holds it, also where Windows gives a held file as "cannot open". |

### `brain/health/blob_repair.py`

A stored blob (`images/<sha256>.<ext>`, `files/<sha256>`) is damaged when the sha256 of its bytes no longer equals its name (#838 spec 9.2). One comparison, `_judge`; a damaged blob is moved aside (not linked), reported, and reads as missing afterwards.

| function | where (path:line) | what it is for |
|---|---|---|
| `check_blob` | brain/health/blob_repair.py | Stream a blob and judge it: OK, MISMATCH, MISSING or UNREADABLE (also an error in the middle of the read), with the stat key of the bytes judged. |
| `read_blob_bytes` | brain/health/blob_repair.py | The bytes of a blob and their verdict, for a caller that needs the bytes (`read_image_bytes`, the `read_file` tool). |
| `CheckedReader` (class) | brain/health/blob_repair.py | A binary handle that hashes what is read through it and raises `BlobDamagedError` at the end of a stored blob that does not match its name; `file_store.open_stored_file` hands it to the `read_file` tool. |
| `move_damaged_blob_aside` | brain/health/blob_repair.py | Keep a damaged blob aside for a persona folder (root decision first, a stat-key recheck, the shared mover, one `blob_moved_aside` row); True when its live path no longer holds the damaged bytes. |
| `save_blob_checked` | brain/health/blob_repair.py | `save_blob_once` with the existing-target check: the one wrapper `images` and `file_store` call. |

### `brain/utils/file_lock.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `file_lock` | brain/utils/file_lock.py:45 | Context manager: exclusive cross-process lock on the sidecar `<path>.lock`; blocks by default, or with `blocking=False` tries once and yields whether it got the lock. |
| `LockTimeoutError` (class) | brain/utils/file_lock.py:96 | TimeoutError raised by locked_within when another holder kept the lock for the whole wait. |
| `locked_within` | brain/utils/file_lock.py:101 | Context manager: hold the path lock, waiting at most `seconds`; on timeout raises LockTimeoutError and the body never runs. |

### `brain/utils/toml_io.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `TomlFileError` (class) | brain/utils/toml_io.py:49 | Exception for an unusable TOML file or value; `kind` is missing, io, damaged or unsupported, with line and column when known. |
| `TomlRead` (class) | brain/utils/toml_io.py:86 | Result record of read_toml_result: data (empty unless outcome is ok) plus outcome. |
| `parse_toml` | brain/utils/toml_io.py:134 | Parse TOML text; raises TomlFileError (damaged) with line and column when known. |
| `read_toml_result` | brain/utils/toml_io.py:165 | Read and parse a TOML file without ever raising; returns a TomlRead; retries a Windows sharing violation. |
| `read_toml` | brain/utils/toml_io.py:177 | Read and parse a TOML file; raises TomlFileError; a zero-byte file is `{}`. |
| `read_toml_cached` | brain/utils/toml_io.py:189 | read_toml that re-parses only when the file's mtime, size or inode changes; thread-safe; the returned dict is shared, treat as read only. |
| `dumps_value` | brain/utils/toml_io.py:240 | Render one TOML value (bool, int, float, str, list/tuple of those) on one line; anything else raises TomlFileError. |
| `flatten_toml` | brain/utils/toml_io.py:264 | Flatten nested tables and dotted keys into one dict of dotted keys; the shallowest spelling wins. |
| `same_value` | brain/utils/toml_io.py:287 | Type-strict equality for TOML values (1, 1.0 and True differ; NaN equals NaN; list equals tuple). |
| `write_toml_text` | brain/utils/toml_io.py:316 | Atomically replace a TOML file with bytes through save_bytes_atomic (no newline translation, BOM kept). |
| `TomlDocument` (class) | brain/utils/toml_io.py:496 | A TOML file held as lines so single entries can be edited in place without disturbing comments or the rest of the file; `to_bytes()` gives it back. |

### `brain/utils/sqlite_open.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `PrivateTextConnection` (class) | brain/utils/sqlite_open.py:153 | The `factory=` of every `sqlite3.connect` in the brain: the error for a text that is not valid UTF-8 leaves the text out. A test holds every call to it, and names the places that set a `text_factory` of their own. |
| `OpenProfile` (class) | brain/utils/sqlite_open.py:217 | Settings that differ per store: busy timeout, journal mode and WAL-failure policy, autocommit, read-only, and `record_changes` (change log and compare at open, #838 spec 8.4, 8.6). |
| `PAIR_DATABASES` | brain/utils/sqlite_open.py | `memories.db` and `hebbian.db`: recorded, compared, copied and restored together. |
| `unrecorded_transaction` | brain/utils/sqlite_open.py | One write transaction with no recording trigger and no change log, for a layout change whose filling is worked out from the rows themselves (#838 spec 8.4, the peak column). |
| `is_lock_error` | brain/utils/sqlite_open.py | True when a SQLite error says someone else held a database (busy or locked). |
| `DATABASE_FAULTS` | brain/health/integrity_retry.py | What a statement on a damaged or unusable database raises: `sqlite3.Error`, and `UnicodeDecodeError` when SQLite's error text is not UTF-8. Catch this, not `sqlite3.Error` alone, wherever an `except` decides about damage, reporting or repair (#838 step 23g). |
| `stored_counter` | brain/utils/sqlite_open.py | The change counter held in a database file, read with no write. |
| `clear_change_log` | brain/utils/sqlite_open.py | Delete a database's change-log rows up to the counter stored in its published copy (#838 spec 8.3); a failure is reported, never raised. |
| `close_on_error` | brain/utils/sqlite_open.py:102 | Context manager: if the body raises anything, close the sqlite connection and re-raise the same exception. |
| `check_integrity` | brain/utils/sqlite_open.py:121 | Run PRAGMA integrity_check (with transient-error retry) and raise BrainIntegrityError unless the result is ok; does not close the connection. |
| `DatabaseFile` (class) | brain/utils/sqlite_open.py:136 | What `database_file_state` found: `PRESENT`, `NEW` or `EMPTIED`. |
| `database_copy_path` | brain/utils/sqlite_open.py:144 | Where a database's copy is kept, `<name>.bak1`. |
| `database_older_copy_path` | brain/utils/sqlite_open.py | Where a database's older copy is kept, `<name>.bak2` (#838 B92). |
| `newest_copy_counter` | brain/utils/sqlite_open.py | The counter the pair record holds for `memories.db` or `hebbian.db`; None when the record does not name it (missing, empty or damaged). An unreadable record raises. |
| `database_file_state` | brain/utils/sqlite_open.py:151 | Look at a database by existence and size BEFORE anything connects: a missing or zero-byte file is damaged when its copy exists, new when it does not; an `OSError` is an I/O fault (#838 build answer B14). |
| `look_before_connect` | brain/utils/sqlite_open.py | Run before every connect to a database of the persona's own set: keeps a `-wal` beside an empty or missing one aside, treats an empty or missing one with a copy as damage, True when there is a file to read (#838 spec 8.1, 8.5). Another persona's folder is only looked at, with `database_file_state`. |
| `open_store_connection` | brain/utils/sqlite_open.py:164 | Open a SQLite file with the store's busy-timeout and WAL profile, optionally run the integrity check, then the store's own setup callback; on any failure close the connection and re-raise. |
| `reindex` | brain/utils/sqlite_open.py:198 | SQLite's own `REINDEX` on a connection, and `rebuild_search_index` for each FTS5 index: rebuilds every index from what it indexes (#838 spec 8.1, 8.7). On a failed check it runs only when no index holds an entry its table lacks. |
| `rebuild_search_index` | brain/utils/sqlite_open.py | Rebuild one FTS5 search index; the one rebuild statement, for `memories` and `works.db` (#838 spec 8.7). |
| `remove_database_files` | brain/utils/sqlite_open.py:207 | Delete a database file and its sidecars, each failure logged and none raised (cleanup of a copy that is not wanted). |
| `open_copy_source` | brain/utils/sqlite_open.py:217 | A read-only, autocommit connection to copy a database from: writes nothing, never creates a file, sets no pragma (#838 spec 8.3). |
| `check_database_file` | brain/utils/sqlite_open.py:224 | `check_integrity` on a database file (a finished copy, or read-only a live one), closing the connection; with `mends=` it first mends an index that is only wrong and checks again (#838 spec 8.7; in the live pair a damaged ordinary index is not mended while there is a verified copy). |
| `copy_database` | brain/utils/sqlite_open.py:230 | Copy the database a connection has open into a NEW file with `sqlite3.Connection.backup` (every page, WAL content included); the copy and nothing else: no integrity check, no publishing; a failed backup removes the file and re-raises (#838 spec 8.1, 8.3, 8.10). |
| `move_database_aside` | brain/utils/sqlite_open.py:257 | The one mover of a damaged database SET (file, `-journal`, `-wal`, `-shm`, the names in `dev_constants.DATABASE_SIDECAR_SUFFIXES`) into one stamp folder of `damaged_files/`: root decision first, rename or (when a replacement follows) hard link of the main file, one `kept_aside` row naming the live file by its persona-relative path; None when nothing was moved; `sidecars=` moves only those and leaves the main file (#838 spec 8.1, B3 Q3, B5 Q4). |

### `brain/utils/sqlite_program.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `bundled_sqlite3` | brain/utils/sqlite_program.py:13 | Path of the `sqlite3` command-line program the app ships beside its Python, or None when there is none. Never runs it. |

## File access: log files on disk

### `brain/health/log_rotation.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `rotate_rolling_size` | brain/health/log_rotation.py:97 | Once a log exceeds max_bytes, gzip it to `<log>.1.gz`, shift older archives up (keeping archive_keep), truncate the live log; returns the new archive path or None. |
| `archive_path` | brain/health/log_rotation.py:208 | The path of a rolling log's `.N.gz` archive (1 is the newest). |
| `year_archives` | brain/health/log_rotation.py:347 | The yearly archives `<stem>.<YYYY>.jsonl.gz` of a persona folder, oldest year first (anchored: `<archive>.bak1` is not one); `is_year_archive_name` (:342) is the same test for one name (#838 spec 9.1). |
| `read_year_archive` | brain/health/log_rotation.py:471 | The one read of a yearly archive: its good lines, a damaged archive repaired first (kept aside by hard link, rebuilt in one write from what reads plus the newest valid backup, bad lines kept aside); `repair=False` reads only for a dry run; `repair_year_archive` (:510) is the pass's step (#838 spec 9.1, A-28). |

### `brain/health/report.py`

The one writer of a persona's alarm log, `heartbeats.log.jsonl` (name: `dev_constants.HEARTBEAT_LOG_NAME`): a repair or a file that cannot be fixed is a row here; the alarm and the adaptive backup depth read it back. Use these; do not append to that log yourself.

| function | where (path:line) | what it is for |
|---|---|---|
| `report_row` | brain/health/report.py | Append one row to the alarm log at a given path through `append_jsonl`; with a `failure_key` a repeating failure is written once per interval per process; an illegal (kind, action) pair is warned about and written. |
| `report_anomaly` | brain/health/report.py | Write a `BrainAnomaly` as a row of a persona folder's alarm log; a repair passes no `failure_of`, a failure passes its file's path and is throttled per kind and file; never raises into a repair. |
| `report_io_fault` | brain/health/report.py | The one builder of the `io_fault` row of a file that could not be read or moved (throttled per file; the detail cut to json_io's anomaly cap; named by `path.name` or by the `file` the caller gives, a database by its persona-relative path); never raises. |
| `reporting_io_fault` | brain/health/report.py | Context manager around a plain read or write of a saved file: an `OSError` inside it is reported with `report_io_fault` and raised again (a missing file is not reported). |

### `brain/health/unreadable.py` and `brain/health/question_notice.py`

A file whose bytes cannot be read is noted in the question notice by whoever meets the fault and dealt with at the next look (a bridge start or a maintenance pass), by its class. A data-loss file is replaced only on a yes.

| function | where (path:line) | what it is for |
|---|---|---|
| `note`, `noted`, `forget`, `read`, `update` | brain/health/question_notice.py | The notice file of the window's questions: a reader notes, the looks settle. `json_io`'s readers and `report_io_fault` note already. A new question uses this file and the same request files. |
| `add_info`, `tell_repaired` | brain/health/question_notice.py | Tell the user something about one file until they close it; after an entry repair, say which of the user's settings changed (`USER_SETTINGS_FILES`). |
| `run_unreadable_pass`, `answer_requests`, `start_look` | brain/health/unreadable.py | One look at the noted files, the window's answers, and the look of a bridge start. |
| `classify`, `FileClass` (class) | brain/health/unreadable.py | The one list of what each saved file is (data that would be lost, restorable, rebuildable, left alone): class a new saved-file kind here. |
| `read_fault` | brain/health/unreadable.py | One read of a whole file (a database through SQLite): None when it reads or is gone, else the error. |
| `move_queue_aside` | brain/health/unreadable.py | Move a queue's files straight into `damaged_files/`, as `<name>.<stamp>` under one stamp, when one cannot be read, so that work goes on with a fresh one; the caller holds the queue's lock. |
| `queue_leftovers` | brain/health/unreadable.py | A queue file's copies in `damaged_files/`, oldest first. |

### `brain/health/parse_failures.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `record_parse_failure` | brain/health/parse_failures.py:43 | Append a failed LLM reply to the persona's parse-failure log as evidence; never raises; can store only length and error class. |

## Paths

`brain/dev_constants.py` has no public functions or classes (constants only), so it has no rows.

### `brain/paths.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `validate_persona_name` | brain/paths.py:29 | Raise ValueError unless the name matches `[A-Za-z0-9_-]{1,40}`; the single persona-name validator. |
| `home_for_env` | brain/paths.py:81 | Resolve the app home directory for this process or for another process's environment: KINDLED_HOME, then deprecated NELLBRAIN_HOME, then the platform default. |
| `get_home` | brain/paths.py:117 | Root directory for all app state (home_for_env for this process). |
| `kindled_name` | brain/paths.py:124 | The kindled's name as a text for the user says it (folder name, underscores as spaces, first letter capital). |
| `get_persona_dir` | brain/paths.py:132 | Directory for one persona's private data, after validating the name. |
| `list_persona_names` | brain/paths.py:144 | Sorted names of valid persona directories under `<home>/personas/`; `[]` if none. |
| `get_cache_dir` | brain/paths.py:169 | Cache directory (embeddings, computed matrices), resolved like get_home. |
| `get_log_dir` | brain/paths.py:181 | Log file directory, resolved like get_home. |
| `cadence_state_path` | brain/paths.py:207 | Path of a persona's cadence state file under `<persona>/cadence/`, moving a legacy root-level file into place on first use. |
| `presence_state_path` | brain/paths.py:235 | Path of the persona's `presence_state.json` sidecar (directly under the persona dir). |

## Settings

### `brain/tunables.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `TunablesWriteError` (class) | brain/tunables.py:83 | OSError raised when `tunables.toml` could not be changed (unreadable, uneditable entry, unwritable, or lock wait expired); nothing was written. |
| `register` | brain/tunables.py:95 | Declare a setting (key, default, description) in the registry at import time and return the default. |
| `get_tunable` | brain/tunables.py:118 | Value of a setting from `tunables.toml` if present and type-compatible, else the default. |
| `positive_or_default` | brain/tunables.py:136 | Guard for duration or size settings: return the value only if it is a finite number above 0 (and optionally below a ceiling), else the default. |
| `get_raw` | brain/tunables.py:172 | The raw file value for a key with no type guard and no default, or None. |
| `sync_file` | brain/tunables.py:526 | Boot pass: create `tunables.toml` with every registered key, add new keys, move untouched values to new defaults; fail-open, under the file lock. |
| `set_values` | brain/tunables.py:584 | Change named settings in `tunables.toml` in place under the lock and return those actually written; None resets a key to its default. |

## Time

Storage is UTC everywhere; local time is for display only.

### `brain/utils/time.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `iso_utc` | brain/utils/time.py:52 | Format a tz-aware UTC datetime as ISO-8601 with a Z suffix; raises on a naive datetime. |
| `parse_iso_utc` | brain/utils/time.py:64 | Parse an ISO-8601 string (Z suffix or offset) to a tz-aware datetime; naive means UTC; raises on bad text. |
| `lenient_utc` | brain/utils/time.py:74 | Any stored timestamp (datetime or ISO string) to an aware UTC datetime, or None; never raises; the one policy for damaged stamps. |
| `hours_since` | brain/utils/time.py:96 | Hours from a stored stamp to `now` (never negative), or None if either is unusable. |
| `to_local` | brain/utils/time.py:108 | Convert a datetime to OS local wall-clock time, for display to the companion only. |
| `format_local` | brain/utils/time.py:136 | Render a datetime as local-zone ISO-8601 at seconds precision with no offset suffix. |
| `local_display` | brain/utils/time.py:150 | Turn a stored UTC ISO string into a local display string; total, returns the raw input if it cannot render. |

## Text, prompts and LLM output

### `brain/utils/llm_output.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `extract_json_object` | brain/utils/llm_output.py:23 | Return the JSON object substring inside a model reply; raises ValueError if none can be found. |
| `whole_text` | brain/utils/llm_output.py:37 | Text with "?" for half an emoji, which no text file, database or answer to the app can hold. For any text from a model that is stored or sent. |
| `loads_whole` | brain/utils/llm_output.py:56 | Parse JSON from a model with every text in it whole (`whole_text`) and real line breaks accepted; ValueError for anything unusable. Use it instead of `json.loads` on a reply. |
| `loads_json_object_ex` | brain/utils/llm_output.py:64 | Parse a reply that should be one JSON object and also say whether the object was found inside prose. |
| `loads_json_object` | brain/utils/llm_output.py:90 | Parse a reply that should be one JSON object: whole reply first, then the tolerant scrape; raises ValueError. |
| `find_json_object_block` | brain/utils/llm_output.py:204 | Find the JSON object that is the model's answer in text, tolerant of preamble and braces in strings, optionally preferring an object with a given key. |

### `brain/utils/emotion.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `format_emotion_summary` | brain/utils/emotion.py:8 | Top 5 emotions as `- name: X.X/10` lines for LLM prompt context. |

### `brain/emotion/engine.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `short_values` | brain/emotion/engine.py:125 | The short average of each feeling in an engine `read()`, as a `{name: short}` dict: the map every reader of how she feels now works from. Use it, do not write the `{name: r.short ...}` comprehension again. |
| `EmotionEngine.memory_feelings` | brain/emotion/engine.py:843 | A memory's feelings, peak and score with this engine's half-lives, switch-over time and clock (the pure read before the switch-over, when nothing fades). The memory is read, never changed, and no store is read. |

### `brain/emotion/engine_utils.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `memory_feelings` | brain/emotion/engine_utils.py:634 | The one pure read of a memory's feelings, peak and score from a half-life lookup, a switch-over time and a clock; it needs no engine running, and with `switch_over_at` None nothing fades. |
| `feelings_of` | brain/emotion/engine_utils.py:657 | A memory's feelings through the engine when one is passed, through the pure `memory_feelings` when `eng` is None: the one place that choice is made. `.feelings` is a cached dict shared by every use of the read; copy it before changing it. |

### `brain/prompt_strings.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `register` | brain/prompt_strings.py:94 | Declare that a call site uses a shipped prompt-string key and return its resolved text now, so a bad key fails at import. |
| `register_segments` | brain/prompt_strings.py:136 | Same as register for a straight-line interpolation stored as a list of literal segments. |

## Numbers and data shapes

### `brain/utils/finite.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `clamp_nonfinite` | brain/utils/finite.py:33 | Copy a nested value with every NaN/Infinity float replaced (default 0.0) and log one warning if any were replaced. |

### `brain/utils/spline.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `monotone_spline` | brain/utils/spline.py:35 | Build a monotone cubic (PCHIP) curve through given (x, y) points and return it as a function: exact at the points, no overshoot between them, flat hold outside the range; raises ValueError for fewer than 2 points or x not strictly increasing. Hand-written, no scipy. |

### `brain/memory/embeddings.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `cosine_similarity` | brain/memory/embeddings.py:497 | Cosine similarity of two numpy vectors in [-1, 1]; 0.0 if either has zero norm. |

### `brain/state_compat.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `from_known_fields` | brain/state_compat.py:25 | Build a dataclass from a mapping, ignoring keys the class does not declare; a missing required field still raises TypeError. |

### `brain/kindled_link/codec.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `canonical_json` | brain/kindled_link/codec.py:10 | Deterministic JSON bytes (sorted keys, compact separators, UTF-8) for signing and hashing. |

## Logging

### `brain/utils/log_throttle.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `warn_throttled` | brain/utils/log_throttle.py:50 | Log a message at WARNING once per interval per key and at DEBUG in between; for errors that can repeat every tick. |
| `due_throttled` | brain/utils/log_throttle.py:39 | True once per interval per key (and restarts it): the yes or no of the same interval, for a caller that decides whether to act (write an alarm-log row for a repeating failure) rather than how loudly to log. |
| `count_throttled` | brain/utils/log_throttle.py:60 | Count one firing of an expected cap or gate under a key, log with the running count at a throttled level, and return the count. |

## Process and network

### `brain/build_identity.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `read_main_number` | brain/build_identity.py:85 | The one reader of `main_number.txt`: main's number of the `brain` package in a folder, None when unknown (missing, unreadable, not a whole number above 0). |
| `current` | brain/build_identity.py:105 | The one answer to "which build is running": version, commit, modified, build date, main's number, side-branch mark; `str()` of it is what logs and commands show. Worked out once per process; `+unknown` when the commit can't be told. |
| `recent_starts` | brain/build_identity.py:120 | The last n bridge starts of a persona with the build of each, from `bridge_starts.jsonl`. |

### `brain/process_identity.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `token_of` | brain/process_identity.py:136 | Identity token of a pid that tells a reused pid apart from the original process (per platform), or GONE or UNKNOWN. |
| `is_pid_number` | brain/process_identity.py:156 | Can a number be a process id on this platform (a signed C int on POSIX, an unsigned 32-bit value on Windows, above 0)? A pid read from a record or a file name goes through it before any OS pid call, which raises `OverflowError` for a larger one. |
| `own_pid` | brain/process_identity.py:168 | This process's pid, for code that makes no raw `os` call (engine_files). |
| `own_token` | brain/process_identity.py:173 | This process's identity token (cached), or None if unreadable. |
| `holder_alive` | brain/process_identity.py:198 | Is the process recorded in a lock or marker file still alive? Uses the recorded token if present, else pid only; UNKNOWN counts as alive. |
| `names_this_bridge` | brain/process_identity.py:216 | Does a record's pid and pid_token equal the expected pid and token (a comparison only, no liveness; no token never matches)? The own-record test of the bridge's watcher files. |
| `is_own_identity` | brain/process_identity.py:228 | Do a pid and a token name this process (own pid, token equal to `own_token()`, two missing tokens equal)? The test a process makes of a record it wrote itself: the engine's progress record removal and `state_file.update`. |

### `brain/bridge/state_file.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `pid_is_alive` | brain/bridge/state_file.py:191 | True if the pid is a live process (Windows-safe; a pid owned by another user counts as alive). |

### `brain/bridge/loopback.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `direct_ws_connect` | brain/bridge/loopback.py:48 | websockets sync `connect` with no proxy lookup, where the installed version supports it. |

## Failure classification

### `brain/utils/failure_scope.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `ServiceCallFailed` (class) | brain/utils/failure_scope.py:38 | Marker exception: a call to an outside service (an LLM provider) failed for any reason; counts as an environment failure. |
| `failure_scope` | brain/utils/failure_scope.py:49 | Classify an exception by type as `environment` (keep the item, retry later) or `item` (set it aside). |
| `settle_scope` | brain/utils/failure_scope.py:65 | failure_scope plus a one-read store health check that upgrades an item verdict to environment if the store itself is closed or broken. |

## Memory-derived helpers

Live in utils but read the MemoryStore.

### `brain/utils/memory.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `days_since_human` | brain/utils/memory.py:14 | Days since the user last spoke (999.0 if never). Reads no memory: it is the days since `brain.ingest.buffer.last_user_turn_ts` (the later of the newest user turn in the active conversation files and in the newest archived session; None if none). The user-presence silence uses the same function. |
| `is_conversation_derived` | brain/utils/memory.py:41 | True if a memory came from a conversation buffer (conversation tag or `source_summary` starting `conversation:`), plus the legacy type. |
| `list_conversation_memories` | brain/utils/memory.py:58 | List chat-derived memories, newest first, using the conversation-derived contract. |

### `brain/memory/store.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `Memory.from_stored_row` | brain/memory/store.py:405 | Rebuild a Memory that is not new from a stored row's own values, under public parameter names: the one way (row mapper, `from_dict`, migrator, recovery) so the private stored-field names stay inside the memory store and the emotion engine. `Memory.create_new` is for a new memory. |
| `MemoryStore.merge_into` | brain/memory/store.py:1414 | Write the consolidation merge's result into the target memory: the merged content and, once the engine is live, the two memories' stored emotions merged, in one `update` call with `fold=False`. Reads stored emotions on purpose, not feelings, so a faded value is not faded twice. |

### `brain/ingest/buffer.py`

| function | where (path:line) | what it is for |
|---|---|---|
| `last_user_turn_ts` | brain/ingest/buffer.py:552 | The time (aware, UTC) of the user's last turn, from the conversation files only: every active file read from its end backwards to its last user row (`iter_jsonl_reversed`), then the archive walk (newest session file first, bounded by file modification times) seeded with the active result, so the answer is the later of the two; None if none. Creates no folder. The one source for `days_since_human` and the user-presence silence. |
