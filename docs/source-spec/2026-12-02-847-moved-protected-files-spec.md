# #847: remember a protected single file after it is moved

Issue: #847 (follow-up from #704, PR #846). Branch: `hana/847-moved-protected-files`. #855 (PR #858) changes the
same module, so main, with #858 merged, is merged into this branch before any code; the build goes through
guarded-change on this branch [S13].
Designs of record for the code it changes: `docs/source-spec/2026-11-28-704-remember-protected-folders-spec.md`
and `docs/source-spec/2026-11-30-855-symlinked-protected-folders-spec.md`.

## Problem

#704 made both file guards remember the `(st_dev, st_ino)` of each protected folder found at its usual path, so
a folder moved away is still refused. Single protected files are left out (#704 S12). They are protected by path
only:
- the write guard's list holds `~/.zshrc`, `~/.bashrc`, `~/.bash_profile`, `~/.profile`, `~/.zprofile`,
  `~/.zshenv`, `~/.zlogin` and `~/.netrc`;
- the read guard's list holds `~/.netrc`, `~/.git-credentials`, `~/.claude.json`, the history files and the
  rest, plus this persona's `bridge.json`.

After `mv ~/.netrc ~/Notes/n`, an append to `~/Notes/n` passes the write guard and a read of it passes the read
guard. A moved file from the write guard's list alone (`~/.zshrc`) is open to an append; reading it was never
refused, since the read guard does not list it [S12].

The write guard already refuses a create onto any existing path and an append to any file with more than one
hard link (#694), so for writes the open case is an append; both refusals stay as they are [S3].

## Today, kept unchanged

- Folders keep #704's rule: every identity seen for a folder path is kept under the path's keys and never
  replaced, and #855's link-following for folders is unchanged [S2].
- `protected_memory.folder_identity` is unchanged, and neither guard's lists change [S11].
- Files do not follow #704 S6's keep-every-identity rule: a file path holds one identity, replaced as below; the
  file half of #704 S12 (files are never remembered) is reversed [S4, S17].

## Design

### What is remembered for a file

A new function `protected_memory.file_identity(p)` gives the file identity of the path `p` [S7]:

1. `os.lstat(p)` through the `_lstat` seam. If it fails, the result is nothing.
2. A regular file (`S_ISREG`) with `st_ino != 0` gives `(st_dev, st_ino)` [S7].
3. A symlink (`S_ISLNK`) gives the end of the chain, `os.stat(p)` through #855's `_stat` seam, when that end is
   a regular file with `st_ino != 0` [S6, S7]. A dangling link, a loop or a permission error gives nothing [S6].
4. Anything else gives nothing: a folder, a device, a socket, a junction (which only ends at a folder), inode 0
   [S7].

`file_identity` never raises: it catches any exception, warns through `protected_memory._warn` (#704's hourly
warning, default key) and gives nothing, as #855's `_link_end` does [S11].

A path's file identity is judged by what is at the path at the check, not by which list the path is on [S7]:
a folder-list path that holds a file gets a file identity, and a file-list path that holds a folder is handled
by `folder_identity` as today.

### Where it is stored

In the same file, `<KINDLED_HOME>/files/protected_identities.json`, under the path's two file keys [S5, S14]:
- the spelled key, `"file:" + normcase(abspath(p))`;
- the resolved key, `"file:" + normcase(str(Path(realpath(p.parent)) / p.name))`: the folder the file sits in
  is resolved, the file's own name is not.

A link at the path therefore never makes its target a key: re-pointing the link replaces the path's one entry,
removing it keeps the entry until a file is made at the path [S8], and another spelling of the home folder (a
`/home` link) still matches [S14]. A link in a parent folder (`~/.cargo` linked into a dotfiles folder) does make
the resolved key name that folder's target; when that link is re-pointed, the old resolved key keeps its old pair,
which no later check reads [S18].

Each file key holds a list of exactly one `[dev, ino]` pair, the same shape as a folder entry [S5, S11]. Folder
entries stay under the unprefixed keys from `keys(p)`, so replacing a file entry never drops a folder identity
kept under the same path (a moved `~/.ssh` folder, then a file made at `~/.ssh`) [S5].

### Replace, keep

`protected_memory.remember(paths)` works out, for each path, its folder keys, its two file keys and its folder
identity in #704's per-path `try`, so a fault there skips the path as #704 does today; then its file identity in a
`try` of its own, so a fault in the file half never drops the path's keys or its folder identity [S11]. It returns the path's file keys in its key set beside its folder keys
[S11], so both guards pick file identities up through `identities_for` with no change of their own.

For each path:
- **A file identity**: the path's file entries are rewritten, each file key set to a list holding that one pair
  only, unless each of its two file keys already holds exactly that pair and nothing else [S4, S8, S11].
- **No file identity** (the path is missing, is a dangling link or a loop, can't be statted, or holds a folder
  or anything that is not a regular file) leaves the stored file entries exactly as they are [S8]. A dangling
  link counts as missing because moving a linked target away leaves exactly that [S8].
The new identity is stored at the first check after the change that gets the lock; until then the old one stays
stored [S10, S16].

**Fast path.** `remember` returns without the lock when every folder identity is already stored and, for each
path that has a file identity, its file keys already hold exactly that one pair; a path with no file identity
adds no condition [S11].

**Lock.** Otherwise the update runs under #704's existing lock [S11, S16, S19]:
- if the check stores anything a path did not have before, a new folder identity or a file key with no entry
  yet, it waits for the lock as today, up to `dev_constants.PROTECTED_IDENTITIES_LOCK_WAIT_S` (0.5 s) [S19];
- if its only changes replace existing file entries, it tries the lock once without waiting (`locked_within(path, 0)`,
  which makes one non-blocking attempt and raises `LockTimeoutError` if it fails); if another holder has it,
  it skips the update and returns as #704's lock-timeout branch does (a fresh lock-free `load()` with the
  path's keys), and the next check tries again [S16]. The check still decides correctly for the file at its
  usual path, which is refused by path [S16].

Under the lock, `remember` re-reads the file, adds folder identities as today, sets file keys as above, and
writes once; an I/O fault is handled as #704 handles it today [S11].

### How a remembered file is refused

`identities_for` returns file identities with folder identities, one flat set, and both guards match it as they
match folder identities today, against the target and every folder above it [S9, S15]:
- the write guard's `_denied` (through `check_write_target`, at propose and again at commit, which runs
  `check_write_target` before opening the file) [S9];
- the write guard's POSIX commit check on the opened folder's ancestry (`dir_fd_denied`), unchanged in code;
  a file identity matches a folder in that chain only through inode reuse (Cost) [S9, S15];
- the read guard's `is_read_denied` and the directory listings that use `denied_stats` [S9].

The read guard's own-persona exemption removes only the persona folder's own pair from the set, and its rule
that adds every entry under `<KINDLED_HOME>/personas/` (#704 S16) matches by that key prefix, which file keys
(beginning `file:`) never match; neither touches file identities [S9].

Bridge start's remember step (`brain/bridge/server.py`, #704 S20, in a worker thread) passes both guards' lists
through `remember` and so records file identities too, with no change, under the same lock rule: a first sight
waits, and a skipped replacement is retried by the next check [S19, DERIVED from S7, S11, S16].

## Cost, accepted

1. A file gone from its protected path (deleted, or moved and later deleted) stays remembered while the path
   stays empty, and an old identity also stays stored after a save until a check gets the lock. In either case,
   on Linux, a freed inode can be reused for an unrelated new file or folder, which is then refused, a folder with
   its whole tree (write at propose and commit, read and listings), until the stored identity is replaced. This is
   the reach #850 already has for folder identities [S10, S15].
2. An identities file carried over by a restore or a machine move keeps its file pairs, which can match
   unrelated files or folders on the new volume until a file is seen at each path there; the replace rule clears
   a pair as soon as its path holds a file (#850's carried-over case) [S10].
3. A moved file is forgotten once a new file is made at its path. This bites history files most, since the shell
   writes a fresh one at its next exit [S10, S4].
4. After a link at a file path is removed, the file it pointed to stays refused until a new file is made at the
   path [S10, S6, S14].
5. A file saved by rename and then moved before any check stores its new identity stays open [S10, S16].

Two further consequences follow from the lines above:
- A file another program saves by writing a new copy and renaming it over the old one gets a new identity on
  each save. `~/.claude.json` is one: the Claude CLI rewrites it about once a minute while it runs. The next
  check after such a save, when that replacement is its only change, tries the lock once and writes the
  identities file, or skips if the lock is held, without waiting [DERIVED from S4, S16].
- There is still no reset for a remembered identity (ToT's #846 review, point 2) [DERIVED from S2, S4].

## Tests

On a temp `HOME` and a temp `KINDLED_HOME`, in a new file `tests/unit/brain/files/test_protected_memory_847.py`
[S12]:

1. #847 reproduced: after a guard check, `~/.netrc` (on both guards' lists) is moved into an approved notes
   folder; an append is refused by `check_write_target` and at commit, and a read is refused by
   `is_read_denied`. `~/.zshrc` (write guard only) is moved there; an append is refused, and a read stays open as
   today. The test fails on main.
2. A save by rename over `~/.netrc` (a new file `os.replace`d onto it): after the next check, the stored
   identity is the new one and the old one is no longer stored.
3. A new file made at the path after a move replaces the stored identity, so the moved file is no longer refused
   (pins S4's accepted weak spot).
4. A folder moved away from `~/.ssh`, then a file made at `~/.ssh`: the moved folder stays refused, and the file
   is recorded under the `file:` keys (S5, S7).
5. A symlinked `~/.zshrc` pointing to a file elsewhere: after a check, the target is moved into the notes folder
   and stays refused (S6). Re-pointing the link at a second file and checking again replaces the path's one
   entry, and the first target is no longer refused (S14).
6. A dangling link, a link loop and an unstattable path (through the `_lstat` seam) keep the stored identity
   (S8).
7. A link whose end is a folder, and a file with inode 0 (through the `_lstat` seam), give no file identity.
8. A check with nothing changed takes no lock and writes nothing (fast path).
9. While another holder has the lock, a check whose only change is a file replacement returns at once without
   writing (S16), and a check that sees a file for the first time, or adds a folder identity, waits as today
   (S19).
10. A `RuntimeError` raised inside `file_identity` (by patching `_lstat` to raise on its second call for a
    regular file at `~/.netrc`; the first call is `folder_identity`'s) keeps the path's keys and its folder
    identity, and is warned; #855's `test_c11` passes unchanged (S11).
11. A directory listing of the notes folder through `denied_stats` leaves out the moved `~/.netrc`.
12. The read guard's other-persona rule never picks up `file:` keys.
13. The reader (`_valid`, the same in an older brain) keeps `file:` entries and the update writes them back
    (I5).

#704's `test_c9_missing_paths_files_and_inode_zero_are_never_recorded_and_junctions_are_followed` asserts a
file records nothing under the folder keys; that still holds, and only its docstring changes, to say files now
record under their file keys [S12]. Every other #704 and #855 test passes unchanged [DERIVED from S2, S11].

## Acceptance criteria

| Sheet | Check |
|---|---|
| S2 | Every #704 and #855 test passes unchanged except test_c9's docstring. |
| S3 | The write guard's create-onto-existing and multi-link-append refusals are untouched (their tests pass). |
| S4, S8 | Tests 2, 3 and 6. |
| S5, S14 | Tests 4 and 5; the stored file holds both `file:` keys with one pair each, and a linked path's keys never name its target. |
| S6 | Test 5. |
| S7 | Tests 4 and 7. |
| S9 | Tests 1, 11 and 12. |
| S10, S15 | Test 3 pins cost 3; costs 1, 2, 4 and 5 are documented, not tested (inode reuse can't be forced portably). |
| S11 | Tests 8 and 10; the code change is in `brain/files/protected_memory.py` only; neither guard module changes. |
| S12 | The test file exists with tests 1-13; test_c9's docstring is updated. |
| S13 | Main (with #858) is merged in before any code; the build goes through guarded-change; the PR body has `Closes #847`; #704's spec (its S12 Not covered and Acceptance rows, and its row that a check whose folders are all remembered takes no lock and writes nothing) and #855's spec (its Not covered line) point here. |
| S16, S19 | Test 9. |
| S17 | "Today, kept unchanged"; #704's spec amended as S13 says. |
| S18 | Documented, not tested (an inert entry no check reads). |

## Invariants

| # | Invariant (short) | holds / violates / n.a. | spec section |
|---|---|---|---|
| I5 | persisted state readable by an older brain | holds | Where it is stored: same file and shape; an older brain keeps `file:` entries and writes them back, and ignores them, so on a rollback a moved file is open again until the newer brain returns |
| I14 | works on macOS, Windows and Linux | holds | What is remembered for a file: lstat/stat and `S_ISREG` on all three (the NTFS file index on Windows), inode 0 skipped; Tests run on every OS, symlink rows skipped where links can't be made |
| I16 | a new physiology invariant ships with a canary | n.a. | not a physiology invariant; Test 1 pins #847 through both guards |
| I17 | no real names in tracked files | holds | Tests: temp HOME and generic file names |
| I1-I4, I6-I13, I15 | user surface, organs, memory stores, cadences, autonomy, body, gates, salience, bridge, provider, prompt, overlay hook | n.a. | only `brain/files/protected_memory.py` and its tests change |

## Not covered

- A file moved before any guard check or bridge start saw it at its usual path (as for folders, #704).
- A moved file once a new file is made at its path (accepted, cost 3).
- Inode reuse on Linux (#850), and forgetting a remembered identity (no reset).
