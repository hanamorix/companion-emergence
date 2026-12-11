# #855: remember the folder a protected link points to

Issue: #855 (follow-up from #704, PR #846). Branch: `hana/855-symlinked-protected-folders`.
Design of record for the code it changes: `docs/source-spec/2026-11-28-704-remember-protected-folders-spec.md`.

## Problem

#704 made both file guards remember the `(st_dev, st_ino)` of each protected folder found at its usual
path, so a folder moved away is still refused. `protected_memory.folder_identity` takes that identity
with `os.lstat` and returns nothing for a symlink or a Windows junction. Dotfile managers often make a
protected folder a link (`~/.ssh -> ~/dotfiles/ssh`). While the link is in place both guards protect
the target, because they stat the protected path and that follows the link [S2]. Once the target is
moved into an approved folder, nothing matches it: a read of a key inside it passes the read guard and a
write inside it passes the write guard.

## Today, kept unchanged

- While a link is in place at a protected path, both guards protect the folder it points to:
  `write_guard._is_within` resolves the protected path with `_real` and compares identities, and the
  read guard's `denied_stats` stats each protected path with `_stat` (`os.stat`, which follows
  links) [S2].
- A link in a parent of a protected path is already handled: `os.lstat` follows every component but
  the last, so for `~/.config -> ~/dotfiles/config` with `~/.config/gh` a real folder, the real
  folder's identity is remembered today. Only a protected path whose last component is a link is
  affected by this change [S3].
- Every identity ever seen for a key is kept, never replaced (#704 S6) [S9].
- Single protected files were not remembered by this change (#704 S12) [S4, S7]; #847 now remembers them (see the
  #847 spec).

## Design

### What is remembered

`protected_memory.folder_identity(p)` changes as follows; nothing else in either guard changes [S10].

1. `os.lstat(p)` (through the `_lstat` seam). When it fails, the result is nothing, as today.
2. If `p` is a real folder (`S_ISDIR` on the lstat result and `_isjunction(p)` false), the result is
   `(st_dev, st_ino)` when `st_ino != 0`, as today.
3. If `p` is a symlink (`S_ISLNK`) or a junction (`_isjunction(p)` true), the result is taken from
   `os.stat(p)` (through a new `_stat` seam), which follows every link in a chain to its end [S4, S5,
   S7]. It is `(st_dev, st_ino)` only when all of the following hold:
   - `os.stat` succeeds. A dangling link, a link loop or a permission error gives nothing [S7].
   - the end is a folder (`S_ISDIR`). A link to a file gives nothing [S7].
   - `st_ino != 0` [S7].
   - the end is not a broad target (next section) [S6].
4. Anything else (a file, a device, a socket) gives nothing, as today.

The identity is stored under the protected path's two keys from `protected_memory.keys(p)`
(`normcase(abspath(p))` and `normcase(realpath(p))`), as for a real folder [S4]. Because entries are
never replaced, a link re-pointed from one real folder to another leaves both identities remembered
under the path's unresolved key [S9]. The file's shape is unchanged: a key to a list of `[dev, ino]`
pairs [S10].

### Broad targets are skipped

A link's end is not remembered when it is the home folder, a folder above the home folder, the
brain's data folder (`KINDLED_HOME`) or a folder above it, a filesystem root, or a mount point [S6, S15, S16]:

- home and its ancestors: the end's stat is compared with `os.path.samestat` against the stat of
  `Path.home()` and of each of its parents up to the root, and against the stat of the home's
  resolved path (`_realpath(Path.home())`) and each of its parents, and likewise for `get_home()`
  (`KINDLED_HOME`), spelled and resolved [S16], all taken through the same `_stat`
  seam as the end; any match is a skip [S8, S14]. The resolved walk catches a home reached through a
  link (Fedora Silverblue's `/home -> var/home`, a Windows `C:\Users` junction to another drive),
  whose real ancestors the spelled walk misses [S14]. A parent that can't be statted is passed over, since no target can
  be matched against it [DERIVED from S6].
- a filesystem root: `Path(_realpath(p))` (the module's existing `_realpath` seam) equals its own
  `anchor` (`/` on POSIX, a drive root such as `C:\` on Windows) [S8], or the link's end is a mount
  point, `os.path.ismount` of `_realpath(p)` through a new `_ismount` seam [S15]. The mount-point test
  catches another disk mounted in a folder (`/Volumes/Data`, `/mnt/storage`, a Windows volume mounted in a
  folder), which neither the anchor test nor the ancestor walk does [S15].

A skip logs through #704's hourly-throttled warning helper, `count_throttled` as `protected_memory._warn` calls it, under its own throttle key `protected_identities_broad_link`, so a persistent broad link never takes the hourly slot of #704's file-failure warnings (key `protected_identities`) or the reverse [S6, S8]. `_warn` gains a keyword-only `key=` argument for this (its message arguments stay positional), defaulting to today's key [DERIVED from S8]. While the link is in place, the target is still refused by the
path check described under "Today, kept unchanged" [S2, S6].

Alternatives considered for the broad check: the guards' own `_is_within` (write guard) and
`under_any` (shared) answer "is A inside B", which is the reverse of the question here ("is the target
above the home"); comparing spellings would miss a home reached through a link. A samestat walk over
the home's ancestors is the existing pattern (`write_guard._is_within`'s anchor split) [DERIVED from
S8].

### Where it applies

`folder_identity` is shared, so the change covers every path on both guards' lists [S10]:
- write guard (`_protected`): the `_HOME_DENY` locations under the home, the `_ABS_DENY` system roots,
  the persona folder, and `<KINDLED_HOME>/files`;
- read guard (`_denied_paths`): its home folder and file list (a path on the file list that is a real file gives nothing; one that is a link to a real folder gets that folder's identity, as S4 reads), the brain's
  `claude-config`, `CLAUDE_CONFIG_DIR`, this persona's `kindled_link`, and every other persona's
  folder. The read guard's rules for other personas and for this persona's own folder (#704 S16) apply
  to remembered link targets exactly as to real folders [DERIVED from S10].

Bridge start's remember step (#704 S20) uses the same function and needs no change [DERIVED from S10].

## Cost, accepted

A folder a protected link or junction ever pointed to stays refused by both guards for good, with no
reset, even if the link is later pointed elsewhere [S4, S5, S9]. Each remembered target also adds to
what #850's inode reuse can hit: on Linux, a deleted target's inode reused for an unrelated new
folder makes that folder refused too [DERIVED from S4 and #704 S22]. The broad-target skip keeps a mistaken
link to the home, a folder above it or a root from locking every file for good [S6].

## Tests

On a temp `HOME` and a temp `KINDLED_HOME`, in a new file beside #704's
(`tests/unit/brain/files/test_protected_memory_855.py`) [S11]:

1. #855 reproduced through both guards: `~/.ssh` is a symlink to a real folder outside the home's
   protected names; a guard check sees it; the target is moved into an approved notes folder; then a
   write into it is refused by `check_write_target` and at commit (`dir_fd_denied` on POSIX), and a
   read inside it is refused by `is_read_denied`. The same test fails on main.
2. Re-pointing: the link is pointed at a second real folder and checked again; both targets are
   remembered, and each is refused after being moved.
3. Broad targets: a link to the temp home, to a folder above it, to a real folder above a home that is
   spelled through a link, to a folder above the home only as spelled, to a folder holding
   `KINDLED_HOME`, to a root, and to a mount point (through the `_stat` and
   `_realpath` seams, so no real root is touched) is not remembered; while the link is in place a path under its target is
   still refused; the skips go through `_warn`, so one WARNING record is emitted for the three (its hourly throttle holds the rest). The test resets `log_throttle`'s module state for both keys first, so the count does not depend on test order.
4. Link ends: a dangling link, a link loop, a link to a file and an end with inode 0 give no identity; a chain of two links ending at a real folder is remembered.
5. Junctions: a junction at a protected path is followed, through the existing `_isjunction` seam and
   the new `_stat` seam, so the case runs on every OS.
6. A link in a parent of a protected path still records the real folder (pins S3).

#704's tests that assert the reversed behaviour are rewritten [S13], in
`tests/unit/brain/files/test_protected_memory_704.py`:
- `test_c8_a_symlinked_ssh_is_never_remembered`, renamed `test_c8_a_symlinked_ssh_target_is_remembered`:
  the link's target is now remembered, and stays refused after the link is removed;
- `test_c9_missing_paths_files_inode_zero_and_junctions_are_never_recorded`, renamed
  `test_c9_missing_paths_files_and_inode_zero_are_never_recorded_and_junctions_are_followed`: its
  `.gnupg` part (a real folder faked as a junction) is now followed and recorded; the missing path, `.zshrc` file and inode-0
  `.aws` parts stay as they are;
- `test_c17_macos_etc_is_a_link_and_private_etc_is_a_folder`: `/etc` now gives `/private/etc`'s identity;
- `test_c23_a_real_junction_at_the_old_path_does_not_hide_the_moved_folder` (Windows): the junction now
  gives its target's identity, and the moved folder is still refused.

Every other #704 test passes unchanged. The `no_base_failure` markers on the rewritten tests are
judged again against `scripts/new_tests_fail_on_base.py` [S13].

## Acceptance criteria

| Sheet | Check |
|---|---|
| S2 | Test 3: a path under a link's target is refused while the link is in place. |
| S3 | Test 6 passes before and after the change. |
| S4 | Test 1 fails on main and passes on the branch, for the write guard (propose and commit) and the read guard. |
| S5 | Test 5 passes on macOS, Linux and Windows CI. |
| S6 | Test 3: no identity stored for any broad target; one WARNING record emitted. |
| S7 | Test 4: no identity for a dangling link, a loop or a link to a file; a chain of two links to a real folder is remembered. |
| S8, S14, S15 | Test 3 covers the home and a parent of the home by identity, a real parent of a home spelled through a link, a root by anchor, and a mount point through the `_ismount` seam; the skip's record carries the key `protected_identities_broad_link`, and a #704 file-failure warning in the same hour is still emitted. |
| S9 | Test 2. |
| S16 | Test 3's `KINDLED_HOME` case: no identity stored for a link to a folder holding it; removing the data-folder walk fails the case. |
| S10 | The code change is in `brain/files/protected_memory.py` only; neither guard module changes; the stored file's shape is unchanged (#704's file-reading tests pass). |
| S11 | The test file exists with tests 1-6. |
| S13 | The four named #704 tests are rewritten as listed; every other #704 test passes unchanged; the base gate reports each rewritten or new test as biting or exempt with a reason. |
| S12 | The build goes through guarded-change; the PR body has `Closes #855`; #704's spec is amended at its "What is remembered" link and junction bullets, its Acceptance rows for S12/S18 and S21 and its I14 row, pointing here, and its Not covered list says a link or junction at a protected path is now followed (#855). |

## Invariants

| # | Invariant (short) | holds / violates / n.a. | spec section |
|---|---|---|---|
| I5 | persisted state readable by an older brain | holds | What is remembered: the file keeps its shape; only more entries are added |
| I14 | works on macOS, Windows and Linux | holds | What is remembered (junctions); Broad targets (samestat, anchor); Tests 5 |
| I16 | a new physiology invariant ships with a canary | n.a. | not a physiology invariant; Test 1 pins the bug through both guards |
| I17 | no real names in tracked files | holds | Tests: temp HOME and generic folder names |
| I1-I4, I6-I13, I15 | user surface, organs, memory stores, cadences, autonomy, body, gates, salience, bridge, provider, prompt, overlay hook | n.a. | Where it applies: only `protected_memory.py` and its tests change |

## Not covered

- A link at a protected path whose target was moved before any guard check or bridge start saw the
  link (as for real folders, #704).
- Inode reuse on Linux (#850). (Moved protected single files, once listed here, are covered by #847.)
- Forgetting a remembered identity (ToT's #846 review, point 2): there is still no reset.
