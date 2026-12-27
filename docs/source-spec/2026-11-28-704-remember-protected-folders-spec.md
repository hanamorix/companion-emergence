# The file guards recognise a protected folder after it is moved (#704)

This spec is derived from the decision sheet: lines S3–S25 (v3 approved; S21–S25 are the owner's answers to the build's plan review). Each statement cites the sheet line it comes
from, or says it describes today's code (S1, S2). Lines marked *builder's choice* are left open on purpose.

## The problem

**Today's write guard.** The write guard (`brain/files/write_guard.py`) protects three kinds of location [S1]:
- paths named under the home (`_HOME_DENY`): folders such as `~/.ssh` and `~/Library/LaunchAgents`, and files such as
  `~/.zshrc` and `~/.netrc`;
- absolute system roots (`_ABS_DENY`);
- the persona folder.

It checks a write twice [S1]:
- `check_write_target` compares the resolved path against those locations. It runs at propose (`propose_write`,
  `notes/write.py`), at commit (`commit.py`), and in the `/persona/config/notes` probe (`server.py`).
- `dir_fd_denied`, at commit on POSIX, compares the open folder's ancestor chain against the identities of the
  protected locations that exist at their usual paths.

**Today's read guard** (this paragraph describes today's code and rests on no sheet line). The read guard (`brain/files/read_guard.py`) refuses a path inside any protected location that
exists at its usual path (`denied_stats`, `under_any`). Its list holds credential folders (`_HOME_DENY_DIRS`),
credential files (`_HOME_DENY_FILES`), the brain's `claude-config`, `CLAUDE_CONFIG_DIR`, this persona's bridge state
file and `kindled_link`, and every other persona's folder. It also refuses secret file names (`id_rsa`, `.env`, …)
wherever they are. `read_file` and `list_directory` call it.

**The hole.** A protected folder moved away from its usual path matches none of these checks [S2]. For example:
1. `mv ~/.ssh ~/Notes/m`
2. a note for `~/Notes/m/rc` is approved and written, or `~/Notes/m/config` is read
3. `mv ~/Notes/m ~/.ssh`
4. `~/.ssh/rc` now exists, or the ssh config has been read.

## Design

### What is remembered [S3, S4, S5, S6, S12, S16, S18]

- **What.** The guards remember the identity, `(st_dev, st_ino)`, of each protected **folder** they find at its usual
  place [S3]. Only real folders count [S12] (since #855, also the real folder a protected link points to):
  - the path exists, is a directory, and is not a symlink, checked without following links. Amended by #855: a
    symlink or junction at a protected path now gives the identity of the real folder it points to, unless that
    folder is too broad (`docs/source-spec/2026-11-30-855-symlinked-protected-folders-spec.md`);
  - single protected files (`~/.zshrc`, `~/.netrc`, the read guard's file list, the bridge state file) are never
    remembered here (until #847, which remembers them under separate `file:` keys; see the #847 spec);
  - a path that doesn't exist is skipped. Each protected path is stat'd itself, never the nearest existing folder above
    a missing one [S18];
  - an identity with inode 0, as some network and Windows filesystems report, is skipped [S18];
  - a Windows junction counts as a link (`os.path.isjunction`) [S12, S19]; since #855 it is followed like a symlink;
  - on macOS `/etc` is a symlink to `/private/etc`; `/private/etc`, also on the list, is remembered [S12], and since
    #855 so is `/etc`, with `/private/etc`'s identity.
- **Which folders.** The write guard uses its own list: the `_HOME_DENY` folders, the `_ABS_DENY` roots, the
  persona folder [S3], and now `<KINDLED_HOME>/files`, which holds the identities file, so no write card can touch it
  [S23]. The read guard uses its own list: `_HOME_DENY_DIRS`, `claude-config`, `CLAUDE_CONFIG_DIR`, this
  persona's `kindled_link`, and every other persona's folder [S16].
- **Where.** One file shared by both guards, `<KINDLED_HOME>/files/protected_identities.json`, resolved through
  `brain.paths.get_home()`. It maps each protected path, as a string, to the list of every identity ever seen there
  [S4, S16]. Each identity is stored under **two keys** [S21]:
  - the path as the guard spells it, with no links followed: `os.path.normcase(os.path.abspath(path))`;
  - the resolved path: `os.path.normcase(os.path.realpath(path))`.

  A guard's key set is both spellings of every path on its list. The unresolved key never moves, even when a link is
  later put at the old path or swapped in for a folder above it. The resolved key still matches when the same home is
  spelled differently, for example through a symlink.
- **When** [S5, S16]:
  - every time a guard checks a path: `check_write_target` and `dir_fd_denied` for the write guard,
    `is_read_denied` and `denied_stats` for the read guard. Each time, the guard stats its own protected paths
    directly, as the What bullet says. It never records what a path comparison walks up to;
  - once at bridge start, for that bridge's persona: both guards' folder lists, in a worker thread so the lock wait
    never blocks the event loop [S5, S19, S20]. Every other caller calls the guard inline as today, including the
    async `/persona/config/notes` and approve-write handlers. A check takes the lock only when it finds a newly seen
    folder, so this is rare. In that case, while another process holds the lock, the whole bridge event loop can
    pause for up to about 1 s per write-card approval or folder listing, because each runs the guard twice and each
    run can wait 0.5 s once. This is accepted [S20, S24, S25].
    *Builder's choice:* the hook point (the `build_app` lifespan is the natural one).
- **Kept, never replaced** [S6]. A new identity at a path is added beside the old ones, so moving `~/.ssh` away and
  creating a fresh `~/.ssh` keeps the moved folder protected.

### Reading and writing the file [S8, S9, S13, S14, S17]

- **The check's read** never takes the lock, never waits and never writes [S17]. It uses `json_io.read_json` with a
  shape check and a recovery that neither heals nor raises (`Recovery.DEFAULT`). An unreadable or wrongly shaped file
  reads as empty, so the guard decides as today [S8, S17].
- **The remember step** runs only when a lookup finds a folder identity the file lacks [S17]:
  1. it takes the lock with `brain.utils.file_lock.locked_within(path, seconds)`, where the wait is a fixed 0.5 s
     constant in `brain/dev_constants.py` [S9, S13];
  2. it re-reads the file [S8, S17, S19]:
     - **bad content** (malformed JSON, bad encoding, a top level that isn't a mapping) is set aside
       as a corrupt copy beside the file, and remembering starts fresh. No backups are restored (S17); none are kept;
     - **an I/O fault** (permission, a disk error) leaves the file in place and skips remembering for this check;
     - **within a mapping**, an entry whose value isn't a list of two-integer pairs is dropped on its own, and the
       rest is kept. The check's read drops such entries the same way;
  3. it adds the new identity and writes the file.

  A lookup that finds nothing new writes nothing [S17].
- **When the wait runs out,** that check skips remembering and still checks against the check's own read and today's
  rules [S9].
- **A failure** to read the file for an update, or to write it, is logged at most once an hour:
  `brain.utils.log_throttle.count_throttled(..., interval_s=3600)`, the call #844's counter makes. The module's
  default interval is 6 h, and `warn_throttled` has no interval, so the interval is passed explicitly [S14, S19]. The check then uses the identities it already read
  [S8].
- **No exception escapes** the remember step or the check's read. Any error leaves the guard deciding exactly as
  today [S8].

### What is refused [S3, S7, S15, S16]

- **Which entries a guard compares.** Each guard compares only the entries whose key is in its key set (both
  spellings, as above). The read guard also takes any entry whose key lies under either spelling of
  `<KINDLED_HOME>/personas/`, so a moved other persona stays protected [S16, S21]. It always drops any identity equal to this persona's own folder's current
  identity, matched with `samestat` as `_denied_paths` does today. So this persona's own folder is never refused by
  the read guard, however its key is spelled [S16, S19].
- **Write guard, by path.** `_denied`, which `check_write_target` uses at propose and at the start of a commit, and
  which the Windows commit uses to judge the opened file (`commit.py`, `_open_by_path`), also refuses when the
  resolved path, or any existing folder above it, has a remembered identity [S7, S19]. The comparison is the
  `(st_dev, st_ino)` of each such folder against the remembered pairs. Placing it in `_denied` gives macOS, Linux
  and Windows the same refusal.
- **Write guard, at commit (POSIX).** `dir_fd_denied` also compares the `(st_dev, st_ino)` of each folder in the open
  folder's ancestor chain against the remembered pairs [S7]. As today (#699), the protected locations, and now the
  file, are looked up after the chain walk. `commit_note` (`notes/write.py`) runs only `check_write_target`,
  as today, so it gains the propose-side refusal.
- **Read guard.** `is_read_denied` also refuses a path inside a folder with a remembered identity [S15, S16]. The
  snapshot `list_directory` builds once with `denied_stats` and passes in carries the remembered identities too, so a
  listing of a moved folder refuses its children: `denied_stats` is a lookup of the protected locations (S16, "at
  each lookup"). *Builder's choice:* the snapshot's type, since remembered identities are pairs, not `os.stat_result`.
- **The refusals** reuse each guard's existing error: "denied: … is in a protected location" (write, propose), "moved
  into a protected location" (write, commit), and the read guard's `PROTECTED` message.
- **Fails closed.** If the system reuses a deleted protected folder's inode for a new folder, that folder is refused
  too. That is rare, and it errs on the safe side [S3].

### Not covered [S12, S18]

- (#855) A symlink or junction at a protected path is now followed, and the real folder it points to is remembered
  like any protected folder, unless it is the home folder, a folder above it, a filesystem root or a mount point.
  See the #855 spec.
- (#847) A protected **file** moved away (a shell rc file, `~/.netrc`, a history file) is now remembered too: one
  identity per path, under separate `file:` keys, replaced when a different file is at the path. See the #847 spec.
  Under #704 alone it stayed open [S12].
- A folder moved before any guard check or bridge start has seen it at its usual place [S18].
- A volume whose device number changes between boots: the old entry stops matching, and a new one is added [S18].
  The file's growth stays at a few entries per path (S6) only while device numbers are stable. A stale pair that
  later matches an unrelated folder makes that folder refused, which fails closed like inode reuse [S3, S6].
- A `KINDLED_HOME` pointed at a general-purpose folder (for example `~`) makes that folder's own `files/` refused for
  writes (S23).
- Identities carried to another machine by a restore or machine move of `KINDLED_HOME` can match unrelated folders
  there, which are then refused (the same class as inode reuse; #850).
- Inode reuse on Linux (ext4, XFS): a deleted protected folder's inode number can be given to a later, unrelated
  folder, which the guards then refuse for good, with no user reset. #704 keeps failing closed [S22].

## Deferred

- **Inode reuse on Linux** (S22): #850 looks for a fix, starting with pruning a persona's entries when the brain
  deletes that persona.

- **Moved protected files** (S12): resolved by #847, which now remembers a protected single file's identity, so
  one moved out of its usual path is recognised by both guards. See the #847 spec.

## Acceptance

| Sheet | Check | Before ship? |
|---|---|---|
| S3, S7, S10 | On a temp `HOME` with `~/.ssh` and an approved notes folder, the guard checks a write, which remembers `~/.ssh`. Then `~/.ssh` is moved into the notes folder. A create into it is refused by `check_write_target` at propose and by `commit_note`. With `check_write_target` bypassed, it is refused by `dir_fd_denied` at commit. The same test without the remember step lets the write through, which shows the oracle can fail. | yes |
| S15, S16 | With `~/.ssh` remembered and then moved into a readable folder, `read_file` refuses a file inside it, and `list_directory` refuses its children. Without the remember step, both let it through. | yes |
| S16 | Another persona's folder, remembered and then moved out of `personas/`, is still refused by the read guard. This persona's own folder is never refused by the read guard. | yes |
| S6, S10 | After the move, a fresh `~/.ssh` is created and checked. The moved folder is still refused. | yes |
| S12, S18 | (Amended by #855: a symlinked `~/.ssh` now has its target remembered, so the notes folder it points to stays refused after the link is gone; see the #855 spec.) A missing protected path records nothing, and its existing parent (`$HOME`) is never recorded. A protected file (`~/.zshrc`) records no folder identity; since #847 its own identity is stored under separate `file:` keys (see the #847 spec). | yes |
| S21 | After the move, a symlink (and, separately, a dangling link) put at `~/.ssh` leaves the moved folder refused at propose, at commit and by the read guard. So does a link swapped in for a folder above a protected path (`~/.config` for `~/.config/gh`). Since #855 the link's own target is remembered too. | yes |
| S23 | A write card targeting `<KINDLED_HOME>/files/protected_identities.json` is refused at propose. | yes |
| S7, S19 | With `write_guard._is_windows` patched to true, the Windows commit path (`_open_by_path`) refuses a write into a moved, remembered `~/.ssh`. | yes |
| S16, S19 | A home reached through a symlink: an entry written by the write guard and one written by the read guard for the same folder share the resolved key, and a folder remembered under one spelling of HOME and moved is refused when checked under the other. This persona's own folder, remembered by the write guard, is never refused by the read guard. | yes |
| S17 | A check whose folders are all already remembered (and, since #847, whose protected files' identities are already stored) does not take the lock and does not write the file. | yes |
| S5 | Bridge start remembers the protected folders: after the bridge starts, the file holds `~/.ssh`'s identity. | yes |
| S8, S10, S17 | An unreadable identities file is read by the check as empty. The remember step sets it aside and starts fresh. A write into a folder that is not protected still succeeds, and one into `~/.ssh` at its usual path is still refused. A write failure in the remember step does not change either guard's answer. | yes |
| S9, S13 | With the lock held elsewhere, a check gives up remembering after the 0.5 s wait and still refuses an already-remembered folder. | yes |
| S14, S19 | Repeated write failures within an hour log one warning. | yes |
| S19 | Bad content in the file is set aside and starts fresh. An I/O fault on the re-read leaves the file untouched. One malformed entry is dropped and the rest are kept. | yes |
| S20 | Bridge start remembers both guards' folder lists, and the remember call runs off the event loop. | yes |
| S1 | The existing write-guard, read-guard and commit tests (#594, #607, #694, #695, #699, #703) pass unchanged. | yes |

## Wiring

No new organ.
- **Reads:** the protected locations each guard already knows.
- **Feeds:** the same refusals as today, at every caller of the guards: `propose_write`, `commit_note`, `commit.py`,
  the `/persona/config/notes` probe, `read_file` and `list_directory`.
- **The identities file** is read only by the two guards.

## Invariants

| Invariant | Holds? | Where |
|---|---|---|
| I1, the user surface | holds | no setting. The protected lists are today's (S1, inherited, used as they are: derived), plus one internal folder, `<KINDLED_HOME>/files` (S23). The lock wait is an internal constant (S13) |
| I5, older brain reads state | holds | a new file, which an older brain ignores |
| I14, macOS, Windows and Linux | holds | `os.lstat` gives `st_dev`/`st_ino` on all three (the NTFS file index on Windows); inode 0 is skipped (S18), and junctions were skipped (S19) until #855, which follows them like symlinks; the remembered comparison sits in `_denied`, which the Windows commit also uses (S19); keys are stored in both spellings (S21); `locked_within` polls the non-blocking lock on POSIX and Windows; `dir_fd_denied` stays POSIX as today; the file is UTF-8 through `json_io`. A device number that changes between boots is not covered (S18) |
| I16, a canary for an invariant | holds | the S3/S7 and S15/S16 tests run the real move through every guard check |
| the others | n.a. | no organ, memory store, cadence, prompt or overlay change |

## Build

- **The loop:** guarded-change [S11].
- **Overlap:** #827 (ours) changes a marker line in `brain/files/commit.py`.
- **Left to the builder:**
  - the helper names, and whether the two guards share one lookup helper (a shared module beside `path_identity.py`
    is the natural home);
  - the bridge-start hook point;
  - the snapshot type `denied_stats` returns;
  - the log key and message.
