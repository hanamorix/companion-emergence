# Troubleshooting

## The "GDK popup" warning on Linux

If you launch NellFace from a terminal you may see:

```
(nellface:29789): Gdk-WARNING **: Tried to map a popup with a non-top most parent
```

This is **benign**. It comes from WebKitGTK's interaction with the KDE / GNOME
compositor and doesn't affect functionality. We don't suppress it because
filtering Tauri's stderr could swallow real errors. The upstream issue is
tracked at <https://gitlab.gnome.org/GNOME/gtk/-/issues/> — search for
"non-top most parent".

## Auto-update isn't working on Linux

Auto-update is **AppImage-only**. If you installed the `.deb` package on
Debian / Ubuntu / Kubuntu, you'll see a "Visit releases page" link instead of
the "Download & Install" button in the Connection panel — click it to grab
the newer `.deb` and install it manually (`sudo dpkg -i companion-emergence_*.deb`).

If you're running the AppImage and update still hangs:
- Ensure the AppImage is executable: `chmod +x Companion.Emergence_*.AppImage`
- Move it out of read-only locations (e.g. anywhere under `/opt/` set up by
  another package manager)
- Run from a writable location (typically `~/Downloads/` or `~/Applications/`)

## The window says "bridge down" after a while

Without the background service, her brain stops by itself after 30 minutes without a chat, even while the window is open. Nothing is lost. Press **Restart the brain** in the Connection panel, or close and reopen the app. With the background service installed, the brain keeps running.

## The background service will not install from an AppImage

An AppImage runs from a temporary folder (`/tmp/.mount_*`) that disappears when the app closes, so a systemd service pointing into it could not start. So the Connection panel offers no **install systemd supervisor** button in the AppImage; it shows the removal commands below instead. `nell service install` refuses for that reason and leaves any installed service as it was, with or without `--dry-run`, when the `nell` it would use is inside that folder. Typed through the AppImage's `nell` terminal shortcut, when `~/.local/bin/nell` is the first `nell` on your PATH, it is not refused: the service then runs the shortcut script (`~/.local/bin/nell`). Nobody has tested that way yet, on any Linux.

On Debian or Ubuntu, install the `.deb` package to run the brain as a background service. Elsewhere, such as on Fedora or Arch, there is no tested background service from the AppImage yet. With the AppImage you do not need the service: with none installed, the app starts the brain itself when you open it.

An earlier version could install a service that points into the temporary folder. **While that service is installed, the app may not be able to start the brain**, because it starts an installed service only through systemd. To check (replace `<persona>` with your companion's name):

```sh
grep ExecStart ~/.config/systemd/user/companion-emergence-<persona>.service
```

The service is broken if that line contains `.mount_` or `appimage_extracted_`. A line that names another path is not this problem. To remove a broken one:

```sh
systemctl --user disable --now companion-emergence-<persona>.service
rm ~/.config/systemd/user/companion-emergence-<persona>.service
systemctl --user daemon-reload
```

`nell service uninstall --persona <persona>` does the same. It failed on Linux in earlier versions; the commands above work on any version.

## Where are the logs?

On macOS: `~/Library/Logs/companion-emergence/`
On Linux: `~/.local/state/companion-emergence/log/`
On Windows: `%LOCALAPPDATA%\hanamorix\companion-emergence\Logs\`

Run `nell paths` to see the exact resolved values on your machine, or set the `KINDLED_HOME` environment variable to override the root.

Key files to look at:

- `<persona>/bridge_starts.jsonl` — one line per bridge start: the time and the build that started (see the next section)
- `<persona>/heartbeats.log.jsonl` — every heartbeat tick (autonomous body loop)
- `<persona>/dreams.log.jsonl` — every dream (offline reflection)
- `<persona>/soul_audit.jsonl` — soul-review decisions (kept forever)
- `bridge-<persona>.log` — bridge daemon stdout / stderr (in the log dir above)
- `cli.log` — the details behind the `WARNING: …` and `ERROR: …` lines a `nell` command prints in a terminal, tracebacks included (in the log dir above). The terminal shows one line per warning, and names this file after the first. When the file passes 5 MB it is compressed to `cli.log.1.gz`, and three of those are kept. Two things don't go here: what a running bridge logs (that is in `runtime-<persona>.log`) and a command that stopped on an unexpected error (next line)
- `cli-crash.log` — the traceback of a `nell` command that stopped on an unexpected error (in the log dir above)

When a memory's text in the database is damaged (not valid UTF-8), SQLite would put that text in its error message. The brain leaves it out: the line reads `Could not decode to UTF-8 (text left out)`, and in a log the traceback shows which read failed. A log written by an older version can still hold such a text, so read it through before you share it. The other logs hold her own words by design (dreams, soul reviews, tool calls).

## Which build is running, and which one was?

The release version (`0.0.43`) stays the same for every build made between two releases. The build identity adds the commit: `0.0.43+g1a2b3c4d5e6f (main 12) (built 2026-12-24T01:02:03Z)`.

- `.modified` after the commit means the brain's files differed from that commit when it was built, or, in a checkout, when the process started.
- `+unknown` means the commit could not be found: a build made outside a git checkout, or a checkout where git is missing or took too long.
- `(main 12)` is main's number: the copy with the higher number is newer. `side branch` means that the copy was made from another branch than main. `main unknown` means that the number could not be read.
- A brain that runs straight from a checkout has no build date.

Where to see it:

- **Now:** `nell --version` (the version on stdout, the build on stderr), `nell status`, or "Brain build" under Updates in the app's Connection panel.
- **On a given day:** find the last line in `<persona>/bridge_starts.jsonl` before that time. `nell status` prints the last three. When the file passes 128 KB it becomes `bridge_starts.jsonl.1`, replacing the older one, and a new file starts. The bridge's runtime log says the same in its `bridge starting:` line. Starts from before this record existed are not in it.

It holds no path, user name or computer name, so it is safe to paste into a bug report.

## Going back to an older backup of a database

The app keeps two backups of each database in the kindled's folder, beside the database. `<database>.bak1` is made about once an hour. `<database>.bak2` is taken from it about once a day. The date on a `.bak2` file is when it was taken. What is in it is older: about an hour of use, or longer if the app was off. The app never puts a `.bak2` back by itself. When the disk is nearly full, the app takes no new `.bak2`. If there is no room for a new `.bak1`, and deleting the `.bak2` would make enough, the app deletes it and says so in the damage report. So a `.bak2` can be much older, or not there at all.

Do not copy a `.bak2` back for `kindled_link.db`. The app does not notice that the file is old, so a link you have since blocked can work again, and a message number can be used twice.

1. Check that the `.bak2` files are there. For memories and links you need both `memories.db.bak2` and `hebbian.db.bak2`.
2. Quit the app and stop the background service: `nell supervisor stop --persona <name>`
3. Move these out of the folder and keep them. If `database_damage.json` is there, move it first.
   - For memories and links, always all of these: `memories.db`, `hebbian.db`, every file whose name begins with `memories.db-` or `hebbian.db-`, `memories.db.bak1`, `hebbian.db.bak1`, `db_pair_copy.json` and the folder `change_log`.
   - For another database: `<database>`, every file whose name begins with `<database>-`, and `<database>.bak1`.

**Warning:** do step 4 before you start the app. If the app starts without these copies, it makes an empty database, and within a day it can write that over the backups that are still in the folder. Then only the files you moved out are left.

4. Copy (do not rename) each `.bak2` to the database's own name. For example, copy `memories.db.bak2` to `memories.db`.
5. Start the app. If it does not start, a repair that failed may still be waiting to try again. Wait 10 minutes and start it again.

After putting back memories and links, the health report (`nell health show`) has a line for each of the two change logs, marked `alarmed_unrecoverable`. That is expected.

What was saved since the older backup is only in the files you moved out. If `db_pair_copy.json`, `change_log` and the `.bak1` files stay where they are, the app takes the older file for damaged and puts the newer backup back over it.

## Memories forgotten before the #362 fix

Until #369, the forgetting pass treated a memory that soul review had accepted like any other. It could fade the memory, and later drop it, even though a crystallisation was built on it. #369 stops that going forward. It does not bring back what was already lost. In a read-only check of one long-lived persona, about 40% of its soul-accepted memories were already gone and none were mid-fade. The crystallisations themselves are intact. The episodic memories behind them are what went.

What you can get back depends on how far the memory got:

| State when the bug hit | Original text kept? | How to get it back |
|---|---|---|
| `fading` | Yes, in `content_snapshot`. | With a copy of the persona directory from before the loss, `nell recover --persona <name> --from <that copy>` un-fades a memory that is faded in the live database and present in the copy. Without a copy there is no command: `MemoryStore.unfade(memory_id)` restores it. The forgetting pass will not do it either way: exempt memories are skipped before any state change, so a faded exempt memory stays faded. Quit the app and stop the bridge first (`nell supervisor stop --persona <name>`), for the reason `nell recover` does below. |
| `lost` (hard-deleted) | Usually not. The graveyard (`forgotten_memories.jsonl`) keeps only the summary written when the memory faded, its emotions and its hebbian neighbours. The exception is a memory the dedup sweep removed: its full record is in `consolidation_archive.jsonl` (the `target` field), written before the row was deleted. | `nell recover --persona <name>` restores summary stubs (see below). To get the original text back you need either that archive entry or a copy of the persona directory from before the loss: `nell recover --persona <name> --from <that copy>`. |

### What `nell recover` does here

The app's Connection panel has a **Recover memories…** button. Opening it runs `nell recover --dry-run` and shows "N memories to restore, N to un-fade"; **Restore now** then runs the real command (`--from` is added if you gave it a folder; leave the folder blank to restore from the graveyard). The button never passes `--force`, and the bridge is running while the app is open, so the real run exits with "Bridge appears to be running". A terminal run refuses for the same reason. To restore: quit the app, run `nell supervisor stop --persona <name>`, then run `nell recover` from a terminal. Opening the app again starts the bridge.

- With no `--from`, it works from the graveyard. It restores a summary stub for **every** graveyard entry that is not in `memories.db` and has a creation timestamp. It cannot be limited to soul-linked memories.
- Run `--dry-run` first to see the counts. It writes nothing.
- It refuses to run while the bridge looks live, because it must not race the forgetting pass. `--force` overrides that.
- Before it writes, it copies `memories.db`, `hebbian.db` and `emotion_vocabulary.json` into `recover-backup-<UTC timestamp>/` in the persona directory.
- It rewrites `source-manifest.json`: `migrated_at_utc` and `lived_age_hours_at_migration` are set to now. That restarts the import grace, so every memory created before the recovery is exempt from fading for 7 lived days (`IMPORT_GRACE_LIVED_HOURS` in `brain/forgetting/policy.py`), not only the ones it restored. Know that before running it on a live persona.
- Restoring summary stubs into a live persona changes what she remembers. That is the persona owner's call, so nothing runs it automatically.

### What does not help

The accepted candidate in `soul_candidates.jsonl` keeps the text the soul review saw. In the persona that was checked, that text was longer than the graveyard stub in only about 5% of cases, so it rarely recovers more than the stub does.

### Known unknown

Some soul-accepted memory ids are in neither `memories.db` nor the graveyard. `consolidation_archive.jsonl`, which the dedup sweep and the consolidation gate write, did not account for them in the sample checked. The cause has not been identified. It is tracked in #394.
