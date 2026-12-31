# Installing NellFace

NellFace is open source and ships **unsigned** — we don't pay for an
Apple Developer ID or a Microsoft code-signing certificate. Your
operating system's first-launch security warnings will reflect that.
Below are the steps to launch the app despite the warnings, per
platform. The app itself is the same regardless of which path you
take.

> **Downloadable platforms today:** the public release ships a macOS
> Apple Silicon DMG (`Companion.Emergence_<version>_aarch64.dmg`),
> Windows x64 installers (`.exe` and `.msi`), and Linux x86_64
> packages (`.AppImage` and `.deb`). There is no downloadable Intel
> macOS DMG yet; Intel Mac users should build from source until a
> reliable Intel runner is available.
>
> macOS remains the most live-tested desktop path. Linux + Windows
> bundles compile from the same source and now ship as downloadable
> alpha assets, but transparent chrome and persistent OS-service
> supervisor flows have less real-machine validation than macOS.
> `nell service install` is implemented via `systemd --user` on Linux
> and Task Scheduler on Windows; treat those as alpha surfaces until
> they have more host smoke.

> **One external prerequisite on every platform:** you need
> [`claude`](https://docs.claude.com/en/docs/claude-code/setup) (the
> Claude CLI) on your `PATH`. NellFace shells out to it for the LLM
> provider, using your existing Claude Code subscription. If you don't
> have it installed, the brain still boots but can't chat.

> **Disk space and the first start (v0.0.43 or newer):** the app downloads
> the models for memory search once, about 5 GB in all: 2.2 GB first, the
> rest later in the background. You can chat while it runs; until the first
> model has arrived, memory search uses keywords only. The models run on your
> computer; `nell paths` shows the cache folder they are kept in.
> When you come from an older version, the first start also recalculates her
> feelings from her memories, and the window shows how far it is.

---

## macOS

### Download
Grab `Companion.Emergence_<version>_aarch64.dmg` (Apple Silicon / M1+)
from the Releases page. Intel macOS users should build from source
until a reliable hosted Intel runner is available.

### Open the .dmg and drag Companion Emergence.app to Applications

### First launch

You'll see one of two warnings:

**"NellFace can't be opened because it is from an unidentified developer"**

1. Open Finder → Applications → right-click `Companion Emergence.app` → **Open**
2. Click **Open** in the confirmation dialog
3. macOS remembers the choice; subsequent launches use the dock /
   double-click as normal

**"NellFace cannot be opened because the developer cannot be verified"**

This is the newer Sequoia/Tahoe wording. Slightly different bypass:

1. Try to launch normally (it'll fail)
2. Open **System Settings → Privacy & Security**
3. Scroll to the message about NellFace and click **Open Anyway**
4. Confirm with your password

### Or, the terminal route

If you'd rather skip the GUI dance:

```bash
xattr -d com.apple.quarantine "/Applications/Companion Emergence.app"
```

That removes the Gatekeeper quarantine flag the .dmg added on download
and lets the app launch normally on the next click.

### Why the warning?

The .app *is* code-signed, just with an "ad-hoc" signature (the binaries
inside are intact and tamper-checked) rather than a paid Apple Developer
ID. Gatekeeper warns on first launch because it can't tie the signature
back to a known developer. Once you've confirmed once, macOS trusts it.

### What the wizard installs (macOS)

On the first wizard run after creating a persona, the app writes a
LaunchAgent at:

```
~/Library/LaunchAgents/com.companion-emergence.supervisor.<persona>.plist
```

`launchctl bootstrap` brings it up immediately and `launchctl
kickstart -k` starts the supervisor process. From that moment on the
brain (heartbeat / dreams / reflex / research / memory ingest) lives
under launchd's lifecycle — `KeepAlive` restarts it on crash, `RunAtLoad`
starts it at login, and **closing or rebuilding the desktop app does
not stop the brain**. The app reads `bridge.json` and reconnects to
the supervisor that's already running.

### CLI on PATH

The `nell` CLI ships inside the .app bundle, but the wizard also
installs a symlink at `~/.local/bin/nell` so you can run it from
Terminal. If `nell --version` doesn't work, open the **Connection**
panel and click **install nell to ~/.local/bin**, then open a new
Terminal window. (The same dir is where Anthropic's `claude` installer
puts its binary, so it's almost certainly already on your shell PATH.)

To verify or manage the agent:

```bash
nell service status --persona nell      # installed? loaded? pid?
nell service doctor  --persona nell     # preflight (claude path, etc.)
nell service uninstall --persona nell   # remove (data is preserved)
launchctl list | grep companion-emergence
```

Logs land in `~/Library/Logs/companion-emergence/supervisor-<persona>.{out,err}.log`.

If the wizard install failed for any reason (an unusual `~/.local/bin`
layout, a launchctl quirk, etc.), the wizard's success pane shows the
stderr inline and the brain falls back to the legacy "spawned by the
desktop app" lifecycle. You can retry from the Connection panel's
**install launchd supervisor** button or from the terminal once the
CLI symlink is in place:

```bash
nell service install --persona nell
```

---

## Windows

### Download
Grab `Companion.Emergence_<version>_x64-setup.exe` or
`Companion.Emergence_<version>_x64_en-US.msi` from the Releases page.

### First launch

**SmartScreen: "Windows protected your PC"**

1. Click **More info** in the dialog
2. Click **Run anyway**

That's it. Subsequent launches don't show the warning.

### If Windows Defender flags the binary

Defender occasionally false-positives unsigned installers. If it
quarantines the file:

1. Open **Windows Security → Virus & threat protection**
2. Find the entry for NellFace under **Protection history**
3. Click **Actions → Allow**

### Why the warning?

Same reason as macOS: SmartScreen reputation is built around
code-signing certificates from a CA. We don't have one (yet), so
Windows shows the prompt.

---

## Linux

### .deb (Debian / Ubuntu)
```bash
sudo dpkg -i Companion.Emergence_<version>_amd64.deb
# fix any missing deps:
sudo apt-get install -f
nellface
```

### AppImage
```bash
chmod +x Companion.Emergence_<version>_amd64.AppImage
./Companion.Emergence_<version>_amd64.AppImage
```

Linux generally doesn't gate on signatures the way macOS / Windows
do, so there's no first-launch dance.

---

## Build from source

Building locally bypasses every signing question:

```bash
git clone https://github.com/<your-fork>/companion-emergence
cd companion-emergence
uv sync --all-extras                    # python deps + pytest/ruff/coverage
cd app
pnpm install                            # node deps
pnpm tauri build                        # produces a local .app / .deb / .msi
```

`--all-extras` pulls in `pytest`, `ruff`, and `coverage` so the dev
loop works (`uv run pytest`, `uv run ruff check .`). Plain `uv sync`
gives a runtime-only environment.

The bundled binary lands at
`app/src-tauri/target/release/bundle/<platform>/`. Locally-built
artifacts inherit the trust of your own machine's keychain so they
launch without warnings.

---

## The `nell` command on Linux and Windows

> **Needs v0.0.43 or newer.** In v0.0.42 and older, the **install nell**
> button works on macOS only.

The Connection panel's **install nell** button (Terminal section)
puts `nell` on your PATH on every platform:

- **Linux `.deb`:** the same `~/.local/bin/nell` symlink as macOS. A
  `nell` you installed yourself (a file or a symlink) is never
  overwritten. On Debian and Ubuntu, `~/.local/bin` joins your PATH at
  login only if it already existed, so sign out and back in if `nell`
  is not found.
- **Linux AppImage:** `~/.local/bin/nell` is a small script that runs
  your AppImage file in a command-line mode, which hands off to the
  bundled `nell`. The setup wizard creates it at the end of a fresh
  install (or click the button later), and the app refreshes it on
  every launch in case you moved the AppImage. An AppImage running
  without FUSE (extract-and-run mode) gets no shortcut: the app says
  why and what to do (install FUSE, `libfuse2` on Debian and Ubuntu,
  or use the `.deb`).
- **Windows:** the setup wizard (or the button) writes a small
  `nell.cmd` in `%LOCALAPPDATA%\CompanionEmergence\bin` that calls the
  bundled `nell.bat`, and adds that folder once to your user PATH (no
  admin rights, no symlinks). Open a new Command Prompt or PowerShell
  window afterwards. Arguments containing `&`, `^` or `%` don't pass
  through cmd.exe unchanged, the same limit as `nell.bat`.
- Uninstalling the app leaves the shortcut (and its Windows PATH entry)
  behind. Delete `~/.local/bin/nell`, or on Windows the
  `CompanionEmergence` folder and its PATH entry, if you want it gone.
- The AppImage "portable home" mode (a `<file>.home` folder) makes the
  app see that folder as `$HOME`, so the shortcut is written there.

The background service on Linux is `systemd --user` and on Windows a
per-user Task Scheduler task (no admin rights). Install it from the
Connection panel, or with `nell service install --persona <name>`. The
AppImage has no background service: the app starts the brain itself when
you open it. On Debian or Ubuntu, the `.deb` has the service.

---

## Updating

Press **Check for updates** in the app's Connection panel.

- **A new release of the app:** macOS, Windows and the Linux AppImage offer
  **Download & Install**. A `.deb` install shows a link to the release page:
  download the new `.deb` and install it with `sudo dpkg -i`.
- **A newer brain between releases (v0.0.43 or newer):** the panel offers
  **End conversation and update the brain**. The app checks the signature and
  installs the new brain beside the one that came with the app. **Use the
  release brain** takes you back. `nell update` does the same in a terminal.
- **Linux, from the v0.0.42 AppImage:** download the v0.0.43 AppImage from the
  release page instead. The brain in the old one can't start.

---

## Updating between releases

To run what is on `main` (or any ref) without waiting for a tag:

```bash
bash scripts/update.sh --persona <name>              # from a source checkout
bash scripts/update.sh --persona <name> --dry-run    # print the plan first
```

Needs `git` and `uv` on `PATH`. It stops the supervisor, applies the
update to the install behind `nell` (a source checkout or the desktop
app's bundled runtime, found via `nell paths install_root` or, on older
installs, the `python3` beside `nell`), checks `nell --version`, and
starts the supervisor again. Linux `.deb` installs ask for `sudo`
before anything stops, and use it for the install steps only
(AppImages are read-only: download the new one). macOS `.app` installs
need `--allow-app-rewrite` (rewriting the bundle invalidates its
signature). `update.sh` doesn't run on Windows (the bundled runtime has no
bash). Since v0.0.43, the app's brain update and `nell update` cover
Windows instead (#286).

---

## Verifying the binary

If you want to confirm what you downloaded matches what we shipped,
download the matching `SHA256SUMS-*.txt` asset from the same Release:

```bash
# macOS
shasum -a 256 -c SHA256SUMS-macos-arm64.txt

# Linux
sha256sum -c SHA256SUMS-linux-x86_64.txt

# Windows (PowerShell)
Get-Content .\SHA256SUMS-windows-x86_64.txt
Get-FileHash .\Companion.Emergence_<VERSION>_x64_en-US.msi -Algorithm SHA256
Get-FileHash .\Companion.Emergence_<VERSION>_x64-setup.exe -Algorithm SHA256
```

Compare the PowerShell hashes against the `SHA256SUMS-windows-x86_64.txt`
values. macOS/Linux `-c` does that comparison automatically.

---

## Why open-source means warnings

Code-signing certificates aren't free — Apple Developer is ~$99/yr,
EV code-signing certs are ~$300/yr — and we're choosing to keep this
project free instead of charging for it to cover those fees. The
trade-off is that you, the user, see one extra dialog on first launch.

That dialog isn't telling you something is wrong with the app. It's
telling you the OS doesn't recognize the publisher. The app's
integrity is sealed (all binaries are tamper-checked at launch) — the
unknown bit is just *who* signed it. Once you confirm once, the OS
trusts the app permanently for that user.

If you'd prefer a signed build, you can self-sign locally (the
`Build from source` path above), or set up your own Apple Developer
ID / Microsoft cert and rebuild via the CI workflow with your
credentials.
