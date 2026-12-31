# Cross-platform validation — living checklist

macOS arm64 is the primary target and the only platform with a dev host + CI
that compiles the `#[cfg(target_os="windows")]` arm. Windows and Linux changes
therefore ship **test-verified-on-macOS-only** and sit as open VALIDATION GAPS
until a designated user confirms post-ship. This is structural (no runner), so
it can't be closed in CI — but the gaps must not be *forgotten*. `release-review`
reconciles this list each release.

## Standing gates (run before every tag)

- `bash scripts/release_preflight.sh <tag>` — the CI validate gate locally. It judges pytest by exit
  status and `FAILED`/`ERROR` lines (`scripts/pytest_verdict.sh`) and runs the lint below.
- `python scripts/lint_windows_pitfalls.py --strict` — static check for the known Windows
  subprocess/kill footguns. Blocking: both the preflight and `tests/unit/scripts/test_lint_windows_pitfalls.py`
  fail on a finding. A reviewed, safe site carries `# windows-lint: ok -- <reason>`; anything else needs
  a fix. Review each finding against the gotchas below.

## Open validation gaps (from the deferred ledger)

Each row: what shipped test-verified-only, which platform confirms it, and the
deferred-ledger item. Move a row to "Confirmed" (with the version + validator)
once a real machine validates it.

| Area | Platform | Ships as | Ledger |
|---|---|---|---|
| Memory-free `claude` working directory (#122) — on Windows both candidates (`%LOCALAPPDATA%\Temp`, `%LOCALAPPDATA%\hanamorix\companion-emergence`) sit under `%USERPROFILE%`, so a profile-level `.claude\CLAUDE.md` still reaches the companion; the bridge WARNs at start. Validator probe: from the directory the bridge logs, run `claude -p --model haiku "If any text in your context contains <a string unique to your global CLAUDE.md>, quote that line; else reply NONE"` and report. | Windows | fix shipped for macOS/Linux; Windows tracked in #252 | 122 |
| Windows bridge shutdown (pythonw / schtasks / `--force`) | Windows | test-verified on macOS; a Windows user confirms post-ship | 39 |
| In-app brain update — Check → Update → Use the release brain (#286). Steps in #309. macOS passed with 0.0.43, on 2026-12-30 with a local server and on 2026-12-31 with the build GitHub signed (see "Confirmed"). Left to do: the whole run on Windows and Linux. Also close the window once mid-update: the next launch must finish the update, roll it back with a notice, or offer "Use the release brain" (#335). | Windows, Linux | unit/contract/CI-tested (overlay e2e on all three runners; minisign proof on the #307 PR run) | #309 |
| In-app app update (#966, #967): right after a release is published, press **Check for updates**, then **Download & Install**, in the release before it. macOS passed with 0.0.42 to 0.0.43 (see "Confirmed"). Windows `setup.exe` install: no administrator prompt, and one entry under installed apps. Windows `.msi` install: still updates through the `.msi`. | Windows | never pressed in a published release on Windows | 966, 967 |
| True Windows SCM host (vs Task Scheduler) | Windows | deferred | 38 |
| Updater `scripts/update.sh` (#179) — bash; the bundled Windows runtime ships no bash | Windows | bundled Windows installs update in the app (Check for updates → brain row, #286 — live validation pending) or with `nell update`, both into the overlay (proved by `scripts/overlay_e2e.sh` on windows-2022); `scripts/update.sh` stays bash for source/dev installs. #255 closed by #286 slice 4 | — |
| Linux x86_64 real-machine click-through (systemd `--user` install, install-shape) | Linux (Kubuntu 26.04 validator) | code shipped v0.0.15-alpha.3; awaiting manual pass | 7 |
| systemd install test `LoadState=loaded` + `UnitFileState=enabled` assertions (#160 / #164) | Linux with a live `systemd --user` | reasoned, not executed: self-skips on macOS and on GitHub ubuntu runners; first executes on the Kubuntu validator's run | 164 |
| The app on a real Linux or Windows desktop, with the real Claude: sign in with Authorize, have one whole chat, close and reopen the app, chat again (#412, #1099). No tester was available for 0.0.43. | Windows, Linux (`.deb` and AppImage) | on 2026-12-31 all of this passed on fresh GitHub machines, with mouse and keyboard in the real window of the installed 0.0.43 and a stand-in `claude`: `setup.exe` on Windows Server 2022, `.msi` on Windows Server 2025, `.deb` and AppImage on Ubuntu 22.04 and 24.04 ([run](https://github.com/hanamorix/companion-emergence/actions/runs/52965949700)) | 412, 1099 |
| AppImage offers no service install (#411, #924): open the Connection panel in the AppImage. Expect no **install systemd supervisor** button, the note about the `.deb` for Debian or Ubuntu, and removal commands naming the persona. In a `.deb` install started from another AppImage's terminal (`APPIMAGE` set), expect the button. | Linux (AppImage, `.deb`) | unit-tested on macOS and CI; never clicked through on a real Linux machine | 411, 924 |
| `nell service uninstall`, with and without `--keep-plist` (#924): after a `nell service install`, uninstall and check that the unit or task is gone from `systemctl --user` or Task Scheduler and that the config file is removed, or kept with the flag. On Windows also with a task this user may not delete (create it as an administrator): it must fail and say so, which relies on `schtasks /Query` listing that task. | Linux, Windows | unit-tested with the service manager stubbed; never run against a real one | 924 |
| Kindled-link cross-machine (peer-to-peer over a real relay) | any 2 machines | EXPERIMENTAL, unvalidated cross-machine | 51 |
| Links that open the browser (#938): "Open sign-in page" in the clean sign-in prompt, and "Visit releases page" in the Connection panel of a `.deb` install when an update is available. Each must open the default browser, once. In the AppImage, try it with the browser closed as well: the packed `usr/bin/xdg-open` (`app/src-tauri/appimage/xdg-open`) must start it without the AppImage's libraries. The address under each link must be selectable. The sign-in link opens the browser on macOS (see "Confirmed"). | Windows, Linux (`.deb` and AppImage) | the sign-in link opened a browser from the installed 0.0.43 on GitHub's Windows and Ubuntu machines (2026-12-31); the release link and the AppImage with the browser closed beforehand on a real desktop are open | 938 |
| Brain clean-login spawn/stdin flow (`start_brain_login` 40-line URL scan) | Windows/Linux | macOS-live; on Windows and Linux only with a stand-in `claude` that prints the address in its second line (2026-12-31); 40-line cap may miss a longer banner | 65 |

## Confirmed

On a real machine, in the running app. A row can cover only a part of an open gap above; the gap then says what is left.

| Area | Platform | Version | Confirmed by |
|---|---|---|---|
| One whole chat, closing and reopening the app, sending an image, remembering something in a new conversation | macOS arm64 | 0.0.43 (84992e91d), 2026-12-30 | Hana |
| "Open sign-in page" opens the browser (#938) | macOS arm64 | 0.0.43 (84992e91d), 2026-12-30 | Hana |
| The `nell` shortcut and background service buttons in the Connection panel, with the brain running (#545) | macOS arm64 | 0.0.43 (84992e91d), 2026-12-30 | Claude Code, on Hana's Mac |
| In-app brain update: update, back to the release brain, a changed manifest, a server that can't be reached, a brain that can't start, and the window closed mid-update (#309, #335). Fetched from a local server with a throwaway key, so not from GitHub. The notice after a rollback at launch was outside the window at its default size | macOS arm64 | 0.0.43 (84992e91d), 2026-12-30 | Claude Code, on Hana's Mac |
| The window opens at 1176x680 with the shipped window settings, and the whole chat is visible (#1095) | macOS arm64 | 0.0.43 (6741c3bce), 2026-12-31 | Claude Code, on Hana's Mac |
| The old `learned_patterns.jsonl` moves into `patterns.db` at the first start, and the job merges patterns that mean the same, with the real search model and Haiku (#854) | macOS arm64 | 0.0.43 (6741c3bce), 2026-12-31 | Claude Code, on Hana's Mac |
| In-app brain update with the `brain-main` build that GitHub signed (bef03a863): offered, installed, one chat on it with the real Claude, back to the release brain; an older brain was not offered (#309) | macOS arm64 | 0.0.43 (4d4d59a5d), 2026-12-31 | Claude Code, on Hana's Mac |
| In-app app update from the published 0.0.42 to the published 0.0.43 (#966): offered, installed, the old brain stopped and the new one started, the settings file moved to `tunables.toml`, two stored memories kept, and used in a chat with Sonnet. A copy of the installed app outside `/Applications`, with a new test persona and no background service | macOS arm64 | 0.0.42 → 0.0.43 (bef03a863), 2026-12-31 | Claude Code, on Hana's Mac |

## Windows gotchas the linter guards (don't reintroduce)

- **Bridge listens on `127.0.0.1`, not `tauri.localhost`** (the latter broke CORS
  on Windows, v0.0.12-alpha.3).
- **Rust `nellbrain_home()` must equal Python `platformdirs`** exactly (v0.0.12-alpha.2).
- **Force UTF-8 encoding on every subprocess** — Windows default isn't UTF-8
  (v0.0.12-alpha.4). (Linter check 1.)
- **Heavy payloads via `--system-prompt-file` + stdin, never argv** — Windows
  `CreateProcess` caps the joined command line at 32,767 chars (WinError 206,
  v0.0.12-alpha.5).
- **`os.kill(pid, SIGTERM)` is TerminateProcess on Windows** — no cleanup, never
  writes `shutdown_clean`. Route through `BridgeShutdownController` (v0.0.33).
  (Linter check 2.)
- **Bare `print()` under pythonw** (Task Scheduler, no console) — `sys.stdout` is
  None → the write raises before logging is up → silent exit 1 (v0.0.37).
  Neutralised globally by `cli._harden_std_streams`; keep that hardening.
- **Windows Task Scheduler launches `pythonw.exe` windowlessly** + the provider
  spawns with `CREATE_NO_WINDOW` (no console flash).
