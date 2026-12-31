//! NellFace — Tauri 2 backend.
//!
//! Commands the frontend invokes:
//!   - get_bridge_credentials(persona)  — read <persona>/bridge.json
//!   - read_app_config()                — read <NELLBRAIN_HOME>/app_config.json
//!   - write_app_config(config)         — write same
//!   - ensure_bridge_running(persona)   — spawn `nell supervisor start` if not live
//!   - run_init(args)                   — shell out to `uv run nell init` for the wizard
//!   - list_personas()                  — list <NELLBRAIN_HOME>/personas/* dirs
//!
//! Everything else (state polling, chat) is plain HTTP from the frontend
//! and goes via the bridge daemon (see brain/bridge/server.py).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde::{Deserialize, Serialize};

mod brain_update;
mod install_shape;
pub mod launch_log;

#[derive(Debug, Serialize, Deserialize)]
pub struct BridgeCredentials {
    pub port: u16,
    pub auth_token: Option<String>,
    pub pid: Option<i32>,  // None for older bridges that didn't write pid
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct AppConfig {
    /// Currently-selected persona; null on first launch (wizard fires).
    pub selected_persona: Option<String>,
    pub always_on_top: bool,
    pub reduced_motion: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct InitArgs {
    pub persona: String,
    pub user_name: Option<String>,
    pub user_pronouns: Option<String>,
    pub voice_template: String,
    pub migrate_from: Option<String>,
    pub force: bool,
    /// The chat model the user typed in the wizard, or None to keep the install's current setting (the model is
    /// one install-wide setting the brain owns, so the app never names a default of its own).
    pub model: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct InitResult {
    pub success: bool,
    pub stdout: String,
    pub stderr: String,
    pub exit_code: i32,
}

/// Resolve the companion-data home directory, honoring env vars then
/// platformdirs (matches brain.paths).  On Windows, platformdirs
/// uses LOCALAPPDATA\\hanamorix\\companion-emergence, not the
/// Roaming profile that dirs::data_dir() returns.
///
/// Priority order (mirrors brain/paths.py — v0.0.12-alpha.2 lesson:
/// Rust and Python must resolve the same path):
///   1. KINDLED_HOME — canonical as of v0.0.13
///   2. NELLBRAIN_HOME — backwards-compat fallback through v0.0.13 series;
///      will be removed in v0.0.14
///   3. platformdirs default
pub(crate) fn nellbrain_home() -> Result<PathBuf, String> {
    // KINDLED_HOME is canonical as of v0.0.13. NELLBRAIN_HOME stays as
    // backwards-compat fallback through v0.0.13 series; removed in v0.0.14.
    // Matches brain/paths.py priority order — Python and Rust must agree on
    // the resolved path (v0.0.12-alpha.2 lesson).
    if let Ok(home) = std::env::var("KINDLED_HOME") {
        return Ok(PathBuf::from(home));
    }
    if let Ok(home) = std::env::var("NELLBRAIN_HOME") {
        return Ok(PathBuf::from(home));
    }
    #[cfg(target_os = "windows")]
    {
        let local = std::env::var("LOCALAPPDATA")
            .map_err(|_| "LOCALAPPDATA not set".to_string())?;
        return Ok(PathBuf::from(local).join("hanamorix").join("companion-emergence"));
    }
    #[cfg(not(target_os = "windows"))]
    {
        let base = dirs::data_dir()
            .ok_or_else(|| "could not resolve user data dir".to_string())?;
        Ok(base.join("companion-emergence"))
    }
}

/// Mirror of brain.setup's persona-name validation. Anything outside
/// `[A-Za-z0-9_-]{1,40}` is rejected — defends against renderer
/// compromise constructing path-traversal segments before any
/// std::fs::read_to_string sees them.
fn validate_persona_name(persona: &str) -> Result<(), String> {
    if persona.is_empty() || persona.len() > 40 {
        return Err(format!(
            "persona name must be 1..=40 chars (got {} chars)",
            persona.len()
        ));
    }
    for c in persona.chars() {
        if !(c.is_ascii_alphanumeric() || c == '_' || c == '-') {
            return Err(format!(
                "persona name {:?} contains invalid character {:?} \
                 (allowed: A-Za-z0-9_-)",
                persona, c
            ));
        }
    }
    Ok(())
}

fn persona_dir(persona: &str) -> Result<PathBuf, String> {
    validate_persona_name(persona)?;
    Ok(nellbrain_home()?.join("personas").join(persona))
}

fn app_config_path() -> Result<PathBuf, String> {
    Ok(nellbrain_home()?.join("app_config.json"))
}

/// Parse a bridge.json file at the given path and return validated
/// credentials. Pure function — no Tauri dependency, takes a path.
/// Extracted from ``get_bridge_credentials`` so the parse path can be
/// unit-tested independently of the Tauri runtime (audit 2026-05-08 P4-3).
fn parse_bridge_credentials_at(
    bridge_json: &std::path::Path,
) -> Result<BridgeCredentials, String> {
    let raw = std::fs::read_to_string(bridge_json)
        .map_err(|e| format!("read {}: {}", bridge_json.display(), e))?;
    let parsed: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| format!("parse bridge.json: {}", e))?;
    // Audit 2026-05-07 P2-8: was `port_u64 as u16` which silently
    // wraps anything > 65535. A corrupt or hand-edited bridge.json
    // could then make the renderer hand the bridge token to an
    // unrelated local service. try_from rejects out-of-range and 0.
    let port_u64 = parsed
        .get("port")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| "bridge.json missing port".to_string())?;
    if port_u64 == 0 {
        return Err("bridge.json port is 0".to_string());
    }
    let port = u16::try_from(port_u64)
        .map_err(|_| format!("bridge.json port {} out of u16 range", port_u64))?;
    let auth_token = parsed
        .get("auth_token")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let pid = parsed
        .get("pid")
        .and_then(|v| v.as_i64())
        .and_then(|v| i32::try_from(v).ok())
        .filter(|p| *p > 0);
    Ok(BridgeCredentials { port, auth_token, pid })
}

#[tauri::command]
fn get_bridge_credentials(persona: String) -> Result<BridgeCredentials, String> {
    let dir = persona_dir(&persona)?;
    parse_bridge_credentials_at(&dir.join("bridge.json"))
}

/// Parse app_config.json at the given path with persona-name healing.
/// Pure function — extracted for unit testing (audit 2026-05-08 P4-3).
/// Missing file returns default; invalid JSON returns Err; valid JSON
/// with invalid ``selected_persona`` heals to None so the wizard fires.
fn parse_app_config_at(path: &std::path::Path) -> Result<AppConfig, String> {
    if !path.exists() {
        return Ok(AppConfig::default());
    }
    let raw =
        std::fs::read_to_string(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    let mut cfg: AppConfig =
        serde_json::from_str(&raw).map_err(|e| format!("parse app_config.json: {}", e))?;
    if let Some(persona) = &cfg.selected_persona {
        if validate_persona_name(persona).is_err() {
            cfg.selected_persona = None;
        }
    }
    Ok(cfg)
}

/// A file that cannot be read or parsed gets one line in the app's log, with the file and the error: it is on none of the
/// brain's lists, only the window reads it (#838 B33). Accepted edge (P4): the window then goes on without it, so its two
/// switches are back at their defaults.
#[tauri::command]
fn read_app_config(app: tauri::AppHandle) -> Result<AppConfig, String> {
    parse_app_config_at(&app_config_path()?).inspect_err(|e| brain_update::log_event(&app, "read app_config.json", e))
}

#[tauri::command]
fn write_app_config(config: AppConfig) -> Result<(), String> {
    if let Some(persona) = &config.selected_persona {
        validate_persona_name(persona)?;
    }
    let path = app_config_path()?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("mkdir {}: {}", parent.display(), e))?;
    }
    let serialized =
        serde_json::to_string_pretty(&config).map_err(|e| format!("serialize: {}", e))?;
    std::fs::write(&path, serialized).map_err(|e| format!("write {}: {}", path.display(), e))
}

/// Summary of one on-disk persona, surfaced to NellFace's boot picker.
/// `last_opened_at` (written by the bridge on startup) drives recency sort;
/// `has_memories_db` lets the picker flag incomplete/interrupted dirs.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct PersonaSummary {
    pub name: String,
    pub last_opened_at: Option<String>,
    pub has_memories_db: bool,
}

/// Walk a personas directory and return a summary per visible persona.
/// Pure function — extracted for unit testing (audit 2026-05-08 P4-3).
/// Filters out: ``<name>.new`` migrator working dirs, ``<name>.backup-*``
/// install-as archives, and dotfiles. Sorted by ``last_opened_at`` desc
/// (most-recently-opened first), falling back to name asc.
fn list_personas_at(personas_dir: &std::path::Path) -> Result<Vec<PersonaSummary>, String> {
    if !personas_dir.exists() {
        return Ok(vec![]);
    }
    let entries = std::fs::read_dir(personas_dir)
        .map_err(|e| format!("read {}: {}", personas_dir.display(), e))?;
    let mut out: Vec<PersonaSummary> = entries
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            if name.ends_with(".new") || name.contains(".backup-") || name.starts_with('.') {
                return None;
            }
            let persona_path = e.path();
            let has_memories_db = persona_path.join("memories.db").is_file();
            let last_opened_at = std::fs::read_to_string(persona_path.join("persona_config.json"))
                .ok()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                .and_then(|v| {
                    v.get("last_opened_at")
                        .and_then(|x| x.as_str())
                        .map(String::from)
                });
            Some(PersonaSummary {
                name,
                last_opened_at,
                has_memories_db,
            })
        })
        .collect();
    // Recency desc, then name asc. ISO8601 strings sort lexically = chronologically.
    out.sort_by(|a, b| match (&a.last_opened_at, &b.last_opened_at) {
        (Some(av), Some(bv)) => bv.cmp(av), // later timestamp first
        (Some(_), None) => std::cmp::Ordering::Less, // has timestamp → before one without
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.name.cmp(&b.name),
    });
    Ok(out)
}

#[tauri::command]
fn list_personas() -> Result<Vec<PersonaSummary>, String> {
    list_personas_at(&nellbrain_home()?.join("personas"))
}

/// Build the argv vector that ``install_supervisor_service`` passes to
/// ``nell service install``. Extracted so the argument-construction
/// logic (especially the optional ``--nell-path`` injection) is
/// covered by a deterministic unit test (audit 2026-05-08 P4-3).
///
/// ``client_origin`` is a caller-side label (``"launchd"`` on macOS,
/// ``"systemd"`` on Linux) used in tests to confirm the right backend
/// is selected. It is NOT forwarded as a CLI flag because
/// ``nell service install`` does not accept ``--client-origin``; the
/// Python backend bakes the origin directly into the generated service
/// configuration (plist / unit file).
fn build_service_install_args(
    persona: &str,
    bundled_nell: Option<&std::path::Path>,
    client_origin: &str,
) -> Vec<String> {
    // client_origin is not emitted into the args — the systemd/launchd
    // backends bake it into ExecStart / ProgramArguments respectively.
    // It is accepted here so callers and tests can assert which backend
    // path was taken without inspecting the generated config file.
    let _ = client_origin;
    let mut args: Vec<String> = vec![
        "service".to_string(),
        "install".to_string(),
        "--persona".to_string(),
        persona.to_string(),
    ];
    if let Some(path) = bundled_nell {
        args.push("--nell-path".to_string());
        args.push(path.to_string_lossy().to_string());
    }
    args
}

/// Resolve a Command that runs the `nell` CLI.
///
/// Production (Phase 7 bundle): app/src-tauri/python-runtime ships
/// inside Resources/. Path differs per OS because python-build-standalone
/// uses different layouts:
///   * macOS / Linux: Resources/python-runtime/bin/nell
///   * Windows:       Resources/python-runtime/Scripts/nell.bat
///
/// Dev (`pnpm tauri dev`): the bundled runtime usually isn't built,
/// so fall back to `uv run nell` against the source tree. Keeps the
/// dev iteration loop fast.
///
/// Strip the Windows `\\?\` / `\\?\UNC\` verbatim prefix. `Path::canonicalize`
/// and Tauri's `resource_dir()` return verbatim paths, but cmd.exe and Task
/// Scheduler's `<Command>` reject them. Pure string logic; a no-op on paths
/// without the prefix (so it's harmless on macOS/Linux).
fn strip_verbatim_prefix(p: std::path::PathBuf) -> std::path::PathBuf {
    let s = p.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        return std::path::PathBuf::from(format!(r"\\{}", rest));
    }
    if let Some(rest) = s.strip_prefix(r"\\?\") {
        return std::path::PathBuf::from(rest);
    }
    p
}

/// Return the bundled production `nell` entry point when it exists.
pub(crate) fn bundled_nell_path(app: &tauri::AppHandle) -> Result<Option<PathBuf>, String> {
    use tauri::Manager;
    let resource_dir = app
        .path()
        .resource_dir()
        .map_err(|e| format!("resolve resource_dir: {}", e))?;
    let runtime_dir = resource_dir.join("python-runtime");
    let bundled = if cfg!(windows) {
        // Was nell.exe (the uv trampoline) until v0.0.3-alpha; uv's
        // trampoline bakes the build-host's python path and fails to
        // canonicalize it on the user's machine
        // ("uv trampoline failed to canonicalize script path"). Now
        // a relocatable nell.bat written by build_python_runtime.sh.
        runtime_dir.join("Scripts").join("nell.bat")
    } else {
        runtime_dir.join("bin").join("nell")
    };
    Ok(if bundled.exists() {
        Some(strip_verbatim_prefix(bundled))
    } else {
        None
    })
}

/// Build a `PATH` value that includes `existing` plus the directories
/// Anthropic's installer and common package managers use for `claude`
/// (`~/.local/bin`, `/opt/homebrew/bin`, `/usr/local/bin`), appended only
/// if not already present. Mirrors the candidate list `check_claude_cli`
/// already probes directly — this is the same list, applied to the PATH
/// the bridge daemon (and everything it later spawns) actually runs with.
fn path_with_claude_cli_dirs(existing: Option<&str>, home: Option<&str>) -> String {
    let mut dirs: Vec<PathBuf> = existing
        .map(|p| std::env::split_paths(p).collect())
        .unwrap_or_default();
    let mut extra: Vec<PathBuf> = Vec::new();
    if let Some(home) = home {
        extra.push(PathBuf::from(home).join(".local/bin"));
    }
    extra.push(PathBuf::from("/opt/homebrew/bin"));
    extra.push(PathBuf::from("/usr/local/bin"));
    for dir in extra {
        if !dirs.contains(&dir) {
            dirs.push(dir);
        }
    }
    std::env::join_paths(dirs)
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|_| existing.unwrap_or_default().to_string())
}

/// Start of every command that runs the bundled nell or `claude`: inside an AppImage neither may inherit the
/// launcher's PYTHONHOME or LD_LIBRARY_PATH (#412).
fn child_command(program: impl AsRef<std::ffi::OsStr>) -> Command {
    let mut cmd = Command::new(program);
    nell_shortcut::leave_appimage(&mut cmd);
    cmd
}

/// Resolution order:
///   1. Bundled per-OS path (production)
///   2. uv run nell (dev fallback)
///
/// GUI/launchd-launched processes inherit a stripped PATH (macOS: often
/// just `/usr/bin:/bin:/usr/sbin:/sbin`) that omits where `claude` lives.
/// The bridge daemon spawned here shells out to a bare `claude` command for
/// every chat/dream/reflex/research call — without augmenting PATH here,
/// those calls fail with "couldn't reach Claude" even though `claude` is
/// installed (the wizard's `check_claude_cli` probe finds it fine, but that
/// check never fixed the PATH the daemon itself runs with).
pub(crate) fn nell_command(app: &tauri::AppHandle) -> Result<Command, String> {
    let mut cmd = if let Some(bundled) = bundled_nell_path(app)? {
        child_command(bundled)
    } else {
        // Dev fallback — uv on PATH against the source tree.
        let mut c = Command::new("uv");
        c.arg("run").arg("nell");
        c
    };
    let augmented = path_with_claude_cli_dirs(
        std::env::var("PATH").ok().as_deref(),
        std::env::var("HOME").ok().as_deref(),
    );
    cmd.env("PATH", augmented);
    Ok(cmd)
}

/// Last `n` bytes of a string (UTF-8-safe at the char boundary).
pub(crate) fn tail(s: &str, n: usize) -> String {
    if s.len() <= n {
        return s.to_string();
    }
    let start = s.len() - n;
    // Walk forward to the next char boundary so we never split a UTF-8 codepoint.
    let start = (start..s.len())
        .find(|&i| s.is_char_boundary(i))
        .unwrap_or(s.len());
    s[start..].to_string()
}

/// Append a structured entry to `$KINDLED_HOME/launch-failures.log` for a
/// failed CLI spawn. Best-effort: any error here is swallowed so a logging
/// problem never masks the real spawn failure the caller is reporting.
pub(crate) fn record_spawn_failure(
    app: &tauri::AppHandle,
    command: &str,
    output: Option<&std::process::Output>,
    error_msg: Option<&str>,
    started: std::time::Instant,
) {
    let home = match nellbrain_home() {
        Ok(p) => p,
        Err(_) => return,
    };
    let (exit_code, stdout_tail, stderr_tail) = match output {
        Some(o) => (
            o.status.code(),
            tail(&String::from_utf8_lossy(&o.stdout), 2048),
            tail(&String::from_utf8_lossy(&o.stderr), 2048),
        ),
        None => (None, String::new(), error_msg.unwrap_or("").to_string()),
    };
    let runtime = bundled_nell_path(app).ok().flatten();
    let runtime_path_exists = runtime.as_ref().map(|p| p.exists()).unwrap_or(false);
    let failure = launch_log::LaunchFailure {
        command: command.to_string(),
        exit_code,
        stdout_tail,
        stderr_tail,
        platform: std::env::consts::OS.to_string(),
        platform_version: std::env::consts::ARCH.to_string(),
        bundled_runtime_path: runtime.map(|p| p.to_string_lossy().into_owned()),
        runtime_path_exists,
        duration_ms: started.elapsed().as_millis() as u64,
    };
    let _ = launch_log::append_failure(&home, &failure);
}

fn unstable_macos_app_path_reason(path: &std::path::Path) -> Option<String> {
    let text = path.to_string_lossy();
    if text.starts_with("/Volumes/") {
        return Some(
            "Move Companion Emergence to /Applications before installing the launchd service; the bundled runtime is currently under /Volumes.".to_string(),
        );
    }
    if text.contains("/AppTranslocation/") {
        return Some(
            "Move Companion Emergence to /Applications and relaunch before installing the launchd service; macOS is running this app from an AppTranslocation path.".to_string(),
        );
    }
    None
}

/// Quick liveness check for the bridge — calls /health with the persona's
/// own auth token. Returns true on 200.
async fn bridge_healthy(persona: &str) -> bool {
    let creds = match get_bridge_credentials(persona.to_string()) {
        Ok(c) => c,
        Err(_) => return false,
    };
    let url = format!("http://127.0.0.1:{}/health", creds.port);
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(2))
        .build();
    let client = match client {
        Ok(c) => c,
        Err(_) => return false,
    };
    let mut req = client.get(&url);
    if let Some(token) = &creds.auth_token {
        req = req.header("Authorization", format!("Bearer {}", token));
    }
    matches!(req.send().await, Ok(r) if r.status().is_success())
}

/// How long the app waits for `nell supervisor start` while no engine progress is shown (Audit 2026-05-07 P2-9: without a
/// bound a hung start would freeze the renderer). The clock stands still while the status shows a live rebuild
/// (`wait_for_start`); the user otherwise gets `supervisor_start_timeout`.
const START_TIMEOUT_S: u64 = 60;
/// How often `ensure_bridge_running` reads the bridge status while it waits for the start command (the app's STATUS_POLL_MS,
/// useRestartBridge.ts).
const START_STATUS_POLL_MS: u64 = 5000;

/// The start command did not finish within its budget.
#[derive(Debug, PartialEq)]
struct StartWaitTimeout;

/// What one `bridge_status` reading says about a rebuild: `Some(true)` an engine progress record names a live writer,
/// `Some(false)` the field is there and empty, `None` the reading has no such field (a status read that timed out is
/// `{"alive": "unknown"}`) so the previous reading stands.
fn engine_progress_shown(status: &serde_json::Value) -> Option<bool> {
    status.get("engine_progress").map(|v| !v.is_null())
}

/// Waits for `run` (the start command), reading the status between steps of `poll`; gives up after `budget` of waiting
/// that was not spent while engine progress was shown (Engine 6, HR5 part 4, owner S101: the start waits until a rebuild is
/// finished). Time before the record appears counts. `run` is polled across steps, not restarted, and dropped only when
/// this gives up (which kills the command, `kill_on_drop`).
async fn wait_for_start<T, R, S, SF>(
    budget: std::time::Duration,
    poll: std::time::Duration,
    run: R,
    mut read_status: S,
) -> Result<T, StartWaitTimeout>
where
    R: std::future::Future<Output = T>,
    S: FnMut() -> SF,
    SF: std::future::Future<Output = Option<bool>>,
{
    tokio::pin!(run);
    let mut remaining = budget;
    let mut paused = false;
    loop {
        let step = if paused { poll } else { poll.min(remaining) };
        let began = std::time::Instant::now();
        if let Ok(done) = tokio::time::timeout(step, &mut run).await {
            return Ok(done);
        }
        // A reading with no field (a timed-out status read) leaves the previous one standing. The step and the read both
        // count against the budget, unless the reading says a rebuild is running.
        if let Some(shown) = read_status().await {
            paused = shown;
        }
        if !paused {
            remaining = remaining.saturating_sub(began.elapsed());
            if remaining.is_zero() {
                return Err(StartWaitTimeout);
            }
        }
    }
}

#[tauri::command]
async fn ensure_bridge_running(app: tauri::AppHandle, persona: String) -> Result<(), String> {
    validate_persona_name(&persona)?;
    if bridge_healthy(&persona).await {
        return Ok(());
    }
    // Resolve nell via the bundled Python runtime (Phase 7) or the
    // uv-on-PATH dev fallback. Either way we spawn the supervisor's
    // start command — it blocks until /health returns 200, so when
    // the subprocess exits we can trust the bridge is up.
    //
    // Bounded by START_TIMEOUT_S of waiting that is not spent on a live
    // rebuild (see `wait_for_start`); if it triggers, the user gets
    // `supervisor_start_timeout` instead of a stuck UI.
    let started = std::time::Instant::now();
    let std_cmd = nell_command(&app)?;
    let mut cmd = tokio::process::Command::from(std_cmd);
    cmd.args(["supervisor", "start", "--persona", &persona])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let output = match wait_for_start(
        std::time::Duration::from_secs(START_TIMEOUT_S),
        std::time::Duration::from_millis(START_STATUS_POLL_MS),
        cmd.output(),
        || {
            let app = app.clone();
            let persona = persona.clone();
            async move {
                match bridge_status(app, persona).await {
                    Ok(status) => engine_progress_shown(&status),
                    Err(_) => None,
                }
            }
        },
    )
    .await
    {
        Ok(Ok(out)) => out,
        Ok(Err(e)) => {
            let msg = format!("spawn nell supervisor start: {}", e);
            record_spawn_failure(&app, "nell supervisor start", None, Some(&msg), started);
            return Err(msg);
        }
        Err(StartWaitTimeout) => {
            record_spawn_failure(
                &app,
                "nell supervisor start",
                None,
                Some("supervisor_start_timeout"),
                started,
            );
            return Err("supervisor_start_timeout".to_string());
        }
    };
    if !output.status.success() {
        record_spawn_failure(&app, "nell supervisor start", Some(&output), None, started);
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "supervisor start failed (exit {}): {}",
            output.status.code().unwrap_or(-1),
            stderr.trim()
        ));
    }
    Ok(())
}

/// User-facing error string when bridge.json lacks pid. Frontend matches
/// against this exact text to show the "restart Companion" recovery hint.
const ERR_MISSING_PID: &str =
    "bridge.json missing pid — restart Companion to re-spawn bridge with pid field";

// ── #456: the bridge's stop, watched from the app (Q-A, D6, D10, C17, C35, C48) ──
//
// The bridge's HTTP listener closes once a stop begins, so the app follows a stop through files the bridge keeps next to
// bridge.json (written through brain.health.json_io; formats in tests/fixtures/bridge_watcher_files/), and through
// `nell supervisor status --json`. A record is believed only when its pid + identity token are the ones bridge.json
// names (a record left by an earlier process is ignored).

const STOP_PROGRESS_FILE: &str = "bridge_stop_progress.json";
const HARD_EXIT_REQUEST_FILE: &str = "bridge_hard_exit_request.json";
/// `nell supervisor status --json` budget (the app's STATUS_TIMEOUT_MS, brainRecovery.ts).
const STATUS_TIMEOUT_MS: u64 = 5000;
/// The `--timeout` the app passes to `nell supervisor stop --kill` (the hard-exit offer threshold, owner Q1).
pub(crate) const KILL_TIMEOUT_S: u64 = 180;
/// One service-manager call inside the kill helper (brain/bridge/kill.py MANAGER_CAP_S).
pub(crate) const MANAGER_CAP_S: u64 = 15;

/// The kill helper's stated worst case (brain/bridge/kill.py kill_bound_s): the hard-exit wait (unless skipped) + two
/// manager calls + the kill poll. Used when `status --json` could not be read.
pub(crate) fn kill_bound_s(timeout_s: u64, skip_hard_exit_request: bool) -> u64 {
    (if skip_hard_exit_request { 0 } else { timeout_s }) + 2 * MANAGER_CAP_S + timeout_s
}

/// The stop progress record (one golden fixture: tests/fixtures/bridge_watcher_files/progress.json).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BridgeShutdown {
    #[serde(default)]
    pub version: Option<u64>,
    pub pid: i64,
    #[serde(default)]
    pub pid_token: Option<String>,
    #[serde(default)]
    pub persona: Option<String>,
    #[serde(default)]
    pub phase: Option<String>,
    #[serde(default)]
    pub requested_at: Option<String>,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub tasks: Vec<String>,
    #[serde(default)]
    pub count: Option<u64>,
    #[serde(default)]
    pub updated_at: Option<String>,
}

/// (pid, identity token) of the bridge bridge.json names; None when it names none.
fn bridge_identity_at(bridge_json: &std::path::Path) -> Option<(i64, Option<String>)> {
    let raw = std::fs::read_to_string(bridge_json).ok()?;
    let parsed: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let pid = parsed.get("pid").and_then(|v| v.as_i64()).filter(|p| *p > 0)?;
    let token = parsed
        .get("pid_token")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    Some((pid, token))
}

/// The progress record of the bridge bridge.json names, or None (no stop recorded, or a record of another process).
fn read_bridge_shutdown_at(dir: &std::path::Path) -> Result<Option<BridgeShutdown>, String> {
    let path = dir.join(STOP_PROGRESS_FILE);
    if !path.exists() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(&path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    let rec: BridgeShutdown =
        serde_json::from_str(&raw).map_err(|e| format!("parse {}: {}", STOP_PROGRESS_FILE, e))?;
    match bridge_identity_at(&dir.join("bridge.json")) {
        Some((pid, Some(token))) if rec.pid == pid && rec.pid_token.as_deref() == Some(token.as_str()) => {
            Ok(Some(rec))
        }
        _ => Ok(None),
    }
}

#[tauri::command]
fn read_bridge_shutdown(persona: String) -> Result<Option<BridgeShutdown>, String> {
    read_bridge_shutdown_at(&persona_dir(&persona)?)
}

/// The error when bridge.json no longer names the bridge the caller is watching (#456 review S8).
const ERR_BRIDGE_CHANGED: &str = "bridge_changed: another bridge is running now";

/// Write the hard-exit request for the bridge bridge.json names (pid + token), atomically and owner-only. With
/// `expected` (the bridge the caller is watching), refuse when bridge.json now names another bridge: a request must
/// never reach a bridge the user was not asked about (review S8).
fn write_hard_exit_request_at(
    dir: &std::path::Path,
    expected: Option<(i64, Option<String>)>,
) -> Result<(), String> {
    let (pid, token) =
        bridge_identity_at(&dir.join("bridge.json")).ok_or_else(|| ERR_MISSING_PID.to_string())?;
    if let Some((want_pid, want_token)) = expected {
        if want_pid != pid || want_token != token {
            return Err(ERR_BRIDGE_CHANGED.to_string());
        }
    }
    let body = serde_json::json!({
        "version": 1,
        "pid": pid,
        "pid_token": token,
        "requested_at": chrono::Utc::now().format("%Y-%m-%dT%H:%M:%S%.6f+00:00").to_string(),
    });
    let text = serde_json::to_string_pretty(&body).map_err(|e| format!("encode request: {}", e))?;
    write_request_file(dir, HARD_EXIT_REQUEST_FILE, &text)
}

/// The shared write for a request the app leaves in a persona folder: `text` and a newline, under a temporary name, then
/// renamed to `name`, owner-only, so that a reader never sees half a file. A write or a rename that fails takes the temporary
/// file with it.
fn write_request_file(dir: &std::path::Path, name: &str, text: &str) -> Result<(), String> {
    let tmp = dir.join(format!("{}.tmp-{}", name, std::process::id()));
    let written = std::fs::write(&tmp, format!("{}\n", text))
        .map_err(|e| format!("write {}: {}", tmp.display(), e))
        .and_then(|()| {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
            }
            std::fs::rename(&tmp, dir.join(name)).map_err(|e| format!("replace {}: {}", name, e))
        });
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

#[tauri::command]
fn request_bridge_hard_exit(
    persona: String,
    pid: Option<i64>,
    pid_token: Option<String>,
) -> Result<(), String> {
    write_hard_exit_request_at(&persona_dir(&persona)?, pid.map(|p| (p, pid_token)))
}

// ── #838: the damage note (spec 8.5) ──
//
// While a database is damaged the bridge is off, so the app reads the note itself (written by
// brain/health/damage_note.py; the fixture in tests/fixtures/damage_note/ ties the two).

const DAMAGE_NOTE_FILE: &str = "database_damage.json";

/// The shared read for a file the app only reads: None when there is no file.
fn read_if_present(path: &std::path::Path) -> std::io::Result<Option<Vec<u8>>> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// The shared look at a file the app only reads, with no read: false when there is no file, an error when it cannot be told.
fn look_if_present(path: &std::path::Path) -> std::io::Result<bool> {
    match std::fs::metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

/// What the window shows of the damage note.
#[derive(Debug, Serialize, PartialEq)]
pub struct DamageNote {
    /// The damaged databases by name; empty when the note cannot be read.
    pub databases: Vec<String>,
    /// The note's file and the system's error when it cannot be told whether there is a note (spec 8.5).
    pub unseen: Option<String>,
    /// The repair's state as the note holds it (spec 8.7); None when the note cannot be read or has none.
    pub state: Option<String>,
    /// The words the brain wrote into the note: the salvage question, or what cannot be read or fixed (spec 8.11).
    pub words: Option<String>,
    /// What the system said of the last failed attempt, and the file it named (spec 8.5).
    pub failure_error: Option<String>,
    pub failure_file: Option<String>,
}

/// The damage note of a persona folder, or None when there is none. A note that is there but cannot be read or parsed still
/// counts (spec 8.5), with no database names; a note that cannot be looked at is told apart, as no damage is claimed for it.
fn read_damage_note_at(dir: &std::path::Path) -> Option<DamageNote> {
    let path = dir.join(DAMAGE_NOTE_FILE);
    match look_if_present(&path) {
        Ok(true) => {}
        Ok(false) => return None,
        Err(e) => {
            return Some(DamageNote {
                databases: Vec::new(),
                unseen: Some(format!("{}: {}", path.display(), e)),
                state: None,
                words: None,
                failure_error: None,
                failure_file: None,
            })
        }
    }
    let raw = match read_if_present(&path) {
        Ok(None) => return None,
        Ok(Some(raw)) => raw,
        Err(_) => Vec::new(),
    };
    let note: serde_json::Value = serde_json::from_slice(&raw).unwrap_or_default();
    let databases = note
        .get("databases")
        .and_then(|v| v.as_array())
        .map(|names| names.iter().filter_map(|n| n.as_str().map(str::to_string)).collect())
        .unwrap_or_default();
    let text = |key: &str| note.get(key).and_then(|v| v.as_str()).map(str::to_string);
    Some(DamageNote {
        databases,
        unseen: None,
        state: text("state"),
        words: text("words"),
        failure_error: text("failure_error"),
        failure_file: text("failure_file"),
    })
}

// ── #838: the window's questions about damaged files (spec 6.5) ──
//
// The brain writes the question notice (brain/health/question_notice.py) and carries out the answer files the window
// writes; tests/fixtures/question_notice/ ties the two. The settings file has its own question, in its notice in the app's
// home (brain/tunables.py).

const QUESTION_NOTICE_FILE: &str = "questions.json";
const QUESTION_REQUEST_PREFIX: &str = "question_request";
const SETTINGS_FILE: &str = "tunables.toml";
const SETTINGS_NOTICE_FILE: &str = "tunables.notice.json";

/// What a yes could not do to one file, what a repair changed in one, or the chat model a start applied, shown until the
/// user closes it.
#[derive(Debug, Serialize, PartialEq)]
pub struct QuestionInfo {
    pub file: String,
    pub why: String,
}

/// One offer with its own yes or no (a salvage of voice.md or of a database, the add-back of memories, a new link key), in
/// the words the brain wrote.
#[derive(Debug, Serialize, PartialEq)]
pub struct QuestionOffer {
    pub question: String,
    pub file: String,
    pub why: String,
}

/// The questions whose entries are offers, each shown and answered by itself.
const OFFER_QUESTIONS: [&str; 4] = ["voice", "add_back", "new_key", "salvage"];

/// Everything about damaged files that the window shows.
#[derive(Debug, Serialize, PartialEq)]
pub struct DamageNotices {
    pub damage: Option<DamageNote>,
    /// The files to ask about: may their newest backups be put in their place? (The soul list, which has none, is asked about by
    /// itself: may it be started anew?)
    pub ask: Vec<String>,
    pub offers: Vec<QuestionOffer>,
    pub info: Vec<QuestionInfo>,
    /// Whether to ask the settings file's own question: may it be repaired from the start-up copy?
    pub settings: bool,
    /// The line of each file to ask about, in the brain's words; a file without one is shown by its name.
    pub lines: std::collections::BTreeMap<String, String>,
    /// The kindled's folder of damaged files.
    pub kept_in: String,
    /// The full path of the soul list and of the settings file, and the local time of the settings file's saved copy.
    pub soul_path: String,
    pub settings_path: String,
    pub settings_from: String,
}

/// The shared listing of a folder the app only reads: the names in it, none when it cannot be listed.
fn names_in(dir: &std::path::Path) -> impl Iterator<Item = String> {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
}

/// The files the waiting answer files name, as (those with a yes or a no, those with a close).
fn waiting_answers(dir: &std::path::Path) -> (Vec<String>, Vec<String>) {
    let (mut answered, mut closed) = (Vec::new(), Vec::new());
    for name in names_in(dir) {
        if !(name.starts_with(QUESTION_REQUEST_PREFIX) && name.ends_with(".json")) {
            continue;
        }
        let Ok(Some(raw)) = read_if_present(&dir.join(&name)) else { continue };
        let request: serde_json::Value = serde_json::from_slice(&raw).unwrap_or_default();
        let question = request["question"].as_str().unwrap_or_default();
        if question != "replace" && !OFFER_QUESTIONS.contains(&question) {
            continue;
        }
        let into = match request["answer"].as_str() {
            Some("yes" | "no") => &mut answered,
            Some("close") => &mut closed,
            _ => continue,
        };
        into.extend(request["files"].as_array().into_iter().flatten().filter_map(|f| f.as_str().map(str::to_string)));
    }
    (answered, closed)
}

/// The notices of a persona folder, and the settings file's question from the app's `home`. A notice that is missing, cannot
/// be read or has another shape asks and tells nothing; so does an entry with an unknown question or state. A file with an answer waiting is not shown again for it, and while a
/// damage note names a database that database is not asked about (a note that names none covers every database).
fn read_damage_notices_at(dir: &std::path::Path, home: &std::path::Path) -> DamageNotices {
    // Before the note and the notice: the brain writes them before it deletes an answer, so an answer not listed here has
    // already changed what is read below.
    let (answered, closed) = waiting_answers(dir);
    let damage = read_damage_note_at(dir);
    let raw = read_if_present(&dir.join(QUESTION_NOTICE_FILE)).ok().flatten().unwrap_or_default();
    let notice: serde_json::Value = serde_json::from_slice(&raw).unwrap_or_default();
    let repairing = |file: &str| match &damage {
        Some(note) if note.databases.is_empty() => file.ends_with(".db"),
        Some(note) => note.databases.iter().any(|database| database == file),
        None => false,
    };
    let mut ask: Vec<String> = notice["files"]
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(_, entry)| entry["question"] == "replace" && entry["state"] == "ask")
        .map(|(file, _)| file.clone())
        .filter(|file| !answered.contains(file) && !repairing(file))
        .collect();
    ask.sort();
    let lines = ask
        .iter()
        .filter_map(|file| Some((file.clone(), notice["files"][file.as_str()]["why"].as_str()?.to_string())))
        .collect();
    let mut offers: Vec<QuestionOffer> = notice["files"]
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(file, entry)| entry["state"] == "ask" && !answered.contains(file))
        .filter_map(|(file, entry)| {
            let question = entry["question"].as_str().filter(|question| OFFER_QUESTIONS.contains(question))?.to_string();
            let why = entry["why"].as_str().unwrap_or_default().to_string();
            Some(QuestionOffer { question, file: file.clone(), why })
        })
        .collect();
    offers.sort_by(|a, b| a.file.cmp(&b.file));
    // The salvage of a damaged database is asked in the damage note itself (spec 8.11 step 5). From the one read of the note
    // above, so that the window's line about the note and the question agree.
    if let Some(DamageNote { state: Some(state), words: Some(why), .. }) = &damage {
        if state == "salvage_question" && !answered.iter().any(|file| file == DAMAGE_NOTE_FILE) {
            offers.push(QuestionOffer { question: "salvage".into(), file: DAMAGE_NOTE_FILE.into(), why: why.clone() });
        }
    }
    let info = notice["info"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|entry| entry["question"] == "replace")
        .filter_map(|entry| {
            let file = entry["file"].as_str()?.to_string();
            let why = entry["why"].as_str().unwrap_or_default().to_string();
            (!closed.contains(&file)).then_some(QuestionInfo { file, why })
        })
        .collect();
    let raw = read_if_present(&home.join(SETTINGS_NOTICE_FILE)).ok().flatten().unwrap_or_default();
    let marker: serde_json::Value = serde_json::from_slice(&raw).unwrap_or_default();
    let settings = marker["kind"] == "unreadable"
        && marker["state"] == "ask"
        && !answered.iter().any(|file| file == SETTINGS_FILE);
    let settings_from = std::fs::metadata(home.join(format!("{SETTINGS_FILE}.bak1")))
        .and_then(|found| found.modified())
        .map(|time| chrono::DateTime::<chrono::Local>::from(time).format("%Y-%m-%dT%H:%M:%S").to_string())
        .unwrap_or_default();
    DamageNotices {
        damage,
        ask,
        offers,
        info,
        settings,
        lines,
        kept_in: dir.join("damaged_files").display().to_string(),
        soul_path: dir.join("soul_candidates.jsonl").display().to_string(),
        settings_path: home.join(SETTINGS_FILE).display().to_string(),
        settings_from,
    }
}

#[tauri::command]
fn read_damage_note(persona: String) -> Result<DamageNotices, String> {
    Ok(read_damage_notices_at(&persona_dir(&persona)?, &nellbrain_home()?))
}

/// One answer file per button press, named for the time of the press in milliseconds: the only thing the window writes.
fn write_question_answer_at(
    dir: &std::path::Path,
    ms: i64,
    question: &str,
    answer: &str,
    files: &[String],
) -> Result<(), String> {
    let body = serde_json::json!({ "question": question, "answer": answer, "files": files });
    let name = format!("{}_{:013}.json", QUESTION_REQUEST_PREFIX, ms);
    write_request_file(dir, &name, &body.to_string())
}

/// `question` is an offer's; without one the answer is to the replace question (or closes an information entry).
#[tauri::command]
fn write_question_answer(persona: String, answer: String, files: Vec<String>, question: Option<String>) -> Result<(), String> {
    let question = question.as_deref().unwrap_or("replace");
    write_question_answer_at(&persona_dir(&persona)?, chrono::Utc::now().timestamp_millis(), question, &answer, &files)
}

/// `nell supervisor status --persona <p> --json` (files and process checks only, no HTTP). A timeout or a failure is
/// reported as `{"alive": "unknown"}` (the caller keeps waiting).
#[tauri::command]
async fn bridge_status(app: tauri::AppHandle, persona: String) -> Result<serde_json::Value, String> {
    validate_persona_name(&persona)?;
    let unknown = serde_json::json!({ "alive": "unknown" });
    let std_cmd = match nell_command(&app) {
        Ok(c) => c,
        Err(_) => return Ok(unknown),
    };
    let mut cmd = tokio::process::Command::from(std_cmd);
    cmd.args(["supervisor", "status", "--persona", &persona, "--json"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true); // read-only: safe to end on timeout
    let output = match tokio::time::timeout(
        std::time::Duration::from_millis(STATUS_TIMEOUT_MS),
        cmd.output(),
    )
    .await
    {
        Ok(Ok(out)) if out.status.success() => out,
        _ => return Ok(unknown),
    };
    match serde_json::from_slice::<serde_json::Value>(&output.stdout) {
        Ok(v) if v.is_object() => Ok(v),
        _ => Ok(unknown),
    }
}

/// `nell supervisor stop --kill` arguments. With `expect` (the bridge the app is watching: pid + identity token), the
/// helper kills only that bridge and otherwise refuses with `bridge_changed` (#456 review S8, D16 amended).
pub(crate) fn stop_kill_args(persona: &str, skip_hard_exit_request: bool, expect: Option<(i64, Option<String>)>) -> Vec<String> {
    let mut args: Vec<String> = ["supervisor", "stop", "--persona", persona, "--kill", "--timeout"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    args.push(KILL_TIMEOUT_S.to_string());
    if skip_hard_exit_request {
        args.push("--skip-hard-exit-request".to_string());
    }
    if let Some((pid, token)) = expect {
        args.push("--expect-pid".to_string());
        args.push(pid.to_string());
        if let Some(token) = token {
            args.push("--expect-token".to_string());
            args.push(token);
        }
    }
    args
}

/// The app's forced path (D10): `nell supervisor stop --kill` (identity-checked; the bridge and every process it
/// started), then the normal start (`ensure_bridge_running`, which routes to an installed service in Python). With
/// `skip_hard_exit_request` (after a hard exit the bridge ignored) the helper does not ask again. The helper runs
/// WITHOUT kill_on_drop and with a timeout of its stated bound: on that timeout it is left running (never cut off
/// mid-kill) and the error is shown.
#[tauri::command]
async fn force_restart_bridge(
    app: tauri::AppHandle,
    persona: String,
    skip_hard_exit_request: Option<bool>,
    start_after: Option<bool>,
    pid: Option<i64>,
    pid_token: Option<String>,
) -> Result<(), String> {
    validate_persona_name(&persona)?;
    let skip = skip_hard_exit_request.unwrap_or(false);
    let status = bridge_status(app.clone(), persona.clone())
        .await
        .unwrap_or_else(|_| serde_json::json!({ "alive": "unknown" }));
    let bound_s = status
        .get("kill_bound_s")
        .and_then(|v| v.as_f64())
        .filter(|b| *b > 0.0)
        .unwrap_or(kill_bound_s(KILL_TIMEOUT_S, skip) as f64);
    let budget = std::time::Duration::from_secs_f64(bound_s)
        + std::time::Duration::from_millis(STATUS_TIMEOUT_MS);

    let started = std::time::Instant::now();
    let std_cmd = nell_command(&app)?;
    let mut cmd = tokio::process::Command::from(std_cmd);
    cmd.args(stop_kill_args(&persona, skip, pid.map(|p| (p, pid_token))));
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let child = cmd.spawn().map_err(|e| {
        let msg = format!("spawn nell supervisor stop --kill: {}", e);
        record_spawn_failure(&app, "nell supervisor stop --kill", None, Some(&msg), started);
        msg
    })?;
    let output = match tokio::time::timeout(budget, child.wait_with_output()).await {
        Ok(Ok(out)) => out,
        Ok(Err(e)) => return Err(format!("nell supervisor stop --kill: {}", e)),
        Err(_) => {
            // Left running on purpose: a kill cut off half-way could leave frozen processes behind.
            record_spawn_failure(
                &app,
                "nell supervisor stop --kill",
                None,
                Some("force_restart_timeout"),
                started,
            );
            return Err(
                "force_restart_timeout: the bridge is still being stopped; try again in a moment".to_string(),
            );
        }
    };
    if !output.status.success() {
        record_spawn_failure(&app, "nell supervisor stop --kill", Some(&output), None, started);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(format!(
            "supervisor stop --kill failed (exit {}): {}",
            output.status.code().unwrap_or(-1),
            if stderr.trim().is_empty() { stdout.trim() } else { stderr.trim() }
        ));
    }
    // #456 review M4: a service install only needs the bridge ended; the app starts it after the install.
    if !start_after.unwrap_or(true) {
        return Ok(());
    }
    ensure_bridge_running(app, persona).await
}

/// Migration sources NellFace knows how to dispatch. Kept in sync with
/// brain/migrator/cli.py's --source choices. companion-emergence (v0.0.18)
/// is the validated forward-copy path for CE→CE upgrades.
const KNOWN_MIGRATE_SOURCES: [&str; 3] = ["nellbrain", "emergence-kit", "companion-emergence"];

fn is_known_migrate_source(source: &str) -> bool {
    KNOWN_MIGRATE_SOURCES.contains(&source)
}

#[derive(Debug, Serialize, Deserialize)]
pub struct MigrateArgs {
    pub persona: String,
    pub source: String, // "nellbrain" | "emergence-kit" | "companion-emergence"
    pub input_dir: String,
    pub force: bool,
}

#[tauri::command]
async fn run_migrate(
    app: tauri::AppHandle,
    args: MigrateArgs,
) -> Result<InitResult, String> {
    validate_persona_name(&args.persona)?;
    if !is_known_migrate_source(&args.source) {
        return Err(format!(
            "unknown migrate source {:?} (expected one of: {})",
            args.source,
            KNOWN_MIGRATE_SOURCES.join(" | ")
        ));
    }
    let started = std::time::Instant::now();
    let std_cmd = nell_command(&app)?;
    let mut cmd = tokio::process::Command::from(std_cmd);
    cmd.args([
        "migrate",
        "--source",
        &args.source,
        "--input",
        &args.input_dir,
        "--install-as",
        &args.persona,
    ]);
    if args.force {
        cmd.arg("--force");
    }
    cmd.stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    // 5-minute timeout — emergence-kit imports finish in seconds, but
    // a large NellBrain memory store with rebuild-embeddings can take
    // a couple of minutes on slower disks. The wizard surfaces a
    // ``migrate_timeout`` if anything stalls past this cap.
    let output = match tokio::time::timeout(
        std::time::Duration::from_secs(300),
        cmd.output(),
    )
    .await
    {
        Ok(Ok(out)) => out,
        Ok(Err(e)) => {
            let msg = format!("spawn nell migrate: {}", e);
            record_spawn_failure(&app, "nell migrate", None, Some(&msg), started);
            return Err(msg);
        }
        Err(_) => {
            record_spawn_failure(&app, "nell migrate", None, Some("migrate_timeout"), started);
            return Err("migrate_timeout".to_string());
        }
    };
    if !output.status.success() {
        record_spawn_failure(&app, "nell migrate", Some(&output), None, started);
    }
    Ok(InitResult {
        success: output.status.success(),
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
        exit_code: output.status.code().unwrap_or(-1),
    })
}

/// A single preflight finding (validation error or warning), mirroring the
/// Python preflight_companion_emergence dict shape. `detail` carries
/// structured extras (e.g. suggested_subdirs for the pointed_at_parent code).
#[derive(Debug, Serialize, Deserialize)]
pub struct PreflightIssue {
    pub code: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<serde_json::Value>,
}

/// Result of inspecting a candidate companion-emergence persona dir.
/// Pure read — `preflight_existing_ce` never mutates the source.
#[derive(Debug, Serialize, Deserialize)]
pub struct ExistingCePreflight {
    pub ok: bool,
    pub persona_name: Option<String>,
    pub imported_user_name: Option<String>,
    pub imported_voice_template: Option<String>,
    pub memory_count: Option<i64>,
    pub crystallization_count: Option<i64>,
    pub hebbian_edge_count: Option<i64>,
    pub source_size_bytes: i64,
    pub errors: Vec<PreflightIssue>,
    pub warnings: Vec<PreflightIssue>,
}

/// Inspect a directory the user pointed at, to decide whether it's a valid
/// companion-emergence persona we can forward-copy. Shells out to the Python
/// migrator's --preflight mode (single source of truth for validation rules)
/// and parses the JSON it prints on the last stdout line.
#[tauri::command]
async fn preflight_existing_ce(
    app: tauri::AppHandle,
    input_dir: String,
) -> Result<ExistingCePreflight, String> {
    let started = std::time::Instant::now();
    let std_cmd = nell_command(&app)?;
    let mut cmd = tokio::process::Command::from(std_cmd);
    cmd.args([
        "migrate",
        "--source",
        "companion-emergence",
        "--preflight",
        "--input",
        &input_dir,
        "--json",
    ])
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .kill_on_drop(true);

    let output = match tokio::time::timeout(
        std::time::Duration::from_secs(15),
        cmd.output(),
    )
    .await
    {
        Ok(Ok(o)) => o,
        Ok(Err(e)) => {
            let msg = format!("spawn nell migrate --preflight: {}", e);
            record_spawn_failure(&app, "nell migrate --preflight", None, Some(&msg), started);
            return Err(msg);
        }
        Err(_) => {
            record_spawn_failure(
                &app,
                "nell migrate --preflight",
                None,
                Some("preflight_timeout"),
                started,
            );
            return Err("preflight_timeout".to_string());
        }
    };
    if !output.status.success() {
        record_spawn_failure(&app, "nell migrate --preflight", Some(&output), None, started);
        return Err(format!(
            "preflight exit {}: {}",
            output.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let last_line = stdout.lines().last().unwrap_or("");
    serde_json::from_str(last_line).map_err(|e| format!("parse preflight json: {}", e))
}

/// Summary returned by `preflight_recover` (dry-run pass of `nell recover`).
#[derive(Debug, Serialize, Deserialize)]
pub struct RecoverPreflight {
    pub mode: String,
    pub missing: i64,
    pub unfade: i64,
}

/// Arguments forwarded to `nell recover` by `run_recover`.
#[derive(Debug, Deserialize)]
pub struct RecoverArgs {
    pub persona: String,
    pub source_dir: Option<String>,
    pub force: bool,
    pub dry_run: bool,
}

/// Dry-run `nell recover --persona <p> [--from <src>] --dry-run --json` and
/// return a lightweight summary so the frontend can show what will happen
/// before the user commits.
#[tauri::command]
async fn preflight_recover(
    app: tauri::AppHandle,
    persona: String,
    source_dir: Option<String>,
) -> Result<RecoverPreflight, String> {
    validate_persona_name(&persona)?;
    let std_cmd = nell_command(&app)?;
    let mut cmd = tokio::process::Command::from(std_cmd);
    cmd.args(["recover", "--persona", &persona, "--dry-run", "--json"]);
    if let Some(src) = &source_dir {
        cmd.args(["--from", src]);
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
    let output = tokio::time::timeout(std::time::Duration::from_secs(30), cmd.output())
        .await
        .map_err(|_| "recover_preflight_timeout".to_string())?
        .map_err(|e| format!("spawn nell recover --dry-run: {}", e))?;
    // A damaged database ends the dry run with exit 1 and a last line that names it, which is no preflight (#838 spec 3.6).
    if !output.status.success() {
        return Err(format!(
            "The app could not check what can be restored. Nothing was changed. Details (code {}): {}",
            output.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let last = stdout.lines().last().unwrap_or("").trim();
    let v: serde_json::Value = serde_json::from_str(last)
        .map_err(|e| format!("parse recover preflight json: {} (got: {})", e, last))?;
    Ok(RecoverPreflight {
        mode: v["mode"].as_str().unwrap_or("source").to_string(),
        missing: v["memories_restored_full"].as_i64().unwrap_or(0)
            + v["memories_restored_summary"].as_i64().unwrap_or(0),
        unfade: v["memories_unfaded"].as_i64().unwrap_or(0),
    })
}

/// Run `nell recover --persona <p> [--from <src>] [--force] [--dry-run] --json`
/// and surface the raw `InitResult` to the frontend.
#[tauri::command]
async fn run_recover(app: tauri::AppHandle, args: RecoverArgs) -> Result<InitResult, String> {
    validate_persona_name(&args.persona)?;
    let started = std::time::Instant::now();
    let std_cmd = nell_command(&app)?;
    let mut cmd = tokio::process::Command::from(std_cmd);
    cmd.args(["recover", "--persona", &args.persona, "--json"]);
    if let Some(src) = &args.source_dir {
        cmd.args(["--from", src]);
    }
    if args.force {
        cmd.arg("--force");
    }
    if args.dry_run {
        cmd.arg("--dry-run");
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
    let output = match tokio::time::timeout(
        std::time::Duration::from_secs(300),
        cmd.output(),
    )
    .await
    {
        Ok(Ok(o)) => o,
        Ok(Err(e)) => {
            let msg = format!("spawn nell recover: {}", e);
            record_spawn_failure(&app, "nell recover", None, Some(&msg), started);
            return Err(msg);
        }
        Err(_) => {
            record_spawn_failure(&app, "nell recover", None, Some("recover_timeout"), started);
            return Err("recover_timeout".to_string());
        }
    };
    if !output.status.success() {
        record_spawn_failure(&app, "nell recover", Some(&output), None, started);
    }
    Ok(InitResult {
        success: output.status.success(),
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
        exit_code: output.status.code().unwrap_or(-1),
    })
}

/// Resolve $KINDLED_HOME as a string for the frontend (e.g. to show the
/// launch-failures.log path in the bridge-error screen).
#[tauri::command]
fn nellbrain_home_path() -> Result<String, String> {
    Ok(nellbrain_home()?.to_string_lossy().into_owned())
}

/// Open the OS file manager at `path`'s containing folder (or the folder
/// itself if `path` is a directory). Best-effort; surfaces spawn errors.
#[tauri::command]
async fn reveal_in_file_manager(path: String) -> Result<(), String> {
    let p = std::path::PathBuf::from(&path);
    let target = if p.is_file() {
        p.parent().map(Path::to_path_buf).unwrap_or(p)
    } else {
        p
    };
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .arg(&target)
            .spawn()
            .map_err(|e| format!("open: {e}"))?;
    }
    #[cfg(target_os = "linux")]
    {
        std::process::Command::new("xdg-open")
            .arg(&target)
            .spawn()
            .map_err(|e| format!("xdg-open: {e}"))?;
    }
    #[cfg(target_os = "windows")]
    {
        std::process::Command::new("explorer")
            .arg(&target)
            .spawn()
            .map_err(|e| format!("explorer: {e}"))?;
    }
    Ok(())
}

const INIT_TIMEOUT_SECS: u64 = 30;
const MIGRATING_INIT_TIMEOUT_SECS: u64 = 300;
const CLAUDE_VERSION_TIMEOUT_SECS: u64 = 2;

// Interactive brain-login submit path (foreground UX action). Generous — the
// token exchange after the pasted code is a network round-trip; the status
// verify is quicker. On timeout the UI shows a retry error instead of hanging
// in "verifying".
const BRAIN_LOGIN_SUBMIT_TIMEOUT_SECS: u64 = 60;
const BRAIN_LOGIN_STATUS_TIMEOUT_SECS: u64 = 15;
// The authorize URL is printed near-instantly; a claude that emits diagnostic
// lines without the URL and then blocks would otherwise hang the read forever.
const BRAIN_LOGIN_START_TIMEOUT_SECS: u64 = 30;

/// Build the argv for `nell init`. Extracted so argument construction
/// (especially `--model`, present only when the user chose one) is covered by a unit test,
/// mirroring `build_service_install_args`. `--user-name` stays optional;
/// `run_init` closes stdin so any unfilled prompt EOFs to its default.
fn build_init_args(args: &InitArgs) -> Vec<String> {
    let mut v = vec!["init".to_string(), "--persona".to_string(), args.persona.clone()];
    if let Some(name) = &args.user_name {
        v.push("--user-name".to_string());
        v.push(name.clone());
    }
    if let Some(pronouns) = &args.user_pronouns {
        v.push("--user-pronouns".to_string());
        v.push(pronouns.clone());
    }
    v.push("--voice-template".to_string());
    v.push(args.voice_template.clone());
    if let Some(path) = &args.migrate_from {
        v.push("--migrate-from".to_string());
        v.push(path.clone());
    } else {
        v.push("--fresh".to_string());
    }
    if let Some(model) = &args.model {
        v.push("--model".to_string());
        v.push(model.clone());
    }
    if args.force {
        v.push("--force".to_string());
    }
    v
}

#[tauri::command]
async fn run_init(app: tauri::AppHandle, args: InitArgs) -> Result<InitResult, String> {
    validate_persona_name(&args.persona)?;
    let started = std::time::Instant::now();
    let std_cmd = nell_command(&app)?;
    let mut cmd = tokio::process::Command::from(std_cmd);
    cmd.args(build_init_args(&args));
    cmd.stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null())
        .kill_on_drop(true);
    // Windows: the console-less Tauri app would otherwise allocate a fresh
    // console with a live stdin for the child, so `input()` in `nell init`
    // blocks forever. CREATE_NO_WINDOW + null stdin make the child read NUL
    // → EOFError → prompt defaults, matching macOS/Linux (/dev/null) behaviour.
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    // Audit 2026-05-07 P2-9: fresh init uses a 30s timeout — creates a
    // persona dir, writes config + voice.md. Migrating init gets the
    // same 5-minute budget as explicit migrate because legacy NellBrain
    // imports can rebuild larger stores.
    let init_timeout_secs = if args.migrate_from.is_some() {
        MIGRATING_INIT_TIMEOUT_SECS
    } else {
        INIT_TIMEOUT_SECS
    };
    let output = match tokio::time::timeout(
        std::time::Duration::from_secs(init_timeout_secs),
        cmd.output(),
    )
    .await
    {
        Ok(Ok(out)) => out,
        Ok(Err(e)) => {
            let msg = format!("spawn nell init: {}", e);
            record_spawn_failure(&app, "nell init", None, Some(&msg), started);
            return Err(msg);
        }
        Err(_) => {
            record_spawn_failure(&app, "nell init", None, Some("init_timeout"), started);
            return Err("init_timeout".to_string());
        }
    };
    if !output.status.success() {
        record_spawn_failure(&app, "nell init", Some(&output), None, started);
    }
    Ok(InitResult {
        success: output.status.success(),
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
        exit_code: output.status.code().unwrap_or(-1),
    })
}

/// macOS: install the launchd supervisor service for a persona.
///
/// Runs ``nell service install --persona <name>`` which writes a LaunchAgent
/// plist and bootstraps it. Idempotent — if the service is already installed,
/// the CLI rewrites the plist and kickstarts. Designed to be called from the
/// wizard's StepInstalling after ``nell init`` succeeds.
///
/// Returns the same shape as ``run_init`` (success bool, stdout, stderr,
/// exit_code) so the wizard can surface failures inline. Non-zero exit
/// is reported but does NOT block the wizard transition: install can be
/// retried from the connection panel later if it failed for a transient reason.
#[tauri::command]
#[cfg(target_os = "macos")]
async fn install_supervisor_service(
    app: tauri::AppHandle,
    persona: String,
) -> Result<InitResult, String> {
    install_supervisor_service_impl(app, persona, "launchd").await
}

/// Linux: install the systemd --user supervisor service for a persona.
///
/// Runs ``nell service install --persona <name>`` which writes a user-unit
/// file and starts it via ``systemctl --user enable --now``. The Python
/// systemd backend bakes ``--client-origin systemd`` into the ExecStart line.
/// Idempotent — reinstall rewrites the unit and reloads. Same return shape as
/// the macOS branch; non-zero exit is surfaced but doesn't block the wizard.
#[tauri::command]
#[cfg(target_os = "linux")]
async fn install_supervisor_service(
    app: tauri::AppHandle,
    persona: String,
) -> Result<InitResult, String> {
    install_supervisor_service_impl(app, persona, "systemd").await
}

/// Windows: install the per-user Task Scheduler supervisor task for a persona.
///
/// Runs `nell service install --persona <name>` which writes a Task Scheduler
/// XML (schema 1.3) and registers it via `schtasks /Create /XML`. Idempotent.
/// Same return shape as macOS/Linux; non-zero exit is surfaced but does not
/// block the wizard.
#[tauri::command]
#[cfg(target_os = "windows")]
async fn install_supervisor_service(
    app: tauri::AppHandle,
    persona: String,
) -> Result<InitResult, String> {
    install_supervisor_service_impl(app, persona, "task-scheduler").await
}

/// Fallback for any platform without a supervisor backend.
#[tauri::command]
#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
#[allow(unused_variables)]
async fn install_supervisor_service(
    _app: tauri::AppHandle,
    _persona: String,
) -> Result<InitResult, String> {
    Ok(InitResult {
        success: false,
        stdout: String::new(),
        stderr: "persistent supervisor service install is not supported on this platform"
            .to_string(),
        exit_code: 78,
    })
}

/// Shared implementation called by both the macOS and Linux command halves.
///
/// ``client_origin`` is ``"launchd"`` on macOS and ``"systemd"`` on Linux.
/// It is passed to ``build_service_install_args`` for test-assertion purposes;
/// the Python backends bake the origin into the generated service config
/// rather than accepting it as a CLI flag.
async fn install_supervisor_service_impl(
    app: tauri::AppHandle,
    persona: String,
    client_origin: &'static str,
) -> Result<InitResult, String> {
    validate_persona_name(&persona)?;
    let bundled = bundled_nell_path(&app)?;

    // macOS-only: validate against AppTranslocation / /Volumes paths.
    #[cfg(target_os = "macos")]
    if let Some(path) = &bundled {
        if let Some(reason) = unstable_macos_app_path_reason(path) {
            return Ok(InitResult {
                success: false,
                stdout: String::new(),
                stderr: reason,
                exit_code: 78,
            });
        }
    }

    // Linux-only: confirm the bundled nell binary is executable + readable.
    #[cfg(target_os = "linux")]
    if let Some(path) = &bundled {
        match std::fs::metadata(path) {
            Ok(m) => {
                use std::os::unix::fs::PermissionsExt;
                if m.permissions().mode() & 0o100 == 0 {
                    return Ok(InitResult {
                        success: false,
                        stdout: String::new(),
                        stderr: format!("bundled nell at {:?} is not executable", path),
                        exit_code: 78,
                    });
                }
            }
            Err(e) => {
                return Ok(InitResult {
                    success: false,
                    stdout: String::new(),
                    stderr: format!("bundled nell at {:?} unreadable: {}", path, e),
                    exit_code: 78,
                });
            }
        }
    }

    let std_cmd = if let Some(path) = &bundled {
        child_command(path)
    } else {
        nell_command(&app)?
    };
    let mut cmd = tokio::process::Command::from(std_cmd);
    cmd.args(build_service_install_args(&persona, bundled.as_deref(), client_origin));
    cmd.stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null())
        .kill_on_drop(true);
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    // 30s budget — install writes a service config (cheap) + bootstraps via
    // launchctl / systemctl (~1-3s). The hard cap prevents a wedged tool
    // from hanging the wizard indefinitely.
    let output = match tokio::time::timeout(std::time::Duration::from_secs(30), cmd.output()).await
    {
        Ok(Ok(out)) => out,
        Ok(Err(e)) => return Err(format!("spawn nell service install: {}", e)),
        Err(_) => return Err("service_install_timeout".to_string()),
    };
    Ok(InitResult {
        success: output.status.success(),
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
        exit_code: output.status.code().unwrap_or(-1),
    })
}

/// Put a `nell` command on the user's PATH (#408). The command name stays
/// `install_nell_cli_symlink` for the frontend; the mechanism depends on the install:
///
/// * macOS and Linux .deb: a symlink at `~/.local/bin/nell` pointing at the bundled CLI
///   ([`install_symlink_to`], unchanged). A user's own `nell` (file or symlink) is never
///   overwritten (Linux #409, macOS #413).
/// * Linux AppImage: a small script at `~/.local/bin/nell` that runs the AppImage in CLI mode
///   (`--companion-nell-cli`), which hands off to the bundled `nell` before the GUI starts. The
///   script is refreshed on every app launch in case the AppImage moved.
/// * Windows: `nell.cmd` in `%LOCALAPPDATA%\CompanionEmergence\bin` calling the bundled
///   `nell.bat`, and that folder added once to the user PATH (HKCU).
/// * An AppImage running without FUSE gets no shortcut and an explanation (owner-ruled).
///
/// Which mechanism applies is decided by the pure `nell_shortcut::plan_shortcut`; this command only
/// gathers the environment and executes the plan.
#[tauri::command]
async fn install_nell_cli_symlink(app: tauri::AppHandle) -> Result<InitResult, String> {
    let bundled = bundled_nell_path(&app)?;
    let plan = nell_shortcut::plan_shortcut(&shortcut_env(bundled));
    run_plan(plan).await
}

/// Gather the facts `plan_shortcut` needs. `APPDIR` is canonicalised (the form Tauri's resource dir
/// uses), so a TMPDIR behind a symlink does not look like a foreign layout.
fn shortcut_env(bundled: Option<PathBuf>) -> nell_shortcut::ShortcutEnv {
    let os = nell_shortcut::current_os();
    let lookup = |key: &str| std::env::var_os(key);
    let macos_reason = if os == nell_shortcut::Os::MacOs {
        bundled.as_ref().and_then(|b| unstable_macos_app_path_reason(b))
    } else {
        None
    };
    let mut env = nell_shortcut::ShortcutEnv::from_lookup(os, &lookup, bundled, macos_reason);
    env.appdir = env.appdir.map(|d| d.canonicalize().unwrap_or(d));
    env
}

#[cfg(windows)]
async fn run_plan(plan: nell_shortcut::ShortcutPlan) -> Result<InitResult, String> {
    // The registry and window-broadcast calls block; keep them off the async workers.
    tokio::task::spawn_blocking(move || execute_plan(&plan))
        .await
        .map_err(|e| format!("shortcut task failed: {}", e))
}

#[cfg(not(windows))]
async fn run_plan(plan: nell_shortcut::ShortcutPlan) -> Result<InitResult, String> {
    Ok(execute_plan(&plan))
}

fn init_result_from(o: nell_shortcut::Outcome) -> InitResult {
    InitResult { success: o.success, stdout: o.stdout, stderr: o.stderr, exit_code: o.exit_code }
}

fn unsupported_result(message: &str) -> InitResult {
    InitResult {
        success: false,
        stdout: String::new(),
        stderr: message.to_string(),
        exit_code: 78,
    }
}

/// Carry out a plan. Unavailable plans become the exit-78 result the frontend renders inline.
fn execute_plan(plan: &nell_shortcut::ShortcutPlan) -> InitResult {
    use nell_shortcut::ShortcutPlan;
    match plan {
        ShortcutPlan::Unavailable { reason } => unsupported_result(reason),
        ShortcutPlan::Symlink { bundled, target_dir, target } => {
            execute_symlink(bundled, target_dir, target)
        }
        ShortcutPlan::AppImageScript { appimage, target_dir, target } => {
            execute_script(appimage, target_dir, target)
        }
        ShortcutPlan::WindowsCmd { bundled, cmd_dir, cmd_path, win_prefixes } => {
            execute_windows(bundled, cmd_dir, cmd_path, win_prefixes)
        }
    }
}

#[cfg(unix)]
fn execute_symlink(
    bundled: &std::path::Path,
    target_dir: &std::path::Path,
    target: &std::path::Path,
) -> InitResult {
    // Never replace a user's own nell (a file, or a symlink that doesn't point at a bundled
    // runtime). Linux since #409, macOS since #413.
    if let Err(outcome) = nell_shortcut::prepare_linux_symlink(target, bundled) {
        return init_result_from(outcome);
    }
    install_symlink_to(bundled, target_dir, target).unwrap_or_else(|e| InitResult {
        success: false,
        stdout: String::new(),
        stderr: e,
        exit_code: 1,
    })
}

#[cfg(not(unix))]
fn execute_symlink(
    _bundled: &std::path::Path,
    _target_dir: &std::path::Path,
    _target: &std::path::Path,
) -> InitResult {
    unsupported_result("The nell shortcut is not supported on this platform.")
}

#[cfg(unix)]
fn execute_script(
    appimage: &std::path::Path,
    target_dir: &std::path::Path,
    target: &std::path::Path,
) -> InitResult {
    let nell_path = match std::env::current_exe() {
        Ok(exe) => nell_shortcut::derive_cli_nell_path(&exe),
        Err(e) => return unsupported_result(&format!("cannot locate the running app: {}", e)),
    };
    init_result_from(nell_shortcut::install_script_shim(
        target_dir,
        target,
        appimage,
        appimage.is_file(),
        &nell_path,
    ))
}

#[cfg(not(unix))]
fn execute_script(
    _appimage: &std::path::Path,
    _target_dir: &std::path::Path,
    _target: &std::path::Path,
) -> InitResult {
    unsupported_result("The nell shortcut is not supported on this platform.")
}

#[cfg(windows)]
fn execute_windows(
    bundled: &std::path::Path,
    cmd_dir: &std::path::Path,
    cmd_path: &std::path::Path,
    win_prefixes: &[(String, String)],
) -> InitResult {
    init_result_from(nell_shortcut::install_windows_cmd(
        bundled,
        cmd_dir,
        cmd_path,
        win_prefixes,
        "Environment",
    ))
}

#[cfg(not(windows))]
fn execute_windows(
    _bundled: &std::path::Path,
    _cmd_dir: &std::path::Path,
    _cmd_path: &std::path::Path,
    _win_prefixes: &[(String, String)],
) -> InitResult {
    unsupported_result("The nell shortcut is not supported on this platform.")
}

/// On every app launch, refresh a shortcut that was installed earlier: the AppImage may have moved
/// (Linux) or the install folder may have changed (Windows). Never creates a shortcut, never touches
/// a file that is not ours, never edits the PATH, and never blocks startup.
fn refresh_shortcut_on_launch(app: &tauri::AppHandle) {
    let bundled = match bundled_nell_path(app) {
        Ok(b) => b,
        Err(_) => return,
    };
    let plan = nell_shortcut::plan_shortcut(&shortcut_env(bundled.clone()));
    refresh_plan(&plan, bundled.as_deref());
}

/// Record a shortcut-refresh problem where a user or a bug report can find it: the app's launch
/// log (`$KINDLED_HOME/launch-failures.log`, the same file spawn failures use), plus stderr for
/// terminal runs. Best-effort: a read-only home must never affect startup. A Windows release build
/// has no console, so stderr alone would be invisible.
fn log_shortcut_problem(detail: &str, bundled: Option<&std::path::Path>) {
    eprintln!("nell shortcut: {}", detail);
    let home = match nellbrain_home() {
        Ok(h) => h,
        Err(_) => return,
    };
    let failure = launch_log::LaunchFailure {
        command: "nell-shortcut-refresh".to_string(),
        exit_code: None,
        stdout_tail: String::new(),
        stderr_tail: detail.to_string(),
        platform: std::env::consts::OS.to_string(),
        platform_version: std::env::consts::ARCH.to_string(),
        bundled_runtime_path: bundled.map(|p| p.to_string_lossy().into_owned()),
        runtime_path_exists: bundled.map(|p| p.exists()).unwrap_or(false),
        duration_ms: 0,
    };
    let _ = launch_log::append_failure(&home, &failure);
}

#[cfg(unix)]
fn refresh_plan(plan: &nell_shortcut::ShortcutPlan, bundled: Option<&std::path::Path>) {
    if let nell_shortcut::ShortcutPlan::AppImageScript { appimage, target, .. } = plan {
        // Nothing to refresh (and nothing worth logging) unless OUR shim was installed earlier: a
        // user's own `nell` at this path must stay silent.
        if !nell_shortcut::is_our_shim_file(target) {
            return;
        }
        let derived = match std::env::current_exe() {
            Ok(exe) => nell_shortcut::derive_cli_nell_path(&exe),
            Err(_) => return,
        };
        if !derived.exists() {
            log_shortcut_problem(
                &format!(
                    "expected the bundled nell at {} but it is missing; the shortcut was not refreshed",
                    derived.display()
                ),
                bundled,
            );
            return;
        }
        // Defence in depth: the CLI mode finds nell by this layout rule, Tauri by its own resolver.
        if let Some(b) = bundled {
            let same = match (derived.canonicalize(), b.canonicalize()) {
                (Ok(d), Ok(t)) => d == t,
                _ => true, // cannot compare: do not raise a false alarm
            };
            if !same {
                log_shortcut_problem(
                    &format!(
                        "layout mismatch: CLI mode would run {} but the app resolves its runtime at {}",
                        derived.display(),
                        b.display()
                    ),
                    bundled,
                );
            }
        }
        if let Ok(text) = nell_shortcut::render_appimage_script(appimage) {
            let outcome = nell_shortcut::refresh_shim_at(target, &text);
            if !outcome.success {
                log_shortcut_problem(&format!("refresh failed: {}", outcome.stderr), bundled);
            }
        }
    }
}

#[cfg(windows)]
fn refresh_plan(plan: &nell_shortcut::ShortcutPlan, _bundled: Option<&std::path::Path>) {
    if let nell_shortcut::ShortcutPlan::WindowsCmd { bundled, cmd_path, win_prefixes, .. } = plan {
        if !nell_shortcut::is_our_shim_file(cmd_path) {
            return; // never installed, or not our file: nothing to refresh
        }
        match nell_shortcut::render_windows_cmd(&bundled.to_string_lossy(), win_prefixes) {
            Ok(text) => {
                let outcome = nell_shortcut::refresh_cmd_at(cmd_path, &text);
                if !outcome.success {
                    log_shortcut_problem(&format!("refresh failed: {}", outcome.stderr), Some(bundled.as_path()));
                }
            }
            Err(e) => log_shortcut_problem(&format!("refresh skipped: {}", e), Some(bundled.as_path())),
        }
    }
}

#[cfg(not(any(unix, windows)))]
fn refresh_plan(_plan: &nell_shortcut::ShortcutPlan, _bundled: Option<&std::path::Path>) {}

/// Pure file-system half of [`install_nell_cli_symlink`]. Extracted so
/// the FS branches can be unit-tested against tempdirs without spinning
/// up a Tauri runtime.
///
/// Returns the same [`InitResult`] shape the Tauri command surfaces.
/// On `success=true`, `stdout` holds the user-facing summary; on
/// `success=false`, `stderr` holds the error text the frontend renders.
///
/// Unix-only — uses [`std::os::unix::fs::symlink`]. Windows uses a
/// `nell.cmd` shortcut instead (see [`install_nell_cli_symlink`]); this
/// helper isn't compiled there.
#[cfg(unix)]
fn install_symlink_to(
    bundled: &std::path::Path,
    target_dir: &std::path::Path,
    target: &std::path::Path,
) -> Result<InitResult, String> {
    if let Err(e) = std::fs::create_dir_all(target_dir) {
        return Ok(InitResult {
            success: false,
            stdout: String::new(),
            stderr: format!("create {}: {}", target_dir.display(), e),
            exit_code: 1,
        });
    }

    // Inspect the target. symlink_metadata so we don't follow links and
    // mistake a symlink for a regular file.
    match std::fs::symlink_metadata(target) {
        Ok(meta) if meta.file_type().is_symlink() => {
            // Existing symlink — read its target.
            match std::fs::read_link(target) {
                Ok(existing) if existing == bundled => {
                    return Ok(InitResult {
                        success: true,
                        stdout: format!(
                            "{} → {} (already installed)\n{}",
                            target.display(),
                            bundled.display(),
                            path_hint(target_dir)
                        ),
                        stderr: String::new(),
                        exit_code: 0,
                    });
                }
                _ => {
                    // Old symlink pointing somewhere else — replace.
                    if let Err(e) = std::fs::remove_file(target) {
                        return Ok(InitResult {
                            success: false,
                            stdout: String::new(),
                            stderr: format!("remove stale {}: {}", target.display(), e),
                            exit_code: 1,
                        });
                    }
                }
            }
        }
        Ok(_) => {
            // Regular file or directory at the target — don't clobber.
            return Ok(InitResult {
                success: false,
                stdout: String::new(),
                stderr: format!(
                    "Refusing to overwrite {}: not a symlink. \
                     Move or delete it (likely a pip/uv-installed nell) and try again.",
                    target.display()
                ),
                exit_code: 73,
            });
        }
        Err(_) => {
            // ENOENT — fine; we'll create.
        }
    }

    if let Err(e) = std::os::unix::fs::symlink(bundled, target) {
        return Ok(InitResult {
            success: false,
            stdout: String::new(),
            stderr: format!("symlink {}: {}", target.display(), e),
            exit_code: 1,
        });
    }

    Ok(InitResult {
        success: true,
        stdout: format!(
            "{} → {}\n{}",
            target.display(),
            bundled.display(),
            path_hint(target_dir)
        ),
        stderr: String::new(),
        exit_code: 0,
    })
}

/// Returns a one-line hint about whether `target_dir` is on the user's
/// `$PATH`. Best-effort: we check the *current* process env, which on
/// Tauri is the launchd-inherited PATH (often missing user shell paths).
/// So a "not on PATH" hint here is conservative — if it's absent here,
/// the user might still need to add it to their shell rc.
///
/// Unix-only — paired with [`install_symlink_to`]; only ever called
/// from a macOS runtime path.
#[cfg(unix)]
fn path_hint(target_dir: &std::path::Path) -> String {
    let on_path = std::env::var("PATH")
        .ok()
        .map(|p| {
            std::env::split_paths(&p).any(|entry| entry == target_dir)
        })
        .unwrap_or(false);
    nell_shortcut::path_hint_text(nell_shortcut::current_os(), on_path)
}

// ────────────────────────────────────────────────────────────────────────────
// Brain clean-login — dedicated CLAUDE_CONFIG_DIR isolation
//
// The `claude` CLI injects the user's global interactive config (superpowers
// block, agent-types, enabled-skills catalogue, ~/.claude/CLAUDE.md) into every
// brain call as context. The daemon already isolates that via a dedicated
// CLAUDE_CONFIG_DIR (`_subprocess_env()` in brain/bridge/provider.py), used ONLY
// when the marker `<KINDLED_HOME>/claude-config/.brain-authed` exists. These
// helpers + commands let NellFace create + validate that marker in-app.
// Path + marker name MUST match the Python side (`_brain_claude_config_dir`).
// ────────────────────────────────────────────────────────────────────────────

fn brain_claude_config_dir() -> Result<PathBuf, String> {
    Ok(nellbrain_home()?.join("claude-config"))
}

fn brain_marker_path() -> Result<PathBuf, String> {
    Ok(brain_claude_config_dir()?.join(".brain-authed"))
}

/// Parse `claude auth status`'s `loggedIn` boolean (it emits JSON by default —
/// `--output json` is NOT a valid flag). `None` when the field is absent or the
/// payload isn't valid JSON with it, so callers can distinguish "definitively
/// logged out" from "couldn't tell".
fn parse_logged_in(status_json: &str) -> Option<bool> {
    let v: serde_json::Value = serde_json::from_str(status_json).ok()?;
    v.get("loggedIn").and_then(|b| b.as_bool())
}

/// Env for a `claude` spawn scoped to the brain's dedicated config dir. Mirrors
/// `nell_command`'s PATH augmentation (GUI/launchd inherit a stripped PATH) via
/// the shared `path_with_claude_cli_dirs`, isolates config via
/// CLAUDE_CONFIG_DIR, and forces caveman off.
fn claude_login_env() -> Vec<(String, String)> {
    let path = path_with_claude_cli_dirs(
        std::env::var("PATH").ok().as_deref(),
        std::env::var("HOME").ok().as_deref(),
    );
    let mut out = vec![
        ("PATH".to_string(), path),
        ("CAVEMAN_DEFAULT_MODE".to_string(), "off".to_string()),
    ];
    if let Ok(dir) = brain_claude_config_dir() {
        out.push((
            "CLAUDE_CONFIG_DIR".to_string(),
            dir.to_string_lossy().into_owned(),
        ));
    }
    out
}

/// Pull the first https URL out of a line of `claude auth login` output.
fn extract_login_url(line: &str) -> Option<String> {
    let start = line.find("https://")?;
    let rest = &line[start..];
    let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
    Some(rest[..end].to_string())
}

#[derive(Debug, Serialize)]
pub struct BrainLoginStatus {
    pub authorized: bool,
}

/// Called on app open. If the marker is absent → unauthorized. If present →
/// verify it's still valid with one `claude auth status`; self-heal (remove the
/// marker → daemon falls back to the default config, never stranded) ONLY on a
/// definitive `loggedIn:false`. On any transient/parse/spawn error, LEAVE the
/// marker alone (bias: a stale marker only costs noise; wiping a good one costs
/// a re-login).
#[tauri::command]
async fn brain_login_status() -> Result<BrainLoginStatus, String> {
    let marker = match brain_marker_path() {
        Ok(m) => m,
        Err(_) => return Ok(BrainLoginStatus { authorized: false }),
    };
    if !marker.is_file() {
        return Ok(BrainLoginStatus { authorized: false });
    }
    let mut cmd = tokio::process::Command::from(child_command("claude"));
    cmd.args(["auth", "status"]);
    // Inherit the parent env (HOME/USER/etc. that `claude` needs) and only
    // OVERRIDE the three keys — mirrors Python `_subprocess_env()`, which does
    // not clear. env_clear() here would strip HOME and break claude.
    for (k, v) in claude_login_env() {
        cmd.env(k, v);
    }
    let out = tokio::time::timeout(
        std::time::Duration::from_secs(CLAUDE_VERSION_TIMEOUT_SECS),
        cmd.output(),
    )
    .await;
    match out {
        Ok(Ok(o)) if o.status.success() => {
            let stdout = String::from_utf8_lossy(&o.stdout);
            match parse_logged_in(&stdout) {
                Some(false) => {
                    let _ = std::fs::remove_file(&marker);
                    Ok(BrainLoginStatus { authorized: false })
                }
                _ => Ok(BrainLoginStatus { authorized: true }),
            }
        }
        _ => Ok(BrainLoginStatus { authorized: true }), // transient → keep marker
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Brain clean-login — interactive `claude auth login` flow
//
// Drives `claude auth login --claudeai`, which opens a browser then blocks
// on stdin awaiting a pasted authorization code. The child + its stdin
// handle live in managed state between `start_brain_login` (spawn + read the
// URL off stdout) and `submit_brain_login_code` (write the code, wait for
// exit, verify + write the marker on success).
// ────────────────────────────────────────────────────────────────────────────

struct BrainLoginProc {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
}

#[derive(Default)]
struct BrainLoginState(std::sync::Mutex<Option<BrainLoginProc>>);

#[derive(Debug, Serialize)]
pub struct StartBrainLogin {
    pub url: String,
}

#[derive(Debug, Serialize)]
pub struct SubmitBrainLogin {
    pub ok: bool,
    pub error: Option<String>,
}

#[tauri::command]
async fn start_brain_login(
    state: tauri::State<'_, BrainLoginState>,
) -> Result<StartBrainLogin, String> {
    // Single-flight: kill any prior in-progress login.
    if let Ok(mut guard) = state.0.lock() {
        if let Some(mut prev) = guard.take() {
            let _ = prev.child.kill();
            let _ = prev.child.wait();
        }
    }
    let dir = brain_claude_config_dir()?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;

    let mut cmd = child_command("claude");
    cmd.args(["auth", "login", "--claudeai"]);
    // Inherit the parent env (HOME/USER/etc. that `claude` needs) and only
    // OVERRIDE the login-scoped keys — mirrors `brain_login_status` above.
    // env_clear() here would strip HOME and break claude.
    for (k, v) in claude_login_env() {
        cmd.env(k, v);
    }
    cmd.stdin(std::process::Stdio::piped());
    cmd.stdout(std::process::Stdio::piped());
    cmd.stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let mut child = cmd.spawn().map_err(|e| format!("spawn claude: {e}"))?;
    let stdin = child.stdin.take().ok_or("no stdin")?;
    let stdout = child.stdout.take().ok_or("no stdout")?;

    // Read stdout lines until the authorize URL appears (bounded), WITHOUT
    // waiting for exit — the process blocks on stdin awaiting the code.
    // `reader.lines().take(40)` bounds the line COUNT but each read still
    // BLOCKS, so a claude that emits <40 lines without the URL and then holds
    // stdout open would hang the read forever — wrap it in a timeout (the
    // sibling submit/status paths are already bounded).
    let read_task = tokio::task::spawn_blocking(move || {
        use std::io::BufRead;
        let reader = std::io::BufReader::new(stdout);
        for line in reader.lines().take(40).map_while(Result::ok) {
            if let Some(u) = extract_login_url(&line) {
                return Some(u);
            }
        }
        None
    });
    let maybe_url = match tokio::time::timeout(
        std::time::Duration::from_secs(BRAIN_LOGIN_START_TIMEOUT_SECS),
        read_task,
    )
    .await
    {
        Ok(join) => join.map_err(|e| format!("read task: {e}"))?,
        Err(_) => {
            // Timed out. Kill the child so the blocked reader gets EOF and the
            // spawn_blocking task ends (no orphan); the child isn't in state yet.
            let _ = child.kill();
            let _ = child.wait();
            return Err("timed out reading sign-in URL from claude".to_string());
        }
    };
    let url = match maybe_url {
        Some(u) => u,
        None => {
            // No URL found in the bounded scan — the child is otherwise
            // unreachable (never stored in state), so kill it here or it
            // leaks as an orphaned `claude auth login` process.
            let _ = child.kill();
            let _ = child.wait();
            return Err("could not read sign-in URL from claude".to_string());
        }
    };

    if let Ok(mut guard) = state.0.lock() {
        // Concurrent starts race here (Tauri does NOT serialize async commands,
        // and the App banner + Connection-panel can each fire one): the lock was
        // dropped across the spawn+read, so a sibling call may have stored its
        // own child meanwhile. `replace` swaps ours in and hands back any
        // displaced child so we kill+reap it instead of dropping it un-killed
        // (Child::drop does NOT terminate the process → orphan).
        if let Some(mut displaced) = guard.replace(BrainLoginProc { child, stdin }) {
            let _ = displaced.child.kill();
            let _ = displaced.child.wait();
        }
    }
    Ok(StartBrainLogin { url })
}

#[tauri::command]
async fn submit_brain_login_code(
    code: String,
    state: tauri::State<'_, BrainLoginState>,
) -> Result<SubmitBrainLogin, String> {
    let mut proc = state
        .0
        .lock()
        .map_err(|_| "lock".to_string())?
        .take()
        .ok_or("no login in progress")?;
    {
        use std::io::Write;
        proc.stdin
            .write_all(format!("{}\n", code.trim()).as_bytes())
            .map_err(|e| format!("write code: {e}"))?;
        proc.stdin.flush().ok();
    }
    drop(proc.stdin);
    // Bounded wait for the process to finish the token exchange. `proc` (and
    // its child) is moved into the blocking closure, so `wait()` reaps it in
    // the normal case. On TIMEOUT we return a clean error rather than hang the
    // "verifying" UI — the blocking task keeps running and still reaps the
    // child whenever `claude` eventually exits, so no orphan is left. (A
    // spawn_blocking join failure — runtime shutdown/panic — drops the child in
    // the panicked task for the OS to reap; narrow, best-effort.)
    let status = match tokio::time::timeout(
        std::time::Duration::from_secs(BRAIN_LOGIN_SUBMIT_TIMEOUT_SECS),
        tokio::task::spawn_blocking(move || proc.child.wait()),
    )
    .await
    {
        Ok(join) => join
            .map_err(|e| format!("wait task: {e}"))?
            .map_err(|e| format!("wait: {e}"))?,
        Err(_) => {
            return Ok(SubmitBrainLogin {
                ok: false,
                error: Some("sign-in timed out — please try again".into()),
            })
        }
    };
    if !status.success() {
        return Ok(SubmitBrainLogin {
            ok: false,
            error: Some("sign-in did not complete".into()),
        });
    }
    // Verify + write marker. `--output json` is not a valid flag — plain
    // `claude auth status` emits JSON by default; `parse_logged_in` handles it.
    // kill_on_drop + a bounded timeout so a hung status check can't wedge the
    // UI: on timeout the dropped future kills the status child.
    let mut status_cmd = tokio::process::Command::from(child_command("claude"));
    status_cmd.args(["auth", "status"]);
    status_cmd.kill_on_drop(true);
    for (k, v) in claude_login_env() {
        status_cmd.env(k, v);
    }
    let out = match tokio::time::timeout(
        std::time::Duration::from_secs(BRAIN_LOGIN_STATUS_TIMEOUT_SECS),
        status_cmd.output(),
    )
    .await
    {
        Ok(r) => r.map_err(|e| format!("status: {e}"))?,
        Err(_) => {
            return Ok(SubmitBrainLogin {
                ok: false,
                error: Some("could not confirm sign-in — please try again".into()),
            })
        }
    };
    let logged_in = parse_logged_in(&String::from_utf8_lossy(&out.stdout)) == Some(true);
    if logged_in {
        let marker = brain_marker_path()?;
        std::fs::write(&marker, b"ok").map_err(|e| format!("write marker: {e}"))?;
        Ok(SubmitBrainLogin {
            ok: true,
            error: None,
        })
    } else {
        Ok(SubmitBrainLogin {
            ok: false,
            error: Some("code rejected or sign-in incomplete".into()),
        })
    }
}

#[tauri::command]
fn cancel_brain_login(state: tauri::State<'_, BrainLoginState>) -> Result<(), String> {
    if let Ok(mut guard) = state.0.lock() {
        if let Some(mut proc) = guard.take() {
            let _ = proc.child.kill();
            let _ = proc.child.wait();
        }
    }
    Ok(())
}

/// Result of probing the host for Anthropic's ``claude`` CLI.
///
/// Powers the wizard's prerequisites step: when ``found`` is false the
/// wizard surfaces an install-instructions panel and blocks ``Continue``
/// until a re-check passes. ``path`` is the resolved absolute path on
/// success so the user can see exactly which binary was picked
/// (helpful when multiple installs collide).
#[derive(Debug, Serialize)]
pub struct ClaudeCliCheck {
    pub found: bool,
    pub path: Option<String>,
    pub version: Option<String>,
}

#[tauri::command]
async fn check_claude_cli() -> Result<ClaudeCliCheck, String> {
    // Anthropic's installer puts the binary at ``~/.local/bin/claude``,
    // which launchd / Finder-launched processes don't see by default
    // because they inherit a stripped PATH. Probe a small set of known
    // locations PLUS try a bare ``claude`` lookup so Homebrew /
    // ``/usr/local`` installs are still found when the user's shell
    // PATH happens to be inherited.
    let candidates: Vec<PathBuf> = {
        let mut v: Vec<PathBuf> = Vec::new();
        if let Ok(home) = std::env::var("HOME") {
            v.push(PathBuf::from(&home).join(".local/bin/claude"));
        }
        v.push(PathBuf::from("/opt/homebrew/bin/claude"));
        v.push(PathBuf::from("/usr/local/bin/claude"));
        if cfg!(target_os = "windows") {
            if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
                v.push(
                    PathBuf::from(local_app_data)
                        .join("Programs")
                        .join("claude")
                        .join("claude.exe"),
                );
            }
        }
        v
    };
    let mut resolved: Option<PathBuf> = None;
    for cand in &candidates {
        if cand.is_file() {
            resolved = Some(cand.clone());
            break;
        }
    }
    // Fallback: ask the OS to resolve ``claude`` directly. tokio uses
    // the inherited PATH; if the shell rc happened to seed it (the
    // app was launched from terminal), this can succeed even when
    // the path probe missed.
    if resolved.is_none() {
        match tokio::time::timeout(
            std::time::Duration::from_secs(CLAUDE_VERSION_TIMEOUT_SECS),
            tokio::process::Command::from(child_command("claude"))
                .arg("--version")
                .output(),
        )
        .await
        {
            Ok(Ok(out)) if out.status.success() => {
                let version = String::from_utf8_lossy(&out.stdout).trim().to_string();
                return Ok(ClaudeCliCheck {
                    found: true,
                    path: None,
                    version: if version.is_empty() {
                        None
                    } else {
                        Some(version)
                    },
                });
            }
            _ => {}
        }
        return Ok(ClaudeCliCheck {
            found: false,
            path: None,
            version: None,
        });
    }
    let path = resolved.unwrap();
    let version = match tokio::time::timeout(
        std::time::Duration::from_secs(CLAUDE_VERSION_TIMEOUT_SECS),
        tokio::process::Command::from(child_command(&path))
            .arg("--version")
            .output(),
    )
    .await
    {
        Ok(Ok(out)) if out.status.success() => {
            let v = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if v.is_empty() {
                None
            } else {
                Some(v)
            }
        }
        _ => None,
    };
    Ok(ClaudeCliCheck {
        found: true,
        path: Some(path.to_string_lossy().to_string()),
        version,
    })
}

/// Expose install-shape detection to the frontend.
///
/// Returns a string matching one of the InstallShape variants:
///   "appimage" | "deb" | "native" | "unknown"
///
/// Not cfg-gated — install_shape::detect() has its own platform
/// branches internally. One command definition, all build targets.
#[tauri::command]
fn detect_install_shape() -> String {
    install_shape::detect().as_str().to_string()
}

/// Apply the always-on-top toggle to the main window. Hits the Tauri
/// Manager API directly — the previous implementation only persisted
/// the bool to app_config.json without ever calling the window API,
/// so the UI showed a working toggle that didn't actually do anything
/// (audit 2026-05-07 P3).
#[tauri::command]
fn set_always_on_top(app: tauri::AppHandle, value: bool) -> Result<(), String> {
    use tauri::Manager;
    let window = app
        .get_webview_window("main")
        .ok_or_else(|| "main window not found".to_string())?;
    window
        .set_always_on_top(value)
        .map_err(|e| format!("set_always_on_top: {}", e))
}

/// Show a native OS notification for a notify-urgency initiate.
///
/// Phase 9.5 — when a notify-urgency `initiate_delivered` event arrives at
/// the renderer, ChatPanel invokes this command via `tryInvoke` so the
/// user gets a system-level nudge even when the Companion window isn't
/// focused. On macOS the first call triggers the OS permission prompt;
/// subsequent calls succeed silently if the user granted, or fail
/// quietly (returning Err) if denied. The renderer's try/catch swallows
/// errors so a denied permission doesn't cascade into a UI failure —
/// the in-app banner is the primary surface, notifications are a bonus.
#[tauri::command]
fn show_initiate_notification(
    app: tauri::AppHandle,
    title: String,
    body: String,
) -> Result<(), String> {
    use tauri_plugin_notification::NotificationExt;
    app.notification()
        .builder()
        .title(title)
        .body(body)
        .show()
        .map_err(|e| format!("show notification: {}", e))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_notification::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(BrainLoginState::default())
        .setup(|app| {
            refresh_shortcut_on_launch(app.handle());
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_bridge_credentials,
            read_app_config,
            write_app_config,
            list_personas,
            ensure_bridge_running,
            force_restart_bridge,
            read_bridge_shutdown,
            request_bridge_hard_exit,
            read_damage_note,
            write_question_answer,
            bridge_status,
            run_init,
            run_migrate,
            preflight_existing_ce,
            preflight_recover,
            run_recover,
            nellbrain_home_path,
            reveal_in_file_manager,
            install_supervisor_service,
            install_nell_cli_symlink,
            check_claude_cli,
            brain_login_status,
            start_brain_login,
            submit_brain_login_code,
            cancel_brain_login,
            detect_install_shape,
            set_always_on_top,
            show_initiate_notification,
            brain_update::check_brain_update,
            brain_update::apply_brain_update,
            brain_update::rollback_brain,
            brain_update::revert_brain,
            brain_update::brain_overlay_status,
            brain_update::confirm_brain_update,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

// ────────────────────────────────────────────────────────────────────────────
// Tests — Audit 2026-05-07 P4-3
// ────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_persona_name_accepts_canonical() {
        assert!(validate_persona_name("nell").is_ok());
        assert!(validate_persona_name("test_persona").is_ok());
        assert!(validate_persona_name("test-persona-2").is_ok());
        assert!(validate_persona_name("a").is_ok()); // single char ok
        assert!(validate_persona_name(&"x".repeat(40)).is_ok()); // exact upper bound
    }

    #[test]
    fn validate_persona_name_rejects_traversal() {
        assert!(validate_persona_name("../etc").is_err());
        assert!(validate_persona_name("../../escape").is_err());
        assert!(validate_persona_name("..").is_err());
        assert!(validate_persona_name("nell/sub").is_err());
        assert!(validate_persona_name("nell\\back").is_err());
    }

    #[test]
    fn validate_persona_name_rejects_size_bounds() {
        assert!(validate_persona_name("").is_err());
        assert!(validate_persona_name(&"x".repeat(41)).is_err());
        assert!(validate_persona_name(&"x".repeat(100)).is_err());
    }

    #[test]
    fn validate_persona_name_rejects_special_chars() {
        assert!(validate_persona_name("nell.dot").is_err());
        assert!(validate_persona_name("nell space").is_err());
        assert!(validate_persona_name("nell;semi").is_err());
        assert!(validate_persona_name("nell$dollar").is_err());
        assert!(validate_persona_name("nell!bang").is_err());
    }

    /// #412: a bare `Command::new` for nell or `claude` breaks them inside an AppImage; they go through `child_command`.
    #[test]
    fn nell_and_claude_are_only_started_through_child_command() {
        let source = include_str!("lib.rs").split("mod tests {").next().unwrap();
        let programs: Vec<&str> = source
            .split("Command::new(")
            .skip(1)
            .map(|rest| rest.split(')').next().unwrap())
            .collect();
        assert_eq!(programs, ["program", "\"uv\"", "\"open\"", "\"xdg-open\"", "\"explorer\""]);
    }

    #[test]
    fn path_with_claude_cli_dirs_appends_known_locations() {
        let result = path_with_claude_cli_dirs(Some("/usr/bin:/bin"), Some("/Users/test"));
        let dirs: Vec<_> = std::env::split_paths(&result).collect();
        assert!(dirs.contains(&PathBuf::from("/usr/bin")));
        assert!(dirs.contains(&PathBuf::from("/bin")));
        assert!(dirs.contains(&PathBuf::from("/Users/test/.local/bin")));
        assert!(dirs.contains(&PathBuf::from("/opt/homebrew/bin")));
        assert!(dirs.contains(&PathBuf::from("/usr/local/bin")));
    }

    #[test]
    fn parse_logged_in_reads_true_false_and_garbage() {
        assert_eq!(parse_logged_in(r#"{"loggedIn": true, "email":"x"}"#), Some(true));
        assert_eq!(parse_logged_in(r#"{"loggedIn": false}"#), Some(false));
        assert_eq!(parse_logged_in("not json"), None);
        assert_eq!(parse_logged_in(r#"{"other": 1}"#), None);
    }

    #[test]
    fn brain_login_state_default_has_no_in_progress_login() {
        let state = BrainLoginState::default();
        assert!(state.0.lock().unwrap().is_none());
    }

    #[test]
    fn extract_login_url_pulls_authorize_url() {
        let line = "If the browser didn't open, visit: https://claude.com/cai/oauth/authorize?code=true&client_id=abc&x=1";
        assert_eq!(
            extract_login_url(line).as_deref(),
            Some("https://claude.com/cai/oauth/authorize?code=true&client_id=abc&x=1")
        );
        assert_eq!(extract_login_url("no url here"), None);
    }

    #[test]
    fn init_timeout_is_longer_when_migrating() {
        assert_eq!(INIT_TIMEOUT_SECS, 30);
        assert_eq!(MIGRATING_INIT_TIMEOUT_SECS, 300);
        assert!(MIGRATING_INIT_TIMEOUT_SECS > INIT_TIMEOUT_SECS);
    }

    #[test]
    fn build_init_args_includes_model_and_persona() {
        let args = InitArgs {
            persona: "nell".into(),
            user_name: Some("Hana".into()),
            user_pronouns: Some("they/them".into()),
            voice_template: "default".into(),
            migrate_from: None,
            force: false,
            model: Some("opus".into()),
        };
        let argv = build_init_args(&args);
        assert_eq!(argv[0], "init");
        assert!(argv.windows(2).any(|w| w == ["--persona", "nell"]));
        assert_eq!(argv.iter().filter(|a| a.as_str() == "--model").count(), 1);
        assert!(argv.windows(2).any(|w| w == ["--model", "opus"]));
        assert!(argv.windows(2).any(|w| w == ["--voice-template", "default"]));
        assert!(argv.windows(2).any(|w| w == ["--user-pronouns", "they/them"]));
        assert!(argv.iter().any(|a| a == "--fresh"));
        assert!(!argv.iter().any(|a| a == "--force"));
    }

    #[test]
    fn build_init_args_has_no_model_flag_when_none_was_chosen() {
        let args = InitArgs {
            persona: "nell".into(),
            user_name: None,
            user_pronouns: None,
            voice_template: "default".into(),
            migrate_from: None,
            force: false,
            model: None,
        };
        let argv = build_init_args(&args);
        assert!(!argv.iter().any(|a| a == "--model"));
    }

    #[test]
    fn build_init_args_uses_migrate_from_instead_of_fresh() {
        let args = InitArgs {
            persona: "nell".into(),
            user_name: None,
            user_pronouns: None,
            voice_template: "default".into(),
            migrate_from: Some("/tmp/og".into()),
            force: true,
            model: None,
        };
        let argv = build_init_args(&args);
        assert!(argv.windows(2).any(|w| w == ["--migrate-from", "/tmp/og"]));
        assert!(!argv.iter().any(|a| a == "--fresh"));
        assert!(argv.iter().any(|a| a == "--force"));
        assert!(!argv.iter().any(|a| a == "--user-name"));
        assert!(!argv.iter().any(|a| a == "--user-pronouns"));
    }

    #[test]
    fn strip_verbatim_prefix_removes_extended_length_prefix() {
        use std::path::PathBuf;
        assert_eq!(
            strip_verbatim_prefix(PathBuf::from(r"\\?\C:\x\nell.bat")),
            PathBuf::from(r"C:\x\nell.bat")
        );
        assert_eq!(
            strip_verbatim_prefix(PathBuf::from(r"\\?\UNC\srv\share\nell.bat")),
            PathBuf::from(r"\\srv\share\nell.bat")
        );
        assert_eq!(
            strip_verbatim_prefix(PathBuf::from("/usr/local/nell")),
            PathBuf::from("/usr/local/nell")
        );
    }

    #[test]
    fn claude_version_probe_timeout_is_bounded() {
        assert_eq!(CLAUDE_VERSION_TIMEOUT_SECS, 2);
    }

    // Audit P2-8: port parsing must reject out-of-range and zero.
    // u16::try_from is what get_bridge_credentials uses; we test the
    // boundary semantics here so a future refactor doesn't regress.
    #[test]
    fn port_parse_accepts_valid_u16() {
        assert!(u16::try_from(1u64).is_ok());
        assert!(u16::try_from(8080u64).is_ok());
        assert!(u16::try_from(65535u64).is_ok());
    }

    #[test]
    fn port_parse_rejects_above_u16_max() {
        assert!(u16::try_from(65536u64).is_err());
        assert!(u16::try_from(100_000u64).is_err());
    }

    // ── install_symlink_to — Phase 1.A ────────────────────────────────────
    // Unix-only: install_symlink_to is itself #[cfg(unix)] because it
    // uses std::os::unix::fs::symlink. Windows builds use the nell.cmd
    // shortcut instead and don't have these helpers at all.

    #[cfg(unix)]
    #[test]
    fn install_symlink_to_writes_link_when_target_missing() {
        let dir = tempdir().unwrap();
        let bundled = dir.path().join("bundle/nell");
        std::fs::create_dir_all(bundled.parent().unwrap()).unwrap();
        std::fs::write(&bundled, "#!/bin/sh\necho test").unwrap();

        let target_dir = dir.path().join("home/.local/bin");
        let target = target_dir.join("nell");

        let r = install_symlink_to(&bundled, &target_dir, &target).unwrap();
        assert!(r.success, "expected success: {:?}", r);
        assert_eq!(r.exit_code, 0);
        assert!(target.is_symlink());
        assert_eq!(std::fs::read_link(&target).unwrap(), bundled);
    }

    #[cfg(unix)]
    #[test]
    fn install_symlink_to_idempotent_when_link_already_correct() {
        let dir = tempdir().unwrap();
        let bundled = dir.path().join("bundle/nell");
        std::fs::create_dir_all(bundled.parent().unwrap()).unwrap();
        std::fs::write(&bundled, "x").unwrap();

        let target_dir = dir.path().join("home/.local/bin");
        let target = target_dir.join("nell");

        let r1 = install_symlink_to(&bundled, &target_dir, &target).unwrap();
        assert!(r1.success);
        let r2 = install_symlink_to(&bundled, &target_dir, &target).unwrap();
        assert!(r2.success, "second call must succeed: {:?}", r2);
        assert!(r2.stdout.contains("already installed"));
    }

    #[cfg(unix)]
    #[test]
    fn install_symlink_to_replaces_stale_symlink_pointing_elsewhere() {
        let dir = tempdir().unwrap();
        let old_bundled = dir.path().join("old-bundle/nell");
        let new_bundled = dir.path().join("new-bundle/nell");
        std::fs::create_dir_all(old_bundled.parent().unwrap()).unwrap();
        std::fs::create_dir_all(new_bundled.parent().unwrap()).unwrap();
        std::fs::write(&old_bundled, "x").unwrap();
        std::fs::write(&new_bundled, "x").unwrap();

        let target_dir = dir.path().join("home/.local/bin");
        let target = target_dir.join("nell");

        let r1 = install_symlink_to(&old_bundled, &target_dir, &target).unwrap();
        assert!(r1.success);
        assert_eq!(std::fs::read_link(&target).unwrap(), old_bundled);

        let r2 = install_symlink_to(&new_bundled, &target_dir, &target).unwrap();
        assert!(r2.success);
        assert_eq!(std::fs::read_link(&target).unwrap(), new_bundled);
    }

    #[cfg(unix)]
    #[test]
    fn install_symlink_to_refuses_to_clobber_regular_file() {
        let dir = tempdir().unwrap();
        let bundled = dir.path().join("bundle/nell");
        std::fs::create_dir_all(bundled.parent().unwrap()).unwrap();
        std::fs::write(&bundled, "x").unwrap();

        let target_dir = dir.path().join("home/.local/bin");
        std::fs::create_dir_all(&target_dir).unwrap();
        let target = target_dir.join("nell");
        // Pretend the user has a pip-installed nell here.
        std::fs::write(&target, "#!/usr/bin/env python\n").unwrap();

        let r = install_symlink_to(&bundled, &target_dir, &target).unwrap();
        assert!(!r.success);
        assert_eq!(r.exit_code, 73);
        assert!(r.stderr.contains("not a symlink"), "got: {}", r.stderr);
        // Regular file untouched.
        let body = std::fs::read_to_string(&target).unwrap();
        assert!(body.starts_with("#!/usr/bin/env python"));
    }

    // #413: the shortcut step must not replace a user's own `nell` symlink (for example
    // one into a source checkout) on any Unix, macOS included. Exit 73, link untouched.
    #[cfg(unix)]
    #[test]
    fn execute_symlink_refuses_to_replace_a_foreign_symlink() {
        let dir = tempdir().unwrap();
        let bundled = dir.path().join("app/python-runtime/bin/nell");
        std::fs::create_dir_all(bundled.parent().unwrap()).unwrap();
        std::fs::write(&bundled, "x").unwrap();
        let theirs = dir.path().join("src/companion-emergence/.venv/bin/nell");
        std::fs::create_dir_all(theirs.parent().unwrap()).unwrap();
        std::fs::write(&theirs, "x").unwrap();

        let target_dir = dir.path().join("home/.local/bin");
        std::fs::create_dir_all(&target_dir).unwrap();
        let target = target_dir.join("nell");
        std::os::unix::fs::symlink(&theirs, &target).unwrap();

        let r = execute_symlink(&bundled, &target_dir, &target);
        assert!(!r.success, "expected refusal: {:?}", r);
        assert_eq!(r.exit_code, 73);
        assert_eq!(std::fs::read_link(&target).unwrap(), theirs);
    }

    #[cfg(unix)]
    #[test]
    fn install_symlink_to_creates_parent_dir_if_missing() {
        let dir = tempdir().unwrap();
        let bundled = dir.path().join("bundle/nell");
        std::fs::create_dir_all(bundled.parent().unwrap()).unwrap();
        std::fs::write(&bundled, "x").unwrap();

        // Parent dirs deliberately don't exist.
        let target_dir = dir.path().join("home/.local/bin");
        let target = target_dir.join("nell");
        assert!(!target_dir.exists());

        let r = install_symlink_to(&bundled, &target_dir, &target).unwrap();
        assert!(r.success);
        assert!(target_dir.is_dir());
        assert!(target.is_symlink());
    }

    #[test]
    fn unstable_macos_app_path_detects_dmg_and_translocation() {
        let dmg = std::path::Path::new(
            "/Volumes/Companion Emergence/Companion Emergence.app/Contents/Resources/python-runtime/bin/nell",
        );
        assert!(unstable_macos_app_path_reason(dmg)
            .unwrap()
            .contains("/Applications"));

        let translocated = std::path::Path::new(
            "/private/var/folders/xx/AppTranslocation/ABC/d/Companion Emergence.app/Contents/Resources/python-runtime/bin/nell",
        );
        assert!(unstable_macos_app_path_reason(translocated)
            .unwrap()
            .contains("AppTranslocation"));

        let stable = std::path::Path::new(
            "/Applications/Companion Emergence.app/Contents/Resources/python-runtime/bin/nell",
        );
        assert!(unstable_macos_app_path_reason(stable).is_none());
    }

    // Audit 2026-05-08 P4-3: command-level coverage. The previous test
    // suite stayed at the helper boundary (validate_persona_name, port
    // parsing, app-path classification); refactors could break the
    // valid/missing/corrupt bridge.json paths, app_config healing, and
    // service-install argument construction without anything failing.
    // The block below pins those behaviors with tempfile-based tests.

    use std::fs;
    use tempfile::tempdir;

    fn write(path: &std::path::Path, body: &str) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, body).unwrap();
    }

    #[test]
    fn parse_bridge_credentials_at_valid_returns_port_and_token() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("bridge.json");
        write(
            &path,
            r#"{"port": 55703, "auth_token": "abc123", "pid": 4242}"#,
        );
        let creds = parse_bridge_credentials_at(&path).unwrap();
        assert_eq!(creds.port, 55703);
        assert_eq!(creds.auth_token.as_deref(), Some("abc123"));
    }

    #[test]
    fn err_missing_pid_message_matches_frontend_contract() {
        assert_eq!(
            ERR_MISSING_PID,
            "bridge.json missing pid — restart Companion to re-spawn bridge with pid field"
        );
    }

    #[test]
    fn parse_bridge_credentials_at_with_pid_returns_pid() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("bridge.json");
        std::fs::write(
            &path,
            r#"{"port": 8080, "auth_token": "t", "pid": 4242}"#,
        )
        .unwrap();
        let creds = parse_bridge_credentials_at(&path).unwrap();
        assert_eq!(creds.pid, Some(4242));
    }

    #[test]
    fn parse_bridge_credentials_at_missing_pid_returns_none() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("bridge.json");
        std::fs::write(&path, r#"{"port": 8080, "auth_token": "t"}"#).unwrap();
        let creds = parse_bridge_credentials_at(&path).unwrap();
        assert_eq!(creds.pid, None);
    }

    #[test]
    fn parse_bridge_credentials_at_pid_zero_returns_none() {
        // pid=0 is invalid; the parser must filter it out the same way port>0 is checked.
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("bridge.json");
        std::fs::write(&path, r#"{"port": 8080, "auth_token": "t", "pid": 0}"#).unwrap();
        let creds = parse_bridge_credentials_at(&path).unwrap();
        assert_eq!(creds.pid, None);
    }

    #[test]
    fn parse_bridge_credentials_at_missing_file_errors() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("nonexistent-bridge.json");
        let err = parse_bridge_credentials_at(&path).unwrap_err();
        assert!(err.contains("read"));
    }

    #[test]
    fn parse_bridge_credentials_at_invalid_json_errors() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("bridge.json");
        write(&path, "{not valid json");
        let err = parse_bridge_credentials_at(&path).unwrap_err();
        assert!(err.contains("parse bridge.json"));
    }

    #[test]
    fn parse_bridge_credentials_at_missing_port_errors() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("bridge.json");
        write(&path, r#"{"auth_token": "abc"}"#);
        let err = parse_bridge_credentials_at(&path).unwrap_err();
        assert!(err.contains("missing port"));
    }

    #[test]
    fn parse_bridge_credentials_at_zero_port_errors() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("bridge.json");
        write(&path, r#"{"port": 0, "auth_token": null}"#);
        let err = parse_bridge_credentials_at(&path).unwrap_err();
        assert!(err.contains("port is 0"));
    }

    #[test]
    fn parse_bridge_credentials_at_out_of_range_port_errors() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("bridge.json");
        write(&path, r#"{"port": 70000, "auth_token": null}"#);
        let err = parse_bridge_credentials_at(&path).unwrap_err();
        assert!(err.contains("70000"));
        assert!(err.contains("u16"));
    }

    #[test]
    fn parse_bridge_credentials_at_null_auth_token_returns_none() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("bridge.json");
        write(&path, r#"{"port": 12345, "auth_token": null}"#);
        let creds = parse_bridge_credentials_at(&path).unwrap();
        assert_eq!(creds.port, 12345);
        assert!(creds.auth_token.is_none());
    }

    #[test]
    fn parse_app_config_at_missing_file_returns_default() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("app_config.json");
        let cfg = parse_app_config_at(&path).unwrap();
        assert!(cfg.selected_persona.is_none());
        assert!(!cfg.always_on_top);
    }

    #[test]
    fn parse_app_config_at_valid_persona_passes_through() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("app_config.json");
        write(
            &path,
            r#"{"selected_persona": "nell", "always_on_top": true, "reduced_motion": false}"#,
        );
        let cfg = parse_app_config_at(&path).unwrap();
        assert_eq!(cfg.selected_persona.as_deref(), Some("nell"));
        assert!(cfg.always_on_top);
    }

    #[test]
    fn parse_app_config_at_invalid_persona_heals_to_none() {
        // A hand-edited or stale config with an invalid name (../, dots,
        // spaces, oversized) heals to None so the wizard fires instead of
        // feeding the bad name to persona_dir() at the next command call.
        let dir = tempdir().unwrap();
        let path = dir.path().join("app_config.json");
        write(
            &path,
            r#"{"selected_persona": "../etc/passwd", "always_on_top": false, "reduced_motion": false}"#,
        );
        let cfg = parse_app_config_at(&path).unwrap();
        assert!(cfg.selected_persona.is_none());
    }

    #[test]
    fn parse_app_config_at_corrupt_json_errors() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("app_config.json");
        write(&path, "{not valid");
        let err = parse_app_config_at(&path).unwrap_err();
        assert!(err.contains("parse app_config.json"));
    }

    #[test]
    fn list_personas_at_filters_migrator_and_backup_dirs() {
        let dir = tempdir().unwrap();
        let personas = dir.path().join("personas");
        fs::create_dir_all(personas.join("nell")).unwrap();
        fs::create_dir_all(personas.join("alice")).unwrap();
        fs::create_dir_all(personas.join("nell.new")).unwrap();
        fs::create_dir_all(personas.join("nell.backup-2026-05-08T12:00:00")).unwrap();
        fs::create_dir_all(personas.join(".hidden")).unwrap();
        // Stray non-dir file shouldn't show up either.
        write(&personas.join("README.md"), "not a persona");

        let summaries = list_personas_at(&personas).unwrap();
        let names: Vec<String> = summaries.iter().map(|s| s.name.clone()).collect();
        assert_eq!(names, vec!["alice".to_string(), "nell".to_string()]);
    }

    #[test]
    fn list_personas_at_missing_dir_returns_empty() {
        let dir = tempdir().unwrap();
        let names = list_personas_at(&dir.path().join("does-not-exist")).unwrap();
        assert!(names.is_empty());
    }

    #[test]
    fn list_personas_at_reports_memories_db_and_recency_sort() {
        let dir = tempdir().unwrap();
        let personas = dir.path().join("personas");
        // canary: has memories.db + an older last_opened_at (alphabetically first, so a sort by name would put it
        // first and fail the order below: the recency check bites)
        fs::create_dir_all(personas.join("canary")).unwrap();
        write(&personas.join("canary").join("memories.db"), "");
        write(
            &personas.join("canary").join("persona_config.json"),
            r#"{"last_opened_at": "2026-05-22T09:00:00Z"}"#,
        );
        // nell: has memories.db + a recent last_opened_at
        fs::create_dir_all(personas.join("nell")).unwrap();
        write(&personas.join("nell").join("memories.db"), "");
        write(
            &personas.join("nell").join("persona_config.json"),
            r#"{"last_opened_at": "2026-05-23T09:00:00Z"}"#,
        );
        // broken: no memories.db, no config
        fs::create_dir_all(personas.join("broken")).unwrap();

        let summaries = list_personas_at(&personas).unwrap();
        let names: Vec<String> = summaries.iter().map(|s| s.name.clone()).collect();
        // nell (most recent) → canary (older) → broken (no timestamp, name asc last)
        assert_eq!(
            names,
            vec!["nell".to_string(), "canary".to_string(), "broken".to_string()]
        );
        let broken = summaries.iter().find(|s| s.name == "broken").unwrap();
        assert!(!broken.has_memories_db);
        assert!(broken.last_opened_at.is_none());
        let canary = summaries.iter().find(|s| s.name == "canary").unwrap();
        assert!(canary.has_memories_db);
        assert_eq!(canary.last_opened_at.as_deref(), Some("2026-05-22T09:00:00Z"));
    }

    #[test]
    fn build_service_install_args_without_nell_path() {
        let args = build_service_install_args("nell", None, "launchd");
        assert_eq!(args, vec!["service", "install", "--persona", "nell"]);
    }

    #[test]
    fn build_service_install_args_with_nell_path() {
        let path = std::path::PathBuf::from("/Applications/CE.app/Contents/Resources/python-runtime/bin/nell");
        let args = build_service_install_args("alice", Some(&path), "launchd");
        assert_eq!(
            args,
            vec![
                "service",
                "install",
                "--persona",
                "alice",
                "--nell-path",
                "/Applications/CE.app/Contents/Resources/python-runtime/bin/nell",
            ]
        );
    }

    #[test]
    fn build_service_install_args_persona_with_underscore() {
        // validate_persona_name allows ``[A-Za-z0-9_-]`` so my_companion is
        // a real possible value; ensure it round-trips verbatim into the args.
        let args = build_service_install_args("my_companion", None, "launchd");
        assert!(args.contains(&"my_companion".to_string()));
    }

    /// macOS passes "launchd" as the client_origin label. The Python launchd
    /// backend bakes it into the plist's ProgramArguments (not a CLI flag here
    /// — confirmed: ``nell service install`` does not accept --client-origin).
    #[test]
    fn build_service_install_args_macos_passes_launchd_origin() {
        // client_origin is consumed by the Rust layer only (backend routing
        // label). The resulting argv does NOT contain --client-origin; assert
        // the backend label is "launchd" by verifying the call compiles and
        // the args don't accidentally include the origin as a rogue flag.
        let args = build_service_install_args("nell", None, "launchd");
        assert!(
            !args.contains(&"--client-origin".to_string()),
            "client_origin must not be emitted as a CLI flag: {:?}",
            args,
        );
        // Baseline: the required args are present.
        assert!(args.contains(&"service".to_string()));
        assert!(args.contains(&"install".to_string()));
        assert!(args.contains(&"--persona".to_string()));
    }

    /// Linux passes "systemd" as the client_origin label. Same contract as
    /// the macOS test above — origin is not a CLI flag.
    #[test]
    fn build_service_install_args_linux_passes_systemd_origin() {
        let args = build_service_install_args("nell", None, "systemd");
        assert!(
            !args.contains(&"--client-origin".to_string()),
            "client_origin must not be emitted as a CLI flag: {:?}",
            args,
        );
        assert!(args.contains(&"service".to_string()));
        assert!(args.contains(&"install".to_string()));
        assert!(args.contains(&"--persona".to_string()));
    }

    #[test]
    fn is_known_migrate_source_accepts_all_three_sources() {
        assert!(is_known_migrate_source("nellbrain"));
        assert!(is_known_migrate_source("emergence-kit"));
        assert!(is_known_migrate_source("companion-emergence"));
    }

    #[test]
    fn is_known_migrate_source_rejects_unknown() {
        assert!(!is_known_migrate_source("garbage"));
        assert!(!is_known_migrate_source(""));
    }
}

#[cfg(test)]
mod kindled_home_tests {
    use super::*;
    use std::env;
    use std::sync::Mutex;

    // Rust runs tests in parallel by default; the two tests below both
    // mutate KINDLED_HOME and NELLBRAIN_HOME on a shared process env, so
    // without serialization one test's set_var races the other's
    // remove_var/restore and ~60% of full-suite runs flake. A module-
    // local Mutex serializes the env-touching critical section without
    // pulling in serial_test as a dev-dependency.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn with_env_vars<F: FnOnce()>(vars: &[(&str, Option<&str>)], f: F) {
        // Hold the lock across mutate → run → restore so two tests can't
        // interleave their save/restore cycles. unwrap_or_else recovers
        // from poisoning so an earlier panic doesn't taint the whole
        // module — env state is wholly determined by the save/restore
        // logic below, not by anything the previous test stashed.
        let _guard = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let saved: Vec<(String, Option<String>)> = vars
            .iter()
            .map(|(k, _)| (k.to_string(), env::var(k).ok()))
            .collect();
        for (k, v) in vars {
            match v {
                Some(val) => env::set_var(k, val),
                None => env::remove_var(k),
            }
        }
        f();
        for (k, v) in saved {
            match v {
                Some(val) => env::set_var(&k, val),
                None => env::remove_var(&k),
            }
        }
    }

    #[test]
    fn kindled_home_takes_priority() {
        with_env_vars(
            &[
                ("KINDLED_HOME", Some("/tmp/kindled-test")),
                ("NELLBRAIN_HOME", Some("/tmp/nell-test")),
            ],
            || {
                let home = nellbrain_home().unwrap();
                assert_eq!(home, std::path::PathBuf::from("/tmp/kindled-test"));
            },
        );
    }

    #[test]
    fn nellbrain_home_fallback_still_works() {
        with_env_vars(
            &[
                ("KINDLED_HOME", None),
                ("NELLBRAIN_HOME", Some("/tmp/nell-test")),
            ],
            || {
                let home = nellbrain_home().unwrap();
                assert_eq!(home, std::path::PathBuf::from("/tmp/nell-test"));
            },
        );
    }

    // ── nell shortcut command wiring (#408) ──────────────────────────────

    /// C29: an AppImage running without FUSE gets no shortcut and the exact explanation, and
    /// nothing is written under HOME.
    #[cfg(unix)]
    #[test]
    fn no_fuse_appimage_gets_the_explanation_and_nothing_is_written() {
        let home = tempfile::tempdir().unwrap();
        let env = nell_shortcut::ShortcutEnv {
            os: nell_shortcut::Os::Linux,
            bundled: Some(PathBuf::from(
                "/tmp/appimage_extracted_0123abcd/usr/lib/Companion Emergence/python-runtime/bin/nell",
            )),
            home: Some(home.path().to_path_buf()),
            local_app_data: None,
            appimage: Some(PathBuf::from("/home/u/CE.AppImage")),
            appdir: Some(PathBuf::from("/tmp/appimage_extracted_0123abcd")),
            macos_unstable_reason: None,
            win_prefixes: vec![],
        };
        let result = execute_plan(&nell_shortcut::plan_shortcut(&env));
        assert!(!result.success);
        assert_eq!(result.exit_code, 78);
        assert_eq!(result.stderr, nell_shortcut::NO_FUSE_MESSAGE);
        assert_eq!(std::fs::read_dir(home.path()).unwrap().count(), 0);
    }

    /// Unavailable plans keep the exit-78 shape the frontend renders inline.
    #[test]
    fn unavailable_plan_is_an_exit_78_result() {
        let r = execute_plan(&nell_shortcut::ShortcutPlan::Unavailable { reason: "because".to_string() });
        assert!(!r.success);
        assert_eq!(r.exit_code, 78);
        assert_eq!(r.stderr, "because");
        assert!(r.stdout.is_empty());
    }

    /// Linux deb path through the real command code: a user's own `nell` is never overwritten, a
    /// fresh target gets the symlink. macOS runs the same check since #413
    /// (`execute_symlink_refuses_to_replace_a_foreign_symlink`).
    #[cfg(target_os = "linux")]
    #[test]
    fn linux_symlink_refuses_a_users_own_nell_and_links_when_free() {
        let tmp = tempfile::tempdir().unwrap();
        let bundled = tmp.path().join("usr/lib/Companion Emergence/python-runtime/bin/nell");
        std::fs::create_dir_all(bundled.parent().unwrap()).unwrap();
        std::fs::write(&bundled, "#!/bin/sh\nexit 0\n").unwrap();
        let target_dir = tmp.path().join("home/.local/bin");
        let target = target_dir.join("nell");

        let ok = execute_symlink(&bundled, &target_dir, &target);
        assert!(ok.success, "{:?}", ok.stderr);
        assert_eq!(std::fs::read_link(&target).unwrap(), bundled);

        std::fs::remove_file(&target).unwrap();
        std::fs::write(&target, "my own nell").unwrap();
        let refused = execute_symlink(&bundled, &target_dir, &target);
        assert!(!refused.success);
        assert_eq!(refused.exit_code, 73);
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "my own nell");
    }
}

#[cfg(test)]
mod damage_note_tests {
    use super::*;

    #[test]
    fn the_note_the_brain_writes_is_read_by_name_and_shape() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("tests")
            .join("fixtures")
            .join("damage_note");
        assert_eq!(
            read_damage_note_at(&dir),
            Some(DamageNote {
                databases: vec!["memories.db".into(), "hebbian.db".into()],
                unseen: None,
                state: Some("waiting".into()),
                words: None,
                failure_error: None,
                failure_file: None,
            })
        );
    }

    #[test]
    fn no_note_reads_as_none_and_any_note_that_is_there_counts() {
        // (what is at the note's path, what is read)
        let nameless = || {
            Some(DamageNote {
                databases: Vec::new(),
                unseen: None,
                state: None,
                words: None,
                failure_error: None,
                failure_file: None,
            })
        };
        let cases: [(Option<&str>, Option<DamageNote>); 5] = [
            (None, None),
            (Some("not json"), nameless()),
            (Some("{}"), nameless()),
            (Some(r#"{"databases": "memories.db"}"#), nameless()),
            (
                Some(r#"{"databases": ["works.db", 7]}"#),
                Some(DamageNote {
                    databases: vec!["works.db".into()],
                    unseen: None,
                    state: None,
                    words: None,
                    failure_error: None,
                    failure_file: None,
                }),
            ),
        ];
        for (content, expected) in cases {
            let dir = tempfile::TempDir::new().unwrap();
            if let Some(content) = content {
                std::fs::write(dir.path().join(DAMAGE_NOTE_FILE), content).unwrap();
            }
            assert_eq!(read_damage_note_at(dir.path()), expected, "{:?}", content);
        }
        // Something at the note's path that cannot be read as a file.
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::create_dir(dir.path().join(DAMAGE_NOTE_FILE)).unwrap();
        assert_eq!(read_damage_note_at(dir.path()), nameless());
    }

    // A "folder" that is a file makes the look itself fail; only unix answers that with something other than not-found.
    #[cfg(unix)]
    #[test]
    fn a_note_that_cannot_be_looked_at_names_its_file_and_the_error() {
        let dir = tempfile::TempDir::new().unwrap();
        let folder = dir.path().join("bob");
        std::fs::write(&folder, "").unwrap();
        let note = read_damage_note_at(&folder).unwrap();
        assert!(note.databases.is_empty());
        let unseen = note.unseen.unwrap();
        assert!(unseen.starts_with(&format!(
            "{}: ",
            folder.join(DAMAGE_NOTE_FILE).display()
        )));
    }
}

#[cfg(test)]
mod question_notice_tests {
    use super::*;

    fn fixtures() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("tests")
            .join("fixtures")
            .join("question_notice")
    }

    fn strings(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| name.to_string()).collect()
    }

    fn info(file: &str, why: &str) -> QuestionInfo {
        QuestionInfo { file: file.into(), why: why.into() }
    }

    #[test]
    fn the_notice_the_brain_writes_is_read_by_name_and_shape() {
        assert_eq!(
            read_damage_notices_at(&fixtures(), &fixtures()),
            DamageNotices {
                damage: None,
                ask: strings(&["memories.db", "persona_config.json"]),
                offers: vec![QuestionOffer {
                    question: "voice".into(),
                    file: "voice.md".into(),
                    why: "voice.md is damaged. Salvage it?".into(),
                }],
                info: vec![info("interests.json", "it could not be replaced: the disk is full")],
                settings: false,
                lines: Default::default(),
                kept_in: fixtures().join("damaged_files").display().to_string(),
                soul_path: fixtures().join("soul_candidates.jsonl").display().to_string(),
                settings_path: fixtures().join(SETTINGS_FILE).display().to_string(),
                settings_from: String::new(),
            }
        );
    }

    #[test]
    fn the_damage_note_s_words_are_shown_by_its_state() {
        let dir = tempfile::TempDir::new().unwrap();
        let write = |state: &str| {
            let note = format!(r#"{{"databases": ["memories.db"], "state": "{state}", "words": "w"}}"#);
            std::fs::write(dir.path().join(DAMAGE_NOTE_FILE), note).unwrap();
        };
        let read = || {
            let notices = read_damage_notices_at(dir.path(), dir.path());
            (notices.damage.and_then(|note| note.words), notices.offers.len())
        };
        let w = || Some("w".to_string());
        write("salvage_question");
        assert_eq!(read(), (w(), 1));
        let yes = r#"{"question": "salvage", "answer": "yes", "files": ["database_damage.json"]}"#;
        std::fs::write(dir.path().join("question_request_0000000000001.json"), yes).unwrap();
        assert_eq!(read(), (w(), 0));
        write("restoring");
        assert_eq!(read(), (w(), 0));
        write("cannot_be_read_or_fixed");
        assert_eq!(read(), (Some("w".to_string()), 0));
        // A failed attempt: what the system said and the file reach the window.
        let note = r#"{"databases": [], "state": "failed", "failure_error": "no room", "failure_file": "works.db"}"#;
        std::fs::write(dir.path().join(DAMAGE_NOTE_FILE), note).unwrap();
        let failed = read_damage_note_at(dir.path()).unwrap();
        assert_eq!((failed.failure_error.as_deref(), failed.failure_file.as_deref()), (Some("no room"), Some("works.db")));
    }

    #[test]
    fn the_settings_question_is_asked_from_the_notice_in_the_home() {
        let yes = r#"{"question": "replace", "answer": "yes", "files": ["tunables.toml"]}"#;
        // (the notice in the home, a waiting answer in the persona folder, is it asked)
        let cases: [(&str, Option<&str>, bool); 6] = [
            (r#"{"kind": "unreadable", "state": "ask"}"#, None, true),
            (r#"{"kind": "unreadable", "state": "found_once"}"#, None, false),
            (r#"{"kind": "unreadable", "state": "no"}"#, None, false),
            (r#"{"kind": "wrong_type", "state": "ask"}"#, None, false),
            ("not json", None, false),
            (r#"{"kind": "unreadable", "state": "ask"}"#, Some(yes), false),
        ];
        for (index, (marker, waiting, asked)) in cases.into_iter().enumerate() {
            let (dir, home) = (tempfile::TempDir::new().unwrap(), tempfile::TempDir::new().unwrap());
            std::fs::write(home.path().join(SETTINGS_NOTICE_FILE), marker).unwrap();
            if let Some(body) = waiting {
                std::fs::write(dir.path().join("question_request_0000000000001.json"), body).unwrap();
            }
            assert_eq!(read_damage_notices_at(dir.path(), home.path()).settings, asked, "case {index}");
        }
    }

    #[test]
    fn only_what_stands_to_be_asked_or_told_is_shown() {
        let notice = r#"{"files": {
                "a.json": {"question": "replace", "state": "ask"},
                "b.db": {"question": "replace", "state": "ask"},
                "c.db": {"question": "replace", "state": "ask"},
                "d.json": {"question": "replace", "state": "found_once"},
                "e.json": {"question": "replace", "state": "no"},
                "f.json": {"question": "replace", "state": "perhaps"},
                "g.json": {"question": "voice", "state": "ask"},
                "h.json": "ask"},
            "info": [{"question": "replace", "file": "i.json", "why": "w"},
                {"question": "voice", "file": "j.json", "why": "w"}, {"question": "replace"}, 7]}"#;
        let answer = |answer: &str, file: &str| {
            format!(r#"{{"question": "replace", "answer": "{answer}", "files": ["{file}"]}}"#)
        };
        let all = ["a.json", "b.db", "c.db"];
        let told = || vec![info("i.json", "w")];
        // (the notice, the damage note, a waiting file, what is asked, what is told)
        let cases: Vec<(&str, Option<&str>, Option<(&str, String)>, &[&str], Vec<QuestionInfo>)> = vec![
            (notice, None, None, &all, told()),
            // shapes that ask and tell nothing
            ("not json", None, None, &[], vec![]),
            ("[]", None, None, &[], vec![]),
            (r#"{"files": ["a.json"], "info": {"file": "i.json"}}"#, None, None, &[], vec![]),
            // a damage note
            (notice, Some(r#"{"databases": ["b.db"]}"#), None, &["a.json", "c.db"], told()),
            (notice, Some("not json"), None, &["a.json"], told()),
            // waiting answers
            (notice, None, Some(("question_request_0000000000001.json", answer("yes", "a.json"))), &["b.db", "c.db"], told()),
            (notice, None, Some(("question_request_0000000000001.json", answer("no", "a.json"))), &["b.db", "c.db"], told()),
            (notice, None, Some(("question_request_0000000000001.json", answer("close", "i.json"))), &all, vec![]),
            // not an answer: a half-written one, one of another question, an unknown answer
            (notice, None, Some(("question_request_0000000000001.json.tmp-7", answer("yes", "a.json"))), &all, told()),
            (notice, None, Some(("question_request_0000000000001.json", answer("yes", "a.json").replace("replace", "perhaps"))), &all, told()),
            (notice, None, Some(("question_request_0000000000001.json", answer("maybe", "a.json"))), &all, told()),
        ];
        for (index, (content, note, waiting, ask, told)) in cases.into_iter().enumerate() {
            let dir = tempfile::TempDir::new().unwrap();
            std::fs::write(dir.path().join(QUESTION_NOTICE_FILE), content).unwrap();
            if let Some(note) = note {
                std::fs::write(dir.path().join(DAMAGE_NOTE_FILE), note).unwrap();
            }
            if let Some((name, body)) = waiting {
                std::fs::write(dir.path().join(name), body).unwrap();
            }
            let read = read_damage_notices_at(dir.path(), dir.path());
            assert_eq!(read.ask, strings(ask), "case {index}");
            assert_eq!(read.info, told, "case {index}");
            // the offer is the notice's own "g.json"; it goes with the notice
            let offered: Vec<&str> = read.offers.iter().map(|offer| offer.file.as_str()).collect();
            assert_eq!(offered, if content == notice { vec!["g.json"] } else { vec![] }, "case {index}");
        }
        // No notice, and something at its path that cannot be read as a file.
        let dir = tempfile::TempDir::new().unwrap();
        let nothing = || DamageNotices {
            damage: None,
            ask: vec![],
            offers: vec![],
            info: vec![],
            settings: false,
            lines: Default::default(),
            kept_in: dir.path().join("damaged_files").display().to_string(),
            soul_path: dir.path().join("soul_candidates.jsonl").display().to_string(),
            settings_path: dir.path().join(SETTINGS_FILE).display().to_string(),
            settings_from: String::new(),
        };
        assert_eq!(read_damage_notices_at(dir.path(), dir.path()), nothing());
        std::fs::create_dir(dir.path().join(QUESTION_NOTICE_FILE)).unwrap();
        assert_eq!(read_damage_notices_at(dir.path(), dir.path()), nothing());
    }

    #[test]
    fn an_answer_is_written_as_the_brain_reads_it() {
        let dir = tempfile::TempDir::new().unwrap();
        write_question_answer_at(dir.path(), 1, "replace", "yes", &strings(&["memories.db", "persona_config.json"])).unwrap();
        let names: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["question_request_0000000000001.json"]);
        let json = |path: std::path::PathBuf| -> serde_json::Value {
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
        };
        assert_eq!(json(dir.path().join(&names[0])), json(fixtures().join("answer.json")));
    }

    #[test]
    fn an_answer_that_cannot_be_put_in_place_leaves_no_temporary_file() {
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::create_dir(dir.path().join("question_request_0000000000001.json")).unwrap();
        assert!(write_question_answer_at(dir.path(), 1, "replace", "yes", &strings(&["memories.db"])).is_err());
        let names: Vec<_> = std::fs::read_dir(dir.path()).unwrap().map(|entry| entry.unwrap().file_name()).collect();
        assert_eq!(names, ["question_request_0000000000001.json"]);
    }
}

// ────────────────────────────────────────────────────────────────────────────
// #456 — the stop watched from the app: golden fixtures (C48), the record checks (C43 a), the forced path (C35)
// ────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod bridge_stop_tests {
    use super::*;

    fn fixture(name: &str) -> String {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("tests")
            .join("fixtures")
            .join("bridge_watcher_files")
            .join(name);
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {}", path.display(), e))
    }

    const TOKEN: &str = "linux:0b9c2f4e-1111-2222-3333-444455556666:4242:123456";

    fn bridge_json(dir: &std::path::Path, token: &str) {
        std::fs::write(
            dir.join("bridge.json"),
            format!(r#"{{"port": 5000, "auth_token": "t", "pid": 4242, "pid_token": "{}"}}"#, token),
        )
        .unwrap();
    }

    #[test]
    fn progress_fixture_parses() {
        let rec: BridgeShutdown = serde_json::from_str(&fixture("progress.json")).unwrap();
        assert_eq!(rec.pid, 4242);
        assert_eq!(rec.pid_token.as_deref(), Some(TOKEN));
        assert_eq!(rec.tasks, vec!["background job: compaction", "chat reply"]);
        assert_eq!(rec.count, Some(2));
        assert_eq!(rec.reason.as_deref(), Some("user_stop"));
        assert_eq!(rec.phase.as_deref(), Some("stopping"));
    }

    #[test]
    fn stop_intent_and_request_fixtures_parse() {
        for name in ["stop_intent_pending.json", "stop_intent_committed.json", "hard_exit_request.json"] {
            let v: serde_json::Value = serde_json::from_str(&fixture(name)).unwrap();
            assert_eq!(v.get("pid").and_then(|p| p.as_i64()), Some(4242), "{}", name);
            assert_eq!(v.get("pid_token").and_then(|p| p.as_str()), Some(TOKEN), "{}", name);
        }
        let committed: serde_json::Value = serde_json::from_str(&fixture("stop_intent_committed.json")).unwrap();
        assert_eq!(committed.get("state").and_then(|s| s.as_str()), Some("committed"));
    }

    #[test]
    fn status_fixture_carries_the_kill_bound_the_formula_gives() {
        let v: serde_json::Value = serde_json::from_str(&fixture("status.json")).unwrap();
        let bound = v.get("kill_bound_s").and_then(|b| b.as_f64()).unwrap();
        assert_eq!(bound as u64, kill_bound_s(KILL_TIMEOUT_S, false));
        assert_eq!(kill_bound_s(KILL_TIMEOUT_S, true), 2 * MANAGER_CAP_S + KILL_TIMEOUT_S);
        assert_eq!(v.get("alive").and_then(|a| a.as_str()), Some("alive"));
        assert!(v.get("stop_intent").and_then(|i| i.get("state")).is_some());
    }

    #[test]
    fn a_progress_record_is_read_only_for_the_bridge_bridge_json_names() {
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::write(dir.path().join(STOP_PROGRESS_FILE), fixture("progress.json")).unwrap();
        bridge_json(dir.path(), TOKEN);
        let rec = read_bridge_shutdown_at(dir.path()).unwrap();
        assert!(rec.is_some());
        bridge_json(dir.path(), "linux:other:4242:1");
        assert!(read_bridge_shutdown_at(dir.path()).unwrap().is_none());
        std::fs::write(dir.path().join("bridge.json"), r#"{"port": 5000, "pid": 4242}"#).unwrap();
        assert!(read_bridge_shutdown_at(dir.path()).unwrap().is_none()); // a pre-PR bridge has no record
    }

    #[test]
    fn hard_exit_request_names_the_current_bridge() {
        let dir = tempfile::TempDir::new().unwrap();
        bridge_json(dir.path(), TOKEN);
        write_hard_exit_request_at(dir.path(), None).unwrap();
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.path().join(HARD_EXIT_REQUEST_FILE)).unwrap()).unwrap();
        let fx: serde_json::Value = serde_json::from_str(&fixture("hard_exit_request.json")).unwrap();
        let keys = |x: &serde_json::Value| {
            let mut k: Vec<String> = x.as_object().unwrap().keys().cloned().collect();
            k.sort();
            k
        };
        assert_eq!(keys(&v), keys(&fx));
        assert_eq!(v.get("pid").and_then(|p| p.as_i64()), Some(4242));
        assert_eq!(v.get("pid_token").and_then(|p| p.as_str()), Some(TOKEN));
        let empty = tempfile::TempDir::new().unwrap();
        assert_eq!(write_hard_exit_request_at(empty.path(), None).unwrap_err(), ERR_MISSING_PID);
    }

    #[test]
    fn hard_exit_request_refuses_when_another_bridge_is_named_now() {
        // #456 review S8: the app watched bridge 4242 + TOKEN; bridge.json now names another bridge.
        let dir = tempfile::TempDir::new().unwrap();
        bridge_json(dir.path(), "linux:0b9c2f4e-1111-2222-3333-444455556666:4242:999999");
        let err = write_hard_exit_request_at(dir.path(), Some((4242, Some(TOKEN.to_string())))).unwrap_err();
        assert_eq!(err, ERR_BRIDGE_CHANGED);
        assert!(!dir.path().join(HARD_EXIT_REQUEST_FILE).exists());
        bridge_json(dir.path(), TOKEN);
        write_hard_exit_request_at(dir.path(), Some((4242, Some(TOKEN.to_string())))).unwrap();
        assert!(dir.path().join(HARD_EXIT_REQUEST_FILE).exists());
    }

    #[test]
    fn stop_kill_args_pass_the_watched_bridge() {
        // #456 review S8: the helper is told which bridge it may kill.
        let with_pin = stop_kill_args("nell", true, Some((4242, Some(TOKEN.to_string()))));
        assert_eq!(
            with_pin,
            vec![
                "supervisor", "stop", "--persona", "nell", "--kill", "--timeout", "180",
                "--skip-hard-exit-request", "--expect-pid", "4242", "--expect-token", TOKEN,
            ]
        );
        let no_pin = stop_kill_args("nell", false, None);
        assert_eq!(no_pin, vec!["supervisor", "stop", "--persona", "nell", "--kill", "--timeout", "180"]);
        assert!(!no_pin.iter().any(|a| a.starts_with("--expect")));
    }

    #[test]
    fn force_restart_runs_the_kill_helper_and_never_kills_by_pid_itself() {
        // C35: the forced path is `nell supervisor stop --kill`; no direct signal or TerminateProcess anywhere here.
        let src = include_str!("lib.rs");
        let start = src.find("async fn force_restart_bridge(").unwrap();
        let body = &src[start..start + src[start..].find("\n}\n").unwrap()];
        assert!(body.contains("stop_kill_args("));
        assert!(stop_kill_args("p", false, None).contains(&"--kill".to_string()));
        assert!(!body.contains("kill_on_drop"));
        let direct_kill = concat!("libc::", "kill(");
        let terminate = concat!("Terminate", "Process(");
        assert!(!src.contains(direct_kill));
        assert!(!src.contains(terminate));
    }

    // ── wait_for_start (Engine 6, HR5 part 4): millisecond budgets, every wait bounded by an outer 5 s timeout ──

    const T_BUDGET: std::time::Duration = std::time::Duration::from_millis(50);
    const T_POLL: std::time::Duration = std::time::Duration::from_millis(10);

    /// A status reader that answers the scripted readings in order and then repeats the last one.
    fn scripted(
        readings: Vec<Option<bool>>,
    ) -> impl FnMut() -> std::future::Ready<Option<bool>> {
        let mut i = 0;
        move || {
            let r = readings
                .get(i)
                .copied()
                .unwrap_or_else(|| readings.last().copied().flatten());
            i += 1;
            std::future::ready(r)
        }
    }

    /// Runs `wait_for_start` with `run`; the outer timeout turns a hang into a failed test.
    async fn waited<T>(
        run: impl std::future::Future<Output = T>,
        readings: Vec<Option<bool>>,
    ) -> (Result<T, StartWaitTimeout>, std::time::Duration) {
        let began = std::time::Instant::now();
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            wait_for_start(T_BUDGET, T_POLL, run, scripted(readings)),
        )
        .await
        .expect("wait_for_start never returned (bounded fallback)");
        (result, began.elapsed())
    }

    async fn finishes_after(ms: u64) -> u8 {
        tokio::time::sleep(std::time::Duration::from_millis(ms)).await;
        7
    }

    #[test]
    fn engine_progress_shown_reads_the_field() {
        assert_eq!(engine_progress_shown(&serde_json::json!({"engine_progress": {"phase": "rebuilding"}})), Some(true));
        assert_eq!(engine_progress_shown(&serde_json::json!({"engine_progress": null})), Some(false));
        assert_eq!(engine_progress_shown(&serde_json::json!({"alive": "unknown"})), None);
    }

    #[tokio::test]
    async fn wait_for_start_returns_the_commands_result() {
        let (r, _) = waited(finishes_after(0), vec![Some(false)]).await;
        assert_eq!(r, Ok(7));
    }

    #[tokio::test]
    async fn wait_for_start_gives_up_at_the_budget_with_no_engine_progress() {
        let (r, took) = waited(std::future::pending::<u8>(), vec![Some(false)]).await;
        assert_eq!(r, Err(StartWaitTimeout));
        assert!(took >= T_BUDGET);
    }

    #[tokio::test]
    async fn wait_for_start_keeps_the_command_running_across_steps() {
        // a long budget, so only a restarted or dropped command could fail this
        let began = std::time::Instant::now();
        let r = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            wait_for_start(
                std::time::Duration::from_secs(2),
                T_POLL,
                finishes_after(120),
                scripted(vec![Some(false)]),
            ),
        )
        .await
        .expect("wait_for_start never returned (bounded fallback)");
        assert_eq!(r, Ok(7));
        assert!(began.elapsed() >= std::time::Duration::from_millis(120));
    }

    #[tokio::test]
    async fn wait_for_start_does_not_give_up_while_engine_progress_is_shown() {
        // the command outlasts the 50 ms budget several times over
        let (r, _) = waited(finishes_after(300), vec![Some(true)]).await;
        assert_eq!(r, Ok(7));
    }

    #[tokio::test]
    async fn wait_for_start_gives_up_after_the_pause_ends() {
        // five paused steps (>= 50 ms not counted), then the record is gone: the budget runs from there
        let mut readings = vec![Some(true); 5];
        readings.push(Some(false));
        let (r, took) = waited(std::future::pending::<u8>(), readings).await;
        assert_eq!(r, Err(StartWaitTimeout));
        assert!(took >= T_BUDGET * 2);
    }

    #[tokio::test]
    async fn wait_for_start_keeps_a_shown_reading_when_a_status_read_times_out() {
        let (r, _) = waited(finishes_after(300), vec![Some(true), None]).await;
        assert_eq!(r, Ok(7));
    }

    #[tokio::test]
    async fn wait_for_start_keeps_an_absent_reading_when_a_status_read_times_out() {
        let (r, took) = waited(std::future::pending::<u8>(), vec![Some(false), None]).await;
        assert_eq!(r, Err(StartWaitTimeout));
        assert!(took >= T_BUDGET);
        let (r, _) = waited(std::future::pending::<u8>(), vec![None]).await;
        assert_eq!(r, Err(StartWaitTimeout));
    }

    #[tokio::test]
    async fn wait_for_start_counts_a_slow_status_read_against_the_budget() {
        let began = std::time::Instant::now();
        let slow = || async {
            tokio::time::sleep(std::time::Duration::from_millis(30)).await;
            Some(false)
        };
        let r = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            wait_for_start(T_BUDGET, T_POLL, std::future::pending::<u8>(), slow),
        )
        .await
        .expect("wait_for_start never returned (bounded fallback)");
        assert_eq!(r, Err(StartWaitTimeout));
        assert!(began.elapsed() >= T_BUDGET);
    }
}
