/**
 * App-level configuration — selected persona, window prefs.
 *
 * Lives at <NELLBRAIN_HOME>/app_config.json so it sits alongside the
 * personas/ directory the brain owns. Read on app boot to decide
 * whether to show the wizard (no persona selected → first launch)
 * or the main Companion Emergence UI.
 */

import { invoke } from "@tauri-apps/api/core";
import { fetchHealth, resetBridgeCredentialCache } from "./bridge";
import { alongside, waitForHealth, type EngineProgressCallback } from "./lib/engineProgress";
import { HEALTH_WAIT_MS, STATUS_POLL_MS } from "./lib/requestTimeout";
import { CANNOT_FIX, readDamageNote } from "./lib/damageNote";
import { errString } from "./lib/errString";

export interface AppConfig {
  selected_persona: string | null;
  always_on_top: boolean;
  reduced_motion: boolean;
}

const DEFAULT: AppConfig = {
  selected_persona: null,
  always_on_top: false,
  reduced_motion: false,
};

export async function readAppConfig(): Promise<AppConfig> {
  try {
    return await invoke<AppConfig>("read_app_config");
  } catch (e) {
    // Browser dev mode (no Tauri) — fall back to defaults.
    // Persona defaults to "nell" so the dev surface still works.
    console.warn("[appConfig] read_app_config failed, using defaults:", e);
    return { ...DEFAULT, selected_persona: import.meta.env.DEV ? "nell" : null };
  }
}

export async function writeAppConfig(config: AppConfig): Promise<void> {
  try {
    await invoke("write_app_config", { config });
  } catch (e) {
    console.warn("[appConfig] write_app_config failed (browser mode?):", e);
  }
}

// ---------------------------------------------------------------------------
// Migration / transfer types
// ---------------------------------------------------------------------------

export type MigrateSource = "nellbrain" | "emergence-kit" | "companion-emergence";

export interface PreflightIssue {
  code: string;
  message: string;
  detail?: unknown;
}

export interface ExistingCePreflight {
  ok: boolean;
  persona_name: string | null;
  imported_user_name: string | null;
  imported_voice_template: string | null;
  memory_count: number | null;
  crystallization_count: number | null;
  hebbian_edge_count: number | null;
  source_size_bytes: number;
  errors: PreflightIssue[];
  warnings: PreflightIssue[];
}

export interface PersonaSummary {
  name: string;
  last_opened_at: string | null;
  has_memories_db: boolean;
}

export interface SkippedMemory {
  id: string;
  reason: string;
  field: string;
  raw_snippet: string;
}

export interface MigrationReport {
  kind: "MigrationReport";
  source_kind: MigrateSource;
  memories_migrated: number;
  memories_skipped: SkippedMemory[];
  edges_migrated: number;
  crystallizations_migrated: number;
  bytes_copied: number;
  elapsed_seconds: number;
  personality_copied?: boolean;
}

// ---------------------------------------------------------------------------
// Persona helpers
// ---------------------------------------------------------------------------

export async function listPersonas(): Promise<PersonaSummary[]> {
  try {
    return await invoke<PersonaSummary[]>("list_personas");
  } catch (e) {
    console.warn("[appConfig] list_personas:", errString(e));
    return [];
  }
}

/** `nell supervisor start` exit 2: another start already holds the bridge lock, or a bridge is alive but not yet
 *  answering (a service the app's install, or the OS, has just started). */
const START_UNDER_WAY = /supervisor start failed \(exit 2\)/;

/** #456 review R2-M1: wait for a bridge another start has under way to answer /health; false after HEALTH_WAIT_MS, a wait
 *  that is paused while the engine's start-up record shows (HR5, lib/engineProgress.ts). */
async function awaitStartedBridge(persona: string, onProgress?: EngineProgressCallback): Promise<boolean> {
  resetBridgeCredentialCache(persona); // the starting bridge writes a new port and token
  return waitForHealth(persona, () => fetchHealth(persona), HEALTH_WAIT_MS, onProgress); // each request is bounded
}

/** Return once the bridge answers; throw `failure` (the start's error) when it does not. While the damage note exists only
 *  the note is read, with no time limit: the repair waits without one, removes the note and then starts the bridge (#838
 *  spec 8.7). A note that says "cannot be read or fixed" ends the wait with `failure`, since that repair has ended. The note is
 *  read again after a wait that failed, so damage found during it is waited for too. A note that cannot be looked at is
 *  waited for the same way; no repair runs for it, so once it can be read the start's error follows unless something else
 *  has started the bridge. */
async function awaitBridgeAfter(persona: string, failure: unknown, onProgress?: EngineProgressCallback): Promise<void> {
  for (;;) {
    while (await readDamageNote(persona)) {
      await new Promise<void>((r) => setTimeout(r, STATUS_POLL_MS));
      // Looked at after the wait, so that the repair a Retry starts has a moment to replace the state an earlier one left.
      // Accepted edge (P4): a repair that takes longer to say so shows the error once more; the next Retry waits.
      if ((await readDamageNote(persona))?.state === CANNOT_FIX) throw failure;
    }
    if (await awaitStartedBridge(persona, onProgress)) return;
    if (!(await readDamageNote(persona))) throw failure;
  }
}

/**
 * Start the persona's bridge (`nell supervisor start`, which waits for /health). With `onProgress`, the engine's start-up
 * progress (its first rebuild, the scale update) is read every few seconds while that blocking call runs and handed to the
 * callback, which is how the launch screen shows it; the waits here and in Rust pause while it shows. No callback: the
 * start shows nothing (the watchdog, the setup wizard).
 */
export async function ensureBridgeRunning(persona: string, onProgress?: EngineProgressCallback): Promise<void> {
  try {
    await alongside(persona, onProgress, () => invoke("ensure_bridge_running", { persona }));
  } catch (e) {
    // A start already under way (exit 2, review R2-M1), or one that found a damaged database (#838 spec 8.5), is not a
    // failure: wait for that bridge instead.
    if (START_UNDER_WAY.test(errString(e)) || (await readDamageNote(persona))) {
      await awaitBridgeAfter(persona, e, onProgress);
      return;
    }
    // Browser dev mode — Tauri's invoke is undefined. Treat as a no-op
    // and assume the bridge is already running externally; the next
    // fetch through bridge.ts will surface a real failure if it isn't.
    if (import.meta.env.DEV) {
      console.warn("[appConfig] ensure_bridge_running unavailable in browser dev; assuming external bridge:", e);
      return;
    }
    throw e;
  } finally {
    // A spawned bridge writes a new port and token to bridge.json (#365).
    resetBridgeCredentialCache(persona);
  }
}

/** Apply always-on-top to the main Tauri window. No-op in browser dev. */
export async function setAlwaysOnTop(value: boolean): Promise<void> {
  try {
    await invoke("set_always_on_top", { value });
  } catch (e) {
    if (import.meta.env.DEV) return;
    throw e;
  }
}

// ---------------------------------------------------------------------------
// Installer / init helpers
// ---------------------------------------------------------------------------

export interface InitArgs {
  persona: string;
  user_name: string | null;
  user_pronouns: string | null;
  voice_template: "default" | "example" | "skip";
  migrate_from: string | null;
  force: boolean;
  /** The model the user typed in the wizard, or null to keep the install's current setting. The model is one
   *  install-wide setting the brain owns; the app holds no default of its own. */
  model: string | null;
}

export interface InitResult {
  success: boolean;
  stdout: string;
  stderr: string;
  exit_code: number;
}

export async function runInit(args: InitArgs): Promise<InitResult> {
  return await invoke<InitResult>("run_init", { args });
}

export interface MigrateArgs {
  persona: string;
  /** Migration source kind — widened to include companion-emergence. */
  source: MigrateSource;
  /** Absolute path to the source brain's data directory. */
  input_dir: string;
  force: boolean;
}

/**
 * Run `nell migrate` against the given source brain. Used by the
 * wizard's StepInstalling to one-click import a NellBrain or
 * emergence-kit dataset into the new persona before the launchd
 * agent installs over it.
 */
export async function runMigrate(args: MigrateArgs): Promise<InitResult> {
  return await invoke<InitResult>("run_migrate", { args });
}

// ---------------------------------------------------------------------------
// Transfer / preflight helpers (Bundle 5 Tauri commands)
// ---------------------------------------------------------------------------

/**
 * Run a preflight check against an existing companion-emergence data
 * directory. Returns counts, detected persona name, and any errors or
 * warnings the Rust layer found — all without modifying the source.
 */
export async function runPreflightExistingCE(inputDir: string): Promise<ExistingCePreflight> {
  // Tauri 2 default arg deserialisation expects camelCase keys from JS for direct
  // command parameters (snake_case Rust params auto-rename to camelCase on the wire).
  // The earlier `input_dir` key was rejected at runtime — fix shipped after the
  // Windows wizard report (the previous tests asserted the wrong contract because
  // they mock invoke() and never round-trip through Tauri's deserialiser).
  return await invoke<ExistingCePreflight>("preflight_existing_ce", { inputDir });
}

/**
 * Open the given path in the OS file manager (Finder / Explorer / Nautilus).
 * Silently swallows errors — convenience helper, never load-bearing.
 */
export async function revealInFileManager(path: string): Promise<void> {
  try {
    await invoke("reveal_in_file_manager", { path });
  } catch (e) {
    console.warn("[appConfig] reveal_in_file_manager:", errString(e));
  }
}

/**
 * Return the resolved KINDLED_HOME / NELLBRAIN_HOME path on the host.
 * Returns null in browser dev mode (no Tauri runtime).
 */
export async function nellbrainHomePath(): Promise<string | null> {
  try {
    return await invoke<string>("nellbrain_home_path");
  } catch (e) {
    console.warn("[appConfig] nellbrain_home_path:", errString(e));
    return null;
  }
}

// ---------------------------------------------------------------------------
// System / prerequisites helpers
// ---------------------------------------------------------------------------

export interface ClaudeCliCheck {
  found: boolean;
  path: string | null;
  version: string | null;
}

/**
 * Probe the host for Anthropic's `claude` CLI — the LLM provider
 * the framework shells out to. Powers the wizard's prerequisites
 * step: when `found` is false the user gets install instructions
 * and re-checks until it passes. The Tauri side checks several
 * common install paths AND tries a bare `claude --version` so
 * Homebrew, ~/.local/bin, and /usr/local/bin installs all resolve.
 */
export async function checkClaudeCli(): Promise<ClaudeCliCheck> {
  return await invoke<ClaudeCliCheck>("check_claude_cli");
}

/**
 * Install the launchd LaunchAgent for the persona's supervisor.
 *
 * Run this after a successful runInit so first-launch users land
 * on the launchd-managed-supervisor model directly. The supervisor
 * then survives .app quit/relaunch cycles via launchd's KeepAlive,
 * which solves the "talk to Nell, close the app, brain dies" issue
 * the audit cycle motivated.
 *
 * macOS-only. Non-Darwin platforms return an explicit unsupported
 * result and the legacy Tauri-spawn-supervisor path keeps working unchanged.
 */
export async function installSupervisorService(persona: string): Promise<InitResult> {
  return await invoke<InitResult>("install_supervisor_service", { persona });
}

/**
 * Put `nell` on the user's PATH so they can run `nell ...` from a terminal.
 * Mirrors the supervisor-install shape: idempotent, never overwrites a user's
 * own `nell`, surfaces structured success/error the panel renders inline.
 *
 * The mechanism depends on the install: a symlink at ~/.local/bin/nell on
 * macOS and the Linux .deb; a small script at ~/.local/bin/nell that runs the
 * AppImage in CLI mode on a Linux AppImage; nell.cmd in a per-user folder plus
 * a user PATH entry on Windows. An AppImage running without FUSE gets no
 * shortcut and an explanation in `stderr` (exit 78).
 */
export async function installNellCliSymlink(): Promise<InitResult> {
  return await invoke<InitResult>("install_nell_cli_symlink");
}

/**
 * Give the brain its own clean `claude` login, separate from whatever
 * CLI session the user has open in their own terminal — keeps plugin/
 * skill noise from the user's setup out of the brain's provider calls.
 *
 * Three-step flow, mirrored by `BrainLoginPrompt`:
 * 1. `brainLoginStatus` — is the brain already authorized?
 * 2. `startBrainLogin` — spawns `claude auth login`; the process opens
 *    the browser itself, and returns the sign-in URL as a fallback link.
 * 3. `submitBrainLoginCode` — pastes the code back to finish the flow.
 * `cancelBrainLogin` tears down an in-flight attempt (e.g. "Not now").
 */
export async function brainLoginStatus(): Promise<{ authorized: boolean }> {
  return await invoke<{ authorized: boolean }>("brain_login_status");
}

export async function startBrainLogin(): Promise<{ url: string }> {
  return await invoke<{ url: string }>("start_brain_login");
}

export async function submitBrainLoginCode(
  code: string,
): Promise<{ ok: boolean; error: string | null }> {
  return await invoke<{ ok: boolean; error: string | null }>("submit_brain_login_code", { code });
}

export async function cancelBrainLogin(): Promise<void> {
  await invoke("cancel_brain_login");
}

// ── Brain updates from main (#286 slice 4) ─────────────────────────────

/** Rust `BrainUpdateCheck`; `reason` is one of: available, already_active,
 *  older_than_app, app_too_old, unsupported_manifest, unparseable_version,
 *  dev_build, unsupported_install, unreachable, bad_signature. */
export interface BrainUpdateCheck {
  available: boolean;
  commit: string | null;
  brain_version: string | null;
  reason: string;
  detail: string | null;
}

export interface BrainUpdateApplied {
  commit: string;
  brain_version: string;
  /** An overlay was active before the install: undo = roll back to it;
   *  otherwise undo = the release brain. */
  had_active: boolean;
}

export async function checkBrainUpdate(): Promise<BrainUpdateCheck> {
  return await invoke<BrainUpdateCheck>("check_brain_update");
}

/** Download, verify and install into the overlay. The caller restarts the bridge. */
export async function applyBrainUpdate(): Promise<BrainUpdateApplied> {
  return await invoke<BrainUpdateApplied>("apply_brain_update");
}

/** The updated bridge was unhealthy: previous overlay (or the release brain).
 *  Resolves the commit it landed on; null = the release brain (#335). */
export async function rollbackBrain(reason: string): Promise<string | null> {
  return await invoke<string | null>("rollback_brain", { reason });
}

/** "Use the release brain": clear the active overlay. The caller restarts the bridge. */
export async function revertBrain(): Promise<void> {
  await invoke<void>("revert_brain");
}

/** The launch check (#335): the active overlay, whether it has proven itself, how to undo it. */
export interface BrainOverlayStatus {
  active_commit: string | null;
  confirmed: boolean;
  undo: "rollback" | "revert";
}

/** `patient`: after a failed start, wait the full 30 s instead of the 5 s launch cap. */
export async function brainOverlayStatus(patient = false): Promise<BrainOverlayStatus> {
  return await invoke<BrainOverlayStatus>("brain_overlay_status", { patient });
}

/** The bridge came back healthy on `commit`: mark the overlay proven. */
export async function confirmBrainUpdate(commit: string): Promise<void> {
  await invoke<void>("confirm_brain_update", { commit });
}
