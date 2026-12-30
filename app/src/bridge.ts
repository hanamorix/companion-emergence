/**
 * Bridge client — talks to the companion-emergence bridge daemon.
 *
 * In Tauri builds, calls a Rust command to read the persona's
 * bridge.json (port + auth_token). In Vite dev, falls back to env
 * vars VITE_BRIDGE_URL + VITE_BRIDGE_TOKEN so the app still runs in
 * a plain browser tab.
 *
 * Every helper takes ``persona`` so the UI cannot accidentally talk
 * to the wrong bridge when more than one persona exists. The
 * credential cache is per-persona; switch personas → fresh lookup.
 */

import { invoke } from "@tauri-apps/api/core";
import { modelRejectionMessage, type ModelFallbackInfo } from "./lib/friendlyChatError";
import { isCheckFreeAlias } from "./lib/modelId";
import { REQUEST_TIMEOUT_MS } from "./lib/requestTimeout";

export interface BridgeCredentials {
  url: string;        // http base — for fetch() calls
  port: number;       // raw port — for ws:// construction
  authToken: string | null;
}

/** Per-persona credential cache. bridge.json is persona-scoped, so
 *  are the credentials. */
const cache = new Map<string, BridgeCredentials>();

/** Reset the credential cache. Useful when the user rotates the
 *  selected persona or a bridge restart invalidates a cached token. */
export function resetBridgeCredentialCache(persona?: string): void {
  if (persona) cache.delete(persona);
  else cache.clear();
}

function hasTauriRuntime(): boolean {
  const w = typeof window === "undefined" ? undefined : window as unknown as Record<string, unknown>;
  return Boolean(w && ("__TAURI_INTERNALS__" in w || "__TAURI__" in w));
}

export async function getBridgeCredentials(persona: string): Promise<BridgeCredentials> {
  const hit = cache.get(persona);
  if (hit) return hit;

  // Try Tauri command first (production build path).
  try {
    const creds = await invoke<{ port: number; auth_token: string | null }>(
      "get_bridge_credentials",
      { persona },
    );
    const result: BridgeCredentials = {
      url: `http://127.0.0.1:${creds.port}`,
      port: creds.port,
      authToken: creds.auth_token,
    };
    cache.set(persona, result);
    return result;
  } catch (e) {
    // Browser dev fallback only. In packaged Tauri production, silently
    // guessing 50000 can connect to the wrong persona or another local
    // service; surface the real credential failure instead.
    if (hasTauriRuntime()) throw e;

    const url = (import.meta.env.VITE_BRIDGE_URL as string) ?? "http://127.0.0.1:50000";
    const token = (import.meta.env.VITE_BRIDGE_TOKEN as string) ?? null;
    const portMatch = url.match(/:(\d+)/);
    const port = portMatch ? parseInt(portMatch[1], 10) : 50000;
    const result: BridgeCredentials = { url, port, authToken: token };
    cache.set(persona, result);
    return result;
  }
}

function authHeaders(creds: BridgeCredentials): HeadersInit {
  return creds.authToken
    ? { Authorization: `Bearer ${creds.authToken}`, "Content-Type": "application/json" }
    : { "Content-Type": "application/json" };
}

function authOnlyHeaders(creds: BridgeCredentials): HeadersInit {
  return creds.authToken ? { Authorization: `Bearer ${creds.authToken}` } : {};
}

/** Pass to bridgeFetch for a request that is safe to send twice: a GET, or a
 *  POST whose effect does not stack (a content-addressed upload, a setter
 *  that writes a value). */
const REPLAYABLE = { replayOnNetworkError: true } as const;

async function bridgeFetch(
  persona: string,
  makeRequest: (creds: BridgeCredentials) => Promise<Response>,
  { replayOnNetworkError = false }: { replayOnNetworkError?: boolean } = {},
): Promise<Response> {
  const creds = await getBridgeCredentials(persona);
  try {
    const response = await makeRequest(creds);
    // A 401 comes from the auth dependency, before any handler runs, so the
    // request had no effect and is always safe to send again.
    if (response.status !== 401 && response.status !== 403) return response;
  } catch (e) {
    // Network failures usually mean the bridge restarted and rewrote
    // bridge.json. A request that failed in flight may already have reached
    // the bridge (#365), so a non-replayable one is sent again only when the
    // fresh credentials name a different address: the old bridge is gone, so
    // the request was refused, never handled.
    resetBridgeCredentialCache(persona);
    const fresh = await getBridgeCredentials(persona);
    if (!replayOnNetworkError && fresh.url === creds.url) throw e;
    return await makeRequest(fresh);
  }

  resetBridgeCredentialCache(persona);
  const fresh = await getBridgeCredentials(persona);
  return await makeRequest(fresh);
}

export interface InteriorEntry {
  summary: string;
  /** ISO-8601 timestamp the entry was written at, or null if the
   *  writer didn't record one (legacy entries pre-2026-05-08 may
   *  not have it). */
  ts: string | null;
}

export interface PersonaState {
  persona: string;
  emotions: Record<string, number>;
  /** The feeling names the emotion engine calls high, from `engine.feels_high` (computed server-side). An array
   *  whenever the server's read of the engine worked (possibly empty); null when that call failed, and absent on
   *  older bridge builds. Without the list the avatar counts nothing as high. */
  feels_high?: string[] | null;
  body: BodyState | null;
  interior: {
    dream: InteriorEntry | null;
    research: InteriorEntry | null;
    heartbeat: InteriorEntry | null;
    reflex: InteriorEntry | null;
  };
  soul_highlight: SoulHighlight | null;
  /** The highest-resonance crystallization, when it is not soul_highlight (which is the newest, #637).
   *  Optional so an older bridge build, which does not send it, shows no strongest line. */
  soul_strongest?: SoulHighlight | null;
  connection: {
    provider: string | null;
    /** The model the chat job runs right now (the install-wide setting, or its shipped default after a rejection),
     *  for a claude-cli persona; null for any other provider (its own model is not a Claude id). */
    model: string | null;
    /** The picker word that model means (one of the three words the picker offers), or null for a custom id or another provider.
     *  Optional so older bridge builds degrade to no highlighted word. */
    model_choice?: string | null;
    last_heartbeat_at: string | null;
    /** Preset key from backend preset_key_for — "she/her" | "he/him" | "they/them" | null.
     *  Null means unset (defaults to they/them in the UI). */
    user_pronouns?: string | null;
    /** True iff the persona is authorized to leave autonomous notes.
     *  Optional so older bridge builds without the field degrade to off. */
    notes_enabled?: boolean;
    /** The resolved per-OS notes folder when enabled, else null/undefined. */
    notes_folder?: string | null;
    /** True iff Kindled-to-Kindled correspondence is enabled. */
    kindled_link_enabled?: boolean;
    /** The relay URL when enabled, else null/undefined. */
    kindled_relay_url?: string | null;
  };
  mode: "live" | "bridge_down" | "provider_down" | "offline";
  /** True iff orphan session buffers from a previous shutdown are still
   *  being re-ingested. Drives the chat panel "reconnecting your previous
   *  chat" banner. Optional in the type so older bridge builds (pre-Phase
   *  3.A) without the field still parse — falls through to undefined and
   *  the UI treats it as false. */
  recovering?: boolean;
  /** True iff felt-time state was rebuilt from JSONL logs after the
   *  bridge restarted with a stale or missing felt_time_state.json.
   *  Cleared on the next supervisor tick — banner is naturally short-lived.
   *  Optional so older bridge builds without the field degrade gracefully. */
  felt_time_recovered?: boolean;
  /** #246: True while the brain's Claude CLI login is expired (bridge-process
   *  state). The app shows the re-authorise offer while this is true.
   *  Optional so older bridge builds without the field degrade gracefully. */
  provider_auth_expired?: boolean;
  /** Models the Claude CLI rejected (unknown, or not available to this account) among the models the jobs are
   *  configured with or run now; [] when none. The connection panel shows a line for each (#440);
   *  the bridge drops a record when the model changes or a clean reply arrives for it. `failing_jobs` names the
   *  jobs whose shipped default is the rejected model, so they cannot run (#539).
   *  Optional so older bridge builds degrade gracefully. */
  model_rejections?: Array<{ model: string; since: string; last_at: string; count: number; failing_jobs?: string[] }>;
  /** The chat model setting in the install's settings file that the app does not support (the bridge runs the
   *  shipped default instead), shown cut and cleaned; null when the setting is supported (or the provider ignores
   *  it). The panel shows a plain line (#446). Optional so older bridge builds degrade gracefully. */
  model_unsupported?: string | null;
  /** The chat model, when it was saved without the Apply-time check being able to confirm it and no clean
   *  reply has arrived for it since; [] otherwise. The connection panel shows a plain notice (#440). */
  model_unconfirmed?: string[];
  /** Jobs that now run their shipped default model because the model they are set to was rejected; [] when none.
   *  The connection panel shows a plain line each. */
  model_fallbacks?: ModelFallbackInfo[];
  /** File writes she has proposed and that await the user's approve/decline.
   *  Each is the consent gate for one guarded write — `propose_write` queued
   *  it (writing nothing); the user commits it to disc or discards it via the
   *  PendingWriteCard. Only un-resolved, un-expired rows surface here.
   *  Optional so older bridge builds without the field parse — falls through
   *  to undefined and the UI treats it as an empty list. */
  pending_writes?: PendingWrite[];
  /** The voice edits that were shown and not answered, oldest first (#925). The event that brings one comes once; these keep
   *  it through a reload. Optional so older bridge builds without the field degrade to none. */
  voice_edits_waiting?: VoiceEditWaiting[];
  /** The messages she sent on her own in the last 24 hours that were neither answered nor closed, oldest first (#936). As
   *  above: they keep the cards through a reload, and older bridge builds without the field degrade to none. */
  messages_waiting?: MessageWaiting[];
  /** Gated background jobs and/or the heartbeat currently running in the
   *  bridge process (ram-spike-fix INC-11), ordered LONGEST-RUNNING FIRST
   *  by the bridge; [] when none are. Optional so older bridge builds
   *  without the field degrade to no line shown. A paused job is not
   *  included. */
  background_jobs?: BackgroundJob[];
  /** A `tunables.toml` the brain could not read (a syntax error, a duplicate key, not UTF-8), or one holding a value of the wrong
   *  type. The file is left exactly as it is; the settings that can be read are in use, and the others come from the start-up copy
   *  or are the defaults. `line` and `column` (1-based) are where the parser stopped, null when it gave none; `reason` is its
   *  short text. Persisted beside the file by whichever process found it, so every persona's bridge reports it until the user
   *  fixes the file (#462). Null/absent when there is nothing to say. Optional so older bridge builds degrade to no notice. */
  tunables_notice?: TunablesNotice | null;
  /** The persona's switch-over did not complete and the bridge started anyway on the feelings saved before: the one-line
   *  `reason`, and `log_path`, the runtime log that holds the full error (null when the brain could not name it). The brain
   *  keeps it until a later attempt clears the record, so the window shows it while it is non-null and cannot close it.
   *  Null/absent when there is nothing to say. Optional so older bridge builds degrade to no notice. */
  rebuild_notice?: RebuildNotice | null;
  /** The memory-search model is being downloaded by the bridge's background thread ("downloading"), or its download failed and
   *  it is not on this computer ("failed"); `size_gb` is the library's own figure, null when it has none. The brain keeps no
   *  copy of this: it is read from its state on each poll, so it goes when the download succeeds. Null/absent when there is
   *  nothing to say. Optional so older bridge builds degrade to no notice (#833). */
  embedding_download_notice?: EmbeddingDownloadNotice | null;
  /** #456 (Q6): the supervisor's state ("restarted" with its error, or "failed"); absent on older bridges. */
  supervisor?: SupervisorInfo | null;
  /** The size cap POST /upload enforces right now, in bytes (the user's `files.upload_max_bytes` setting, #560). Optional so
   *  older bridge builds without the field degrade to no check in the app: the bridge still refuses a larger file. */
  upload_max_bytes?: number | null;
}

/** See `PersonaState.tunables_notice`. */
export interface TunablesNotice {
  kind: "unreadable" | "wrong_type";
  line: number | null;
  column: number | null;
  reason: string | null;
  /** For `wrong_type`: the settings that hold a value of the wrong type. */
  settings?: string[];
  /** The settings in use from the start-up copy. */
  from_copy?: string[];
}

/** See `PersonaState.embedding_download_notice`. */
export interface EmbeddingDownloadNotice {
  state: "downloading" | "failed";
  size_gb: number | null;
}

/** See `PersonaState.rebuild_notice`. */
export interface RebuildNotice {
  reason: string | null;
  log_path: string | null;
}

/** One entry in `PersonaState.background_jobs` (ram-spike-fix INC-11). */
export interface BackgroundJob {
  /** The bridge's internal job/heartbeat name, e.g. "compaction" or
   *  "heartbeat" — see brain/bridge/central_cadence.py GATED_JOB_ORDER. */
  name: string;
  /** How long this name has been running, unbroken, in seconds. Measured
   *  server-side from `time.monotonic()`; not wall-clock, don't format it
   *  as a timestamp. */
  running_for_seconds: number;
}

/** One of `PersonaState.messages_waiting`: the fields its `initiate_delivered` event had, with the state it is in now. */
export interface MessageWaiting {
  audit_id: string;
  body: string;
  urgency: "notify" | "quiet";
  state: string;
  timestamp: string;
}

/** One of `PersonaState.voice_edits_waiting`: the fields its `initiate_delivered` event had. */
export interface VoiceEditWaiting {
  audit_id: string;
  body: string;
  diff: string | null;
  old_text: string;
  new_text: string | null;
  /** Why Accept would be refused now, or null. */
  cannot_apply: string | null;
}

export interface PendingWrite {
  id: string;
  op: "create" | "append";
  /** Resolved absolute target path. */
  path: string;
  /** Content preview, capped server-side at 2000 chars. */
  preview: string;
  /** True iff the real content is longer than the preview. */
  truncated: boolean;
  proposed_at: string;
}

export interface BodyState {
  energy: number;
  temperature: number;
  session_hours: number;
  days_since_contact: number;
  body_emotions: Record<string, number>;
  computed_at: string;
}

export interface SoulHighlight {
  id: string;
  moment: string;
  love_type: string;
  resonance: number;
  crystallized_at: string;
  why_it_matters: string | null;
}

export type FeedEntryType =
  | "dream"
  | "research"
  | "soul"
  | "outreach"
  | "voice_edit"
  | "monologue"
  | "attunement_backfill"
  | "attunement_crystal"
  | "pronoun_nudge";

export interface FeedEntry {
  type: FeedEntryType;
  ts: string;
  opener: string;
  body: string;
  audit_id: string | null;
}

async function fetchPersonaStateOnce(persona: string): Promise<PersonaState> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/persona/state`, { headers: authHeaders(creds) }),
    REPLAYABLE,
  );
  if (!r.ok) throw new Error(`/persona/state ${r.status}`);
  return await r.json();
}

export async function fetchPersonaState(persona: string): Promise<PersonaState> {
  return await fetchPersonaStateOnce(persona);
}

export async function fetchPersonaFeed(persona: string): Promise<FeedEntry[]> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/persona/feed`, { headers: authHeaders(creds) }),
    REPLAYABLE,
  );
  if (!r.ok) throw new Error(`/persona/feed ${r.status}`);
  const data = (await r.json()) as { entries: FeedEntry[] };
  return data.entries;
}

export interface NewSessionResponse {
  session_id: string;
  persona: string;
  created_at: string;
}

export async function newSession(persona: string): Promise<string> {
  const r = await bridgeFetch(persona, (creds) => fetch(`${creds.url}/session/new`, {
    method: "POST",
    headers: authHeaders(creds),
    body: JSON.stringify({ client: "tauri" }),
  }));
  if (!r.ok) throw new Error(`/session/new ${r.status}`);
  const data = (await r.json()) as NewSessionResponse;
  return data.session_id;
}

/**
 * Ask the bridge for the persona's currently-active session, if any.
 *
 * Returns a session id when the bridge has a recent open session
 * (younger than the finalize threshold) we should reattach to, or
 * ``null`` when there's nothing to attach to and the caller should
 * fall back to ``newSession``. Throws on non-2xx so the caller can
 * decide whether to swallow the failure or surface it; ChatPanel
 * treats a throw the same as null (transient network flake).
 *
 * Part of the F-201 sticky-session reattach: combined with the
 * server-side hydration path (a bridge stop leaves the session buffers
 * on disk), this lets Cmd-Q + reopen pick up mid-thread instead of
 * starting a fresh session every cold start.
 */
export async function fetchActiveSession(persona: string): Promise<string | null> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/sessions/active`, { headers: authHeaders(creds) }),
    REPLAYABLE,
  );
  if (!r.ok) throw new Error(`/sessions/active ${r.status}`);
  const data = (await r.json()) as { session_id: string | null };
  return data.session_id;
}

export interface ChatResponse {
  session_id: string;
  reply: string;
  turn: number;
  tool_invocations: Array<{ name: string; arguments: Record<string, unknown>; result_summary?: string }>;
  duration_ms: number;
  metadata: Record<string, unknown>;
}

export async function sendChat(persona: string, sessionId: string, message: string): Promise<ChatResponse> {
  const r = await bridgeFetch(persona, (creds) => fetch(`${creds.url}/chat`, {
    method: "POST",
    headers: authHeaders(creds),
    body: JSON.stringify({ session_id: sessionId, message }),
  }));
  if (!r.ok) {
    const text = await r.text();
    throw new Error(`/chat ${r.status}: ${text.slice(0, 200)}`);
  }
  return await r.json();
}

export interface FileUploadResponse {
  /** Discriminates the on-disk store the file landed in. */
  kind: "image" | "file";
  sha: string;
  /** Present for kind === "image" — the sniffed MIME type. */
  media_type?: string;
  /** Present for kind === "file" — display-only original filename. */
  filename?: string;
  size_bytes: number;
}

/** @deprecated use {@link FileUploadResponse} — /upload now accepts any file. */
export type ImageUploadResponse = FileUploadResponse;

/**
 * Upload a File (image or non-image) to the bridge's widened /upload.
 * Returns the discriminated sha-addressable record on success. Throws on
 * non-200 (413 too large, 422 image integrity mismatch, 401 unauthorised).
 */
export async function uploadImage(persona: string, file: File): Promise<FileUploadResponse> {
  const fd = new FormData();
  fd.append("file", file);
  // Note: don't set Content-Type — fetch will pick the multipart boundary.
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/upload`, { method: "POST", headers: authOnlyHeaders(creds), body: fd }),
    REPLAYABLE,
  );
  if (!r.ok) {
    let detail = "";
    try {
      const body = await r.json();
      detail = body?.detail ?? "";
    } catch {
      detail = await r.text();
    }
    throw new Error(`/upload ${r.status}: ${detail.slice(0, 200)}`);
  }
  return (await r.json()) as FileUploadResponse;
}

/**
 * Close a session — flushes its buffer through the ingest pipeline.
 * Throws on non-2xx so callers can surface "memory save pending/failed"
 * status to the user; previously this swallowed errors silently.
 */
export interface CloseSessionOptions {
  /** Keep the close request alive during page/app unload when supported. */
  keepalive?: boolean;
}

export interface CloseSessionResponse {
  session_id: string;
  closed: boolean;
  /**
   * The bridge refused the model call as "not now" (an expired login, a stopping bridge): nothing was extracted or failed, the buffer is
   * kept and the session stays registered. A 200 with `deferred` is NOT a saved snapshot or a closed session. Absent on older bridges.
   */
  deferred?: boolean;
  /** Another extraction of the same session was running, so this pass did nothing. A 200 with `busy` is not a saved snapshot either. Absent on older bridges. */
  busy?: boolean;
  committed: number;
  enqueued: number;
  deduped: number;
  soul_candidates: number;
  soul_queue_errors: number;
  errors: number;
}

function closeErrorDetail(body: unknown): string {
  if (body && typeof body === "object" && "detail" in body) {
    const detail = (body as { detail?: unknown }).detail;
    if (detail && typeof detail === "object") {
      const d = detail as Partial<CloseSessionResponse> & { code?: string };
      return `${d.code ?? "ingest_failed"}; closed=${d.closed ?? false}; errors=${d.errors ?? "?"}`;
    }
    if (typeof detail === "string") return detail;
  }
  return "ingest_failed";
}

export async function closeSession(
  persona: string,
  sessionId: string,
  options: CloseSessionOptions = {},
): Promise<CloseSessionResponse> {
  const r = await bridgeFetch(persona, (creds) => fetch(`${creds.url}/sessions/close`, {
    method: "POST",
    headers: authHeaders(creds),
    body: JSON.stringify({ session_id: sessionId }),
    keepalive: options.keepalive,
  }));
  if (!r.ok) {
    let detail = "";
    try {
      detail = closeErrorDetail(await r.json());
    } catch {
      const text = await r.text().catch(() => "");
      detail = text.slice(0, 200);
    }
    throw new Error(`/sessions/close ${r.status}: ${detail}`);
  }
  return (await r.json()) as CloseSessionResponse;
}

/**
 * Extract memories from a session's live buffer without deleting the buffer.
 *
 * Non-destructive variant of closeSession: uses a cursor sidecar to extract
 * only turns added since the previous snapshot. The raw replay buffer is
 * preserved on disk so a future close or finalise pass can still commit it.
 * Use this wherever replay buffer preservation is required (app close).
 */
export async function snapshotSession(
  persona: string,
  sessionId: string,
  options: CloseSessionOptions = {},
): Promise<CloseSessionResponse> {
  const r = await bridgeFetch(persona, (creds) => fetch(`${creds.url}/sessions/snapshot`, {
    method: "POST",
    headers: authHeaders(creds),
    body: JSON.stringify({ session_id: sessionId }),
    keepalive: options.keepalive,
  }));
  if (!r.ok) {
    let detail = "";
    try {
      detail = closeErrorDetail(await r.json());
    } catch {
      const text = await r.text().catch(() => "");
      detail = text.slice(0, 200);
    }
    throw new Error(`/sessions/snapshot ${r.status}: ${detail}`);
  }
  return (await r.json()) as CloseSessionResponse;
}

// ── Bridge restart support (v0.0.14) ───────────────────────────────────

/**
 * Ask the bridge to stop (#456). 202: the stop began. 503 `{"code": "bridge_stopping"}`: it had begun already. The
 * stop itself waits for everything running to finish (no time limit); follow it with `readBridgeShutdown` and
 * `bridgeStatus`, never over HTTP (the listener closes once the stop begins). `reason` is "app_restart" for the
 * app's restarts; none = the bridge records "manual_restart".
 */
export async function shutdownBridge(
  persona: string,
  signal?: AbortSignal,
  reason?: "app_restart" | "user_stop",
): Promise<Response> {
  return bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/supervisor/shutdown`, {
      method: "POST",
      headers: authHeaders(creds),
      body: reason ? JSON.stringify({ reason }) : undefined,
      signal,
    }),
  );
}

/**
 * The forced path (#456 D10): `nell supervisor stop --kill` (identity-checked; the bridge and every process it
 * started), then the normal start, inside Rust. `skipHardExitRequest`: after a hard exit the bridge ignored, do not
 * ask it again. `startAfter` false (a service install, #456 review M4): only end the bridge. `expected` (the watched
 * bridge, review S8): the helper kills only that bridge, else rejects with `bridge_changed`. Rejects with the helper's
 * error (or `force_restart_timeout` when the kill is still running).
 */
export async function invokeForceRestart(
  persona: string,
  skipHardExitRequest = false,
  startAfter = true,
  expected?: { pid: number; pid_token: string | null },
): Promise<void> {
  try {
    await invoke<void>("force_restart_bridge", {
      persona,
      skipHardExitRequest,
      startAfter,
      pid: expected?.pid ?? null,
      pidToken: expected?.pid_token ?? null,
    });
  } finally {
    // The respawned bridge writes a new port and token to bridge.json (#365).
    resetBridgeCredentialCache(persona);
  }
}

/** The stop progress record of the current bridge (#456; tests/fixtures/bridge_watcher_files/progress.json). */
export interface BridgeShutdown {
  version?: number;
  pid: number;
  pid_token: string | null;
  persona?: string | null;
  phase?: string | null;
  requested_at?: string | null;
  reason?: string | null;
  tasks: string[];
  count?: number | null;
  updated_at?: string | null;
}

/** The progress record of the bridge bridge.json names, or null (no stop recorded, or a record of another process). */
export async function readBridgeShutdown(persona: string): Promise<BridgeShutdown | null> {
  return invoke<BridgeShutdown | null>("read_bridge_shutdown", { persona });
}

/** Ask the current bridge (its pid + identity token) for a hard exit (#456 D17). With ``expected`` (the bridge being
 *  watched) the request is refused with `bridge_changed` when bridge.json names another bridge now (review S8). */
export async function requestBridgeHardExit(
  persona: string,
  expected?: { pid: number; pid_token: string | null },
): Promise<void> {
  await invoke<void>("request_bridge_hard_exit", { persona, pid: expected?.pid ?? null, pidToken: expected?.pid_token ?? null });
}

/** The supervisor's state (#456 Q6): "running" | "restarted" | "failed" | "stopped" | "starting". */
export interface SupervisorInfo {
  state: string;
  restarts: number;
  last_error: string | null;
  last_error_at: string | null;
}

/** The engine's start-up record while a live process runs the first rebuild ("rebuilding", counting once `total` is
 *  known) or the scale update ("rescaling", no count): `engine_progress` of `nell supervisor status --json`
 *  (tests/fixtures/bridge_watcher_files/engine_progress.json). Only a record whose writer is alive is reported. */
export interface EngineProgress {
  phase: string;
  done: number | null;
  total: number | null;
  persona?: string;
  pid?: number;
  pid_token?: string | null;
  updated_at?: string;
  version?: number;
}

/** `nell supervisor status --json` (#456; tests/fixtures/bridge_watcher_files/status.json). */
export interface BridgeStatus {
  alive: "alive" | "gone" | "unknown";
  legacy?: boolean;
  proven?: boolean;
  pid?: number | null;
  pid_token?: string | null;
  identity?: string | null;
  phase?: string | null;
  stop_reason?: string | null;
  stop_requested_at?: string | null;
  stop_intent?: { state: string; pid: number; pid_token: string | null; reason?: string } | null;
  remaining?: { count: number | null; tasks: string[] | null } | null;
  /** Present while a live process runs the engine's start-up rebuild or scale update (HR5); null or missing otherwise. */
  engine_progress?: EngineProgress | null;
  client_origin?: string | null;
  service_installed?: boolean;
  recovery_needed?: boolean;
  /** A damaged database stopped the app and its repair has not finished, or it cannot be told whether there is a damage
   *  note (#838). */
  repair_pending?: boolean;
  supervisor?: SupervisorInfo | null;
  kill_bound_s?: number;
}

/** The bridge's status from files and process checks only (no HTTP). A timeout or failure is "unknown". */
export async function bridgeStatus(persona: string): Promise<BridgeStatus> {
  try {
    return await invoke<BridgeStatus>("bridge_status", { persona });
  } catch {
    return { alive: "unknown" };
  }
}

// ── Chat history hydration (v0.0.15-alpha.2 Phase 3B) ──────────────────

/** One turn on the bridge's on-disk JSONL log, translated for the UI. */
export interface ChatHistoryEntry {
  /** "user" / "assistant" — the bridge maps speaker→role server-side. */
  role: "user" | "assistant" | string;
  /** Plain text body (the bridge stripped/translated "text" → "content"). */
  content: string;
  /** ISO-8601 timestamp when the turn was logged, or null on older entries
   *  where the writer didn't record one. */
  ts?: string | null;
  /** 1-indexed turn number synthesized from the log's line order. */
  turn: number;
}

export interface ChatHistoryResponse {
  messages: ChatHistoryEntry[];
  /** Pagination cursor for the next older page — null when no more turns. */
  next_before_turn: number | null;
  /** The sid actually served — differs from the request sid after a rollover redirect (#199). */
  session_id?: string;
}

/**
 * Fetch the on-disk turn history for a session so the chat panel can
 * replay a reopened conversation. Missing-session responses come back
 * with an empty messages array (the bridge returns 200, not 404), so
 * callers only need to handle the empty-array case + non-2xx throws.
 *
 * ``beforeTurn`` is the pagination cursor: omit for the most recent
 * page, pass ``next_before_turn`` from a previous response to walk
 * back. ``limit`` caps the page size; the bridge clamps it to its own
 * upper bound.
 */
export async function fetchChatHistory(
  persona: string,
  sessionId: string,
  limit = 200,
  beforeTurn?: number,
): Promise<ChatHistoryResponse> {
  const params = new URLSearchParams({
    session_id: sessionId,
    limit: String(limit),
  });
  if (beforeTurn !== undefined) params.set("before_turn", String(beforeTurn));
  const qs = params.toString();
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/chat/history?${qs}`, { headers: authOnlyHeaders(creds) }),
    REPLAYABLE,
  );
  if (!r.ok) throw new Error(`/chat/history ${r.status}`);
  return (await r.json()) as ChatHistoryResponse;
}

/** /health.overlay (#286): the brain-main overlay the bridge runs; null = the release brain. */
export interface BridgeOverlay {
  commit: string | null;
  brain_version: string | null;
  /** false: the overlay was built for another bundle (the app was reinstalled
   *  under a running bridge) — treat the bridge as stale. */
  bundle_match?: boolean;
}

export interface BridgeHealth {
  liveness: string;
  version?: string;
  /** #594: release version + commit of the running brain, for display only (`version` is the one to compare). */
  build?: string;
  overlay?: BridgeOverlay | null;
  /** #335: KINDLED_NO_OVERLAY is set on the bridge — any overlay is ignored on purpose. */
  overlay_disabled?: boolean;
}

/** Lightweight /health probe used by the restart hook's poll loop and the
 *  boot-time version handshake.  The `version` field is present from v0.0.33+
 *  (bridge V2 handshake); older bridges omit it. */
export async function fetchHealth(persona: string, signal?: AbortSignal): Promise<BridgeHealth> {
  // #456 review: a wedged bridge can accept the connection and never answer; without a caller's signal the probe is
  // cut after REQUEST_TIMEOUT_MS.
  const own = signal ? null : new AbortController();
  const timer = own ? setTimeout(() => own.abort(), REQUEST_TIMEOUT_MS) : undefined;
  try {
    const r = await bridgeFetch(persona, (creds) =>
      fetch(`${creds.url}/health`, { headers: authOnlyHeaders(creds), signal: signal ?? own?.signal }),
      REPLAYABLE,
    );
    if (!r.ok) throw new Error(`/health ${r.status}`);
    return (await r.json()) as BridgeHealth;
  } finally {
    clearTimeout(timer);
  }
}

/** The chat model: one of the picker's words or a full model id (it starts with "claude-"). */
export type ChatModel = string;

/**
 * Set the chat model for the whole install (every persona shares it).
 *
 * POSTs {model} to POST /persona/config/model. The bridge validates the word (sonnet / opus / haiku) or the full
 * id and writes it as the value in the install's settings file (tunables.toml); nothing is switched live, because
 * every bridge reads the file on every call. For `opus` or a typed id (not the words sonnet and haiku) the bridge first
 * makes one check call to Claude; if Claude rejects the model nothing is saved and the thrown message says so.
 *
 * Resolves to the bridge's `checked` flag: true when the check call confirmed the id, false when the check
 * could not run (the id was saved anyway), undefined when no check was made.
 *
 * Throws on any non-2xx response. A request that runs a check (`opus` and every full id) is NOT replayed after a
 * network failure: the setter is idempotent, but a replay would run a second check call. `sonnet` and `haiku` never
 * run one, so those two are replayed.
 */
export async function setPersonaModelFull(
  persona: string,
  model: ChatModel,
): Promise<{ checked?: boolean }> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/persona/config/model`, {
      method: "POST",
      headers: authHeaders(creds),
      body: JSON.stringify({ model }),
    }),
    isCheckFreeAlias(model) ? REPLAYABLE : {},
  );
  if (!r.ok) {
    const body = await r.json().catch(() => null);
    if (r.status === 400 && body && body.error === "model_unavailable") {
      const rejected = typeof body.model === "string" ? body.model : model;
      throw new Error(modelRejectionMessage(rejected, "picker"));
    }
    if (r.status === 400 && body && body.error === "model_not_applicable") {
      throw new Error("This persona does not use Claude, so there is no Claude model to choose.");
    }
    if (r.status === 500 && body && body.error === "tunables_unwritable") {
      throw new Error(
        "The model setting could not be saved because the settings file is damaged, locked or has no settings in it. " +
          "See the settings-file notice in the app, then try again.",
      );
    }
    throw new Error(`setPersonaModel failed: ${r.status}`);
  }
  const ok = await r.json().catch(() => null);
  return { checked: ok && typeof ok.checked === "boolean" ? ok.checked : undefined };
}

/** Like {@link setPersonaModelFull} but resolves to the `checked` flag alone. */
export async function setPersonaModel(
  persona: string,
  model: ChatModel,
): Promise<boolean | undefined> {
  return (await setPersonaModelFull(persona, model)).checked;
}

/** Response from POST /persona/config/notes. */
export interface NotesConfig {
  ok: boolean;
  enabled: boolean;
  /** The resolved per-OS notes folder, or null when disabled. */
  folder: string | null;
}

/**
 * Enable/disable autonomous persona notes for the given persona.
 *
 * POSTs {enabled} to POST /persona/config/notes. On enable the bridge
 * resolves the per-OS folder (platformdirs Documents / '<Persona> Notes'),
 * creates it, and persists it to persona_config.json. The client supplies
 * no path — the system picks the folder. Returns {ok, enabled, folder}.
 */
export async function setPersonaNotes(
  persona: string,
  enabled: boolean,
): Promise<NotesConfig> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/persona/config/notes`, {
      method: "POST",
      headers: authHeaders(creds),
      body: JSON.stringify({ enabled }),
    }),
    REPLAYABLE,
  );
  if (!r.ok) throw new Error(`setPersonaNotes failed: ${r.status}`);
  return (await r.json()) as NotesConfig;
}

export interface KindledLinkConfig {
  kindled_link_enabled: boolean;
  kindled_relay_url: string | null;
}

export async function setKindledLinkEnabled(
  persona: string,
  enabled: boolean,
  relayUrl: string | null,
): Promise<KindledLinkConfig> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/persona/config/kindled-link`, {
      method: "POST",
      headers: authHeaders(creds),
      body: JSON.stringify({ enabled, relay_url: relayUrl }),
    }),
    REPLAYABLE,
  );
  if (!r.ok) throw new Error(`setKindledLinkEnabled failed: ${r.status}`);
  return (await r.json()) as KindledLinkConfig;
}

/** Status returned by GET /kindled-link/status. */
export interface KindledLinkStatus {
  relay_ok: boolean | null;
  last_poll_ts: string | null;
  last_push_ts: string | null;
  degraded_peers: string[];
  recovered: boolean;
}

/**
 * Fetch relay health + recovery flag for the KindledLinksPanel.
 * Throws on non-2xx (401 unauthed, etc).
 */
export async function fetchKindledLinkStatus(persona: string): Promise<KindledLinkStatus> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/kindled-link/status`, { headers: authHeaders(creds) }),
    REPLAYABLE,
  );
  if (!r.ok) throw new Error(`/kindled-link/status ${r.status}`);
  return (await r.json()) as KindledLinkStatus;
}

export type PronounPreset = "she/her" | "he/him" | "they/them";

/** Persist the user's pronoun preset. POSTs {preset} to /persona/config/pronouns. */
export async function setPersonaPronouns(
  persona: string,
  preset: PronounPreset,
): Promise<void> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/persona/config/pronouns`, {
      method: "POST",
      headers: authHeaders(creds),
      body: JSON.stringify({ preset }),
    }),
    REPLAYABLE,
  );
  if (r.status === 404) {
    // Route absent = the running bridge predates the pronouns endpoint
    // (a pre-update process that survived the app update — common on
    // Windows where pre-v0.0.33 stop paths were broken).
    throw new Error(
      "setPersonaPronouns failed: 404 — the companion's brain is running an " +
        "older version. Restart the bridge from the connection panel (or " +
        "reboot) and try again.",
    );
  }
  if (!r.ok) throw new Error(`setPersonaPronouns failed: ${r.status}`);
}

// ── Memory recovery (forgetting-edge-cascade) ──────────────────────────

export interface RecoverPreflight {
  mode: string;
  missing: number;
  unfade: number;
}

export interface RecoverResult {
  success: boolean;
  stdout: string;
  stderr: string;
  exit_code: number;
}

export async function invokeRecoverPreflight(
  persona: string, sourceDir: string | null,
): Promise<RecoverPreflight> {
  return invoke<RecoverPreflight>("preflight_recover", { persona, sourceDir });
}

export async function invokeRunRecover(
  persona: string, sourceDir: string | null, force: boolean, dryRun: boolean,
): Promise<RecoverResult> {
  return invoke<RecoverResult>("run_recover", {
    args: { persona, source_dir: sourceDir, force, dry_run: dryRun },
  });
}

// ── User attunement (v0.0.28-alpha.1) ──────────────────────────────────

/** A single real-time read of the user's tone, cadence, and mood from
 *  the most recent chat turn. Null when no read has been produced yet
 *  (fresh persona, or attunement extractor not yet active). */
export interface CurrentRead {
  ts: string;
  source_turn_id: string;
  tone_label: string;
  tone_justification: string;
  cadence_label: string;
  cadence_justification: string;
  mood_valence: number;
  mood_intensity: number;
  predicted_arc_shape: string;
  schema_version: string;
}

/** A durable learned pattern about the user, extracted from backfill or
 *  from a sequence of consistent real-time reads. */
export interface LearnedPattern {
  id: string;
  category: "tone" | "cadence" | "topic_affinity" | "response_shape" | "relational";
  canonical_key: string;
  description: string;
  evidence_count: number;
  maturity: "immature" | "forming" | "known" | "falsified";
  first_seen_at: string;
  last_confirmed_at: string;
  last_addressed_at: string | null;
  crystallised_at: string | null;
  falsified_at: string | null;
  examples: string[];
  schema_version: string;
}

/** Summary of the most recent (or currently-running) backfill pass over
 *  historical chat windows. Null when no backfill has been attempted. */
export interface AttunementBackfill {
  started_at: string;
  total_windows: number;
  sampled_windows: number;
  processed_windows: number;
  patterns_emitted: number;
  status: "complete" | "running" | "interrupted" | "deferred_to_next_day";
  last_cursor: string;
  schema_version: string;
}

/** Full payload returned by GET /persona/attunement. */
export interface AttunementPayload {
  current_read: CurrentRead | null;
  learned_patterns: LearnedPattern[];
  backfill: AttunementBackfill | null;
}

/**
 * Fetch the attunement snapshot for a persona — current real-time read,
 * all learned patterns, and the last backfill summary.
 *
 * Returns null fields for a fresh persona that has not yet produced any
 * attunement data. Throws on non-2xx so the caller can decide whether
 * to surface an error or silently skip the panel.
 */
export async function fetchAttunement(persona: string): Promise<AttunementPayload> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/persona/attunement`, { headers: authHeaders(creds) }),
    REPLAYABLE,
  );
  if (!r.ok) throw new Error(`/persona/attunement ${r.status}`);
  return (await r.json()) as AttunementPayload;
}

// ── Voice-edit proposal actions (v0.0.31 Phase C) ─────────────────────────

/**
 * Accept a voice-edit proposal. Pass ``editedText`` to accept with
 * user-supplied modifications; omit (or pass null) to accept as-is.
 * A 409 means the edit can't be applied (the voice file changed since it was
 * proposed, say): the brain's reason comes back. Throws on any other non-2xx.
 */
export async function acceptVoiceEdit(
  persona: string,
  auditId: string,
  editedText?: string | null,
): Promise<{ ok: true } | { ok: false; cannotApply: string }> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/initiate/voice-edit/accept`, {
      method: "POST",
      headers: authHeaders(creds),
      body: JSON.stringify({
        audit_id: auditId,
        ...(editedText ? { with_edits: editedText } : {}),
      }),
    }),
  );
  if (r.status === 409) {
    const body = (await r.json().catch(() => null)) as { detail?: unknown } | null;
    const detail = body?.detail;
    return {
      ok: false,
      cannotApply: typeof detail === "string" && detail ? detail : "The brain refused it and didn't say why.",
    };
  }
  if (!r.ok) throw new Error(`/initiate/voice-edit/accept ${r.status}`);
  return { ok: true };
}

/**
 * Reject a voice-edit proposal. Throws on non-2xx.
 */
export async function rejectVoiceEdit(
  persona: string,
  auditId: string,
): Promise<unknown> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/initiate/voice-edit/reject`, {
      method: "POST",
      headers: authHeaders(creds),
      body: JSON.stringify({ audit_id: auditId }),
    }),
  );
  if (!r.ok) throw new Error(`/initiate/voice-edit/reject ${r.status}`);
  return await r.json();
}

/**
 * Approve a pending file write — commits it to disc (the guard re-runs at
 * commit time, TOCTOU). Throws on non-2xx (404 unknown id, 409 already
 * resolved). Auth-gated.
 */
export async function approvePendingWrite(
  persona: string,
  id: string,
): Promise<unknown> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/persona/writes/${encodeURIComponent(id)}/approve`, {
      method: "POST",
      headers: authOnlyHeaders(creds),
    }),
  );
  if (!r.ok) throw new Error(`/persona/writes/${id}/approve ${r.status}`);
  return await r.json();
}

/**
 * Decline a pending file write — discards it, nothing touches disc. Throws
 * on non-2xx (404 unknown id, 409 already resolved). Auth-gated.
 */
export async function declinePendingWrite(
  persona: string,
  id: string,
): Promise<unknown> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/persona/writes/${encodeURIComponent(id)}/decline`, {
      method: "POST",
      headers: authOnlyHeaders(creds),
    }),
  );
  if (!r.ok) throw new Error(`/persona/writes/${id}/decline ${r.status}`);
  return await r.json();
}

// ── Kindled-link federation (Phase 6 Task 6) ──────────────────────────────

/** A single Kindled peer this companion is linked to. */
export interface KindledPeer {
  peer_id: string;
  fingerprint: string;
  relay_url: string | null;
  consent_state: string;
  stage: string;
  affinity_tags: string[];
  has_active_session: boolean;
}

/** One row of a Kindled transcript between two linked peers. */
export interface KindledTranscriptRow {
  seq: number;
  direction: string;
  text: string;
  provenance: string;
  ts: string;
}

/** Metadata about held (pending/remote) correspondence from linked peers. */
export interface KindledHolds {
  held_count: number;
  items: { session_id: string; created_at: string }[];
}

/**
 * Fetch the list of Kindled peers this companion is linked to.
 * Throws on non-2xx (401 unauthed, 403 forbidden, etc).
 */
export async function fetchKindledPeers(persona: string): Promise<KindledPeer[]> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/kindled-link/peers`, { headers: authHeaders(creds) }),
    REPLAYABLE,
  );
  if (!r.ok) throw new Error(`/kindled-link/peers ${r.status}`);
  return ((await r.json()) as { peers: KindledPeer[] }).peers;
}

/**
 * Fetch the transcript of correspondence with a specific Kindled peer.
 * Returns an empty array for an unknown peer (bridge returns 200 + []).
 * Throws on non-2xx (401 unauthed, etc).
 */
export async function fetchKindledTranscript(persona: string, peerId: string): Promise<KindledTranscriptRow[]> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/kindled-link/peers/${encodeURIComponent(peerId)}/transcript`,
      { headers: authHeaders(creds) }),
    REPLAYABLE,
  );
  if (!r.ok) throw new Error(`/kindled-link/transcript ${r.status}`);
  return ((await r.json()) as { transcript: KindledTranscriptRow[] }).transcript;
}

/**
 * Fetch metadata about held correspondence from Kindled peers.
 * Throws on non-2xx (401 unauthed, etc).
 */
export async function fetchKindledHolds(persona: string): Promise<KindledHolds> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/kindled-link/holds`, { headers: authHeaders(creds) }),
    REPLAYABLE,
  );
  if (!r.ok) throw new Error(`/kindled-link/holds ${r.status}`);
  return (await r.json()) as KindledHolds;
}

/**
 * Create a new Kindled invite for peer discovery.
 * Optional relayUrl defaults to null (use the brain's default relay).
 * Throws on non-2xx (401 unauthed, etc).
 */
export async function createKindledInvite(persona: string, relayUrl?: string): Promise<{ invite: unknown; fingerprint: string; fingerprint_phrase: string }> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/kindled-link/invite`, {
      method: "POST",
      headers: { ...authHeaders(creds), "Content-Type": "application/json" },
      body: JSON.stringify({ relay_url: relayUrl ?? null }),
    }),
  );
  if (!r.ok) throw new Error(`/kindled-link/invite ${r.status}`);
  return (await r.json()) as { invite: unknown; fingerprint: string; fingerprint_phrase: string };
}

/**
 * Accept a Kindled invite code to link with a peer.
 * Throws on non-2xx (401 unauthed, 400 invalid invite, etc).
 */
export async function acceptKindledInvite(persona: string, invite: unknown): Promise<{ peer_id: string; fingerprint_phrase: string }> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/kindled-link/invite/accept`, {
      method: "POST",
      headers: { ...authHeaders(creds), "Content-Type": "application/json" },
      body: JSON.stringify({ invite }),
    }),
  );
  if (!r.ok) throw new Error(`/kindled-link/invite/accept ${r.status}`);
  return (await r.json()) as { peer_id: string; fingerprint_phrase: string };
}

/**
 * Set the consent state for a Kindled peer relationship.
 * Action must be one of: "pause", "resume", "revoke", "block".
 * Throws on non-2xx (401 unauthed; 400 unknown peer / illegal transition / unknown action).
 */
export async function setKindledConsent(persona: string, peerId: string, action: "pause" | "resume" | "revoke" | "block"): Promise<void> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/kindled-link/peers/${encodeURIComponent(peerId)}/consent`, {
      method: "POST",
      headers: { ...authHeaders(creds), "Content-Type": "application/json" },
      body: JSON.stringify({ action }),
    }),
  );
  if (!r.ok) throw new Error(`/kindled-link/consent ${r.status}`);
}

export interface KindledRotateResult {
  new_key_id: string;
  fingerprint_phrase: string;
}

export async function rotateKindledIdentity(persona: string): Promise<KindledRotateResult> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/kindled-link/identity/rotate`, {
      method: "POST",
      headers: authHeaders(creds),
      body: "{}",
    }),
  );
  if (!r.ok) throw new Error(`/kindled-link/identity/rotate ${r.status}`);
  return (await r.json()) as KindledRotateResult;
}

// ── Phase 4: connect-flow + self-test client fns ──────────────────────────

/** Response from GET /kindled-link/my-code. */
export interface KindledMyCode {
  code: string;
  fingerprint_phrase: string;
}

/**
 * Fetch this companion's shareable connect-code + fingerprint phrase.
 * GET /kindled-link/my-code. Throws on non-2xx.
 */
export async function fetchKindledMyCode(persona: string): Promise<KindledMyCode> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/kindled-link/my-code`, { headers: authHeaders(creds) }),
    REPLAYABLE,
  );
  if (!r.ok) throw new Error(`/kindled-link/my-code ${r.status}`);
  return (await r.json()) as KindledMyCode;
}

/** Response from POST /kindled-link/connect. */
export interface KindledConnectResult {
  peer_id: string;
  consent_state: string;
  relay_url: string;
  fingerprint_phrase: string;
}

/**
 * Connect to a peer using their shareable code.
 * POST /kindled-link/connect {code}.
 * On error surfaces the server's {detail} field so the panel can show
 * human-readable messages like "code expired".
 * Throws on non-2xx.
 */
export async function connectKindled(persona: string, code: string): Promise<KindledConnectResult> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/kindled-link/connect`, {
      method: "POST",
      headers: { ...authHeaders(creds), "Content-Type": "application/json" },
      body: JSON.stringify({ code }),
    }),
  );
  if (!r.ok) {
    let detail = `${r.status}`;
    try { detail = (await r.json()).detail ?? detail; } catch { /* keep status */ }
    throw new Error(detail);
  }
  return (await r.json()) as KindledConnectResult;
}

/** One stage entry from POST /kindled-link/self-test. */
export interface KindledSelfTestStage {
  name: string;
  ok: boolean;
  detail: string;
}

/** Response from POST /kindled-link/self-test. */
export interface KindledSelfTestResult {
  ok: boolean;
  stages: KindledSelfTestStage[];
  relay_url: string;
}

/**
 * Run the end-to-end self-test for the Kindled link relay.
 * POST /kindled-link/self-test with empty body.
 * Returns per-stage results plus an overall ok flag.
 * Throws on non-2xx.
 */
export async function runKindledSelfTest(persona: string): Promise<KindledSelfTestResult> {
  const r = await bridgeFetch(persona, (creds) =>
    fetch(`${creds.url}/kindled-link/self-test`, {
      method: "POST",
      headers: { ...authHeaders(creds), "Content-Type": "application/json" },
      body: "{}",
    }),
  );
  if (!r.ok) throw new Error(`/kindled-link/self-test ${r.status}`);
  return (await r.json()) as KindledSelfTestResult;
}
