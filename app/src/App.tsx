import { useCallback, useEffect, useState, useRef, type ReactNode } from "react";
import { getCurrentWindow } from "@tauri-apps/api/window";
import {
  brainLoginStatus,
  listPersonas,
  nellbrainHomePath,
  readAppConfig,
  revealInFileManager,
  revertBrain,
  setAlwaysOnTop,
  writeAppConfig,
  type AppConfig,
  type PersonaSummary,
} from "./appConfig";

function dragWindow(e: React.MouseEvent) {
  if (e.button !== 0) return;
  void getCurrentWindow().startDragging();
}
import {
  approvePendingWrite,
  declinePendingWrite,
  fetchPersonaState,
  type BackgroundJob,
  type PendingWrite,
  type PersonaState,
} from "./bridge";
import { launchBrain } from "./brainRecovery";
import { NellAvatar } from "./components/NellAvatar";
import { ChatPanel } from "./components/ChatPanel";
import { PendingWriteCard } from "./components/PendingWriteCard";
import { BrainLoginPrompt } from "./components/panels/BrainLoginPrompt";
import { LeftPanel } from "./components/LeftPanel";
import { useSoulFlash } from "./useSoulFlash";
import { useRestartBridge } from "./hooks/useRestartBridge";
import { useBridgeWatchdog } from "./hooks/useBridgeWatchdog";
import { StopProgress } from "./components/panels/StopProgress";
import { Wizard } from "./wizard/Wizard";
import { PersonaPicker } from "./wizard/PersonaPicker";
import { errString } from "./lib/errString";
import { tunablesNoticeMessage } from "./lib/tunablesNotice";
import { rebuildNoticeMessage } from "./lib/rebuildNotice";
import { embeddingDownloadNoticeMessage } from "./lib/embeddingDownloadNotice";

const STATE_POLL_MS = 5000;

type AppPhase =
  | { kind: "loading" }
  | { kind: "wizard" }
  | { kind: "picker"; personas: PersonaSummary[] }
  | { kind: "starting-bridge"; persona: string; error: string | null; canUseReleaseBrain?: boolean }
  | { kind: "ready"; persona: string };

/**
 * Companion Emergence top-level routing.
 *
 *   loading           — initial config read
 *   wizard            — first launch (no persona) or re-init triggered
 *   starting-bridge   — calling ensure_bridge_running for the persona
 *   ready             — main UI: avatar + panels + chat
 */
export default function App() {
  const [phase, setPhase] = useState<AppPhase>({ kind: "loading" });
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [versionMismatch, setVersionMismatch] = useState(false);
  const [recoveryNotice, setRecoveryNotice] = useState<string | null>(null);

  async function startPersona(persona: string) {
    setPhase({ kind: "starting-bridge", persona, error: null });
    try {
      const r = await launchBrain(persona);
      if (r.kind === "error") {
        setPhase({ kind: "starting-bridge", persona, error: r.error, canUseReleaseBrain: r.canUseReleaseBrain });
        return;
      }
      setVersionMismatch(r.versionMismatch);
      setRecoveryNotice(r.notice);
      setPhase({ kind: "ready", persona });
    } catch (e) {
      setPhase({ kind: "starting-bridge", persona, error: errString(e) });
    }
  }

  /** #335: the active brain update won't start — clear it and start on the release brain. */
  async function startOnReleaseBrain(persona: string) {
    // the revert can take a while: show progress, and take the button away so a
    // second click can't race it into a false "update already running" error
    setPhase({ kind: "starting-bridge", persona, error: null });
    try {
      await revertBrain();
    } catch (e) {
      setPhase({
        kind: "starting-bridge",
        persona,
        error: `Couldn't switch to the release brain: ${errString(e)}`,
        canUseReleaseBrain: true,
      });
      return;
    }
    await startPersona(persona);
  }

  // Boot: read config, decide first-launch vs ready, ensure bridge, etc.
  useEffect(() => {
    (async () => {
      const cfg = await readAppConfig();
      setConfig(cfg);
      if (cfg.selected_persona) {
        await startPersona(cfg.selected_persona);
        return;
      }
      const onDisk = await listPersonas();
      if (onDisk.length === 0) {
        setPhase({ kind: "wizard" });
        return;
      }
      if (onDisk.length === 1) {
        await writeAppConfig({ ...cfg, selected_persona: onDisk[0].name });
        await startPersona(onDisk[0].name);
        return;
      }
      setPhase({ kind: "picker", personas: onDisk });
    })().catch((e) => {
      console.error("[App] boot failed:", e);
    });
  }, []);

  if (phase.kind === "loading") return <BootScreen subtitle="Loading…" />;

  if (phase.kind === "picker") {
    return (
      <PersonaPicker
        personas={phase.personas}
        onPick={async (name) => {
          await writeAppConfig({ ...config!, selected_persona: name });
          setPhase({ kind: "loading" });
          await startPersona(name);
        }}
        onNew={() => setPhase({ kind: "wizard" })}
      />
    );
  }

  if (phase.kind === "wizard") {
    return (
      <Wizard
        onDone={async (persona) => {
          // Wizard already wrote app_config — but re-read to pick up
          // any defaults the install step may have set.
          const cfg = await readAppConfig();
          setConfig(cfg);
          await startPersona(persona);
        }}
      />
    );
  }

  if (phase.kind === "starting-bridge") {
    if (phase.error) {
      return (
        <BridgeErrorScreen
          persona={phase.persona}
          error={phase.error}
          onRetry={() => void startPersona(phase.persona)}
          onOpenAnyway={() => setPhase({ kind: "ready", persona: phase.persona })}
          onRunSetup={() => setPhase({ kind: "wizard" })}
          onUseReleaseBrain={
            phase.canUseReleaseBrain ? () => void startOnReleaseBrain(phase.persona) : undefined
          }
        />
      );
    }
    return (
      <BootScreen subtitle={`Starting brain for ${phase.persona}…`}>
        {/* #456 (C17 h): a bridge still stopping at launch is waited for, with the same display and offer */}
        <StopProgress persona={phase.persona} currentMode="bridge_down" />
      </BootScreen>
    );
  }

  return (
    <>
      <div className="titlebar-drag" onMouseDown={dragWindow} />
      {versionMismatch && (
        <div
          role="status"
          style={{
            position: "absolute",
            bottom: 8,
            left: "50%",
            transform: "translateX(-50%)",
            fontSize: 10,
            color: "var(--mauve)",
            background: "rgba(30,24,26,0.82)",
            padding: "3px 10px",
            borderRadius: 6,
            pointerEvents: "none",
            zIndex: 100,
            whiteSpace: "nowrap",
          }}
        >
          Companion's brain is running a different version — restart the app or reboot if things misbehave.
        </div>
      )}
      {recoveryNotice && (
        <div
          role="status"
          style={{
            position: "absolute",
            bottom: versionMismatch ? 30 : 8,
            left: "50%",
            transform: "translateX(-50%)",
            fontSize: 10,
            color: "var(--mauve)",
            background: "rgba(30,24,26,0.82)",
            padding: "3px 10px",
            borderRadius: 6,
            zIndex: 100,
            whiteSpace: "nowrap",
          }}
        >
          {recoveryNotice}
          <button
            type="button"
            aria-label="Dismiss notice"
            onClick={() => setRecoveryNotice(null)}
            style={{ marginLeft: 8, background: "none", border: "none", color: "inherit", cursor: "pointer", fontSize: 10 }}
          >
            ×
          </button>
        </div>
      )}
      <Ready config={config!} setConfig={setConfig} persona={phase.persona} />
    </>
  );
}

function BridgeErrorScreen({
  persona,
  error,
  onRetry,
  onOpenAnyway,
  onRunSetup,
  onUseReleaseBrain,
}: {
  persona: string;
  error: string;
  onRetry: () => void;
  onOpenAnyway: () => void;
  onRunSetup: () => void;
  onUseReleaseBrain?: () => void;
}) {
  const diagnostics = `persona=${persona}\nbridge_start_error=${error}`;
  const [logPath, setLogPath] = useState<string | null>(null);

  useEffect(() => {
    nellbrainHomePath().then((home) => {
      if (home) setLogPath(`${home}/launch-failures.log`);
    });
  }, []);

  async function copyDiagnostics() {
    try {
      await navigator.clipboard.writeText(diagnostics);
    } catch {
      // Clipboard is best-effort only; the visible diagnostics remain on screen.
    }
  }

  return (
    <>
      <div className="titlebar-drag" onMouseDown={dragWindow} />
      <div
        style={{
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          gap: 14,
          width: "100vw",
          height: "100vh",
          padding: 28,
          textAlign: "center",
        }}
      >
        <div style={{ fontFamily: "var(--font-disp)", color: "var(--linen)", fontSize: 18 }}>
          Brain startup needs attention
        </div>
        <div style={{ maxWidth: 420, color: "var(--mauve)", fontSize: 12, lineHeight: 1.6 }}>
          Companion Emergence could not start the bridge for <strong>{persona}</strong>.
          You can retry, open the app in degraded mode, or re-run setup.
          {onUseReleaseBrain && " A brain update is active; the release brain is the one that shipped with the app."}
        </div>
        <pre
          style={{
            maxWidth: 460,
            maxHeight: 120,
            overflow: "auto",
            whiteSpace: "pre-wrap",
            textAlign: "left",
            padding: 10,
            borderRadius: 8,
            background: "rgba(234,222,218,0.08)",
            border: "1px solid rgba(234,222,218,0.18)",
            color: "var(--linen)",
            fontSize: 11,
          }}
        >
          {diagnostics}
        </pre>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", justifyContent: "center" }}>
          {onUseReleaseBrain && <BootButton onClick={onUseReleaseBrain}>Use the release brain</BootButton>}
          <BootButton onClick={onRetry}>Retry</BootButton>
          <BootButton onClick={onOpenAnyway}>Open degraded</BootButton>
          <BootButton onClick={onRunSetup}>Re-run setup</BootButton>
          <BootButton onClick={() => void copyDiagnostics()}>Copy diagnostics</BootButton>
        </div>
        {logPath && (
          <div style={{ marginTop: 16, fontSize: 11, color: "var(--mauve)", textAlign: "left", maxWidth: 460 }}>
            <div style={{ marginBottom: 6 }}>
              More detail: <code style={{ fontSize: 10.5, wordBreak: "break-all" }}>{logPath}</code>
            </div>
            <BootButton onClick={() => void revealInFileManager(logPath)}>
              Open log folder
            </BootButton>
          </div>
        )}
      </div>
    </>
  );
}

function BootButton(props: React.ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      {...props}
      style={{
        padding: "7px 10px",
        borderRadius: 7,
        border: "1px solid rgba(234,222,218,0.25)",
        background: "rgba(234,222,218,0.12)",
        color: "var(--linen)",
        fontSize: 11,
        cursor: "pointer",
      }}
    />
  );
}

function BootScreen({ subtitle, children }: { subtitle: string; children?: ReactNode }) {
  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
        gap: 16,
        width: "100vw",
        height: "100vh",
      }}
    >
      <div
        style={{
          width: 28,
          height: 28,
          borderRadius: "50%",
          border: "2px solid rgba(234,222,218,0.2)",
          borderTopColor: "var(--linen)",
          animation: "spin 0.9s linear infinite",
        }}
      />
      <div
        style={{
          fontSize: 11,
          color: "var(--mauve)",
          fontFamily: "var(--font-disp)",
          letterSpacing: "0.06em",
          fontStyle: "italic",
        }}
      >
        {subtitle}
      </div>
      {children}
    </div>
  );
}

interface ReadyProps {
  config: AppConfig;
  setConfig: (c: AppConfig) => void;
  persona: string;
}

function Ready({ config, setConfig, persona }: ReadyProps) {
  const [state, setState] = useState<PersonaState | null>(null);
  const [stateError, setStateError] = useState<string | null>(null);
  const [isSpeaking, setIsSpeaking] = useState(false);
  // Ids of pending writes the user has just acted on — optimistically hidden
  // until the next /persona/state poll drops them server-side. Also disables
  // that card's buttons so a double-click can't double-approve.
  const [resolvingWrites, setResolvingWrites] = useState<Set<string>>(new Set());
  const soulFlashing = useSoulFlash(state);

  // Brain clean-login banner — an offer, never a gate. LOAD-BEARING
  // INVARIANT: chat renders unconditionally regardless of these values.
  // null = unknown/still-checking (no banner); session-only dismissal
  // means the offer is re-shown next app open while still unauthorized.
  const [brainAuthorized, setBrainAuthorized] = useState<boolean | null>(null);
  const [brainPromptDismissed, setBrainPromptDismissed] = useState(false);
  const restartBridge = useRestartBridge(persona, state?.mode ?? "live");
  // #456 (Q4): a bridge that crashed is started again with a growing wait (30 s, 1 min, 5 min, then 10 min).
  useBridgeWatchdog(persona, stateError ? "bridge_down" : state?.mode);

  // #246: the bridge reports an expired CLI login via /persona/state. The offer
  // is DERIVED from that flag OR the Rust probe — never written into
  // brainAuthorized, so a probe that resolves "authorized" after the first poll
  // cannot hide it (cold-open race). The only write here is re-arming a
  // dismissed offer when the flag transitions false→true.
  const providerAuthExpired = state?.provider_auth_expired === true;
  const prevAuthExpiredRef = useRef(false);
  useEffect(() => {
    if (providerAuthExpired && !prevAuthExpiredRef.current) {
      setBrainPromptDismissed(false);
    }
    prevAuthExpiredRef.current = providerAuthExpired;
  }, [providerAuthExpired]);
  const showLoginPrompt =
    (brainAuthorized === false || providerAuthExpired) && !brainPromptDismissed;

  // #172: the login step is claude-code specific. Probe only once the
  // persona's state reports provider === "claude-cli", or when the state
  // poll has failed (bridge unreachable — keep the offer reachable rather
  // than hide it behind a state we can't read). While state is still
  // loading: hold (null → no banner). Any other provider: never probed.
  const stateProvider = state?.connection?.provider ?? null;
  const loginProbe: "probe" | "skip" | "hold" =
    stateProvider === "claude-cli" || stateError !== null
      ? "probe"
      : stateProvider === null
        ? "hold"
        : "skip";

  useEffect(() => {
    let cancelled = false;
    if (loginProbe === "hold") {
      return () => {
        cancelled = true;
      };
    }
    if (loginProbe === "skip") {
      setBrainAuthorized(true);
      return () => {
        cancelled = true;
      };
    }
    brainLoginStatus()
      .then((res) => {
        if (!cancelled) setBrainAuthorized(res.authorized);
      })
      .catch(() => {
        // Swallow — absence of a status is treated as "no banner", never
        // a crash and never a block on chat.
        if (!cancelled) setBrainAuthorized(true);
      });
    return () => {
      cancelled = true;
    };
  }, [persona, loginProbe]);

  const refetchState = useCallback(async () => {
    try {
      const s = await fetchPersonaState(persona);
      setState(s);
      setStateError(null);
    } catch (e) {
      setStateError(errString(e));
    }
  }, [persona]);

  useEffect(() => {
    let cancelled = false;
    async function tick() {
      try {
        const s = await fetchPersonaState(persona);
        if (!cancelled) {
          setState(s);
          setStateError(null);
        }
      } catch (e) {
        if (!cancelled) setStateError(errString(e));
      }
    }
    tick();
    const id = setInterval(tick, STATE_POLL_MS);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [persona]);

  // Approve/decline a proposed file write. Mirror the reach-out card resolve:
  // mark busy, call the endpoint, optimistic-remove + refetch. On failure,
  // un-busy so the user can retry (the card reappears on the next poll if the
  // write is still pending server-side).
  async function resolveWrite(
    id: string,
    action: (persona: string, id: string) => Promise<unknown>,
  ) {
    setResolvingWrites((prev) => new Set(prev).add(id));
    try {
      await action(persona, id);
      await refetchState();
    } catch {
      setResolvingWrites((prev) => {
        const next = new Set(prev);
        next.delete(id);
        return next;
      });
    }
  }

  const pendingWrites: PendingWrite[] = (state?.pending_writes ?? []).filter(
    (w) => !resolvingWrites.has(w.id),
  );

  useEffect(() => {
    document.documentElement.dataset.reducedMotion = config.reduced_motion ? "true" : "false";
  }, [config.reduced_motion]);

  // Apply always-on-top to the actual Tauri window — both on mount
  // (for the saved value) and whenever the user toggles it.
  useEffect(() => {
    void setAlwaysOnTop(config.always_on_top);
  }, [config.always_on_top]);

  function updateConfig(patch: Partial<AppConfig>) {
    const next = { ...config, ...patch };
    setConfig(next);
    void writeAppConfig(next);
  }

  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        gap: 28,
        width: "100%",
        height: "100%",
      }}
    >
      <GlobalStatusDot mode={state?.mode ?? "live"} stateError={stateError} />
      {/* #456 (review S9): the stop display and the hard-exit offer of any restart, wherever the user is */}
      <StopProgress persona={persona} currentMode={state?.mode ?? "live"} floating />
      <LeftPanel
        state={state}
        persona={persona}
        stateError={stateError}
        alwaysOnTop={config.always_on_top}
        reducedMotion={config.reduced_motion}
        onAlwaysOnTopChange={(v) => updateConfig({ always_on_top: v })}
        onReducedMotionChange={(v) => updateConfig({ reduced_motion: v })}
      />
      {/* The flex row centers everyone vertically, but the chat panel
          is taller (380) than the avatar (280), so avatar's bottom
          floats ~50px above the chat input. translateY drops the
          avatar so her silhouette ends at the same line as the
          textbox without disturbing layout flow for the panels. The
          identity block (name/status/heartbeat) sits under the avatar
          in its own column. */}
      <div style={{ display: "flex", flexDirection: "column", alignItems: "center" }}>
        <div style={{ transform: "translateY(50px)" }}>
          {/* Nothing coming in (the poll is failing) means no state: the avatar shows neutral, not the last
              good snapshot. */}
          <NellAvatar
            state={stateError ? null : state}
            persona={persona}
            isSpeaking={isSpeaking}
            soulFlashing={soulFlashing}
            reducedMotion={config.reduced_motion}
          />
        </div>
        <PresenceIdentity persona={persona} state={state} isSpeaking={isSpeaking} />
      </div>
      <div className="chat-column">
        <div className="chat-column__above">
        {pendingWrites.length > 0 && (
          <div
            className="pending-write-list"
            data-testid="pending-write-list"
            role="list"
            aria-label="Proposed file writes"
          >
            {pendingWrites.map((w) => (
              <PendingWriteCard
                key={w.id}
                write={w}
                busy={resolvingWrites.has(w.id)}
                onApprove={(id) => void resolveWrite(id, approvePendingWrite)}
                onDecline={(id) => void resolveWrite(id, declinePendingWrite)}
              />
            ))}
          </div>
        )}
        {showLoginPrompt && (
          <div
            data-testid="brain-login-banner"
            style={{
              border: "1px solid var(--panel-border, rgba(234,222,218,0.18))",
              borderRadius: 8,
              padding: 10,
              background: "var(--panel-bg)",
            }}
          >
            <BrainLoginPrompt
              onAuthorized={() => {
                setBrainAuthorized(true);
                restartBridge.restart();
              }}
              onDismiss={() => setBrainPromptDismissed(true)}
            />
          </div>
        )}
        {state?.tunables_notice && (
          <NoticeBox testId="tunables-notice">{tunablesNoticeMessage(state.tunables_notice)}</NoticeBox>
        )}
        {/* Shown while the persona state carries the notice and refreshed by the poll above. No way to close it: it goes when
            a later attempt clears the brain's record. */}
        {state?.rebuild_notice && (
          <NoticeBox testId="rebuild-notice">{rebuildNoticeMessage(state.rebuild_notice, capitalize(persona))}</NoticeBox>
        )}
        {/* The memory search model downloading (or its download failed), read from the brain's state on each poll: it goes by itself. */}
        {state?.embedding_download_notice && (
          <NoticeBox testId="embedding-download-notice">
            {embeddingDownloadNoticeMessage(state.embedding_download_notice)}
          </NoticeBox>
        )}
        </div>
        <ChatPanel
          persona={persona}
          onSpeakingChange={setIsSpeaking}
          recovering={state?.recovering ?? false}
          feltTimeRecovered={state?.felt_time_recovered ?? false}
          uploadMaxBytes={state?.upload_max_bytes}
          waitingVoiceEdits={state?.voice_edits_waiting}
          waitingMessages={state?.messages_waiting}
          mode={stateError ? "bridge_down" : (state?.mode ?? "live")}
        />
      </div>
    </div>
  );
}

/** One small status box above the chat, for a notice the brain keeps for the window (the tunables notice, the rebuild notice, the memory-model download notice).
 *  It has no state and no button: a notice shown here cannot be closed, it goes when the brain stops sending it. */
function NoticeBox({ testId, children }: { testId: string; children: ReactNode }) {
  return (
    <div
      role="status"
      data-testid={testId}
      style={{
        border: "1px solid var(--panel-border, rgba(234,222,218,0.18))",
        borderRadius: 8,
        padding: 10,
        background: "var(--panel-bg)",
        fontSize: 11,
        lineHeight: 1.5,
        color: "var(--text-mute)",
        wordBreak: "break-word",
      }}
    >
      {children}
    </div>
  );
}

/**
 * PresenceIdentity — the identity block under the avatar: a live dot,
 * the persona name, a humanized status line derived from her top-2
 * emotions (swaps to "thinking…" while a reply is in flight), and a
 * heartbeat chip. Purely presentational — reads only from PersonaState
 * already polled by Ready.
 */
function PresenceIdentity({
  persona,
  state,
  isSpeaking,
}: {
  persona: string;
  state: PersonaState | null;
  isSpeaking: boolean;
}) {
  const statusLine = isSpeaking ? "thinking…" : humanizeEmotionStatus(state?.emotions ?? null);
  const backgroundJobsLines = formatBackgroundJobsLines(state?.background_jobs ?? null);
  return (
    <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 18, marginTop: 18 }}>
      <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 6 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span
            aria-hidden="true"
            style={{
              width: 8,
              height: 8,
              borderRadius: "50%",
              background: "#5fbe8b",
              boxShadow: "0 0 8px rgba(95,190,139,0.7)",
              flexShrink: 0,
            }}
          />
          <span style={{ fontSize: 19, fontWeight: 700, letterSpacing: "-0.01em", color: "var(--text)" }}>
            {capitalize(persona)}
          </span>
        </div>
        {statusLine && (
          <div style={{ fontSize: 12, color: "var(--text-mute)" }}>{statusLine}</div>
        )}
        {backgroundJobsLines && (
          <div style={{ fontSize: 12, color: BACKGROUND_JOBS_LINE_COLOR, textAlign: "center" }}>
            {backgroundJobsLines.map((line, i) => (
              <div key={i}>{line}</div>
            ))}
          </div>
        )}
      </div>
      <div
        style={{
          fontSize: 11,
          fontWeight: 500,
          padding: "5px 13px",
          borderRadius: 999,
          color: "var(--text-mid)",
          background: "var(--panel)",
          border: "1px solid var(--hairline)",
        }}
      >
        ♥ {nextHeartbeatLabel(state?.connection?.last_heartbeat_at)}
      </div>
    </div>
  );
}

/** Persisted supervisor cadence — see brain/bridge/supervisor.py
 *  heartbeat_interval_s default. Not exposed on PersonaState today, so
 *  this mirrors the known server-side constant to derive a "next
 *  heartbeat in Xm" display from the same last_heartbeat_at field
 *  ConnectionPanel's heartbeat row already reads (that row shows time
 *  SINCE the last heartbeat; this derives time UNTIL the next one from
 *  the same timestamp + the fixed interval). */
const HEARTBEAT_INTERVAL_MINUTES = 15;

function nextHeartbeatLabel(iso: string | null | undefined): string {
  if (!iso) return "next heartbeat soon";
  try {
    const ts = new Date(iso).getTime();
    const elapsedMin = (Date.now() - ts) / 60_000;
    const remaining = Math.max(0, Math.ceil(HEARTBEAT_INTERVAL_MINUTES - elapsedMin));
    if (remaining <= 0) return "next heartbeat any moment";
    return `next heartbeat in ${remaining}m`;
  } catch {
    return "next heartbeat soon";
  }
}

/** Humanizes the top-2 emotion channels into a short status phrase, e.g.
 *  "creative hunger climbing · rest need underneath". Snake_case channel
 *  names become space-separated lowercase phrases; exact adjective framing
 *  is a visual/creative choice, kept short. */
function humanizeEmotionStatus(emotions: Record<string, number> | null): string | null {
  if (!emotions) return null;
  const top = Object.entries(emotions)
    .sort(([, a], [, b]) => b - a)
    .slice(0, 2)
    .map(([name]) => name.replace(/_/g, " ").toLowerCase());
  if (top.length === 0) return null;
  if (top.length === 1) return `${top[0]} climbing`;
  return `${top[0]} climbing · ${top[1]} underneath`;
}

/** ram-spike-fix INC-11 (spec §6, S15/S23/S38) — owner-set wording (Roy,
 *  INC-11 follow-up). One named constant so it stays a one-place edit if
 *  the copy changes again. Appears once, as the first line; the running
 *  jobs are listed below it, one per line (see `formatBackgroundJobsLines`). */
const BACKGROUND_JOBS_LABEL = "Current background tasks:";

/** Whether "<job>(<descriptor>)" has a space before the parenthesis. Owner
 *  confirmed: yes, a space (ram-spike-fix INC-11 follow-up, e.g. "pass2
 *  (follow-up memory pass)"). Isolated here so it stays a one-character
 *  change if that ever flips back. */
const JOB_LABEL_PAREN_SPACE = " ";

/** Per-job descriptor shown in parentheses after the bridge's internal job
 *  name (ram-spike-fix INC-11 follow-up, owner-set). Keys are the bridge's
 *  job/heartbeat names (brain/bridge/central_cadence.py GATED_JOB_ORDER,
 *  plus "heartbeat"); an unrecognized name (e.g. a newer bridge) falls back
 *  to itself as its own descriptor so the line still renders something
 *  sensible instead of "name(undefined)". */
const JOB_DESCRIPTORS: Record<string, string> = {
  pass2: "follow-up memory pass",
  session_snapshot_prune: "conversation snapshot",
  embedding_backfill: "memory indexing",
  rerank_width_remeasure: "re-scoring cost check",
  cosine_floor_bootstrap: "similarity pass mark setup",
  rerank_floor_bootstrap: "re-scoring pass mark setup",
  extraction_backfill: "conversation memory backfill",
  maintenance: "maintenance",
  interest_sweep: "interest review",
  self_model_articulation: "self-description update",
  compaction: "conversation compaction",
  clustering: "memory grouping",
  deploy_recalibration: "recall recalibration",
  daily_calibration: "recall calibration",
  weekly_selftune: "weekly judge tune-up",
  finalize: "closing old sessions",
  initiate_review: "reach-out review",
  heartbeat: "heartbeat",
};

/** ram-spike-fix INC-11 follow-up: "avoid a strong flicker if a bunch are
 *  happening quickly" — pick the app's existing text colour closest to the
 *  current background, so the line reads as a near-blend rather than a
 *  bright flash whenever it appears/changes/disappears. This app is
 *  dark-only (styles.css: "Dark-only, ember accent... See DESIGN-SPEC" — no
 *  prefers-color-scheme / data-theme switch exists), so the closest colour
 *  is a STATIC choice, not a runtime one.
 *
 *  Resolved by CIE76 Lab distance (deltaE) from `--bg-scene` (#191214, the
 *  app's opaque base behind this unpaneled row) to every text colour
 *  actually used as `color:` somewhere in this app today: --text (ΔE
 *  87.7), --text-mid (ΔE 65.8), --linen/#fff (ΔE 93.8), --crimson (ΔE
 *  70.9), --lacquer/--accent (ΔE 64.0), --rose (ΔE 63.3), --accent-text
 *  (ΔE 69.0), #7fc9a0 (ΔE 78.9) — and the winner, --text-mute (==
 *  --mauve), at ΔE 43.3, well below every other candidate. --text-mute is
 *  also what `statusLine` right above this already uses, so this keeps
 *  the two lines visually consistent as a side effect, not by design.
 *
 *  KNOWN TRADE-OFF, stage-6 cold red-team MAJOR, not silently resolved:
 *  --text-mute composited over --bg-scene measures ~4.04:1 WCAG contrast,
 *  below the 4.5:1 AA floor this codebase already enforces for the SAME
 *  token in a similar spot (styles.css's .chat-input::placeholder comment:
 *  --text-mute measured ~3.8:1 there, so it falls back to --text-mid
 *  instead). "Closest to the background" and "AA-legible" pull in opposite
 *  directions by construction — the flicker-suppression goal this constant
 *  exists for IS blending toward the background. This line already reused
 *  --text-mute at the same size on the same background before this
 *  follow-up (the pre-existing statusLine div right above it), so this is
 *  extending an already-shipped pattern, not a new regression.
 *
 *  OWNER ACCEPTED this trade-off, 2026-09-27: "I've no trouble reading the
 *  status line as it is, and this isn't meant to be a highly visible
 *  thing, more an indicator if you're looking for one and just a little
 *  thing that's there if you're not. So --text-mute." */
const BACKGROUND_JOBS_LINE_COLOR = "var(--text-mute)";

/** "<name><space?>(<descriptor>)" for one running job, e.g.
 *  "pass2 (follow-up memory pass)" (see JOB_LABEL_PAREN_SPACE). */
function formatJobLabel(name: string): string {
  const descriptor = JOB_DESCRIPTORS[name] ?? name;
  return `${name}${JOB_LABEL_PAREN_SPACE}(${descriptor})`;
}

/** Lines to render for the background-work block, or null when nothing is
 *  running (ram-spike-fix INC-11 follow-up). First line is the label;
 *  each running job gets its own line below it. The bridge already orders
 *  `jobs` longest-running first (`background_jobs.snapshot_with_elapsed`),
 *  so this renders them in that order without re-sorting. */
function formatBackgroundJobsLines(jobs: BackgroundJob[] | null): string[] | null {
  if (!jobs || jobs.length === 0) return null;
  return [BACKGROUND_JOBS_LABEL, ...jobs.map((j) => formatJobLabel(j.name))];
}

function capitalize(s: string): string {
  return s ? s[0].toUpperCase() + s.slice(1) : s;
}

/**
 * GlobalStatusDot — always-visible degraded-state indicator.
 *
 * Renders nothing in the healthy case so the UI stays clean. Surfaces
 * a small floating pill at the top-right of the app whenever:
 *
 *  - state polling has failed (`stateError`), or
 *  - bridge mode is anything but "live".
 *
 * Crimson dot for hard errors (state-poll failure, bridge offline /
 * down), amber for soft warnings (provider down). Tooltip describes
 * the issue for screen readers + hover. The full detail still lives
 * in the Connection panel's StatusBanner; this exists so the user
 * doesn't have to open a panel to know something's wrong.
 */
function GlobalStatusDot({
  mode,
  stateError,
}: {
  mode: PersonaState["mode"];
  stateError: string | null;
}) {
  let kind: "error" | "warn" | null = null;
  let title = "";
  if (stateError) {
    kind = "error";
    title = `State poll failed: ${stateError}`;
  } else if (mode === "bridge_down" || mode === "offline") {
    kind = "error";
    title = mode === "offline" ? "Brain offline." : "Bridge offline.";
  } else if (mode === "provider_down") {
    kind = "warn";
    title = "LLM provider unreachable — backup voice in use.";
  }
  if (kind === null) return null;

  const palette =
    kind === "error"
      ? { bg: "rgba(178, 42, 42, 0.95)", ring: "rgba(178, 42, 42, 0.35)" }
      : { bg: "rgba(216, 154, 88, 0.95)", ring: "rgba(216, 154, 88, 0.35)" };

  return (
    <div
      role="status"
      aria-live="polite"
      title={title}
      style={{
        position: "absolute",
        top: 8,
        right: 12,
        width: 12,
        height: 12,
        borderRadius: "50%",
        background: palette.bg,
        boxShadow: `0 0 0 4px ${palette.ring}`,
        zIndex: 50,
        animation: "pulse 1.6s ease-in-out infinite",
      }}
    />
  );
}
