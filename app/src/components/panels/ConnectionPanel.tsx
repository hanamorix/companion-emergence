import { useState, useEffect, useRef } from "react";
import type { ReactNode } from "react";
import { installNellCliSymlink, installSupervisorService, type InitResult } from "../../appConfig";
import { stopBridgeThen } from "../../hooks/useRestartBridge";
import type { PersonaState, ChatModel, PronounPreset, SupervisorInfo } from "../../bridge";
import { getClientPlatform, platformLabel, detectInstallShape, supportsNellCliShortcut } from "../../platform";
import type { InstallShape } from "../../platform";
import { Divider, PanelShell, SectionLabel, Toggle } from "../ui";
import { RestartBridgeButton } from "./RestartBridgeButton";
import { ModelPicker } from "./ModelPicker";
import {
  MODEL_UNCHECKED_MESSAGE,
  modelDefaultRejectedMessage,
  modelFallbackMessage,
  modelRejectedNowMessage,
  modelUnsupportedMessage,
} from "../../lib/friendlyChatError";
import { isChatModelAlias } from "../../lib/modelId";
import { PronounPicker } from "./PronounPicker";
import { NotesToggle } from "./NotesToggle";
import { KindledLinkToggle } from "./KindledLinkToggle";
import { CleanConnectionSection } from "./CleanConnectionSection";
import { RecoverLauncher } from "./RecoverLauncher";
import { check } from "@tauri-apps/plugin-updater";
import { getVersion } from "@tauri-apps/api/app";
import { errString } from "../../lib/errString";
import type { Update } from "@tauri-apps/plugin-updater";
import { BrainUpdateRow } from "./BrainUpdateRow";
import { ExternalLink } from "../ExternalLink";

const RELEASES_URL = "https://github.com/hanamorix/companion-emergence/releases";

/** How long the pre-Apply poll guard holds when no poll ever reports a different chat model. */
const GUARD_RELEASE_MS = 15_000;

interface Props {
  state: PersonaState | null;
  /** Active persona — needed by the supervisor install button. */
  persona: string;
  /** Last `/state` poll error, if any — surfaced to the user in the
   * Status section so silent failures don't go unnoticed. */
  stateError?: string | null;
  alwaysOnTop?: boolean;
  reducedMotion?: boolean;
  onAlwaysOnTopChange?: (next: boolean) => void;
  onReducedMotionChange?: (next: boolean) => void;
}

type InstallState =
  | { kind: "idle" }
  | { kind: "running" }
  | { kind: "ok"; detail: string }
  | { kind: "error"; detail: string };

type UpdateStatus =
  | { kind: "idle" }
  | { kind: "checking" }
  | { kind: "up-to-date" }
  | { kind: "available"; update: Update }
  | { kind: "downloading" }
  | { kind: "ready" }
  | { kind: "error"; what: "check for updates" | "install the update"; detail: string };

/**
 * Connection — bridge mode, provider, model, last-heartbeat, status
 * warnings, supervisor install, update check, and window settings.
 */
export function ConnectionPanel({
  state,
  persona,
  stateError = null,
  alwaysOnTop = false,
  reducedMotion = false,
  onAlwaysOnTopChange,
  onReducedMotionChange,
}: Props) {
  const conn = state?.connection;
  const mode = state?.mode ?? "live";
  const platform = getClientPlatform();
  const supervisorSupported = platform === "macos" || platform === "linux" || platform === "windows";
  const cliShortcutSupported = supportsNellCliShortcut(platform);
  const currentPlatformLabel = platformLabel(platform);
  const [install, setInstall] = useState<InstallState>({ kind: "idle" });
  const [cliInstall, setCliInstall] = useState<InstallState>({ kind: "idle" });
  const [upd, setUpd] = useState<UpdateStatus>({ kind: "idle" });
  const [shape, setShape] = useState<InstallShape | null>(null);
  // #924: a service install from an AppImage is always refused (#411), so no button is offered there.
  const inAppImage = platform === "linux" && shape === "appimage";
  const [brainCheck, setBrainCheck] = useState(0);
  const [appVersion, setAppVersion] = useState<string | null>(null);
  useEffect(() => {
    void getVersion().then(setAppVersion).catch(() => {});
  }, []);
  const [showModelPicker, setShowModelPicker] = useState(false);
  // Local model override — updated optimistically after a successful apply
  // so the panel reflects the change without waiting for the next /state poll.
  const [localModel, setLocalModel] = useState<ChatModel | null>(null);
  const displayModel = localModel ?? (conn?.model as ChatModel | null | undefined) ?? null;
  // Set when the last Apply saved a custom model the bridge could not confirm: shown at once, then the
  // bridge's `model_unconfirmed` list takes over (it empties when a clean reply arrives for the model).
  const [pendingNotice, setPendingNotice] = useState(false);
  // Guard against a poll that left BEFORE the last Apply and lands after it: it still reports the old chat
  // model and must not bring back the old lines. It is released by the first poll that reports any other
  // model (the new one, or one changed elsewhere meanwhile), or after GUARD_RELEASE_MS, whichever is first;
  // when the Apply re-saved the same model, only the timer applies.
  const guardRef = useRef<{ before: string | null; applied: string } | null>(null);
  const guardTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const releaseGuard = () => {
    if (guardTimerRef.current !== null) clearTimeout(guardTimerRef.current);
    guardTimerRef.current = null;
    guardRef.current = null;
    setPendingNotice(false);
    // The pick stands in for the polled model only while a poll may predate it; after that the bridge is right.
    setLocalModel(null);
  };
  useEffect(() => {
    const g = guardRef.current;
    const polled = state?.connection?.model ?? null;
    // A re-Apply of the same model cannot tell a stale poll from a fresh one: only the timer ends its guard.
    if (g === null || polled !== g.before) releaseGuard();
  }, [state]);
  useEffect(
    () => () => {
      if (guardTimerRef.current !== null) clearTimeout(guardTimerRef.current);
    },
    [],
  );
  const fallbacks = state?.model_fallbacks ?? [];
  const modelNotice =
    pendingNotice || (displayModel !== null && (state?.model_unconfirmed ?? []).includes(displayModel))
      ? MODEL_UNCHECKED_MESSAGE
      : null;
  // Models the Claude CLI rejected while in use (the bridge drops a record when the model changes or a
  // clean reply arrives). A record for the model the user has since replaced is stale until the next poll.
  // `model_fallbacks` says which jobs run their shipped default now because of it; a record with no fallback
  // names the shipped default itself, which keeps failing until Claude Code is updated. `failing_jobs` says which
  // jobs that leaves with nothing to run (#539); an older bridge sends no such field.
  // A job whose default was rejected too did not get anywhere by falling back, so nothing says that it did.
  const stuck = new Set((state?.model_rejections ?? []).flatMap((rec) => rec.failing_jobs ?? []));
  const rejectionLines = (state?.model_rejections ?? []).flatMap((rec) => {
    // Jobs that cannot run are said first, whatever else is true of the record.
    if (rec.failing_jobs?.length) return [modelDefaultRejectedMessage(rec.model, rec.failing_jobs)];
    const jobs = fallbacks.filter((f) => f.configured === rec.model);
    const moved = jobs.filter((f) => !stuck.has(f.job));
    if (jobs.length > 0 && moved.length === 0) return [];
    const chosen = rec.model === displayModel || moved.some((f) => f.job === "interactive-chat");
    if (rec.model !== displayModel && rec.model === conn?.model && localModel !== null) return [];
    return [modelRejectedNowMessage(rec.model, chosen, moved.length > 0)];
  });
  // #446: a hand-edited unsupported `model` value (Sonnet runs instead). Hidden at once after the user applies a
  // model here; the bridge's next poll then reports null.
  const unsupportedModel = localModel === null ? (state?.model_unsupported ?? null) : null;
  const unsupportedLine = unsupportedModel ? modelUnsupportedMessage(unsupportedModel) : null;
  const fallbackLines = fallbacks.filter((f) => !stuck.has(f.job)).map(modelFallbackMessage);
  // The picker is for a Claude persona only (another provider runs its own model), and only once the model is known.
  const claudePersona = conn?.provider === "claude-cli";
  const pickerChoice =
    localModel !== null ? (isChatModelAlias(localModel) ? localModel : null) : (conn?.model_choice ?? null);
  const [showPronounPicker, setShowPronounPicker] = useState(false);
  // Local pronoun override — updated optimistically after a successful apply.
  const [localPronouns, setLocalPronouns] = useState<PronounPreset | null>(null);
  const displayPronouns = localPronouns ?? (conn?.user_pronouns as PronounPreset | null | undefined) ?? null;
  useEffect(() => {
    let cancelled = false;
    void detectInstallShape()
      .then((s) => {
        if (!cancelled) setShape(s);
      })
      .catch(() => {
        /* detectInstallShape can't reject today (internal try/catch); defensive */
      });
    return () => {
      cancelled = true;
    };
  }, []);

  async function checkForUpdates() {
    setBrainCheck((n) => n + 1);
    setUpd({ kind: "checking" });
    try {
      const update = await check();
      if (update) {
        setUpd({ kind: "available", update });
      } else {
        setUpd({ kind: "up-to-date" });
      }
    } catch (e) {
      setUpd({ kind: "error", what: "check for updates", detail: errString(e) || "unknown error" });
    }
  }

  async function onDownloadUpdate(update: Update) {
    setUpd({ kind: "downloading" });
    try {
      if (platform === "windows") {
        // #967: the brain runs from the folder the installer replaces, and Windows locks running files: setup.exe
        // would stop at an error box. A successful install closes the app, so only a failed one comes back here.
        await update.download(() => {});
        const outcome = await stopBridgeThen(persona, () => update.install(), { start: true });
        if (!outcome.stopped) throw new Error(`The brain could not be stopped for the update. ${outcome.error ?? ""}`.trim());
        if (outcome.error) throw new Error(outcome.error);
      } else {
        await update.downloadAndInstall(() => {});
      }
      setUpd({ kind: "ready" });
    } catch (e) {
      setUpd({ kind: "error", what: "install the update", detail: errString(e) || "download failed" });
    }
  }

  async function onInstallSupervisor() {
    setInstall({ kind: "running" });
    // #456 (C58 d, review M4): the install refuses a running bridge, so the bridge is stopped through the restart's
    // stop flow first (the same display and hard-exit offer), installed while stopped, then started again (through
    // the new service).
    const box: { result: InitResult | null } = { result: null };
    try {
      const outcome = await stopBridgeThen(
        persona,
        async () => {
          const result = await installSupervisorService(persona);
          box.result = result;
          if (!result.success) throw new Error(result.stderr || `exit ${result.exit_code}`);
        },
        { start: true },
      );
      const result = box.result;
      if (!outcome.stopped) {
        setInstall({ kind: "error", detail: `The brain could not be stopped for the install. ${outcome.error ?? ""}`.trim() });
      } else if (result?.success && outcome.error) {
        setInstall({ kind: "error", detail: `Installed, but the brain did not start again: ${outcome.error}` });
      } else if (result?.success) {
        setInstall({ kind: "ok", detail: result.stdout.split("\n")[0] || "service installed" });
      } else {
        setInstall({ kind: "error", detail: result?.stderr || outcome.error || `exit ${result?.exit_code}` });
      }
    } catch (e) {
      setInstall({ kind: "error", detail: errString(e) });
    }
  }

  async function onInstallCli() {
    setCliInstall({ kind: "running" });
    try {
      const result = await installNellCliSymlink();
      if (result.success) {
        setCliInstall({
          kind: "ok",
          // Show full stdout (link + PATH hint, ~2 lines).
          detail: result.stdout.trim() || "nell installed",
        });
      } else {
        setCliInstall({
          kind: "error",
          detail: result.stderr || `exit ${result.exit_code}`,
        });
      }
    } catch (e) {
      setCliInstall({ kind: "error", detail: errString(e) });
    }
  }

  return (
    <PanelShell>
      <SectionLabel>Connection</SectionLabel>
      <Row label="Bridge" value={modeLabel(mode)} accent={mode !== "live"} live={mode === "live"} />
      <Row label="Provider" value={conn?.provider ?? "—"} />
      <Row label="Model" value={conn?.model ?? "—"} />
      <Row label="Heartbeat" value={formatHeartbeat(conn?.last_heartbeat_at)} />
      <Row label="Privacy" value="Local-only" accent />

      <StatusBanner
        mode={mode}
        stateError={stateError}
        persona={persona}
        canInstallService={supervisorSupported && !inAppImage}
        inAppImage={inAppImage}
        supervisor={state?.supervisor ?? null}
      />

      <Divider />
      <RecoverLauncher persona={persona} />

      <Divider />
      <SectionLabel>Supervisor</SectionLabel>
      <div
        style={{
          fontSize: 10.5,
          color: "var(--text-mute)",
          lineHeight: 1.55,
          marginBottom: 8,
          letterSpacing: "0.01em",
        }}
      >
        {platform === "macos" && "Install the brain as a launchd LaunchAgent so it stays alive when you close the app. Idempotent — safe to click again."}
        {platform === "linux" && !inAppImage && "Install the brain as a systemd --user service so it stays alive when you close the app. Idempotent — safe to click again."}
        {platform === "windows" && "Install the brain as a per-user Task Scheduler task so it stays alive when you close the app. Idempotent — safe to click again."}
        {!supervisorSupported && `Persistent supervisor installation is not supported on this platform. On ${currentPlatformLabel}, Companion will use the app-managed supervisor lifecycle instead.`}
        {inAppImage && (
          <>
            In the AppImage the app starts the brain itself when you open it, so there is no service to install. On
            Debian or Ubuntu, the .deb has the background service. If an earlier AppImage version installed a service,
            it can keep the brain from starting. To remove it, run in a terminal:
            <pre style={{ margin: "6px 0 0", whiteSpace: "pre-wrap", wordBreak: "break-all", userSelect: "text" }}>
              {`systemctl --user disable --now companion-emergence-${persona}.service\n` +
                `rm ~/.config/systemd/user/companion-emergence-${persona}.service\n` +
                "systemctl --user daemon-reload"}
            </pre>
          </>
        )}
      </div>
      {inAppImage ? null : supervisorSupported ? (
        <InstallActionButton
          state={install}
          onClick={onInstallSupervisor}
          idleLabel={
            platform === "linux"
              ? "install systemd supervisor"
              : platform === "windows"
                ? "install Task Scheduler supervisor"
                : "install launchd supervisor"
          }
          runningLabel="installing…"
          successLabel="✓ supervisor installed"
          errorLabel="retry install"
        />
      ) : (
        <UnsupportedActionNote>
          Nothing is broken — this install action is just not available on {currentPlatformLabel} yet.
        </UnsupportedActionNote>
      )}

      <Divider />
      <SectionLabel>Terminal</SectionLabel>
      <div
        style={{
          fontSize: 10.5,
          color: "var(--text-mute)",
          lineHeight: 1.55,
          marginBottom: 8,
          letterSpacing: "0.01em",
        }}
      >
        {platform === "macos" && <>Add a <code>nell</code> shortcut to ~/.local/bin so you can run commands from Terminal. Idempotent — safe to click again.</>}
        {platform === "linux" && <>Add a <code>nell</code> shortcut to ~/.local/bin so you can run commands from a terminal. Idempotent, safe to click again.</>}
        {platform === "windows" && <>Add a <code>nell</code> shortcut and put its folder on your user PATH so you can run commands from Command Prompt or PowerShell. Idempotent, safe to click again. Open a new terminal window afterwards.</>}
        {!cliShortcutSupported && `The bundled Terminal shortcut installer is not supported on this platform. On ${currentPlatformLabel}, use the packaged app UI; platform-specific CLI wiring can be added later without affecting chat.`}
      </div>
      {cliShortcutSupported ? (
        <InstallActionButton
          state={cliInstall}
          onClick={onInstallCli}
          idleLabel={platform === "windows" ? "install nell to your PATH" : "install nell to ~/.local/bin"}
          runningLabel="installing…"
          successLabel="✓ nell installed"
          errorLabel="retry install"
        />
      ) : (
        <UnsupportedActionNote>
          No action needed for normal app use on {currentPlatformLabel}.
        </UnsupportedActionNote>
      )}

      <Divider />
      <SectionLabel>Window</SectionLabel>
      <Toggle
        enabled={alwaysOnTop}
        label="Always on top"
        onChange={onAlwaysOnTopChange}
      />
      <Toggle
        enabled={reducedMotion}
        label="Reduced motion"
        onChange={onReducedMotionChange}
      />
      {/* Extended-reasoning toggle removed in v0.0.26 — monologue is always on now.
          The 2026-05-30 inner-monologue tool-call design (§6) was never committed and is lost (#797). */}

      <Divider />
      {claudePersona && <SectionLabel>Model</SectionLabel>}
      {claudePersona && !showModelPicker ? (
        <div
          style={{
            fontSize: 10.5,
            color: "var(--text-mute)",
            lineHeight: 1.55,
            marginBottom: 6,
          }}
        >
          Currently{" "}
          <span style={{ color: "var(--text)", fontWeight: 500 }}>
            {displayModel ?? "loading…"}
          </span>
          .{" "}
          <button
            aria-label="change model"
            disabled={displayModel === null}
            onClick={() => setShowModelPicker(true)}
            style={{
              background: "none",
              border: "none",
              padding: 0,
              color: "var(--accent)",
              cursor: "pointer",
              fontSize: "inherit",
              fontFamily: "inherit",
              textDecoration: "underline",
            }}
          >
            change
          </button>
        </div>
      ) : claudePersona && displayModel !== null ? (
        <ModelPicker
          current={displayModel}
          choice={pickerChoice}
          persona={persona}
          allowReapply={unsupportedModel !== null}
          onClose={(newModel, info) => {
            if (newModel) {
              setLocalModel(newModel);
              if (guardTimerRef.current !== null) clearTimeout(guardTimerRef.current);
              guardRef.current = { before: conn?.model ?? null, applied: newModel };
              guardTimerRef.current = setTimeout(releaseGuard, GUARD_RELEASE_MS);
              setPendingNotice(info?.checked === false);
            }
            setShowModelPicker(false);
          }}
        />
      ) : null}
      {unsupportedLine && (
        <div role="status" style={{ fontSize: 10.5, color: "var(--crimson)", lineHeight: 1.5, marginBottom: 6, wordBreak: "break-word" }}>
          {unsupportedLine}
        </div>
      )}
      {modelNotice && (
        <div role="status" style={{ fontSize: 10.5, color: "var(--text-mute)", lineHeight: 1.5, marginBottom: 6 }}>
          {modelNotice}
        </div>
      )}
      {fallbackLines.map((line) => (
        <div
          key={line}
          role="status"
          style={{ fontSize: 10.5, color: "var(--text-mute)", lineHeight: 1.5, marginBottom: 6, wordBreak: "break-word" }}
        >
          {line}
        </div>
      ))}
      {rejectionLines.map((line) => (
        <div
          key={line}
          role="status"
          style={{ fontSize: 10.5, color: "var(--crimson)", lineHeight: 1.5, marginBottom: 6, wordBreak: "break-word" }}
        >
          {line}
        </div>
      ))}

      <Divider />
      <SectionLabel>Your pronouns</SectionLabel>
      {!showPronounPicker ? (
        <div
          style={{
            fontSize: 10.5,
            color: "var(--text-mute)",
            lineHeight: 1.55,
            marginBottom: 6,
          }}
        >
          Currently{" "}
          <span style={{ color: "var(--text)", fontWeight: 500 }}>
            {displayPronouns ?? "they/them (default)"}
          </span>
          .{" "}
          <button
            aria-label="change pronouns"
            onClick={() => setShowPronounPicker(true)}
            style={{
              background: "none",
              border: "none",
              padding: 0,
              color: "var(--accent)",
              cursor: "pointer",
              fontSize: "inherit",
              fontFamily: "inherit",
              textDecoration: "underline",
            }}
          >
            change
          </button>
        </div>
      ) : (
        <PronounPicker
          current={displayPronouns ?? "they/them"}
          persona={persona}
          onClose={(next) => {
            if (next) setLocalPronouns(next);
            setShowPronounPicker(false);
          }}
        />
      )}

      <Divider />
      <SectionLabel>Notes</SectionLabel>
      <NotesToggle
        persona={persona}
        enabled={conn?.notes_enabled ?? false}
        folder={conn?.notes_folder ?? null}
      />

      <Divider />
      <SectionLabel>Kindled Correspondence</SectionLabel>
      <KindledLinkToggle
        persona={persona}
        enabled={conn?.kindled_link_enabled ?? false}
        relayUrl={conn?.kindled_relay_url ?? null}
      />

      <Divider />
      <SectionLabel>Clean connection</SectionLabel>
      <CleanConnectionSection />

      <Divider />
      <SectionLabel>Updates</SectionLabel>
      <UpdateSection upd={upd} shape={shape} appVersion={appVersion} onCheck={checkForUpdates} onDownload={onDownloadUpdate} />
      <BrainUpdateRow persona={persona} mode={mode} checkToken={brainCheck} />

      <Divider />
      <div
        style={{
          fontFamily: "var(--font-disp)",
          fontStyle: "italic",
          fontSize: 11,
          color: "var(--text-mute)",
          lineHeight: 1.5,
          textAlign: "center",
          marginTop: 4,
        }}
      >
        You configure the room. {capitalize(persona)} owns the weather.
      </div>
    </PanelShell>
  );
}

/* ------------------------------------------------------------------ */
/*  UpdateSection                                                     */
/* ------------------------------------------------------------------ */

function UpdateSection({
  upd,
  shape,
  appVersion,
  onCheck,
  onDownload,
}: {
  upd: UpdateStatus;
  shape: InstallShape | null;
  appVersion: string | null;
  onCheck: () => void;
  onDownload: (update: Update) => void;
}) {
  if (upd.kind === "idle") {
    return (
      <button
        onClick={onCheck}
        style={{
          width: "100%",
          padding: "7px 10px",
          fontSize: 11,
          fontFamily: "var(--font-ui)",
          background: "color-mix(in srgb, var(--accent) 15%, transparent)",
          color: "var(--text)",
          border: "1px solid color-mix(in srgb, var(--accent) 30%, transparent)",
          borderRadius: 6,
          cursor: "pointer",
        }}
      >
        Check for updates
      </button>
    );
  }

  if (upd.kind === "checking") {
    return (
      <div style={{ fontSize: 11, color: "var(--text-mute)", padding: "8px 0", textAlign: "center" }}>
        Checking for updates…
      </div>
    );
  }

  if (upd.kind === "up-to-date") {
    return (
      <div style={{ fontSize: 11, color: "var(--text-mute)", padding: "8px 0", textAlign: "center" }}>
        Companion Emergence is up to date ✓
      </div>
    );
  }

  if (upd.kind === "error") {
    return (
      <div>
        <div
          style={{
            fontSize: 10.5,
            color: "var(--crimson)",
            padding: "6px 0",
            lineHeight: 1.45,
            wordBreak: "break-word",
          }}
        >
          Could not {upd.what}: {upd.detail}
        </div>
        <button
          onClick={onCheck}
          style={{
            width: "100%",
            padding: "5px 10px",
            fontSize: 10.5,
            fontFamily: "var(--font-ui)",
            background: "rgba(224,122,106,0.10)",
            color: "var(--crimson)",
            border: "1px solid rgba(224,122,106,0.35)",
            borderRadius: 6,
            cursor: "pointer",
          }}
        >
          Retry
        </button>
      </div>
    );
  }

  if (upd.kind === "available") {
    return (
      <div>
        <div
          style={{
            fontSize: 11,
            color: "var(--text)",
            marginBottom: 6,
            lineHeight: 1.45,
          }}
        >
          v{upd.update.version} available.{appVersion ? ` Current: v${appVersion}.` : ""}
        </div>
        {shape === "deb" ? (
          <>
            <div
              style={{
                fontSize: 11.5,
                color: "var(--text-mute)",
                marginBottom: 6,
                lineHeight: 1.45,
              }}
            >
              Auto-update is only available for the AppImage build.
            </div>
            <ExternalLink href={RELEASES_URL}>Visit releases page</ExternalLink>
          </>
        ) : (
          <button
            onClick={() => onDownload(upd.update)}
            style={{
              width: "100%",
              padding: "7px 10px",
              fontSize: 11,
              fontFamily: "var(--font-ui)",
              background: "rgba(79,168,118,0.15)",
              color: "var(--text)",
              border: "1px solid rgba(79,168,118,0.45)",
              borderRadius: 6,
              cursor: "pointer",
            }}
          >
            Download &amp; Install
          </button>
        )}
      </div>
    );
  }

  if (upd.kind === "downloading") {
    return (
      <div style={{ fontSize: 11, color: "var(--text-mute)", padding: "8px 0", textAlign: "center" }}>
        Downloading update…
      </div>
    );
  }

  // ready
  return (
    <div
      style={{
        fontSize: 11,
        color: "var(--text)",
        padding: "8px 0",
        textAlign: "center",
        lineHeight: 1.45,
      }}
    >
      Update downloaded. Restart Companion Emergence to apply.
    </div>
  );
}

/**
 * StatusBanner — surfaces failures and degraded modes inside the
 * settings menu so silent issues don't go unnoticed. Renders nothing
 * when everything is live + no error; otherwise shows a coloured
 * banner with a one-line headline + the underlying detail.
 */
function StatusBanner({
  mode,
  stateError,
  persona,
  canInstallService,
  inAppImage,
  supervisor = null,
}: {
  mode: PersonaState["mode"];
  stateError: string | null;
  persona: string;
  /** Whether the panel offers the service install below the banner. */
  canInstallService: boolean;
  /** #924: an old service pointing into a mount keeps the brain from starting there. */
  inAppImage: boolean;
  /** #456 (Q6): the brain's background loop restarted after an error, or stopped after repeated ones. */
  supervisor?: SupervisorInfo | null;
}) {
  // Pick the worst signal — bridge_down is more critical than provider_down.
  let kind: "warning" | "error" | null = null;
  let headline = "";
  let detail = "";
  if (stateError) {
    kind = "error";
    headline = "State poll failed.";
    detail = stateError;
  } else if (mode === "bridge_down") {
    kind = "error";
    headline = "Bridge offline.";
    detail = canInstallService
      ? "The brain isn't reachable. Try to install the background service below, or run `nell service status` in a terminal."
      : "The brain isn't reachable. Try to restart it here, or close the app and open it again.";
    if (inAppImage) detail += " If that doesn't help, remove an old service as described under Supervisor below.";
  } else if (mode === "offline") {
    kind = "error";
    headline = "Offline.";
    detail = "No bridge or provider available. Chat is disabled until the brain comes back.";
  } else if (mode === "provider_down") {
    kind = "warning";
    headline = "LLM provider unreachable.";
    detail =
      "Replies will fall back to a local backup voice. Check that `claude` is on PATH for the brain.";
  } else if (supervisor?.state === "failed") {
    kind = "warning";
    headline = "Background work stopped.";
    detail =
      "The brain's background work stopped after repeated errors. Chat still works; restart the brain to try again." +
      (supervisor.last_error ? ` Last error: ${supervisor.last_error}` : "");
  } else if (supervisor?.state === "restarted") {
    kind = "warning";
    headline = "Background work restarted.";
    detail =
      "The brain's background work hit an error and started again." +
      (supervisor.last_error ? ` Error: ${supervisor.last_error}` : "");
  }

  if (kind === null) return null;

  const palette =
    kind === "error"
      ? {
          bg: "rgba(224,122,106,0.10)",
          border: "rgba(224,122,106,0.40)",
          headline: "var(--crimson)",
        }
      : {
          bg: "rgba(216,154,88,0.14)",
          border: "rgba(216,154,88,0.45)",
          headline: "#a07434",
        };

  return (
    <div
      role="alert"
      style={{
        marginTop: 12,
        padding: "8px 10px",
        borderRadius: 6,
        background: palette.bg,
        border: `1px solid ${palette.border}`,
      }}
    >
      <div
        style={{
          fontSize: 11.5,
          fontWeight: 500,
          color: palette.headline,
          marginBottom: 3,
        }}
      >
        {headline}
      </div>
      <div
        style={{
          fontSize: 10.5,
          color: "var(--text-mid)",
          lineHeight: 1.5,
          wordBreak: "break-word",
        }}
      >
        {detail}
      </div>
      {kind === "error" && (
        <RestartBridgeButton persona={persona} currentMode={mode} />
      )}
    </div>
  );
}

function capitalize(s: string): string {
  return s ? s[0].toUpperCase() + s.slice(1) : s;
}

function modeLabel(mode: PersonaState["mode"]): string {
  return mode === "live"
    ? "Live"
    : mode === "bridge_down"
    ? "Catching up"
    : mode === "provider_down"
    ? "Backup voice"
    : "Offline";
}

function formatHeartbeat(iso: string | null | undefined): string {
  if (!iso) return "Never";
  try {
    const ts = new Date(iso);
    const mins = Math.round((Date.now() - ts.getTime()) / 60_000);
    if (mins < 1) return "Just now";
    if (mins < 60) return `${mins}m ago`;
    const hrs = Math.round(mins / 60);
    if (hrs < 24) return `${hrs}h ago`;
    return `${Math.round(hrs / 24)}d ago`;
  } catch {
    return iso.slice(0, 10);
  }
}

function InstallActionButton({
  state,
  onClick,
  idleLabel,
  runningLabel,
  successLabel,
  errorLabel,
}: {
  state: InstallState;
  onClick: () => void;
  idleLabel: string;
  runningLabel: string;
  successLabel: string;
  errorLabel: string;
}) {
  const running = state.kind === "running";
  const success = state.kind === "ok";
  const failed = state.kind === "error";
  return (
    <div>
      <button
        onClick={onClick}
        disabled={running}
        style={{
          width: "100%",
          padding: "7px 10px",
          fontSize: 11,
          fontFamily: "var(--font-ui)",
          background: success
            ? "rgba(79,168,118,0.15)"
            : failed
              ? "rgba(224,122,106,0.15)"
              : "color-mix(in srgb, var(--accent) 15%, transparent)",
          color: success
            ? "var(--text)"
            : failed
              ? "var(--crimson)"
              : "var(--text)",
          border: `1px solid ${
            success
              ? "rgba(79,168,118,0.45)"
              : failed
                ? "rgba(224,122,106,0.45)"
                : "color-mix(in srgb, var(--accent) 30%, transparent)"
          }`,
          borderRadius: 6,
          cursor: running ? "wait" : "pointer",
          opacity: running ? 0.7 : 1,
          transition: "background 0.15s, opacity 0.15s",
        }}
      >
        {running ? runningLabel : success ? successLabel : failed ? errorLabel : idleLabel}
      </button>
      {state.kind !== "idle" && state.kind !== "running" && (
        <div
          style={{
            fontSize: 10,
            color: failed ? "var(--crimson)" : "var(--text-mute)",
            marginTop: 6,
            lineHeight: 1.45,
            fontFamily: "ui-monospace, 'SF Mono', Menlo, monospace",
            wordBreak: "break-word",
            whiteSpace: "pre-wrap",
          }}
        >
          {state.detail}
        </div>
      )}
    </div>
  );
}

function UnsupportedActionNote({ children }: { children: ReactNode }) {
  return (
    <div
      style={{
        padding: "7px 10px",
        fontSize: 10.5,
        color: "var(--text-mid)",
        background: "color-mix(in srgb, var(--accent) 6%, transparent)",
        border: "1px solid color-mix(in srgb, var(--accent) 16%, transparent)",
        borderRadius: 6,
        lineHeight: 1.45,
      }}
    >
      {children}
    </div>
  );
}

function Row({
  label,
  value,
  accent,
  live,
}: {
  label: string;
  value: string;
  accent?: boolean;
  /** Renders a small health dot before the value — used for the Bridge
   *  row so "Live" reads with the same green signal as the rest of the
   *  app (WIRING §3: health dots are #5fbe8b). */
  live?: boolean;
}) {
  return (
    <div
      style={{
        display: "flex",
        justifyContent: "space-between",
        alignItems: "baseline",
        fontSize: 11.5,
        marginBottom: 5,
      }}
    >
      <span style={{ color: "var(--text-mid)" }}>{label}</span>
      <span
        style={{
          display: "inline-flex",
          alignItems: "center",
          gap: 6,
          color: accent ? "var(--accent)" : "var(--text)",
          fontWeight: accent ? 500 : 400,
        }}
      >
        {live && (
          <span
            aria-hidden="true"
            style={{
              width: 6,
              height: 6,
              borderRadius: "50%",
              background: "#5fbe8b",
              boxShadow: "0 0 8px rgba(95,190,139,0.7)",
              flexShrink: 0,
            }}
          />
        )}
        {value}
      </span>
    </div>
  );
}
