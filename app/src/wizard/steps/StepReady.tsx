import { useEffect, useRef, useState, type ReactNode } from "react";
import { ensureBridgeRunning } from "../../appConfig";
import { fetchPersonaState } from "../../bridge";
import { Divider, WButton, WizardShell } from "../components";
import { DamageNotice } from "../../components/DamageNotice";
import { errString } from "../../lib/errString";

interface Props {
  step: number;
  totalSteps: number;
  persona: string;
  /** Called when the user explicitly transitions to the main app, OR
   *  when the auto-detect verifies the brain is fully alive. */
  onDone: () => void;
  avatar: ReactNode;
  /**
   * Durable notice about the nell shortcut step (#408), set when that step did not succeed on
   * Linux or Windows. While it is set this step does not auto-advance: the user reads it and
   * presses Continue.
   */
  cliNotice?: string | null;
}

type StageStatus = "pending" | "running" | "ok" | "error";

interface Stage {
  key: string;
  label: string;
  status: StageStatus;
  detail?: string;
}

const READY_TIMEOUT_MS = 25_000;
const POLL_INTERVAL_MS = 800;

/**
 * StepReady — final verification that the brain is up and answering.
 *
 * Runs after nell init + service install succeed. Walks the user
 * through:
 *   1. Bridge starting (ensureBridgeRunning resolves)
 *   2. State poll (the persona-state endpoint returns 200)
 *   3. Emotion warm-up checked (optional; first heartbeat may lag)
 *
 * Each stage shows pending / running / ok / error so the user can see
 * what's happening instead of staring at a spinner. When state is reachable
 * the wizard auto-transitions; if anything stalls past
 * ``READY_TIMEOUT_MS`` we surface a "continue anyway" button so the
 * user isn't trapped (the main app's status banner will surface the
 * underlying issue).
 */
export function StepReady({ step, totalSteps, persona, onDone, avatar, cliNotice = null }: Props) {
  const [stages, setStages] = useState<Stage[]>([
    { key: "bridge", label: "Bringing the brain online", status: "running" },
    { key: "state", label: "Reading persona state", status: "pending" },
    { key: "emotions", label: "Emotion warm-up", status: "pending" },
  ]);
  const [fellThrough, setFellThrough] = useState(false);
  const cancelledRef = useRef(false);
  // Read through a ref so the notice is not an effect dependency (it must not restart the poll).
  const noticeRef = useRef<string | null>(cliNotice);
  noticeRef.current = cliNotice;

  function update(key: string, patch: Partial<Stage>) {
    setStages((prev) => prev.map((s) => (s.key === key ? { ...s, ...patch } : s)));
  }

  useEffect(() => {
    cancelledRef.current = false;
    let timeoutId: ReturnType<typeof setTimeout> | null = null;

    async function run() {
      // Stage 1: ensureBridgeRunning — idempotent, fast when the
      // launchd supervisor is already up.
      try {
        await ensureBridgeRunning(persona);
        if (cancelledRef.current) return;
        update("bridge", { status: "ok" });
      } catch (e) {
        if (cancelledRef.current) return;
        update("bridge", { status: "error", detail: errString(e) });
        setFellThrough(true);
        return;
      }

      // Stage 2 + 3: poll state until /persona/state responds. Emotions are a
      // warm-up signal, not a readiness gate: a fresh persona may not have a
      // heartbeat-derived aggregate for several minutes.
      update("state", { status: "running" });
      // Counted from here: the bridge's own start has its own waits, which have no limit during a database repair (#838).
      const startedAt = Date.now();
      while (!cancelledRef.current) {
        if (Date.now() - startedAt > READY_TIMEOUT_MS) {
          update("state", { status: "error", detail: "Timed out waiting for state." });
          setFellThrough(true);
          return;
        }
        try {
          const persona_state = await fetchPersonaState(persona);
          if (cancelledRef.current) return;
          update("state", { status: "ok" });
          const emotionCount = Object.keys(persona_state.emotions || {}).length;
          if (emotionCount > 0) {
            const top = Object.entries(persona_state.emotions)[0];
            update("emotions", {
              status: "ok",
              detail: top
                ? `${top[0]} ${(top[1] as number).toFixed(1)} + ${emotionCount - 1} more`
                : undefined,
            });
          } else {
            update("emotions", {
              status: "ok",
              detail: "No emotions yet; heartbeat will warm this up shortly.",
            });
          }
          // Auto-transition into the main app once state is reachable.
          timeoutId = setTimeout(() => {
            if (!cancelledRef.current && noticeRef.current === null) onDone();
          }, 1200);
          return;
        } catch (e) {
          // Don't flip state to error on the first failed poll —
          // bridge might still be coming up. Only surface after the
          // overall timeout.
          update("state", { status: "running", detail: errString(e) });
        }
        await sleep(POLL_INTERVAL_MS);
      }
    }

    void run();

    return () => {
      cancelledRef.current = true;
      if (timeoutId !== null) clearTimeout(timeoutId);
    };
  }, [persona, onDone]);

  return (
    <WizardShell
      step={step}
      totalSteps={totalSteps}
      title="Coming online"
      subtitle="Your Kindled is waking up. Once state is reachable, the app can open while emotions and interior warm up in the background."
      avatar={avatar}
      footer={
        <>
          <span
            style={{
              fontSize: 11.5,
              color: "var(--text-mute)",
              fontFamily: "var(--font-disp)",
              fontStyle: "italic",
            }}
          >
            {fellThrough ? "We hit a snag." : "Almost there…"}
          </span>
          {fellThrough && <WButton onClick={onDone}>Open the app anyway →</WButton>}
          {!fellThrough && cliNotice !== null && <WButton onClick={onDone}>Continue →</WButton>}
        </>
      }
    >
      {stages.map((s, i) => (
        <Row key={s.key} stage={s} last={i === stages.length - 1} />
      ))}

      {/* #838: the start waits while a damaged database is repaired */}
      <DamageNotice persona={persona} />

      {cliNotice !== null && (
        <>
          <Divider />
          <div
            role="status"
            style={{
              padding: "10px 12px",
              borderRadius: 16,
              background: "rgba(216,154,88,0.10)",
              border: "1px solid rgba(216,154,88,0.40)",
              fontSize: 11,
              color: "var(--text-mid)",
              lineHeight: 1.6,
              whiteSpace: "pre-wrap",
              wordBreak: "break-word",
            }}
          >
            <div style={{ fontWeight: 600, marginBottom: 4 }}>nell shortcut</div>
            {cliNotice}
          </div>
        </>
      )}

      {fellThrough && (
        <>
          <Divider />
          <div
            style={{
              padding: "10px 12px",
              borderRadius: 16,
              background: "rgba(216,154,88,0.10)",
              border: "1px solid rgba(216,154,88,0.40)",
              fontSize: 11,
              color: "var(--text-mid)",
              lineHeight: 1.6,
            }}
          >
            The brain didn't reply within {READY_TIMEOUT_MS / 1000} seconds.
            That's almost always one of: <em>claude</em> not on the
            launchd PATH, the supervisor needing a kickstart, or the
            bridge still warming up. The Connection panel inside the app
            will surface whichever it is.
          </div>
        </>
      )}
    </WizardShell>
  );
}

function Row({ stage, last }: { stage: Stage; last: boolean }) {
  return (
    <div
      style={{
        display: "flex",
        alignItems: "flex-start",
        gap: 10,
        padding: "8px 0",
        borderBottom: last ? "none" : "1px solid var(--hairline-soft)",
      }}
    >
      <StatusGlyph status={stage.status} />
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ fontSize: 12, color: "var(--text)" }}>{stage.label}</div>
        {stage.detail && (
          <div
            style={{
              fontSize: 10.5,
              color: stage.status === "error" ? "var(--crimson)" : "var(--text-mute)",
              marginTop: 2,
              lineHeight: 1.5,
              wordBreak: "break-word",
            }}
          >
            {stage.detail}
          </div>
        )}
      </div>
    </div>
  );
}

function StatusGlyph({ status }: { status: StageStatus }) {
  const common = {
    width: 18,
    height: 18,
    flexShrink: 0,
    display: "inline-flex",
    alignItems: "center",
    justifyContent: "center",
    fontSize: 12,
    fontWeight: 600,
  };
  if (status === "ok") return <span style={{ ...common, color: "#4fa876" }}>✓</span>;
  if (status === "error") return <span style={{ ...common, color: "var(--crimson)" }}>✗</span>;
  if (status === "running") {
    return (
      <span style={{ ...common }} aria-label="working">
        <span
          style={{
            width: 15,
            height: 15,
            borderRadius: "50%",
            border: "2px solid rgba(255,255,255,0.15)",
            borderTopColor: "var(--accent)",
            animation: "spin 0.9s linear infinite",
          }}
        />
      </span>
    );
  }
  return <span style={{ ...common, color: "var(--text-mute)" }}>○</span>;
}

function sleep(ms: number) {
  return new Promise((r) => setTimeout(r, ms));
}
