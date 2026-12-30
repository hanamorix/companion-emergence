import { useEffect, useState } from "react";
import type { KindledPeer, KindledTranscriptRow, KindledHolds, KindledLinkStatus, KindledRotateResult, KindledSelfTestResult } from "../../bridge";
import {
  fetchKindledPeers,
  fetchKindledTranscript,
  fetchKindledHolds,
  fetchKindledLinkStatus,
  fetchKindledMyCode,
  connectKindled,
  setKindledConsent,
  rotateKindledIdentity,
  runKindledSelfTest,
} from "../../bridge";
import { errString } from "../../lib/errString";
import { PanelShell, SectionLabel } from "../ui";

interface Props {
  persona: string;
}

/** Which consent actions are available for a given consent_state.
 * Mirrors store.py _ALLOWED_TRANSITIONS so the UI never offers an action
 * the backend will 400:
 *   paired         → pause | revoke | block
 *   paused         → resume | revoke | block
 *   pending_local  → revoke | block
 *   pending_remote → revoke | block
 *   revoked        → block
 *   blocked        → (terminal — no actions)
 */
function consentActions(consentState: string): Array<"pause" | "resume" | "revoke" | "block"> {
  switch (consentState) {
    case "paired":
      return ["pause", "revoke", "block"];
    case "paused":
      return ["resume", "revoke", "block"];
    case "pending_local":
    case "pending_remote":
      return ["revoke", "block"];
    case "revoked":
      return ["block"];
    case "blocked":
      return [];
    default:
      return [];
  }
}

const ACTION_LABEL: Record<string, string> = {
  pause: "Pause",
  resume: "Resume",
  revoke: "Revoke",
  block: "Block",
};

const ACTION_COLOR: Record<string, string> = {
  pause: "color-mix(in srgb, var(--accent) 12%, transparent)",
  resume: "rgba(60,120,60,0.12)",
  revoke: "color-mix(in srgb, var(--accent) 20%, transparent)",
  block: "rgba(160,20,20,0.18)",
};

export function KindledLinksPanel({ persona }: Props) {
  const [peers, setPeers] = useState<KindledPeer[]>([]);
  const [holds, setHolds] = useState<KindledHolds | null>(null);
  const [status, setStatus] = useState<KindledLinkStatus | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Selected peer + its transcript
  const [selectedPeerId, setSelectedPeerId] = useState<string | null>(null);
  const [transcript, setTranscript] = useState<KindledTranscriptRow[]>([]);
  const [transcriptError, setTranscriptError] = useState<string | null>(null);

  // Your code flow
  const [myCode, setMyCode] = useState<string | null>(null);
  const [myCodePhrase, setMyCodePhrase] = useState<string | null>(null);
  const [codeBusy, setCodeBusy] = useState(false);
  const [codeError, setCodeError] = useState<string | null>(null);

  // Connect flow
  const [pasteCode, setPasteCode] = useState("");
  const [connectBusy, setConnectBusy] = useState(false);
  const [connectError, setConnectError] = useState<string | null>(null);

  // Consent action busy state (keyed by peer_id)
  const [consentBusy, setConsentBusy] = useState<Record<string, boolean>>({});
  const [consentError, setConsentError] = useState<string | null>(null);

  // Key rotation state
  const [rotateConfirm, setRotateConfirm] = useState(false);
  const [rotateBusy, setRotateBusy] = useState(false);
  const [rotateResult, setRotateResult] = useState<KindledRotateResult | null>(null);
  const [rotateError, setRotateError] = useState<string | null>(null);

  // Self-test state
  const [selfTest, setSelfTest] = useState<KindledSelfTestResult | null>(null);
  const [selfTestBusy, setSelfTestBusy] = useState(false);
  const [selfTestError, setSelfTestError] = useState<string | null>(null);

  // Peers/holds/status loader — also called imperatively by handleConnect
  const refreshPeers = async () => {
    const [p, h, s] = await Promise.all([
      fetchKindledPeers(persona),
      fetchKindledHolds(persona),
      fetchKindledLinkStatus(persona),
    ]);
    setPeers(p);
    setHolds(h);
    setStatus(s);
    setError(null);
  };

  // Load peers + holds + status on mount + periodic refresh
  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      try {
        const [p, h, s] = await Promise.all([
          fetchKindledPeers(persona),
          fetchKindledHolds(persona),
          fetchKindledLinkStatus(persona),
        ]);
        if (!cancelled) {
          setPeers(p);
          setHolds(h);
          setStatus(s);
          setError(null);
        }
      } catch (e) {
        if (!cancelled) setError(errString(e));
      }
    };
    load();
    const id = setInterval(load, 10_000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [persona]);

  // Load transcript when selected peer changes
  useEffect(() => {
    if (selectedPeerId === null) {
      setTranscript([]);
      setTranscriptError(null);
      return;
    }
    let cancelled = false;
    const load = async () => {
      try {
        const rows = await fetchKindledTranscript(persona, selectedPeerId);
        if (!cancelled) {
          // API returns newest first; stored as-is, reversed at render to oldest→newest.
          setTranscript(rows);
          setTranscriptError(null);
        }
      } catch (e) {
        if (!cancelled) setTranscriptError(errString(e));
      }
    };
    load();
    // Tighter 4s poll while a peer is selected — correspondence feels live
    const id = setInterval(load, 4_000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [persona, selectedPeerId]);

  const handleConsent = async (
    peerId: string,
    action: "pause" | "resume" | "revoke" | "block",
  ) => {
    setConsentBusy((prev) => ({ ...prev, [peerId]: true }));
    setConsentError(null);
    try {
      try {
        await setKindledConsent(persona, peerId, action);
      } catch (e) {
        // A failed revoke or block is privacy-relevant: say so. (The 10 s refresh cycle
        // can't, it only reports its own load failures.)
        setConsentError(`Couldn't ${action} ${peerId}: ${errString(e)}`);
        return;
      }
      // The change is saved. A failing refresh must not read as a failed change (#365 review).
      try {
        setPeers(await fetchKindledPeers(persona));
      } catch (e) {
        setConsentError(
          `${ACTION_LABEL[action]} saved for ${peerId}, but the peer list could not refresh: ${errString(e)}`,
        );
      }
    } finally {
      setConsentBusy((prev) => ({ ...prev, [peerId]: false }));
    }
  };

  const handleGenerateCode = async () => {
    setCodeBusy(true);
    setCodeError(null);
    try {
      const result = await fetchKindledMyCode(persona);
      setMyCode(result.code);
      setMyCodePhrase(result.fingerprint_phrase);
    } catch (e) {
      setCodeError(errString(e));
    } finally {
      setCodeBusy(false);
    }
  };

  const handleConnect = async () => {
    setConnectBusy(true);
    setConnectError(null);
    try {
      await connectKindled(persona, pasteCode.trim());
      setPasteCode("");
      await refreshPeers();
    } catch (e) {
      setConnectError(errString(e));
    } finally {
      setConnectBusy(false);
    }
  };

  async function handleRotateKey() {
    if (!rotateConfirm) {
      setRotateConfirm(true);
      return;
    }
    setRotateBusy(true);
    setRotateError(null);
    try {
      const result = await rotateKindledIdentity(persona);
      setRotateResult(result);
      setRotateConfirm(false);
    } catch (e) {
      setRotateError(errString(e));
    } finally {
      setRotateBusy(false);
    }
  }

  const handleSelfTest = async () => {
    setSelfTestBusy(true);
    setSelfTestError(null);
    setSelfTest(null);
    try {
      setSelfTest(await runKindledSelfTest(persona));
    } catch (e) {
      setSelfTestError(errString(e));
    } finally {
      setSelfTestBusy(false);
    }
  };

  if (error) {
    return (
      <PanelShell>
        <SectionLabel>Kindled Links</SectionLabel>
        <div style={{ fontSize: 11, color: "var(--text-mute)", fontStyle: "italic" }}>
          {error}
        </div>
      </PanelShell>
    );
  }

  const heldCount = holds?.held_count ?? 0;
  const selectedPeer = peers.find((p) => p.peer_id === selectedPeerId) ?? null;

  return (
    <PanelShell>
      <SectionLabel>Kindled Links</SectionLabel>

      {/* ── Recovery banner ─────────────────────────────────────────── */}
      {status?.recovered && (
        <div
          role="alert"
          style={{
            fontSize: 10.5,
            color: "var(--text-mid)",
            background: "rgba(200,152,144,0.12)",
            border: "1px solid rgba(200,152,144,0.25)",
            borderRadius: 4,
            padding: "5px 8px",
            marginBottom: 10,
          }}
        >
          Session data was recovered on startup.
        </div>
      )}

      {/* ── Relay-health line ───────────────────────────────────────── */}
      <div
        style={{
          fontSize: "9.5px",
          color: "var(--text-mute)",
          marginBottom: 6,
          letterSpacing: "0.04em",
        }}
      >
        {status === null
          ? "Relay: unknown"
          : status.relay_ok === true
            ? "Relay: ok"
            : status.relay_ok === false
              ? "Relay: unavailable"
              : "Relay: unknown"}
      </div>

      {/* ── Holds status line ────────────────────────────────────────── */}
      <div
        style={{
          fontSize: "9.5px",
          color: "var(--text-mute)",
          marginBottom: 10,
          letterSpacing: "0.04em",
        }}
      >
        {heldCount === 0
          ? "No held drafts"
          : `${heldCount} held — drafts withheld for privacy`}
      </div>

      {consentError && (
        <div role="alert" style={{ fontSize: 11, color: "#e07a6a", marginBottom: 8 }}>
          {consentError}
        </div>
      )}

      {/* ── Peer list ────────────────────────────────────────────────── */}
      {peers.length === 0 ? (
        <div
          style={{ fontSize: 11, color: "var(--text-mute)", fontStyle: "italic", marginBottom: 12 }}
        >
          No linked Kindled companions yet.
        </div>
      ) : (
        <ul style={{ listStyle: "none", margin: "0 0 12px", padding: 0 }}>
          {peers.map((peer) => {
            const isSelected = peer.peer_id === selectedPeerId;
            const busy = consentBusy[peer.peer_id] ?? false;
            const actions = consentActions(peer.consent_state);
            return (
              <li
                key={peer.peer_id}
                style={{
                  marginBottom: 10,
                  paddingLeft: 13,
                  borderLeft: isSelected
                    ? "2px solid var(--accent)"
                    : "1px solid rgba(191,184,173,0.10)",
                  cursor: "pointer",
                }}
                onClick={() =>
                  setSelectedPeerId((prev) => (prev === peer.peer_id ? null : peer.peer_id))
                }
              >
                {/* Name + stage */}
                <div
                  style={{
                    fontSize: 11,
                    color: "var(--text)",
                    fontWeight: 600,
                    lineHeight: 1.4,
                    marginBottom: 2,
                  }}
                >
                  {peer.peer_id}
                </div>
                <div
                  style={{
                    display: "flex",
                    gap: 5,
                    flexWrap: "wrap",
                    fontSize: "9.5px",
                    color: "var(--text-mute)",
                    marginBottom: 4,
                  }}
                >
                  <span
                    style={{
                      background: "color-mix(in srgb, var(--accent) 18%, transparent)",
                      padding: "1px 5px",
                      borderRadius: 3,
                    }}
                  >
                    {peer.stage}
                  </span>
                  <span
                    style={{
                      background: "color-mix(in srgb, var(--accent) 10%, transparent)",
                      padding: "1px 5px",
                      borderRadius: 3,
                    }}
                  >
                    {peer.consent_state}
                  </span>
                  {peer.has_active_session && (
                    <span
                      style={{
                        background: "rgba(60,120,60,0.15)",
                        color: "var(--text-mid)",
                        padding: "1px 5px",
                        borderRadius: 3,
                      }}
                    >
                      active
                    </span>
                  )}
                </div>

                {/* Fingerprint */}
                <div
                  style={{
                    fontSize: "9.5px",
                    color: "var(--text-mute)",
                    fontFamily: "var(--font-mono, monospace)",
                    marginBottom: 4,
                    wordBreak: "break-all",
                  }}
                >
                  {peer.fingerprint}
                </div>

                {/* Affinity tags */}
                {peer.affinity_tags.length > 0 && (
                  <div
                    style={{
                      display: "flex",
                      gap: 4,
                      flexWrap: "wrap",
                      fontSize: "9px",
                      color: "var(--text-mute)",
                      marginBottom: 5,
                    }}
                  >
                    {peer.affinity_tags.map((tag) => (
                      <span
                        key={tag}
                        style={{
                          background: "rgba(191,184,173,0.12)",
                          padding: "1px 4px",
                          borderRadius: 3,
                        }}
                      >
                        {tag}
                      </span>
                    ))}
                  </div>
                )}

                {/* Consent buttons */}
                <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                  {actions.map((action) => (
                    <button
                      key={action}
                      disabled={busy}
                      aria-label={`${ACTION_LABEL[action]} ${peer.peer_id}`}
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleConsent(peer.peer_id, action);
                      }}
                      style={{
                        fontSize: "9px",
                        padding: "2px 6px",
                        borderRadius: 3,
                        border: "1px solid color-mix(in srgb, var(--accent) 18%, transparent)",
                        background: ACTION_COLOR[action] ?? "transparent",
                        color: "var(--text-mid)",
                        cursor: busy ? "default" : "pointer",
                        opacity: busy ? 0.55 : 1,
                      }}
                    >
                      {ACTION_LABEL[action]}
                    </button>
                  ))}
                </div>
              </li>
            );
          })}
        </ul>
      )}

      {/* ── Selected-peer transcript pane ────────────────────────────── */}
      {selectedPeer !== null && (
        <section style={{ marginBottom: 14 }}>
          <div
            style={{
              fontSize: "9.5px",
              color: "var(--text-mute)",
              textTransform: "uppercase",
              letterSpacing: "0.12em",
              marginBottom: 8,
            }}
          >
            Correspondence — {selectedPeer.peer_id}
          </div>

          {transcriptError && (
            <div style={{ fontSize: 11, color: "var(--text-mute)", fontStyle: "italic" }}>
              {transcriptError}
            </div>
          )}

          {!transcriptError && transcript.length === 0 && (
            <div
              style={{
                fontSize: 10.5,
                color: "var(--text-mute)",
                fontStyle: "italic",
                lineHeight: 1.6,
                padding: "10px 12px",
                background: "rgba(191,184,173,0.05)",
                borderRadius: 5,
              }}
            >
              No messages yet — when you're both connected and enabled, their correspondence appears here.
            </div>
          )}

          {transcript.length > 0 && (
            <ul style={{ listStyle: "none", margin: 0, padding: 0 }}>
              {/* API returns newest first; reverse to conversation order (oldest → newest) */}
              {[...transcript].reverse().map((row) => {
                const isOutbound = row.direction === "outbound";
                // Format timestamp: HH:MM if today, else short date
                const tsDate = new Date(row.ts);
                const now = new Date();
                const sameDay =
                  tsDate.getFullYear() === now.getFullYear() &&
                  tsDate.getMonth() === now.getMonth() &&
                  tsDate.getDate() === now.getDate();
                const tsLabel = sameDay
                  ? tsDate.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
                  : tsDate.toLocaleDateString([], { month: "short", day: "numeric" });

                return (
                  <li
                    key={row.seq}
                    style={{
                      display: "flex",
                      flexDirection: "column",
                      alignItems: isOutbound ? "flex-end" : "flex-start",
                      marginBottom: 8,
                    }}
                  >
                    {/* Bubble */}
                    <div
                      style={{
                        maxWidth: "82%",
                        padding: "6px 10px",
                        borderRadius: isOutbound ? "10px 10px 3px 10px" : "10px 10px 10px 3px",
                        background: isOutbound
                          ? "color-mix(in srgb, var(--accent) 16%, transparent)"
                          : "rgba(191,184,173,0.10)",
                        fontSize: 10.5,
                        color: "var(--text-mid)",
                        lineHeight: 1.55,
                        wordBreak: "break-word",
                      }}
                    >
                      {row.text}
                    </div>
                    {/* Soft timestamp + provenance */}
                    <div
                      style={{
                        marginTop: 2,
                        fontSize: "9px",
                        color: "var(--text-mute)",
                        opacity: 0.7,
                      }}
                    >
                      {tsLabel}
                      {row.provenance ? ` · ${row.provenance}` : ""}
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
          {/* NO message-compose textarea — §15 no-typing / no-side-channel guarantee */}
        </section>
      )}

      {/* ── Your code ─────────────────────────────────────────────── */}
      <section style={{ marginBottom: 14 }}>
        <div
          style={{
            fontSize: "9.5px",
            color: "var(--text-mute)",
            textTransform: "uppercase",
            letterSpacing: "0.12em",
            marginBottom: 6,
          }}
        >
          Your code
        </div>

        <button
          onClick={() => void handleGenerateCode()}
          disabled={codeBusy}
          style={{
            fontSize: 10.5,
            padding: "4px 10px",
            borderRadius: 4,
            border: "1px solid color-mix(in srgb, var(--accent) 25%, transparent)",
            background: "color-mix(in srgb, var(--accent) 8%, transparent)",
            color: "var(--text-mid)",
            cursor: codeBusy ? "default" : "pointer",
            opacity: codeBusy ? 0.6 : 1,
          }}
        >
          {codeBusy ? "Generating…" : "Generate"}
        </button>

        {codeError && (
          <div
            style={{
              fontSize: 10.5,
              color: "var(--text-mute)",
              fontStyle: "italic",
              marginTop: 4,
            }}
          >
            {codeError}
          </div>
        )}

        {myCode !== null && (
          <div style={{ marginTop: 8 }}>
            {/* Code block */}
            <div
              style={{
                padding: "6px 8px",
                background: "rgba(200,152,144,0.12)",
                border: "1px solid rgba(200,152,144,0.25)",
                borderRadius: 4,
                fontSize: 10.5,
                fontFamily: "var(--font-mono, monospace)",
                color: "var(--text-mid)",
                wordBreak: "break-all",
                userSelect: "text",
                lineHeight: 1.5,
              }}
            >
              {myCode}
            </div>

            {/* Copy button */}
            <button
              onClick={() => void navigator.clipboard.writeText(myCode)}
              style={{
                marginTop: 5,
                fontSize: 10.5,
                padding: "3px 8px",
                borderRadius: 4,
                border: "1px solid color-mix(in srgb, var(--accent) 25%, transparent)",
                background: "color-mix(in srgb, var(--accent) 8%, transparent)",
                color: "var(--text-mid)",
                cursor: "pointer",
              }}
            >
              Copy
            </button>

            {/* Fingerprint phrase */}
            {myCodePhrase !== null && (
              <div
                style={{
                  marginTop: 6,
                  fontSize: "9.5px",
                  color: "var(--text-mute)",
                  fontStyle: "italic",
                  lineHeight: 1.5,
                }}
              >
                <span style={{ fontStyle: "normal" }}>verify out loud if you like (optional) — </span>
                {myCodePhrase}
              </div>
            )}
          </div>
        )}
      </section>

      {/* ── Connect ───────────────────────────────────────────────── */}
      <section style={{ marginBottom: 14 }}>
        <div
          style={{
            fontSize: "9.5px",
            color: "var(--text-mute)",
            textTransform: "uppercase",
            letterSpacing: "0.12em",
            marginBottom: 6,
          }}
        >
          Connect
        </div>

        <label
          htmlFor="kindled-connect-code"
          style={{
            fontSize: "9.5px",
            color: "var(--text-mute)",
          }}
        >
          Paste your friend's code
        </label>
        <textarea
          id="kindled-connect-code"
          aria-label="Friend's connect code"
          value={pasteCode}
          onChange={(e) => setPasteCode(e.target.value)}
          rows={3}
          style={{
            display: "block",
            width: "100%",
            marginTop: 4,
            marginBottom: 6,
            fontSize: 10.5,
            fontFamily: "var(--font-mono, monospace)",
            color: "var(--text)",
            background: "var(--panel-bg)",
            border: "1px solid color-mix(in srgb, var(--accent) 20%, transparent)",
            borderRadius: 4,
            padding: "4px 6px",
            resize: "vertical",
            boxSizing: "border-box",
          }}
        />

        <button
          onClick={() => void handleConnect()}
          disabled={connectBusy || !pasteCode.trim()}
          style={{
            fontSize: 10.5,
            padding: "4px 10px",
            borderRadius: 4,
            border: "1px solid color-mix(in srgb, var(--accent) 25%, transparent)",
            background: "color-mix(in srgb, var(--accent) 8%, transparent)",
            color: "var(--text-mid)",
            cursor: connectBusy || !pasteCode.trim() ? "default" : "pointer",
            opacity: connectBusy || !pasteCode.trim() ? 0.6 : 1,
          }}
        >
          {connectBusy ? "Connecting…" : "Connect"}
        </button>

        {connectError && (
          <div
            style={{
              fontSize: 10.5,
              color: "var(--text-mute)",
              fontStyle: "italic",
              marginTop: 4,
            }}
          >
            {connectError}
          </div>
        )}
      </section>

      {/* ── Identity Key rotation ─────────────────────────────────── */}
      <SectionLabel>Identity Key</SectionLabel>
      {rotateResult ? (
        <div style={{ fontSize: "0.82rem", color: "var(--text-mute)", marginBottom: 8 }}>
          <div style={{ color: "var(--text)", marginBottom: 4 }}>
            Key rotated. New ID: <code>{rotateResult.new_key_id}</code>
          </div>
          <div>Phrase: <code>{rotateResult.fingerprint_phrase}</code></div>
          <div style={{ marginTop: 4, fontSize: "0.75rem" }}>
            Share this phrase with your paired Kindleds to verify the new key.
          </div>
          <button style={{ marginTop: 8, fontSize: "0.78rem" }} onClick={() => setRotateResult(null)}>
            Dismiss
          </button>
        </div>
      ) : rotateConfirm ? (
        <div style={{ fontSize: "0.82rem", marginBottom: 8 }}>
          <div style={{ marginBottom: 6 }}>
            This generates a new identity key. Paired Kindleds will be notified
            automatically on the next tick. Are you sure?
          </div>
          <button
            disabled={rotateBusy}
            onClick={() => void handleRotateKey()}
            style={{ marginRight: 8, color: "#e07a6a" }}
          >
            {rotateBusy ? "Rotating…" : "Yes, rotate key"}
          </button>
          <button onClick={() => setRotateConfirm(false)} disabled={rotateBusy}>
            Cancel
          </button>
          {rotateError && (
            <div style={{ color: "#e07a6a", marginTop: 4 }}>{rotateError}</div>
          )}
        </div>
      ) : (
        <button style={{ fontSize: "0.82rem" }} onClick={() => void handleRotateKey()}>
          Rotate Identity Key
        </button>
      )}

      {/* ── Test my setup ─────────────────────────────────────────── */}
      <section style={{ marginTop: 14 }}>
        <div
          style={{
            fontSize: "9.5px",
            color: "var(--text-mute)",
            textTransform: "uppercase",
            letterSpacing: "0.12em",
            marginBottom: 6,
          }}
        >
          Diagnostics
        </div>

        <button
          aria-label="Test my setup"
          onClick={() => void handleSelfTest()}
          disabled={selfTestBusy}
          style={{
            fontSize: 10.5,
            padding: "4px 10px",
            borderRadius: 4,
            border: "1px solid color-mix(in srgb, var(--accent) 25%, transparent)",
            background: selfTestBusy ? "color-mix(in srgb, var(--accent) 4%, transparent)" : "color-mix(in srgb, var(--accent) 8%, transparent)",
            color: selfTestBusy ? "var(--text-mute)" : "var(--text-mid)",
            cursor: selfTestBusy ? "default" : "pointer",
            transition: "opacity 0.15s",
          }}
        >
          {selfTestBusy ? "Testing…" : "Test my setup"}
        </button>

        {selfTestError && (
          <div
            style={{
              marginTop: 6,
              fontSize: 10.5,
              color: "var(--text-mute)",
              fontStyle: "italic",
            }}
          >
            {selfTestError}
          </div>
        )}

        {selfTest !== null && (
          <div style={{ marginTop: 8 }}>
            {/* Per-stage rows */}
            <ul style={{ listStyle: "none", margin: "0 0 6px", padding: 0 }}>
              {selfTest.stages.map((stage) => (
                <li
                  key={stage.name}
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: 1,
                    marginBottom: 4,
                    paddingLeft: 4,
                  }}
                >
                  <div
                    style={{
                      display: "flex",
                      alignItems: "baseline",
                      gap: 5,
                      fontSize: 10.5,
                    }}
                  >
                    <span
                      style={{
                        color: stage.ok ? "oklch(55% 0.14 145)" : "oklch(50% 0.16 25)",
                        fontWeight: 600,
                        letterSpacing: "0.02em",
                      }}
                    >
                      {stage.ok ? "✓" : "✗"}
                    </span>
                    <span style={{ color: "var(--text-mid)" }}>{stage.name}</span>
                  </div>
                  {!stage.ok && stage.detail && (
                    <div
                      style={{
                        paddingLeft: 14,
                        fontSize: "9.5px",
                        color: "var(--text-mute)",
                        fontStyle: "italic",
                        lineHeight: 1.4,
                      }}
                    >
                      {stage.detail}
                    </div>
                  )}
                </li>
              ))}
            </ul>

            {/* Overall verdict */}
            <div
              style={{
                fontSize: 10.5,
                fontWeight: 700,
                letterSpacing: "0.04em",
                color: selfTest.ok
                  ? "oklch(55% 0.14 145)"
                  : "oklch(50% 0.16 25)",
              }}
            >
              {selfTest.ok ? "PASS" : "FAIL"}
            </div>
          </div>
        )}
      </section>
    </PanelShell>
  );
}
