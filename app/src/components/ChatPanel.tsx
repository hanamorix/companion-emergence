import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { acceptVoiceEdit, fetchActiveSession, fetchChatHistory, getBridgeCredentials, newSession, rejectVoiceEdit, snapshotSession, uploadImage, type MessageWaiting, type VoiceEditWaiting } from "../bridge";
import { subscribeToBridgeEvents, type EventStream } from "../bridgeEvents";
import { InitiateBanner, type InitiateMessage } from "./InitiateBanner";
import { VoiceEditPanel, type VoiceEditProposal } from "./VoiceEditPanel";
import { streamChat, type SharedFileRef } from "../streamChat";
import { errString } from "../lib/errString";
import { friendlyChatError } from "../lib/friendlyChatError";
import { uploadTooLargeMessage } from "../lib/uploadLimit";
import { resolveFrameUrl } from "../expressions";

// Tauri invocation is best-effort here: browser dev or older Tauri builds
// may not have the notification command registered yet.
async function tryInvoke(cmd: string, args: Record<string, unknown>): Promise<void> {
  try {
    await invoke(cmd, args);
  } catch {
    // Tauri not present (browser dev) or command unregistered (Task 27
    // hasn't shipped yet) — silent no-op is the right behaviour.
  }
}

// v0.0.15-alpha.2 Phase 4 — defensive empty-error fallback.
//
// A Linux user reported "(Nell couldn't answer — see the error below.)"
// rendering with no error text underneath. streamChat's onError can
// fire with "" or a stringified Error with no message, and the raw
// setError("") leaves the error banner blank. setErrorSafe (below)
// substitutes a fixed copy pointing the user at the bridge restart
// button in Connection.
const EMPTY_ERROR_FALLBACK =
  "The bridge couldn't respond. The supervisor may have stalled — try the bridge restart button in Connection, or close and reopen the app.";

interface Message {
  id: number;
  from: "hana" | "nell";
  text: string;
  time: string;
  /** Words still arriving — the bubble is rendering live during stream. */
  streaming?: boolean;
  /** Thumbnail data URL for any image attached to this message. */
  imageThumb?: string;
  /** Initiate reach-out bubble — renders a ✶ marker. */
  reachedOut?: boolean;
  /** Sent, but the session it goes to is still being resolved (a slow launch rollover, #523): shown dimmed. */
  pending?: boolean;
}

interface StagedFile {
  /** Object URL for the local preview thumbnail; also the row key (unique per staging). */
  previewUrl: string;
  /** Human-readable file name. */
  fileName: string;
  /** Bridge-returned sha after upload. Empty until upload completes. */
  sha: string;
  /** Which on-disk store the upload landed in (image vs general file). */
  kind: "image" | "file";
  /** Sniffed MIME type for images (undefined for non-image files). */
  mediaType?: string;
  /** Upload state — driven by the async POST /upload call. */
  status: "uploading" | "ready" | "error";
  /** Error text on failure. */
  error?: string;
}

// /upload is widened (#43) to accept non-image files too, so the picker
// offers images plus at least one non-image type. Kept as a superset of the
// old image-only set so existing image sends are unaffected.
const ACCEPTED_FILE_TYPES =
  "image/png,image/jpeg,image/webp,image/gif,text/plain,application/pdf,.md,.txt";
const ACCEPTED_MIME_TYPES = new Set([
  "image/png",
  "image/jpeg",
  "image/webp",
  "image/gif",
  "text/plain",
  "application/pdf",
]);
const ACCEPTED_EXTENSIONS = [".md", ".txt"];
// Mirrors the bridge's ChatReq.shared_files max_length=8 (#270). A transport
// cap, not a behaviour threshold.
const MAX_STAGED_FILES = 8;

/** Type check shared by the picker, drag-drop and paste (#268): the same
 *  eight types as ACCEPTED_FILE_TYPES, so all three entry paths agree. */
// Grow the composer to fit its text, up to 192 px — on typing, and when a failed
// send gives the text back (#301).
function fitComposer(ta: HTMLTextAreaElement | null): void {
  if (!ta) return;
  ta.style.height = "auto";
  ta.style.height = `${Math.min(ta.scrollHeight, 192)}px`;
}

function isAcceptedType(type: string, name: string): boolean {
  if (ACCEPTED_MIME_TYPES.has(type)) return true;
  const lower = name.toLowerCase();
  return ACCEPTED_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

// Curated emoji palette — small enough to inline, broad enough for chat.
const EMOJI_GROUPS: { label: string; chars: string[] }[] = [
  {
    label: "feelings",
    chars: [
      "🙂", "😊", "😌", "😍", "🥰", "😘", "😉", "😏",
      "😢", "🥺", "😭", "😞", "😔", "😩", "😤", "😡",
      "😴", "🤔", "🙃", "😶", "😐", "😬", "🥲", "😅",
    ],
  },
  {
    label: "love",
    chars: [
      "❤️", "🤍", "🖤", "💔", "💞", "💗", "💕", "💋",
    ],
  },
  {
    label: "hands",
    chars: [
      "👋", "🤝", "🤗", "🙏", "👍", "✌️", "🤞", "👀",
    ],
  },
  {
    label: "small things",
    chars: [
      "✨", "🌙", "☕", "🌧️", "🔥", "💭", "📖", "🕯️",
    ],
  },
];

const formatTime = () =>
  new Date().toLocaleTimeString("en", { hour: "numeric", minute: "2-digit" });

// Persona names match [A-Za-z0-9_-]{1,40}; render them human:
// underscores → spaces, then capitalise. ``my_companion`` -> "My companion".
const capitalize = (s: string) => {
  if (!s) return s;
  const cleaned = s.replace(/_/g, " ");
  return cleaned[0].toUpperCase() + cleaned.slice(1);
};

interface Props {
  /** Persona name — every bridge call is scoped to this so the UI
   *  cannot accidentally talk to a different persona's daemon. */
  persona: string;
  /** Notifier called when chat is in-flight; drives NellAvatar's
   * speaking animation. true = streaming reply, false = idle. */
  onSpeakingChange?: (speaking: boolean) => void;
  /** True when orphan session buffers from a previous shutdown are
   *  still being re-ingested. Drives the brief "reconnecting your
   *  previous chat" banner so a user opening the app after a hard
   *  quit sees that their last conversation is being saved, not
   *  forgotten. Source: PersonaState.recovering from /persona/state. */
  recovering?: boolean;
  /** True iff felt-time state was rebuilt from JSONL logs after a
   *  stale or missing felt_time_state.json. Cleared on the next
   *  supervisor tick — banner is naturally short-lived.
   *  Source: PersonaState.felt_time_recovered from /persona/state. */
  feltTimeRecovered?: boolean;
  /** Optional event-stream override — used in tests to inject a mock
   *  bridge /events subscription without opening a real WebSocket. When
   *  omitted, ChatPanel opens its own /events socket scoped to the
   *  persona. The stream is responsible for ``initiate_delivered``
   *  events that drive InitiateBanner rendering. */
  eventStream?: EventStream;
  /** Bridge health/liveness signal — same source `GlobalStatusDot` reads
   *  (`PersonaState.mode`). Drives the header "● live" pill's color and
   *  text so the chat card doubles as a health readout. Defaults to
   *  "live" so existing callers/tests that don't pass it see the
   *  original green-pill behavior. */
  mode?: "live" | "bridge_down" | "provider_down" | "offline";
  /** The bridge's upload cap in bytes, checked when a file is staged.
   *  Without one the file is sent and the bridge decides (#560).
   *  Source: PersonaState.upload_max_bytes from /persona/state. */
  uploadMaxBytes?: number | null;
  /** The voice edits still waiting for an answer, so a reload keeps their panels (#925).
   *  Source: PersonaState.voice_edits_waiting from /persona/state. */
  waitingVoiceEdits?: VoiceEditWaiting[];
  /** Her messages of the last 24 hours still waiting for an answer, so a reload keeps their cards (#936).
   *  Source: PersonaState.messages_waiting from /persona/state. */
  waitingMessages?: MessageWaiting[];
}

/** The panel's proposal from an `initiate_delivered` event or an entry of `waitingVoiceEdits`: both carry the same fields. */
function voiceEditProposal(auditId: string, body: string, fields: Record<string, unknown>): VoiceEditProposal {
  // #907: the brain says what Accept would change and whether it can; the app never reads that out of the diff.
  // A brain older than these fields can't say it, so its proposal is shown but not offered.
  const known = typeof fields.old_text === "string" && typeof fields.new_text === "string";
  return {
    auditId,
    oldText: typeof fields.old_text === "string" ? fields.old_text : "",
    newText: typeof fields.new_text === "string" ? fields.new_text : "",
    rationale: body,
    evidence: [],
    voiceTemplate: "",
    diff: typeof fields.diff === "string" ? fields.diff : "",
    cannotApply: typeof fields.cannot_apply === "string"
      ? fields.cannot_apply
      : known ? null : "The brain didn't say exactly what it would change.",
  };
}

/**
 * ChatPanel — WebSocket streaming via /stream/{sid}.
 *
 * Each user turn opens a WS to the bridge, receives tool_call events
 * + reply_chunk frames (word-by-word), and commits the assembled
 * message on the `done` frame. Avatar speaking animation runs from
 * stream-open until done, so the mouth animates while text appears.
 */
export function ChatPanel({ persona, onSpeakingChange, recovering = false, feltTimeRecovered = false, eventStream, mode = "live", uploadMaxBytes, waitingVoiceEdits, waitingMessages }: Props) {
  // A ref because the paste listener is bound once: it must judge by the cap of now, not the first render's.
  const uploadMaxRef = useRef(uploadMaxBytes);
  uploadMaxRef.current = uploadMaxBytes;
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  // The composer text as of NOW, not as of the last render: a failed send (#301)
  // decides whether to give its text back from this, and a refused connection can
  // fail before React has re-rendered the cleared box. Set it only through here.
  const inputNowRef = useRef("");
  const setComposerText = (v: string) => {
    inputNowRef.current = v;
    setInput(v);
  };
  const [streaming, setStreaming] = useState(false);
  // #523: a send is resolving its session (GET /sessions/active can take minutes while a stale session
  // rolls over). Its bubble is already shown, pending; no other send may start until it resolves.
  const [resolvingSession, setResolvingSession] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Phase 4 (v0.0.15-alpha.2): map empty/whitespace-only strings to a
  // fixed user-facing copy so the error banner never renders blank
  // beneath the "see the error below" failure marker.
  const setErrorSafe = (msg: string | null) => {
    if (msg === null) {
      setError(null);
      return;
    }
    const trimmed = msg.trim();
    setError(trimmed.length > 0 ? trimmed : EMPTY_ERROR_FALLBACK);
  };
  const [memorySaveWarning, setMemorySaveWarning] = useState<string | null>(null);
  const [stagedFiles, setStagedFiles] = useState<StagedFile[]>([]);
  // Mirror of stagedFiles for the staging path, which must read the current
  // count synchronously (cap check) without a stale closure.
  const stagedRef = useRef<StagedFile[]>([]);
  const updateStaged = (fn: (prev: StagedFile[]) => StagedFile[]) => {
    stagedRef.current = fn(stagedRef.current);
    setStagedFiles(stagedRef.current);
  };
  const [emojiOpen, setEmojiOpen] = useState(false);
  const [activeBanners, setActiveBanners] = useState<InitiateMessage[]>([]);
  // #523: a card reply whose send could not get a session gives its banner back, with the typed reply (by audit id). `n`
  // counts the give-backs and is part of the banner's key, so the banner given back is always a NEW instance that starts
  // from the reply: its removal and its return can be rendered in one batch (React may never unmount it in between), and a
  // reused instance would keep the draft it cleared when it sent.
  const [bannerDrafts, setBannerDrafts] = useState<Record<string, { text: string; n: number }>>({});
  const [activeVoiceEdits, setActiveVoiceEdits] = useState<VoiceEditProposal[]>([]);
  // The edits answered here: a /persona/state read just before the answer still lists them (#925).
  const answeredVoiceEditsRef = useRef<Set<string>>(new Set());
  // An edit comes by event and with every state poll. The first one stays: its panel holds the user's text and any refusal.
  const addVoiceEdits = (edits: VoiceEditProposal[]) =>
    setActiveVoiceEdits((prev) => {
      const added = edits.filter(
        (e) => !answeredVoiceEditsRef.current.has(e.auditId) && !prev.some((v) => v.auditId === e.auditId),
      );
      return added.length > 0 ? [...prev, ...added] : prev;
    });
  const closeVoiceEdit = (auditId: string) => {
    answeredVoiceEditsRef.current.add(auditId);
    setActiveVoiceEdits((prev) => prev.filter((v) => v.auditId !== auditId));
  };
  useEffect(() => {
    if (waitingVoiceEdits) addVoiceEdits(waitingVoiceEdits.map((w) => voiceEditProposal(w.audit_id, w.body, { ...w })));
  }, [waitingVoiceEdits]);
  // The cards answered or closed here: a /persona/state read just before that still lists them (#936). A card given back
  // after a failed reply is put back directly.
  const doneCardsRef = useRef<Set<string>>(new Set());
  // A banner given back after a failed card reply mounts again; its message was already read, so "read" is posted once per id.
  const readPostedRef = useRef<Set<string>>(new Set());
  useEffect(() => {
    const cards = (waitingMessages ?? []).filter((m) => !doneCardsRef.current.has(m.audit_id));
    // The brain already knows these were seen, and may have noted more since: "read" again would undo that.
    for (const m of cards) if (m.state !== "delivered") readPostedRef.current.add(m.audit_id);
    setActiveBanners((prev) => {
      const added = cards.filter((m) => !prev.some((b) => b.auditId === m.audit_id));
      if (added.length === 0) return prev;
      return [
        ...prev,
        ...added.map((m) => ({
          auditId: m.audit_id,
          body: m.body,
          urgency: m.urgency,
          state: m.state as InitiateMessage["state"],
          timestamp: m.timestamp,
        })),
      ];
    });
  }, [waitingMessages]);
  const sessionRef = useRef<string | null>(null);
  const cancelRef = useRef<(() => void) | null>(null);
  // Monotonic bubble-id counter. Seeded from Date.now() so it starts well
  // above the small turn-number ids used for history bubbles (id: h.turn).
  const bubbleIdRef = useRef<number>(Date.now());
  const nextBubbleId = () => (bubbleIdRef.current += 1);
  const scrollRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  // All bubble-resident object URLs — revoked on unmount so long
  // image-heavy sessions don't leak browser memory for preview blobs.
  const trackedUrlsRef = useRef<Set<string>>(new Set());
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // Pipe streaming state up so the avatar speaks during chunks
  useEffect(() => {
    onSpeakingChange?.(streaming);
  }, [streaming, onSpeakingChange]);

  // Snapshot the active session on unmount/app unload — non-destructive:
  // the replay buffer is preserved on disc so recovery can re-extract if
  // the process is interrupted. Sessions are created lazily on first send —
  // opening the app should not create empty bridge sessions that then linger
  // after quit/reload.
  useEffect(() => {
    const snapshotCurrentSession = (keepalive = false) => {
      const sid = sessionRef.current;
      sessionRef.current = null;
      if (sid) {
        void snapshotSession(persona, sid, { keepalive })
          .then((r) => {
            if (!keepalive && mountedRef.current) {
              // A 200 can still mean nothing was saved yet: the bridge answers `deferred` (login expired, bridge stopping) or
              // `busy` (another extraction of the session is running) with the buffer kept, and `errors > 0` when the pass failed
              // or hit its backoff window. Clear the warning only on a real success.
              const notSaved = Boolean(r?.deferred || r?.busy) || (r?.errors ?? 0) > 0;
              setMemorySaveWarning(
                notSaved
                  ? "Memory snapshot pending for the previous chat: it will be saved when the memory service is available."
                  : null,
              );
            }
          })
          .catch((e) => {
            // Page unload remains best-effort. Only a cleanup that runs while the
            // panel stays mounted can show this warning; App.tsx remounts the panel
            // on a persona change (it rebuilds Ready through starting-bridge), so
            // today this is a guard for a future in-place persona switch.
            if (!keepalive && mountedRef.current) {
              setMemorySaveWarning(
                `Memory snapshot pending for the previous chat: ${errString(e)}`,
              );
            }
          });
      }
    };
    const onBeforeUnload = () => snapshotCurrentSession(true);
    window.addEventListener("beforeunload", onBeforeUnload);
    return () => {
      window.removeEventListener("beforeunload", onBeforeUnload);
      cancelRef.current?.();
      snapshotCurrentSession();
      // Free any object URLs we still hold for bubble thumbnails so
      // the renderer doesn't keep blob bytes pinned across unmount.
      for (const url of trackedUrlsRef.current) URL.revokeObjectURL(url);
      trackedUrlsRef.current.clear();
    };
  }, [persona]);

  // ── Mount-time history hydration (Phase 3B, v0.0.15-alpha.2) ──────────
  // When the user reopens the app, the bridge's session JSONL is still on
  // disc and /sessions/active will hand back the previous sid. Replay the
  // turn log so the conversation doesn't appear to have evaporated. Lazy
  // session creation (deferred until first send) stays the default when
  // no active session exists — we don't eagerly mint an empty one.
  //
  // Race note (#523): /sessions/active can take minutes when it rolls a stale
  // session over (it extracts the whole stale buffer first), so the user may
  // send before this call returns. The send path asks /sessions/active itself,
  // joins the same rollover on the bridge and sets sessionRef. When this call
  // then resolves it must not undo that: it sets sessionRef only while it is
  // still unset, and hydrates only an empty message list (a send already in the
  // list keeps the list; that session's earlier history then shows on the next
  // load). The cancelled guard ensures a late resolution after persona switch /
  // unmount doesn't clobber the new panel's empty state.
  useEffect(() => {
    let cancelled = false;
    void (async () => {
      let sid: string | null;
      try {
        sid = await fetchActiveSession(persona);
      } catch {
        // Bridge can't tell us — treat as fresh session, no hydration.
        return;
      }
      if (cancelled || !sid) return;
      if (!sessionRef.current) sessionRef.current = sid;
      try {
        const { messages: history } = await fetchChatHistory(persona, sid, 200);
        if (cancelled) return;
        setMessages((prev) =>
          prev.length
            ? prev
            : history.map((h) => ({
                id: h.turn,
                from: h.role === "assistant" ? "nell" : "hana",
                text: h.content,
                time: h.ts
                  ? new Date(h.ts).toLocaleTimeString("en", {
                      hour: "numeric",
                      minute: "2-digit",
                    })
                  : "",
              })),
        );
      } catch {
        // Non-fatal: empty messages array is the legitimate fresh-session
        // UX. A bridge that briefly 5xxs on /chat/history just renders an
        // empty panel; the next send still works.
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [persona]);

  // Whether the newest message should stay in view: until the user scrolls up, and again once they are back at the end.
  const followsEndRef = useRef(true);

  // Auto-scroll on new message or chunk
  useEffect(() => {
    followsEndRef.current = true;
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [messages, streaming]);

  // The messages box changes height when something appears above the chat, or a card or staged file inside it (#945).
  useEffect(() => {
    const el = scrollRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    let lastTop = el.scrollTop;
    const onScroll = () => {
      if (el.scrollHeight - el.clientHeight - el.scrollTop < 8) followsEndRef.current = true;
      else if (el.scrollTop < lastTop) followsEndRef.current = false;
      lastTop = el.scrollTop;
    };
    const observer = new ResizeObserver(() => {
      if (followsEndRef.current) el.scrollTop = el.scrollHeight;
    });
    el.addEventListener("scroll", onScroll);
    observer.observe(el);
    return () => {
      el.removeEventListener("scroll", onScroll);
      observer.disconnect();
    };
  }, []);

  // ── Bridge /events subscription — initiate_delivered banners ───────────
  // When an injected stream is provided (tests), use it as-is. Otherwise
  // open a real /events WebSocket scoped to this persona. The subscription
  // adds an active banner per initiate_delivered event; the banner itself
  // calls onMounted after 2s on-screen (read receipt), and onDismiss /
  // onReply on user action.
  useEffect(() => {
    let owned: { close: () => void } | null = null;
    let stream: EventStream;
    if (eventStream) {
      stream = eventStream;
    } else {
      const opened = subscribeToBridgeEvents(persona);
      owned = opened;
      stream = opened;
    }
    const unsubscribe = stream.subscribe((event) => {
      if (event.type !== "initiate_delivered") return;
      const auditId = event.audit_id;
      const body = event.body;
      if (typeof auditId !== "string" || typeof body !== "string") return;

      // Branch: voice_edit_proposal → inline VoiceEditPanel; all others → InitiateBanner.
      if (event.kind === "voice_edit_proposal") {
        addVoiceEdits([voiceEditProposal(auditId, body, event)]);
        return;
      }

      const urgency = event.urgency === "notify" ? "notify" : "quiet";
      const state =
        typeof event.state === "string"
          ? (event.state as InitiateMessage["state"])
          : "delivered";
      const timestamp =
        typeof event.timestamp === "string" ? event.timestamp : new Date().toISOString();
      setActiveBanners((prev) =>
        prev.some((b) => b.auditId === auditId)
          ? prev
          : [...prev, { auditId, body, urgency, state, timestamp }],
      );
      // show_initiate_notification is registered (Task 27 done). tryInvoke
      // still provides a silent catch for forward-compat safety.
      if (urgency === "notify") {
        void tryInvoke("show_initiate_notification", { title: capitalize(persona), body });
      }
    });
    return () => {
      unsubscribe();
      owned?.close();
    };
  }, [persona, eventStream]);

  async function postInitiateState(auditId: string, newState: string): Promise<void> {
    // Best-effort: a network failure here just means the audit row stays
    // in its previous state until the next user action. We don't want to
    // surface an error to the user for an ambient receipt.
    try {
      const creds = await getBridgeCredentials(persona);
      const headers: Record<string, string> = { "Content-Type": "application/json" };
      if (creds.authToken) headers.Authorization = `Bearer ${creds.authToken}`;
      await fetch(`${creds.url}/initiate/state`, {
        method: "POST",
        headers,
        body: JSON.stringify({ audit_id: auditId, new_state: newState }),
      });
    } catch {
      // Silent — see comment above.
    }
  }

  const onBannerMounted = (auditId: string) => {
    if (readPostedRef.current.has(auditId)) return;
    readPostedRef.current.add(auditId);
    void postInitiateState(auditId, "read");
  };
  const onBannerDismiss = (auditId: string) => {
    void postInitiateState(auditId, "dismissed");
    doneCardsRef.current.add(auditId);
    setActiveBanners((prev) => prev.filter((b) => b.auditId !== auditId));
  };

  // Paste-from-clipboard: when an image is on the clipboard and the
  // user pastes inside the textarea, stage it instead of dumping the
  // base64 string into the input. Mirrors how Slack / Discord handle
  // Cmd-V'd screenshots.
  useEffect(() => {
    function onPaste(e: ClipboardEvent) {
      if (!e.clipboardData) return;
      const files: File[] = [];
      for (const item of e.clipboardData.items) {
        if (item.kind !== "file") continue;
        const file = item.getAsFile();
        if (file) files.push(file);
      }
      // Same accept list as the picker and drag-drop (#268). Only take over
      // the paste when at least one file passes, so plain text still pastes.
      if (files.some((f) => isAcceptedType(f.type, f.name))) {
        e.preventDefault();
        stageFiles(files);
      }
    }
    const ta = textareaRef.current;
    ta?.addEventListener("paste", onPaste);
    return () => ta?.removeEventListener("paste", onPaste);
    // stageFiles reads staging state through stagedRef, so binding once is safe.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  /** Why a file cannot be staged, or null when it can. Check order (#268):
   *  type, then size, then the cap; the first failing check's message wins. */
  function stagingFailure(file: File): string | null {
    if (!isAcceptedType(file.type, file.name)) {
      return `Unsupported file type: ${file.type || file.name}.`;
    }
    const tooLarge = uploadTooLargeMessage(file.size, uploadMaxRef.current);
    if (tooLarge) return tooLarge;
    if (stagedRef.current.length >= MAX_STAGED_FILES) {
      return `Up to ${MAX_STAGED_FILES} files per message.`;
    }
    return null;
  }

  // Single staging entry for the picker, drag-drop and paste (#268, #270).
  // Every file that passes is staged in order; the first failure in the
  // batch is the one shown, later failures in the same batch are not.
  function stageFiles(files: File[]) {
    let firstFailure: string | null = null;
    for (const file of files) {
      const failure = stagingFailure(file);
      if (failure) {
        if (firstFailure === null) firstFailure = failure;
        continue;
      }
      const previewUrl = URL.createObjectURL(file);
      // F-007 (v0.0.7 audit, polish): track the preview URL the moment it's
      // created — not when the message is sent. The unmount sweep iterates
      // trackedUrlsRef, so a staged-but-unsent row is still freed.
      trackedUrlsRef.current.add(previewUrl);
      updateStaged((prev) => [
        ...prev,
        {
          previewUrl,
          fileName: file.name,
          sha: "",
          kind: file.type.startsWith("image/") ? "image" : "file",
          status: "uploading",
        },
      ]);
      void uploadStaged(previewUrl, file);
    }
    setErrorSafe(firstFailure);
  }

  async function uploadStaged(previewUrl: string, file: File) {
    try {
      const result = await uploadImage(persona, file);
      updateStaged((prev) =>
        prev.map((f) =>
          f.previewUrl === previewUrl
            ? {
                ...f,
                sha: result.sha,
                kind: result.kind,
                mediaType: result.media_type,
                status: "ready",
              }
            : f,
        ),
      );
    } catch (e) {
      updateStaged((prev) =>
        prev.map((f) =>
          f.previewUrl === previewUrl
            ? { ...f, status: "error", error: errString(e) }
            : f,
        ),
      );
    }
  }

  function removeStaged(previewUrl: string) {
    // A given-back image (#301) is also on the failed message's bubble: leave its
    // URL for the unmount sweep (trackedUrlsRef) instead of breaking that thumbnail.
    if (!messages.some((m) => m.imageThumb === previewUrl)) URL.revokeObjectURL(previewUrl);
    updateStaged((prev) => prev.filter((f) => f.previewUrl !== previewUrl));
  }

  function insertEmoji(emoji: string) {
    const ta = textareaRef.current;
    if (!ta) {
      setComposerText(inputNowRef.current + emoji);
      return;
    }
    const start = ta.selectionStart ?? input.length;
    const end = ta.selectionEnd ?? input.length;
    const next = input.slice(0, start) + emoji + input.slice(end);
    setComposerText(next);
    // Restore caret after the inserted emoji on next paint.
    requestAnimationFrame(() => {
      ta.focus();
      const pos = start + emoji.length;
      ta.setSelectionRange(pos, pos);
    });
  }

  // ── Shared stream core ────────────────────────────────────────────────────
  // Both the main composer and the card-reply path funnel through here.
  // opts.prepend: extra Message[] to insert before the hana user bubble
  //   (used by onCardSendReply to prepend the reach-out body bubble).
  // opts.replyToAuditId: threaded to streamChat so the server records
  //   replied_explicit atomically with the chat turn (Bundle A #4).
  // opts.sharedFiles: forwarded to streamChat for file/image sends.
  // opts.text: the outbound message text.
  // opts.imageThumb: thumbnail URL for the user bubble (image sends).
  // opts.onFailed: called once if the turn fails (not on a user stop), so the
  //   caller can give back what the user wrote (#301).
  async function streamTurn(opts: {
    text: string;
    replyToAuditId?: string;
    sharedFiles?: SharedFileRef[];
    imageThumb?: string;
    prepend?: Message[];
    onFailed?: () => void;
    onRolledBack?: () => void;
  }): Promise<void> {
    const { text: outboundText, replyToAuditId, sharedFiles, imageThumb, prepend = [], onFailed, onRolledBack } = opts;

    const userMsg: Message = {
      id: nextBubbleId(),
      from: "hana",
      text: outboundText,
      time: formatTime(),
      imageThumb,
    };
    // The bubble holds onto the previewUrl until unmount — track it so
    // the unmount cleanup revokes it. Don't revoke here.
    if (userMsg.imageThumb) trackedUrlsRef.current.add(userMsg.imageThumb);

    // Session resolve: reattach or create.
    let sessionId = sessionRef.current;
    const resolving = !sessionId;
    if (!sessionId) {
      // #523: the lookup below can take minutes during a launch rollover, so the message is shown now,
      // pending, and no other send starts until the session is known.
      setMessages((m) => [...m, ...prepend, { ...userMsg, pending: true }]);
      setResolvingSession(true);
      // Phase B sticky-session reattach (F-201): if the bridge has a
      // recent session for this persona (younger than the finalise
      // threshold), pick up where we left off instead of creating a
      // fresh one. A transient /sessions/active failure (network flake,
      // older bridge build without the endpoint) shouldn't block the
      // send — we just fall through to newSession.
      try {
        sessionId = await fetchActiveSession(persona);
      } catch {
        sessionId = null;
      }
      if (!sessionId) {
        try {
          sessionId = await newSession(persona);
        } catch (e) {
          // Nothing was sent: take back the pending bubble and any reach-out bubble shown with it, and give everything back
          // where it came from (onFailed: the composer's text; onRolledBack: a card reply's banner and its reply text), so
          // nothing the user saw or typed vanishes.
          const shown = new Set([userMsg.id, ...prepend.map((b) => b.id)]);
          setMessages((m) => m.filter((b) => !shown.has(b.id)));
          setResolvingSession(false);
          setErrorSafe(`Bridge unreachable: ${errString(e)}`);
          onRolledBack?.();
          onFailed?.();
          return;
        }
      }
      sessionRef.current = sessionId;
      setResolvingSession(false);
    }

    const replyId = nextBubbleId();
    const replyStub: Message = {
      id: replyId,
      from: "nell",
      text: "",
      time: formatTime(),
      streaming: true,
    };

    setMessages((m) =>
      resolving
        ? [...m.map((b) => (b.id === userMsg.id ? { ...b, pending: false } : b)), replyStub]
        : [...m, ...prepend, userMsg, replyStub],
    );
    setStreaming(true);

    // Every failed end of this turn: the error, a visible failure marker in place
    // of the empty reply stub (audit 2026-05-07 P2-10: the transcript must match
    // what was actually said), and the caller's onFailed (#301).
    const failTurn = (errMsg: string) => {
      setErrorSafe(errMsg);
      setStreaming(false);
      setMessages((m) =>
        m.map((b) =>
          b.id === replyId
            ? {
                ...b,
                text: `(${capitalize(persona)} couldn't answer — see the error below.)`,
                streaming: false,
                time: formatTime(),
              }
            : b,
        ),
      );
      onFailed?.();
    };
    setErrorSafe(null);
    setMemorySaveWarning(null);

    // Wraps the streamChat call so we can rerun it with a fresh
    // session on ``session_not_found`` (the bridge dropped the
    // session — usually after KeepAlive restart, idle shutdown, or
    // a launchctl kickstart). One retry is enough; a second
    // failure is real.
    const runStream = async (sid: string, isRetry: boolean): Promise<void> => {
      cancelRef.current = await streamChat(
        persona,
        sid,
        outboundText,
        {
          onChunk: (chunkText) => {
            setMessages((m) =>
              m.map((msg) =>
                msg.id === replyId ? { ...msg, text: msg.text + chunkText } : msg,
              ),
            );
          },
          onDone: () => {
            setMessages((m) =>
              m.map((msg) =>
                msg.id === replyId
                  ? { ...msg, streaming: false, time: formatTime() }
                  : msg,
              ),
            );
            setStreaming(false);
            cancelRef.current = null;
          },
          onError: (msg) => {
            // Self-healing path: the bridge forgot our session
            // (KeepAlive restart, idle shutdown, kickstart), so the
            // sessionRef cached here is stale. Clear it, ask the
            // bridge for a fresh session, and replay this turn.
            // Cap at one retry — a second session_not_found is real.
            const isSessionGone =
              !isRetry && /session_not_found/i.test(msg);
            if (isSessionGone) {
              cancelRef.current = null;
              sessionRef.current = null;
              void (async () => {
                try {
                  const fresh = await newSession(persona);
                  sessionRef.current = fresh;
                  await runStream(fresh, /* isRetry */ true);
                } catch (e) {
                  failTurn(`Bridge unreachable: ${errString(e)}`);
                }
              })();
              return;
            }
            cancelRef.current = null;
            failTurn(msg);
          },
        },
        (() => {
          const streamOpts: { sharedFiles?: SharedFileRef[]; replyToAuditId?: string } = {};
          if (sharedFiles?.length) streamOpts.sharedFiles = sharedFiles;
          if (replyToAuditId) streamOpts.replyToAuditId = replyToAuditId;
          return Object.keys(streamOpts).length > 0 ? streamOpts : undefined;
        })(),
      );
    };

    try {
      await runStream(sessionId, /* isRetry */ false);
    } catch (e) {
      // Same defense for synchronous failures before streamChat returns.
      failTurn(errString(e));
    }
  }

  // Main composer submit — validates input, clears UI state, calls streamTurn.
  async function send() {
    const text = input.trim();
    const ready = stagedFiles.filter((f) => f.status === "ready" && !!f.sha);
    if ((!text && ready.length === 0) || streaming || resolvingSession) return;
    if (stagedFiles.some((f) => f.status === "uploading")) return;
    // Default text when nothing is typed (#268, #270): one image, one file,
    // or several of any kind. Persona-facing; wording is the owner's call.
    let outboundText = text;
    if (!outboundText) {
      if (ready.length >= 2) outboundText = "Here are a few files, have a look.";
      else if (ready[0]?.kind === "image") outboundText = "Please look at this image.";
      else outboundText = "Please look at this file.";
    }
    // The bubble keeps a single thumbnail: the first ready image, if any.
    const imageThumb = ready.find((f) => f.kind === "image")?.previewUrl;
    // Send every ready upload as shared_files references on the normal turn
    // (the bridge resolves each to a path the model reads) — NOT the old
    // image_shas transport payload. Failed rows are never sent.
    const sharedFiles: SharedFileRef[] | undefined =
      ready.length > 0
        ? ready.map((f) => ({
            kind: f.kind,
            sha: f.sha,
            media_type: f.mediaType,
            filename: f.fileName,
          }))
        : undefined;

    updateStaged(() => []);
    setEmojiOpen(false);
    setComposerText("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }

    await streamTurn({
      text: outboundText,
      sharedFiles,
      imageThumb,
      // #301: a failed turn gives back what was written — the typed text (not
      // the default "look at this" line) and the attached files — unless the
      // user has already started on something else. Card replies keep their own
      // box and never land here.
      onFailed: () => {
        if (inputNowRef.current.trim() !== "" || stagedRef.current.length > 0) return;
        setComposerText(text);
        updateStaged(() => ready);
        requestAnimationFrame(() => fitComposer(textareaRef.current));
      },
    });
  }

  // Card-reply handler — called by InitiateBanner's onSendReply prop.
  // Prepends the reach-out body as a ✶-marked nell bubble, then sends
  // the reply through streamTurn with replyToAuditId threaded.
  const onCardSendReply = (auditId: string, text: string) => {
    if (streaming || resolvingSession || !text.trim()) return;   // don't double-stream; don't send empty
    const banner = activeBanners.find((b) => b.auditId === auditId);
    doneCardsRef.current.add(auditId); // the next /persona/state must not bring the card back while its reply is on the way
    setActiveBanners((prev) => prev.filter((b) => b.auditId !== auditId));
    const prepend: Message[] = banner
      ? [{ id: nextBubbleId(), from: "nell", text: banner.body, time: formatTime(), reachedOut: true }]
      : [];
    // fire-and-forget: streamTurn owns its own error surfacing (failure bubble + setErrorSafe)
    void streamTurn({
      text,
      replyToAuditId: auditId,
      prepend,
      // #523: no session could be had, so nothing was sent: the banner comes back with the reply the user typed.
      onRolledBack: () => {
        if (!banner) return;
        setBannerDrafts((d) => ({ ...d, [auditId]: { text, n: (d[auditId]?.n ?? 0) + 1 } }));
        setActiveBanners((prev) => (prev.some((b) => b.auditId === auditId) ? prev : [...prev, banner]));
      },
    });
  };

  function stopStreaming() {
    cancelRef.current?.();
    cancelRef.current = null;
    setStreaming(false);
    setMessages((m) =>
      m.map((msg) =>
        msg.streaming
          ? { ...msg, text: msg.text || "(stopped)", streaming: false, time: formatTime() }
          : msg,
      ),
    );
  }

  function onKey(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  }

  const [dragOver, setDragOver] = useState(false);

  function onDragOver(e: React.DragEvent<HTMLDivElement>) {
    if (streaming) return;
    // Items carry no filename during dragover, so an empty type (a .md or
    // .txt on some platforms) cannot be judged yet; let the drop decide.
    if (Array.from(e.dataTransfer.items).some(
      (i) => i.kind === "file" && (i.type === "" || isAcceptedType(i.type, "")),
    )) {
      e.preventDefault();
      e.dataTransfer.dropEffect = "copy";
      setDragOver(true);
    }
  }

  function onDragLeave(_e: React.DragEvent<HTMLDivElement>) {
    setDragOver(false);
  }

  function onDrop(e: React.DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragOver(false);
    if (streaming) return;
    stageFiles(Array.from(e.dataTransfer.files));
  }

  const hasReadyFile = stagedFiles.some((f) => f.status === "ready" && !!f.sha);
  const anyUploading = stagedFiles.some((f) => f.status === "uploading");
  const sendDisabled = resolvingSession || (!streaming && ((!input.trim() && !hasReadyFile) || anyUploading));

  return (
    <div
      className="chat-panel glass"
      style={{
        position: "relative",
        width: "398px",
        height: "566px",
        borderRadius: 26,
        boxShadow: "var(--shadow)",
        background: "rgba(36,26,29,0.75)",
        outline: dragOver ? "2px dashed var(--accent)" : "none",
        outlineOffset: 4,
        transition: "outline 0.15s ease",
        overflow: "hidden",
      }}
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
    >
      <ChatHeader persona={persona} mode={mode} />
      <div
        ref={scrollRef}
        data-testid="chat-messages"
        style={{
          flex: "1 1 72px",
          minHeight: "0",
          overflowY: "auto",
          padding: "16px 16px 10px",
          display: "flex",
          flexDirection: "column",
        }}
      >
        {messages.map((m, i) => (
          <Bubble
            key={m.id}
            msg={m}
            prevFrom={i > 0 ? messages[i - 1].from : null}
            nextFrom={i < messages.length - 1 ? messages[i + 1].from : null}
          />
        ))}
        {error && (
          <div style={{ fontSize: 11, color: "var(--crimson)", padding: "6px 4px" }}>
            {friendlyChatError(error)}
          </div>
        )}
        {memorySaveWarning && (
          <div style={{ fontSize: 11, color: "var(--lacquer)", padding: "6px 4px" }}>
            {memorySaveWarning}
          </div>
        )}
        {recovering && (
          <div
            data-testid="recovery-banner"
            role="status"
            style={{
              fontSize: 11,
              color: "var(--text-mute)",
              padding: "6px 4px",
              fontStyle: "italic",
            }}
          >
            Reconnecting your previous chat — give it a moment.
          </div>
        )}
        {feltTimeRecovered && (
          <div
            data-testid="felt-time-recovery-banner"
            role="status"
            style={{
              fontSize: 11,
              color: "var(--text-mute)",
              padding: "6px 4px",
              fontStyle: "italic",
            }}
          >
            Felt time recovered from logs.
          </div>
        )}
      </div>
      {(activeBanners.length > 0 || activeVoiceEdits.length > 0) && (
        <div
          data-testid="chat-cards"
          // #532: the cards can shrink to their cap and scroll, so a long one never pushes the input row out of the
          // fixed-height panel. Half the panel leaves the messages room to stay readable.
          style={{
            flex: "0 1 auto",
            minHeight: 0,
            maxHeight: "50%",
            overflowY: "auto",
            display: "flex",
            flexDirection: "column",
            gap: 6,
            padding: "0 16px 8px",
          }}
        >
          {activeBanners.length > 0 && (
            <div data-testid="initiate-banner-list" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {activeBanners.map((b) => (
                <InitiateBanner
                  key={`${b.auditId}:${bannerDrafts[b.auditId]?.n ?? 0}`}
                  message={b}
                  companionName={capitalize(persona)}
                  onSendReply={onCardSendReply}
                  onDismiss={onBannerDismiss}
                  onMounted={onBannerMounted}
                  isStreaming={streaming}
                  initialDraft={bannerDrafts[b.auditId]?.text}
                />
              ))}
            </div>
          )}
          {activeVoiceEdits.map((p) => (
            <VoiceEditPanel
              key={p.auditId}
              proposal={p}
              persona={persona}
              onAccept={(id, withEdits) =>
                acceptVoiceEdit(persona, id, withEdits)
                  .then((res) => {
                    if (res.ok) return closeVoiceEdit(id);
                    setActiveVoiceEdits((prev) =>
                      prev.map((v) => (v.auditId === id ? { ...v, cannotApply: res.cannotApply } : v)),
                    );
                  })
                  .catch((e) => {
                    console.error("voice-edit accept failed", e);
                    throw e; // the panel tells the user
                  })
              }
              onReject={(id) =>
                rejectVoiceEdit(persona, id)
                  .then(() => closeVoiceEdit(id))
                  .catch((e) => {
                    console.error("voice-edit reject failed", e);
                    throw e;
                  })
              }
            />
          ))}
        </div>
      )}
      {stagedFiles.length > 0 && (
        <div
          data-testid="staged-files"
          style={{ flex: "0 1 auto", minHeight: 0, overflowY: "auto", padding: "0 16px" }}
        >
          {stagedFiles.map((f) => (
            <StagedFileRow
              key={f.previewUrl}
              staged={f}
              onRemove={() => removeStaged(f.previewUrl)}
            />
          ))}
        </div>
      )}
      <div
        style={{
          flexShrink: 0,
          display: "flex",
          gap: 9,
          alignItems: "flex-end",
          position: "relative",
          padding: "12px 14px 14px",
          borderTop: "1px solid var(--hairline)",
        }}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept={ACCEPTED_FILE_TYPES}
          multiple
          onChange={(e) => {
            stageFiles(Array.from(e.target.files ?? []));
            e.target.value = ""; // allow re-selecting same file later
          }}
          style={{ display: "none" }}
        />
        <IconButton
          aria-label="send file"
          title="send file"
          onClick={() => fileInputRef.current?.click()}
          disabled={streaming || stagedFiles.length >= MAX_STAGED_FILES}
        >
          <PaperclipIcon />
        </IconButton>
        <IconButton
          aria-label="insert emoji"
          title="insert emoji"
          onClick={() => setEmojiOpen((v) => !v)}
          active={emojiOpen}
          disabled={streaming}
        >
          <EmojiIcon />
        </IconButton>
        {emojiOpen && (
          <EmojiPicker
            onPick={(c) => {
              insertEmoji(c);
              // Keep the picker open so quick multi-emoji bursts don't
              // require re-clicking. ESC / outside-click closes it.
            }}
            onClose={() => setEmojiOpen(false)}
          />
        )}
        <div
          style={{
            flex: 1,
            display: "flex",
            alignItems: "center",
            background: "var(--field)",
            border: "1px solid var(--hairline)",
            // 20, not 999: a single-line row (~38px tall) still renders as a
            // pill, but a grown multi-line draft stays a rounded rect instead
            // of a stadium whose curve swallows the text (live report).
            borderRadius: 20,
            padding: "10px 17px",
          }}
        >
          <textarea
            ref={textareaRef}
            value={input}
            onChange={(e) => setComposerText(e.target.value)}
            onKeyDown={onKey}
            onInput={(e) => fitComposer(e.currentTarget)}
            placeholder={`Write to ${capitalize(persona)}…`}
            className="chat-input"
            style={{
              flex: 1,
              background: "transparent",
              border: "none",
              padding: 0,
              color: "var(--text)",
              fontFamily: "var(--font-ui)",
              fontSize: 13.5,
              resize: "none",
              minHeight: 18,
              overflowY: "auto",
              outline: "none",
            }}
          />
        </div>
        <button
          onClick={streaming ? stopStreaming : send}
          disabled={sendDisabled}
          style={{
            flexShrink: 0,
            width: 36,
            height: 36,
            borderRadius: "50%",
            display: "inline-flex",
            alignItems: "center",
            justifyContent: "center",
            background: "var(--accent)",
            color: "#ffffff",
            fontSize: 16,
            boxShadow: sendDisabled
              ? "none"
              : "0 6px 16px color-mix(in srgb, var(--accent) 45%, transparent)",
            opacity: sendDisabled ? 0.45 : 1,
            transition: "opacity 0.2s, box-shadow 0.2s",
          }}
          aria-label={streaming ? "stop response" : "send"}
        >
          {streaming ? "×" : "↑"}
        </button>
      </div>
    </div>
  );
}

// ──────────────────────────────────────────────────────────────────────────
// ChatHeader — purely presentational card-top block (DESIGN-SPEC §6).
// The avatar thumb is a static small render, not state-driven — the real
// expressive avatar lives in NellAvatar next to the presence column.
// ──────────────────────────────────────────────────────────────────────────

// Colors: live = DESIGN-SPEC §1 "Success text" (#7fc9a0) / live-dot bg
// formula. bridge_down/offline = DESIGN-SPEC §1 "Error / invalid"
// (--crimson, #e07a6a) — the same token InitiateBanner-adjacent error
// text uses elsewhere in ChatPanel. provider_down = the existing app
// amber (App.tsx GlobalStatusDot "warn" palette, rgb(216,154,88)) — the
// redesign's token table doesn't define a distinct amber, so this reuses
// the app's one existing amber rather than inventing a new hex.
const MODE_PILL: Record<
  NonNullable<Props["mode"]>,
  { label: string; color: string; bg: string }
> = {
  live: { label: "● live", color: "#7fc9a0", bg: "rgba(79,168,118,0.14)" },
  provider_down: { label: "● provider down", color: "rgb(216,154,88)", bg: "rgba(216,154,88,0.14)" },
  bridge_down: { label: "● bridge down", color: "var(--crimson)", bg: "rgba(224,122,106,0.14)" },
  offline: { label: "● offline", color: "var(--crimson)", bg: "rgba(224,122,106,0.14)" },
};

function ChatHeader({ persona, mode }: { persona: string; mode: NonNullable<Props["mode"]> }) {
  const pill = MODE_PILL[mode] ?? MODE_PILL.live;
  return (
    <div
      style={{
        flexShrink: 0,
        display: "flex",
        alignItems: "center",
        gap: 10,
        padding: "12px 18px",
        borderBottom: "1px solid var(--hairline)",
        background: "rgba(255,255,255,0.03)",
      }}
    >
      <div
        style={{
          width: 34,
          height: 34,
          borderRadius: "50%",
          background: "#241a1c",
          flexShrink: 0,
          overflow: "hidden",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
        }}
      >
        <img
          src={resolveFrameUrl("smile", "base")}
          alt=""
          style={{ width: "100%", height: "100%", objectFit: "cover" }}
        />
      </div>
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ fontSize: 14, fontWeight: 600, color: "var(--text)" }}>
          {capitalize(persona)}
        </div>
        <div style={{ fontSize: 10.5, color: "var(--text-mute)" }}>Kindled · local-only</div>
      </div>
      <div
        style={{
          fontSize: 11,
          fontWeight: 600,
          color: pill.color,
          background: pill.bg,
          padding: "4px 10px",
          borderRadius: 999,
          flexShrink: 0,
          whiteSpace: "nowrap",
        }}
      >
        {pill.label}
      </div>
    </div>
  );
}

// ──────────────────────────────────────────────────────────────────────────
// Sub-components — paperclip, emoji picker, staged-image row
// ──────────────────────────────────────────────────────────────────────────

function IconButton({
  children,
  active,
  ...rest
}: React.ButtonHTMLAttributes<HTMLButtonElement> & { active?: boolean }) {
  return (
    <button
      {...rest}
      style={{
        background: active ? "var(--accent-dim)" : "transparent",
        border: "1px solid var(--border-dk)",
        borderRadius: 6,
        width: 32,
        height: 32,
        display: "inline-flex",
        alignItems: "center",
        justifyContent: "center",
        color: "var(--text-mid)",
        cursor: rest.disabled ? "default" : "pointer",
        opacity: rest.disabled ? 0.35 : 1,
        transition: "background 0.15s, opacity 0.15s",
        flexShrink: 0,
      }}
    >
      {children}
    </button>
  );
}

function PaperclipIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor"
         strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M21.44 11.05l-9.19 9.19a6 6 0 01-8.49-8.49l9.19-9.19a4 4 0 015.66 5.66l-9.2 9.19a2 2 0 01-2.83-2.83l8.49-8.48" />
    </svg>
  );
}

function EmojiIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor"
         strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <circle cx="12" cy="12" r="10" />
      <path d="M8 14s1.5 2 4 2 4-2 4-2" />
      <line x1="9" y1="9" x2="9.01" y2="9" />
      <line x1="15" y1="9" x2="15.01" y2="9" />
    </svg>
  );
}

function EmojiPicker({
  onPick,
  onClose,
}: {
  onPick: (c: string) => void;
  onClose: () => void;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    function onDoc(e: MouseEvent) {
      if (!containerRef.current?.contains(e.target as Node)) onClose();
    }
    function onKey(e: KeyboardEvent) {
      if (e.key === "Escape") onClose();
    }
    // Defer attach by one tick so the click that opened us doesn't
    // immediately match outside-click and close again.
    const t = setTimeout(() => {
      document.addEventListener("mousedown", onDoc);
      document.addEventListener("keydown", onKey);
    }, 0);
    return () => {
      clearTimeout(t);
      document.removeEventListener("mousedown", onDoc);
      document.removeEventListener("keydown", onKey);
    };
  }, [onClose]);

  return (
    <div
      ref={containerRef}
      style={{
        position: "absolute",
        bottom: 40,
        left: 0,
        background: "rgba(26, 18, 18, 0.97)",
        border: "1px solid var(--border-dk)",
        borderRadius: 8,
        padding: 8,
        width: 232,
        maxHeight: 220,
        overflowY: "auto",
        boxShadow: "0 4px 14px rgba(0,0,0,0.3)",
        zIndex: 10,
        animation: "msg-in 0.18s ease",
      }}
    >
      {EMOJI_GROUPS.map((group) => (
        <div key={group.label} style={{ marginBottom: 8 }}>
          <div
            style={{
              fontSize: 9,
              letterSpacing: "0.08em",
              textTransform: "uppercase",
              color: "var(--mauve)",
              fontFamily: "var(--font-disp)",
              marginBottom: 4,
            }}
          >
            {group.label}
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(8, 1fr)", gap: 2 }}>
            {group.chars.map((c, i) => (
              <button
                key={`${group.label}-${i}`}
                onClick={() => onPick(c)}
                title={c}
                style={{
                  background: "transparent",
                  border: "none",
                  fontSize: 16,
                  padding: "3px 0",
                  cursor: "pointer",
                  borderRadius: 4,
                  transition: "background 0.1s",
                }}
                onMouseEnter={(e) =>
                  (e.currentTarget.style.background = "var(--accent-dim)")
                }
                onMouseLeave={(e) => (e.currentTarget.style.background = "transparent")}
              >
                {c}
              </button>
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}

function FileGlyph({ name }: { name: string }) {
  // Generic document glyph for a staged non-image row (#268).
  return (
    <svg
      role="img"
      aria-label={`file ${name}`}
      width="36"
      height="36"
      viewBox="0 0 36 36"
      style={{ flexShrink: 0, borderRadius: 4, background: "rgba(255,255,255,0.06)" }}
    >
      <path
        d="M11 6h9l6 6v18a1 1 0 0 1-1 1H11a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1z"
        fill="none"
        stroke="var(--mauve)"
        strokeWidth="1.5"
      />
      <path d="M20 6v6h6" fill="none" stroke="var(--mauve)" strokeWidth="1.5" />
      <path d="M14 18h8M14 22h8M14 26h5" stroke="var(--linen)" strokeWidth="1.2" opacity="0.7" />
    </svg>
  );
}

function StagedFileRow({
  staged,
  onRemove,
}: {
  staged: StagedFile;
  onRemove: () => void;
}) {
  return (
    <div
      style={{
        marginTop: 8,
        padding: "6px 8px",
        background: "rgba(26, 18, 18, 0.45)",
        border: "1px solid var(--border-dk)",
        borderRadius: 6,
        display: "flex",
        gap: 8,
        alignItems: "center",
        animation: "msg-in 0.22s ease",
      }}
    >
      {staged.kind === "image" ? (
        <img
          src={staged.previewUrl}
          alt={staged.fileName}
          style={{ width: 36, height: 36, objectFit: "cover", borderRadius: 4 }}
        />
      ) : (
        <FileGlyph name={staged.fileName} />
      )}
      <div style={{ flex: 1, fontSize: 11, color: "var(--linen)", overflow: "hidden" }}>
        <div
          style={{
            whiteSpace: "nowrap",
            overflow: "hidden",
            textOverflow: "ellipsis",
            opacity: 0.85,
          }}
        >
          {staged.fileName}
        </div>
        <div style={{ fontSize: 9, color: "var(--mauve)", marginTop: 2, letterSpacing: "0.04em" }}>
          {staged.status === "uploading" && "uploading…"}
          {staged.status === "ready" && `staged · ${staged.sha.slice(0, 8)}`}
          {staged.status === "error" && `failed: ${staged.error ?? ""}`}
        </div>
      </div>
      <button
        onClick={onRemove}
        aria-label="remove file"
        title="remove"
        style={{
          background: "transparent",
          border: "none",
          color: "var(--mauve)",
          cursor: "pointer",
          fontSize: 14,
          padding: "0 4px",
        }}
      >
        ×
      </button>
    </div>
  );
}

/**
 * Bubble — DESIGN-SPEC §7 iMessage grammar.
 *
 * prevFrom/nextFrom are the neighboring messages' `from` (or null at the
 * ends of the list) — used purely to compute grouping margins and to
 * decide whether this bubble is the LAST of a consecutive same-role run
 * (only the last bubble of a group shows its timestamp).
 */
function Bubble({
  msg,
  prevFrom,
  nextFrom,
}: {
  msg: Message;
  prevFrom: Message["from"] | null;
  nextFrom: Message["from"] | null;
}) {
  const isHana = msg.from === "hana";
  const sameAsPrev = prevFrom === msg.from;
  const isLastOfGroup = nextFrom !== msg.from;
  const marginTop = prevFrom === null ? 0 : sameAsPrev ? 3 : 14;
  const isTyping = !!msg.streaming && !msg.text;

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        alignItems: isHana ? "flex-end" : "flex-start",
        marginTop,
        animation: "msg-in 0.22s ease",
      }}
    >
      <div
        style={{
          maxWidth: "76%",
          padding: isTyping ? "12px 15px" : "9px 14px",
          background: isHana
            ? "linear-gradient(180deg, color-mix(in srgb, var(--accent) 88%, #ffffff), var(--accent))"
            : "var(--bubble-in)",
          color: isHana ? "#ffffff" : "var(--text)",
          border: isHana ? "none" : "1px solid rgba(255,255,255,0.08)",
          borderRadius: isHana ? "20px 20px 6px 20px" : "20px 20px 20px 6px",
          fontSize: 13.5,
          lineHeight: 1.4,
          whiteSpace: "pre-wrap",
          wordBreak: "break-word",
          opacity: msg.pending ? 0.6 : 1,
        }}
      >
        {msg.imageThumb && (
          <img
            src={msg.imageThumb}
            alt=""
            style={{
              display: "block",
              maxWidth: "100%",
              maxHeight: 160,
              borderRadius: 5,
              marginBottom: msg.text ? 6 : 0,
            }}
          />
        )}
        {msg.reachedOut && (
          <span className="msg-reachedout" title="Nell reached out">✶ </span>
        )}
        {msg.streaming && !msg.text ? <TypingDots /> : renderBubbleText(msg.text)}
      </div>
      {isLastOfGroup && (
        <div
          style={{
            fontSize: 10,
            color: "var(--text-mute)",
            margin: "4px 6px 0",
          }}
        >
          {msg.time}
        </div>
      )}
    </div>
  );
}

/**
 * Inline rendering for chat bubble text:
 *   - Normalises literal ``\n`` / ``\r\n`` escape sequences (some
 *     models emit those as text rather than real newlines) into
 *     actual newlines so ``white-space: pre-wrap`` can show them
 *     as paragraph breaks.
 *   - Renders ``*italic*`` as ``<em>`` (single-asterisk-pair, no
 *     nesting). Pairs spread across line breaks aren't matched —
 *     the regex stops at newlines so an unclosed ``*`` doesn't eat
 *     the rest of the bubble.
 *
 * Deliberately small: full markdown (bold, links, code, lists) is
 * out of scope for chat — this just covers the two formatting
 * shapes the model actually emits in voice prose.
 */
function renderBubbleText(text: string): React.ReactNode {
  if (!text) return text;
  // Normalise escaped newlines (``\\n``, ``\\r\\n``) to real ones.
  // Some Claude outputs interleave escape sequences with prose when
  // the model is reasoning about its own format — normalise before
  // splitting so the italic pass sees clean line content.
  const normalized = text.replace(/\\r\\n/g, "\n").replace(/\\n/g, "\n");

  const parts: React.ReactNode[] = [];
  const re = /\*([^*\n]+)\*/g;
  let last = 0;
  let match: RegExpExecArray | null;
  let key = 0;
  while ((match = re.exec(normalized)) !== null) {
    if (match.index > last) parts.push(normalized.slice(last, match.index));
    parts.push(<em key={`em-${key++}`}>{match[1]}</em>);
    last = match.index + match[0].length;
  }
  if (last < normalized.length) parts.push(normalized.slice(last));
  return parts.length ? parts : normalized;
}

function TypingDots() {
  return (
    <div
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: 5,
        height: 14,
      }}
      aria-label="thinking"
    >
      {[0, 0.15, 0.3].map((delay, i) => (
        <div
          key={i}
          style={{
            width: 7,
            height: 7,
            borderRadius: "50%",
            background: "var(--text-mute)",
            animation: `typing-bounce 1.2s ease-in-out infinite`,
            animationDelay: `${delay}s`,
          }}
        />
      ))}
    </div>
  );
}
