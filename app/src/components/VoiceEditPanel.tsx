import { useEffect, useRef, useState } from "react";

export type VoiceEditProposal = {
  auditId: string;
  oldText: string;
  newText: string;
  rationale: string;
  evidence: string[];
  voiceTemplate: string;
  /** Why the brain would refuse this edit; when set, the panel shows it and offers no Accept (#907). */
  cannotApply?: string | null;
  /** The model's own diff, shown when the brain read no old or new text out of the proposal. */
  diff?: string;
};

const capitalize = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s);

type Props = {
  proposal: VoiceEditProposal;
  persona: string;
  /** Both settle when the request is done and reject when it failed; the panel's buttons wait for that. */
  onAccept: (auditId: string, withEdits: string | null) => void | Promise<void>;
  onReject: (auditId: string) => void | Promise<void>;
};

export function VoiceEditPanel({ proposal, persona, onAccept, onReject }: Props) {
  const [editMode, setEditMode] = useState(false);
  const [editedText, setEditedText] = useState(proposal.newText);
  // One request at a time: a second Accept could apply the edit twice (#907).
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  const send = (request: void | Promise<void>) => {
    setBusy(true);
    setFailed(false);
    void Promise.resolve(request).catch(() => setFailed(true)).finally(() => setBusy(false));
  };

  // A refused accept takes away the button that had the focus, so the reason gets it. A proposal that arrives with a
  // reason leaves the focus where the user is typing.
  const reasonRef = useRef<HTMLParagraphElement>(null);
  const reasonOnArrival = useRef(proposal.cannotApply);
  useEffect(() => {
    if (proposal.cannotApply !== reasonOnArrival.current) reasonRef.current?.focus();
  }, [proposal.cannotApply]);

  const lines = proposal.voiceTemplate.split("\n");
  const targetIdx = proposal.oldText ? lines.findIndex((l) => l.trim() === proposal.oldText.trim()) : -1;
  // Every line of both texts: what is shown here is exactly what Accept applies (#907).
  const change = (
    <>
      {proposal.oldText && proposal.oldText.split("\n").map((line, i) => (
        <div key={`old-${i}`} className="diff-line diff-line--remove">- {line}</div>
      ))}
      {proposal.newText && proposal.newText.split("\n").map((line, i) => (
        <div key={`new-${i}`} className="diff-line diff-line--add">+ {line}</div>
      ))}
    </>
  );

  return (
    <aside className="voice-edit-panel" role="dialog" aria-label="Voice edit proposal">
      <h2>{capitalize(persona)} proposed an edit to her voice</h2>
      {/* #532: the text scrolls inside a capped body, so a long rationale never pushes the buttons below it out of view. */}
      <div className="voice-edit-panel__body">
        <p className="voice-edit-panel__rationale">{proposal.rationale}</p>
        {proposal.evidence.length > 0 && (
          <p className="voice-edit-panel__evidence">
            Evidence: {proposal.evidence.join(", ")}
          </p>
        )}

        <pre className="voice-edit-panel__diff">
          {!proposal.oldText && !proposal.newText ? (
            proposal.diff
          ) : targetIdx === -1 ? (
            change
          ) : (
            lines.map((line, i) => {
              if (i === targetIdx) return <div key={i}>{change}</div>;
              return (
                <div key={i} className="diff-line diff-line--context">{"  "}{line}</div>
              );
            })
          )}
        </pre>
      </div>

      {proposal.oldText && !proposal.newText && !proposal.cannotApply && !editMode && (
        <p className="voice-edit-panel__notice">This removes the text and puts nothing in its place.</p>
      )}
      {proposal.cannotApply && (
        <p className="voice-edit-panel__blocked" role="status" ref={reasonRef} tabIndex={-1}>
          {`This edit can't be applied. ${proposal.cannotApply}`}
        </p>
      )}
      {failed && (
        <p className="voice-edit-panel__notice" role="alert">
          Something went wrong, and the brain didn't confirm it. You can try again.
        </p>
      )}
      <div className="voice-edit-panel__actions">
        {proposal.cannotApply ? (
          <>
            {editMode && <textarea value={editedText} readOnly aria-label="Your edited text, not applied" />}
            <button disabled={busy} onClick={() => send(onReject(proposal.auditId))}>Reject</button>
          </>
        ) : !editMode ? (
          <>
            <button disabled={busy} onClick={() => send(onAccept(proposal.auditId, null))}>Accept</button>
            <button disabled={busy} onClick={() => setEditMode(true)}>Accept with edits</button>
            <button disabled={busy} onClick={() => send(onReject(proposal.auditId))}>Reject</button>
          </>
        ) : (
          <>
            <textarea
              value={editedText}
              onChange={(e) => setEditedText(e.target.value)}
              aria-label="Edit the proposed new text"
            />
            {/* An empty text is not sent as an edit: the brain would apply the proposed text instead. */}
            <button disabled={busy || !editedText.trim()} onClick={() => send(onAccept(proposal.auditId, editedText))}>
              Confirm
            </button>
            <button disabled={busy} onClick={() => setEditMode(false)}>Cancel</button>
          </>
        )}
      </div>
    </aside>
  );
}
