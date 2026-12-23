import { useState } from "react";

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
  onAccept: (auditId: string, withEdits: string | null) => void;
  onReject: (auditId: string) => void;
};

export function VoiceEditPanel({ proposal, persona, onAccept, onReject }: Props) {
  const [editMode, setEditMode] = useState(false);
  const [editedText, setEditedText] = useState(proposal.newText);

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

      {proposal.cannotApply && (
        <p className="voice-edit-panel__blocked" role="status">
          {`This edit can't be applied. ${proposal.cannotApply}`}
        </p>
      )}
      <div className="voice-edit-panel__actions">
        {proposal.cannotApply ? (
          <button onClick={() => onReject(proposal.auditId)}>Reject</button>
        ) : !editMode ? (
          <>
            <button onClick={() => onAccept(proposal.auditId, null)}>Accept</button>
            <button onClick={() => setEditMode(true)}>Accept with edits</button>
            <button onClick={() => onReject(proposal.auditId)}>Reject</button>
          </>
        ) : (
          <>
            <textarea
              value={editedText}
              onChange={(e) => setEditedText(e.target.value)}
              aria-label="Edit the proposed new text"
            />
            {/* An empty text is not sent as an edit: the brain would apply the proposed text instead. */}
            <button disabled={!editedText} onClick={() => onAccept(proposal.auditId, editedText)}>Confirm</button>
            <button onClick={() => setEditMode(false)}>Cancel</button>
          </>
        )}
      </div>
    </aside>
  );
}
