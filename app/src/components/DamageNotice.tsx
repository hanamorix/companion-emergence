/**
 * The notices about damaged files (#838 spec 6.5, 8.5), read from the persona folder every STATUS_POLL_MS; no request goes
 * to the bridge, which is off during a repair and cannot start on some unreadable files.
 *
 * - One line about the damage note, by the repair's state, while there is one; none while the database salvage's question
 *   stands, which says it all.
 * - One question for all the files whose backups may be put in their place, with one yes or no for the list. A press leaves
 *   an answer file for the brain and closes the question; a "no" stays closed until the brain asks again. After a yes the
 *   bridge is started if there is none.
 * - The soul list, which has no backup to put back, with its own yes or no (#838 B73).
 * - The settings file's own question, with its own yes or no.
 * - Each offer (a salvage of voice.md or of a damaged database, the memories to add back, a new link key), with its own yes
 *   or no. The database salvage's question stays after a "no".
 * - What a yes could not do, what a repair changed in the user's settings, and the chat model a start applied, each until
 *   the user closes it.
 *
 * Accepted edges (P4): when the repair process is killed with the window open, or could not be started, the damage note stays
 * and so does its last line, until the next start, command or opening of the window starts the repair again (spec 8.5, 8.7);
 * a salvage answered to a killed one reads as waiting to be taken until then. There is no line about damage when the note could
 * not be written, or is gone already while the start of the app fails. A yes pressed while a
 * start is still running that then fails leaves its answer for the next start (Retry); the question stays closed until then.
 * When an answer cannot be written (a full disk, no permission) the pressed box stays and says so, with the reason, until a
 * press on it works or the box goes; a start after a yes that fails is only logged, and the answer waits for the next start.
 */

import { useCallback, useEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { ensureBridgeRunning } from "../appConfig";
import {
  answerQuestion,
  damageNoticeMessage,
  databaseWarnings,
  infoMessage,
  NO_NOTICES,
  offerMessage,
  questionMessage,
  readDamageNotices,
  SETTINGS_FILE,
  settingsQuestionMessage,
  SOUL_LIST_FILE,
  soulListQuestionMessage,
  unsavedMessage,
  type DamageNotices,
} from "../lib/damageNote";
import { errString } from "../lib/errString";
import { STATUS_POLL_MS } from "../lib/requestTimeout";
import { NoticeBox } from "./ui";

const buttonStyle: CSSProperties = {
  marginTop: 6,
  marginRight: 6,
  padding: "4px 10px",
  fontSize: 10.5,
  fontFamily: "var(--font-ui)",
  borderRadius: 6,
  cursor: "pointer",
  background: "transparent",
  color: "var(--text-mid)",
  border: "1px solid rgba(234,222,218,0.25)",
};

type Answer = "yes" | "no" | "close";

/** A notice with its buttons. The words of an answer that was not saved are the box's own state, so they go when it does. */
function AnswerBox({
  testId,
  answers,
  send,
  children,
}: {
  testId: string;
  /** The buttons: what each says and the answer it gives. */
  answers: [string, Answer][];
  /** Why the answer was not saved, or null once it is. */
  send: (answer: Answer) => Promise<string | null>;
  children: ReactNode;
}) {
  const [unsaved, setUnsaved] = useState<string | null>(null);
  return (
    <NoticeBox testId={testId}>
      {children}
      {answers.map(([label, answer]) => (
        <button key={answer} type="button" style={buttonStyle} onClick={() => void send(answer).then(setUnsaved)}>
          {label}
        </button>
      ))}
      {unsaved !== null && <div>{unsavedMessage(unsaved)}</div>}
    </NoticeBox>
  );
}

interface Props {
  persona: string;
  /** What follows a yes, so that it is carried out with no bridge: the screen's Retry where it has one, else a start of the
   *  bridge (which returns at once when a bridge answers, and waits through a database repair). */
  onYes?: () => void;
}

export function DamageNotice({ persona, onYes }: Props) {
  const [notices, setNotices] = useState<DamageNotices>(NO_NOTICES);
  const latestRead = useRef(0);

  // Only the latest read counts: one that began before a press must not bring the question back.
  const refresh = useCallback(async () => {
    const mine = ++latestRead.current;
    const next = await readDamageNotices(persona);
    if (mine === latestRead.current) setNotices(next);
  }, [persona]);

  useEffect(() => {
    void refresh();
    const id = setInterval(() => void refresh(), STATUS_POLL_MS);
    return () => {
      latestRead.current++;
      clearInterval(id);
    };
  }, [refresh]);

  async function press(answer: Answer, files: string[], question?: string): Promise<string | null> {
    try {
      await answerQuestion(persona, answer, files, question);
    } catch (e) {
      console.warn("[damage notice] the answer was not written:", errString(e));
      return errString(e); // the box stays
    }
    void refresh();
    if (answer !== "yes") return null;
    if (onYes) onYes();
    else ensureBridgeRunning(persona).catch((e) => console.warn("[damage notice] start:", errString(e)));
    return null;
  }

  const { damage, ask, offers, info, settings, lines, kept_in, soul_path, settings_path, settings_from } = notices;
  if (!damage && ask.length === 0 && offers.length === 0 && info.length === 0 && !settings) return null;
  const line = damage && damageNoticeMessage(damage, offers.some((offer) => offer.question === "salvage"));
  // The soul list has no backup: a yes to put backups back must not be a yes to start it anew (#838 B73).
  const restorable = ask.filter((file) => file !== SOUL_LIST_FILE);
  return (
    // Keyed by persona, so that another kindled gets new boxes.
    <div key={persona} style={{ display: "flex", flexDirection: "column", gap: 12, maxHeight: "40vh", overflowY: "auto" }}>
      {line && <NoticeBox testId="damage-notice">{line}</NoticeBox>}
      {restorable.length > 0 && (
        <AnswerBox
          testId="damage-question"
          answers={[
            ["Yes", "yes"],
            ["No", "no"],
          ]}
          send={(answer) => press(answer, restorable)}
        >
          <div>{questionMessage(restorable, kept_in)}</div>
          <ul style={{ maxHeight: 80, overflowY: "auto", textAlign: "left", margin: "4px 0" }}>
            {restorable.map((file) => (
              <li key={file}>{lines[file] ?? file}</li>
            ))}
          </ul>
          {databaseWarnings(restorable).map((warning) => (
            <div key={warning}>{warning}</div>
          ))}
        </AnswerBox>
      )}
      {ask.includes(SOUL_LIST_FILE) && (
        <AnswerBox
          testId="soul-list-question"
          answers={[
            ["Yes", "yes"],
            ["No", "no"],
          ]}
          send={(answer) => press(answer, [SOUL_LIST_FILE])}
        >
          <div>{soulListQuestionMessage(persona, soul_path, kept_in)}</div>
        </AnswerBox>
      )}
      {settings && (
        <AnswerBox
          testId="settings-question"
          answers={[
            ["Yes", "yes"],
            ["No", "no"],
          ]}
          send={(answer) => press(answer, [SETTINGS_FILE])}
        >
          <div>{settingsQuestionMessage(settings_path, settings_from, kept_in)}</div>
        </AnswerBox>
      )}
      {offers.map((offer) => (
        <AnswerBox
          key={offer.file}
          testId="offer-question"
          answers={[
            ["Yes", "yes"],
            ["No", "no"],
          ]}
          send={(answer) => press(answer, [offer.file], offer.question)}
        >
          <div style={{ whiteSpace: "pre-wrap" }}>{offerMessage(offer.why)}</div>
        </AnswerBox>
      ))}
      {info.map((entry) => (
        <AnswerBox
          // one file can have several entries
          key={`${entry.file}\n${entry.why}`}
          testId="damage-info"
          answers={[["Close", "close"]]}
          send={(answer) => press(answer, [entry.file])}
        >
          <div style={{ whiteSpace: "pre-wrap" }}>{infoMessage(entry)}</div>
        </AnswerBox>
      ))}
    </div>
  );
}
