/**
 * The notices about damaged files (#838 spec 6.5, 8.5), read from the persona folder every STATUS_POLL_MS; no request goes
 * to the bridge, which is off during a repair and cannot start on some unreadable files.
 *
 * - The database repair notice, while there is a damage note.
 * - One question for all the files whose backups may be put in their place, with one yes or no for the list. A press leaves
 *   an answer file for the brain and closes the question; a "no" stays closed until the brain asks again. After a yes the
 *   bridge is started if there is none.
 * - What a yes could not do, each until the user closes it.
 *
 * Accepted edges (P4): when the repair process is killed with the window open, the damage note stays and so does its notice,
 * until the next start, command or opening of the window starts the repair again (spec 8.5, 8.7). A yes pressed while a
 * start is still running that then fails leaves its answer for the next start (Retry); the question stays closed until then.
 * An answer that cannot be written (a full or failing disk) is only logged and the question stays, so the press can be made
 * again; a start after a yes that fails is logged too, and the answer waits for the next start.
 */

import { useCallback, useEffect, useRef, useState, type CSSProperties } from "react";
import { ensureBridgeRunning } from "../appConfig";
import {
  answerQuestion,
  damageNoticeMessage,
  databaseWarnings,
  infoMessage,
  NO_NOTICES,
  questionMessage,
  readDamageNotices,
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

  async function press(answer: "yes" | "no" | "close", files: string[]) {
    try {
      await answerQuestion(persona, answer, files);
    } catch (e) {
      console.warn("[damage notice] the answer was not written:", errString(e));
      return; // the question stays
    }
    void refresh();
    if (answer !== "yes") return;
    if (onYes) onYes();
    else ensureBridgeRunning(persona).catch((e) => console.warn("[damage notice] start:", errString(e)));
  }

  const { damage, ask, info } = notices;
  if (!damage && ask.length === 0 && info.length === 0) return null;
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12, maxHeight: "40vh", overflowY: "auto" }}>
      {damage && <NoticeBox testId="damage-notice">{damageNoticeMessage(damage)}</NoticeBox>}
      {ask.length > 0 && (
        <NoticeBox testId="damage-question">
          <div>{questionMessage(ask)}</div>
          <ul style={{ maxHeight: 80, overflowY: "auto", textAlign: "left", margin: "4px 0" }}>
            {ask.map((file) => (
              <li key={file}>{file}</li>
            ))}
          </ul>
          {databaseWarnings(ask).map((warning) => (
            <div key={warning}>{warning}</div>
          ))}
          <button type="button" style={buttonStyle} onClick={() => void press("yes", ask)}>
            Yes
          </button>
          <button type="button" style={buttonStyle} onClick={() => void press("no", ask)}>
            No
          </button>
        </NoticeBox>
      )}
      {info.map((entry) => (
        <NoticeBox key={entry.file} testId="damage-info">
          <div>{infoMessage(entry)}</div>
          <button type="button" style={buttonStyle} onClick={() => void press("close", [entry.file])}>
            Close
          </button>
        </NoticeBox>
      ))}
    </div>
  );
}
