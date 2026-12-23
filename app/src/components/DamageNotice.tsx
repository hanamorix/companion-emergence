/**
 * The database repair notice (#838 spec 8.5): shown while the persona folder holds a damage note, gone when the note is.
 * The note is read every STATUS_POLL_MS; no request goes to the bridge, which is off during a repair.
 *
 * Accepted edge (P4): when the repair process is killed with the window open, the note stays and so does this notice, until
 * the next start, command or opening of the window starts the repair again (spec 8.5, 8.7).
 */

import { useEffect, useState } from "react";
import { damageNoticeMessage, readDamageNote, type DamageNote } from "../lib/damageNote";
import { STATUS_POLL_MS } from "../lib/requestTimeout";
import { NoticeBox } from "./ui";

export function DamageNotice({ persona }: { persona: string }) {
  const [note, setNote] = useState<DamageNote | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function tick() {
      const next = await readDamageNote(persona);
      if (!cancelled) setNote(next);
    }
    void tick();
    const id = setInterval(() => void tick(), STATUS_POLL_MS);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [persona]);

  return note ? <NoticeBox testId="damage-notice">{damageNoticeMessage(note)}</NoticeBox> : null;
}
