import type { TunablesNotice } from "../bridge";

/** A notice's reason (the TOML parser's short text, or the rebuild notice's one line) is cleaned by the brain already. It is
 *  still shown defensively: control characters are removed and it is cut at this many characters. Shared by both notices. */
export const TUNABLES_NOTICE_REASON_MAX = 120;

/** A notice's reason made safe to show: control characters removed, cut at `TUNABLES_NOTICE_REASON_MAX`, "" when there is none.
 *  Shared by `tunablesNoticeMessage` and `rebuildNoticeMessage` (rebuildNotice.ts). */
export function cleanReason(reason: string | null): string {
  if (!reason) return "";
  const kept = Array.from(reason).filter((ch) => {
    const code = ch.codePointAt(0) ?? 0;
    return code >= 32 && !(code >= 127 && code <= 159);
  });
  return kept.join("").slice(0, TUNABLES_NOTICE_REASON_MAX);
}

/** Plain-language text for a `tunables.toml` the brain could not read, or one with a value of the wrong type (#462, #529,
 *  #838 10.1): where the problem is, what is in use meanwhile, and that the file was left as it is. Wording: owner, end of
 *  build. */
export function tunablesNoticeMessage(notice: TunablesNotice): string {
  const fromCopy = (notice.from_copy ?? []).join(", ");
  const copied = fromCopy ? ` Taken from the last start-up copy: ${fromCopy}.` : "";
  if (notice.kind === "wrong_type") {
    return (
      `Your tunables.toml has a value of the wrong type for ${(notice.settings ?? []).join(", ")}, ` +
      `so the last start-up copy's value or the default is in use there.${copied} The file was left as it is. ` +
      `Correct the value to use your setting again.`
    );
  }
  const hasLine = typeof notice.line === "number";
  const where = hasLine
    ? ` at line ${notice.line}${typeof notice.column === "number" ? `, column ${notice.column}` : ""}`
    : "";
  const reason = cleanReason(notice.reason);
  const why = reason ? ` (${reason})` : "";
  const fix = hasLine ? "Fix that line to use your settings again." : "Fix the file to use your settings again.";
  // No line: the file could not be read at all, so nothing is read from it.
  const inUse = hasLine
    ? `. The settings that can still be read are in use; the others come from the last start-up copy or are the defaults.`
    : `, so the settings read before stay in use, or else the defaults.`;
  return `Your tunables.toml could not be read${where}${why}${inUse}${copied} The file was left as it is. ${fix}`;
}
