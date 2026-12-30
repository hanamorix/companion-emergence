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
 *  #838 10.1): where the problem is, what is in use meanwhile, and that the file was left as it is. */
export function tunablesNoticeMessage(notice: TunablesNotice): string {
  const fromCopy = (notice.from_copy ?? []).join(", ");
  const copied = fromCopy ? ` Taken from that copy: ${fromCopy}.` : "";
  if (notice.kind === "wrong_type") {
    return (
      `Your settings file (tunables.toml) has the wrong kind of value for ${(notice.settings ?? []).join(", ")}. ` +
      `The app uses the value from the last good copy it saved, or the standard value.${copied} Your file was not ` +
      `changed. Correct the value to use your setting again.`
    );
  }
  // The brain's reason for a file with no settings in it (_NO_SETTINGS in brain/tunables.py).
  if (notice.reason === "the file has no settings in it") {
    return (
      `Your settings file (tunables.toml) has no settings in it. The app uses the last good copy it saved, or else the ` +
      `standard values. Your file was not changed. If the app asks, answer yes to put that copy back. You can also ` +
      `delete the file if you want the standard values instead.`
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
  if (!hasLine) {
    return (
      `Your settings file (tunables.toml) could not be read${why}. The app keeps using the settings it read before, ` +
      `or else the standard values. Your file was not changed. ${fix}`
    );
  }
  return (
    `Your settings file (tunables.toml) has a problem${where}${why}. The settings that can still be read are in use. ` +
    `The others come from the last good copy the app saved, or are the standard values.${copied} Your file was not ` +
    `changed. ${fix}`
  );
}
