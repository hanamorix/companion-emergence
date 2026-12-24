/** `bytes` in the largest unit it reaches, to one decimal, rounded with `round`. */
function sizeText(bytes: number, round: (n: number) => number): string {
  const KB = 1024;
  const MB = KB * KB;
  if (bytes >= MB) return `${round((bytes * 10) / MB) / 10} MB`;
  if (bytes >= KB) return `${round((bytes * 10) / KB) / 10} KB`;
  return `${bytes} B`;
}

/** Why a file of `size` bytes is over the upload cap, or null when it is not (#560). `cap` is what the bridge sent
 *  (`PersonaState.upload_max_bytes`). While there is no usable one (the bridge has not answered yet, is an older build, or
 *  sent something that is not a size) nothing is refused here: the app keeps no figure of its own, and the bridge checks every
 *  upload anyway (413). The cap is rounded down and the file's size up, so the text never names more than the real limit. */
export function uploadTooLargeMessage(size: number, cap: unknown): string | null {
  if (typeof cap !== "number" || !Number.isFinite(cap) || cap <= 0 || size <= cap) return null;
  return `File too large (${sizeText(size, Math.ceil)}; max ${sizeText(cap, Math.floor)}).`;
}
