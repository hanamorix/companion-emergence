import { describe, expect, it } from "vitest";

import { uploadTooLargeMessage } from "./uploadLimit";

const MB = 1024 * 1024;

describe("uploadTooLargeMessage", () => {
  it("refuses only above the cap the bridge sent", () => {
    expect(uploadTooLargeMessage(1500, 1500)).toBeNull();
    expect(uploadTooLargeMessage(1501, 1500)).not.toBeNull();
    // Raised above the shipped default: no figure of the app's own gets in the way.
    expect(uploadTooLargeMessage(40 * MB, 50 * MB)).toBeNull();
  });

  it.each([
    [25 * MB, 20 * MB, "File too large (25 MB; max 20 MB)."],
    // A cap that is not a whole number of MB is rounded down, the file's size up: the text never promises more than the limit.
    [2.5 * MB, 2.49 * MB, "File too large (2.5 MB; max 2.4 MB)."],
    [20 * MB + 1, 20 * MB, "File too large (20.1 MB; max 20 MB)."],
    [3 * MB, 1.99 * 1024, "File too large (3 MB; max 1.9 KB)."],
    [1025, 1024, "File too large (1.1 KB; max 1 KB)."],
    [900, 500, "File too large (900 B; max 500 B)."],
  ])("names both sizes: %d bytes over a cap of %d", (size, cap, text) => {
    expect(uploadTooLargeMessage(size, Math.floor(cap))).toBe(text);
  });

  it("checks nothing when there is no usable cap: the bridge has not answered, is older, or sent nonsense", () => {
    for (const cap of [undefined, null, 0, -1, Number.NaN, Infinity, "1024", true, {}]) {
      expect(uploadTooLargeMessage(500 * MB, cap), String(cap)).toBeNull();
    }
  });
});
