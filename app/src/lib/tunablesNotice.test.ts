import { describe, expect, it } from "vitest";

import { TUNABLES_NOTICE_REASON_MAX, tunablesNoticeMessage } from "./tunablesNotice";

describe("tunablesNoticeMessage", () => {
  it("names the file, the line and column and the reason, and says the file was left as it is", () => {
    const text = tunablesNoticeMessage({ kind: "unreadable", line: 7, column: 12, reason: "Invalid statement" });
    expect(text).toContain("tunables.toml");
    expect(text).toContain("at line 7, column 12");
    expect(text).toContain("(Invalid statement)");
    expect(text).toContain("The settings that can still be read are in use");
    expect(text).toContain("Your file was not changed");
    expect(text).toContain("Fix that line to use your settings again");
  });

  it("names the settings with a wrong value and those taken from the copy", () => {
    const text = tunablesNoticeMessage({
      kind: "wrong_type",
      line: null,
      column: null,
      reason: null,
      settings: ["chat.a", "chat.b"],
      from_copy: ["chat.a"],
    });
    expect(text).toContain("wrong kind of value for chat.a, chat.b");
    expect(text).toContain("Taken from that copy: chat.a.");
    expect(text).not.toContain("could not be read");
    expect(text).not.toContain("—");
  });

  it("names the line alone when there is no column", () => {
    const text = tunablesNoticeMessage({ kind: "unreadable", line: 3, column: null, reason: "Duplicate key" });
    expect(text).toContain("at line 3");
    expect(text).not.toContain("column");
  });

  it("says to fix the file when the parser gave no position", () => {
    const text = tunablesNoticeMessage({ kind: "unreadable", line: null, column: null, reason: null });
    expect(text).toContain("(tunables.toml) could not be read.");
    expect(text).not.toContain("at line");
    expect(text).not.toContain("()");
    expect(text).toContain("Fix the file to use your settings again");
  });

  it("tells a file with no settings from one that could not be read", () => {
    const reason = "the file has no settings in it";
    const text = tunablesNoticeMessage({ kind: "unreadable", line: null, column: null, reason });
    expect(text).toContain("(tunables.toml) has no settings in it.");
    expect(text).not.toContain("could not be read");
  });

  it("uses no em-dash and does not mention the old file name or a kept-aside copy", () => {
    for (const notice of [
      { kind: "unreadable" as const, line: 1, column: 2, reason: "x" },
      { kind: "unreadable" as const, line: null, column: null, reason: null },
    ]) {
      const text = tunablesNoticeMessage(notice);
      expect(text).not.toContain("—");
      expect(text).not.toContain("tunables.json");
      expect(text).not.toContain("kept as");
    }
  });

  it("removes control characters from the reason and cuts it", () => {
    const text = tunablesNoticeMessage({
      kind: "unreadable",
      line: 1,
      column: 1,
      reason: "a\u0000b\u0007c" + "x".repeat(300),
    });
    expect(text).not.toMatch(/[\u0000-\u001f]/);
    expect(text).toContain("abc" + "x".repeat(TUNABLES_NOTICE_REASON_MAX - 3));
    expect(text).not.toContain("x".repeat(TUNABLES_NOTICE_REASON_MAX + 1));
  });
});
