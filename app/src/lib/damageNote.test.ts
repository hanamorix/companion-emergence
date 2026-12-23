// The damage note as the window reads it (#838 spec 8.5).

import { describe, it, expect, vi, beforeEach } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));

import { invoke } from "@tauri-apps/api/core";
import { damageNoticeMessage, databaseWarnings, readDamageNote, readDamageNotices } from "./damageNote";

const mockInvoke = vi.mocked(invoke);

beforeEach(() => {
  mockInvoke.mockReset();
});

describe("readDamageNotices", () => {
  const offers = [{ question: "voice", file: "voice.md", why: "w" }];
  const full = { damage: { databases: ["works.db"] }, ask: ["soul.json"], offers, info: [{ file: "a.json", why: "w" }], settings: true };
  const none = { damage: null, ask: [], offers: [], info: [], settings: false };

  it.each([
    ["everything", async () => full, full],
    ["a note that names nothing", async () => ({ ...none, damage: { databases: [] } }), { ...none, damage: { databases: [] } }],
    ["nothing", async () => none, none],
    ["an answer that is not the notices", async () => ({ success: true }), none],
    ["no answer", async () => undefined, none],
    [
      "a call that fails",
      async () => {
        throw "command read_damage_note not found";
      },
      none,
    ],
  ])("%s", async (_name, answer, expected) => {
    mockInvoke.mockImplementation(answer);
    await expect(readDamageNotices("alice")).resolves.toEqual(expected);
    await expect(readDamageNote("alice")).resolves.toEqual(expected.damage);
    expect(mockInvoke).toHaveBeenCalledWith("read_damage_note", { persona: "alice" });
  });
});

describe("databaseWarnings", () => {
  it.each([
    [["soul.json"], 0],
    [["works/works.db"], 1],
    [["soul.json", "hebbian.db"], 2],
  ])("%j carries %i sentences", (files, count) => {
    expect(databaseWarnings(files)).toHaveLength(count);
  });
});

describe("damageNoticeMessage", () => {
  it("names the damaged databases, and reads without names", () => {
    expect(damageNoticeMessage({ databases: ["memories.db", "hebbian.db"] })).toContain("memories.db, hebbian.db");
    expect(damageNoticeMessage({ databases: [] })).toMatch(/repair is under way\.$/);
  });

  it("says the brain's words of a database that cannot be fixed, and claims no repair", () => {
    const message = damageNoticeMessage({ databases: ["memories.db"], words: "memories.db cannot be read or fixed." });
    expect(message).toContain("memories.db cannot be read or fixed.");
    expect(message).not.toMatch(/under way/);
  });

  it("names the file and the error of a note that cannot be looked at, and claims no repair", () => {
    const message = damageNoticeMessage({ databases: [], unseen: "/k/database_damage.json: permission denied" });
    expect(message).toContain("/k/database_damage.json: permission denied");
    expect(message).not.toMatch(/repair|damaged/i);
  });
});
