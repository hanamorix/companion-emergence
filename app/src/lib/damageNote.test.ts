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
  const databases = ["memories.db", "hebbian.db"];
  const named = "memories.db, hebbian.db";

  it.each([
    [{ state: "waiting" }, `${named}. The repair is waiting for nothing to use the database.`],
    [{ state: "restoring", words: "Use what can be read?" }, `A database repair is restoring: ${named}.`],
    [{ state: "failed", failure_error: "no room", failure_file: "/k/w.db" }, `${named}. no room (/k/w.db)`],
    [{ state: "failed", failure_error: "no room" }, `${named}. no room`],
    [{ state: "failed" }, `tried again: ${named}.`],
    [{ state: "salvage_question" }, "Your answer is waiting to be taken."],
    [{ state: "cannot_be_read_or_fixed", words: "works.db cannot be read or fixed." }, "works.db cannot be read or fixed."],
    [{ state: "something new" }, `the repair is not known to run: ${named}.`],
    [{}, `the repair is not known to run: ${named}.`],
  ])("says the state of %j", (note, ending) => {
    const message = damageNoticeMessage({ databases, ...note }, false);
    expect(message?.endsWith(ending)).toBe(true);
  });

  it("says nothing about the note while the salvage question is on the screen", () => {
    expect(damageNoticeMessage({ databases, state: "salvage_question" }, true)).toBeNull();
  });

  it("reads without names", () => {
    expect(damageNoticeMessage({ databases: [] }, false)).toMatch(/not known to run\.$/);
  });

  it("names the file and the error of a note that cannot be looked at, and claims no repair", () => {
    const message = damageNoticeMessage({ databases: [], unseen: "/k/database_damage.json: permission denied" }, false);
    expect(message).toContain("/k/database_damage.json: permission denied");
    expect(message).not.toMatch(/repair|damaged/i);
  });
});
