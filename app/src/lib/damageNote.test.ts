// The damage note as the window reads it (#838 spec 8.5).

import { describe, it, expect, vi, beforeEach } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));

import { invoke } from "@tauri-apps/api/core";
import { damageNoticeMessage, databaseWarnings, kindledName, readDamageNote, readDamageNotices } from "./damageNote";

const mockInvoke = vi.mocked(invoke);

beforeEach(() => {
  mockInvoke.mockReset();
});

describe("readDamageNotices", () => {
  const offers = [{ question: "voice", file: "voice.md", why: "w" }];
  const paths = { lines: {}, kept_in: "/k/damaged_files", soul_path: "/k/s.jsonl", settings_path: "/h/t.toml", settings_from: "" };
  const full = { damage: { databases: ["works.db"] }, ask: ["soul.json"], offers, info: [{ file: "a.json", why: "w" }], settings: true, ...paths };
  const none = { damage: null, ask: [], offers: [], info: [], settings: false, lines: {}, kept_in: "", soul_path: "", settings_path: "", settings_from: "" };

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

  const fixThat = "If the error says the disk is full or access is denied, fix that.";
  it.each([
    [{ state: "waiting" }, `stopped: ${named}. The repair starts as soon as`],
    [{ state: "waiting" }, "using the database. If nothing changes for a long time, check that the disk is not full or read-only."],
    [{ state: "restoring", words: "Use what can be read?" }, "it will ask here."],
    [{ state: "failed", failure_error: "no room", failure_file: "/k/w.db" }, "did not work on /k/w.db: no room."],
    [{ state: "failed", failure_error: "no room" }, `did not work: no room. The app stays stopped`],
    [{ state: "failed" }, fixThat],
    [{ state: "salvage_question" }, "Your answer is saved."],
    [{ state: "cannot_be_read_or_fixed", words: "works.db cannot be read or repaired." }, "works.db cannot be read or repaired."],
    [{ state: "something new" }, `out of date: ${named}. The app does not know of a repair`],
    [{}, `out of date: ${named}. The app does not know of a repair`],
    [{ state: "something new" }, "If that doesn't help, check that the disk is not full or read-only."],
  ])("says the state of %j", (note, part) => {
    expect(damageNoticeMessage({ databases, ...note }, false)).toContain(part);
  });

  it("says nothing about the note while the salvage question is on the screen", () => {
    expect(damageNoticeMessage({ databases, state: "salvage_question" }, true)).toBeNull();
  });

  it("reads without names", () => {
    expect(damageNoticeMessage({ databases: [] }, false)).toContain("out of date. The app does not know of a repair");
  });

  it("names the file and the error of a note that cannot be looked at, and claims no repair", () => {
    const message = damageNoticeMessage({ databases: [], unseen: "/k/database_damage.json: permission denied" }, false);
    expect(message).toContain("/k/database_damage.json: permission denied");
    expect(message).not.toMatch(/repair|damaged/i);
  });
});

describe("kindledName", () => {
  it("is the folder's name as the chat shows it", () => {
    expect(kindledName("my_bob")).toBe("My bob");
  });
});
