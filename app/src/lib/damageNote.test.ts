// The damage note as the window reads it (#838 spec 8.5).

import { describe, it, expect, vi, beforeEach } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));

import { invoke } from "@tauri-apps/api/core";
import { damageNoticeMessage, readDamageNote } from "./damageNote";

const mockInvoke = vi.mocked(invoke);

beforeEach(() => {
  mockInvoke.mockReset();
});

describe("readDamageNote", () => {
  it.each([
    ["a note", async () => ({ databases: ["works.db"] }), { databases: ["works.db"] }],
    ["a note that names nothing", async () => ({ databases: [] }), { databases: [] }],
    ["no note", async () => null, null],
    ["an answer that is not a note", async () => ({ success: true }), null],
    [
      "a call that fails",
      async () => {
        throw "command read_damage_note not found";
      },
      null,
    ],
  ])("%s", async (_name, answer, expected) => {
    mockInvoke.mockImplementation(answer);
    await expect(readDamageNote("alice")).resolves.toEqual(expected);
    expect(mockInvoke).toHaveBeenCalledWith("read_damage_note", { persona: "alice" });
  });
});

describe("damageNoticeMessage", () => {
  it("names the damaged databases, and reads without names", () => {
    expect(damageNoticeMessage({ databases: ["memories.db", "hebbian.db"] })).toContain("memories.db, hebbian.db");
    expect(damageNoticeMessage({ databases: [] })).toMatch(/repair is under way\.$/);
  });
});
