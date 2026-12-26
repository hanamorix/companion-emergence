// The question about damaged files and what a press does (#838 spec 6.5, 8.5).

import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import "@testing-library/jest-dom/vitest";
import type { ReactElement } from "react";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));
const ensureBridgeRunning = vi.fn(async (_persona: string) => undefined);
vi.mock("../appConfig", () => ({ ensureBridgeRunning: (persona: string) => ensureBridgeRunning(persona) }));

import { invoke } from "@tauri-apps/api/core";
import { STATUS_POLL_MS } from "../lib/requestTimeout";
import { DamageNotice } from "./DamageNotice";

const mockInvoke = vi.mocked(invoke);
const ASK = ["memories.db", "soul.json"];
// Whether the brain's notice still holds the question and the information entry.
let listed = true;
let informed = ["a.json"];
let writeAnswer: () => Promise<undefined>;

beforeEach(() => {
  listed = true;
  informed = ["a.json"];
  // Rust leaves out what has an answer waiting.
  writeAnswer = async () => {
    listed = false;
    return undefined;
  };
  ensureBridgeRunning.mockClear();
  mockInvoke.mockReset().mockImplementation(async (cmd) => {
    if (cmd === "write_question_answer") return writeAnswer();
    const info = informed.map((file) => ({ file, why: "w" }));
    return listed ? { damage: null, ask: ASK, info } : { damage: null, ask: [], info: [] };
  });
});

afterEach(cleanup);

function presses() {
  return mockInvoke.mock.calls.filter(([cmd]) => cmd === "write_question_answer").map(([, args]) => args);
}

describe("DamageNotice: the question", () => {
  it("is one question for the whole list, with the database sentences, and writes nothing by itself", async () => {
    render(<DamageNotice persona="bob" />);
    const question = await screen.findByTestId("damage-question");
    expect(question).toHaveTextContent("memories.db");
    expect(question).toHaveTextContent("soul.json");
    expect(question).toHaveTextContent("the app stops while");
    expect(question).toHaveTextContent("replaced together");
    expect(within(question).getAllByRole("button")).toHaveLength(2);
    expect(presses()).toEqual([]);
  });

  it.each([
    ["Yes", "yes", ASK, 1],
    ["No", "no", ASK, 0],
    ["Close", "close", ["a.json"], 0],
  ])("%s writes one answer for what was shown", async (button, answer, files, starts) => {
    render(<DamageNotice persona="bob" />);
    fireEvent.click(await screen.findByRole("button", { name: button }));
    await waitFor(() => expect(screen.queryByTestId("damage-question")).toBeNull());
    expect(presses()).toEqual([{ persona: "bob", answer, files }]);
    expect(ensureBridgeRunning).toHaveBeenCalledTimes(starts);
  });

  it.each([
    ["Yes", "yes"],
    ["No", "no"],
  ])("the settings file has its own question: %s names that file alone", async (button, answer) => {
    mockInvoke.mockImplementation(async (cmd) =>
      cmd === "write_question_answer"
        ? undefined
        : { damage: null, ask: [], info: [], settings: true, settings_path: "/k/tunables.toml" },
    );
    render(<DamageNotice persona="bob" />);
    const box = await screen.findByTestId("settings-question");
    expect(box).toHaveTextContent("tunables.toml");
    fireEvent.click(within(box).getByRole("button", { name: button }));
    await waitFor(() => expect(presses()).toEqual([{ persona: "bob", answer, files: ["tunables.toml"] }]));
  });

  it.each([
    ["Yes", "yes"],
    ["No", "no"],
  ])("an offer has its own box: %s answers that offer's question for its file", async (button, answer) => {
    const offers = [{ question: "new_key", file: "kindled_link/identity_ed25519.key", why: "a new key?" }];
    mockInvoke.mockImplementation(async (cmd) =>
      cmd === "write_question_answer" ? undefined : { damage: null, ask: [], info: [], offers },
    );
    render(<DamageNotice persona="bob" />);
    const box = await screen.findByTestId("offer-question");
    expect(box).toHaveTextContent("a new key?");
    fireEvent.click(within(box).getByRole("button", { name: button }));
    await waitFor(() =>
      expect(presses()).toEqual([{ persona: "bob", answer, files: [offers[0].file], question: "new_key" }]),
    );
  });

  it("a yes to put backups back does not name the soul list, which is asked about by itself", async () => {
    mockInvoke.mockImplementation(async (cmd) =>
      cmd === "write_question_answer" ? undefined : { damage: null, ask: ["soul_candidates.jsonl", "voice.md"], info: [] },
    );
    render(<DamageNotice persona="bob" />);
    const box = await screen.findByTestId("damage-question");
    expect(screen.getByTestId("soul-list-question")).toHaveTextContent("Bob can forget or merge them");
    fireEvent.click(within(box).getByRole("button", { name: "Yes" }));
    await waitFor(() => expect(presses()).toEqual([{ persona: "bob", answer: "yes", files: ["voice.md"] }]));
  });

  it.each([
    ["stands alone", [{ question: "salvage", file: "database_damage.json", why: "Use what can be read?" }], 0],
    ["is answered", [], 1],
  ])("while the salvage question %s, the note's line is shown only for a waiting answer", async (_what, offers, lines) => {
    const damage = { databases: ["works.db"], state: "salvage_question" };
    mockInvoke.mockImplementation(async () => ({ damage, ask: [], info: [], offers }));
    render(<DamageNotice persona="bob" />);
    await waitFor(() =>
      expect(screen.queryAllByTestId("damage-notice").length + screen.queryAllByTestId("offer-question").length).toBe(1),
    );
    expect(screen.queryAllByTestId("damage-notice")).toHaveLength(lines);
  });

  it("a yes runs the screen's Retry where it has one", async () => {
    const onYes = vi.fn();
    render(<DamageNotice persona="bob" onYes={onYes} />);
    fireEvent.click(await screen.findByRole("button", { name: "Yes" }));
    await waitFor(() => expect(onYes).toHaveBeenCalledTimes(1));
    expect(ensureBridgeRunning).not.toHaveBeenCalled();
  });
});

describe("DamageNotice: an answer that cannot be saved", () => {
  const UNSAVED = "could not be saved";
  const poll = () => act(() => vi.advanceTimersByTimeAsync(STATUS_POLL_MS));

  beforeEach(() => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    writeAnswer = async () => {
      throw "write failed";
    };
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it.each([
    ["Yes", "damage-question", "damage-info"],
    ["No", "damage-question", "damage-info"],
    ["Close", "damage-info", "damage-question"],
  ])("%s: its box stays and says why, through the refresh", async (button, pressed, other) => {
    render(<DamageNotice persona="bob" />);
    fireEvent.click(await screen.findByRole("button", { name: button }));
    await waitFor(() => expect(screen.getByTestId(pressed)).toHaveTextContent(`${UNSAVED}: write failed`));
    await poll();
    expect(screen.getByTestId(pressed)).toHaveTextContent(`${UNSAVED}: write failed`);
    expect(screen.getByTestId(other)).not.toHaveTextContent(UNSAVED);
    expect(ensureBridgeRunning).not.toHaveBeenCalled();
  });

  it.each<[string, (rerender: (ui: ReactElement) => void) => Promise<void>]>([
    [
      "a press that works, though the box stays",
      async () => {
        writeAnswer = async () => undefined;
        fireEvent.click(screen.getByRole("button", { name: "No" }));
      },
    ],
    [
      "the box going, when it comes back",
      async () => {
        listed = false;
        await poll();
        expect(screen.queryByTestId("damage-question")).toBeNull();
        listed = true;
        await poll();
      },
    ],
    ["another kindled", async (rerender) => rerender(<DamageNotice persona="carol" />)],
  ])("the words end with %s", async (_what, end) => {
    const { rerender } = render(<DamageNotice persona="bob" />);
    fireEvent.click(await screen.findByRole("button", { name: "No" }));
    await waitFor(() => expect(screen.getByTestId("damage-question")).toHaveTextContent(UNSAVED));
    await end(rerender);
    await waitFor(() => expect(screen.getByTestId("damage-question")).not.toHaveTextContent(UNSAVED));
  });

  it("keeps the words with their own information box, not with its place in the list", async () => {
    informed = ["a.json", "b.json"];
    render(<DamageNotice persona="bob" />);
    fireEvent.click((await screen.findAllByRole("button", { name: "Close" }))[0]);
    await waitFor(() => expect(screen.getAllByTestId("damage-info")[0]).toHaveTextContent(UNSAVED));
    expect(screen.getAllByTestId("damage-info")[1]).not.toHaveTextContent(UNSAVED);
    informed = ["b.json"];
    await poll();
    expect(screen.getByTestId("damage-info")).not.toHaveTextContent(UNSAVED);
  });

  it("says nothing on the next box when the write fails after its box went", async () => {
    let fail: (reason: string) => void = () => {};
    writeAnswer = () =>
      new Promise((_, reject) => {
        fail = reject;
      });
    render(<DamageNotice persona="bob" />);
    fireEvent.click(await screen.findByRole("button", { name: "No" }));
    await waitFor(() => expect(presses()).toHaveLength(1));
    listed = false;
    await poll();
    listed = true;
    await poll();
    await act(async () => fail("write failed"));
    expect(screen.getByTestId("damage-question")).not.toHaveTextContent(UNSAVED);
  });
});
