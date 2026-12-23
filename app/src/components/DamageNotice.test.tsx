// The question about damaged files and what a press does (#838 spec 6.5, 8.5).

import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import "@testing-library/jest-dom/vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));
const ensureBridgeRunning = vi.fn(async (_persona: string) => undefined);
vi.mock("../appConfig", () => ({ ensureBridgeRunning: (persona: string) => ensureBridgeRunning(persona) }));

import { invoke } from "@tauri-apps/api/core";
import { DamageNotice } from "./DamageNotice";

const mockInvoke = vi.mocked(invoke);
const ASK = ["memories.db", "soul.json"];
let answered = false;
let writeFails = false;

beforeEach(() => {
  answered = false;
  writeFails = false;
  ensureBridgeRunning.mockClear();
  mockInvoke.mockReset().mockImplementation(async (cmd) => {
    if (cmd === "write_question_answer") {
      if (writeFails) throw "write failed";
      answered = true;
      return undefined;
    }
    // Rust leaves out what has an answer waiting.
    return answered ? { damage: null, ask: [], info: [] } : { damage: null, ask: ASK, info: [{ file: "a.json", why: "w" }] };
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
    expect(question).toHaveTextContent("stops the app");
    expect(question).toHaveTextContent("put back together");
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

  it("a yes runs the screen's Retry where it has one", async () => {
    const onYes = vi.fn();
    render(<DamageNotice persona="bob" onYes={onYes} />);
    fireEvent.click(await screen.findByRole("button", { name: "Yes" }));
    await waitFor(() => expect(onYes).toHaveBeenCalledTimes(1));
    expect(ensureBridgeRunning).not.toHaveBeenCalled();
  });

  it("stays, and starts nothing, when the answer could not be written", async () => {
    writeFails = true;
    render(<DamageNotice persona="bob" />);
    fireEvent.click(await screen.findByRole("button", { name: "Yes" }));
    await waitFor(() => expect(presses()).toHaveLength(1));
    expect(screen.getByTestId("damage-question")).toBeInTheDocument();
    expect(ensureBridgeRunning).not.toHaveBeenCalled();
  });
});
