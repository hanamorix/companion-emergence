import { describe, it, expect, vi, beforeAll, beforeEach, afterEach } from "vitest";
import { fireEvent, render } from "@testing-library/react";
import { ChatPanel } from "./ChatPanel";
import * as bridge from "../bridge";

vi.mock("../streamChat", () => ({
  streamChat: vi.fn(async () => () => undefined),
}));

// ChatPanel's glass header (Phase 4) resolves an avatar thumb via
// expressions.ts, whose import.meta.glob eagerly loads every expression
// PNG at module-load time. This worktree checkout's .git is a file (not
// a directory), which breaks Vite's fs.allow root-detection and denies
// that glob's fetch outside the app/ dir. Stub the module — these tests
// exercise chat layout, not expression art.
vi.mock("../expressions", () => ({
  resolveFrameUrl: () => "",
}));

beforeAll(() => {
  if (!Element.prototype.scrollTo) {
    Element.prototype.scrollTo = function () {} as Element["scrollTo"];
  }
});

beforeEach(() => {
  vi.restoreAllMocks();
  vi.spyOn(bridge, "getBridgeCredentials").mockResolvedValue({
    port: 1234,
    authToken: "t",
  } as any);
  vi.spyOn(bridge, "newSession").mockResolvedValue("s_a" as any);
  vi.spyOn(bridge, "fetchChatHistory").mockResolvedValue({
    messages: [],
    next_before_turn: null,
  });
});

describe("ChatPanel layout", () => {
  it("messages container has data-testid='chat-messages'", () => {
    const { container } = render(<ChatPanel persona="nell" />);
    const list = container.querySelector('[data-testid="chat-messages"]');
    expect(list).not.toBeNull();
  });

  // A small basis, not auto: with auto, a long history takes the room of the cards and the staged files below it (#945).
  it("messages container starts from a small height and takes what is left", () => {
    const { container } = render(<ChatPanel persona="nell" />);
    const list = container.querySelector('[data-testid="chat-messages"]') as HTMLElement;
    expect(list.style.flex).toBe("1 1 72px");
    expect(list.style.minHeight).toMatch(/^0(px)?$/);
  });

  it("chat-panel outer div has bounded height so messages scroll rather than the panel growing", () => {
    const { container } = render(<ChatPanel persona="nell" />);
    const panel = container.querySelector(".chat-panel") as HTMLElement;
    expect(panel.style.height).toBeTruthy();
  });

  it("lets staged files shrink and scroll, so they never push the text box out of the panel", async () => {
    const { container, findByText } = render(<ChatPanel persona="nell" />);
    const input = container.querySelector('input[type="file"]') as HTMLInputElement;
    fireEvent.change(input, { target: { files: [new File(["x"], "note.txt", { type: "text/plain" })] } });
    await findByText("note.txt");
    const list = container.querySelector('[data-testid="staged-files"]') as HTMLElement;
    expect(list.style.flex).toBe("0 1 auto");
    expect(list.style.minHeight).toMatch(/^0(px)?$/);
    expect(list.style.overflowY).toBe("auto");
  });

  describe("when the chat gets shorter or taller", () => {
    let resized: () => void;
    let observed: Element[];
    let list: HTMLElement;
    let clientHeight: number;

    beforeEach(() => {
      observed = [];
      vi.stubGlobal(
        "ResizeObserver",
        class {
          constructor(callback: () => void) {
            resized = callback;
          }
          observe(element: Element) {
            observed.push(element);
          }
          disconnect() {}
        },
      );
      const { container } = render(<ChatPanel persona="nell" />);
      list = container.querySelector('[data-testid="chat-messages"]') as HTMLElement;
      clientHeight = 400;
      Object.defineProperty(list, "clientHeight", { get: () => clientHeight });
      Object.defineProperty(list, "scrollHeight", { get: () => 1000 });
    });

    afterEach(() => vi.unstubAllGlobals());

    const scrollTo = (top: number) => {
      list.scrollTop = top;
      fireEvent.scroll(list);
    };
    const resizeTo = (height: number) => {
      clientHeight = height;
      resized();
    };

    it("keeps the newest message in view", () => {
      scrollTo(600);
      resizeTo(150);
      expect(observed).toEqual([list]);
      expect(list.scrollTop).toBe(1000);
    });

    it("also while it is still on its way down to the newest message", () => {
      scrollTo(100);
      scrollTo(300);
      resizeTo(150);
      expect(list.scrollTop).toBe(1000);
    });

    it("stays where the user scrolled up to", () => {
      scrollTo(600);
      scrollTo(200);
      resizeTo(150);
      expect(list.scrollTop).toBe(200);
    });

    it("follows again once the user is back at the end", () => {
      scrollTo(600);
      scrollTo(200);
      scrollTo(600);
      resizeTo(150);
      expect(list.scrollTop).toBe(1000);
    });
  });
});
