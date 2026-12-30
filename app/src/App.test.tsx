// Boot-phase routing tests for App.tsx.
// Covers the four branches introduced in Bundle 9:
//   1. selected_persona set → skips listPersonas, starts bridge (no picker)
//   2. no selection, 0 personas → wizard
//   3. no selection, 1 persona → auto-selects, writeAppConfig called, no picker
//   4. no selection, ≥2 personas → picker shown

import { describe, it, expect, vi, afterEach, beforeEach } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import "@testing-library/jest-dom/vitest";

// ── Heavy Tauri / Tauri-window deps ──────────────────────────────────────────
vi.mock("@tauri-apps/api/window", () => ({
  getCurrentWindow: () => ({ startDragging: vi.fn() }),
}));

vi.mock("@tauri-apps/api/core", () => ({
  invoke: vi.fn(async () => undefined),
}));

// ── appConfig — boot logic under test ────────────────────────────────────────
// vi.mock() is hoisted to the top of the file, so factory-referenced vars
// must be created with vi.hoisted() to be available when the factory runs.
const {
  readAppConfig,
  writeAppConfig,
  listPersonas,
  ensureBridgeRunning,
  setAlwaysOnTop,
  brainLoginStatus,
  brainOverlayStatus,
  revertBrain,
  rollbackBrain,
  confirmBrainUpdate,
  nellbrainHomePath,
} = vi.hoisted(() => ({
  readAppConfig: vi.fn(),
  writeAppConfig: vi.fn(async () => undefined),
  listPersonas: vi.fn(),
  ensureBridgeRunning: vi.fn(async () => undefined),
  setAlwaysOnTop: vi.fn(async () => undefined),
  // Default authorized:true so these boot-routing tests never see the
  // brain-login banner — that's covered separately in App.brainLogin.test.tsx.
  brainLoginStatus: vi.fn(async () => ({ authorized: true })),
  brainOverlayStatus: vi.fn(async () => ({ active_commit: null as string | null, confirmed: true, undo: "revert" })),
  revertBrain: vi.fn(async () => undefined),
  rollbackBrain: vi.fn(async (_reason: string): Promise<string | null> => null),
  confirmBrainUpdate: vi.fn(async (_commit: string) => undefined),
  nellbrainHomePath: vi.fn(async (): Promise<string | null> => null),
}));

vi.mock("./appConfig", () => ({
  readAppConfig,
  writeAppConfig,
  listPersonas,
  ensureBridgeRunning,
  setAlwaysOnTop,
  brainLoginStatus,
  brainOverlayStatus,
  revertBrain,
  rollbackBrain,
  confirmBrainUpdate,
  nellbrainHomePath,
}));

// ── bridge ────────────────────────────────────────────────────────────────────
import type { PersonaState, RebuildNotice, TunablesNotice } from "./bridge";

const { fetchPersonaState, approvePendingWrite, declinePendingWrite } = vi.hoisted(() => {
  const baseState = (): PersonaState => ({
    persona: "test",
    emotions: {},
    body: null,
    interior: { dream: null, research: null, heartbeat: null, reflex: null },
    soul_highlight: null,
    connection: { provider: "claude-cli", model: null, last_heartbeat_at: null },
    mode: "live",
    recovering: false,
    felt_time_recovered: false,
  });
  return {
    fetchPersonaState: vi.fn(async (): Promise<PersonaState> => baseState()),
    approvePendingWrite: vi.fn(async () => ({ ok: true })),
    declinePendingWrite: vi.fn(async () => ({ ok: true })),
  };
});

vi.mock("./bridge", () => ({
  fetchPersonaState,
  approvePendingWrite,
  declinePendingWrite,
  // #456: the launch check and the crash watchdog read the bridge's status (no bridge in the way here).
  bridgeStatus: vi.fn(async () => ({ alive: "gone" })),
}));

// ── Heavy UI components that spawn their own effects ─────────────────────────
vi.mock("./components/NellAvatar", () => ({
  NellAvatar: () => <div data-testid="nell-avatar" />,
}));

vi.mock("./components/ChatPanel", () => ({
  ChatPanel: ({ uploadMaxBytes, waitingVoiceEdits, waitingMessages }: { uploadMaxBytes?: number | null; waitingVoiceEdits?: unknown; waitingMessages?: unknown }) => (
    <div
      data-testid="chat-panel"
      data-upload-max={String(uploadMaxBytes)}
      data-voice-edits={JSON.stringify(waitingVoiceEdits)}
      data-messages={JSON.stringify(waitingMessages)}
    />
  ),
}));

vi.mock("./components/LeftPanel", () => ({
  LeftPanel: () => <div data-testid="left-panel" />,
}));

vi.mock("./useSoulFlash", () => ({
  useSoulFlash: () => false,
}));

vi.mock("./wizard/Wizard", () => ({
  Wizard: () => <div data-testid="wizard" />,
}));

// PersonaPicker renders WizardAvatar which loads expressions — stub the Avatar.
vi.mock("./wizard/Avatar", () => ({
  WizardAvatar: () => null,
}));

// ── bridgeVersionCheck ────────────────────────────────────────────────────────
const { ensureBridgeCurrent } = vi.hoisted(() => ({
  ensureBridgeCurrent: vi.fn(
    async (): Promise<"ok" | "restarted" | "version_mismatch_unresolved" | "skipped"> => "ok",
  ),
}));

vi.mock("./bridgeVersionCheck", () => ({
  ensureBridgeCurrent,
  _resetForTests: vi.fn(),
}));

// ── useRestartBridge: real, with an optional override of what it returns (#456 review S9) ────────────────────
const { restartOverride } = vi.hoisted(() => ({
  restartOverride: { value: null as null | Record<string, unknown> },
}));

vi.mock("./hooks/useRestartBridge", async (importOriginal) => {
  const real = await importOriginal<typeof import("./hooks/useRestartBridge")>();
  return {
    ...real,
    useRestartBridge: (persona: string, mode: Parameters<typeof real.useRestartBridge>[1]) => {
      const r = real.useRestartBridge(persona, mode);
      return restartOverride.value ? { ...r, ...restartOverride.value } : r;
    },
  };
});

// ── Import App after all mocks are in place ───────────────────────────────────
import { invoke } from "@tauri-apps/api/core";
import App from "./App";
import { NOTICE_ROLLED_BACK } from "./brainRecovery";

function baseConfig(selected_persona: string | null = null) {
  return { selected_persona, always_on_top: false, reduced_motion: false };
}

describe("App boot routing", () => {
  beforeEach(() => {
    readAppConfig.mockReset();
    writeAppConfig.mockReset().mockResolvedValue(undefined);
    listPersonas.mockReset();
    // Default: bridge hangs in-flight so "starting-bridge" phase is observable.
    ensureBridgeRunning.mockReset().mockReturnValue(new Promise(() => undefined));
    setAlwaysOnTop.mockReset().mockResolvedValue(undefined);
    brainLoginStatus.mockReset().mockResolvedValue({ authorized: true });
  });

  afterEach(cleanup);

  it("selected_persona set → skips listPersonas, shows starting-bridge", async () => {
    readAppConfig.mockResolvedValue(baseConfig("nell"));

    render(<App />);

    await waitFor(() =>
      expect(screen.getByText(/Starting brain for nell/i)).toBeInTheDocument()
    );
    expect(listPersonas).not.toHaveBeenCalled();
  });

  it("no selection, 0 personas → wizard", async () => {
    readAppConfig.mockResolvedValue(baseConfig(null));
    listPersonas.mockResolvedValue([]);

    render(<App />);

    await waitFor(() =>
      expect(screen.getByTestId("wizard")).toBeInTheDocument()
    );
    expect(writeAppConfig).not.toHaveBeenCalled();
  });

  it("no selection, 1 persona → auto-selects, writeAppConfig called, no picker", async () => {
    readAppConfig.mockResolvedValue(baseConfig(null));
    listPersonas.mockResolvedValue([
      { name: "nell", last_opened_at: "2026-05-22T10:00:00Z", has_memories_db: true },
    ]);

    render(<App />);

    // Bridge is hanging → we land in starting-bridge with the auto-selected persona.
    await waitFor(() =>
      expect(screen.getByText(/Starting brain for nell/i)).toBeInTheDocument()
    );
    expect(writeAppConfig).toHaveBeenCalledWith(
      expect.objectContaining({ selected_persona: "nell" })
    );
    // PersonaPicker ("Which Kindled?") must not appear.
    expect(screen.queryByText(/Which Kindled/i)).not.toBeInTheDocument();
  });

  it("version_mismatch_unresolved → shows inline version-mismatch notice in ready state", async () => {
    readAppConfig.mockResolvedValue(baseConfig("nell"));
    ensureBridgeRunning.mockResolvedValue(undefined);
    ensureBridgeCurrent.mockResolvedValue("version_mismatch_unresolved");

    render(<App />);

    await waitFor(() =>
      expect(screen.getByText(/different version/i)).toBeInTheDocument()
    );
  });

  it("(#456 review S9) a restart's stop display and offer show over the main screen, wherever the user is", async () => {
    readAppConfig.mockResolvedValue(baseConfig("nell"));
    ensureBridgeRunning.mockResolvedValue(undefined);
    ensureBridgeCurrent.mockResolvedValue("ok");
    restartOverride.value = {
      state: "stopping",
      progress: "Stopping. Waiting for 1 task to finish: soul review.",
      offerHardExit: true,
      offerText: "Still waiting for 1 task after 3 minutes: soul review. Hard exit now?",
    };
    try {
      render(<App />);
      await waitFor(() => expect(screen.getByTestId("chat-panel")).toBeInTheDocument());
      // The Connection panel (inside the stubbed LeftPanel) is not open: the display is the app's own.
      const display = screen.getByTestId("stop-progress");
      expect(display).toHaveTextContent("Stopping. Waiting for 1 task to finish: soul review.");
      expect(display).toHaveStyle({ position: "fixed" });
      expect(screen.getByText("Hard exit")).toBeInTheDocument();
      expect(screen.getByText("Keep waiting")).toBeInTheDocument();
    } finally {
      restartOverride.value = null;
    }
  });

  it("no selection, ≥2 personas → picker shown", async () => {
    readAppConfig.mockResolvedValue(baseConfig(null));
    listPersonas.mockResolvedValue([
      { name: "nell",   last_opened_at: "2026-05-22T10:00:00Z", has_memories_db: true },
      { name: "canary", last_opened_at: "2026-05-23T09:00:00Z", has_memories_db: true },
    ]);

    render(<App />);

    await waitFor(() =>
      expect(screen.getByText(/Which Kindled/i)).toBeInTheDocument()
    );
    expect(screen.getByText(/nell/)).toBeInTheDocument();
    expect(screen.getByText(/canary/)).toBeInTheDocument();
    expect(writeAppConfig).not.toHaveBeenCalled();
  });
});

describe("App pending-write cards", () => {
  beforeEach(() => {
    readAppConfig.mockReset().mockResolvedValue(baseConfig("nell"));
    writeAppConfig.mockReset().mockResolvedValue(undefined);
    listPersonas.mockReset();
    ensureBridgeRunning.mockReset().mockResolvedValue(undefined);
    ensureBridgeCurrent.mockReset().mockResolvedValue("ok");
    setAlwaysOnTop.mockReset().mockResolvedValue(undefined);
    brainLoginStatus.mockReset().mockResolvedValue({ authorized: true });
    approvePendingWrite.mockClear();
    declinePendingWrite.mockClear();
    fetchPersonaState.mockReset().mockResolvedValue({
      persona: "nell",
      emotions: {},
      body: null,
      interior: { dream: null, research: null, heartbeat: null, reflex: null },
      soul_highlight: null,
      connection: { provider: "claude-cli", model: null, last_heartbeat_at: null },
      mode: "live",
      recovering: false,
      felt_time_recovered: false,
      pending_writes: [
        {
          id: "w_1",
          op: "create",
          path: "/Users/h/note.md",
          preview: "draft body",
          truncated: false,
          proposed_at: "2026-06-14T12:00:00+00:00",
        },
      ],
    });
  });

  afterEach(cleanup);

  it("renders a PendingWriteCard and approve calls the bridge helper", async () => {
    const { fireEvent } = await import("@testing-library/react");
    render(<App />);

    await waitFor(() =>
      expect(screen.getByText(/note\.md/)).toBeInTheDocument()
    );
    fireEvent.click(screen.getByText(/approve/i));
    await waitFor(() =>
      expect(approvePendingWrite).toHaveBeenCalledWith("nell", "w_1")
    );
  });
});

describe("App tunables notice (#462)", () => {
  // Typed as PersonaState (fetchPersonaState resolves to one): `mode` stays the literal "live" and the notice is a TunablesNotice.
  const stateWith = (tunables_notice?: TunablesNotice | null): PersonaState => ({
    persona: "nell",
    emotions: {},
    body: null,
    interior: { dream: null, research: null, heartbeat: null, reflex: null },
    soul_highlight: null,
    connection: { provider: "claude-cli", model: null, last_heartbeat_at: null },
    mode: "live",
    recovering: false,
    felt_time_recovered: false,
    ...(tunables_notice === undefined ? {} : { tunables_notice }),
  });

  beforeEach(() => {
    readAppConfig.mockReset().mockResolvedValue(baseConfig("nell"));
    writeAppConfig.mockReset().mockResolvedValue(undefined);
    listPersonas.mockReset();
    ensureBridgeRunning.mockReset().mockResolvedValue(undefined);
    ensureBridgeCurrent.mockReset().mockResolvedValue("ok");
    setAlwaysOnTop.mockReset().mockResolvedValue(undefined);
    brainLoginStatus.mockReset().mockResolvedValue({ authorized: true });
  });

  afterEach(cleanup);

  const cases: Array<[TunablesNotice, RegExp]> = [
    [{ kind: "unreadable", line: 7, column: 12, reason: "Invalid statement" }, /tunables\.toml\) has a problem at line 7, column 12 \(Invalid statement\)/],
    [{ kind: "unreadable", line: null, column: null, reason: null }, /Fix the file to use your settings again/],
  ];

  it.each(cases)("shows the notice for %j", async (notice, text) => {
    fetchPersonaState.mockReset().mockResolvedValue(stateWith(notice));
    render(<App />);

    const el = await screen.findByTestId("tunables-notice");
    expect(el).toHaveTextContent(text);
  });

  it.each<[TunablesNotice | null | undefined]>([[null], [undefined]])("shows no notice when the field is %s", async (notice) => {
    fetchPersonaState.mockReset().mockResolvedValue(stateWith(notice));
    render(<App />);

    await waitFor(() => expect(fetchPersonaState).toHaveBeenCalled());
    expect(screen.queryByTestId("tunables-notice")).toBeNull();
  });
});

describe("App upload cap (#560)", () => {
  const stateWith = (extra: Partial<PersonaState> = {}): PersonaState => ({
    persona: "nell",
    emotions: {},
    body: null,
    interior: { dream: null, research: null, heartbeat: null, reflex: null },
    soul_highlight: null,
    connection: { provider: "claude-cli", model: null, last_heartbeat_at: null },
    mode: "live",
    ...extra,
  });

  beforeEach(() => {
    readAppConfig.mockReset().mockResolvedValue(baseConfig("nell"));
    ensureBridgeRunning.mockReset().mockResolvedValue(undefined);
    ensureBridgeCurrent.mockReset().mockResolvedValue("ok");
    brainLoginStatus.mockReset().mockResolvedValue({ authorized: true });
    vi.useFakeTimers({ shouldAdvanceTime: true });
  });

  afterEach(() => {
    cleanup();
    vi.useRealTimers();
  });

  it("gives the chat panel the cap of the latest poll, and none for a bridge that sends none", async () => {
    fetchPersonaState.mockReset().mockResolvedValue(stateWith({ upload_max_bytes: 1500 }));
    render(<App />);
    const panel = await screen.findByTestId("chat-panel");
    await waitFor(() => expect(panel).toHaveAttribute("data-upload-max", "1500"));

    // The setting was changed (or the bridge restarted with a new one): the poll that already runs carries it.
    fetchPersonaState.mockResolvedValue(stateWith({ upload_max_bytes: 900 }));
    await act(() => vi.advanceTimersByTimeAsync(5000));
    await waitFor(() => expect(panel).toHaveAttribute("data-upload-max", "900"));

    fetchPersonaState.mockResolvedValue(stateWith());
    await act(() => vi.advanceTimersByTimeAsync(5000));
    await waitFor(() => expect(panel).toHaveAttribute("data-upload-max", "undefined"));
  });

  it("gives the chat panel the voice edits waiting for an answer (#925)", async () => {
    const edit = { audit_id: "a", body: "why", diff: null, old_text: "old", new_text: "new", cannot_apply: null };
    fetchPersonaState.mockReset().mockResolvedValue(stateWith({ voice_edits_waiting: [edit] }));
    render(<App />);
    const panel = await screen.findByTestId("chat-panel");
    await waitFor(() => expect(panel).toHaveAttribute("data-voice-edits", JSON.stringify([edit])));
  });

  it("gives the chat panel her messages waiting for an answer (#936)", async () => {
    const message = { audit_id: "a", body: "hello", urgency: "quiet" as const, state: "read" as const, timestamp: "2026-12-25T10:00:00+00:00" };
    fetchPersonaState.mockReset().mockResolvedValue(stateWith({ messages_waiting: [message] }));
    render(<App />);
    const panel = await screen.findByTestId("chat-panel");
    await waitFor(() => expect(panel).toHaveAttribute("data-messages", JSON.stringify([message])));
  });
});

describe("App rebuild notice (HRF)", () => {
  // Typed as PersonaState (fetchPersonaState resolves to one), as the tunables describe does, so `tsc` checks the field.
  // A local helper on purpose: the tunables describe above stays untouched.
  const stateWith = (extra: Partial<PersonaState> = {}): PersonaState => ({
    persona: "nell",
    emotions: {},
    body: null,
    interior: { dream: null, research: null, heartbeat: null, reflex: null },
    soul_highlight: null,
    connection: { provider: "claude-cli", model: null, last_heartbeat_at: null },
    mode: "live",
    recovering: false,
    felt_time_recovered: false,
    ...extra,
  });

  const tunables: TunablesNotice = { kind: "unreadable", line: 7, column: 12, reason: "Invalid statement" };

  beforeEach(() => {
    readAppConfig.mockReset().mockResolvedValue(baseConfig("nell"));
    writeAppConfig.mockReset().mockResolvedValue(undefined);
    listPersonas.mockReset();
    ensureBridgeRunning.mockReset().mockResolvedValue(undefined);
    ensureBridgeCurrent.mockReset().mockResolvedValue("ok");
    setAlwaysOnTop.mockReset().mockResolvedValue(undefined);
    brainLoginStatus.mockReset().mockResolvedValue({ authorized: true });
  });

  afterEach(cleanup);

  it("shows the reason, that the saved feelings are in use, and the log path", async () => {
    const notice: RebuildNotice = { reason: "the first rebuild failed (OSError: disk full)", log_path: "/logs/runtime-nell.log" };
    fetchPersonaState.mockReset().mockResolvedValue(stateWith({ rebuild_notice: notice }));
    render(<App />);

    const el = await screen.findByTestId("rebuild-notice");
    expect(el).toHaveAttribute("role", "status");
    expect(el.textContent).toBe(
      "Nell's feelings could not be brought up to date: the first rebuild failed (OSError: disk full). " +
        "The app is using the ones saved before. Details are in the log: /logs/runtime-nell.log.",
    );
  });

  it("names the persona by the capitalized name the window shows, not the folder name raw", async () => {
    // The config persona ("wes") differs from state.persona ("nell"), so the name can only come from the Ready prop.
    readAppConfig.mockReset().mockResolvedValue(baseConfig("wes"));
    fetchPersonaState
      .mockReset()
      .mockResolvedValue(stateWith({ rebuild_notice: { reason: "the update stopped", log_path: null } }));
    render(<App />);

    const el = await screen.findByTestId("rebuild-notice");
    expect(el.textContent).toBe(
      "Wes's feelings could not be brought up to date: the update stopped. The app is using the ones saved before.",
    );
    expect(el.textContent).not.toContain("wes's");
    expect(el.textContent).not.toContain("Nell");
  });

  it("shows the message without a path when log_path is null", async () => {
    fetchPersonaState
      .mockReset()
      .mockResolvedValue(stateWith({ rebuild_notice: { reason: "the update stopped", log_path: null } }));
    render(<App />);

    const el = await screen.findByTestId("rebuild-notice");
    expect(el.textContent).toBe(
      "Nell's feelings could not be brought up to date: the update stopped. The app is using the ones saved before.",
    );
  });

  it.each<[RebuildNotice | null | undefined]>([[null], [undefined]])("shows no notice when the field is %s", async (notice) => {
    fetchPersonaState.mockReset().mockResolvedValue(stateWith(notice === undefined ? {} : { rebuild_notice: notice }));
    render(<App />);

    await screen.findByTestId("chat-panel"); // the ready screen has rendered
    expect(screen.queryByTestId("rebuild-notice")).toBeNull();
  });

  it("shows both notices, the tunables one first and as before, the rebuild one after it", async () => {
    fetchPersonaState.mockReset().mockResolvedValue(
      stateWith({ tunables_notice: tunables, rebuild_notice: { reason: "x", log_path: "/p" } }),
    );
    render(<App />);

    const rebuild = await screen.findByTestId("rebuild-notice");
    const tun = screen.getByTestId("tunables-notice");
    expect(tun).toHaveAttribute("role", "status");
    expect(tun).toHaveTextContent(/tunables\.toml\) has a problem at line 7, column 12 \(Invalid statement\)/);
    expect(tun.compareDocumentPosition(rebuild) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("goes when a later poll no longer carries the notice", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      fetchPersonaState
        .mockReset()
        .mockResolvedValueOnce(stateWith({ rebuild_notice: { reason: "x", log_path: "/p" } })) // poll 1: shown
        .mockResolvedValue(stateWith({ rebuild_notice: null })); // poll 2+: cleared

      render(<App />);
      await screen.findByTestId("rebuild-notice");

      await vi.advanceTimersByTimeAsync(5000); // poll 2
      await waitFor(() => expect(screen.queryByTestId("rebuild-notice")).toBeNull());
    } finally {
      vi.useRealTimers();
    }
  });

  it("cannot be closed: the block holds no button", async () => {
    fetchPersonaState.mockReset().mockResolvedValue(stateWith({ rebuild_notice: { reason: "x", log_path: "/p" } }));
    render(<App />);

    const el = await screen.findByTestId("rebuild-notice");
    expect(within(el).queryAllByRole("button")).toHaveLength(0);
  });
});

describe("App database repair notice (#838)", () => {
  let noted = true;

  beforeEach(() => {
    noted = true;
    vi.mocked(invoke).mockImplementation(async (cmd) =>
      cmd === "read_damage_note" && noted ? { damage: { databases: ["memories.db"] }, ask: [], info: [] } : undefined,
    );
    readAppConfig.mockReset().mockResolvedValue(baseConfig("nell"));
    writeAppConfig.mockReset().mockResolvedValue(undefined);
    listPersonas.mockReset();
    ensureBridgeCurrent.mockReset().mockResolvedValue("ok");
    setAlwaysOnTop.mockReset().mockResolvedValue(undefined);
    brainLoginStatus.mockReset().mockResolvedValue({ authorized: true });
    fetchPersonaState.mockReset().mockRejectedValue(new Error("bridge down"));
  });

  afterEach(() => {
    cleanup();
    vi.useRealTimers();
    vi.mocked(invoke).mockImplementation(async () => undefined);
  });

  it.each([
    ["the launch screen", () => new Promise<undefined>(() => undefined), "damage-notice"],
    ["the main screen", async () => undefined, "chat-panel"],
  ])("shows on %s while the note exists, and goes with it", async (_name, start, screenMark) => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    ensureBridgeRunning.mockReset().mockImplementation(start);
    render(<App />);
    await screen.findByTestId(screenMark); // the launch screen has a notice of its own: be on the screen under test
    expect(await screen.findByTestId("damage-notice")).toHaveTextContent("memories.db");

    noted = false;
    await vi.advanceTimersByTimeAsync(6000);
    await waitFor(() => expect(screen.queryByTestId("damage-notice")).toBeNull());
  });

  it("asks on the launch-failed screen, and a yes is followed by a Retry", async () => {
    vi.mocked(invoke).mockImplementation(async (cmd) =>
      cmd === "read_damage_note" ? { damage: null, ask: ["persona_config.json"], info: [] } : undefined,
    );
    ensureBridgeRunning.mockReset().mockRejectedValue(new Error("supervisor start failed (exit 1): cannot read"));
    brainOverlayStatus.mockResolvedValue({ active_commit: null, confirmed: true, undo: "revert" });
    render(<App />);
    await screen.findByText(/Brain startup needs attention/);
    fireEvent.click(await screen.findByRole("button", { name: "Yes" }));
    await waitFor(() => expect(ensureBridgeRunning).toHaveBeenCalledTimes(2));
  });
});

describe("App embedding download notice (#833)", () => {
  const stateWith = (extra: Partial<PersonaState> = {}): PersonaState => ({
    persona: "nell",
    emotions: {},
    body: null,
    interior: { dream: null, research: null, heartbeat: null, reflex: null },
    soul_highlight: null,
    connection: { provider: "claude-cli", model: null, last_heartbeat_at: null },
    mode: "live",
    recovering: false,
    felt_time_recovered: false,
    ...extra,
  });

  beforeEach(() => {
    readAppConfig.mockReset().mockResolvedValue(baseConfig("nell"));
    writeAppConfig.mockReset().mockResolvedValue(undefined);
    listPersonas.mockReset();
    ensureBridgeRunning.mockReset().mockResolvedValue(undefined);
    ensureBridgeCurrent.mockReset().mockResolvedValue("ok");
    setAlwaysOnTop.mockReset().mockResolvedValue(undefined);
    brainLoginStatus.mockReset().mockResolvedValue({ authorized: true });
  });

  afterEach(cleanup);

  it("shows the downloading text in the notice box, with no button", async () => {
    fetchPersonaState
      .mockReset()
      .mockResolvedValue(stateWith({ embedding_download_notice: { state: "downloading", size_gb: 2.24 } }));
    render(<App />);

    const el = await screen.findByTestId("embedding-download-notice");
    expect(el).toHaveAttribute("role", "status");
    expect(el.textContent).toBe(
      "Downloading the memory search model (2.2 GB). Memory search uses keywords until it finishes.",
    );
    expect(within(el).queryAllByRole("button")).toHaveLength(0);
  });

  it("shows the failed text", async () => {
    fetchPersonaState
      .mockReset()
      .mockResolvedValue(stateWith({ embedding_download_notice: { state: "failed", size_gb: null } }));
    render(<App />);

    const el = await screen.findByTestId("embedding-download-notice");
    expect(el.textContent).toBe(
      "The memory search model could not be downloaded. Memory search uses keywords only, and the download will be tried again.",
    );
  });

  it.each<[PersonaState["embedding_download_notice"]]>([[null], [undefined]])(
    "shows no notice when the field is %s",
    async (notice) => {
      fetchPersonaState
        .mockReset()
        .mockResolvedValue(stateWith(notice === undefined ? {} : { embedding_download_notice: notice }));
      render(<App />);

      await screen.findByTestId("chat-panel");
      expect(screen.queryByTestId("embedding-download-notice")).toBeNull();
    },
  );
});

describe("App presence column (glass redesign)", () => {
  beforeEach(() => {
    readAppConfig.mockReset().mockResolvedValue(baseConfig("nell"));
    writeAppConfig.mockReset().mockResolvedValue(undefined);
    listPersonas.mockReset();
    ensureBridgeRunning.mockReset().mockResolvedValue(undefined);
    ensureBridgeCurrent.mockReset().mockResolvedValue("ok");
    setAlwaysOnTop.mockReset().mockResolvedValue(undefined);
    brainLoginStatus.mockReset().mockResolvedValue({ authorized: true });
  });

  afterEach(cleanup);

  it("derives a humanized status line from the top-2 emotions", async () => {
    fetchPersonaState.mockReset().mockResolvedValue({
      persona: "nell",
      emotions: { creative_hunger: 8.2, rest_need: 6.1, joy: 1.0 },
      body: null,
      interior: { dream: null, research: null, heartbeat: null, reflex: null },
      soul_highlight: null,
      connection: { provider: "claude-cli", model: null, last_heartbeat_at: null },
      mode: "live",
      recovering: false,
      felt_time_recovered: false,
    });

    render(<App />);

    await waitFor(() =>
      expect(screen.getByText(/creative hunger/)).toBeInTheDocument(),
    );
    expect(screen.getByText(/rest need/)).toBeInTheDocument();
  });

  it("shows the background-work label and one job, cleared when none run", async () => {
    // ram-spike-fix INC-11 follow-up (spec §6, S15/S23/S38; owner-set
    // wording + layout). One running job: the label line, then
    // "<name> (<descriptor>)" on its own line below it.
    const runningState = (jobs: { name: string; running_for_seconds: number }[]) => ({
      persona: "nell",
      emotions: {},
      body: null,
      interior: { dream: null, research: null, heartbeat: null, reflex: null },
      soul_highlight: null,
      connection: { provider: "claude-cli", model: null, last_heartbeat_at: null },
      mode: "live" as const,
      recovering: false,
      felt_time_recovered: false,
      background_jobs: jobs,
    });

    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      fetchPersonaState
        .mockReset()
        .mockResolvedValueOnce(runningState([{ name: "compaction", running_for_seconds: 5 }])) // poll 1: running
        .mockResolvedValue(runningState([])); // poll 2+: cleared

      render(<App />);
      await waitFor(() =>
        expect(screen.getByText("Current background tasks:")).toBeInTheDocument(),
      );
      expect(screen.getByText("compaction (conversation compaction)")).toBeInTheDocument();

      await vi.advanceTimersByTimeAsync(5000); // poll 2
      await waitFor(() =>
        expect(screen.queryByText("Current background tasks:")).not.toBeInTheDocument(),
      );
      expect(screen.queryByText(/conversation compaction/)).not.toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it("renders 3 jobs one per line, longest-running first, in the bridge's given order", async () => {
    // The bridge already orders `background_jobs` longest-running first
    // (brain/bridge/background_jobs.snapshot_with_elapsed) — the app must
    // render that order as given, not re-sort it.
    fetchPersonaState.mockReset().mockResolvedValue({
      persona: "nell",
      emotions: {},
      body: null,
      interior: { dream: null, research: null, heartbeat: null, reflex: null },
      soul_highlight: null,
      connection: { provider: "claude-cli", model: null, last_heartbeat_at: null },
      mode: "live",
      recovering: false,
      felt_time_recovered: false,
      background_jobs: [
        { name: "heartbeat", running_for_seconds: 42.0 }, // longest-running -> first
        { name: "compaction", running_for_seconds: 8.5 },
        { name: "pass2", running_for_seconds: 1.2 }, // most recent -> last
      ],
    });

    render(<App />);

    await waitFor(() =>
      expect(screen.getByText("Current background tasks:")).toBeInTheDocument(),
    );
    const container = screen.getByText("Current background tasks:").parentElement;
    expect(container).not.toBeNull();
    const lines = Array.from(container!.children).map((el) => el.textContent);
    expect(lines).toEqual([
      "Current background tasks:",
      "heartbeat (heartbeat)",
      "compaction (conversation compaction)",
      "pass2 (follow-up memory pass)",
    ]);
  });

  it("renders no background-work line when the field is absent (older bridge)", async () => {
    fetchPersonaState.mockReset().mockResolvedValue({
      persona: "nell",
      emotions: {},
      body: null,
      interior: { dream: null, research: null, heartbeat: null, reflex: null },
      soul_highlight: null,
      connection: { provider: "claude-cli", model: null, last_heartbeat_at: null },
      mode: "live",
      recovering: false,
      felt_time_recovered: false,
    });

    render(<App />);

    await waitFor(() => expect(screen.getByText(/Nell/)).toBeInTheDocument());
    expect(screen.queryByText("Current background tasks:")).not.toBeInTheDocument();
  });
});

describe("App launch recovery (#335)", () => {
  beforeEach(() => {
    readAppConfig.mockReset().mockResolvedValue(baseConfig("nell"));
    ensureBridgeRunning.mockReset();
    brainOverlayStatus.mockReset();
    revertBrain.mockReset().mockResolvedValue(undefined);
    rollbackBrain.mockReset().mockResolvedValue(null);
    setAlwaysOnTop.mockReset().mockResolvedValue(undefined);
    brainLoginStatus.mockReset().mockResolvedValue({ authorized: true });
  });

  afterEach(cleanup);

  it("a proven brain update that won't start offers the release brain, which then starts", async () => {
    ensureBridgeRunning.mockRejectedValueOnce(new Error("supervisor_start_timeout")).mockResolvedValue(undefined);
    brainOverlayStatus
      .mockResolvedValueOnce({ active_commit: "a".repeat(40), confirmed: true, undo: "rollback" })
      .mockResolvedValue({ active_commit: null, confirmed: true, undo: "revert" });

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Use the release brain" }));

    await waitFor(() => expect(revertBrain).toHaveBeenCalledTimes(1));
    await waitFor(() =>
      expect(screen.queryByText(/Brain startup needs attention/)).not.toBeInTheDocument(),
    );
    expect(rollbackBrain).not.toHaveBeenCalled();
    expect(ensureBridgeRunning).toHaveBeenCalledTimes(2);
  });

  it("switching to the release brain shows progress, not a clickable error screen", async () => {
    ensureBridgeRunning.mockRejectedValueOnce(new Error("supervisor_start_timeout")).mockResolvedValue(undefined);
    brainOverlayStatus
      .mockResolvedValueOnce({ active_commit: "a".repeat(40), confirmed: true, undo: "rollback" })
      .mockResolvedValue({ active_commit: null, confirmed: true, undo: "revert" });
    let release!: () => void;
    revertBrain.mockReturnValueOnce(
      new Promise<undefined>((resolve) => {
        release = () => resolve(undefined);
      }),
    );

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Use the release brain" }));

    expect(await screen.findByText(/Starting brain for nell/i)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Use the release brain" })).not.toBeInTheDocument();
    release();
    await waitFor(() => expect(ensureBridgeRunning).toHaveBeenCalledTimes(2));
  });

  it("without an active overlay the error screen has no release-brain button", async () => {
    ensureBridgeRunning.mockRejectedValue(new Error("supervisor_start_timeout"));
    brainOverlayStatus.mockResolvedValue({ active_commit: null, confirmed: true, undo: "revert" });

    render(<App />);
    await screen.findByText(/Brain startup needs attention/);
    expect(screen.queryByRole("button", { name: "Use the release brain" })).not.toBeInTheDocument();
  });

  it("an unproven update that won't start rolls back by itself and says so", async () => {
    ensureBridgeRunning.mockRejectedValueOnce(new Error("boom")).mockResolvedValue(undefined);
    rollbackBrain.mockResolvedValueOnce("a".repeat(40)); // landed on the earlier build
    brainOverlayStatus
      .mockResolvedValueOnce({ active_commit: "b".repeat(40), confirmed: false, undo: "rollback" })
      .mockResolvedValue({ active_commit: "a".repeat(40), confirmed: true, undo: "revert" });

    render(<App />);
    expect(await screen.findByText(NOTICE_ROLLED_BACK)).toBeInTheDocument();
    expect(rollbackBrain).toHaveBeenCalledWith("unconfirmed overlay failed to start at launch");

    fireEvent.click(screen.getByRole("button", { name: "Dismiss notice" }));
    expect(screen.queryByText(NOTICE_ROLLED_BACK)).not.toBeInTheDocument();
  });
});
