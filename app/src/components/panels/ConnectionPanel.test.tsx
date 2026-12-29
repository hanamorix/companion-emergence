// Component tests for ConnectionPanel — addresses 2026-05-08 audit P4-2
// (frontend test coverage beyond smoke). Verifies that the status
// banner surfaces real degraded modes and state-poll errors so the
// audit's "user can't tell something's broken" scenario can't regress.
//
// Also covers the auto-update UI (Phase 4): idle, checking, up-to-date,
// update available, error, download, and ready states.

import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { act, cleanup, render, screen, fireEvent, waitFor } from "@testing-library/react";
import "@testing-library/jest-dom/vitest";
import capability from "../../../src-tauri/capabilities/default.json";

// ── mocks ──────────────────────────────────────────────────────────

vi.mock("@tauri-apps/api/core", () => ({
  invoke: vi.fn(async () => ({
    success: true,
    stdout: "service installed",
    stderr: "",
    exit_code: 0,
  })),
}));

vi.mock("../../platform", () => ({
  getClientPlatform: vi.fn(() => "macos"),
  platformLabel: (platform: string) => platform === "macos" ? "macOS" : platform === "windows" ? "Windows" : platform === "linux" ? "Linux" : "this platform",
  supportsNellCliShortcut: (platform: string) => platform === "macos" || platform === "linux" || platform === "windows",
  detectInstallShape: vi.fn(async () => "native"),
}));

const { check } = vi.hoisted(() => ({
  check: vi.fn(),
}));

vi.mock("@tauri-apps/plugin-updater", () => ({
  check,
  // Update class for the "available" state
  Update: class {},
}));

vi.mock("@tauri-apps/api/app", () => ({
  getVersion: vi.fn(async () => "0.0.42"),
}));

vi.mock("./BrainUpdateRow", () => ({
  BrainUpdateRow: ({ checkToken }: { checkToken: number }) => (
    <div data-testid="brain-row">token {checkToken}</div>
  ),
}));

import { ConnectionPanel } from "./ConnectionPanel";
import type { PersonaState } from "../../bridge";
import { getClientPlatform, detectInstallShape } from "../../platform";
import type { Update } from "@tauri-apps/plugin-updater";
import { invoke } from "@tauri-apps/api/core";
import * as restartModule from "../../hooks/useRestartBridge";
import { getVersion } from "@tauri-apps/api/app";

function baseState(overrides: Partial<PersonaState> = {}): PersonaState {
  return {
    persona: "test",
    emotions: { love: 9.5 },
    body: null,
    interior: { dream: null, research: null, heartbeat: null, reflex: null },
    soul_highlight: null,
    connection: {
      provider: "claude-cli",
      model: "claude-sonnet-4-6",
      last_heartbeat_at: new Date().toISOString(),
    },
    mode: "live",
    ...overrides,
  };
}

function fakeUpdate(version = "0.0.12"): Update {
  return {
    version,
    body: "release notes",
    date: "2026-05-14T00:00:00Z",
    downloadAndInstall: vi.fn(),
    download: vi.fn(),
    install: vi.fn(),
  } as unknown as Update;
}

// ── StatusBanner tests ─────────────────────────────────────────────

describe("ConnectionPanel — StatusBanner (P3-6 + P4-2)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(getClientPlatform).mockReturnValue("macos");
  });
  afterEach(() => {
    cleanup();
  });

  it("does not render the status banner when mode is live and no error", () => {
    render(<ConnectionPanel state={baseState()} persona="test" />);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("renders a hard-error banner when mode is bridge_down", () => {
    render(
      <ConnectionPanel state={baseState({ mode: "bridge_down" })} persona="test" />,
    );
    const banner = screen.getByRole("alert");
    expect(banner).toBeInTheDocument();
    expect(banner.textContent).toMatch(/bridge offline/i);
  });

  it("renders a hard-error banner when mode is offline", () => {
    render(
      <ConnectionPanel state={baseState({ mode: "offline" })} persona="test" />,
    );
    const banner = screen.getByRole("alert");
    expect(banner.textContent).toMatch(/offline/i);
  });

  it("renders an amber warning banner when mode is provider_down", () => {
    render(
      <ConnectionPanel
        state={baseState({ mode: "provider_down" })}
        persona="test"
      />,
    );
    const banner = screen.getByRole("alert");
    expect(banner.textContent).toMatch(/provider unreachable/i);
  });

  it("(#456 C25) says the background work restarted, with the error", () => {
    render(
      <ConnectionPanel
        state={baseState({
          supervisor: {
            state: "restarted",
            restarts: 1,
            last_error: "RuntimeError: tick failed",
            last_error_at: "2026-10-19T12:00:00+00:00",
          },
        })}
        persona="test"
      />,
    );
    const banner = screen.getByRole("alert");
    expect(banner.textContent).toMatch(/background work restarted/i);
    expect(banner.textContent).toMatch(/RuntimeError: tick failed/);
  });

  it("(#456 C25) says the background work stopped after repeated errors, chat still works", () => {
    render(
      <ConnectionPanel
        state={baseState({
          supervisor: {
            state: "failed",
            restarts: 1,
            last_error: "RuntimeError: again",
            last_error_at: "2026-10-19T12:00:00+00:00",
          },
        })}
        persona="test"
      />,
    );
    const banner = screen.getByRole("alert");
    expect(banner.textContent).toMatch(/background work stopped/i);
    expect(banner.textContent).toMatch(/chat still works/i);
    expect(banner.textContent).toMatch(/RuntimeError: again/);
  });

  it("(#456 C25) shows no banner while the background work runs normally", () => {
    render(
      <ConnectionPanel
        state={baseState({
          supervisor: { state: "running", restarts: 0, last_error: null, last_error_at: null },
        })}
        persona="test"
      />,
    );
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("surfaces stateError even when mode is live", () => {
    render(
      <ConnectionPanel
        state={baseState()}
        persona="test"
        stateError="ECONNREFUSED 127.0.0.1:55703"
      />,
    );
    const banner = screen.getByRole("alert");
    expect(banner.textContent).toMatch(/state poll failed/i);
    expect(banner.textContent).toMatch(/ECONNREFUSED/);
  });

  it("renders the install supervisor button on macOS", () => {
    render(<ConnectionPanel state={baseState()} persona="test" />);
    expect(
      screen.getByRole("button", { name: /install launchd supervisor/i }),
    ).toBeInTheDocument();
  });

  it("shows the Task Scheduler supervisor button (not launchd) and the nell shortcut button on Windows", () => {
    vi.mocked(getClientPlatform).mockReturnValue("windows");
    render(<ConnectionPanel state={baseState()} persona="test" />);

    // Supervisor is now supported on Windows via Task Scheduler — launchd button stays macOS-only,
    // but the Windows supervisor button IS present.
    expect(screen.queryByRole("button", { name: /install launchd supervisor/i })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /install Task Scheduler supervisor/i })).toBeInTheDocument();
    // The Terminal shortcut now exists on Windows too (#408).
    expect(screen.getByRole("button", { name: /install nell to your PATH/i })).toBeInTheDocument();
    expect(screen.queryByText(/macOS-only right now/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/No action needed for normal app use/i)).not.toBeInTheDocument();
  });

  it("shows calm unsupported notes instead of macOS install buttons on Linux (supervisor now supported on Linux — this test updated in Phase 3.2)", () => {
    vi.mocked(getClientPlatform).mockReturnValue("linux");
    render(<ConnectionPanel state={baseState()} persona="test" />);

    // Linux now has its own systemd install button — launchd button should not appear
    expect(screen.queryByRole("button", { name: /install launchd supervisor/i })).not.toBeInTheDocument();
    // But the systemd button IS present
    expect(screen.getByRole("button", { name: /install systemd supervisor/i })).toBeInTheDocument();
    // And so is the nell shortcut button, enabled (#408)
    const cli = screen.getByRole("button", { name: /install nell to ~\/\.local\/bin/i });
    expect(cli).toBeEnabled();
    expect(screen.queryByText(/No action needed for normal app use/i)).not.toBeInTheDocument();
  });

  it("shows they/them as the default, in the label and the picker, when pronouns are unset", () => {
    render(<ConnectionPanel state={baseState()} persona="test" />);
    expect(screen.getByText("they/them (default)")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "change pronouns" }));
    expect(screen.getByRole("radio", { name: "they/them" })).toBeChecked();
  });

  it("renders the privacy row marked accent (local-only)", () => {
    render(<ConnectionPanel state={baseState()} persona="test" />);
    expect(screen.getByText(/local-only/i)).toBeInTheDocument();
  });

  // v0.0.14: bridge restart button integration. The button must only
  // appear inside StatusBanner when kind === "error" (bridge_down /
  // offline / stateError) — warning-kind banners (provider_down) and
  // healthy state should not surface it.
  it("renders RestartBridgeButton inside the banner when kind === error", () => {
    render(
      <ConnectionPanel state={baseState({ mode: "bridge_down" })} persona="test" />,
    );
    const banner = screen.getByRole("alert");
    // #456 (Q-A): the button's idle label is now "Restart the brain" (no session is ended by a restart).
    expect(banner).toHaveTextContent(/restart the brain/i);
  });

  it("does not render RestartBridgeButton when mode is healthy", () => {
    render(<ConnectionPanel state={baseState()} persona="test" />);
    expect(
      screen.queryByRole("button", { name: /restart the brain/i }),
    ).not.toBeInTheDocument();
  });

  it("does not render RestartBridgeButton on warning-kind banners (provider_down)", () => {
    render(
      <ConnectionPanel
        state={baseState({ mode: "provider_down" })}
        persona="test"
      />,
    );
    const banner = screen.getByRole("alert");
    expect(banner).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /restart the brain/i }),
    ).not.toBeInTheDocument();
  });

  it('does not say "macOS-only" for unsupported platform', () => {
    vi.mocked(getClientPlatform).mockReturnValue("other" as never);
    render(<ConnectionPanel state={baseState()} persona="test" />);
    expect(screen.queryByText(/macOS-only/i)).not.toBeInTheDocument();
  });
});

// ── Footer aphorism (glass redesign, Phase 3) ───────────────────────

describe("ConnectionPanel — footer aphorism", () => {
  afterEach(() => cleanup());

  it("renders the persona-interpolated aphorism footer", () => {
    render(<ConnectionPanel state={baseState()} persona="nell" />);
    expect(
      screen.getByText("You configure the room. Nell owns the weather."),
    ).toBeInTheDocument();
  });
});

// ── Update UI tests (Phase 4) ──────────────────────────────────────

describe("ConnectionPanel — UpdateSection (Phase 4)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(getClientPlatform).mockReturnValue("macos");
    vi.mocked(check).mockReset();
  });
  afterEach(() => {
    cleanup();
  });

  it("shows Check for updates button when idle", () => {
    render(<ConnectionPanel state={baseState()} persona="test" />);
    expect(screen.getByRole("button", { name: /check for updates/i })).toBeInTheDocument();
  });

  it("shows checking state after clicking check", async () => {
    // check() hangs → stays in checking state
    vi.mocked(check).mockImplementation(() => new Promise(() => {}));
    render(<ConnectionPanel state={baseState()} persona="test" />);
    fireEvent.click(screen.getByRole("button", { name: /check for updates/i }));
    await waitFor(() => {
      expect(screen.getByText(/checking for updates/i)).toBeInTheDocument();
    });
  });

  it("shows up-to-date when check returns null", async () => {
    vi.mocked(check).mockResolvedValue(null);
    render(<ConnectionPanel state={baseState()} persona="test" />);
    fireEvent.click(screen.getByRole("button", { name: /check for updates/i }));
    await waitFor(() => {
      expect(screen.getByText(/up to date/i)).toBeInTheDocument();
    });
  });

  it("shows update available when check returns an update", async () => {
    vi.mocked(check).mockResolvedValue(fakeUpdate("0.0.12"));
    render(<ConnectionPanel state={baseState()} persona="test" />);
    fireEvent.click(screen.getByRole("button", { name: /check for updates/i }));
    await waitFor(() => {
      expect(screen.getByText(/0.0.12 available/i)).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: /download/i })).toBeInTheDocument();
  });

  it("shows error state on check failure", async () => {
    vi.mocked(check).mockRejectedValue(new Error("network error"));
    render(<ConnectionPanel state={baseState()} persona="test" />);
    fireEvent.click(screen.getByRole("button", { name: /check for updates/i }));
    await waitFor(() => {
      expect(screen.getByText(/could not check for updates/i)).toBeInTheDocument();
    });
    // Retry button
    expect(screen.getByRole("button", { name: /retry/i })).toBeInTheDocument();
  });

  it("shows downloading state after clicking Download & Install", async () => {
    const update = fakeUpdate("0.0.12");
    vi.mocked(check).mockResolvedValue(update);
    // downloadAndInstall hangs → stays in downloading
    vi.mocked(update.downloadAndInstall).mockImplementation(() => new Promise(() => {}));

    render(<ConnectionPanel state={baseState()} persona="test" />);
    fireEvent.click(screen.getByRole("button", { name: /check for updates/i }));
    await waitFor(() => {
      expect(screen.getByText(/0.0.12 available/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /download/i }));
    await waitFor(() => {
      expect(screen.getByText(/downloading update/i)).toBeInTheDocument();
    });
  });
});

// ── The brain runs from the folder the Windows installer replaces (#967) ──

describe("ConnectionPanel — app update and the running brain (#967)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  async function pressDownload(update: Update) {
    vi.mocked(check).mockResolvedValue(update);
    render(<ConnectionPanel state={baseState()} persona="test" />);
    fireEvent.click(screen.getByRole("button", { name: /check for updates/i }));
    fireEvent.click(await screen.findByRole("button", { name: /download/i }));
  }

  it("on Windows downloads first, then stops the brain, then installs", async () => {
    vi.mocked(getClientPlatform).mockReturnValue("windows");
    const order: string[] = [];
    const update = fakeUpdate();
    vi.mocked(update.download).mockImplementation(async () => void order.push("download"));
    vi.mocked(update.install).mockImplementation(async () => void order.push("install"));
    const stop = vi.spyOn(restartModule, "stopBridgeThen").mockImplementation(async (_p, action) => {
      order.push("stop");
      await action();
      return { stopped: true, error: null };
    });
    await pressDownload(update);
    await waitFor(() => expect(order).toEqual(["download", "stop", "install"]));
    // start: a failed install leaves the app open, and the brain has to come back.
    expect(stop).toHaveBeenCalledWith("test", expect.any(Function), { start: true });
    expect(update.downloadAndInstall).not.toHaveBeenCalled();
  });

  it("on Windows does not install over a brain that could not be stopped, and says so", async () => {
    vi.mocked(getClientPlatform).mockReturnValue("windows");
    const update = fakeUpdate();
    vi.spyOn(restartModule, "stopBridgeThen").mockResolvedValue({ stopped: false, error: "it is busy" });
    await pressDownload(update);
    expect(await screen.findByText(/could not install the update: the brain could not be stopped for the update. it is busy/i)).toBeInTheDocument();
    expect(update.install).not.toHaveBeenCalled();
  });

  it("on Windows shows why the install failed", async () => {
    vi.mocked(getClientPlatform).mockReturnValue("windows");
    vi.spyOn(restartModule, "stopBridgeThen").mockResolvedValue({ stopped: true, error: "bad file" });
    await pressDownload(fakeUpdate());
    expect(await screen.findByText(/could not install the update: bad file/i)).toBeInTheDocument();
  });

  it("on macOS replaces the app without stopping the brain", async () => {
    vi.mocked(getClientPlatform).mockReturnValue("macos");
    const stop = vi.spyOn(restartModule, "stopBridgeThen");
    const update = fakeUpdate();
    await pressDownload(update);
    expect(await screen.findByText(/restart companion emergence to apply/i)).toBeInTheDocument();
    expect(update.downloadAndInstall).toHaveBeenCalledOnce();
    expect(stop).not.toHaveBeenCalled();
  });
});

// ── Install-shape gating (Phase 2) ────────────────────────────────

describe("ConnectionPanel — install shape gating (Phase 2)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(getClientPlatform).mockReturnValue("linux");
    vi.mocked(check).mockReset();
  });
  afterEach(() => {
    cleanup();
  });

  it("shows release-page link instead of Download button when shape is deb", async () => {
    vi.mocked(detectInstallShape).mockResolvedValue("deb");
    vi.mocked(check).mockResolvedValue(fakeUpdate("0.0.15"));

    render(<ConnectionPanel state={baseState()} persona="test" />);
    fireEvent.click(screen.getByRole("button", { name: /check for updates/i }));

    await waitFor(() => {
      expect(screen.getByText(/0.0.15 available/i)).toBeInTheDocument();
    });

    // shape resolves after check — wait for the link to appear
    await waitFor(() => {
      expect(screen.getByRole("link", { name: /releases page/i })).toBeInTheDocument();
    });
    expect(screen.queryByRole("button", { name: /download/i })).not.toBeInTheDocument();

    // The address is readable without a browser, and the app is allowed to open exactly this one.
    const { href } = screen.getByRole<HTMLAnchorElement>("link", { name: /releases page/i });
    expect(screen.getByText(href)).toBeVisible();
    const allowed = capability.permissions.flatMap((p) => (typeof p === "string" ? [] : p.allow.map((a) => a.url)));
    expect(allowed).toContain(href);
  });

  it("shows Download & Install button when shape is appimage", async () => {
    vi.mocked(detectInstallShape).mockResolvedValue("appimage");
    vi.mocked(check).mockResolvedValue(fakeUpdate("0.0.15"));

    render(<ConnectionPanel state={baseState()} persona="test" />);
    fireEvent.click(screen.getByRole("button", { name: /check for updates/i }));

    await waitFor(() => {
      expect(screen.getByText(/0.0.15 available/i)).toBeInTheDocument();
    });

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /download/i })).toBeInTheDocument();
    });
    expect(screen.queryByRole("link", { name: /releases page/i })).not.toBeInTheDocument();
  });
});

describe("ConnectionPanel — supervisor install in an AppImage (#924)", () => {
  beforeEach(() => {
    vi.mocked(getClientPlatform).mockReturnValue("linux");
  });
  afterEach(() => {
    cleanup();
    vi.mocked(detectInstallShape).mockResolvedValue("native");
    vi.mocked(getClientPlatform).mockReturnValue("macos");
  });

  it("replaces the install button with a note and the way to remove an old service", async () => {
    vi.mocked(detectInstallShape).mockResolvedValue("appimage");
    render(<ConnectionPanel state={baseState()} persona="test" />);

    expect(await screen.findByText(/the app starts the brain itself/i)).toHaveTextContent(
      /on Debian or Ubuntu, the \.deb has the background service/i,
    );
    // The commands are shown, not linked: they need neither `nell` on PATH nor a link that opens.
    const commands = screen.getByText(/systemctl --user disable --now/);
    expect(commands).toHaveTextContent("systemctl --user disable --now companion-emergence-test.service");
    expect(commands).toHaveTextContent("rm ~/.config/systemd/user/companion-emergence-test.service");
    expect(commands).toHaveTextContent("systemctl --user daemon-reload");
    expect(screen.queryByRole("button", { name: /install systemd supervisor/i })).not.toBeInTheDocument();
    expect(screen.queryByText(/install the brain as a systemd/i)).not.toBeInTheDocument();
  });

  it.each([
    ["linux", "appimage", /remove an old service as described under Supervisor below/i, /install the background/i],
    ["linux", "deb", /install the background service below/i, /open it again/i],
    ["linux", "unknown", /install the background service below/i, /open it again/i],
    ["windows", "native", /install the background service below/i, /open it again/i],
    ["other", "native", /close the app and open it again/i, /below|old service/i],
  ] as const)("tells an offline %s user (%s) only what can help there", async (platform, shape, shown, absent) => {
    vi.mocked(getClientPlatform).mockReturnValue(platform as never);
    vi.mocked(detectInstallShape).mockResolvedValue(shape);
    render(<ConnectionPanel state={baseState({ mode: "bridge_down" })} persona="test" />);

    const detail = await screen.findByText(shown);
    expect(detail).not.toHaveTextContent(absent);
    expect(detail).not.toHaveTextContent(/launchd/i);
  });

  it("does not name launchd when the provider is unreachable", async () => {
    render(<ConnectionPanel state={baseState({ mode: "provider_down" })} persona="test" />);

    expect(await screen.findByText(/on PATH for the brain/i)).not.toHaveTextContent(/launchd/i);
  });
});

// ── Model section (Phase 8.3) ─────────────────────────────────────

vi.mock("./ModelPicker", () => ({
  ModelPicker: ({
    onClose,
    allowReapply,
    current,
    choice,
  }: {
    allowReapply?: boolean;
    current: string;
    choice: string | null;
    onClose: (m?: string, info?: { checked?: false }) => void;
  }) => (
    <div
      data-testid="model-picker"
      data-allow-reapply={String(allowReapply === true)}
      data-current={current}
      data-choice={String(choice)}
    >
      <button onClick={() => onClose("opus")}>Apply opus</button>
      <button onClick={() => onClose("sonnet")}>Apply sonnet</button>
      <button onClick={() => onClose("claude-sonnet-5", { checked: false })}>Apply unchecked</button>
      <button onClick={() => onClose()}>Cancel</button>
    </div>
  ),
}));

describe("ConnectionPanel — Model section (Phase 8.3)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(getClientPlatform).mockReturnValue("macos");
  });
  afterEach(() => {
    cleanup();
  });

  it("shows the current model from state.connection.model", () => {
    render(<ConnectionPanel state={baseState({ connection: { provider: "claude-cli", model: "sonnet", last_heartbeat_at: null } })} persona="test" />);
    // "Currently sonnet." text appears in the Model section (multiple elements contain "sonnet" — use getAllByText)
    expect(screen.getAllByText(/sonnet/i).length).toBeGreaterThan(0);
    // The "change model" button is present
    expect(screen.getByRole("button", { name: /change model/i })).toBeInTheDocument();
  });

  it("shows 'change model' button that reveals ModelPicker", () => {
    render(<ConnectionPanel state={baseState()} persona="test" />);
    const changeBtn = screen.getByRole("button", { name: /change model/i });
    expect(changeBtn).toBeInTheDocument();

    fireEvent.click(changeBtn);
    expect(screen.getByTestId("model-picker")).toBeInTheDocument();
  });

  it("updates local model display and hides picker after apply", async () => {
    render(<ConnectionPanel state={baseState({ connection: { provider: "claude-cli", model: "sonnet", last_heartbeat_at: null } })} persona="test" />);

    fireEvent.click(screen.getByRole("button", { name: /change model/i }));
    fireEvent.click(screen.getByRole("button", { name: /apply opus/i }));

    await waitFor(() => {
      expect(screen.queryByTestId("model-picker")).not.toBeInTheDocument();
    });
    // Local model override applied
    expect(screen.getByText(/opus/)).toBeInTheDocument();
  });
});

// ── Rejected / unchecked model (#440) ─────────────────────────────

describe("ConnectionPanel — rejected and unchecked models (#440)", () => {
  const rec = (model: string) => ({
    model,
    since: "2026-10-17T12:00:00+00:00",
    last_at: "2026-10-17T12:05:00+00:00",
    count: 3,
  });
  const sonnetState = (extra: Partial<PersonaState> = {}) =>
    baseState({
      connection: { provider: "claude-cli", model: "sonnet", last_heartbeat_at: null },
      ...extra,
    });

  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(getClientPlatform).mockReturnValue("macos");
  });
  afterEach(() => {
    cleanup();
  });

  const CHAT_FALLBACK = { job: "interactive-chat", configured: "claude-sonet-5", using: "claude-sonnet-5" };
  const BG_FALLBACK = { job: "background-classifier", configured: "claude-haiku-5", using: "haiku" };
  const effective = (extra: Partial<PersonaState> = {}) =>
    baseState({
      connection: { provider: "claude-cli", model: "claude-sonnet-5", model_choice: "sonnet", last_heartbeat_at: null },
      ...extra,
    });

  it("names the chat model Claude rejected, says chat runs the default now, and what to do", () => {
    render(
      <ConnectionPanel
        state={effective({ model_rejections: [rec("claude-sonet-5")], model_fallbacks: [CHAT_FALLBACK] })}
        persona="test"
      />,
    );
    const line = screen.getByText(/Claude rejected the model "claude-sonet-5"/);
    expect(line).toHaveTextContent(/may not exist/i);
    expect(line).toHaveTextContent(/Chat now runs the default model instead/);
    expect(line).toHaveTextContent(/use change to pick another model/i);
    expect(line.textContent).not.toContain("—");
    expect(screen.getByText(/The interactive chat job is using "claude-sonnet-5" instead of "claude-sonet-5"/)).toBeInTheDocument();
  });

  it("says the job keeps failing when the rejected id is the default itself (nothing to fall back to)", () => {
    render(<ConnectionPanel state={effective({ model_rejections: [rec("claude-sonnet-5")] })} persona="test" />);
    const line = screen.getByText(/Claude rejected the model "claude-sonnet-5", which is the default model/);
    expect(line).toHaveTextContent(/Chat keeps failing until Claude Code is updated/);
    expect(line.textContent).not.toContain("—");
  });

  it("names the jobs a rejected default leaves unable to run (#539)", () => {
    render(
      <ConnectionPanel
        state={effective({
          model_rejections: [{ ...rec("claude-sonnet-5"), failing_jobs: ["interactive-chat"] }],
        })}
        persona="test"
      />,
    );
    expect(screen.getByText(/the default for chat, so it can't run/)).toHaveTextContent("use change");
    expect(screen.queryByText(/which is the default model/)).not.toBeInTheDocument();
  });

  it("does not say a job moved to a default that was rejected too (#539)", () => {
    render(
      <ConnectionPanel
        state={effective({
          model_rejections: [
            { ...rec("claude-sonet-5"), failing_jobs: [] },
            { ...rec("claude-sonnet-5"), failing_jobs: ["interactive-chat"] },
          ],
          model_fallbacks: [CHAT_FALLBACK],
        })}
        persona="test"
      />,
    );
    expect(screen.getByText(/the default for chat, so it can't run/)).toBeInTheDocument();
    expect(screen.queryByText(/default model instead/)).not.toBeInTheDocument();
    expect(screen.queryByText(/job is using/)).not.toBeInTheDocument();
  });

  const DEFAULT_REJECTED = { ...rec("claude-sonnet-5"), failing_jobs: ["interactive-chat", "background-generative"] };
  const onModel = (model: string, extra: Partial<PersonaState> = {}) =>
    baseState({ connection: { provider: "claude-cli", model, last_heartbeat_at: null }, ...extra });
  const apply = (name: RegExp) => {
    fireEvent.click(screen.getByRole("button", { name: /change model/i }));
    fireEvent.click(screen.getByRole("button", { name }));
  };

  it("keeps a failing default's line when every job that fell back to it is stuck (#539)", () => {
    render(
      <ConnectionPanel
        state={effective({
          model_rejections: [DEFAULT_REJECTED, { ...rec("haiku"), failing_jobs: ["compaction"] }],
          model_fallbacks: [{ job: "compaction", configured: "claude-sonnet-5", using: "haiku" }],
        })}
        persona="test"
      />,
    );
    expect(screen.getByText(/the default for chat and the background generative job/)).toBeInTheDocument();
    expect(screen.getByText(/the default for the compaction job/)).toBeInTheDocument();
    expect(screen.queryByText(/job is using/)).not.toBeInTheDocument();
  });

  it("still speaks of the jobs that did move when another on the same rejected model is stuck (#539)", () => {
    render(
      <ConnectionPanel
        state={effective({
          model_rejections: [
            { ...rec("claude-sonet-5"), failing_jobs: [] },
            { ...rec("claude-sonnet-5"), failing_jobs: ["interactive-chat"] },
          ],
          model_fallbacks: [CHAT_FALLBACK, { job: "compaction", configured: "claude-sonet-5", using: "haiku" }],
        })}
        persona="test"
      />,
    );
    expect(screen.getByText(/Some background jobs now run the default model instead/)).toBeInTheDocument();
    expect(screen.queryByText(/Chat now runs/)).not.toBeInTheDocument();
    expect(screen.getByText(/The compaction job is using "haiku"/)).toBeInTheDocument();
    expect(screen.queryByText(/The interactive chat job is using/)).not.toBeInTheDocument();
  });

  it("shows the failing default after a pick that was rejected too, on the polls that follow (#539)", () => {
    vi.useFakeTimers();
    try {
      const { rerender } = render(<ConnectionPanel state={effective()} persona="test" />);
      apply(/apply opus/i);
      // Opus is rejected and so is the default it falls back to, which the bridge still reports as the chat model.
      const after = () =>
        effective({
          model_rejections: [{ ...rec("claude-opus-5"), failing_jobs: [] }, DEFAULT_REJECTED],
          model_fallbacks: [{ job: "interactive-chat", configured: "claude-opus-5", using: "claude-sonnet-5" }],
        });
      rerender(<ConnectionPanel state={after()} persona="test" />);
      expect(screen.getByText(/the default for chat and the background generative job/)).toBeInTheDocument();
      act(() => {
        vi.advanceTimersByTime(15_000);
      });
      rerender(<ConnectionPanel state={after()} persona="test" />);
      expect(screen.getByText(/the default for chat and the background generative job/)).toBeInTheDocument();
      expect(screen.getAllByText(/Currently/)[0]).toHaveTextContent("claude-sonnet-5");
    } finally {
      vi.useRealTimers();
    }
  });

  it("forgets the pick once a poll reports the new model, so its later rejection shows (#539)", () => {
    const { rerender } = render(<ConnectionPanel state={onModel("claude-opus-5")} persona="test" />);
    apply(/apply sonnet/i);
    rerender(<ConnectionPanel state={onModel("claude-sonnet-5")} persona="test" />);
    expect(screen.getAllByText(/Currently/)[0]).toHaveTextContent("claude-sonnet-5");
    // A record without `failing_jobs` (an older bridge): only the forgotten pick lets it through.
    rerender(
      <ConnectionPanel state={onModel("claude-sonnet-5", { model_rejections: [rec("claude-sonnet-5")] })} persona="test" />,
    );
    expect(screen.getByText(/which is the default model/)).toBeInTheDocument();
    rerender(
      <ConnectionPanel state={onModel("claude-sonnet-5", { model_rejections: [DEFAULT_REJECTED] })} persona="test" />,
    );
    expect(screen.getByText(/the default for chat and the background generative job/)).toBeInTheDocument();
  });

  it("forgets the pick when the bounded time ends, if no poll reports a new model (#539)", () => {
    vi.useFakeTimers();
    try {
      const { rerender } = render(<ConnectionPanel state={effective()} persona="test" />);
      apply(/apply opus/i);
      const after = () => effective({ model_rejections: [rec("claude-sonnet-5")] });
      rerender(<ConnectionPanel state={after()} persona="test" />);
      expect(screen.queryByText(/Claude rejected/)).not.toBeInTheDocument(); // may be a poll from before the pick
      act(() => {
        vi.advanceTimersByTime(15_000);
      });
      expect(screen.getByText(/which is the default model/)).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it("shows nothing when there are no rejections (or the field is missing)", () => {
    const { rerender } = render(<ConnectionPanel state={sonnetState({ model_rejections: [] })} persona="test" />);
    expect(screen.queryByText(/Claude rejected/)).not.toBeInTheDocument();
    rerender(<ConnectionPanel state={sonnetState()} persona="test" />);
    expect(screen.queryByText(/Claude rejected/)).not.toBeInTheDocument();
  });

  it("words a rejected background-only model differently and names the job that fell back", () => {
    render(
      <ConnectionPanel
        state={effective({ model_rejections: [rec("claude-haiku-5")], model_fallbacks: [BG_FALLBACK] })}
        persona="test"
      />,
    );
    const line = screen.getByText(/Claude rejected the model "claude-haiku-5"/);
    expect(line).toHaveTextContent(/Some background jobs now run the default model instead/);
    expect(line).not.toHaveTextContent(/pick another model/i);
    expect(screen.getByText(/The background classifier job is using "haiku" instead of "claude-haiku-5"/)).toBeInTheDocument();
  });

  it("renders nothing for fallbacks when there are none", () => {
    render(<ConnectionPanel state={sonnetState({ model_fallbacks: [] })} persona="test" />);
    expect(screen.queryByText(/job is using/)).not.toBeInTheDocument();
  });

  it("drops the line as soon as the user changes the model", async () => {
    render(<ConnectionPanel state={sonnetState({ model_rejections: [rec("sonnet")] })} persona="test" />);
    expect(screen.getByText(/Claude rejected the model "sonnet"/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /change model/i }));
    fireEvent.click(screen.getByRole("button", { name: /apply opus/i }));
    await waitFor(() => expect(screen.queryByTestId("model-picker")).not.toBeInTheDocument());
    expect(screen.queryByText(/Claude rejected/)).not.toBeInTheDocument();
  });

  it("keeps the unconfirmed notice while the bridge lists the model, and clears it when a clean reply arrives", () => {
    const unconfirmed = (models: string[]) =>
      baseState({
        connection: { provider: "claude-cli", model: "claude-sonnet-5", last_heartbeat_at: null },
        model_unconfirmed: models,
      });
    const { rerender } = render(<ConnectionPanel state={unconfirmed(["claude-sonnet-5"])} persona="test" />);
    expect(screen.getByText(/Couldn't check that model right now/)).toBeInTheDocument();

    // a clean reply for the model arrives: the bridge's next state no longer lists it
    rerender(<ConnectionPanel state={unconfirmed([])} persona="test" />);
    expect(screen.queryByText(/Couldn't check that model/)).not.toBeInTheDocument();
  });

  it("does not show the unconfirmed notice for a model that is not the displayed one", () => {
    render(
      <ConnectionPanel
        state={sonnetState({ model_unconfirmed: ["claude-sonnet-5"] })}
        persona="test"
      />,
    );
    expect(screen.queryByText(/Couldn't check that model/)).not.toBeInTheDocument();
  });

  it("tells the user plainly when a custom model was saved without being checked, and clears it on the next change", async () => {
    render(<ConnectionPanel state={sonnetState()} persona="test" />);
    fireEvent.click(screen.getByRole("button", { name: /change model/i }));
    fireEvent.click(screen.getByRole("button", { name: /apply unchecked/i }));
    const notice = await screen.findByText(/Couldn't check that model right now/);
    expect(notice).toHaveTextContent(/saved anyway, and any problem will show here/);
    expect(notice.textContent).not.toContain("—");

    fireEvent.click(screen.getByRole("button", { name: /change model/i }));
    fireEvent.click(screen.getByRole("button", { name: /apply opus/i }));
    await waitFor(() => expect(screen.queryByText(/Couldn't check that model/)).not.toBeInTheDocument());
  });

  it("holds the unchecked notice against a stale poll until the bounded time ends", () => {
    vi.useFakeTimers();
    try {
      const same = effective();
      const { rerender } = render(<ConnectionPanel state={same} persona="test" />);
      fireEvent.click(screen.getByRole("button", { name: /change model/i }));
      fireEvent.click(screen.getByRole("button", { name: /apply unchecked/i })); // re-applies claude-sonnet-5
      expect(screen.getByText(/Couldn't check that model right now/)).toBeInTheDocument();
      rerender(<ConnectionPanel state={{ ...same }} persona="test" />); // a poll that left before the Apply
      expect(screen.getByText(/Couldn't check that model right now/)).toBeInTheDocument(); // still the Apply's answer
      act(() => {
        vi.advanceTimersByTime(15_000);
      });
      expect(screen.queryByText(/Couldn't check that model/)).not.toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it("hands the picker the effective id and the word the bridge says it means", () => {
    render(<ConnectionPanel state={effective()} persona="test" />);
    fireEvent.click(screen.getByRole("button", { name: /change model/i }));
    const picker = screen.getByTestId("model-picker");
    expect(picker).toHaveAttribute("data-current", "claude-sonnet-5");
    expect(picker).toHaveAttribute("data-choice", "sonnet");
  });

  it("opens the picker on the custom option when the model means no word", () => {
    render(
      <ConnectionPanel
        state={baseState({ connection: { provider: "claude-cli", model: "claude-sonnet-4-6", model_choice: null, last_heartbeat_at: null } })}
        persona="test"
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /change model/i }));
    expect(screen.getByTestId("model-picker")).toHaveAttribute("data-choice", "null");
  });

  it("does not show the model picker for a persona that does not use Claude", () => {
    render(
      <ConnectionPanel
        state={baseState({ connection: { provider: "ollama", model: null, model_choice: null, last_heartbeat_at: null } })}
        persona="test"
      />,
    );
    expect(screen.queryByRole("button", { name: /change model/i })).not.toBeInTheDocument();
  });

  it("does not offer a model change until the bridge has reported the model (no invented default)", () => {
    render(
      <ConnectionPanel
        state={baseState({ connection: { provider: "claude-cli", model: null, last_heartbeat_at: null } })}
        persona="test"
      />,
    );
    expect(screen.getByRole("button", { name: /change model/i })).toBeDisabled();
    expect(screen.getAllByText(/loading/).length).toBeGreaterThan(0);
  });
});

// ── Supervisor install (Phase 3.2) ────────────────────────────────

describe("ConnectionPanel — supervisor install (Phase 3.2)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(check).mockReset();
  });
  afterEach(() => {
    cleanup();
  });

  it("Linux: renders systemd copy in the supervisor section", () => {
    vi.mocked(getClientPlatform).mockReturnValue("linux");
    render(<ConnectionPanel state={baseState()} persona="test" />);
    expect(screen.getByText(/systemd --user/i)).toBeInTheDocument();
  });

  it("Linux: install button is rendered and enabled", () => {
    vi.mocked(getClientPlatform).mockReturnValue("linux");
    render(<ConnectionPanel state={baseState()} persona="test" />);
    const btn = screen.getByRole("button", { name: /install systemd supervisor/i });
    expect(btn).toBeInTheDocument();
    expect(btn).toBeEnabled();
  });

  it("macOS: still renders launchd copy and button", () => {
    vi.mocked(getClientPlatform).mockReturnValue("macos");
    render(<ConnectionPanel state={baseState()} persona="test" />);
    expect(screen.getByText(/launchd LaunchAgent/i)).toBeInTheDocument();
    const btn = screen.getByRole("button", { name: /install launchd supervisor/i });
    expect(btn).toBeInTheDocument();
    expect(btn).toBeEnabled();
  });

  it("shows the Task Scheduler supervisor button on Windows", () => {
    vi.mocked(getClientPlatform).mockReturnValue("windows");
    render(<ConnectionPanel state={baseState()} persona="test" />);
    expect(screen.getByText(/install Task Scheduler supervisor/i)).toBeInTheDocument();
  });

  it("(#456 C58 d, review M4) install stops the bridge through the stop flow, installs on the stopped bridge, then starts it", async () => {
    vi.mocked(getClientPlatform).mockReturnValue("linux");
    const order: string[] = [];
    const spy = vi.spyOn(restartModule, "stopBridgeThen").mockImplementation(async (_p, action, opts) => {
      order.push("stop");
      await action();
      order.push(opts.start ? "start" : "no start");
      return { stopped: true, error: null };
    });
    vi.mocked(invoke).mockImplementation(async (cmd: string) => {
      if (cmd === "install_supervisor_service") order.push("install");
      return { success: true, stdout: "service installed", stderr: "", exit_code: 0 };
    });
    render(<ConnectionPanel state={baseState()} persona="test" />);
    fireEvent.click(screen.getByRole("button", { name: /install systemd supervisor/i }));
    await waitFor(() => expect(screen.getByText(/supervisor installed/i)).toBeInTheDocument());
    expect(order).toEqual(["stop", "install", "start"]);
    expect(spy).toHaveBeenCalledWith("test", expect.any(Function), { start: true });
    spy.mockRestore();
  });

  it("(#456 C58 d, review M4) a bridge the stop flow could not stop is not installed over", async () => {
    vi.mocked(getClientPlatform).mockReturnValue("linux");
    const spy = vi.spyOn(restartModule, "stopBridgeThen").mockResolvedValue({
      stopped: false,
      error: "Restart failed. Try `nell service status` from terminal, or restart Companion Emergence.",
    });
    const installs: string[] = [];
    vi.mocked(invoke).mockImplementation(async (cmd: string) => {
      if (cmd === "install_supervisor_service") installs.push(cmd);
      return { success: true, stdout: "", stderr: "", exit_code: 0 };
    });
    render(<ConnectionPanel state={baseState()} persona="test" />);
    fireEvent.click(screen.getByRole("button", { name: /install systemd supervisor/i }));
    await waitFor(() => expect(screen.getByText(/could not be stopped for the install/i)).toBeInTheDocument());
    expect(installs).toEqual([]);
    spy.mockRestore();
  });
});

// ── Clean connection / brain login (Task 4) ─────────────────────────

describe("ConnectionPanel — Clean connection section", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(getClientPlatform).mockReturnValue("macos");
  });
  afterEach(() => {
    cleanup();
  });

  it("shows an Authorize control when the brain is not yet authorized", async () => {
    vi.mocked(invoke).mockImplementation(async (cmd: string) => {
      if (cmd === "brain_login_status") return { authorized: false };
      return { success: true, stdout: "", stderr: "", exit_code: 0 };
    });
    render(<ConnectionPanel state={baseState()} persona="test" />);
    expect(
      await screen.findByRole("button", { name: /authorize/i }),
    ).toBeInTheDocument();
  });
});

// ── Brain update row + app version (Task 7) ─────────────────────────

describe("ConnectionPanel — BrainUpdateRow wiring", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(getClientPlatform).mockReturnValue("macos");
    vi.mocked(check).mockReset();
  });
  afterEach(() => {
    cleanup();
  });

  it("renders BrainUpdateRow at token 0 and bumps it once per Check for updates click", () => {
    vi.mocked(check).mockImplementation(() => new Promise(() => {}));
    render(<ConnectionPanel state={baseState()} persona="test" />);
    expect(screen.getByTestId("brain-row")).toHaveTextContent("token 0");

    fireEvent.click(screen.getByRole("button", { name: /check for updates/i }));
    expect(screen.getByTestId("brain-row")).toHaveTextContent("token 1");
  });
});

// ── App version alongside app-update text (Task 7) ──────────────────

describe("ConnectionPanel — app version in the update-available text", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(getClientPlatform).mockReturnValue("macos");
    vi.mocked(check).mockReset();
  });
  afterEach(() => {
    cleanup();
  });

  it("shows the app's current version alongside an available update", async () => {
    vi.mocked(check).mockResolvedValue(fakeUpdate("0.0.43"));
    render(<ConnectionPanel state={baseState()} persona="test" />);
    fireEvent.click(screen.getByRole("button", { name: /check for updates/i }));
    await waitFor(() => {
      expect(screen.getByText("v0.0.43 available. Current: v0.0.42.")).toBeInTheDocument();
    });
  });

  it("omits the current-version clause when getVersion fails", async () => {
    vi.mocked(getVersion).mockRejectedValueOnce(new Error("no version"));
    vi.mocked(check).mockResolvedValue(fakeUpdate("0.0.43"));
    render(<ConnectionPanel state={baseState()} persona="test" />);
    fireEvent.click(screen.getByRole("button", { name: /check for updates/i }));
    await waitFor(() => {
      expect(screen.getByText("v0.0.43 available.")).toBeInTheDocument();
    });
  });
});





// ── nell shortcut button on every supported platform (#408, C14 / C29b) ──────────

const NO_FUSE_TEXT =
  "This AppImage is running without FUSE (in extract-and-run mode), so the nell shortcut was not installed. A shortcut would re-extract the whole app on every nell command and delete the running app's files when the command ends. To get the shortcut, install FUSE for your distribution (on Debian and Ubuntu the package is libfuse2, called libfuse2t64 on Ubuntu 24.04), start the AppImage normally, and try again. Or install the .deb package instead, which does not need FUSE.";

describe("ConnectionPanel: nell shortcut button", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });
  afterEach(() => {
    cleanup();
  });

  it.each([
    ["linux", /install nell to ~\/\.local\/bin/i],
    ["windows", /install nell to your PATH/i],
    ["macos", /install nell to ~\/\.local\/bin/i],
  ] as Array<[string, RegExp]>)("%s: button is shown, enabled and clicking invokes the command once", async (platform, name) => {
    vi.mocked(getClientPlatform).mockReturnValue(platform as never);
    vi.mocked(invoke).mockImplementation((async (cmd: string) =>
      cmd === "install_nell_cli_symlink"
        ? { success: true, stdout: "nell shortcut installed", stderr: "", exit_code: 0 }
        : { success: true, stdout: "service installed", stderr: "", exit_code: 0 }) as never);
    render(<ConnectionPanel state={baseState()} persona="test" />);
    const btn = screen.getByRole("button", { name });
    expect(btn).toBeEnabled();
    fireEvent.click(btn);
    await waitFor(() => expect(screen.getByText(/nell shortcut installed/i)).toBeInTheDocument());
    const calls = vi.mocked(invoke).mock.calls.filter((c) => c[0] === "install_nell_cli_symlink");
    expect(calls).toHaveLength(1);
  });

  it("other platforms keep the calm note and have no button", () => {
    vi.mocked(getClientPlatform).mockReturnValue("other" as never);
    render(<ConnectionPanel state={baseState()} persona="test" />);
    expect(screen.queryByRole("button", { name: /install nell to/i })).not.toBeInTheDocument();
    expect(screen.getByText(/No action needed for normal app use/i)).toBeInTheDocument();
  });

  it("linux: the no-FUSE explanation is shown in full as the error detail", async () => {
    vi.mocked(getClientPlatform).mockReturnValue("linux" as never);
    vi.mocked(invoke).mockImplementation((async (cmd: string) =>
      cmd === "install_nell_cli_symlink"
        ? { success: false, stdout: "", stderr: NO_FUSE_TEXT, exit_code: 78 }
        : { success: true, stdout: "", stderr: "", exit_code: 0 }) as never);
    render(<ConnectionPanel state={baseState()} persona="test" />);
    fireEvent.click(screen.getByRole("button", { name: /install nell to ~\/\.local\/bin/i }));
    await waitFor(() => expect(screen.getByText(NO_FUSE_TEXT)).toBeInTheDocument());
  });
});

// ── Unsupported model setting (#446) ──────────────────────────────

describe("ConnectionPanel — unsupported model setting (#446)", () => {
  const sonnetState = (extra: Partial<PersonaState> = {}) =>
    baseState({
      connection: { provider: "claude-cli", model: "sonnet", last_heartbeat_at: null },
      ...extra,
    });

  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(getClientPlatform).mockReturnValue("macos");
  });
  afterEach(() => {
    cleanup();
  });

  it("shows a plain line for an unsupported model setting, naming the value and Sonnet", () => {
    render(<ConnectionPanel state={sonnetState({ model_unsupported: "fable" })} persona="test" />);
    const line = screen.getByText(/The model "fable" in your settings is not supported/);
    expect(line).toHaveTextContent(/Sonnet is being used instead/);
    expect(line).toHaveAttribute("role", "status");
    expect(line.textContent).not.toContain("—");
  });

  it("shows no unsupported-model line when the field is null or missing", () => {
    const { rerender } = render(<ConnectionPanel state={sonnetState({ model_unsupported: null })} persona="test" />);
    expect(screen.queryByText(/is not supported/)).not.toBeInTheDocument();
    rerender(<ConnectionPanel state={sonnetState()} persona="test" />);
    expect(screen.queryByText(/is not supported/)).not.toBeInTheDocument();
  });

  it("tells the picker to allow re-applying the current model only while the unsupported line is shown", () => {
    // ModelPicker is mocked in this file; its own allowReapply behaviour is tested in ModelPicker.test.tsx.
    const { unmount } = render(<ConnectionPanel state={sonnetState({ model_unsupported: "fable" })} persona="test" />);
    fireEvent.click(screen.getByRole("button", { name: /change model/i }));
    expect(screen.getByTestId("model-picker")).toHaveAttribute("data-allow-reapply", "true");
    unmount();
    render(<ConnectionPanel state={sonnetState()} persona="test" />);
    fireEvent.click(screen.getByRole("button", { name: /change model/i }));
    expect(screen.getByTestId("model-picker")).toHaveAttribute("data-allow-reapply", "false");
  });
});
