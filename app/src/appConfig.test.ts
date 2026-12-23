/**
 * appConfig.ts — brain-update invoke wrappers (#286 slice 4).
 *
 * Asserts each wrapper calls invoke() with the exact Rust command name and
 * args, and returns whatever invoke() resolves to.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({
  invoke: vi.fn(),
}));

import { invoke } from "@tauri-apps/api/core";
import { HEALTH_WAIT_MS } from "./lib/requestTimeout";
import { applyBrainUpdate, checkBrainUpdate, revertBrain, rollbackBrain } from "./appConfig";

const mockInvoke = vi.mocked(invoke);

beforeEach(() => {
  vi.clearAllMocks();
});

describe("checkBrainUpdate", () => {
  it('calls invoke("check_brain_update") and returns its value', async () => {
    const payload = {
      available: true,
      commit: "abc123",
      brain_version: "0.0.44",
      reason: "available",
      detail: null,
    };
    mockInvoke.mockResolvedValueOnce(payload);

    const result = await checkBrainUpdate();

    expect(mockInvoke).toHaveBeenCalledWith("check_brain_update");
    expect(result).toEqual(payload);
  });
});

describe("applyBrainUpdate", () => {
  it('calls invoke("apply_brain_update") and returns its value', async () => {
    const payload = { commit: "abc123", brain_version: "0.0.44" };
    mockInvoke.mockResolvedValueOnce(payload);

    const result = await applyBrainUpdate();

    expect(mockInvoke).toHaveBeenCalledWith("apply_brain_update");
    expect(result).toEqual(payload);
  });
});

describe("rollbackBrain", () => {
  it('calls invoke("rollback_brain", { reason: "why" })', async () => {
    mockInvoke.mockResolvedValueOnce(undefined);

    await rollbackBrain("why");

    expect(mockInvoke).toHaveBeenCalledWith("rollback_brain", { reason: "why" });
  });
});

describe("revertBrain", () => {
  it('calls invoke("revert_brain")', async () => {
    mockInvoke.mockResolvedValueOnce(undefined);

    await revertBrain();

    expect(mockInvoke).toHaveBeenCalledWith("revert_brain");
  });
});

describe("ensureBridgeRunning", () => {
  it("drops the persona's cached bridge credentials, since a spawned bridge writes new ones (#365)", async () => {
    const { getBridgeCredentials, resetBridgeCredentialCache } = await import("./bridge");
    const { ensureBridgeRunning } = await import("./appConfig");
    resetBridgeCredentialCache();
    mockInvoke.mockImplementation(async (cmd) =>
      cmd === "get_bridge_credentials" ? { port: 41001, auth_token: "tok" } : undefined,
    );

    await getBridgeCredentials("alice");
    await ensureBridgeRunning("alice");
    await getBridgeCredentials("alice");

    const credentialReads = mockInvoke.mock.calls.filter(([cmd]) => cmd === "get_bridge_credentials");
    expect(credentialReads).toHaveLength(2);
  });
});

describe("ensureBridgeRunning: a start already under way (#456 review R2-M1)", () => {
  const EXIT_2 = "supervisor start failed (exit 2): bridge already starting (lockfile held)";

  function healthAfter(failures: number) {
    let n = 0;
    const fetchMock = vi.fn(async () => {
      n += 1;
      if (n <= failures) throw new TypeError("fetch failed");
      return new Response(JSON.stringify({ liveness: "ok" }), { status: 200 });
    });
    vi.stubGlobal("fetch", fetchMock);
    return fetchMock;
  }

  beforeEach(async () => {
    const { resetBridgeCredentialCache } = await import("./bridge");
    resetBridgeCredentialCache();
    vi.useFakeTimers();
    vi.stubEnv("DEV", false);
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
  });

  it("exit 2 (the service's own start holds the lock) waits for /health instead of failing", async () => {
    const { ensureBridgeRunning } = await import("./appConfig");
    mockInvoke.mockImplementation(async (cmd) => {
      if (cmd === "get_bridge_credentials") return { port: 41001, auth_token: "tok" };
      if (cmd === "ensure_bridge_running") throw EXIT_2;
      return undefined;
    });
    const fetchMock = healthAfter(10); // five failed probes (each one is retried once with fresh credentials)
    const settled = vi.fn();
    const p = ensureBridgeRunning("alice");
    p.then(settled, settled);
    await vi.advanceTimersByTimeAsync(1000);
    expect(settled).not.toHaveBeenCalled(); // /health not answering yet: still waiting, not failed
    await vi.advanceTimersByTimeAsync(5000);
    await expect(p).resolves.toBeUndefined();
    expect(fetchMock.mock.calls.length).toBeGreaterThan(10);
  });

  it("exit 2 with a bridge that never answers fails after the wait, with the start's error", async () => {
    const { ensureBridgeRunning } = await import("./appConfig");
    mockInvoke.mockImplementation(async (cmd) => {
      if (cmd === "get_bridge_credentials") return { port: 41001, auth_token: "tok" };
      if (cmd === "ensure_bridge_running") throw EXIT_2;
      return undefined;
    });
    healthAfter(Number.MAX_SAFE_INTEGER);
    const p = ensureBridgeRunning("alice");
    const caught = p.catch((e) => e);
    await vi.advanceTimersByTimeAsync(HEALTH_WAIT_MS + 5000);
    expect(await caught).toBe(EXIT_2);
  });

  it("any other start failure is still a failure, with no wait", async () => {
    const { ensureBridgeRunning } = await import("./appConfig");
    mockInvoke.mockImplementation(async (cmd) => {
      if (cmd === "ensure_bridge_running") throw "supervisor start failed (exit 1): persona directory not found";
      return undefined;
    });
    const fetchMock = healthAfter(0);
    await expect(ensureBridgeRunning("alice")).rejects.toMatch(/exit 1/);
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe("ensureBridgeRunning: a database repair (#838 spec 8.5)", () => {
  const EXIT_1 = "supervisor start failed (exit 1): refused: damaged, repair pending";
  const EXIT_2 = "supervisor start failed (exit 2): bridge already starting (lockfile held)";
  let noted = false;
  let noteState: string | undefined;
  let healthy = false;

  /** The start fails with `failure`; the damage note and /health follow `noted`, `noteState` and `healthy`. */
  function world(failure: string) {
    mockInvoke.mockImplementation(async (cmd) => {
      if (cmd === "get_bridge_credentials") return { port: 41001, auth_token: "tok" };
      if (cmd === "ensure_bridge_running") throw failure;
      if (cmd === "read_damage_note")
        return { damage: noted ? { databases: ["memories.db"], state: noteState } : null, ask: [], info: [] };
      return undefined;
    });
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        if (!healthy) throw new TypeError("fetch failed");
        return new Response(JSON.stringify({ liveness: "ok" }), { status: 200 });
      }),
    );
  }

  beforeEach(async () => {
    const { resetBridgeCredentialCache } = await import("./bridge");
    resetBridgeCredentialCache();
    healthy = false;
    vi.useFakeTimers();
    vi.stubEnv("DEV", false);
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
  });

  it("ends the waiting with the start's error once the note says it cannot be read or fixed", async () => {
    const { ensureBridgeRunning } = await import("./appConfig");
    world(EXIT_1);
    noted = true;
    noteState = "restoring";
    const caught = ensureBridgeRunning("alice").catch((e) => e);
    await vi.advanceTimersByTimeAsync(60_000);
    noteState = "cannot_be_read_or_fixed";
    await vi.advanceTimersByTimeAsync(60_000);
    await expect(caught).resolves.toBe(EXIT_1);
    noteState = undefined;
  });

  it.each([
    ["exit 2 under a note", EXIT_2, true],
    ["another failure under a note", EXIT_1, true],
    ["a note written while a start under way is waited for", EXIT_2, false],
  ])("%s: waits as long as the note stays, then for the bridge", async (_name, failure, notedAtStart) => {
    const { ensureBridgeRunning } = await import("./appConfig");
    world(failure);
    noted = notedAtStart;
    const settled = vi.fn();
    const p = ensureBridgeRunning("alice");
    p.then(settled, settled);
    await vi.advanceTimersByTimeAsync(1000);
    noted = true;
    await vi.advanceTimersByTimeAsync(HEALTH_WAIT_MS * 4);
    expect(settled).not.toHaveBeenCalled();
    const probes = vi.mocked(fetch).mock.calls.length;
    await vi.advanceTimersByTimeAsync(HEALTH_WAIT_MS);
    expect(vi.mocked(fetch).mock.calls.length).toBe(probes); // while the note is there only the note is read
    noted = false; // the repair removed the note; its bridge is not answering yet
    await vi.advanceTimersByTimeAsync(10_000);
    expect(settled).not.toHaveBeenCalled();
    healthy = true;
    await vi.advanceTimersByTimeAsync(1000);
    await expect(p).resolves.toBeUndefined();
  });

  it("fails with the start's error when the note goes and no bridge answers", async () => {
    const { ensureBridgeRunning } = await import("./appConfig");
    world(EXIT_2);
    noted = true;
    const caught = ensureBridgeRunning("alice").catch((e) => e);
    await vi.advanceTimersByTimeAsync(HEALTH_WAIT_MS * 2);
    noted = false;
    await vi.advanceTimersByTimeAsync(HEALTH_WAIT_MS * 2);
    expect(await caught).toBe(EXIT_2);
  });
});

describe("ensureBridgeRunning: the engine's start-up progress (HR5 parts 4 and 5)", () => {
  const EXIT_2 = "supervisor start failed (exit 2): bridge already starting (lockfile held)";
  const REC = { phase: "rebuilding", done: 3, total: 9 };
  let shown = true;

  /** The Tauri side: credentials, the start command (`start`), and the status with or without the record. */
  function tauri(start: () => Promise<unknown>) {
    mockInvoke.mockImplementation(async (cmd) => {
      if (cmd === "get_bridge_credentials") return { port: 41001, auth_token: "tok" };
      if (cmd === "ensure_bridge_running") return start();
      if (cmd === "bridge_status") return { alive: "alive", engine_progress: shown ? REC : null };
      return undefined;
    });
  }

  function healthNeverAnswers() {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new TypeError("fetch failed");
      }),
    );
  }

  beforeEach(async () => {
    const { resetBridgeCredentialCache } = await import("./bridge");
    resetBridgeCredentialCache();
    shown = true;
    vi.useFakeTimers();
    vi.stubEnv("DEV", false);
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
  });

  it("the wait for a start under way (exit 2) goes past 30 s while the record shows, then gives up at its budget", async () => {
    const { ensureBridgeRunning } = await import("./appConfig");
    tauri(async () => {
      throw EXIT_2;
    });
    healthNeverAnswers();
    const settled = vi.fn();
    const p = ensureBridgeRunning("alice");
    const caught = p.catch((e) => e);
    caught.then(settled);
    await vi.advanceTimersByTimeAsync(HEALTH_WAIT_MS * 3);
    expect(settled).not.toHaveBeenCalled();
    shown = false;
    await vi.advanceTimersByTimeAsync(HEALTH_WAIT_MS * 2);
    expect(await caught).toBe(EXIT_2);
  });

  it("the exit-2 wait passes each reading to the callback", async () => {
    const { ensureBridgeRunning } = await import("./appConfig");
    tauri(async () => {
      throw EXIT_2;
    });
    healthNeverAnswers();
    const seen: unknown[] = [];
    const p = ensureBridgeRunning("alice", (r) => seen.push(r));
    const caught = p.catch((e) => e);
    await vi.advanceTimersByTimeAsync(7000);
    expect(seen).toContainEqual(REC);
    shown = false;
    await vi.advanceTimersByTimeAsync(HEALTH_WAIT_MS * 2);
    await caught;
    expect(seen[seen.length - 1]).toBeNull();
  });

  it("shows the progress while the ordinary blocking start runs, and stops when it settles", async () => {
    const { ensureBridgeRunning } = await import("./appConfig");
    let finish!: () => void;
    tauri(() => new Promise<void>((res) => (finish = res)));
    const seen: unknown[] = [];
    const p = ensureBridgeRunning("alice", (r) => seen.push(r));
    await vi.advanceTimersByTimeAsync(12_000);
    expect(seen.length).toBeGreaterThanOrEqual(2);
    expect(seen[0]).toEqual(REC);
    const statusReads = () => mockInvoke.mock.calls.filter(([cmd]) => cmd === "bridge_status").length;
    finish();
    await expect(p).resolves.toBeUndefined();
    const after = statusReads();
    await vi.advanceTimersByTimeAsync(30_000);
    expect(statusReads()).toBe(after); // the status loop ended with the start
  });

  it("a start with no callback reads no status and shows nothing", async () => {
    const { ensureBridgeRunning } = await import("./appConfig");
    let finish!: () => void;
    tauri(() => new Promise<void>((res) => (finish = res)));
    const p = ensureBridgeRunning("alice");
    await vi.advanceTimersByTimeAsync(12_000);
    expect(mockInvoke.mock.calls.filter(([cmd]) => cmd === "bridge_status")).toHaveLength(0);
    finish();
    await expect(p).resolves.toBeUndefined();
  });

  it("a start that fails still ends the loop and throws the start's error", async () => {
    const { ensureBridgeRunning } = await import("./appConfig");
    let fail!: (e: unknown) => void;
    tauri(() => new Promise<void>((_res, rej) => (fail = rej)));
    const seen: unknown[] = [];
    const p = ensureBridgeRunning("alice", (r) => seen.push(r));
    const caught = p.catch((e) => e);
    await vi.advanceTimersByTimeAsync(6000);
    expect(seen.length).toBeGreaterThanOrEqual(1);
    fail("supervisor start failed (exit 1): persona directory not found");
    expect(await caught).toMatch(/exit 1/);
  });
});
