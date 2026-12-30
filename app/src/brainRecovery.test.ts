// #335 launch table. Spec: docs/source-spec/2026-10-01-brain-update-recovery-design.md §4.

import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";

import * as appConfig from "./appConfig";
import * as bridge from "./bridge";
import * as restartModule from "./hooks/useRestartBridge";
import {
  NOTICE_RELEASE,
  NOTICE_ROLLED_BACK,
  STATUS_TIMEOUT_MS,
  launchBrain,
} from "./brainRecovery";

vi.mock("./appConfig", () => ({
  brainOverlayStatus: vi.fn(),
  confirmBrainUpdate: vi.fn(async () => undefined),
  ensureBridgeRunning: vi.fn(async () => undefined),
  revertBrain: vi.fn(async () => undefined),
  rollbackBrain: vi.fn(async (): Promise<string | null> => null),
}));
vi.mock("./bridge", () => ({ fetchHealth: vi.fn(), bridgeStatus: vi.fn(async () => ({ alive: "gone" })) }));
vi.mock("./bridgeVersionCheck", () => ({ ensureBridgeCurrent: vi.fn(async () => "ok") }));
vi.mock("./hooks/useRestartBridge", () => ({
  restartBridge: vi.fn(async () => true),
  clearRestartState: vi.fn(),
  awaitStoppingBridge: vi.fn(async () => true),
  showEngineProgress: vi.fn(),
  endEngineProgress: vi.fn(),
}));

const P = "nell";
const NEW = "b".repeat(40);
const OLD = "a".repeat(40);
const NONE: appConfig.BrainOverlayStatus = { active_commit: null, confirmed: true, undo: "revert" };

function status(...seq: appConfig.BrainOverlayStatus[]) {
  const m = vi.mocked(appConfig.brainOverlayStatus);
  for (const s of seq) m.mockResolvedValueOnce(s);
  m.mockResolvedValue(seq[seq.length - 1]);
}
function loaded(...commits: (string | null)[]) {
  const m = vi.mocked(bridge.fetchHealth);
  for (const c of commits) {
    m.mockResolvedValueOnce({ liveness: "ok", overlay: c ? { commit: c, brain_version: "0.0.44", bundle_match: true } : null });
  }
}
/** rollbackBrain lands on `commit` (null = the release brain). */
function rollsBackTo(commit: string | null) {
  vi.mocked(appConfig.rollbackBrain).mockResolvedValueOnce(commit);
}
function starts(...results: boolean[]) {
  const m = vi.mocked(appConfig.ensureBridgeRunning);
  for (const ok of results) {
    if (ok) m.mockResolvedValueOnce(undefined);
    else m.mockRejectedValueOnce(new Error("supervisor_start_timeout"));
  }
}

beforeEach(() => {
  vi.clearAllMocks();
  vi.mocked(appConfig.ensureBridgeRunning).mockReset().mockResolvedValue(undefined);
  vi.mocked(appConfig.brainOverlayStatus).mockReset();
  vi.mocked(bridge.fetchHealth).mockReset();
  vi.mocked(restartModule.restartBridge).mockReset().mockResolvedValue(true);
  vi.mocked(appConfig.rollbackBrain).mockReset().mockResolvedValue(null);
});

afterEach(() => {
  vi.useRealTimers();
});

describe("launchBrain (#335)", () => {
  it("(#456 C17 h, i) waits for a bridge still stopping, then calls the normal start", async () => {
    status(NONE);
    const order: string[] = [];
    vi.mocked(restartModule.awaitStoppingBridge).mockImplementationOnce(async () => {
      order.push("wait");
      return true;
    });
    vi.mocked(appConfig.ensureBridgeRunning).mockImplementationOnce(async () => {
      order.push("start");
    });
    expect((await launchBrain(P)).kind).toBe("ready");
    expect(order).toEqual(["wait", "start"]);
    expect(restartModule.awaitStoppingBridge).toHaveBeenCalledWith(P);
    expect(restartModule.clearRestartState).toHaveBeenCalled(); // a wait nobody pressed leaves no button state
  });

  it("(HR5) the launch's start shows the engine's progress and ends it, after the stop wait's own clear", async () => {
    status(NONE);
    const order: string[] = [];
    vi.mocked(restartModule.clearRestartState).mockImplementationOnce(() => void order.push("clear"));
    vi.mocked(appConfig.ensureBridgeRunning).mockImplementationOnce(async (_persona, onProgress) => {
      order.push(onProgress === restartModule.showEngineProgress ? "start with the display" : "start without");
    });
    vi.mocked(restartModule.endEngineProgress).mockImplementationOnce(() => void order.push("end"));
    expect((await launchBrain(P)).kind).toBe("ready");
    expect(order).toEqual(["clear", "start with the display", "end"]);
  });

  it("(#838) a start that ended for a database repair takes nothing back from an unconfirmed update", async () => {
    status({ active_commit: NEW, confirmed: false, undo: "rollback" });
    starts(false);
    vi.mocked(bridge.bridgeStatus).mockResolvedValueOnce({ alive: "gone", repair_pending: true });
    expect(await launchBrain(P)).toMatchObject({ kind: "error", canUseReleaseBrain: false });
    expect(appConfig.rollbackBrain).not.toHaveBeenCalled();
    expect(appConfig.revertBrain).not.toHaveBeenCalled();
  });

  it("(HR5) the display is ended when the launch's start fails too", async () => {
    status(NONE);
    starts(false);
    await launchBrain(P);
    expect(vi.mocked(appConfig.ensureBridgeRunning).mock.calls[0]).toEqual([P, restartModule.showEngineProgress]);
    expect(restartModule.endEngineProgress).toHaveBeenCalledTimes(1);
  });

  it("(HN7) the launch ends the display with the start's real outcome: true when it came up, false when it threw", async () => {
    status(NONE);
    expect((await launchBrain(P)).kind).toBe("ready");
    expect(vi.mocked(restartModule.endEngineProgress).mock.calls).toEqual([[true]]);
    vi.mocked(restartModule.endEngineProgress).mockClear();
    status(NONE);
    starts(false);
    await launchBrain(P);
    expect(vi.mocked(restartModule.endEngineProgress).mock.calls).toEqual([[false]]);
  });

  it("(HR5) the recovery's own starts have no screen to show progress on and pass no callback", async () => {
    status({ active_commit: NEW, confirmed: false, undo: "rollback" }, { active_commit: OLD, confirmed: true, undo: "revert" });
    rollsBackTo(OLD);
    starts(false, true);
    await launchBrain(P);
    const calls = vi.mocked(appConfig.ensureBridgeRunning).mock.calls;
    expect(calls.length).toBe(2);
    expect(calls[0]).toEqual([P, restartModule.showEngineProgress]); // the launch's start
    expect(calls[1]).toEqual([P]); // startOk inside recoverUnhealthyBrain
  });

  it("no active overlay: unchanged launch", async () => {
    status(NONE);
    expect(await launchBrain(P)).toEqual({ kind: "ready", versionMismatch: false, notice: null });
    expect(appConfig.confirmBrainUpdate).not.toHaveBeenCalled();
    expect(restartModule.restartBridge).not.toHaveBeenCalled();
  });

  it("no active overlay and the start fails: today's error screen, no release-brain button", async () => {
    status(NONE);
    starts(false);
    expect(await launchBrain(P)).toEqual({ kind: "error", error: "supervisor_start_timeout", canUseReleaseBrain: false });
    expect(appConfig.rollbackBrain).not.toHaveBeenCalled();
  });

  it("healthy and loaded == active but unconfirmed → confirmed (also the state a launch interrupted mid-recovery leaves)", async () => {
    status({ active_commit: NEW, confirmed: false, undo: "rollback" });
    loaded(NEW);
    expect((await launchBrain(P)).kind).toBe("ready");
    expect(appConfig.confirmBrainUpdate).toHaveBeenCalledWith(NEW);
  });

  it("healthy and loaded == active, already confirmed → nothing to do", async () => {
    status({ active_commit: NEW, confirmed: true, undo: "rollback" });
    loaded(NEW);
    await launchBrain(P);
    expect(appConfig.confirmBrainUpdate).not.toHaveBeenCalled();
  });

  it("case A: the old bridge still runs → restart onto the update, then confirm", async () => {
    status({ active_commit: NEW, confirmed: false, undo: "rollback" });
    loaded(OLD, NEW);
    expect(await launchBrain(P)).toEqual({ kind: "ready", versionMismatch: false, notice: null });
    expect(restartModule.restartBridge).toHaveBeenCalledWith(P);
    expect(appConfig.confirmBrainUpdate).toHaveBeenCalledWith(NEW);
    expect(appConfig.rollbackBrain).not.toHaveBeenCalled();
  });

  it("case A: the restart fails on an unconfirmed update → rolled back, with a notice", async () => {
    status({ active_commit: NEW, confirmed: false, undo: "rollback" }, { active_commit: OLD, confirmed: true, undo: "revert" });
    loaded(OLD);
    rollsBackTo(OLD);
    vi.mocked(restartModule.restartBridge).mockResolvedValueOnce(false).mockResolvedValueOnce(true);
    expect(await launchBrain(P)).toEqual({ kind: "ready", versionMismatch: false, notice: NOTICE_ROLLED_BACK });
    expect(appConfig.rollbackBrain).toHaveBeenCalledWith("unfinished brain update didn't load at launch");
    expect(appConfig.confirmBrainUpdate).not.toHaveBeenCalled();
  });

  it("case A: a confirmed build whose restart fails is never dropped → error screen with the button", async () => {
    status({ active_commit: NEW, confirmed: true, undo: "rollback" });
    loaded(OLD);
    vi.mocked(restartModule.restartBridge).mockResolvedValueOnce(false);
    const r = await launchBrain(P);
    expect(r).toMatchObject({ kind: "error", canUseReleaseBrain: true });
    expect(appConfig.rollbackBrain).not.toHaveBeenCalled();
    expect(appConfig.revertBrain).not.toHaveBeenCalled();
  });

  it("case C: an unconfirmed build that won't start → rolled back, retried, notice", async () => {
    status({ active_commit: NEW, confirmed: false, undo: "rollback" }, { active_commit: OLD, confirmed: true, undo: "revert" });
    rollsBackTo(OLD);
    starts(false, true);
    expect(await launchBrain(P)).toEqual({ kind: "ready", versionMismatch: false, notice: NOTICE_ROLLED_BACK });
    expect(appConfig.rollbackBrain).toHaveBeenCalledWith("unconfirmed overlay failed to start at launch");
    expect(appConfig.ensureBridgeRunning).toHaveBeenCalledTimes(2);
  });

  it("case C: the rolled-back build fails too → the release brain, release notice", async () => {
    status({ active_commit: NEW, confirmed: false, undo: "rollback" }, NONE);
    rollsBackTo(OLD);
    starts(false, false, true);
    expect(await launchBrain(P)).toEqual({ kind: "ready", versionMismatch: false, notice: NOTICE_RELEASE });
    expect(appConfig.rollbackBrain).toHaveBeenCalledTimes(1);
    expect(appConfig.revertBrain).toHaveBeenCalledTimes(1);
  });

  it("case C with undo revert never rolls back (an older reverted-away overlay stays away)", async () => {
    status({ active_commit: NEW, confirmed: false, undo: "revert" }, NONE);
    starts(false, true);
    expect(await launchBrain(P)).toEqual({ kind: "ready", versionMismatch: false, notice: NOTICE_RELEASE });
    expect(appConfig.rollbackBrain).not.toHaveBeenCalled();
    expect(appConfig.revertBrain).toHaveBeenCalledTimes(1);
  });

  it("case C on a confirmed build: ask — error screen with the release-brain button", async () => {
    status({ active_commit: NEW, confirmed: true, undo: "rollback" });
    starts(false);
    expect(await launchBrain(P)).toEqual({ kind: "error", error: "supervisor_start_timeout", canUseReleaseBrain: true });
    expect(appConfig.rollbackBrain).not.toHaveBeenCalled();
  });

  it("recovery that can't bring anything up ends on the error screen", async () => {
    status({ active_commit: NEW, confirmed: false, undo: "rollback" }, NONE);
    vi.mocked(appConfig.ensureBridgeRunning).mockRejectedValue(new Error("boom"));
    expect(await launchBrain(P)).toEqual({ kind: "error", error: "boom", canUseReleaseBrain: false });
  });

  it("the notice comes from what the rollback did, not a second status read", async () => {
    // a slow or odd re-read would have said "release brain" after a successful rollback
    status({ active_commit: NEW, confirmed: false, undo: "rollback" }, NONE);
    rollsBackTo(OLD);
    starts(false, true);
    expect(await launchBrain(P)).toEqual({ kind: "ready", versionMismatch: false, notice: NOTICE_ROLLED_BACK });
    expect(appConfig.brainOverlayStatus).toHaveBeenCalledTimes(1);
  });

  it("the overlay escape hatch is honoured: no restart, no confirm", async () => {
    status({ active_commit: NEW, confirmed: false, undo: "rollback" });
    vi.mocked(bridge.fetchHealth).mockResolvedValue({ liveness: "ok", overlay: null, overlay_disabled: true });
    expect(await launchBrain(P)).toEqual({ kind: "ready", versionMismatch: false, notice: null });
    expect(restartModule.restartBridge).not.toHaveBeenCalled();
    expect(appConfig.confirmBrainUpdate).not.toHaveBeenCalled();
    expect(appConfig.rollbackBrain).not.toHaveBeenCalled();
  });

  it("case A: a confirmed build whose restart comes back healthy on another build is left running", async () => {
    status({ active_commit: NEW, confirmed: true, undo: "rollback" });
    loaded(OLD, OLD);
    expect(await launchBrain(P)).toEqual({ kind: "ready", versionMismatch: false, notice: null });
    expect(restartModule.restartBridge).toHaveBeenCalledTimes(1);
    expect(appConfig.rollbackBrain).not.toHaveBeenCalled();
    expect(appConfig.revertBrain).not.toHaveBeenCalled();
    expect(appConfig.confirmBrainUpdate).not.toHaveBeenCalled();
  });

  it("a restart the launch made is cleared from the Restart button's state", async () => {
    status({ active_commit: NEW, confirmed: false, undo: "rollback" });
    loaded(OLD, NEW);
    await launchBrain(P);
    expect(restartModule.clearRestartState).toHaveBeenCalled();
  });

  it("a slow status check on a failed start is waited for, so recovery still runs (#338 review)", async () => {
    vi.useFakeTimers();
    // the fast launch check hangs past its cap; the patient re-check answers
    vi.mocked(appConfig.brainOverlayStatus).mockImplementation((patient?: boolean) =>
      patient
        ? new Promise((resolve) =>
            setTimeout(() => resolve({ active_commit: NEW, confirmed: false, undo: "rollback" }), 8000),
          )
        : new Promise(() => undefined),
    );
    starts(false, true);
    rollsBackTo(OLD);
    const pending = launchBrain(P);
    await vi.advanceTimersByTimeAsync(STATUS_TIMEOUT_MS + 9000);
    expect(await pending).toEqual({ kind: "ready", versionMismatch: false, notice: NOTICE_ROLLED_BACK });
    expect(appConfig.brainOverlayStatus).toHaveBeenCalledWith(true);
  });

  it("the error screen's release-brain button waits for a slow status check too", async () => {
    vi.useFakeTimers();
    let fastCalls = 0;
    vi.mocked(appConfig.brainOverlayStatus).mockImplementation((patient?: boolean) =>
      patient
        ? new Promise((resolve) =>
            setTimeout(() => resolve({ active_commit: NEW, confirmed: false, undo: "rollback" }), 8000),
          )
        : fastCalls++ === 0
          ? Promise.resolve({ active_commit: NEW, confirmed: false, undo: "rollback" })
          : new Promise(() => undefined), // the re-read after a failed recovery is slow
    );
    vi.mocked(appConfig.ensureBridgeRunning).mockRejectedValue(new Error("boom"));
    vi.mocked(appConfig.rollbackBrain).mockRejectedValue(new Error("locked"));
    vi.mocked(appConfig.revertBrain).mockRejectedValueOnce(new Error("locked"));
    const pending = launchBrain(P);
    await vi.advanceTimersByTimeAsync(9000);
    expect(await pending).toMatchObject({ kind: "error", canUseReleaseBrain: true });
  });

  it("a hung status check doesn't hold the launch", async () => {
    vi.useFakeTimers();
    vi.mocked(appConfig.brainOverlayStatus).mockReturnValue(new Promise(() => undefined));
    const pending = launchBrain(P);
    await vi.advanceTimersByTimeAsync(STATUS_TIMEOUT_MS + 10);
    expect(await pending).toEqual({ kind: "ready", versionMismatch: false, notice: null });
  });

  it("a failing status check counts as no overlay", async () => {
    vi.mocked(appConfig.brainOverlayStatus).mockRejectedValue(new Error("nell exploded"));
    expect((await launchBrain(P)).kind).toBe("ready");
    expect(bridge.fetchHealth).not.toHaveBeenCalled();
  });

  it("a slow confirm doesn't hold the launch (it is silent, spec §3.3)", async () => {
    status({ active_commit: NEW, confirmed: false, undo: "rollback" });
    loaded(NEW);
    vi.mocked(appConfig.confirmBrainUpdate).mockReturnValueOnce(new Promise(() => undefined));
    const r = await Promise.race([
      launchBrain(P),
      new Promise((resolve) => setTimeout(() => resolve("held"), 200)),
    ]);
    expect(r).toMatchObject({ kind: "ready" });
    expect(appConfig.confirmBrainUpdate).toHaveBeenCalledWith(NEW);
  });

  it("a failed confirm still launches (the next healthy launch confirms)", async () => {
    status({ active_commit: NEW, confirmed: false, undo: "rollback" });
    loaded(NEW);
    vi.mocked(appConfig.confirmBrainUpdate).mockRejectedValueOnce(new Error("locked"));
    expect((await launchBrain(P)).kind).toBe("ready");
  });
});
