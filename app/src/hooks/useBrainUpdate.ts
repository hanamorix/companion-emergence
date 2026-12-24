/**
 * useBrainUpdate — brain updates from main (#286 slice 4, spec §4 + §6).
 *
 * check → (Update) apply: Rust downloads + verifies + `nell update` installs into
 * the overlay → the Restart button's graceful flow restarts the bridge onto it.
 * Unhealthy → roll back and restart; still unhealthy → the release brain and
 * restart. The release brain is the floor.
 */

import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import {
  applyBrainUpdate,
  checkBrainUpdate,
  confirmBrainUpdate,
  revertBrain,
  type BrainUpdateApplied,
} from "../appConfig";
import { recoverUnhealthyBrain, repairPending } from "../brainRecovery";
import { fetchHealth } from "../bridge";
import type { BridgeOverlay, PersonaState } from "../bridge";
import { errString } from "../lib/errString";
import { useRestartBridge } from "./useRestartBridge";

export type BrainUpdateState =
  | { kind: "idle" }
  | { kind: "checking" }
  | { kind: "none"; reason: string }
  | { kind: "available"; commit: string; brainVersion: string }
  | { kind: "applying"; commit: string }
  | { kind: "restarting" }
  | { kind: "reverting" }
  | { kind: "rolled_back" }
  | { kind: "error"; detail: string };

export interface UseBrainUpdate {
  state: BrainUpdateState;
  /** What the running bridge uses (from /health.overlay); null = the release brain. */
  overlay: BridgeOverlay | null;
  /** The running brain's build (/health.build, #594); null from a bridge too old to say. */
  build: string | null;
  check: () => Promise<void>;
  apply: () => Promise<void>;
  useReleaseBrain: () => Promise<void>;
}

const NOT_VERIFIED =
  "The brain update couldn't be verified. If a new build is being published right now, check again in a minute.";

const NOT_LOADED =
  "The update installed, but the brain didn't load it. Use the release brain below, or restart Companion Emergence.";

const RESTART_FAILED =
  "The brain didn't come back after the update. Try Restart, or restart Companion Emergence.";

// Module scope, not per-instance: an update outlives the panel that started it,
// so a remount mid-update shows the in-flight state and `busy` keeps its
// actions no-ops. `busy` guards check/apply/useReleaseBrain against re-entry
// from a double-click before the next render lands, and stops check() from
// clobbering state mid-apply.
// ponytail: one app-wide update at a time — the overlay is app-wide too.
let shared: { state: BrainUpdateState; busy: boolean } = { state: { kind: "idle" }, busy: false };
const listeners = new Set<() => void>();

function setShared(state: BrainUpdateState): void {
  shared = { ...shared, state };
  listeners.forEach((l) => l());
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** True while a brain update (check, apply or the switch back) runs (#456: the crash watchdog stays out of it). */
export function brainUpdateInFlight(): boolean {
  return shared.busy;
}

/** Reset for test isolation — never call in production code. */
export function _resetBrainUpdateForTests(): void {
  shared = { state: { kind: "idle" }, busy: false };
}

export function useBrainUpdate(
  persona: string,
  mode: PersonaState["mode"],
): UseBrainUpdate {
  const state = useSyncExternalStore(subscribe, () => shared.state);
  const [overlay, setOverlay] = useState<BridgeOverlay | null>(null);
  const [build, setBuild] = useState<string | null>(null);
  const overlayRef = useRef<BridgeOverlay | null>(null);
  const { restart } = useRestartBridge(persona, mode);

  /** Re-read /health.overlay; returns what it read (the previous one on error). */
  const refreshOverlay = useCallback(async (): Promise<BridgeOverlay | null> => {
    try {
      const health = await fetchHealth(persona);
      overlayRef.current = health.overlay ?? null;
      setOverlay(overlayRef.current);
      setBuild(health.build ?? null);
    } catch {
      // Bridge not reachable right now — keep what we had.
    }
    return overlayRef.current;
  }, [persona]);

  useEffect(() => {
    void refreshOverlay();
  }, [refreshOverlay]);

  const check = useCallback(async () => {
    if (shared.busy) return;
    shared.busy = true;
    try {
      setShared({ kind: "checking" });
      try {
        const res = await checkBrainUpdate();
        await refreshOverlay();
        if (res.available && res.commit && res.brain_version) {
          setShared({ kind: "available", commit: res.commit, brainVersion: res.brain_version });
        } else if (res.reason === "bad_signature") {
          // Usually a publish in progress (new manifest beside the old .sig); the raw
          // verifier message is already in launch-failures.log as a security event.
          setShared({ kind: "error", detail: NOT_VERIFIED });
        } else if (res.reason === "unreachable") {
          setShared({ kind: "error", detail: `Couldn't check for a brain update: ${res.detail || res.reason}` });
        } else {
          setShared({ kind: "none", reason: res.reason });
        }
      } catch (e) {
        setShared({ kind: "error", detail: `Couldn't check for a brain update: ${errString(e) || "unknown error"}` });
      }
    } finally {
      shared.busy = false;
    }
  }, [refreshOverlay]);

  const apply = useCallback(async () => {
    const current = shared.state;
    if (current.kind !== "available") return;
    if (shared.busy) return;
    shared.busy = true;
    try {
      setShared({ kind: "applying", commit: current.commit });
      let applied: BrainUpdateApplied;
      try {
        applied = await applyBrainUpdate();
      } catch (e) {
        setShared({ kind: "error", detail: `Couldn't update the brain: ${errString(e) || "unknown error"}` });
        return;
      }
      setShared({ kind: "restarting" });
      if (await restart()) {
        // healthy isn't enough: the running bridge must be on the new build
        const running = await refreshOverlay();
        if (running?.commit !== applied.commit) {
          setShared({ kind: "error", detail: NOT_LOADED });
          return;
        }
        // proven: a later failed start is no longer this update's fault (#335).
        // A failed confirm only means the next healthy launch confirms it.
        await confirmBrainUpdate(applied.commit).catch((e) =>
          console.warn("[useBrainUpdate] confirm failed:", e),
        );
        setShared({ kind: "none", reason: "already_active" });
        return;
      }
      // A restart that ended for a database repair says nothing about the brain (#838): nothing is taken back.
      if (await repairPending(persona)) {
        await refreshOverlay();
        setShared({ kind: "error", detail: RESTART_FAILED });
        return;
      }
      // §6: the updated bridge is unhealthy → the shared undo chain (#335).
      const r = await recoverUnhealthyBrain(
        applied.had_active ? "rollback" : "revert",
        "bridge unhealthy after a brain update",
        restart,
      );
      await refreshOverlay();
      setShared(r.error !== null
        ? {
            kind: "error",
            detail: `Couldn't switch back to the release brain: ${r.error}. Try Restart, or restart Companion Emergence.`,
          }
        : r.ok ? { kind: "rolled_back" } : { kind: "error", detail: RESTART_FAILED });
    } finally {
      shared.busy = false;
    }
  }, [persona, restart, refreshOverlay]);

  const useReleaseBrain = useCallback(async () => {
    if (shared.busy) return;
    shared.busy = true;
    try {
      setShared({ kind: "reverting" });
      try {
        await revertBrain();
      } catch (e) {
        setShared({ kind: "error", detail: `Couldn't switch to the release brain: ${errString(e) || "unknown error"}` });
        return;
      }
      const ok = await restart();
      await refreshOverlay();
      setShared(ok ? { kind: "idle" } : { kind: "error", detail: RESTART_FAILED });
    } finally {
      shared.busy = false;
    }
  }, [restart, refreshOverlay]);

  return { state, overlay, build, check, apply, useReleaseBrain };
}
