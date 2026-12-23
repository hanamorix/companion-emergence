/**
 * The damage note (#838 spec 8.5): while a database is damaged and being repaired the bridge is off, so the app reads the
 * note from the persona folder through Rust (`read_damage_note`).
 *
 * Its own module, not bridge.ts: appConfig.ts and the components read it, and it asks no bridge.
 */

import { invoke } from "@tauri-apps/api/core";

export interface DamageNote {
  /** The damaged databases by name; empty when the note cannot be read. */
  databases: string[];
}

/** The note, or null when there is none. A call that fails or answers something else (browser dev) is null too: the
 *  window then behaves as it does with no note. */
export async function readDamageNote(persona: string): Promise<DamageNote | null> {
  try {
    const note = await invoke<DamageNote | null>("read_damage_note", { persona });
    return Array.isArray(note?.databases) ? note : null;
  } catch {
    return null;
  }
}

/** PLACEHOLDER WORDING (#838, I10): the owner writes the text at the end of the build. */
export function damageNoticeMessage(note: DamageNote): string {
  const names = note.databases.length > 0 ? `: ${note.databases.join(", ")}` : "";
  return `[placeholder] A database repair is under way${names}.`;
}
