/**
 * What the window shows of damaged files (#838 spec 6.5, 8.5): the damage note while a database is repaired, the question
 * whether backups may be put over files that cannot be read, the settings file's own question, and what a yes could not do,
 * a repair changed or a start applied to the chat model. The bridge may be off (it is
 * during a repair, and it cannot start on some unreadable files), so the app reads the persona folder through Rust
 * (`read_damage_note`), and an answer is a file it leaves there for the brain.
 *
 * Its own module, not bridge.ts: appConfig.ts and the components read it, and it asks no bridge.
 */

import { invoke } from "@tauri-apps/api/core";

export interface DamageNote {
  /** The damaged databases by name; empty when the note cannot be read. */
  databases: string[];
  /** The note's file and the system's error when it cannot be told whether there is a note (#838 spec 8.5). */
  unseen?: string | null;
  /** The repair's state as the note holds it (#838 spec 8.7). */
  state?: string | null;
  /** The brain's words in the note: the salvage question, or what cannot be read or fixed (#838 spec 8.11). */
  words?: string | null;
  /** What the system said of the last failed attempt, and the file it named (#838 spec 8.5). */
  failure_error?: string | null;
  failure_file?: string | null;
}

/** The note's state for a repair that has ended: a database cannot be read or fixed (brain/health/damage_note.py). */
export const CANNOT_FIX = "cannot_be_read_or_fixed";

export interface DamageNotices {
  damage: DamageNote | null;
  /** The files to ask about: in one question, but for the soul list, which has its own. */
  ask: string[];
  /** The offers with their own yes or no (voice.md, the memories to add back, the link key), in the brain's words. */
  offers: { question: string; file: string; why: string }[];
  info: { file: string; why: string }[];
  /** Whether to ask if the settings file may be repaired from its start-up copy. */
  settings: boolean;
}

export const NO_NOTICES: DamageNotices = { damage: null, ask: [], offers: [], info: [], settings: false };

/** What an answer to the settings file's question names. */
export const SETTINGS_FILE = "tunables.toml";

/** The notices. A call that fails or answers something else (browser dev) is none: nothing is shown or asked. */
export async function readDamageNotices(persona: string): Promise<DamageNotices> {
  try {
    const read = await invoke<DamageNotices>("read_damage_note", { persona });
    return {
      damage: Array.isArray(read?.damage?.databases) ? read.damage : null,
      ask: Array.isArray(read?.ask) ? read.ask : [],
      offers: Array.isArray(read?.offers) ? read.offers : [],
      info: Array.isArray(read?.info) ? read.info : [],
      settings: read?.settings === true,
    };
  } catch {
    return NO_NOTICES;
  }
}

/** The damage note, or null when there is none. */
export async function readDamageNote(persona: string): Promise<DamageNote | null> {
  return (await readDamageNotices(persona)).damage;
}

/** Leave one answer for the brain: yes or no for exactly the files shown, or close for an information entry. `question` is
 *  an offer's. */
export async function answerQuestion(
  persona: string,
  answer: "yes" | "no" | "close",
  files: string[],
  question?: string,
): Promise<void> {
  await invoke("write_question_answer", { persona, answer, files, question });
}

/** The one file of the ask list that has no backup to put back: a yes starts it anew, so it is asked about by itself. */
export const SOUL_LIST_FILE = "soul_candidates.jsonl";

/** How long the brain keeps a damaged file: DAMAGED_FILES_MAX_AGE_DAYS of brain/dev_constants.py (a test ties the two). */
const KEPT_DAYS = 14;
const KEPT = `What is there now is kept for ${KEPT_DAYS} days.`;

export function soulListQuestionMessage(): string {
  return `[placeholder] ${SOUL_LIST_FILE} cannot be read and has no backup. Start the list anew? Memories it protected can then be forgotten. ${KEPT}`;
}

/** PLACEHOLDER WORDING (#838, I10): the questions, the database sentences, an information entry, an answer that was not
 *  saved, and the buttons Yes, No and Close. */
export function questionMessage(files: string[]): string {
  return `[placeholder] ${files.length} file(s) cannot be read. Put the newest backup of each in its place? ${KEPT}`;
}

export function settingsQuestionMessage(): string {
  return `[placeholder] ${SETTINGS_FILE} is damaged or cannot be read. Repair it from the copy made at the last start? Changes made since then to what is damaged, or to the whole file if none of it reads, are lost from the file. ${KEPT}`;
}

/** The sentences a question carries when a database is on its list; a yes stops the app for the repair. */
export function databaseWarnings(files: string[]): string[] {
  const warnings: string[] = [];
  // Every database the brain asks about stops the app: the one that does not (the activation baseline) is on no list of files
  // that are asked about (brain/health/unreadable.py).
  if (files.some((file) => file.endsWith(".db"))) {
    warnings.push("[placeholder] Yes stops the app while a database is repaired.");
  }
  if (files.some((file) => file === "memories.db" || file === "hebbian.db")) {
    warnings.push("[placeholder] memories.db and hebbian.db are put back together.");
  }
  return warnings;
}

export function offerMessage(why: string): string {
  return `[placeholder] ${why}`;
}

export function infoMessage({ file, why }: { file: string; why: string }): string {
  return `[placeholder] ${file}: ${why}`;
}

/** What a box says when its answer could not be saved, with the reason the write gave. */
export function unsavedMessage(reason: string): string {
  return `[placeholder] The answer could not be saved: ${reason}`;
}

/** The line about the damage note, by the repair's state (#838 spec 8.5); null when the salvage question stands alone.
 *  `asked`: the salvage question is on the screen. In that state its absence says that an answer waits to be taken.
 *  PLACEHOLDER WORDING (#838, I10): the owner writes the text at the end of the build. */
export function damageNoticeMessage(note: DamageNote, asked: boolean): string | null {
  // No damage and no repair is claimed for a note that cannot be looked at, and no start by itself is promised.
  if (note.unseen) {
    return `[placeholder] The app cannot look at a file: ${note.unseen}. It can go on once this file can be read again.`;
  }
  // A database that cannot be read or fixed: no repair is under way, and the brain says what to do.
  if (note.state === CANNOT_FIX && note.words) return `[placeholder] ${note.words}`;
  const names = note.databases.length > 0 ? `: ${note.databases.join(", ")}` : "";
  switch (note.state) {
    case "waiting":
      return `[placeholder] A database is damaged${names}. The repair is waiting for nothing to use the database.`;
    case "restoring":
      return `[placeholder] A database repair is restoring${names}.`;
    case "failed": {
      const file = note.failure_file ? ` (${note.failure_file})` : "";
      const said = note.failure_error ? ` ${note.failure_error}${file}` : "";
      return `[placeholder] The database repair failed and is being tried again${names}.${said}`;
    }
    case "salvage_question":
      return asked ? null : "[placeholder] Your answer is waiting to be taken.";
    default:
      return `[placeholder] A database is damaged, and the repair is not known to run${names}.`;
  }
}
