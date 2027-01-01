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
  /** The line of each file to ask about, in the brain's words. */
  lines: Record<string, string>;
  /** The kindled's folder of damaged files, the soul list's and the settings file's paths, and the settings copy's time. */
  kept_in: string;
  soul_path: string;
  settings_path: string;
  settings_from: string;
}

export const NO_NOTICES: DamageNotices = {
  damage: null,
  ask: [],
  offers: [],
  info: [],
  settings: false,
  lines: {},
  kept_in: "",
  soul_path: "",
  settings_path: "",
  settings_from: "",
};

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
      lines: read?.lines ?? {},
      kept_in: read?.kept_in ?? "",
      soul_path: read?.soul_path ?? "",
      settings_path: read?.settings_path ?? "",
      settings_from: read?.settings_from ?? "",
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
const AGAIN = "If you say no, the app will ask again the next time it starts.";

/** The kindled's name as a text for the user says it: the folder's name with underscores as spaces and the first letter
 *  capital, as the chat shows it (the brain's `kindled_name`). */
export function kindledName(persona: string): string {
  const words = persona.replace(/_/g, " ");
  return words ? words[0].toUpperCase() + words.slice(1) : words;
}

export function soulListQuestionMessage(persona: string, path: string, keptIn: string): string {
  const name = kindledName(persona);
  return (
    `${name}'s list of memories waiting to be reviewed for its soul (${path}) cannot be read, and there is no backup of it ` +
    `that can be used. Start a new, empty list? The memories on the old list are then no longer protected, so ${name} can ` +
    `forget or merge them. The old file is kept in ${keptIn} for ${KEPT_DAYS} days and then deleted. If you say no, ` +
    `nothing is changed and the app will ask again the next time it starts. Until the list can be read or you say yes, ` +
    `${name} does not forget or merge any memories.`
  );
}

export function questionMessage(files: string[], keptIn: string): string {
  return (
    `${files.length} file(s) cannot be read. Replace each one with its newest backup? Changes made since that backup may ` +
    `be lost. The damaged files are kept in ${keptIn} for ${KEPT_DAYS} days and then deleted. ${AGAIN}`
  );
}

export function settingsQuestionMessage(path: string, from: string, keptIn: string): string {
  return (
    `Your settings file (${path}) is damaged or cannot be read. Repair it from the last good copy the app saved of it, ` +
    `from ${from}? Only the damaged settings go back to that copy. If none of the file can be read, or it has no ` +
    `settings in it, the whole file is replaced by that copy. Any changes you've made to those settings since the last ` +
    `backup at ${from} will be lost. The damaged file is kept in ${keptIn} for ${KEPT_DAYS} days and then deleted. If ` +
    `you say no, nothing is changed, and the app will ask again the next time it starts.`
  );
}

/** The sentences a question carries when a database is on its list; a yes stops the app for the repair. */
export function databaseWarnings(files: string[]): string[] {
  const warnings: string[] = [];
  // Every database the brain asks about stops the app: the one that does not (the activation baseline) is on no list of files
  // that are asked about (brain/health/unreadable.py).
  if (files.some((file) => file.endsWith(".db"))) {
    warnings.push("If you say yes, the app stops while a database is repaired, then starts again by itself.");
  }
  if (files.some((file) => file === "memories.db" || file === "hebbian.db")) {
    warnings.push("The memories (memories.db) and the links between them (hebbian.db) are always replaced together.");
  }
  return warnings;
}

/** An offer's words are the brain's. */
export function offerMessage(why: string): string {
  return why;
}

/** An information entry's words are the brain's, with the file's full path in front where the text has one. */
export function infoMessage({ why }: { why: string }): string {
  return why;
}

/** What a box says when its answer could not be saved, with the reason the write gave. */
export function unsavedMessage(reason: string): string {
  return `Your answer could not be saved: ${reason}. Free up disk space or check the folder's permissions, then answer again.`;
}

/** For the states a note that cannot be written leaves on the screen. A full temporary disk shows "disk is full" without
 *  saying which disk. */
const CHECK_THE_DISK = "check that the disk is not full or read-only.";

/** The line about the damage note, by the repair's state (#838 spec 8.5); null when the salvage question stands alone.
 *  `asked`: the salvage question is on the screen. In that state its absence says that an answer waits to be taken. */
export function damageNoticeMessage(note: DamageNote, asked: boolean): string | null {
  // No damage and no repair is claimed for a note that cannot be looked at, and no start by itself is promised.
  if (note.unseen) {
    return `The app cannot check a file it needs: ${note.unseen}. It cannot go on until this file can be read. Check the disk and the file's permissions, then start the app again.`;
  }
  // A database that cannot be read or fixed: no repair is under way, and the brain says what to do.
  if (note.state === CANNOT_FIX && note.words) return note.words;
  const names = note.databases.length > 0 ? `: ${note.databases.join(", ")}` : "";
  const what = "A database is damaged, cannot be read, is missing or is out of date";
  const stopped = `${what}, so the app has stopped${names}.`;
  switch (note.state) {
    case "waiting":
      return `${stopped} The repair starts as soon as nothing else is using the database. If nothing changes for a long time, ${CHECK_THE_DISK}`;
    case "restoring":
      return `${stopped} The app is working on the repair and starts again when it is done. If it needs an answer from you, it will ask here. If nothing changes for a long time, ${CHECK_THE_DISK}`;
    case "failed": {
      const file = note.failure_file ? ` on ${note.failure_file}` : "";
      return `${stopped} The repair did not work${file}: ${note.failure_error ?? ""}. The app stays stopped and tries again by itself. If the error says the disk is full or access is denied, fix that.`;
    }
    case "salvage_question":
      return asked ? null : `Your answer is saved. The repair has not picked it up yet. If nothing changes, quit the app and start it again. If that doesn't help, ${CHECK_THE_DISK}`;
    default:
      return `${what}${names}. The app does not know of a repair that is running. If nothing changes, quit the app and start it again. If that doesn't help, ${CHECK_THE_DISK}`;
  }
}
