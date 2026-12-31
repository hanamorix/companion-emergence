import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { expect, it } from "vitest";

const TAURI_DIR = join(dirname(fileURLToPath(import.meta.url)), "..", "src-tauri");

function windowsIn(file: string): Record<string, unknown>[] {
  return JSON.parse(readFileSync(join(TAURI_DIR, file), "utf-8")).app.windows;
}

// Tauri merges the macOS file over tauri.conf.json with a JSON merge patch, which replaces a list as a whole. A window
// setting that the macOS file does not repeat is lost there: without the size, the window opened at Tauri's default
// 800x600 and cut off the right and the bottom of the 1176x680 page.
it("the macOS window keeps every setting of the shared window config", () => {
  expect(windowsIn("tauri.macos.conf.json")).toMatchObject(windowsIn("tauri.conf.json"));
});
