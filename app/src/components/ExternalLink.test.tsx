import "@testing-library/jest-dom/vitest";
import { readFileSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { ExternalLink } from "./ExternalLink";

const SRC_ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");

describe("ExternalLink", () => {
  afterEach(() => cleanup());

  it("is a new-window link with the address next to it as text", () => {
    render(<ExternalLink href="https://example.com/page?x=1">Open the page</ExternalLink>);

    const link = screen.getByRole("link", { name: "Open the page" });
    expect(link).toHaveAttribute("href", "https://example.com/page?x=1");
    // The opener plugin's click handler only takes links with this target.
    expect(link).toHaveAttribute("target", "_blank");
    expect(screen.getByText("https://example.com/page?x=1")).toBeVisible();
  });

  // jsdom has no layout: this only pins the styles that were measured in a real browser. Without the first two a
  // long address widens the main window's chat column and pushes the avatar aside.
  it("keeps a long address from resizing what holds it", () => {
    render(<ExternalLink href="https://example.com/long">Open the page</ExternalLink>);

    const address = screen.getByText("https://example.com/long");
    expect(address.parentElement).toHaveStyle({ width: "0px", minWidth: "100%" });
    expect(address).toHaveStyle({ maxHeight: "3.75em", overflowY: "auto" });
  });

  // A link written by hand has no address text, so a refused or failed open would leave the user stuck.
  it("is the only way the app links to a web page", () => {
    const offenders = readdirSync(SRC_ROOT, { recursive: true, encoding: "utf-8" })
      .map((file) => file.replaceAll("\\", "/"))
      .filter((file) => /\.tsx?$/.test(file) && !/\.test\.tsx?$/.test(file))
      .filter((file) => file !== "components/ExternalLink.tsx")
      .filter((file) => /<a[\s>]|window\.open\(|_blank/.test(readFileSync(join(SRC_ROOT, file), "utf-8")));
    expect(offenders).toEqual([]);
  });
});
