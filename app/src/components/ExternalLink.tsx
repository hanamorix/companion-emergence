interface Props {
  href: string;
  children: string;
}

/**
 * A link to a web page, opened in the user's own browser.
 *
 * In the app, tauri-plugin-opener's click handler picks up any `target="_blank"` link and opens it if
 * `src-tauri/capabilities/default.json` allows the address, so a new address needs an entry there. In a
 * plain browser (dev) it is an ordinary link. The plugin doesn't tell the page when it refuses an address
 * or finds no browser, so the address is always shown as text to copy; one click selects all of it.
 *
 * A sign-in address is over 400 characters. `width: 0` with `minWidth: 100%` fills the holder without ever
 * widening it, and the address scrolls in two and a half lines: the half line shows that there is more.
 */
export function ExternalLink({ href, children }: Props) {
  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        alignItems: "flex-start",
        gap: 4,
        width: 0,
        minWidth: "100%",
        fontSize: 11,
        lineHeight: 1.5,
      }}
    >
      <a href={href} target="_blank" rel="noopener noreferrer" style={{ color: "var(--accent)" }}>
        {children}
      </a>
      <div
        style={{
          maxHeight: "3.75em",
          overflowY: "auto",
          color: "var(--text-mute)",
          overflowWrap: "anywhere",
          WebkitUserSelect: "all",
          userSelect: "all",
        }}
      >
        {href}
      </div>
    </div>
  );
}
