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
 */
export function ExternalLink({ href, children }: Props) {
  return (
    <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-start", gap: 4, fontSize: 11 }}>
      <a href={href} target="_blank" rel="noopener noreferrer" style={{ color: "var(--accent)" }}>
        {children}
      </a>
      <span
        style={{
          color: "var(--text-mute)",
          overflowWrap: "anywhere",
          WebkitUserSelect: "all",
          userSelect: "all",
        }}
      >
        {href}
      </span>
    </div>
  );
}
