//! The opener plugin may open the web pages the app links to and nothing else (#938).
//!
//! The patterns come from `capabilities/default.json` and are matched by the same `glob` crate, with the
//! same call, as the plugin's own scope check. `app/src/components/panels/ConnectionPanel.test.tsx`
//! checks that the releases address in the page is the one allowed here.

use serde_json::Value;

const SIGN_IN: &str = "https://claude.com/cai/oauth/authorize?code=true&client_id=abc&x=1";
const RELEASES: &str = "https://github.com/hanamorix/companion-emergence/releases";

/// The capability's opener entries: a bare string grants a permission without a scope of its own.
fn opener_permissions() -> Vec<Value> {
    let capability: Value =
        serde_json::from_str(include_str!("../capabilities/default.json")).unwrap();
    capability["permissions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| {
            let id = p.as_str().or_else(|| p["identifier"].as_str()).unwrap();
            id.starts_with("opener:")
        })
        .cloned()
        .collect()
}

#[test]
fn opener_opens_only_the_linked_pages() {
    let permissions = opener_permissions();
    assert_eq!(permissions.len(), 1, "one opener permission: {permissions:?}");
    assert_eq!(permissions[0]["identifier"], "opener:allow-open-url");
    let patterns: Vec<glob::Pattern> = permissions[0]["allow"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| glob::Pattern::new(entry["url"].as_str().unwrap()).unwrap())
        .collect();
    let allowed = |url: &str| patterns.iter().any(|p| p.matches(url));

    assert!(allowed(SIGN_IN));
    assert!(allowed(RELEASES));

    for refused in [
        "http://claude.com/cai/oauth/authorize?code=true",
        "http://github.com/hanamorix/companion-emergence/releases",
        "https://claude.com.example.net/cai/oauth/authorize?code=true",
        "https://claude.com@example.net/cai/oauth/authorize?code=true",
        "https://claude.com/cai/oauth/authorize.example/?code=true",
        "https://example.net/?next=https://claude.com/cai/oauth/authorize?code=true",
        "https://github.com/hanamorix/companion-emergence/releases/../../../someone/else",
        "file:///etc/passwd",
        "mailto:someone@example.net",
    ] {
        assert!(!allowed(refused), "{refused} must be refused");
    }
}

/// Without the plugin line the links are dead again, and nothing else in the build notices.
#[test]
fn opener_plugin_is_registered_with_its_click_handler() {
    assert!(include_str!("../src/lib.rs").contains(".plugin(tauri_plugin_opener::init())"));
}
