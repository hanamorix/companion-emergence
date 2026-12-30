"""brain.files.read_guard — credential/secret deny list for the read tools (#597).

read_file and list_directory may open any file the user asks about, except these.
Checked right after the path is resolved, before anything is opened, listed or
suggested. Directories are compared by file identity on every existing ancestor
(brain.files.path_identity, shared with the write guard), so a case variant on a
case-insensitive volume or a symlink cannot reach around a rule the way a
string-prefix check can.

The lists are best-effort: they name the common credential stores per platform,
not every one. A hard link to a listed single file is refused (same identity);
shortcut: a hard link to a file INSIDE a denied directory is not, since that would
mean indexing every file under those trees — the read tools can't make links, so
upgrade only if a write path ever can. Decided on #694: the write guard refuses an
append to any multi-link file, but reads keep this shortcut, because refusing every
multi-link read would also refuse the files pnpm and uv hard-link into projects.
"""
from __future__ import annotations

import os
from pathlib import Path

from brain import dev_constants
from brain.bridge.state_file import STATE_FILENAME
from brain.files import protected_memory
from brain.files.path_identity import stat_or_none as _stat
from brain.files.path_identity import under_any, unusable
from brain.paths import get_home

PROTECTED = "protected location (credentials or secrets)"

# Home-relative directories that hold credentials, keys or session secrets.
_HOME_DENY_DIRS = (
    ".claude",  # the Claude CLI's default config: login credentials and the user's own transcripts
    ".ssh", ".aws", ".gnupg", ".config/gh", ".docker", ".kube", ".password-store",
    ".local/share/keyrings",
    "Library/Keychains", "Library/Cookies",
    # browser profiles (saved logins, cookies)
    "Library/Application Support/Google/Chrome", "Library/Application Support/Firefox",
    ".mozilla", ".config/google-chrome", ".config/chromium",
    "AppData/Local/Google/Chrome", "AppData/Roaming/Mozilla",
    "AppData/Roaming/Microsoft/Credentials", "AppData/Roaming/Microsoft/Protect",
    "Library/Application Support/BraveSoftware", "Library/Application Support/Microsoft Edge",
    "Library/Application Support/com.operasoftware.Opera", "Library/Application Support/Vivaldi",
    "Library/Application Support/Chromium", "Library/Safari", "Library/Containers/com.apple.Safari",
    ".config/BraveSoftware", ".config/microsoft-edge", ".config/opera", ".config/vivaldi",
    "AppData/Local/BraveSoftware", "AppData/Local/Microsoft/Edge", "AppData/Roaming/Opera Software",
    "AppData/Local/Vivaldi", "AppData/Local/Chromium",
    "AppData/Local/Microsoft/Credentials",
    "AppData/Roaming/Microsoft/Windows/PowerShell/PSReadLine",  # PowerShell history
    # cloud CLIs
    ".config/gcloud", ".azure", "AppData/Roaming/gcloud", "AppData/Roaming/GitHub CLI",
)
# Home-relative single files holding tokens or passwords.
_HOME_DENY_FILES = (
    ".claude.json", ".netrc", ".git-credentials", ".pgpass", ".npmrc", ".pypirc",
    ".cargo/credentials.toml", ".cargo/credentials", ".gem/credentials", ".terraform.d/credentials.tfrc.json",
    # shell and REPL history: pasted tokens and `export KEY=...` lines
    ".bash_history", ".zsh_history", ".python_history", ".psql_history", ".mysql_history", ".node_repl_history",
    ".local/share/fish/fish_history",
)
# Secret file names, refused wherever they are (matched casefolded).
_DENY_NAMES = frozenset({".env", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"})
_DENY_SUFFIXES = frozenset({".key", ".p12", ".pfx", ".keychain", ".keychain-db"})


_DOTENV_TEMPLATES = frozenset({".example", ".sample", ".template", ".dist"})


def _secret_name(p: Path) -> bool:
    if p.is_dir():  # the names are secret FILES; `.env/` is a common virtualenv
        return False
    name = p.name.casefold()
    if name.startswith(".env.") and Path(name).suffix in _DOTENV_TEMPLATES:  # placeholders, not secrets
        return False
    if Path(name).suffix == ".pem":
        return _holds_private_key(p)
    return name in _DENY_NAMES or name.startswith(".env.") or Path(name).suffix in _DENY_SUFFIXES


def _holds_private_key(p: Path) -> bool:
    """A .pem is often a public certificate; refuse it only if it holds a private key, or can't be checked."""
    try:
        with p.open("rb") as fh:
            return b"PRIVATE KEY" in fh.read(1 << 20)
    except OSError:
        return True


def _denied_paths(persona_dir: Path) -> list[Path]:
    home = Path.home()
    paths = [home / rel for rel in (*_HOME_DENY_DIRS, *_HOME_DENY_FILES)]
    # the brain's own Claude CLI config dir, and any upstream one the CLI is pointed at
    paths.append(get_home() / "claude-config")
    if os.environ.get("CLAUDE_CONFIG_DIR"):
        paths.append(Path(os.environ["CLAUDE_CONFIG_DIR"]).expanduser())
    # this persona's bridge bearer token and Kindled-link private key (kindled_link/identity.py's _KEY_DIRNAME)
    paths += [persona_dir / STATE_FILENAME, persona_dir / "kindled_link"]
    # a kept-aside copy of a file guarded by place (the key, bridge.json) leaves its guarded folder (#838 5.5): the whole folder is refused
    paths.append(persona_dir / dev_constants.DAMAGED_FILES_DIRNAME)
    # every other persona on the machine, whole
    own = _stat(persona_dir)
    personas_root = get_home() / "personas"
    for pd in personas_root.iterdir() if personas_root.is_dir() else ():
        st = _stat(pd)
        if st is not None and not (own is not None and os.path.samestat(st, own)):
            paths.append(pd)
    return paths


def protected_folders(persona_dir: Path) -> list[Path]:
    """This guard's protected locations, for remembering at bridge start (#704)."""
    return _denied_paths(persona_dir)


def _remembered_read(paths: list[Path], persona_dir: Path) -> list[protected_memory._Identity]:
    """Identities of this guard's protected folders seen at their usual places, kept after a move (#704). Never raises.

    Besides the entries for this guard's own paths, any entry under either spelling of ``<KINDLED_HOME>/personas/``
    counts, so another persona moved out of it stays refused; this persona's own folder is never refused (S16)."""
    try:
        data, ks = protected_memory.remember(paths)
        prefixes = tuple(k + os.sep for k in protected_memory.keys(get_home() / "personas"))
        ks |= {k for k in data if k.startswith(prefixes)}
        idents = protected_memory.identities_for(data, ks)
        own = _stat(persona_dir)
        if own is not None:
            idents.discard((own.st_dev, own.st_ino))
        return [protected_memory._Identity(d, i) for d, i in idents]
    except Exception as exc:  # noqa: BLE001 - the guard decides as today, and says so at most hourly
        protected_memory._warn("read guard could not use the remembered identities (%s)", exc)
        return []


def denied_stats(persona_dir: Path) -> list[os.stat_result | protected_memory._Identity]:
    """The protected locations that exist, plus the remembered identities of protected folders since moved, for
    checking many paths against one snapshot (a directory listing). ``samestat`` reads only device and inode."""
    paths = _denied_paths(persona_dir)
    remembered = _remembered_read(paths, persona_dir)
    return [*(st for st in map(_stat, paths) if st is not None), *remembered]


def is_read_denied(resolved: Path, *, persona_dir: Path, denied: list[os.stat_result] | None = None) -> bool:
    """True if `resolved` (already .resolve()d) is, or is inside, a protected location.
    A path the OS can't use (too long, no permission) counts as protected: fail closed (#695)."""
    if unusable(resolved) is not None or _secret_name(resolved):
        return True
    if resolved.parts[:2] == ("/", "proc") and resolved.name == "environ":  # a process's environment: tokens, keys
        return True
    if denied is None:
        denied = denied_stats(persona_dir)
    return under_any(resolved, denied)
