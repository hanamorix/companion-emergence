#!/usr/bin/env bash
# Phase 7 — build a portable Python runtime for the Tauri bundle.
#
# Downloads python-build-standalone for the host architecture,
# extracts it into app/src-tauri/python-runtime/, builds the
# companion-emergence wheel, and installs the brain into the
# extracted runtime's site-packages. The result is a self-contained
# Python tree that the Tauri bundle ships in Resources/.
#
# Cross-platform layout — python-build-standalone uses different
# directory shapes per OS:
#
#   macOS / Linux:  python-runtime/bin/python3
#                   python-runtime/bin/nell           ← entry point
#                   python-runtime/lib/python3.13/site-packages/brain/
#
#   Windows:        python-runtime/python.exe
#                   python-runtime/Scripts/nell.bat   ← entry point
#                   python-runtime/Lib/site-packages/brain/
#
# The Rust `nell_command(app)` helper resolves the right entry point
# at runtime via cfg!(windows).
#
# Usage:
#   bash app/build_python_runtime.sh
#
# On Windows, run via Git Bash (ships with Git for Windows) so the
# tar/curl/find toolchain works the same.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_DIR="$REPO_ROOT/app/src-tauri/python-runtime"
PY_VERSION="3.13.1"
# Astral's manifest tag — pinned for reproducibility. Update by
# checking https://github.com/astral-sh/python-build-standalone/releases
PBS_TAG="20250115"
# SQLite's own command-line program (#897). Its `.recover` salvages a damaged database.
# macOS and Windows take sqlite.org's ready-made one. The ready-made Linux one needs
# glibc 2.38, newer than the Ubuntu 22.04 (2.35) our Linux release is built on, so
# Linux compiles it here from sqlite.org's source (the "amalgamation"). Bumped by hand:
# take the new version, the year in its address and the three SHA3-256 values from
# https://sqlite.org/download.html (docs/release-checklist.md, "Packaging/versioning").
# A platform without a SQLITE_ZIP value gets no copy.
SQLITE_VERSION="3.55.0"
SQLITE_YEAR="2026"
SQLITE_ZIP=""
SQLITE_SHA3=""

# Host platform → python-build-standalone target triple + paths.
case "$(uname -s)/$(uname -m)" in
  Darwin/arm64)
    PBS_TARGET="aarch64-apple-darwin"
    HOST_OS="unix"
    SQLITE_ZIP="tools-osx-arm64"
    SQLITE_SHA3="0317daee1cd64cae4f4e2dd7b973ee5a1a2cb1cbdd070bfc8e14b86be36a0510"
    ;;
  Darwin/x86_64)
    PBS_TARGET="x86_64-apple-darwin"
    HOST_OS="unix"
    ;;
  Linux/x86_64)
    PBS_TARGET="x86_64-unknown-linux-gnu"
    HOST_OS="unix"
    SQLITE_ZIP="amalgamation"
    SQLITE_SHA3="d1ae05ff834bde94ce8d795034d3727ea12fae09711b96703539ba580b824214"
    ;;
  Linux/aarch64 | Linux/arm64)
    PBS_TARGET="aarch64-unknown-linux-gnu"
    HOST_OS="unix"
    ;;
  MINGW*/x86_64 | MSYS*/x86_64 | CYGWIN*/x86_64)
    PBS_TARGET="x86_64-pc-windows-msvc-shared"
    HOST_OS="windows"
    SQLITE_ZIP="tools-win-x64"
    SQLITE_SHA3="44f171f4e6a60b71f07863c30047862cf0a0d0dc980e9db2c11bb14ed447d890"
    ;;
  *)
    echo "[build] unsupported platform $(uname -s)/$(uname -m)" >&2
    echo "[build] supported: macOS arm64, macOS x86_64, Linux x86_64, Linux arm64, Windows x86_64" >&2
    exit 1
    ;;
esac

PBS_ASSET="cpython-${PY_VERSION}+${PBS_TAG}-${PBS_TARGET}-install_only.tar.gz"
PBS_URL="https://github.com/astral-sh/python-build-standalone/releases/download/${PBS_TAG}/${PBS_ASSET}"

if [ "$HOST_OS" = "windows" ]; then
  PY_BIN="$RUNTIME_DIR/python.exe"
  NELL_BIN="$RUNTIME_DIR/Scripts/nell.bat"
  SITE_PACKAGES="$RUNTIME_DIR/Lib/site-packages"
else
  PY_BIN="$RUNTIME_DIR/bin/python3"
  NELL_BIN="$RUNTIME_DIR/bin/nell"
  SITE_PACKAGES="$RUNTIME_DIR/lib/python3.13/site-packages"
fi

echo "[build] target: ${PBS_TARGET}"
echo "[build] python: ${PY_VERSION}+${PBS_TAG}"
echo "[build] runtime dir: ${RUNTIME_DIR}"
echo "[build] host OS: ${HOST_OS}"

# 1. Clean previous runtime — preserve .gitkeep placeholder so Tauri's
# bundle.resources glob keeps resolving in clean checkouts where the
# build hasn't run yet.
echo "[build] removing previous runtime tree (keeping .gitkeep)"
mkdir -p "$RUNTIME_DIR"
find "$RUNTIME_DIR" -mindepth 1 -not -name ".gitkeep" -prune -exec rm -rf {} + 2>/dev/null || true

# 2. Fetch + extract python-build-standalone
TMP_TAR="$(mktemp -t pbs-XXXX.tar.gz)"
TMP_SUMS="$(mktemp -t pbs-sums-XXXX)"
TMP_REQ="$(mktemp -t companion-runtime-reqs-XXXX.txt)"
TMP_VERIFY="$(mktemp -d -t companion-runtime-verify-XXXX)"
TMP_SQLITE="$(mktemp -d -t companion-runtime-sqlite-XXXX)"
cleanup() {
  rm -f "$TMP_TAR" "$TMP_SUMS" "$TMP_REQ"
  rm -rf "$TMP_VERIFY" "$TMP_SQLITE"
}
trap cleanup EXIT

echo "[build] downloading ${PBS_ASSET}"
if ! curl -fsSL -o "$TMP_TAR" "$PBS_URL"; then
  echo "[build] FAIL: download ${PBS_URL}" >&2
  exit 1
fi

# Audit 2026-05-07 P3-7: verify the tarball against the
# upstream SHA256SUMS manifest before extraction. Catches transit
# corruption, mirror tampering, accidental upstream replacement.
# Does NOT defend against a coordinated upstream compromise where
# the asset + SHA256SUMS get replaced together — for that level of
# supply-chain rigor, hardcode a known-good SHA256SUMS hash and
# verify the manifest itself. We accept the upstream-trust posture
# here since python-build-standalone is Astral-published.
SUMS_URL="https://github.com/astral-sh/python-build-standalone/releases/download/${PBS_TAG}/SHA256SUMS"
echo "[build] fetching SHA256SUMS for verification"
if ! curl -fsSL -o "$TMP_SUMS" "$SUMS_URL"; then
  echo "[build] FAIL: download ${SUMS_URL}" >&2
  exit 1
fi
EXPECTED_SHA="$(grep "  ${PBS_ASSET}\$" "$TMP_SUMS" | awk '{print $1}' | head -n1)"
if [ -z "$EXPECTED_SHA" ]; then
  echo "[build] FAIL: ${PBS_ASSET} not listed in SHA256SUMS" >&2
  exit 1
fi
# shasum on macOS / typical *nix; sha256sum on Linux / Windows Git Bash.
# Pick whichever the host has so the script runs on every CI runner.
if command -v shasum >/dev/null 2>&1; then
  ACTUAL_SHA="$(shasum -a 256 "$TMP_TAR" | awk '{print $1}')"
elif command -v sha256sum >/dev/null 2>&1; then
  ACTUAL_SHA="$(sha256sum "$TMP_TAR" | awk '{print $1}')"
elif command -v certutil >/dev/null 2>&1; then
  # Windows fallback — certutil ships with the OS. Output looks like:
  #   SHA256 hash of ...:
  #   AB CD EF ...   (hex words separated by spaces)
  #   CertUtil: -hashfile command completed successfully.
  ACTUAL_SHA="$(certutil -hashfile "$TMP_TAR" SHA256 \
    | grep -v -i "hash\|certutil" \
    | tr -d ' \r\n' \
    | tr 'A-Z' 'a-z')"
else
  echo "[build] FAIL: no sha256 tool found (shasum / sha256sum / certutil)" >&2
  exit 1
fi
if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
  echo "[build] FAIL: SHA256 mismatch for ${PBS_ASSET}" >&2
  echo "[build]   expected: $EXPECTED_SHA" >&2
  echo "[build]   actual:   $ACTUAL_SHA" >&2
  exit 1
fi
echo "[build] sha256 verified: ${EXPECTED_SHA:0:16}…"

echo "[build] extracting"
# python-build-standalone tarballs contain a top-level `python/` dir;
# strip it so our runtime root is bin/, lib/, share/ (or python.exe +
# Scripts/ + Lib/ on Windows).
tar -xzf "$TMP_TAR" -C "$RUNTIME_DIR" --strip-components=1

[ -x "$PY_BIN" ] || { echo "[build] FAIL: extracted python missing at $PY_BIN" >&2; exit 1; }

if [ "$HOST_OS" = "windows" ]; then
  if [[ ! -f "$RUNTIME_DIR/pythonw.exe" ]]; then
    echo "[build] ERROR: Windows runtime missing pythonw.exe; Task Scheduler supervisor would show a console" >&2
    exit 1
  fi
fi

echo "[build] python sanity check"
"$PY_BIN" --version

# 2b. Put the pinned `sqlite3` program beside the interpreter, where
# brain/utils/sqlite_program.py looks for it (#897). Nothing else is taken from the
# zip. The bundled Python checks the SHA3-256, which `shasum` can't compute. The hash
# catches a damaged or changed download; it does not prove origin.
if [ -n "$SQLITE_ZIP" ]; then
  # sqlite.org writes 3.55.0 as 3550000 in its file names.
  IFS=. read -r SQLITE_X SQLITE_Y SQLITE_Z <<< "$SQLITE_VERSION"
  SQLITE_NUMBER="$(printf '%d%02d%02d00' "$SQLITE_X" "$SQLITE_Y" "$SQLITE_Z")"
  SQLITE_URL="https://sqlite.org/${SQLITE_YEAR}/sqlite-${SQLITE_ZIP}-${SQLITE_NUMBER}.zip"
  echo "[build] downloading ${SQLITE_URL}"
  if ! curl -fsSL --retry 3 -o "$TMP_SQLITE/sqlite.zip" "$SQLITE_URL"; then
    echo "[build] FAIL: download ${SQLITE_URL}" >&2
    exit 1
  fi
  SQLITE_BIN="$(dirname "$PY_BIN")/sqlite3"
  SQLITE_FILES="sqlite3"
  if [ "$HOST_OS" = "windows" ]; then SQLITE_BIN="$SQLITE_BIN.exe"; SQLITE_FILES="sqlite3.exe"; fi
  if [ "$SQLITE_ZIP" = "amalgamation" ]; then SQLITE_FILES="shell.c sqlite3.c sqlite3.h"; fi
  (
    cd "$TMP_SQLITE"
    CE_SHA3="$SQLITE_SHA3" CE_FILES="$SQLITE_FILES" "$PY_BIN" -I -B -c "
import hashlib, os, sys, zipfile
from pathlib import Path
expected, actual = os.environ['CE_SHA3'], hashlib.sha3_256(Path('sqlite.zip').read_bytes()).hexdigest()
if actual != expected:
    sys.exit(f'[build] FAIL: SHA3-256 mismatch for the sqlite zip: expected {expected}, got {actual}')
with zipfile.ZipFile('sqlite.zip') as zipped:
    for name in os.environ['CE_FILES'].split():
        (member,) = [m for m in zipped.namelist() if m.rsplit('/', 1)[-1] == name]
        Path(name).write_bytes(zipped.read(member))
print('[build] sha3-256 verified:', actual[:16])
"
    if [ "$SQLITE_ZIP" = "amalgamation" ]; then
      # `.recover` needs DBPAGE_VTAB; FTS5 is what memories.db's search index uses.
      echo "[build] compiling sqlite3"
      cc -Os -s -DSQLITE_THREADSAFE=0 -DSQLITE_OMIT_LOAD_EXTENSION -DSQLITE_ENABLE_DBPAGE_VTAB \
        -DSQLITE_ENABLE_DBSTAT_VTAB -DSQLITE_ENABLE_FTS4 -DSQLITE_ENABLE_FTS5 -DSQLITE_ENABLE_RTREE \
        shell.c sqlite3.c -lm -o sqlite3
    fi
    install -m 755 "$(basename "$SQLITE_BIN")" "$SQLITE_BIN"
  )
  # The ready-made macOS program contains linenoise, whose licence wants its notice
  # shipped. scripts/check_bundled_sqlite3.py fails when one needs it and has none.
  if [ "$SQLITE_ZIP" = "tools-osx-arm64" ]; then
    install -m 644 "$REPO_ROOT/app/sqlite3-NOTICE.txt" "$(dirname "$SQLITE_BIN")/"
  fi
fi

# 3. Build the brain wheel from the source tree
echo "[build] uv build -> wheel"
cd "$REPO_ROOT"
rm -rf dist/
uv build --wheel >/dev/null
WHEEL="$(ls dist/*.whl | head -n1)"
[ -n "$WHEEL" ] || { echo "[build] FAIL: no wheel produced" >&2; exit 1; }
echo "[build] wheel: $(basename "$WHEEL")"

# 4. Install locked runtime dependencies + the wheel into the bundled runtime.
# The previous pip install resolved broad pyproject ranges at build time, so two
# release builds from the same commit could ship different dependency versions.
echo "[build] exporting locked runtime requirements"
uv export \
  --format requirements-txt \
  --no-dev \
  --no-emit-project \
  --locked \
  --output-file "$TMP_REQ" >/dev/null

echo "[build] installing locked deps into bundled python"
# torch is locked from pyproject's pytorch-cpu index, but `uv export` drops index
# URLs and `uv pip install` ignores [tool.uv.sources] — name the index here (#287).
# unsafe-best-match: that index also lists certifi etc. at older versions; safe
# because --require-hashes pins every file. Keep in sync with scripts/update.sh.
uv pip install --python "$PY_BIN" --require-hashes --requirements "$TMP_REQ" --quiet \
  --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match

echo "[build] installing companion-emergence wheel into bundled python"
uv pip install --python "$PY_BIN" --no-deps --quiet "$WHEEL"

# 5. Replace the pip-generated nell entry point with a relocatable
# wrapper. pip bakes the absolute path of *this build's* python into
# the script's shebang, which means the bundled nell.app will try to
# exec the build host's python-runtime/python3 on a USER'S
# machine where that path does not exist (or worse, exists from a
# stale build). The wrapper resolves the bundled python by relative
# path so the runtime tree is fully relocatable.
# How the desktop app puts this wrapper on the user's PATH (app/src-tauri/nell-shortcut):
#   macOS and the Linux .deb: a symlink ~/.local/bin/nell -> bin/nell (hence the symlink
#     resolution in the wrapper below).
#   Linux AppImage: ~/.local/bin/nell is a small script that runs the AppImage with
#     --companion-nell-cli; the app then execs this wrapper from inside the mount.
#   Windows: a nell.cmd in %LOCALAPPDATA%\CompanionEmergence\bin calls Scripts\nell.bat by
#     full path (the .bat below finds python.exe through %~dp0), and its folder is added once
#     to the user PATH.
if [ "$HOST_OS" != "windows" ]; then
  echo "[build] writing relocatable nell wrapper (Unix)"
  cat > "$NELL_BIN" <<'NELL_WRAPPER'
#!/bin/sh
# Relocatable nell launcher — runs whichever python3 lives next door.
# Generated by app/build_python_runtime.sh; do not pip-reinstall over.
#
# Resolves $0 through any chain of symlinks before computing SCRIPT_DIR.
# Critical for the ~/.local/bin/nell symlink the desktop app installs:
# without this, dirname "$0" returns ~/.local/bin and exec fails to find
# python3 there. POSIX-compatible — no readlink -f (BSD readlink lacks
# it), no realpath (not on every macOS).
SOURCE="$0"
while [ -L "$SOURCE" ]; do
    LINK_DIR="$(cd "$(dirname "$SOURCE")" && pwd)"
    SOURCE="$(readlink "$SOURCE")"
    case "$SOURCE" in
        /*) ;;
        *) SOURCE="$LINK_DIR/$SOURCE" ;;
    esac
done
SCRIPT_DIR="$(cd "$(dirname "$SOURCE")" && pwd)"
# -P: `-c` would put the cwd on sys.path, so a brain/ in the cwd (a checkout)
# would shadow this runtime's own.
exec "$SCRIPT_DIR/python3" -P -c '
import sys
from brain.cli import main
sys.exit(main())
' "$@"
NELL_WRAPPER
  chmod +x "$NELL_BIN"
else
  # On Windows ``uv pip install`` produces Scripts/nell.exe as a uv
  # trampoline — a small launcher exe with the *build host's*
  # absolute path to python.exe baked into it. On a user's machine
  # that path doesn't exist, and the trampoline aborts with
  # "uv trampoline failed to canonicalize script path". Replace it
  # with a relocatable nell.bat that resolves python by relative
  # path. Rust's bundled_nell_path() looks for nell.bat first.
  echo "[build] writing relocatable nell.bat wrapper (Windows)"
  NELL_BAT="$RUNTIME_DIR/Scripts/nell.bat"
  # ASCII-only, CRLF-terminated (#261). cmd.exe reads a .bat in the console's
  # OEM codepage, not UTF-8: a non-ASCII byte sequence in a comment splits the
  # `rem` line into extra tokens ("'m' is not recognized ..." on every call),
  # and LF-only endings can leave a trailing character inside a token. printf
  # with an explicit \r\n keeps Git Bash from writing LF-only.
  printf '%s\r\n' \
    '@echo off' \
    'rem Relocatable nell launcher - runs whichever python.exe lives in' \
    'rem ../ next to this Scripts dir. Generated by build_python_runtime.sh.' \
    'rem -P keeps a brain folder in the current dir from shadowing the runtime one.' \
    '"%~dp0..\python.exe" -P -c "import sys; from brain.cli import main; sys.exit(main())" %*' \
    > "$NELL_BAT"
  # Guard: the generated wrapper must be pure ASCII and every line CRLF-terminated.
  if tr -d '\r\n' < "$NELL_BAT" | LC_ALL=C grep -q '[^ -~]'; then
    echo "[build] ERROR: $NELL_BAT contains non-ASCII bytes (cmd.exe reads .bat in the OEM codepage)" >&2
    exit 1
  fi
  if [ "$(tr -d '\r' < "$NELL_BAT" | wc -l)" -ne "$(grep -c $'\r$' "$NELL_BAT")" ]; then
    echo "[build] ERROR: $NELL_BAT has a line that is not CRLF-terminated" >&2
    exit 1
  fi
  # Remove the broken uv trampoline so nothing's tempted to invoke
  # it. (Don't use $NELL_BIN here — that points at the *new* .bat
  # we just wrote.)
  rm -f "$RUNTIME_DIR/Scripts/nell.exe"
fi

# 5b. Brain-overlay activation hook (#286 slice 2): _ce_overlay.py/.pth + _ce_bundle_id
# in site-packages. The bundle is never written after this; updates go to the
# user-writable overlay under KINDLED_HOME.
echo "[build] installing brain-overlay hook"
if [ "$HOST_OS" = "windows" ]; then
  CE_SITE="$(cygpath -w "$SITE_PACKAGES")"; CE_REQ="$(cygpath -w "$TMP_REQ")"
else
  CE_SITE="$SITE_PACKAGES"; CE_REQ="$TMP_REQ"
fi
CE_SITE="$CE_SITE" CE_REQ="$CE_REQ" CE_WHEEL="$(basename "$WHEEL")" "$PY_BIN" -P -c "
import os
from pathlib import Path
from brain.update.overlay_hook import compute_bundle_id, install_hook
install_hook(Path(os.environ['CE_SITE']), compute_bundle_id(Path(os.environ['CE_REQ']), os.environ['CE_WHEEL']))
"

# 6a. Verify the brain entry point + import work in the bundled python
echo "[build] verify brain import + entry point"
# On MSYS / Git Bash $RUNTIME_DIR is in /c/Users/... form, but Python on
# Windows builds Path() from a Windows-native drive-letter path
# (C:\Users\...). Embedding the MSYS form directly into the Python
# heredoc made Path.resolve() treat /c/Users/... as a *relative* path
# from the filesystem root, so the startswith check never matched
# brain.__file__ (which is correctly C:\...) on a clean Windows source
# build. Convert to native form via cygpath -w before embedding.
if [ "$HOST_OS" = "windows" ]; then
  RUNTIME_DIR_NATIVE=$(cygpath -w "$RUNTIME_DIR")
else
  RUNTIME_DIR_NATIVE="$RUNTIME_DIR"
fi
(
  cd "$TMP_VERIFY"
  "$PY_BIN" -c "
from pathlib import Path
import brain
import brain.cli
brain_file = Path(brain.__file__).resolve()
runtime_root = Path(r'$RUNTIME_DIR_NATIVE').resolve()
print('  brain:', brain_file)
assert str(brain_file).startswith(str(runtime_root)), brain_file
"
  # Verify the launcher. On Unix we exec the sh wrapper directly
  # ($NELL_BIN runs and reports a version). On Windows the launcher
  # is a .bat file that Git Bash on the runner can't exec cleanly
  # through cmd from this context (the path-quoting round-trip
  # confuses cmd.exe), so check the .bat exists + invoke its inner
  # logic directly through python.exe — which is exactly what the
  # .bat does at runtime, just without the cmd dispatch layer.
  if [ "$HOST_OS" = "windows" ]; then
    [ -f "$NELL_BIN" ] || { echo "[build] FAIL: $NELL_BIN missing" >&2; exit 1; }
    "$PY_BIN" -c "from brain.cli import main; main()" --version
  else
    "$NELL_BIN" --version
  fi
  echo "[build] verify nell can resolve brain.voice_templates"
  "$PY_BIN" -c "
from importlib.resources import files
content = files('brain.voice_templates').joinpath('example-voice.md').read_text(encoding='utf-8')
print('  example-voice.md:', len(content), 'bytes')
"
  "$PY_BIN" -P -c "import _ce_overlay, sys; assert _ce_overlay.SITE.name == 'site-packages', _ce_overlay.SITE; print('  overlay hook:', _ce_overlay.SITE)"
)

# 6b. Strip everything we don't need at runtime to shrink the bundle.
# Audit 2026-05-07 P3-9: the previous prune only removed __pycache__
# and site-packages tests; the bundle stayed ~135 MB. This pass also
# removes IDLE/Tk/Tkinter (NellFace doesn't use the stdlib GUI),
# python-config / Makefile / static libs / headers (all dev-only),
# upstream test packages from the stdlib, idle stubs, and pyc files.
echo "[build] strip dev-only and unused stdlib from bundled runtime"
PRUNE_SIZE_BEFORE="$(du -sk "$RUNTIME_DIR" | cut -f1)"

# Universal: pyc caches everywhere
find "$RUNTIME_DIR" -type d -name "__pycache__" -prune -exec rm -rf {} + 2>/dev/null || true
find "$RUNTIME_DIR" -type f -name "*.pyc" -delete 2>/dev/null || true

# Universal: torch's C++ headers (~60 MB on every OS). Only torch.utils.cpp_extension
# and torch.compile/inductor codegen read them; the brain uses neither (the judge is
# eager CPU inference + training). Grep brain/ for those before removing this.
rm -rf "$SITE_PACKAGES/torch/include"

# Linux: torch's own C++ test programs. The AppImage bundler (linuxdeploy) checks every program in the bundle and
# stops at one that cannot find libtorch.so. torch_shm_manager stays: `import torch` fails without it.
find "$SITE_PACKAGES/torch/bin" -type f \( -name "test_*" -o -name "*Test" \) -delete 2>/dev/null || true

# Universal: site-packages test directories (third-party dep tests)
find "$SITE_PACKAGES" -type d -name "tests" -prune -exec rm -rf {} + 2>/dev/null || true
find "$SITE_PACKAGES" -type d -name "test" -prune -exec rm -rf {} + 2>/dev/null || true

if [ "$HOST_OS" = "unix" ]; then
  STDLIB_DIR="$RUNTIME_DIR/lib/python3.13"
  # Stdlib test packages — unittest framework stays (used at runtime),
  # but the test corpora are dev-only.
  rm -rf "$STDLIB_DIR/test" 2>/dev/null || true
  # IDLE and turtle demo — interactive stdlib GUI tools, not used.
  rm -rf "$STDLIB_DIR/idlelib" "$STDLIB_DIR/turtledemo" 2>/dev/null || true
  # Tcl/Tk + tkinter — Python's GUI bindings; NellFace UI is React/Tauri.
  rm -rf "$STDLIB_DIR/tkinter" 2>/dev/null || true
  rm -rf "$RUNTIME_DIR/lib/tcl"* "$RUNTIME_DIR/lib/tk"* "$RUNTIME_DIR/lib/itcl"* "$RUNTIME_DIR/lib/thread"* 2>/dev/null || true
  # Dev-only: Python C headers, static libs, Makefiles, pkg-config.
  rm -rf "$RUNTIME_DIR/include" 2>/dev/null || true
  rm -rf "$RUNTIME_DIR/lib/pkgconfig" 2>/dev/null || true
  find "$RUNTIME_DIR/lib" -name "*.a" -delete 2>/dev/null || true
  find "$RUNTIME_DIR/lib" -name "Makefile*" -delete 2>/dev/null || true
  find "$RUNTIME_DIR/lib" -name "config-*" -type d -prune -exec rm -rf {} + 2>/dev/null || true
  # Man pages — interactive doc, not used by the .app.
  rm -rf "$RUNTIME_DIR/share/man" 2>/dev/null || true
  # Runtime should not self-mutate. Remove package managers and interactive/dev
  # helper entry points after the locked install is complete.
  rm -f "$RUNTIME_DIR/bin/pip" "$RUNTIME_DIR/bin/pip3" "$RUNTIME_DIR/bin/pip3.13" 2>/dev/null || true
  rm -f "$RUNTIME_DIR/bin/idle3" "$RUNTIME_DIR/bin/idle3.13" "$RUNTIME_DIR/bin/pydoc3" "$RUNTIME_DIR/bin/pydoc3.13" 2>/dev/null || true
  rm -f "$RUNTIME_DIR/bin/python3-config" "$RUNTIME_DIR/bin/python3.13-config" 2>/dev/null || true
  rm -f "$RUNTIME_DIR/bin/f2py" "$RUNTIME_DIR/bin/numpy-config" 2>/dev/null || true
else
  # Windows layout — stdlib at Lib/, no separate include/lib split for
  # most dev-only artifacts. Same prune set, mapped paths.
  STDLIB_DIR="$RUNTIME_DIR/Lib"
  rm -rf "$STDLIB_DIR/test" 2>/dev/null || true
  rm -rf "$STDLIB_DIR/idlelib" "$STDLIB_DIR/turtledemo" 2>/dev/null || true
  rm -rf "$STDLIB_DIR/tkinter" 2>/dev/null || true
  rm -rf "$RUNTIME_DIR/tcl" 2>/dev/null || true
  rm -rf "$RUNTIME_DIR/Doc" 2>/dev/null || true
  rm -f "$RUNTIME_DIR/Scripts/pip"* "$RUNTIME_DIR/Scripts/idle"* "$RUNTIME_DIR/Scripts/pydoc"* 2>/dev/null || true
  rm -f "$RUNTIME_DIR/Scripts/f2py"* "$RUNTIME_DIR/Scripts/numpy-config"* 2>/dev/null || true
fi

rm -rf "$SITE_PACKAGES"/pip "$SITE_PACKAGES"/pip-*.dist-info 2>/dev/null || true
rm -rf "$SITE_PACKAGES"/setuptools "$SITE_PACKAGES"/setuptools-*.dist-info 2>/dev/null || true
rm -rf "$SITE_PACKAGES"/wheel "$SITE_PACKAGES"/wheel-*.dist-info 2>/dev/null || true

PRUNE_SIZE_AFTER="$(du -sk "$RUNTIME_DIR" | cut -f1)"
PRUNE_SAVED_KB=$((PRUNE_SIZE_BEFORE - PRUNE_SIZE_AFTER))
echo "[build] prune saved: $((PRUNE_SAVED_KB / 1024)) MB (before $((PRUNE_SIZE_BEFORE / 1024)) MB → after $((PRUNE_SIZE_AFTER / 1024)) MB)"

if [ "$HOST_OS" = "unix" ]; then
  echo "[build] runtime binary architecture"
  file "$PY_BIN" || true
fi
"$PY_BIN" -c "import platform, sys; print('  executable:', sys.executable); print('  machine:', platform.machine())"

# Last, on what actually ships (after the prune): the brain finds the program, it
# runs, and `.recover` salvages a small database damaged in four ways (#897).
if [ -n "$SQLITE_ZIP" ]; then
  echo "[build] verify the bundled sqlite3 program"
  "$PY_BIN" -B -P "$REPO_ROOT/scripts/check_bundled_sqlite3.py"
fi

SIZE_KB="$(du -sk "$RUNTIME_DIR" | cut -f1)"
SIZE="$(du -sh "$RUNTIME_DIR" | cut -f1)"
# Per-OS budget. Before torch (F2a #250) and the judge-training deps (F2c #280)
# every target sat at 125-390 MB under one 450 MB cap. Measured 2026-09-26 by the
# runtime-build workflow on the release runners, after pruning: macos-14 1046 MB,
# ubuntu-22.04 1490 MB, windows-2022 1039 MB (torch alone: 527 / 709 / 484 MB).
# Each budget is that size plus ~25% headroom, so it still trips if an unrelated
# dep drags hundreds of MB in. Making the training deps opt-in (#284) would trim
# ~150-210 MB. The runtime-build workflow runs this on PRs that touch deps, so a
# budget miss shows up there, not after a release tag.
case "$(uname -s)" in
  Darwin) DEFAULT_RUNTIME_MB=1300;;
  Linux)  DEFAULT_RUNTIME_MB=1850;;
  *)      DEFAULT_RUNTIME_MB=1300;;   # Windows (Git Bash: MINGW*/MSYS*)
esac
MAX_RUNTIME_MB="${MAX_RUNTIME_MB:-$DEFAULT_RUNTIME_MB}"
MAX_RUNTIME_KB=$((MAX_RUNTIME_MB * 1024))
if [ "$SIZE_KB" -gt "$MAX_RUNTIME_KB" ]; then
  echo "[build] FAIL: bundled runtime is $SIZE, budget is ${MAX_RUNTIME_MB}M" >&2
  exit 1
fi
echo "[build] PASS - bundled runtime ready at $RUNTIME_DIR ($SIZE, budget ${MAX_RUNTIME_MB}M)"
