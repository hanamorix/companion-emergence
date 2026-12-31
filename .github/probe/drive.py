"""Starts the installed app with a throwaway persona, takes pictures, types one message. argv: app, nell command..."""
import json, os, pathlib, subprocess, sys, time, urllib.request
from PIL import ImageGrab
from pynput.keyboard import Controller, Key
from pynput.mouse import Button, Controller as Mouse

WIN = sys.platform == "win32"
app, nell = sys.argv[1], sys.argv[2:]
work = pathlib.Path(os.environ["PROBE_DIR"]); shots = work / "shots"; shots.mkdir(parents=True, exist_ok=True)
home = work / "home"; os.environ["KINDLED_HOME"] = str(home); os.environ["STAND_IN_LOG"] = str(work / "claude.log")
persona = home / "personas" / "probe"

def shot(name): ImageGrab.grab().save(shots / f"{name}.png")
def health():
    try:
        b = json.loads((persona / "bridge.json").read_text(encoding="utf-8"))
        r = urllib.request.Request(f"http://127.0.0.1:{b['port']}/health", headers={"Authorization": f"Bearer {b.get('auth_token')}"})
        return json.loads(urllib.request.urlopen(r, timeout=5).read())
    except Exception: return None
def wait_for(what, seconds):
    t = time.time()
    while time.time() - t < seconds:
        if (v := what()): return v, int(time.time() - t)
        time.sleep(2)
    return None, seconds
def window():
    if WIN:
        import ctypes; from ctypes import wintypes
        u = ctypes.windll.user32; u.SetProcessDPIAware(); h = u.FindWindowW(None, "Companion Emergence")
        if not h: return None
        u.SetWindowPos(h, 0, 0, 0, 0, 0, 0x0041); u.SetForegroundWindow(h)
        r = wintypes.RECT(); u.GetWindowRect(h, ctypes.byref(r)); return r.left, r.top, r.right, r.bottom
    i = subprocess.run(["xdotool", "search", "--onlyvisible", "--name", "Companion Emergence"], capture_output=True, text=True).stdout.split()
    if not i: return None
    subprocess.run(["xdotool", "windowactivate", i[-1]]); g = subprocess.run(["xdotool", "getwindowgeometry", "--shell", i[-1]], capture_output=True, text=True).stdout
    d = dict(l.split("=") for l in g.split()); x, y = int(d["X"]), int(d["Y"]); return x, y, x + int(d["WIDTH"]), y + int(d["HEIGHT"])
def replies():
    return [p.name for p in persona.rglob("*.jsonl") if "stand-in answering" in p.read_text(encoding="utf-8", errors="replace")]

subprocess.run([*nell, "init", "--persona", "probe", "--user-name", "Probe", "--voice-template", "default", "--fresh"], check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
(home / "app_config.json").write_text('{"selected_persona": "probe", "always_on_top": false, "reduced_motion": false}', encoding="utf-8")
(home / "claude-config").mkdir(exist_ok=True); (work / "claude.log.signed-out").touch()
p = subprocess.Popen([app], stdout=open(work / "app.log", "wb"), stderr=subprocess.STDOUT)
h, s = wait_for(health, 180); print("RESULT brain", f"{h['version']} {h.get('build')} after {s}s" if h else "DID NOT START")
time.sleep(12); w = window(); print("RESULT screen", ImageGrab.grab().size, "window", w); time.sleep(2); shot("1-started")
if not WIN:
    b = work / "browser"; b.write_text('#!/bin/sh\n{ echo "$@"; env | grep -E "^(LD_LIB|PYTHON|APPDIR|GDK_BACKEND)"; } >> "%s"\n' % (work / "browser.log")); b.chmod(0o755)
def key(k): c = Controller(); c.press(k); c.release(k); time.sleep(.7)
def procs(): return subprocess.run(["tasklist"], capture_output=True, text=True).stdout.lower().count(".exe") if WIN else 0
def browsers(): return [l.split()[0] for l in subprocess.run(["tasklist"], capture_output=True, text=True).stdout.splitlines() if l.lower().startswith(("msedge.exe", "chrome.exe", "firefox.exe", "iexplore.exe"))] if WIN else []
ax, ay = map(int, os.environ["AUTH"].split(",")); before = len(browsers())
m = Mouse(); m.position = (w[0] + ax, w[1] + ay); time.sleep(.5); m.click(Button.left); time.sleep(8); shot("login-1-after-authorize")
def click(x, y): m.position = (w[0] + x, w[1] + y); time.sleep(.5); m.click(Button.left); time.sleep(1)
LINK, CODE, FINISH = ((796, 156), (884, 229), (767, 257)) if WIN else ((793, 122), (927, 194), (760, 219))
click(*LINK); time.sleep(10)
shot("login-3-link-opened"); f = work / "browser.log"
print("RESULT browser got:", repr(f.read_text()) if not WIN and f.exists() else (f"{before} -> {len(browsers())} browser processes" if WIN else "NOTHING"))
if WIN:
    for b in ("msedge.exe", "chrome.exe", "firefox.exe", "iexplore.exe"): subprocess.run(["taskkill", "/F", "/IM", b], capture_output=True)
window(); time.sleep(2); click(*CODE); Controller().type("test-code"); time.sleep(.5); shot("login-4-code"); click(*FINISH); time.sleep(10); shot("login-5-done")
print("RESULT signed in, marker written:", (home / "claude-config" / ".brain-authed").exists())
log = work / "claude.log"
for l in (log.read_text(encoding="utf-8").splitlines() if log.exists() else []): print("CLAUDE", l[:700])
f = home / "launch-failures.log"; print("FAILURES", f.read_text(encoding="utf-8")[-1500:] if f.exists() else "none")
print("APPLOG", (work / "app.log").read_text(encoding="utf-8", errors="replace")[-600:])
rt = [x for x in home.rglob("*.log")]; 
for x in rt:
    for l in x.read_text(encoding="utf-8", errors="replace").splitlines():
        if " ERROR " in l or "Error" in l or "Traceback" in l: print("BRAINLOG", x.name, l[:260])
p.terminate(); sys.exit(0 if h else 1)
