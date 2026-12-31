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
def stored(): return [p.name for p in persona.rglob("*.jsonl") if p.name != "parse_failures.jsonl" and "stand-in answering" in p.read_text(encoding="utf-8", errors="replace")]
def seen(): return (work / "claude.log").read_text(encoding="utf-8").count('"sees_message": true, "mcp"')
def say(name):
    x, y = (930, 617) if WIN else (947, 568); n = seen()
    for attempt in range(4):
        w = window(); m = Mouse(); m.position = (w[0] + x, w[1] + y); time.sleep(.5); m.click(Button.left); time.sleep(1)
        k = Controller(); k.type("ping from the window"); time.sleep(1); shot(name + "-typed"); k.press(Key.enter); k.release(Key.enter)
        if wait_for(lambda: seen() > n, 25)[0]: break
    time.sleep(6); shot(name + "-answered"); print("RESULT", name, "claude was asked:", seen() > n, "attempt", attempt + 1, "| stored in", stored())
def look(when):
    b = json.loads((persona / "bridge.json").read_text(encoding="utf-8")); pid = b["pid"]
    try: exe = os.readlink(f"/proc/{pid}/exe"); alive = True
    except OSError as e: exe, alive = repr(e), os.path.exists(f"/proc/{pid}")
    root = exe.split("/usr/lib/")[0].replace(" (deleted)", "")
    try: files = len(os.listdir(root))
    except OSError as e: files = repr(e)
    print("RESULT", when, "| brain pid", pid, "alive", alive, "| health", bool(health()), "| its folder", root, files, "| mounted", root in open("/proc/mounts").read())
def click(x, y): m = Mouse(); m.position = (w[0] + x, w[1] + y); time.sleep(.5); m.click(Button.left); time.sleep(1)
def browsers():
    names = ("msedge.exe", "chrome.exe", "firefox.exe") if WIN else ("chrome", "firefox", "chromium")
    out = subprocess.run(["tasklist"] if WIN else ["ps", "-eo", "comm"], capture_output=True, text=True).stdout.lower().splitlines()
    return sum(l.startswith(names) for l in out)
def close():
    if WIN: subprocess.run(["taskkill", "/IM", "nellface.exe"], capture_output=True)
    else:
        i = subprocess.run(["xdotool", "search", "--onlyvisible", "--name", "Companion Emergence"], capture_output=True, text=True).stdout.split()[-1]
        subprocess.run(["wmctrl", "-ic", hex(int(i))])
AUTH, LINK, CODE, FINISH = ((780, 157), (796, 156), (884, 229), (767, 257)) if WIN else ((773, 122), (793, 122), (927, 210), (760, 235))
ok = {}
click(*AUTH); time.sleep(8); before = browsers(); click(*LINK); time.sleep(10); ok["the sign-in link opens a browser"] = browsers() > before; shot("login-link")
for b in ("msedge.exe", "chrome.exe", "firefox.exe") if WIN else ("chrome", "firefox"): subprocess.run(["taskkill", "/F", "/IM", b] if WIN else ["pkill", "-9", b], capture_output=True)
time.sleep(2); window(); time.sleep(1); click(*CODE); Controller().type("test-code"); time.sleep(.5); shot("login-code"); click(*FINISH)
ok["sign-in finishes"] = bool(wait_for(lambda: (home / "claude-config" / ".brain-authed").exists(), 40)[0])
time.sleep(45); wait_for(health, 120); time.sleep(5); shot("login-done")
n = seen(); say("first"); ok["a message is answered"] = seen() > n
if not WIN: look("app open")
close(); time.sleep(20); ok["the app closes"] = p.poll() is not None
if not WIN: look("closed, +20s")
p = subprocess.Popen([app], stdout=open(work / "app2.log", "wb"), stderr=subprocess.STDOUT)
wait_for(window, 60); ok["the brain is there after reopening"] = bool(wait_for(health, 90)[0]); time.sleep(12); window(); time.sleep(2); shot("reopened")
n = seen(); say("second"); ok["a message is answered after reopening"] = seen() > n
mcp = [json.loads(l).get("mcp") for l in (work / "claude.log").read_text(encoding="utf-8").splitlines()]; ok["her tools start every time"] = all(x and x.endswith(" tools") and x != "0 tools" for x in mcp if x is not None) and any(mcp)
for k, v in ok.items(): print("RESULT", "PASS" if v else "FAIL", k)
log = work / "claude.log"
for l in (log.read_text(encoding="utf-8").splitlines() if log.exists() else []): print("CLAUDE", l[:700])
f = home / "launch-failures.log"; print("FAILURES", f.read_text(encoding="utf-8")[-1500:] if f.exists() else "none")
print("APPLOG", (work / "app.log").read_text(encoding="utf-8", errors="replace")[-600:])
rt = [x for x in home.rglob("*.log")]; 
for x in rt:
    for l in x.read_text(encoding="utf-8", errors="replace").splitlines():
        if " ERROR " in l or "Error" in l or "Traceback" in l: print("BRAINLOG", x.name, l[:260])
p.terminate(); sys.exit(0 if h and all(ok.values()) else 1)
