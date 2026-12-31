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
(home / "claude-config").mkdir(exist_ok=True); (home / "claude-config" / ".brain-authed").touch()
p = subprocess.Popen([app], stdout=open(work / "app.log", "wb"), stderr=subprocess.STDOUT)
h, s = wait_for(health, 180); print("RESULT brain", f"{h['version']} {h.get('build')} after {s}s" if h else "DID NOT START")
time.sleep(12); w = window(); print("RESULT screen", ImageGrab.grab().size, "window", w); time.sleep(2); shot("1-started")
click = os.environ.get("CLICK")
if w and click and h:
    x, y = map(int, click.split(",")); m = Mouse(); m.position = (w[2] + x if x < 0 else w[0] + x, w[3] + y if y < 0 else w[1] + y); time.sleep(.5); m.click(Button.left); time.sleep(1)
    k = Controller(); k.type("ping from the window"); time.sleep(1); shot("2-typed"); k.press(Key.enter); k.release(Key.enter)
    r, s = wait_for(replies, 90); time.sleep(3); shot("3-answered"); print("RESULT reply stored in", r, f"after {s}s")
# Close and reopen: signed out this time.
(work / "claude.log.signed-out").touch(); (home / "claude-config" / ".brain-authed").unlink()
if WIN: subprocess.run(["taskkill", "/IM", "nellface.exe"], capture_output=True)
else: subprocess.run(["pkill", "-x", "nellface"])
time.sleep(8); p = subprocess.Popen([app], stdout=open(work / "app2.log", "wb"), stderr=subprocess.STDOUT)
wait_for(window, 60); h2, s = wait_for(health, 120); time.sleep(12); window(); time.sleep(2); shot("4-reopened-signed-out"); print("RESULT reopened, brain", bool(h2))
log = work / "claude.log"
for l in (log.read_text(encoding="utf-8").splitlines() if log.exists() else []): print("CLAUDE", l[:700])
f = home / "launch-failures.log"; print("FAILURES", f.read_text(encoding="utf-8")[-1500:] if f.exists() else "none")
print("APPLOG", (work / "app.log").read_text(encoding="utf-8", errors="replace")[-600:])
rt = [x for x in home.rglob("*.log")]; 
for x in rt:
    for l in x.read_text(encoding="utf-8", errors="replace").splitlines():
        if " ERROR " in l or "Traceback" in l: print("BRAINLOG", x.name, l[:300])
p.terminate(); sys.exit(0 if h else 1)
