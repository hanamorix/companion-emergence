"""A stand-in for the claude CLI: a fixed answer, no model. Like the real one it starts the tool server it is given."""
import json, os, subprocess, sys

REPLY = "Hello Probe, this is the stand-in answering."

def tools(config):
    entry = json.load(open(config, encoding="utf-8"))["mcpServers"]["brain-tools"]
    p = subprocess.Popen([entry["command"], *entry.get("args", [])], env={**os.environ, **entry.get("env", {})},
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    def ask(i, method, params):
        p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params}) + "\n"); p.stdin.flush()
        return json.loads(p.stdout.readline())
    try:
        ask(1, "initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "probe", "version": "0"}})
        p.stdin.write('{"jsonrpc":"2.0","method":"notifications/initialized"}\n'); p.stdin.flush()
        return "%d tools" % len(ask(2, "tools/list", {})["result"]["tools"])
    except Exception as e:
        p.kill(); return "TOOL SERVER FAILED %r %s" % (e, p.stderr.read()[-600:])
    finally:
        p.kill()

def main():
    a = sys.argv[1:]
    leaked = {k: v for k, v in os.environ.items() if k in ("PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH") and v}
    row = {"argv": [x[:60] for x in a[:8]], "leaked": leaked}
    out = ""
    if a == ["--help"]:
        out = "  --output-format <format>  Output format\n  --tools <tools...>  Tools"
    elif a == ["--version"]:
        out = "2.1.284 (Claude Code)"
    elif a[:2] == ["auth", "status"]:
        out = json.dumps({"loggedIn": not os.path.exists(os.environ["STAND_IN_LOG"] + ".signed-out")})
    elif a[:2] == ["auth", "login"]:
        print("Opening browser to sign in...\nIf the browser didn't open, visit: https://claude.com/cai/oauth/authorize?code=true&client_id=probe&x=1", flush=True)
        row["code"] = sys.stdin.readline().strip()
        if row["code"] == "test-code": os.remove(os.environ["STAND_IN_LOG"] + ".signed-out")
        with open(os.environ["STAND_IN_LOG"], "a", encoding="utf-8") as f: f.write(json.dumps(row) + "\n")
        os._exit(0 if row["code"] == "test-code" else 1)  # the app no longer reads our output
    else:
        prompt = sys.stdin.buffer.read().decode("utf-8", "replace")
        row["prompt_end"] = prompt[-160:]
        row["sees_message"] = "ping from the window" in prompt
        if "--mcp-config" in a:
            row["mcp"] = tools(a[a.index("--mcp-config") + 1])
        result = {"type": "result", "subtype": "success", "is_error": False, "result": REPLY, "total_cost_usd": 0,
                  "usage": {"input_tokens": 1, "output_tokens": 1}}
        if "stream-json" in a:
            out = json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": REPLY}]}}) + "\n"
        out += json.dumps(result)
    with open(os.environ["STAND_IN_LOG"], "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(out)
