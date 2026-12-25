#!/usr/bin/env python3
"""Fixed prompts (code, JSON, reasoning, prose), answers run to their end. One server start per call, one JSON line per prompt.
usage: text.py SERVER MODEL DRAFT N_MAX LABEL REPEAT GROUP[/GROUPS]   call the baseline LABEL "stock"; GROUP is 0-based; prompts are dealt over GROUPS (default 1)
ONLY=name,name in the environment limits the prompts, PROMPTS=prompts_new.py takes the second set."""
import ast, hashlib, json, os, re, signal, subprocess, sys, time, urllib.request
srv, model, draft, n, label, rep, grp = sys.argv[1:8]; gi, gn = (list(map(int, grp.split("/"))) + [1])[:2]; U = "http://127.0.0.1:18080"
DATE = os.environ.get("PROMPT_DATE", "2026-12-25")  # the chat template would insert today's date
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("PROMPTS", "prompts.py"))).read(); TESTS = ast.literal_eval(src[src.index("TESTS = ") + 8:])
def req(p, k, e):
    b = {"messages": [{"role": "user", "content": p}], "max_tokens": k, "temperature": 0, "seed": 1, "cache_prompt": False, "reasoning_effort": e, "chat_template_kwargs": {"current_date": DATE, "reasoning_effort": e}}
    return json.load(urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))
a = [srv, "-m", model, "--ctx-size", "16384", "--host", "127.0.0.1", "--port", "18080", "--jinja", "--parallel", "1", "--cache-ram", "0"]
if n != "0": a += ["--model-draft", draft, "--spec-type", "draft-dflash", "--spec-draft-n-max", n]
p = subprocess.Popen(a, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
try:
    for _ in range(240):
        if p.poll() is not None: sys.exit(f"{label}: server did not start")
        try: urllib.request.urlopen(U + "/health", timeout=2); break
        except OSError: time.sleep(0.25)
    req("Count from 1 to 20.", 24, "low")
    b = {"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": {"current_date": DATE}}
    q = json.load(urllib.request.urlopen(urllib.request.Request(U + "/apply-template", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=30))["prompt"]
    seen = re.search(r"Current date: ([0-9-]+)", q)[1]
    only = os.environ.get("ONLY", "").split(",")
    for name, prompt, effort in TESTS[gi::gn]:
        if only != [""] and name not in only: continue
        r = req(prompt, 8000, effort); t, c = r["timings"], r["choices"][0]; m = c["message"]; acc = t.get("draft_n_accepted", 0); steps = t["predicted_n"] - acc
        print(json.dumps({"setting": label, "n_max": int(n), "repeat": int(rep), "date": seen, "test": name, "tok_s": round(t["predicted_per_second"], 2), "tokens": t["predicted_n"], "steps": steps, "ms_per_step": round(t["predicted_ms"] / steps, 2), "drafted": t.get("draft_n", 0), "accepted": acc, "finish": c["finish_reason"], "reply": hashlib.sha256(((m.get("reasoning_content") or "") + "\0" + (m.get("content") or "")).encode()).hexdigest()[:12]}), flush=True)
finally:
    p.send_signal(signal.SIGTERM)
    try: p.wait(30)
    except subprocess.TimeoutExpired: p.kill()
