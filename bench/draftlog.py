#!/usr/bin/env python3
"""Start llama-server on loopback, run prompts, print one JSON line per request, stop the server.
usage: draftlog.py SERVER MODEL DRAFT N_MAX LOGFILE [MAX_TOKENS] ; N_MAX 0 = no drafter. Extra environment is passed through."""
import json, os, signal, subprocess, sys, time, urllib.request
srv, model, draft, n, logf = sys.argv[1:6]; k = int(sys.argv[6]) if len(sys.argv) > 6 else 300
U = "http://127.0.0.1:18080"
DATE = os.environ.get("PROMPT_DATE", "2026-12-25")  # the chat template would insert today's date
P = "Return only JSON: an array of 25 fictional servers with the keys name, cpu_cores, memory_gib, disks (array of size_gb and type) and tags."
a = [srv, "-m", model, "--ctx-size", "16384", "--host", "127.0.0.1", "--port", "18080", "--jinja", "--parallel", "1", "--cache-ram", "0", "-lv", "4"]
if n != "0": a += ["--model-draft", draft, "--spec-type", "draft-dflash", "--spec-draft-n-max", n]
with open(logf, "w") as log:
    p = subprocess.Popen(a, stdout=log, stderr=log, stdin=subprocess.DEVNULL)
    try:
        for _ in range(240):
            if p.poll() is not None: sys.exit("server did not start")
            try: urllib.request.urlopen(U + "/health", timeout=2); break
            except OSError: time.sleep(0.5)
        b = {"messages": [{"role": "user", "content": P}], "max_tokens": k, "temperature": 0, "seed": 1, "cache_prompt": False, "reasoning_effort": "low", "chat_template_kwargs": {"current_date": DATE, "reasoning_effort": "low"}}
        r = json.load(urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=300))
        print(json.dumps({"n_max": n, **r["timings"]}))
    finally:
        p.send_signal(signal.SIGTERM)
        try: p.wait(30)
        except subprocess.TimeoutExpired: p.kill()
