#!/usr/bin/env python3
"""Compare llama-server builds: same prompt, temperature 0, seed 1, order A B, B A, A B ... One JSON line per run.
usage: parity.py MODEL DRAFT REPEATS N_MAX[,N_MAX...] NAME=SERVER NAME=SERVER ... ; call the baseline "stock"; N_MAX 0 = no drafter; EXTRA_ARGS in the environment is added."""
import hashlib, json, os, signal, subprocess, sys, time, urllib.request
model, draft, pairs, ns = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(",")
builds = [a.rsplit("=", 1) for a in sys.argv[5:]]; U = "http://127.0.0.1:18080"
DATE = os.environ.get("PROMPT_DATE", "2026-12-25")  # the chat template would insert today's date
P = "Return only JSON: an array of 8 fictional servers with the keys name, cpu_cores, memory_gib, disks (array of size_gb and type) and tags."
def req(n):
    b = {"messages": [{"role": "user", "content": P}], "max_tokens": n, "temperature": 0, "seed": 1, "cache_prompt": False, "reasoning_effort": "low", "chat_template_kwargs": {"current_date": DATE, "reasoning_effort": "low"}}
    return json.load(urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=300))
def run(name, srv, n, pair):
    a = [srv, "-m", model, "--ctx-size", "16384", "--host", "127.0.0.1", "--port", "18080", "--jinja", "--parallel", "1", "--cache-ram", "0"] + os.environ.get("EXTRA_ARGS", "").split()
    if n != "0": a += ["--model-draft", draft, "--spec-type", "draft-dflash", "--spec-draft-n-max", n]
    p = subprocess.Popen(a, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    try:
        for _ in range(240):
            if p.poll() is not None: sys.exit(f"{name}: server did not start")
            try: urllib.request.urlopen(U + "/health", timeout=2); break
            except OSError: time.sleep(0.25)
        req(24)  # compiles the shaders that loading did not
        r = req(1200); t = r["timings"]; m = r["choices"][0]["message"]; steps = t["predicted_n"] - t.get("draft_n_accepted", 0)
        print(json.dumps({"setting": name, "n_max": int(n), "repeat": pair + 1, "date": DATE, "ms_per_step": round(t["predicted_ms"] / steps, 3), "steps": steps, "tokens": t["predicted_n"], "tok_s": round(t["predicted_per_second"], 3), "prompt_tok_s": round(t["prompt_per_second"], 1), "drafted": t.get("draft_n", 0), "accepted": t.get("draft_n_accepted", 0), "finish": r["choices"][0]["finish_reason"], "reply": hashlib.sha256(((m.get("reasoning_content") or "") + "\0" + (m.get("content") or "")).encode()).hexdigest()[:12]}), flush=True)
    finally:
        p.send_signal(signal.SIGTERM)
        try: p.wait(30)
        except subprocess.TimeoutExpired: p.kill()
for pair in range(pairs):
    for n in ns:
        for name, srv in (builds if pair % 2 == 0 else builds[::-1]): run(name, srv, n, pair)
