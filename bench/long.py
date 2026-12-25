#!/usr/bin/env python3
"""Speed behind long prompts: two tasks over one source file of llama.cpp b13489, about 2K or 32K tokens. One server start per call, one JSON line per task.
usage: long.py SERVER MODEL DRAFT N_MAX LABEL REPEAT 2K|32K LLAMA_CPP_DIR   call the baseline LABEL "stock"; LLAMA_CPP_DIR is a source tree of b13489, patched or not"""
import hashlib, json, os, re, signal, subprocess, sys, time, urllib.request
srv, model, draft, n, label, rep, size, src = sys.argv[1:9]; U = "http://127.0.0.1:18080"
DATE = os.environ.get("PROMPT_DATE", "2026-12-25")  # the chat template would insert today's date
FILES = {"2K": ("src/llama-impl.cpp", "4dfe550b2e60e378edc50fe8c558469a65f4b4e4d2226f14e5854c84d046a487"), "32K": ("common/common.cpp", "0b15919c64f99e8ca191a80696ffe11ec0ed82967b1c7cf15896d112432930c8")}
TASKS = {
    "code": "Write a standalone C++17 test program for the string helper functions in the file above. Use only the standard library and assert, copy the functions you test into the program, and cover at least four functions with three cases each. Reply with one code block.",
    "prose": "Explain the file above to a new contributor in about 600 words of plain prose: what it is for, how its parts work together, and what to be careful with when changing it. No code and no lists.",
}
def prompt(s, t):
    path, want = FILES[s]; b = open(os.path.join(src, path), "rb").read()
    if hashlib.sha256(b).hexdigest() != want: sys.exit(f"{path} is not the file of b13489")
    return f"File {path} of llama.cpp:\n\n```cpp\n{b.decode()}```\n\n{TASKS[t]}"
def post(path, b): return json.load(urllib.request.urlopen(urllib.request.Request(U + path, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1200))
def req(p, k): return post("/v1/chat/completions", {"messages": [{"role": "user", "content": p}], "max_tokens": k, "temperature": 0, "seed": 1, "cache_prompt": False, "reasoning_effort": "low", "chat_template_kwargs": {"current_date": DATE, "reasoning_effort": "low"}})
P = {t: prompt(size, t) for t in TASKS}; warm = prompt("2K", "prose")
a = [srv, "-m", model, "--ctx-size", "49152", "--host", "127.0.0.1", "--port", "18080", "--jinja", "--parallel", "1", "--cache-ram", "0"]
if n != "0": a += ["--model-draft", draft, "--spec-type", "draft-dflash", "--spec-draft-n-max", n]
p = subprocess.Popen(a, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
try:
    for _ in range(240):
        if p.poll() is not None: sys.exit(f"{label}: server did not start")
        try: urllib.request.urlopen(U + "/health", timeout=2); break
        except OSError: time.sleep(0.25)
    req(warm, 24)  # compiles the shaders for reading and writing
    seen = re.search(r"Current date: ([0-9-]+)", post("/apply-template", {"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": {"current_date": DATE}})["prompt"])[1]
    for t in TASKS:
        r = req(P[t], 6000); m, c = r["timings"], r["choices"][0]; g = c["message"]; acc = m.get("draft_n_accepted", 0); steps = m["predicted_n"] - acc
        print(json.dumps({"setting": label, "n_max": int(n), "repeat": int(rep), "date": seen, "length": size, "test": t, "prompt_sha256": hashlib.sha256(P[t].encode()).hexdigest(), "prompt_tokens": m["prompt_n"], "prompt_tok_s": round(m["prompt_per_second"], 1), "tok_s": round(m["predicted_per_second"], 2), "tokens": m["predicted_n"], "steps": steps, "ms_per_step": round(m["predicted_ms"] / steps, 2), "drafted": m.get("draft_n", 0), "accepted": acc, "finish": c["finish_reason"], "reply": hashlib.sha256(((g.get("reasoning_content") or "") + "\0" + (g.get("content") or "")).encode()).hexdigest()[:12]}), flush=True)
finally:
    p.send_signal(signal.SIGTERM)
    try: p.wait(30)
    except subprocess.TimeoutExpired: p.kill()
