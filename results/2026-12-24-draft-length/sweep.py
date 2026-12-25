#!/usr/bin/env python3
"""Speed of a stock llama-server against draft length.

Cleaned copy of the script that produced results.jsonl: paths are now arguments, prompts come from
prompts.json, and the output has more fields. Starts and stops its own server on 127.0.0.1.

  python3 sweep.py --server ./llama-server --model TARGET.gguf --draft DRAFTER.gguf --build b13489 0 3 5 7
"""
import argparse, json, os, pathlib, subprocess, time, urllib.request

HERE = pathlib.Path(__file__).parent
p = argparse.ArgumentParser()
p.add_argument("--server", required=True)
p.add_argument("--model", required=True)
p.add_argument("--draft", required=True)
p.add_argument("--build", required=True, help="llama.cpp tag, written to the output")
p.add_argument("--series", default="", help="label, written to the output")
p.add_argument("--port", type=int, default=18080)
p.add_argument("--prompts", nargs="*", default=["code", "prose1", "prose2", "prose3", "reason"])
p.add_argument("--max-tokens", type=int, help="overrides the limits in prompts.json")
p.add_argument("drafts", type=int, nargs="+", help="values of --spec-draft-n-max; 0 runs without a drafter")
args = p.parse_args()
prompts = json.loads((HERE / "prompts.json").read_text())
url = f"http://127.0.0.1:{args.port}"


def ask(q, limit):
    body = {"messages": [{"role": "user", "content": q["text"]}], "max_tokens": limit, "temperature": 0, "seed": 1,
            "cache_prompt": False, "reasoning_effort": q["effort"],
            "chat_template_kwargs": {"reasoning_effort": q["effort"]}}
    r = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))


for n in args.drafts:
    cmd = [args.server, "-m", args.model, "--ctx-size", "16384", "--host", "127.0.0.1", "--port", str(args.port),
           "--jinja", "--parallel", "1", "--cache-ram", "0"]
    if n:
        cmd += ["--model-draft", args.draft, "--spec-type", "draft-dflash", "--spec-draft-n-max", str(n)]
    # The server log holds local paths, so it is not kept.
    srv = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            if srv.poll() is not None:
                raise SystemExit("server did not start")
            try:
                urllib.request.urlopen(url + "/health", timeout=2)
                break
            except OSError:
                time.sleep(0.5)
        for name in args.prompts:
            limit = args.max_tokens or prompts[name]["max_tokens"]
            r = ask(prompts[name], limit)
            t, m = r["timings"], r["choices"][0]["message"]
            drafted, accepted = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
            steps = t["predicted_n"] - accepted  # an estimate: it includes the first token and the request's edges
            print(json.dumps({
                "series": args.series, "build": args.build, "env": {k: v for k, v in os.environ.items() if k.startswith("GGML_VK_")}, "spec_type": "draft-dflash" if n else None,
                "draft_max": n, "prompt": name, "max_tokens": limit, "tokens": t["predicted_n"],
                "tok_s": round(t["predicted_per_second"], 1), "tok_per_step": round(t["predicted_n"] / steps, 2),
                "ms_per_step": round(t["predicted_ms"] / steps, 1), "drafted_per_step": round(drafted / steps, 1),
                "accepted_pct": round(100 * accepted / drafted) if drafted else None,
                "reasoning_chars": len(m.get("reasoning_content") or ""),
                "answer_chars": len(m.get("content") or "")}), flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(20)
        except subprocess.TimeoutExpired:
            srv.kill()
