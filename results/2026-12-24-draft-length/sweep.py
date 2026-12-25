#!/usr/bin/env python3
"""Speed of a stock llama-server against draft length.

Successor of the runner that produced results.jsonl: same requests, with safety checks and more output
fields. Starts its own server on 127.0.0.1, checks that it is talking to that server, and stops only that one.
Tested against a stub server, not yet against a model.

  python3 sweep.py --server ./llama-server --model TARGET.gguf --draft DRAFTER.gguf --build b13489 0 3 5 7
"""
import argparse, json, os, pathlib, re, secrets, socket, subprocess, time, urllib.request

HERE = pathlib.Path(__file__).parent
OVERRIDES = ("GGML_VK_DISABLE_NARROW_MUL_MAT", "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT")
SERIES = ("test", "first", "repeat", "nine rows", "more prompts", "narrow tiles off", "integer dot product off")


def build_tag(v):
    if not re.fullmatch(r"b\d{1,6}", v):
        raise argparse.ArgumentTypeError("use a llama.cpp tag such as b13508")
    return v


p = argparse.ArgumentParser()
p.add_argument("--server", required=True)
p.add_argument("--model", required=True)
p.add_argument("--draft", required=True)
p.add_argument("--build", required=True, type=build_tag, help="llama.cpp tag, written to the output")
p.add_argument("--series", default="test", choices=SERIES, help="label, written to the output")
p.add_argument("--port", type=int, default=18080)
p.add_argument("--prompts", nargs="*", default=["code", "prose1", "prose2", "prose3", "reason"])
p.add_argument("--max-tokens", type=int, help="overrides the limits in prompts.json")
p.add_argument("drafts", type=int, nargs="+", help="values of --spec-draft-n-max; 0 runs without a drafter")
args = p.parse_args()
prompts = json.loads((HERE / "prompts.json").read_text())
url = f"http://127.0.0.1:{args.port}"

# llama.cpp reads settings from the environment. Only the two overrides may be set, and only to 1.
env = {k: v for k, v in os.environ.items() if k.startswith(("GGML_", "LLAMA_"))}
bad = [k for k, v in env.items() if k not in OVERRIDES or v != "1"]
if bad:
    raise SystemExit("unset these variables first: " + ", ".join(sorted(bad)))
unknown = [n for n in args.prompts if n not in prompts]
if unknown:
    raise SystemExit("unknown prompts: " + ", ".join(unknown))


def get(path):
    return json.load(urllib.request.urlopen(url + path, timeout=2))


def check_port_free():
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", args.port))
        except OSError:
            raise SystemExit(f"port {args.port} is in use")


def wait_ready(srv, name, limit=120):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if srv.poll() is not None:
            raise SystemExit("server did not start")
        try:
            get("/health")
            break
        except OSError:
            time.sleep(0.5)
    else:
        raise SystemExit(f"server was not ready after {limit} seconds")
    # The random name proves that this is the server started here and not another one.
    names = {x for m in get("/v1/models")["data"] for x in (m["id"], *(m.get("aliases") or []))}
    if srv.poll() is not None or name not in names:
        raise SystemExit("another server answers on this port")


def ask(q, limit):
    body = {"messages": [{"role": "user", "content": q["text"]}], "max_tokens": limit, "temperature": 0, "seed": 1,
            "cache_prompt": False, "reasoning_effort": q["effort"],
            "chat_template_kwargs": {"reasoning_effort": q["effort"]}}
    r = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))


for n in args.drafts:
    check_port_free()
    alias = "sweep-" + secrets.token_hex(8)
    cmd = [args.server, "-m", args.model, "--alias", alias, "--ctx-size", "16384", "--host", "127.0.0.1",
           "--port", str(args.port), "--jinja", "--parallel", "1", "--cache-ram", "0"]
    if n:
        cmd += ["--model-draft", args.draft, "--spec-type", "draft-dflash", "--spec-draft-n-max", str(n)]
    # The server log holds local paths, so it is not kept.
    srv = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_ready(srv, alias)
        for name in args.prompts:
            limit = args.max_tokens or prompts[name]["max_tokens"]
            r = ask(prompts[name], limit)
            t, m = r["timings"], r["choices"][0]["message"]
            drafted, accepted = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
            steps = t["predicted_n"] - accepted  # an estimate: it includes the first token and the request's edges
            print(json.dumps({
                "series": args.series, "build": args.build, "env": env, "spec_type": "draft-dflash" if n else None,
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
