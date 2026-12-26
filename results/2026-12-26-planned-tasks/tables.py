#!/usr/bin/env python3
"""Computes the tables of README.md from the files beside it. Standard library only."""
import collections, csv, os
D = os.path.dirname(os.path.abspath(__file__))
def rows(n): return list(csv.DictReader(open(os.path.join(D, n))))
def head(t, *c): print(f"\n{t}\n| " + " | ".join(c) + " |\n|" + " --- |" * len(c))
def line(*c): print("| " + " | ".join(str(x) for x in c) + " |")
def by(v, k):
    g = collections.defaultdict(list)
    for r in v: g[r[k]].append(r)
    return g
U = rows("runs.csv"); T = by(rows("tasks.csv"), "run"); Q = by(rows("requests.csv"), "run"); K = {(r["run"], r["kind"]): r for r in rows("time-by-kind-of-step.csv")}; S = by(rows("step-times.csv"), "run")
add = lambda v, k: sum(float(r[k]) for r in v)
name = lambda r: f"{r['gpu']}, {r['agents']}, {r['setting']}" + (f", run {r['repeat']}" if sum(x["gpu"] == r["gpu"] and x["setting"] == r["setting"] and x["agents"] == r["agents"] for x in U) > 1 else "")
head("Runs", "Run", "Minutes for all four", "Tasks per hour", "Tasks passed", "Hidden tests", "Thinking tokens", "Other tokens", "Tokens read", "Longest pause, s", "Peak GPU memory, GiB")
for r in U:
    q = Q[r["run"]]; h = [tuple(map(int, t["hidden_tests"].split("/"))) for t in T[r["run"]]]; w = float(r["seconds_for_all_four"])
    line(name(r), f"{w / 60:.2f}", f"{int(r['tasks_passed']) * 3600 / w:.1f}", r["tasks_passed"], f"{sum(a for a, _ in h)} of {sum(b for _, b in h)}", f"{add(q, 'thinking_tokens'):,.0f}", f"{add(q, 'other_tokens'):,.0f}", f"{add(q, 'read_tokens'):,.0f}", f"{float(r['longest_pause_while_another_agent_read_s']):.1f}", r["peak_gpu_memory_gib"])
head("Where the time goes, seconds (steps)", "Run", "Steps that read a prompt", "ms per token read", "4 write", "3 write", "2 write", "1 writes", "Sum")
for r in U:
    k = lambda x: K.get((r["run"], x), {"steps": 0, "seconds": 0}); c = lambda x: f"{float(k(x)['seconds']):.0f} ({k(x)['steps']})" if k(x)["steps"] else ""
    line(name(r), c("read"), f"{1e3 * float(k('read')['seconds']) / add(Q[r['run']], 'read_tokens'):.2f}", *(c(f"{n} write") for n in (4, 3, 2, 1)), f"{sum(float(x['seconds']) for (a, _), x in K.items() if a == r['run']):.0f}")
head("Steps without prompt rows: median ms from one step to the next", "Run", "Agents writing", "Rows", "Target passes", "Median, ms", "Steps")
for r in U:
    for s in S[r["run"]]: line(name(r), s["agents_writing"], s["rows"], s["target_passes"], s["median_ms"], s["steps"])
V = by(rows("speed-by-agents-writing.csv"), "run"); head("tok/s of all agents together while nobody reads, by agents writing (seconds)", "Run", "4", "3", "2", "1")
for r in U:
    v = {x["agents_writing"]: f"{float(x['tok_s_all_agents']):.1f} ({float(x['seconds_without_reading']):.0f})" for x in V[r["run"]]}; line(name(r), *(v.get(k, "") for k in "4321"))
head("Tasks: minutes, thinking tokens", "Run", *(f"Task {i}" for i in "1234"))
for r in U:
    line(name(r), *(f"{float(t['minutes']):.1f}, {add([q for q in Q[r['run']] if q['task'] == t['task']], 'thinking_tokens'):,.0f}" for t in sorted(T[r["run"]], key=lambda t: t["task"])))
head("One agent at a time: speed by part", "Run", "Thinking, tok/s", "Other, tok/s", "Requests")
for r in U:
    q = Q[r["run"]]
    if r["agents"] == "1 at a time": line(name(r), f"{add(q, 'thinking_tokens') / add(q, 'thinking_s'):.1f}", f"{add(q, 'other_tokens') / add(q, 'other_s'):.1f}", len(q))
big = lambda v: sorted((float(q["thinking_tokens"]) for q in v), reverse=True)
print("\nShare of the thinking in the tenth of the requests that think most:", {r["run"]: f"{100 * sum(big(Q[r['run']])[:len(Q[r['run']]) // 10]) / sum(big(Q[r['run']])):.0f}%" for r in U})
