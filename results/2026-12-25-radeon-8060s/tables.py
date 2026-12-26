#!/usr/bin/env python3
"""Computes the tables of README.md from the files beside it. Standard library only."""
import collections, csv, json, os, statistics as st
D = os.path.dirname(os.path.abspath(__file__))
def rows(n): return list(csv.DictReader(open(os.path.join(D, n))))
def lines(n): return [json.loads(l) for l in open(os.path.join(D, n))]
def group(v, *k):
    g = collections.defaultdict(list)
    for r in v: g[tuple(r[x] for x in k)].append(r)
    return g
def head(t, *c): print(f"\n{t}\n| " + " | ".join(c) + " |\n|" + " --- |" * len(c))
def line(*c): print("| " + " | ".join(str(x) for x in c) + " |")
G = group(lines("reads.jsonl"), "prompt_tokens", "setting"); B = group(rows("read-batches.csv"), "prompt_tokens", "setting"); m = lambda n, s: st.median(r["tok_s"] for r in G[n, s])
head("Reading: medians in tok/s, full batches of 512 as means in ms", "Prompt", "Setting", "Reads", "tok/s", "Against stock", "ms per full batch")
for n, s in sorted(G): line(n, s, len(G[n, s]), f"{m(n, s):.1f}", f"{100 * (m(n, s) / m(n, 'stock') - 1):+.1f}%", f"{st.mean(float(r['ms']) for r in B[str(n), s]):.0f}")
A = lines("answers.jsonl"); head("Answers with 15 drafts, one slot: ms per step (tok/s)", "Prompt", "stock", "packed", "wide")
for p in dict.fromkeys(r["prompt"] for r in A):
    for i in range(max(len([r for r in A if r["prompt"] == p and r["setting"] == s]) for s in ("stock",))): line(p, *(f"{r['ms_per_step']:.1f} ({r['tok_s']:.1f})" for r in ([r for r in A if r["prompt"] == p and r["setting"] == s][i] for s in ("stock", "packed", "wide"))))
c = {s: [r for r in A if r["prompt"] != "JSON" and r["setting"] == s] for s in ("stock", "packed", "wide")}
print("Three code prompts, steps weighted:", {s: f"{sum(r['ms_per_step'] * r['steps'] for r in v) / sum(r['steps'] for r in v):.1f} ms, {sum(r['tokens'] for r in v) / sum(r['steps'] for r in v):.2f} tokens per step" for s, v in c.items()})
head("Four slots, 62,510 tokens each", "Setting", "Drafts", "Rows", "Text", "ms per full step", "Full steps timed", "Tokens per step and slot")
for r in lines("slots.jsonl"): line(r["setting"], r["drafts"], 4 * (r["drafts"] + 1), r["text"], r["ms_per_full_step"], r["full_steps_timed"], r["tokens_per_step_and_slot"])
C = rows("check-fp64.csv"); f = [r for r in C if r["verdict"] != "ok"]; print(f"\nSingle products against FP64: {len(C)} rows, {len(f)} failed: {sorted({r['case'] for r in f})}, largest error {f[0]['max']} against {f[0]['limit_max']}; values that differ from the kernel for 3 to 16 rows: {sum(int(r['values_differing_from_16_row_kernel']) for r in C)}")
for r in rows("telemetry.csv"): print(dict(r))
