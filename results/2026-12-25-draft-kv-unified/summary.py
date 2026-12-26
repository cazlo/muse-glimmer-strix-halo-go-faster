#!/usr/bin/env python3
"""Computes the tables of README.md from the files beside it. Python 3 standard library only."""
import collections, json, os
D = os.path.dirname(os.path.abspath(__file__))
def read(n): return [json.loads(l) for l in open(os.path.join(D, n))]
def pct(a, b): return f"{100 * (b / a - 1):+.1f}%"
def mean(v): v = list(v); return sum(v) / len(v)
def step(q): return sum(d["ms_per_step"] * d["steps"] for d in q) / sum(d["steps"] for d in q)
def tps(q): return sum(d["tokens"] for d in q) / sum(d["steps"] for d in q)

def table(name, field):
    R, Q = collections.defaultdict(dict), collections.defaultdict(list)
    for d in read(name):
        k = (d["slots"], d["n_max"], d["kernels"], d["drafter"])
        if d["kind"] == "round": R[k][d["pass"]] = d[field]
        else: Q[k].append(d)
    print(f"\n{name}, {field}\n| Slots | Drafts | Kernels | Separate | Joined | Change | Per pass | ms per step | Tokens per step | Same replies |\n| ---: | ---: | --- | ---: | ---: | ---: | --- | --- | --- | --- |")
    for s, n, k, x in sorted(R):
        if x != "separate": continue
        a, b = (s, n, k, x), (s, n, k, "joined"); A, B = mean(R[a].values()), mean(R[b].values())
        reply = {(d["pass"], d["slot"]): d.get("reply") for d in Q[a]}; same = sum(reply[(d["pass"], d["slot"])] == d.get("reply") for d in Q[b])
        print(f"| {s} | {n} | {k} | {A:.2f} | {B:.2f} | {pct(A, B)} | {', '.join(pct(R[a][p], R[b][p]) for p in sorted(R[a]))} | {step(Q[a]):.1f} to {step(Q[b]):.1f} | {tps(Q[a]):.3f}, {tps(Q[b]):.3f} | {f'{same} of {len(Q[b])}' if 'reply' in Q[b][0] else 'not recorded'} |")

table("short-prompts.jsonl", "tok_s_wall")
table("long-contexts.jsonl", "tok_s_wall")
table("long-contexts.jsonl", "tok_s_decode")
print("\none-busy-slot.jsonl"); G = collections.defaultdict(list)
for d in read("one-busy-slot.jsonl"): G[(d["slots"], d["build"])].append(d)
for (s, b), q in G.items(): print(f"| {s} | {b} | {step(q):.2f} ms per step | replies {sorted({d['reply'] for d in q})} |")
print("\nneighbour-drafts.jsonl: different first drafts of the fixed prompt beside four neighbours"); G = collections.defaultdict(set)
for d in read("neighbour-drafts.jsonl"): G[(d["backend"], d["kernels"], d["drafter"], d["prompt"])].add(tuple(d["first_draft"]))
for k, v in G.items():
    v = sorted(v); first = next((i + 1 for i, x in enumerate(zip(*v)) if len(set(x)) > 1), None); print("|", " | ".join(map(str, k)), "|", len(v), f"(first difference at draft {first})" if first else "", "|")
print("\nneighbour-scores.jsonl: score of token 24 at the first position"); G = collections.defaultdict(list)
for d in read("neighbour-scores.jsonl"): G[(d["backend"], d["kernels"], d["drafter"], "flash attention " + d["flash_attention"], "same neighbour" if d["same_neighbour_control"] else "varying neighbour")].append(d["scores_first_position"].get("24"))
for k, v in G.items(): print("|", " | ".join(k), "|", v, "|")
