#!/usr/bin/env python3
"""Paired gains between settings from text.py output: per prompt, median over prompts, bootstrap 95% interval over prompts
(percentile method, 20,000 draws, fixed seed), and all tokens divided by all time.
usage: pair_ci.py runs.jsonl... -- CANDIDATE:DRAFTS/BASE:DRAFTS ...   e.g. hip:15/stock:6"""
import json, random, statistics as st, sys
i = sys.argv.index("--"); R = [json.loads(l) for f in sys.argv[1:i] for l in open(f) if l.startswith("{")]
T = list(dict.fromkeys(r["test"] for r in R)); S = sorted({(r["setting"], r["n_max"]) for r in R})
G = {(r["setting"], r["n_max"], r["test"]): [x for x in R if (x["setting"], x["n_max"], x["test"]) == (r["setting"], r["n_max"], r["test"])] for r in R}
sp = lambda s, t: st.median(r["tok_s"] for r in G[(*s, t)])
print("| Prompt | " + " | ".join(f"{s}, {n}" for s, n in S) + " |\n| --- |" + " ---: |" * len(S))
for t in T: print(f"| {t} | " + " | ".join(f"{sp(s, t):.1f} ({G[(*s, t)][0]['tokens'] / G[(*s, t)][0]['steps']:.2f})" for s in S) + " |")
def row(name, f): print(f"| {name} | " + " | ".join(f([r for r in R if (r["setting"], r["n_max"]) == s]) for s in S) + " |")
row("median over prompts", lambda v: f"{st.median(st.median(r['tok_s'] for r in v if r['test'] == t) for t in T):.1f}")
row("all tokens / all time", lambda v: f"{sum(r['tokens'] for r in v) / sum(r['tokens'] / r['tok_s'] for r in v):.1f}")
row("tokens per step", lambda v: f"{sum(r['tokens'] for r in v) / sum(r['steps'] for r in v):.2f}")
row("ms per step", lambda v: f"{sum(r['ms_per_step'] * r['steps'] for r in v) / sum(r['steps'] for r in v):.1f}")
row("unfinished answers", lambda v: str(sum(r["finish"] != "stop" for r in v)))
print("\n| Comparison | Prompts | Gain in tok/s, median | 95% interval | Smallest to largest | Prompts slower |\n| --- | ---: | ---: | ---: | ---: | ---: |")
for a in sys.argv[i + 1:]:
    c, b = [(x.split(":")[0], int(x.split(":")[1])) for x in a.split("/")]; g = [100 * (sp(c, t) / sp(b, t) - 1) for t in T]
    rnd = random.Random(1); m = sorted(st.median(rnd.choices(g, k=len(g))) for _ in range(20000))
    print(f"| {c[0]} at {c[1]} against {b[0]} at {b[1]} | {len(g)} | {st.median(g):+.1f}% | {m[500]:+.1f} to {m[19499]:+.1f}% | {min(g):+.1f} to {max(g):+.1f}% | {sum(x < 0 for x in g)} |")
