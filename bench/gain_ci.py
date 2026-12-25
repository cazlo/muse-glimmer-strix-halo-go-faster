#!/usr/bin/env python3
"""Gain per kind of text: median over prompts with a bootstrap 95% interval over prompts.
Compared with stock at 6 and at 7 drafts, and with the faster of the two for each prompt, which is stricter.
usage: gain_ci.py NAME=runs.jsonl NAME=runs.jsonl ...   Prompt sets are shown one by one and together.
A prompt's speed is its median over passes. The interval resamples prompts within the kind of text (percentile method, 20,000 draws, fixed seed)."""
import json, random, statistics as st, sys
def kind(t):
    t = t.removeprefix("new-")
    return "JSON" if "json" in t else "code" if t.startswith("code") else "reasoning" if t.startswith("reason") else "prose"
SETS = {}
for a in sys.argv[1:]:
    name, f = a.split("=", 1); SETS[name] = [json.loads(l) for l in open(f) if l.startswith("{")]
if len(SETS) > 1: SETS["together"] = sum(SETS.values(), [])
def med(R, s, n, t, f): return st.median(f(r) for r in R if (r["setting"] != "stock", r["n_max"], r["test"]) == (s, n, t))
def ci(v):
    if len(v) < 3: return "too few"
    rnd = random.Random(1); b = sorted(st.median(rnd.choices(v, k=len(v))) for _ in range(20000)); return f"{b[500]:+.0f} to {b[19499]:+.0f}"
for name, R in SETS.items():
    print(f"\n### Prompts: {name}\n\n| Text | Patched, drafts | Prompts | Tokens per step | ms per step | Gain on stock 6, median | 95% interval | Gain on stock 7, median | 95% interval | Gain on the better of both, median | 95% interval | Prompts slower than the better |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for k in ("code", "JSON", "reasoning", "prose", "all"):
        for n in sorted({r["n_max"] for r in R if r["setting"] != "stock"}):
            T = sorted({r["test"] for r in R if r["setting"] != "stock" and r["n_max"] == n and (k == "all" or kind(r["test"]) == k)})
            if not T or (k == "all" and len(T) < len({r["test"] for r in R})): continue
            sp = {t: med(R, True, n, t, lambda r: r["tok_s"]) for t in T}; g = {b: [100 * (sp[t] / med(R, False, b, t, lambda r: r["tok_s"]) - 1) for t in T] for b in (6, 7)}
            w = [min(x, y) for x, y in zip(g[6], g[7])]  # against the faster of the two for each prompt
            tk = [r for r in R if r["setting"] != "stock" and r["n_max"] == n and r["test"] in T]; steps = sum(r["steps"] for r in tk)
            print(f"| {k} | {n} | {len(T)} | {sum(r['tokens'] for r in tk) / steps:.2f} | {1000 * sum(r['tokens'] / r['tok_s'] for r in tk) / steps:.1f} | {st.median(g[6]):+.0f}% | {ci(g[6])} | {st.median(g[7]):+.0f}% | {ci(g[7])} | {st.median(w):+.0f}% | {ci(w)} | {sum(x < 0 for x in w)} |")
    c = {}
    for r in R: c.setdefault((r["test"], r["setting"], r["n_max"]), []).append(r)
    two = [v for v in c.values() if len(v) > 1]
    if two: print(f"\n{sum(len({r['reply'] for r in v}) == 1 for v in two)} of {len(two)} cases gave the same reply in every pass; their speed differs by {st.median(100 * (max(r['tok_s'] for r in v) / min(r['tok_s'] for r in v) - 1) for v in two):.1f}% in the median, {max(100 * (max(r['tok_s'] for r in v) / min(r['tok_s'] for r in v) - 1) for v in two):.1f}% at most.")
    print(f"\nUnfinished answers: {sum(r['finish'] != 'stop' for r in R)} of {len(R)}. Prompt dates: {', '.join(sorted({r['date'] for r in R}))}.")
