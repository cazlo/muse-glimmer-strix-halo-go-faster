#!/usr/bin/env python3
"""Paired gains per kind of text over the passes of text.py. usage: gain_table.py runs.jsonl
Speed of a group in one pass is all its tokens over all its time. A gain compares the same pass; shown are the median and the range over passes."""
import json, statistics as st, sys
R = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
K = {"code": ("code-py", "code-js", "code-edit"), "JSON": ("agent-json",), "reasoning": ("reason-math", "reason-debug"), "prose": ("prose-explain", "prose-letter", "prose-story")}
K["all nine"] = sum(K.values(), ()); P = sorted({r["repeat"] for r in R})
def agg(s, n, p, names):
    q = [r for r in R if (r["setting"], r["n_max"], r["repeat"]) == (s, n, p) and r["test"] in names]
    if len(q) != len(names): return None
    t = sum(r["tokens"] / r["tok_s"] for r in q); tok = sum(r["tokens"] for r in q); steps = sum(r["steps"] for r in q); return tok / t, tok / steps, 1000 * t / steps, tok
S = sorted({(r["setting"] != "stock", r["n_max"], r["setting"]) for r in R})
print("| Text | Setting | tok/s, median (range over passes) | Tokens per step | ms per step | Gain on stock 6 | Gain on stock 7 | Tokens per pass |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
for kind, names in K.items():
    for _, n, s in S:
        v = {p: agg(s, n, p, names) for p in P}
        if None in v.values(): continue
        m = lambda i: st.median(x[i] for x in v.values()); c = []
        for b in (6, 7):
            g = [100 * (v[p][0] / agg("stock", b, p, names)[0] - 1) for p in P]; c.append("-" if (s, n) == ("stock", b) else f"{st.median(g):+.0f}% ({min(g):+.0f} to {max(g):+.0f})")
        print(f"| {kind} | {s}, {n} drafts | {m(0):.1f} ({min(x[0] for x in v.values()):.1f} to {max(x[0] for x in v.values()):.1f}) | {m(1):.2f} | {m(2):.1f} | {c[0]} | {c[1]} | {m(3):.0f} |")
print(f"\nPasses: {len(P)}. Unfinished answers: {sum(r['finish'] != 'stop' for r in R)} of {len(R)}. Dates in the prompts: {', '.join(sorted({r['date'] for r in R}))}.")
print("Distinct replies per prompt and setting over the passes: " + ", ".join(f"{k}: {v}" for k, v in sorted({n: sum(1 for t in K['all nine'] for s in S if len({r['reply'] for r in R if r['test'] == t and (r['setting'], r['n_max']) == (s[2], s[1])}) == n) for n in range(1, len(P) + 1)}.items())) + " (number of texts: cases)")
