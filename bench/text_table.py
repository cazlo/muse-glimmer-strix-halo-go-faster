#!/usr/bin/env python3
"""tok/s per prompt and setting from text.py output, median over repeats. usage: text_table.py runs.jsonl..."""
import json, statistics as st, sys
R = [json.loads(l) for f in sys.argv[1:] for l in open(f) if l.startswith("{")]; S = sorted({(r["setting"] != "stock", r["n_max"], r["setting"]) for r in R}); N = lambda s: s[2] + f", {s[1]} drafts"
O = ("code", "agent-json", "json", "reason", "prose"); K = lambda t: (t.startswith("new-"), next(i for i, k in enumerate(O) if t.removeprefix("new-").startswith(k)), t); T = sorted({r["test"] for r in R}, key=K)
print("| Prompt | " + " | ".join(N(s) for s in S) + " |\n| --- |" + " ---: |" * len(S))
g = {s: [r for r in R if (r["setting"], r["n_max"]) == (s[2], s[1])] for s in S}
for t in T:
    v = {s: [r for r in g[s] if r["test"] == t] for s in S}; b = max((st.median(r["tok_s"] for r in v[s]) for s in S if v[s]), default=0)
    print(f"| {t} | " + " | ".join((lambda x: f"{'**' if x == b else ''}{x:.1f}{'**' if x == b else ''} ({st.median(r['tokens'] / r['steps'] for r in v[s]):.2f} per step)")(st.median(r["tok_s"] for r in v[s])) if v[s] else "-" for s in S) + " |")
for name, f in (("ms per step, median over prompts", lambda q: f"{st.median(r['ms_per_step'] for r in q):.1f}"), ("all tokens / all time", lambda q: f"{sum(r['tokens'] for r in q) / sum(r['tokens'] / r['tok_s'] for r in q):.1f} tok/s"), ("harmonic mean over prompts", lambda q: f"{st.harmonic_mean([st.median(r['tok_s'] for r in q if r['test'] == t) for t in T if any(r['test'] == t for r in q)]):.1f} tok/s"), ("unfinished answers", lambda q: str(sum(r["finish"] != "stop" for r in q)))): print(f"| {name} | " + " | ".join(f(g[s]) for s in S) + " |")
