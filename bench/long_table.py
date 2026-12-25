#!/usr/bin/env python3
"""Table from long.py output, medians over runs. usage: long_table.py runs.jsonl"""
import json, statistics as st, sys
R = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
print("| Prompt tokens | Text | Drafts | Build | Runs | ms per step (min to max) | Drafted per step | Tokens per step | tok/s | Reading, tok/s | Answer tokens | Reply |\n| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
for k in sorted({(int(r["length"][:-1]), r["test"], r["n_max"], r["setting"] != "stock", r["setting"]) for r in R}):
    v = [r for r in R if (int(r["length"][:-1]), r["test"], r["n_max"], r["setting"]) == (k[0], k[1], k[2], k[4])]; f = lambda g: st.median(g(r) for r in v); m = [r["ms_per_step"] for r in v]
    print(f"| {v[0]['prompt_tokens']:,} | {k[1]} | {k[2]} | {k[4]} | {len(v)} | {st.median(m):.1f} ({min(m):.1f} to {max(m):.1f}) | {f(lambda r: r['drafted'] / r['steps']):.1f} | {f(lambda r: r['tokens'] / r['steps']):.2f} | {f(lambda r: r['tok_s']):.1f} | {f(lambda r: r['prompt_tok_s']):.0f} | {', '.join(sorted({str(r['tokens']) for r in v}))}{'' if all(r['finish'] == 'stop' for r in v) else ', cut off'} | {', '.join(sorted({r['reply'][:6] for r in v}))} |")
