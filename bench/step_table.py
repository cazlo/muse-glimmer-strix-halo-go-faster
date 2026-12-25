#!/usr/bin/env python3
"""Settings side by side from parity.py output. usage: step_table.py runs.jsonl [BASE] ; BASE is "stock" unless given"""
import json, statistics as st, sys
R = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]; B = sys.argv[2] if len(sys.argv) > 2 else "stock"; names = [B] + sorted({r["setting"] for r in R} - {B})
print("| Drafts | Setting | Runs | ms per step, median (min to max) | Against " + names[0] + " | Tokens per step | tok/s | Finished | Reply |\n| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |")
for n in sorted({r["n_max"] for r in R}):
    base = None; have = any(r["setting"] == B and r["n_max"] == n for r in R)
    for b in names:
        v = [r for r in R if r["setting"] == b and r["n_max"] == n]
        if not v: continue
        m = [r["ms_per_step"] for r in v]; base = base or st.median(m)
        print(f"| {n} | {b} | {len(v)} | {st.median(m):.1f} ({min(m):.1f} to {max(m):.1f}) | {f'{st.median(m) / base:.2f}' if have else '-'} | {st.median(r['tokens'] / r['steps'] for r in v):.2f} | {st.median(r['tok_s'] for r in v):.1f} | {'yes' if all(r['finish'] == 'stop' for r in v) else 'no'} | {', '.join(sorted({r['reply'][:6] for r in v}))} |")
