#!/usr/bin/env python3
"""Computes the tables of README.md from the files beside it. Standard library only."""
import collections, csv, os, statistics as st
D = os.path.dirname(os.path.abspath(__file__))
def rows(n): return list(csv.DictReader(open(os.path.join(D, n))))
def group(v, *k):
    g = collections.defaultdict(list)
    for r in v: g[tuple(r[x] for x in k)].append(r)
    return g
def head(t, *c): print(f"\n{t}\n| " + " | ".join(c) + " |\n|" + " --- |" * len(c))
def line(*c): print("| " + " | ".join(str(x) for x in c) + " |")

G = group(rows("gpu-steps-abba.csv"), "slots", "round", "fast_topk")
head("GPU step times at 40,964 tokens/slot (ABBA: off1, on1, on2, off2)", "Slots", "Round", "OFF mean / med, ms", "ON mean / med, ms", "Delta mean / med, ms", "Server ms/step OFF -> ON")
for sl in ("1", "4"):
    for rnd in ("code/card", "think/card", "code/greedy"):
        off = G[sl, rnd, "0"]; on = G[sl, rnd, "1"]
        wm = lambda v: sum(float(r["full_step_mean_ms"]) * int(r["steps"]) for r in v) / sum(int(r["steps"]) for r in v)
        md = lambda v: st.mean(float(r["full_step_med_ms"]) for r in v)
        sv = lambda v: st.mean(float(r["server_ms_per_step"]) for r in v)
        line(sl, rnd, f"{wm(off):.2f} / {md(off):.2f}", f"{wm(on):.2f} / {md(on):.2f}",
             f"{wm(on) - wm(off):+.2f} / {md(on) - md(off):+.2f}", f"{sv(off):.2f} -> {sv(on):.2f} ({sv(on) - sv(off):+.2f})")
    all_off = [r for r in rows("gpu-steps-abba.csv") if r["slots"] == sl and r["fast_topk"] == "0"]
    all_on = [r for r in rows("gpu-steps-abba.csv") if r["slots"] == sl and r["fast_topk"] == "1"]
    wm = lambda v: sum(float(r["full_step_mean_ms"]) * int(r["steps"]) for r in v) / sum(int(r["steps"]) for r in v)
    n_off = sum(int(r["steps"]) for r in all_off); n_on = sum(int(r["steps"]) for r in all_on)
    line(f"{sl} pooled", f"({n_off} vs {n_on} steps)", f"{wm(all_off):.2f}", f"{wm(all_on):.2f}", f"{wm(all_on) - wm(all_off):+.2f}", "")

head("Direct GPU verification under verify mode (separate test-only patch)", "Session", "Slots", "Checked", "Fast", "Fallback", "Tie internal", "Diff top-k", "Diff final")
V = rows("gpu-verify.csv")
for r in V:
    line(r["session"], r["slots"], r["checked"], f"{r['fast']} ({100 * int(r['fast']) / int(r['checked']):.2f}%)", r["fallback"], r["tie_internal"], r["diff_topk"], r["diff_final"])
tot_c = sum(int(r["checked"]) for r in V); tot_f = sum(int(r["fast"]) for r in V); tot_fb = sum(int(r["fallback"]) for r in V)
line("Total", "", tot_c, f"{tot_f} ({100 * tot_f / tot_c:.2f}%)", tot_fb, tot_fb, 0, 0)

head("CPU benchmark on 2,032 saved raw-text logits (vocab 202,048)", "Case", "Rows", "Old ms/tok (set + chain)", "New ms/tok (sel + chain)", "Speedup")
for r in rows("cpu-bench.csv"):
    line(r["case"], r["rows"], f"{r['old_ms_tok']} ({r['old_set_ms']} + {r['old_chain_ms']})", f"{r['new_ms_tok']} ({r['new_sel_ms']} + {r['new_chain_ms']})", f"{r['speedup']}x")

head("CPU exactness on 2,032 saved logits", "Case", "Tokens", "Fast", "Fallback", "Token mismatches", "Order mismatches")
for r in rows("cpu-checks.csv"):
    line(r["case"], r["tokens"], r["fast"], r["fallback"], r["tok_mismatch"], r["order_mismatch"])

head("Unit tests", "Test", "Cases", "Passed", "Failed", "Tokens after EOG", "Max score")
for r in rows("unit-tests.csv"):
    line(r["test"], r["cases"], r["passed"], r["failed"], r["tokens_after_eog"], r["max_score"])
