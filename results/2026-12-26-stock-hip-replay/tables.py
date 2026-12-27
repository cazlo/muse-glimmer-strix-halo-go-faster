#!/usr/bin/env python3
"""Computes the tables of README.md from the files beside it. Standard library only."""
import collections, csv, os
D = os.path.dirname(os.path.abspath(__file__))
def rows(n): return list(csv.DictReader(open(os.path.join(D, n))))
def head(t, *c): print(f"\n{t}\n| " + " | ".join(c) + " |\n|" + " --- |" * len(c))
def line(*c): print("| " + " | ".join(str(x) for x in c) + " |")
def mean_dict(vs, keys): return {k: sum(float(r[k]) for r in vs) / len(vs) for k in keys}

R = collections.defaultdict(list)
for r in rows("runs.csv"): R[r["workload"], r["setting"]].append(r)

W = collections.defaultdict(list)
for r in rows("by-writers.csv"): W[r["workload"], r["setting"], int(r["writers"])].append(r)

num_keys = ["total_s", "tokens_written", "reading_big_s", "reading_big_prompt_tokens", "reading_small_s", "reading_small_prompt_tokens", "thinking_s", "thinking_tokens", "thinking_slot_steps", "code_s", "code_tokens", "code_slot_steps", "longest_wait_s", "longest_first_token_s"]

for wl, title, order, base1, base2 in [
    ("four_agents", "Four agents (full replay, 54,195 written, 149,387–149,419 prompt tokens)", ["stock_hip_3", "stock_hip_6", "rc2", "combined", "combined_15_7_7_7", "build_3", "build_4"], "stock_hip_3", "stock_hip_6"),
    ("one_agent", "One agent (full replay, 55,831 written, 149,705–149,738 prompt tokens)", ["stock_hip_6", "stock_hip_15", "rc2", "combined", "build_3", "build_4"], "stock_hip_6", "stock_hip_15"),
]:
    agg = {s: mean_dict(R[wl, s], num_keys) for s in order}
    b1 = agg[base1]["total_s"]; b2 = agg[base2]["total_s"]
    head(title, "Setting", "Runs", "Total, s", f"vs {base1}", f"vs {base2}", "Written tok/s", "Reading >64, tok/s", "All reading, tok/s", "Thinking, s (tok/s, tok/st)", "Code, s (tok/s, tok/st)", "Wait / TTFT, s")
    for s in order:
        m = agg[s]
        n = len(R[wl, s])
        d1 = "" if s == base1 else f"{100 * (m['total_s'] / b1 - 1):+.1f}% ({b1 / m['total_s']:.2f}x)"
        d2 = "" if s == base2 else f"{100 * (m['total_s'] / b2 - 1):+.1f}% ({b2 / m['total_s']:.2f}x)"
        rd_big = m["reading_big_prompt_tokens"] / m["reading_big_s"]
        rd_all = (m["reading_big_prompt_tokens"] + m["reading_small_prompt_tokens"]) / (m["reading_big_s"] + m["reading_small_s"])
        th = f"{m['thinking_s']:.1f} ({m['thinking_tokens'] / m['thinking_s']:.1f}, {m['thinking_tokens'] / m['thinking_slot_steps']:.2f})"
        cd = f"{m['code_s']:.1f} ({m['code_tokens'] / m['code_s']:.1f}, {m['code_tokens'] / m['code_slot_steps']:.2f})"
        line(s, n, f"{m['total_s']:.1f}", d1, d2, f"{m['tokens_written'] / m['total_s']:.2f}", f"{rd_big:.1f}", f"{rd_all:.1f}", th, cd, f"{m['longest_wait_s']:.2f} / {m['longest_first_token_s']:.1f}")

head("Four agents, pure writing steps by writers: tok/s (ms/step)", "Writers", "stock_hip_3", "stock_hip_6", "rc2", "combined", "combined_15_7_7_7", "build_3", "build_4")
wkeys = ["all_steps", "all_s", "all_tokens", "think_slot_steps", "think_s", "think_tokens", "code_slot_steps", "code_s", "code_tokens"]
for nw in (4, 3, 2, 1):
    for phase, label in (("all", f"{nw} writers, all"), ("think", f"{nw} writers, thinking"), ("code", f"{nw} writers, code")):
        cells = []
        for s in ("stock_hip_3", "stock_hip_6", "rc2", "combined", "combined_15_7_7_7", "build_3", "build_4"):
            m = mean_dict(W["four_agents", s, nw], wkeys)
            if phase == "all":
                tps = m["all_tokens"] / m["all_s"]; ms = 1e3 * m["all_s"] / m["all_steps"]
            elif phase == "think":
                tps = m["think_tokens"] / m["think_s"]; ms = 1e3 * nw * m["think_s"] / m["think_slot_steps"]
            else:
                tps = m["code_tokens"] / m["code_s"]; ms = 1e3 * nw * m["code_s"] / m["code_slot_steps"]
            cells.append(f"{tps:.1f} ({ms:.1f})")
        line(label, *cells)

head("Stock HIP host telemetry (5 s samples)", "Workload", "Setting", "Samples", "Load med / max", "Samples load >= 4", "Temp med / max C", "Power med W", "Clock med MHz")
for r in rows("telemetry.csv"):
    line(r["workload"], r["setting"], r["samples_5s"], f"{r['load_median']} / {r['load_max']}", r["samples_load_ge_4"], f"{r['temp_median_c']} / {r['temp_max_c']}", r["power_median_w"], r["clock_median_mhz"])
