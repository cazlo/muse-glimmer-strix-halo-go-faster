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

head("Short replay (build before final exp form, one run per on setting)", "Workload", "Setting", "Runs", "Total, s", "Main writers, ms/step", "Full reading, tok/s")
R = rows("replay.csv")
for r in R:
    line(r["workload"], r["setting"], r["runs"], f"{float(r['total_s']):.2f}", f"{float(r['main_writers_ms_per_step']):.2f}", f"{float(r['reading_full_tok_s']):.1f}")

W = group(rows("whole-steps-40k.csv"), "shape", "setting")
head("Whole target steps at 40,000 tokens per slot (two runs each, off/on/on/off)", "Shape", "Off, ms", "On, ms", "Saved, ms", "Max KL vs off", "Flips")
for sh in ("0:16", "01:8", "013:4", "0123:4", "0123:8", "0:512"):
    off = st.mean(float(r["median_ms"]) for r in W[sh, "off"])
    on = st.mean(float(r["median_ms"]) for r in W[sh, "on"])
    kl = max(float(r["ref_kl"]) for r in W[sh, "on"])
    fl = sum(int(r["ref_flips"]) for r in W[sh, "on"])
    line(sh, f"{off:.1f}", f"{on:.1f}", f"{off - on:.1f}", f"{kl:.2e}" if kl else "", fl)

E = group(rows("exp-forms-steps.csv"), "form", "shape")
head("Three exponential forms at 40,000 tokens (two runs of 30 steps each)", "Form", "1 x 16, ms", "4 x 8, ms")
for fm in ("fused_fma_exp2", "stock_expf", "sub_scale_exp2"):
    line(fm, f"{st.mean(float(r['median_ms']) for r in E[fm, '0:16']):.2f}",
         f"{st.mean(float(r['median_ms']) for r in E[fm, '0123:8']):.2f}")

A = group(rows("attention-alone.csv"), "kind", "streams", "rows_per_slot", "kv", "setting")
head("Attention alone, 13 global layers at 40,960 tokens (two runs each)", "Slots x rows", "Off, ms", "On, ms", "Speedup")
for strm, rw in ((1, 4), (1, 8), (1, 16), (1, 32), (4, 4), (4, 8), (4, 16), (4, 32)):
    off = st.mean(float(r["median_ms"]) for r in A["global_40k", str(strm), str(rw), "40960", "off"])
    on = st.mean(float(r["median_ms"]) for r in A["global_40k", str(strm), str(rw), "40960", "on"])
    line(f"{strm} x {rw}", f"{off:.1f}", f"{on:.1f}", f"{off / on:.2f}x")

head("Attention alone, 512-row reading batch, 13 global layers (two runs each)", "Depth, tokens", "Off, ms", "On, ms", "Saved, ms")
for kv in (2048, 20480, 40960, 60416):
    off = st.mean(float(r["median_ms"]) for r in A["reading_512", "1", "512", str(kv), "off"])
    on = st.mean(float(r["median_ms"]) for r in A["reading_512", "1", "512", str(kv), "on"])
    line(f"{kv:,}", f"{off:.1f}", f"{on:.1f}", f"{off - on:.1f}")

head("Whole-model logits (5 texts, 10,080 positions; limits: flips 90, mean KL 5.08e-4, p99 0.00641)", "Build", "Rows", "Flips", "Mean KL", "% of mean limit", "p99 KL", "% of p99 limit")
for r in rows("logits-pooled.csv"):
    m = float(r["mean_kl"]); p = float(r["p99_kl"])
    line(r["build"], r["rows"], r["flips"], f"{m:.2e}", f"{100 * m / 0.000508:.1f}%", f"{p:.5f}", f"{100 * p / 0.00641:.1f}%")

F = rows("fp64-checks.csv")
print(f"\nFP64 checks on final build: {len(F)} rows, non-ok repeat={sum(r['repeat_bit_exact'] != 'ok' for r in F)}, mask={sum(r['mask_bit_exact'] != 'ok' for r in F)}, stream={sum(r['stream_bit_exact'] not in ('ok', '-') for r in F)}")
