#!/usr/bin/env python3
"""Computes the tables of README.md from the files beside it. Standard library only."""
import csv, os, statistics as st
D = os.path.dirname(os.path.abspath(__file__))
def rows(n): return list(csv.DictReader(open(os.path.join(D, n))))
def head(t, *c): print(f"\n{t}\n| " + " | ".join(c) + " |\n|" + " --- |" * len(c))
def line(*c): print("| " + " | ".join(str(x) for x in c) + " |")

S = rows("mmproj-summary.csv")
base_tok = float(S[0]["tokenize_sum_s"])
base_host = float(S[0]["host_sum_s"])
head("145 chat requests with --mmproj (CPU-only, single run)", "Case", "Tokenize sum, s", "Med 30K / 40K / 50K, ms", "Host sum, s", "Saved vs stock, s", "Host med 30K / 40K / 50K, ms", "Hits / misses / RAM")
for r in S:
    t = float(r["tokenize_sum_s"]); h = float(r["host_sum_s"])
    ram = f"{int(r['cache_hits']):,} / {int(r['cache_misses']):,} / {int(r['cache_bytes']) / (1024 * 1024):.2f} MiB" if int(r["cache_bytes"]) else ""
    line(r["case"], f"{t:.2f}", f"{r['tokenize_med_30k_ms']} / {r['tokenize_med_40k_ms']} / {r['tokenize_med_50k_ms']}",
         f"{h:.2f}", "" if r["case"] == "stock" else f"{h - base_host:+.2f}",
         f"{r['host_med_30k_ms']} / {r['host_med_40k_ms']} / {r['host_med_50k_ms']}", ram)

B = rows("stage-breakdown-no-mmproj.csv")
stages = ["json_parse_ms", "msgs_parse_ms", "tools_parse_ms", "tmpl_apply_ms", "session_rest_ms", "oai_rest_ms", "tokenize_ms", "schema_ms", "msg_spans_ms", "lcp_ms", "sampler_init_ms", "total_ms"]
tot_ms = sum(float(r["total_ms"]) for r in B)
head(f"Pre-step host breakdown without --mmproj ({len(B)} requests, stock)", "Stage", "Sum, s", "Share", "Median 30K / 40K / 50K, ms")
b30 = [r for r in B if 25000 <= int(r["got_tok"]) < 35000]
b40 = [r for r in B if 35000 <= int(r["got_tok"]) < 45000]
b50 = [r for r in B if 45000 <= int(r["got_tok"])]
for k in stages:
    s = sum(float(r[k]) for r in B)
    line(k, f"{s / 1e3:.2f}", f"{100 * s / tot_ms:.1f}%",
         f"{st.median(float(r[k]) for r in b30):.2f} / {st.median(float(r[k]) for r in b40):.2f} / {st.median(float(r[k]) for r in b50):.2f}")

head("Checks", "Suite", "mmproj", "Checks", "Failures", "Enabled 145", "Verify 145")
for r in rows("checks.csv"):
    line(r["suite"], r["mmproj"], r["checks"], r["failures"], r["enabled_matched"], r["verify_matched"])
