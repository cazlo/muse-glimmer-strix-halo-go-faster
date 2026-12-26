#!/usr/bin/env python3
"""Computes the tables of README.md from the files beside it. Standard library only."""
import csv, os
D = os.path.dirname(os.path.abspath(__file__))
def rows(n): return list(csv.DictReader(open(os.path.join(D, n))))
def head(t, *c): print(f"\n{t}\n| " + " | ".join(c) + " |\n|" + " --- |" * len(c))
def line(*c): print("| " + " | ".join(str(x) for x in c) + " |")

T = {r["kind"]: r for r in rows("step-32-trace.csv")}
head("4 x 8 rows (32-row step) at 40,964 tokens per slot, traced medians (ms)", "Kind", "Unset", "Groups", "Groups + O", "Groups - Unset", "Groups+O - Unset")
# A part whose products move to another kernel has two rows in the trace: add them.
for name, *kinds in (
    ("whole step", "whole step"),
    ("K and V", "products: K and V (stock kernel)"),
    ("target O", "products: O (stock kernel)", "products: O"),
    ("drafter: BF16", "drafter: BF16 products (BLAS)", "drafter: BF16 products"),
    ("drafter: Q4_K, 1,024 rows", "drafter: Q4_K products, stock kernel (1024 weight rows)"),
):
    u, g, o = (sum(float(T[k][c] or 0) for k in kinds) for c in ("unset_ms", "groups_ms", "groups_o_ms"))
    line(name, f"{u:.2f}", f"{g:.2f}", f"{o:.2f}", f"{g - u:+.2f}", f"{o - u:+.2f}")
r = T["drafter: Q4_K products, stock kernel (6656 weight rows)"]
line("drafter: Q4_K, 6,656 rows", r["unset_ms"], r["groups_ms"], "in the wide kernel", f"{float(r['groups_ms']) - float(r['unset_ms']):+.2f}", "")

head("Short replay (15,7,7,7 drafts, 32 rows, one run per setting)", "Workload", "Setting", "Total, s", "Think+code, s", "4 writers, ms", "3 writers, ms", "2 writers, ms", "1 writer, ms", "Accepted")
for r in rows("replay.csv"):
    line(r["workload"], r["setting"], r["total_s"], r["thinking_plus_code_s"], r["w4_ms"], r["w3_ms"], r["w2_ms"], r["w1_ms"], r["accepted_drafts"])

head("Whole-model logits (5 texts, 10,080 positions; limits: flips 90, mean KL 0.000508, p99 0.00641)", "Build", "Setting", "Rows", "Flips", "Mean KL", "p99 KL", "Note")
for r in rows("logits.csv"):
    line(r["build"], r["setting"], r["rows"], r["flips"], r["mean_kl"], r["p99_kl"], r["note"])

head("Unit tests (final build, test-glimmer-step-groups)", "Setting", "Cases", "View cases refused", "Bit-exact grouped", "Products counted", "Failed")
for r in rows("unit-checks.csv"):
    line(r["setting"], r["cases"], r["view_cases"], r["bit_exact_grouped"], r["products_in_groups"], r["failed"])
