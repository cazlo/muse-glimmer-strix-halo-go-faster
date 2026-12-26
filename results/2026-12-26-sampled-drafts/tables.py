#!/usr/bin/env python3
"""Computes the tables of README.md from the files beside it. Standard library only."""
import csv, os, statistics as st

D = os.path.dirname(os.path.abspath(__file__))
def rows(n): return list(csv.DictReader(open(os.path.join(D, n))))
def head(t, *c): print(f"\n{t}\n| " + " | ".join(c) + " |\n|" + " --- |" * len(c))
def line(*c): print("| " + " | ".join(str(x) for x in c) + " |")

R = rows("runs.csv")
head("Six real-agent runs on Strix Halo, Radeon 8060S (execution order)",
     "Run", "Agents", "Setting", "Minutes", "Passed", "Failed edits",
     "Think tok", "Code tok", "Think tok/st", "Pure think tok/s", "Pure code tok/s", "Step ms")
for r in R:
    line(r["run"], r["agents"], r["setting"], r["minutes"],
         f"{r['tasks_passed']}/4 ({r['hidden_tests_passed']}/40)",
         f"{r['failed_edits']}/{r['total_edits']}",
         r["think_tokens"], r["code_tokens"], r["think_tok_per_step"],
         r["pure_think_tok_s"], r["pure_code_tok_s"], r["pure_step_ms"])

head("Mean pure-decode tok/s by concurrency (k=4 for 4 agents, k=1 for 1 agent)",
     "Agents", "Part", "Plain tok/s", "Sampled tok/s", "Delta %")
for ag in ("4", "1"):
    for part, col in (("thinking", "pure_think_tok_s"), ("code", "pure_code_tok_s")):
        pl = st.mean(float(r[col]) for r in R if r["agents"] == ag and r["setting"] == "plain")
        sp = st.mean(float(r[col]) for r in R if r["agents"] == ag and r["setting"] == "sampled")
        line(ag, part, f"{pl:.1f}", f"{sp:.1f}", f"{100.0 * (sp - pl) / pl:+.1f}%")

E = rows("expected.csv")
head("Expected tokens/step gain at identical logged starts (15 drafts, T=1.0, top_p=0.95, top_k=64)",
     "Dataset", "Steps", "Plain -> Table", "Gain (95% CI)", "Note")
for e in E:
    tp = f"{e['plain_tok_per_step']} -> {e['table_tok_per_step']}" if e["plain_tok_per_step"] else ""
    line(e["dataset"], e["steps"], tp, f"+{e['gain_pct']}% ({e['ci95_low_pct']} to {e['ci95_high_pct']})", e["note"])

U = rows("unit-tests.csv")
head("CPU tests on the exact published series (llama.cpp b13489 + 0008, 0009, 0012..0015)",
     "Test", "Cases", "Passed", "Failed", "Max score", "Post-EOG")
for u in U:
    line(u["test"], u["cases"], u["passed"], u["failed"], u["max_score"], u["tokens_after_eog"])
