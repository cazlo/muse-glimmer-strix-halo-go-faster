#!/usr/bin/env python3
"""Computes the tables of README.md from the CSV files beside it. Standard library only."""
import csv
import os

D = os.path.dirname(os.path.abspath(__file__))


def rows(name):
    with open(os.path.join(D, name), newline="") as f:
        return list(csv.DictReader(f))


def head(title, *cols):
    print(f"\n{title}\n| " + " | ".join(cols) + " |\n|" + " --- |" * len(cols))


def line(*cols):
    print("| " + " | ".join(str(c).replace("|", "\\|") for c in cols) + " |")


C = rows("controlled-starts.csv")
head(
    "Controlled 12-start benchmarks (card sampling T=1.0, top_p=0.95, top_k=64)",
    "Suite",
    "Machine",
    "Cand",
    "Runs",
    "Steps",
    "tok/step (95% CI)",
    "ms/step",
    "tok/s",
    "vs Plain tok/step",
)
for r in C:
    steps = f"{r['slot_steps']}" if r["slot_steps"] == r["server_steps"] else f"{r['slot_steps']} ({r['server_steps']} srv)"
    ts = f"{r['tok_per_step']} [{r['tok_per_step_ci_lo']}, {r['tok_per_step_ci_hi']}]"
    ms = f"{r['ms_per_step']}" if not r["ms_per_step_4w"] else f"{r['ms_per_step']} ({r['ms_per_step_4w']} 4w)"
    tps = r["tok_s"] if not r["agg_4w_tok_s"] else f"{r['tok_s']} ({r['agg_4w_tok_s']} 4w)"
    delta = "" if not r["vs_plain_tok_per_step_pct"] else f"{r['vs_plain_tok_per_step_pct']}% [{r['vs_plain_tok_per_step_ci_lo']}, {r['vs_plain_tok_per_step_ci_hi']}]"
    line(r["suite"], r["machine"], f"{r['candidate']} ({r['label']})", r["runs"], steps, ts, ms, tps, delta)

R = rows("replays.csv")
head(
    "Short fixed-tree replays (Gorgon Halo, Radeon 8065S, 2 alternating runs each)",
    "Series",
    "Agents",
    "Setting",
    "Runs (s)",
    "Mean, s",
    "vs Chain",
    "Think s (tok/st)",
    "Code s (tok/st)",
    "Max-w ms/step",
)
def total(r):
    return (float(r["run1_s"]) + float(r["run2_s"])) / 2


by_key = {(r["series"], r["agents"], r["setting"]): r for r in R}
for r in R:
    ref = by_key[(r["series"], r["agents"], "chain")]
    delta = "" if r["setting"] == "chain" else f"{100.0 * (total(r) - total(ref)) / total(ref):+.1f}%"
    line(
        r["series"],
        r["agents"],
        r["setting"],
        f"{r['run1_s']}, {r['run2_s']}",
        r["mean_total_s"],
        delta,
        f"{r['thinking_s']} ({r['think_tok_per_step']})",
        f"{r['code_s']} ({r['code_tok_per_step']})",
        r["maxw_ms_per_step"],
    )

A = rows("real-agents.csv")
head(
    "Real-agent runs on Strix Halo, Radeon 8060S (4 planned tasks each; single run per tree setting)",
    "Run",
    "Agents",
    "Setting",
    "Minutes",
    "Passed",
    "Failed edits",
    "Think tok",
    "Code tok",
    "k Think tok/st",
    "k Think tok/s",
    "k Code tok/s",
    "k Step ms",
)
for r in A:
    line(
        r["run"],
        r["agents"],
        r["setting"],
        r["minutes"],
        f"{r['tasks_passed']}/4 ({r['hidden_tests_passed']}/40)",
        f"{r['failed_edits']}/{r['total_edits']}",
        r["think_tokens"],
        r["code_tokens"],
        r["k_think_tok_per_step"],
        r["k_think_tok_s"],
        r["k_code_tok_s"],
        r["k_step_ms"],
    )

U = rows("unit-tests.csv")
head(
    "CPU and GPU correctness suites",
    "Suite",
    "Environment",
    "Cases",
    "Passed",
    "Failed",
    "Key metric",
)
for r in U:
    line(r["suite"], r["environment"], r["cases"], r["passed"], r["failed"], r["key_metric"])
