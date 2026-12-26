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
    print("| " + " | ".join(str(c) for c in cols) + " |")


R = rows("replays.csv")
ref4_d7 = float(next(r["total_s"] for r in R if r["run_id"] == "ref-d7-4a"))
ref1_d7 = float(next(r["total_s"] for r in R if r["run_id"] == "ref-d7-1a"))

head(
    "Short replay, 15,7,7,7 drafts and 32 rows (measured, Gorgon Halo Radeon 8065S)",
    "Run",
    "Agents",
    "Setting",
    "Total, s",
    "vs ref",
    "Reading small, s",
    "Checkpoints",
    "Draft ckpt med / max, ms",
    "Valid",
)
for r in R:
    if r["draft_table"] != "15,7,7,7":
        continue
    tot = float(r["total_s"])
    ref = ref4_d7 if r["agents"] == "4" else ref1_d7
    delta = "" if r["setting"] == "reference" else f"{100.0 * (tot - ref) / ref:+.1f}%"
    dft = f"{r['ckpt_draft_med_ms']} / {r['ckpt_draft_max_ms']}" if r["ckpt_draft_med_ms"] else ""
    line(
        r["run_id"],
        r["agents"],
        r["setting"],
        f"{tot:.2f}",
        delta,
        r["reading_small_s"],
        r["checkpoints"],
        dft,
        r["replay_valid"],
    )

ref_d3_vals = [float(r["total_s"]) for r in R if r["draft_table"] == "15,7,3,3" and r["setting"] == "reference"]
ref_d3 = sum(ref_d3_vals) / len(ref_d3_vals)
head(
    f"Short replay, 15,7,3,3 drafts and 16 rows, 4 agents (ref mean {ref_d3:.2f} s over {len(ref_d3_vals)} runs)",
    "Run",
    "Setting",
    "Total, s",
    "vs ref mean",
    "Reading small, s",
    "Checkpoints",
    "Draft ckpt med / max, ms",
)
for r in R:
    if r["draft_table"] != "15,7,3,3" or r["setting"] == "reference":
        continue
    tot = float(r["total_s"])
    dft = f"{r['ckpt_draft_med_ms']} / {r['ckpt_draft_max_ms']}" if r["ckpt_draft_med_ms"] else ""
    line(
        r["run_id"],
        r["setting"],
        f"{tot:.2f}",
        f"{100.0 * (tot - ref_d3) / ref_d3:+.1f}%",
        r["reading_small_s"],
        r["checkpoints"],
        dft,
    )

head(
    "Six-run (+ repeat) wrapped checkpoint restore test (prompt 5,535, checkpoint 3,584, 1,952 read)",
    "Run",
    "Data from",
    "Cells",
    "Leftovers",
    "Best token (logprob)",
    "Compared to",
    "Score diffs / 202,048",
    "Max diff top 20",
    "KV diffs (global / window)",
)
for r in rows("restore-layout.csv"):
    line(
        r["run"],
        r["data_source"],
        r["cell_layout"],
        r["leftovers"],
        f"{r['best_token']} ({r['best_logprob']})",
        r["compared_against"],
        r["scores_differ"],
        r["max_diff_top20"],
        f"{r['kv_diff_global']} / {r['kv_diff_window']}",
    )

head("Correctness checks and unit tests", "Category", "Check", "Runs", "Result", "Metric")
for r in rows("checks.csv"):
    line(r["category"], r["check"], r["runs"], r["result"], r["metric"])
