#!/usr/bin/env python3
"""Computes the tables of README.md from the CSV files beside it. Standard library only."""
import csv
import os
import statistics as st

D = os.path.dirname(os.path.abspath(__file__))


def rows(name):
    with open(os.path.join(D, name), newline="") as f:
        return list(csv.DictReader(f))


def head(title, *cols):
    print(f"\n{title}\n| " + " | ".join(cols) + " |\n|" + " --- |" * len(cols))


def line(*cols):
    print("| " + " | ".join(str(c) for c in cols) + " |")


M = rows("memory.csv")
head(
    "Server lifecycle GPU memory (50 ms DRM GTT polling, Gorgon Halo Radeon 8065S)",
    "Phase",
    "Off (GiB)",
    "On (GiB)",
    "Saved (GiB)",
    "Note",
)
for r in M:
    line(r["phase"], r["off_gtt_gib"], r["on_gtt_gib"], r["saved_gib"], r["note"])

P = rows("place-alignment.csv")
head(
    "8-round randomized alignment diagnostic (raw / eq-clk vs own allocation)",
    "Shape",
    "Rows",
    "Own alloc (us, MHz)",
    "+128 B",
    "+4 KiB",
    "+64 KiB",
    "+2 MiB",
)
for r in P:
    line(
        r["shape"],
        r["rows"],
        f"{r['own_alloc_us']} us ({r['own_alloc_mhz']} MHz)",
        f"{r['p128b_raw_pct']}% / {r['p128b_eqclk_pct']}%",
        f"{r['p4k_raw_pct']}% / {r['p4k_eqclk_pct']}%",
        f"{r['p64k_raw_pct']}% / {r['p64k_eqclk_pct']}%",
        f"{r['p2m_raw_pct']}% / {r['p2m_eqclk_pct']}%",
    )

R = rows("replays.csv")
head(
    "Short replay speed (same binary, --spec-draft-branch, Gorgon Halo Radeon 8065S)",
    "Run",
    "Agents",
    "In-place",
    "Thermal",
    "Total, s",
    "Code+Think, s",
    "Reading, s",
    "Reading small, s",
    "Writing ms/step",
)
for r in R:
    ct = f"{float(r['code_s']) + float(r['thinking_s']):.2f}"
    wms = r["w1_ms"] if r["agents"] == "1" else f"{r['w1_ms']} / {r['w2_ms']} / {r['w3_ms']} / {r['w4_ms']}"
    line(r["run_id"], r["agents"], r["inplace"], r["thermal"], r["total_s"], ct, r["reading_s"], r["reading_small_s"], wms)

off4_all = st.mean(float(r["total_s"]) for r in R if r["agents"] == "4" and r["inplace"] == "off")
on4_all = st.mean(float(r["total_s"]) for r in R if r["agents"] == "4" and r["inplace"] == "on")
off4_warm = next(float(r["total_s"]) for r in R if r["run_id"] == "off-4a-2")
on4_1 = next(float(r["total_s"]) for r in R if r["run_id"] == "on-4a-1")
on4_2 = next(float(r["total_s"]) for r in R if r["run_id"] == "on-4a-2")
off1 = next(float(r["total_s"]) for r in R if r["run_id"] == "off-1a-1")
on1 = next(float(r["total_s"]) for r in R if r["run_id"] == "on-1a-1")

head("Short replay deltas (limit +0.5% missed)", "Comparison", "Off, s", "On, s", "Delta")
line("4 agents, mean of both pairs (as run)", f"{off4_all:.2f}", f"{on4_all:.2f}", f"{100.0 * (on4_all - off4_all) / off4_all:+.2f}%")
line("4 agents, warm on-4a-1 vs warm off-4a-2", f"{off4_warm:.2f}", f"{on4_1:.2f}", f"{100.0 * (on4_1 - off4_warm) / off4_warm:+.2f}%")
line("4 agents, warm on-4a-2 vs warm off-4a-2", f"{off4_warm:.2f}", f"{on4_2:.2f}", f"{100.0 * (on4_2 - off4_warm) / off4_warm:+.2f}%")
line("1 agent, warm (1 run each)", f"{off1:.2f}", f"{on1:.2f}", f"{100.0 * (on1 - off1) / off1:+.2f}%")

C = rows("checks.csv")
head("Verification checks", "Check", "Cases", "Passed", "Failed", "Key metric")
for r in C:
    line(r["check"], r["cases"], r["passed"], r["failed"], r["key_metric"])
