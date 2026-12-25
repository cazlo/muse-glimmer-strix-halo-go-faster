#!/usr/bin/env python3
"""Median and spread over repeats of `test-backend-ops perf`. usage: perf_table.py RUN.txt... > summary.csv"""
import csv, re, statistics as st, sys
from collections import defaultdict
B = {"q4_K": 144 / 256, "bf16": 2.0}; g = defaultdict(list)
for f in sys.argv[1:]:
    for r in re.finditer(r"MUL_MAT\((type_a=\S+,mats=\d+)\):\s+\d+ runs -\s+([\d.]+) us/run", open(f).read()):
        d = dict(x.split("=") for x in r[1].split(","))
        g[(d["type_a"], int(d["m"]), int(d["k"]), int(d["mats"]), int(d["n"]))].append(float(r[2]))
w = csv.writer(sys.stdout); w.writerow("type output input matrices_in_turn weights_mib rows repeats us_median us_min us_max spread_pct us_per_row weights_gb_s".split())
for (t, m, k, c, n), v in sorted(g.items(), key=lambda x: (x[0][0] != "q4_K", -x[0][1] * x[0][2], x[0][1], -x[0][3], x[0][4])):
    by = m * k * B[t]; md = st.median(v)
    w.writerow([t, m, k, c, round(c * by / 2**20, 1), n, len(v), round(md, 1), round(min(v), 1), round(max(v), 1), round(100 * (max(v) - min(v)) / md, 1), round(md / n, 1), round(by / md / 1000, 1)])
