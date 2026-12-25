#!/usr/bin/env python3
"""Products inside the model from GGML_VK_PERF_LOGGER logs. usage: inmodel_table.py ROWS LOG...   first block of a log = drafter or target by its products"""
import re, sys
from collections import defaultdict
rows = sys.argv[1]; D = {}; T = {}
for f in sys.argv[2:]:
    for i, blk in enumerate(open(f).read().split("Vulkan Timings:\n")[1:]):
        who = "drafter" if "k=33280" in blk else "target"; steps = 0; tot = defaultdict(lambda: [0, 0.0]); other = 0.0
        for l in blk.splitlines():
            m = re.match(r"(.*): (\d+) x ([\d.e+]+) us = ([\d.e+]+) us", l)
            if not m: continue
            q = re.search(r"MUL_MAT(?:_VEC)? (\S+) m=(\d+) n=(\d+) k=(\d+)", m[1])
            if q and q[3] == rows: k = f"{q[1]} {q[2]} x {q[4]}"; tot[k][0] += int(m[2]); tot[k][1] += float(m[4])
            elif re.search(r"(,|\()" + rows + r",(1|32)\)|n=" + rows + " ", m[1]) or not q: other += float(m[4])
        D[f, who] = tot; T[f, who] = (tot["q4_K 202048 x 6656"][0], other)
fs = sys.argv[2:]; name = lambda f: f.split("/")[-1][:-4]
print("| Model | Output x input | " + " | ".join(f"{name(f)}, us each | ms per step" for f in fs) + " |\n| --- | --- |" + " ---: |" * (2 * len(fs)))
for who in ("target", "drafter"):
    keys = sorted({k for f in fs for k in D.get((f, who), {})}, key=lambda k: -max(D[f, who][k][1] for f in fs)); s = defaultdict(float)
    for k in keys:
        c = []
        for f in fs:
            n, t = D[f, who][k]; st = T[f, who][0] or 1; s[f] += t / st / 1000; c.append(f"{t / n:.0f} | {t / st / 1000:.1f}" if n else "- | -")
        print(f"| {who} | {k} | " + " | ".join(c) + " |")
    print(f"| {who} | all products at {rows} rows | " + " | ".join(f" | {s[f]:.1f}" for f in fs) + " |"); print(f"| {who} | everything else in the log, all row counts and prompt | " + " | ".join(f" | {T[f, who][1] / (T[f, who][0] or 1) / 1000:.1f}" for f in fs) + " |")
