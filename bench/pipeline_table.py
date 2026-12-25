#!/usr/bin/env python3
"""Markdown table from GGML_VK_LOG_MUL_MAT totals. usage: pipeline_table.py ROWS:LOG... ; the two contexts with the most products are target and drafter."""
import re, sys
from collections import Counter, defaultdict
print("| Model | Tensor | Type | Output x input | Rows | Pipeline | Tile MxN | Workgroups | Subgroup | K-split | Runs per step |\n| --- | --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |")
out = []
for arg in sys.argv[1:]:
    rows, path = arg.split(":", 1); rec = []; per = Counter()
    for l in open(path):
        if "vk_mul_mat_total\t" not in l: continue
        f = l.rstrip("\n").split("vk_mul_mat_total\t")[1].split("\t")
        c, ctx, role, ty = int(f[0][6:]), f[1], f[2], f[3]; d = dict(x.split("=") for x in (f[4] + " " + f[5]).split()); rec.append((c, ctx, role, ty, d, f[6:])); per[ctx] += c
    top = [c for c, _ in per.most_common(2)]
    who = {top[0]: "target"}; who.update({top[1]: "drafter"} if len(top) > 1 else {})
    steps = {c: max(r[0] for r in rec if r[1] == c and r[2] == "output.weight" and r[4]["N"] == rows) for c in who}
    g = defaultdict(int)
    for c, ctx, role, ty, d, disp in rec:
        if ctx not in who or d["N"] != rows: continue
        main = [x for x in disp if re.match(r"\| (matmul|mul_mat_vec|mul_mat_q4k_wide)", x)][0]
        name, wg, tile, sg = re.match(r"\| (\S+?)(?:_ep\d+)? wg=(\S+) tile=(\S+)x1 sg=(\d+)", main).groups()
        g[(who[ctx], role, ty, d["M"], d["K"], name, tile, wg, sg, d["split_k"], ctx)] += c
    for k, c in g.items(): out.append((k, int(rows), c / steps[k[-1]]))
for k, rows, c in sorted(out, key=lambda x: (x[0][0] != "target", x[0][1], x[1])):
    w, role, ty, M, K, name, tile, wg, sg, sk, _ = k
    print(f"| {w} | {role.replace('blk.*.', '').replace('.weight', '')} | {ty.split('*')[0]} | {M} x {K} | {rows} | {name} | {tile} | {wg} | {sg if sg != '0' else 'default'} | {'-' if sk == '0' else sk} | {c:.0f} |")
