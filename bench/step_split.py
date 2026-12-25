#!/usr/bin/env python3
"""Where a drafted step spends its time on HIP, from a rocprofv3 kernel trace of llama-server with this model and drafter.
A step runs from the end of one verification's output head to the end of the next. Target and drafter run on separate queues.
Only steps in which all target products ran in mul_mat_q_few_wmma (3 to 16 rows) are counted.
usage: step_split.py NAME=kernel_trace.csv ...   Median over steps, ms; the parts are medians, so they need not add up exactly."""
import collections, csv, re, statistics as st, sys
def load(f):
    R = sorted(csv.DictReader(open(f)), key=lambda r: int(r["Start_Timestamp"])); out = []
    for r in R: out.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), re.match(r"(?:void |static )*([\w:]+)", r["Kernel_Name"])[1], int(r["Grid_Size_X"]) // max(1, int(r["Workgroup_Size_X"])), r["Queue_Id"]))
    return out
def part(us, n, g, target):
    if n == "mul_mat_q_few_wmma":  # groups of 16 weight rows
        if target: return {1248: "FFN gate and up", 256: "Q and output gate", 16: "K and V", 12628: "output head"}.get(g) or ("FFN down" if us > 250 else "O")
        return "drafter: output head" if g == 12628 else "drafter: other Q4_K products"
    if not target: return "drafter: BF16 products" if n.startswith("mul_mat") else "drafter: top-k" if n.startswith("top_k") else "drafter: everything else"
    if n.startswith("quantize"): return "rounding activations"
    if n.startswith("flash_attn"): return "flash attention"
    return "norms, rotary, SwiGLU, cache writes"
cols = {}
for a in sys.argv[1:]:
    name, f = a.split("=", 1); R = load(f); heads = [i for i, r in enumerate(R) if r[2] == "mul_mat_q_few_wmma" and r[3] == 12628]
    ffn = collections.Counter(r[4] for r in R if r[2] == "mul_mat_q_few_wmma" and r[3] == 1248); tq = ffn.most_common(1)[0][0]; T = [i for i in heads if R[i][4] == tq]; S = []
    for a, b in zip(T, T[1:]):
        seg = R[a + 1:b + 1]; tgt = [r for r in seg if r[4] == tq]
        if sum(r[2] == "mul_mat_q_few_wmma" and r[3] == 1248 for r in tgt) != 104 or any(r[2] == "mul_mat_vec_q" for r in seg): continue
        d = collections.Counter(); prev = R[a][1]
        for s, e, n, g, q in seg:
            gap = max(0, s - prev) / 1e6; d["between kernels, under 20 us each" if gap < 0.02 else "waiting for the CPU, gaps over 20 us"] += gap
            d[part((e - s) / 1e3, n, g, q == tq)] += (e - s) / 1e6; prev = max(prev, e)
        d["whole step"] = (R[b][1] - R[a][1]) / 1e6; d["kernels per step"] = len(seg); S.append(d)
    cols[name] = (len(S), {k: st.median(d[k] for d in S) for k in set().union(*S)})
keys = sorted(set().union(*(c[1] for c in cols.values())), key=lambda k: (k in ("whole step", "kernels per step"), k == "kernels per step", k.startswith("drafter"), k.startswith(("between", "waiting")), -max(c[1].get(k, 0) for c in cols.values())))
print("| Part, ms per step | " + " | ".join(f"{n} ({c[0]} steps)" for n, c in cols.items()) + " |\n| --- |" + " ---: |" * len(cols))
for k in keys: print(f"| {k} | " + " | ".join(f"{c[1].get(k, 0):.{0 if k.startswith('kernels') else 1}f}" for c in cols.values()) + " |")
