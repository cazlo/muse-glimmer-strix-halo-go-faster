#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fix the HIP limits from stock b13489 HIP alone, before any HIP kernel is written. Same rules as ../scripts/calibrate.py:
single product: 3 x stock's worst error per case and path, plus a floor, and exactly 0 for the power-of-two cases;
whole model: 1.25 x stock's worst value over all row counts, per kind of text and together.
usage: calibrate_hip.py single_hip.json OUT.json whole.json... ; the whole.json files cover the row counts, OUT must not exist"""
import hashlib, json, os, sys
single_f, out, whole_f = sys.argv[1], sys.argv[2], sys.argv[3:]
if os.path.exists(out): sys.exit(f"{out} exists")
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
def path(c, n):  # b13489, ggml/src/ggml-cuda/mm.cu:467-513, mmq-few.cu:1446-1452 and 1721-1726, mmvf.cu:1138-1147, mmf.cu:138-185
    if c["type"] == "bf16":
        tiles = c["M"] % 32 == 0  # mmf.cu:155-157; without whole tiles mmvf goes up to 8 columns
        return "mmvf" if n <= (3 if tiles else 8) else "mmf" if tiles and n <= 16 else "rocblas"
    if n <= 2: return "mmvq"
    if n <= 16 and c["K"] >= 2048 and c["kind"] != "offset_view": return "mmq_few_wmma"
    return "mmvq" if n <= 8 else "mmq"
S = json.load(open(single_f)); W = [json.load(open(f)) for f in whole_f]; prov = S["provenance"]
for d in [S] + W:
    if d.get("fault_mode", "none") != "none" or d["provenance"]["libggml_hip_sha256"] != prov["libggml_hip_sha256"]: sys.exit("not one clean stock build")
KEYS = ("max_abs_err_quant", "rms_err_quant", "max_abs_err_f64", "rms_err_f64"); per = {}
for c in S["cases"]:
    if c["input_corrupted_bytes"]: sys.exit(f"inputs changed in {c['name']}")
    zero = c["kind"] in ("zeros_w", "zeros_x"); g = {}
    for r in c["rows"]:
        if r["nan_count"] or r["inf_count"] or r["unwritten_count"] or r["guard_corrupted_bytes"]: sys.exit(f"integrity: {c['name']} {c['kind']} n={r['n']}")
        g.setdefault(path(c, r["n"]), []).append(r)
    for p, rows in g.items():
        worst = {k: max(r[k] for r in rows) for k in KEYS}; exact = c["kind"] == "exact_pow2"
        if exact and any(worst.values()): sys.exit(f"stock is not exact in {c['name']} on {p}: {worst}")
        floor = {"quant": 1e-6 if zero else 1e-5 if c["kind"] == "real_ffn" else 1e-4, "f64": 1e-6 if zero else 1e-3}
        per[f"{c['name']}:{c['kind']}:{p}"] = {"rows": [r["n"] for r in rows], "ref_rms": max(r["ref_rms"] for r in rows), "worst_stock": worst, "limit": {k: 0.0 if exact else 3 * v + floor[k.rsplit("_", 1)[1]] for k, v in worst.items()}}
M = ("mean_kl", "p99_kl", "worst_kl", "top20_p99_logit_err", "top20_max_logit_err", "changed_greedy_count", "max_changed_base_margin"); runs = {}
for d in W:
    for r in d["results"]:
        if r["vs_ref"]["nan_count"] or r["vs_ref"]["inf_count"]: sys.exit(f"NaN or infinity at {r['ub']} rows")
        runs[r["ub"]] = r
def limits(get):
    w = {k: max(get(r)[k] for r in runs.values()) for k in M}
    return {"worst_stock": w, "limit": {k: int(1.25 * v) if k == "changed_greedy_count" else 1.25 * v for k, v in w.items()}}
names = [s["name"] for s in next(iter(runs.values()))["vs_ref"]["per_section"]]
doc = {"schema": "hip-1", "baseline": {"tag": "b13489", "commit": "b4db4ebf88c515e9d525c4065748741e0912e829", "rocm": "10.2.0", "machine": "Gorgon Halo, Radeon 8065S, 192 GB",
        "libggml_hip_sha256": prov["libggml_hip_sha256"], "libllama_sha256": prov["libllama_sha256"], "model_gguf_sha256": prov["model_gguf_sha256"], "ref_logits_sha256": W[0]["ref_logits_sha256"], "single_sha256": sha(single_f), "whole_sha256": {os.path.basename(f): sha(f) for f in whole_f}},
       "single_product": {"rule": "3 x stock's worst + floor, per case, kind and path; exact_pow2 is 0", "per_case_path": per},
       "whole_model": {"rule": "1.25 x stock's worst over these row counts", "row_counts": sorted(runs), "reference": "stock Vulkan shaders in FP32 without activation rounding, 8 rows, 2,040 tokens",
        "together": limits(lambda r: r["vs_ref"]), "per_section": {s: limits(lambda r, s=s: next(x for x in r["vs_ref"]["per_section"] if x["name"] == s)) for s in names},
        "stock_per_row_count": {str(n): {**{k: runs[n]["vs_ref"][k] for k in M}, "logits_sha256": runs[n]["logits_sha256"]} for n in sorted(runs)}}}
json.dump(doc, open(out, "x"), indent=1); print(f"{out} sha256 {sha(out)}, {len(per)} single-product limits, row counts {sorted(runs)}")
