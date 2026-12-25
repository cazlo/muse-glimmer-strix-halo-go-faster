#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Calibrate and freeze tolerances.json (v2) strictly from STOCK b13489 measurements.

What it enforces:
  - Verifies expected stock libggml-vulkan.so and libllama.so SHA-256 hashes, refuses
        corrupted/faulted inputs, refuses any active GGML_VK_* switches (except GGML_VK_LOG_MUL_MAT),
        refuses to overwrite an existing output file, and records exact hashes of ref_logits.bin,
        single_stock.json, and every stock per-ub logit dump.
  - Embeds complete expected manifest (all single-product cases/rows, all 8 whole-model ubs
        with exact n_eval, n_tokens_ref, n_vocab, ub_ref, sections, and required stages).
  - Per-case-and-path single-product limits (separating N=1 K<2048 non-Q8_1 FP64 path from
        Q8_1 path, and bf16 N<=8 from N>=9), with relative errors recorded alongside absolute.
  - Greedy flip count & ref-margin limits (1.25x stock), per-section mean/p99/worst KL,
        top-20 logit error (p99 and max); also records stock 8-vs-16 and the 16 mat-to-vec pairs
        for the comparison at the same row count, which evaluate.py only reports.
"""
import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_clean_stock_provenance(label: str, doc: dict, exp_vk: str, exp_llama: str):
    if doc.get("corrupt_injected", False) or doc.get("fault_mode", "none") != "none":
        sys.exit(f"ERROR: {label} has fault/corruption injected; refusing to calibrate")
    prov = doc.get("provenance") or {}
    if exp_vk and prov.get("libggml_vulkan_sha256") != exp_vk:
        sys.exit(f"ERROR: {label} libggml-vulkan.so SHA-256 mismatch ({prov.get('libggml_vulkan_sha256')} != {exp_vk})")
    if exp_llama and prov.get("libllama_sha256") != exp_llama:
        sys.exit(f"ERROR: {label} libllama.so SHA-256 mismatch ({prov.get('libllama_sha256')} != {exp_llama})")
    vk_env = prov.get("vk_env") or {}
    bad_env = {k: v for k, v in vk_env.items() if k != "GGML_VK_LOG_MUL_MAT"}
    if bad_env:
        sys.exit(f"ERROR: {label} had active GGML_VK_* switches during stock calibration: {bad_env}")


def check_compare_provenance(label: str, doc: dict, exp_vk: str, exp_llama: str, stock_ub_sha: dict):
    """Verify --compare-files JSON originated from clean stock dumps matching stock_ub_sha256."""
    for side, ub_k, sha_k in (("meta_a", "ub_a", "file_a_sha256"), ("meta_b", "ub_b", "file_b_sha256")):
        m = doc.get(side) or {}
        if m.get("libggml_vulkan_sha256") != exp_vk:
            sys.exit(f"ERROR: {label}.{side} libggml-vulkan.so SHA-256 mismatch")
        if m.get("libllama_sha256") != exp_llama:
            sys.exit(f"ERROR: {label}.{side} libllama.so SHA-256 mismatch")
        bad_env = {k: v for k, v in (m.get("vk_env") or {}).items() if k != "GGML_VK_LOG_MUL_MAT"}
        if bad_env:
            sys.exit(f"ERROR: {label}.{side} had active GGML_VK_* switches: {bad_env}")
        ub = str(doc.get(ub_k, ""))
        if ub in stock_ub_sha and doc.get(sha_k) != stock_ub_sha[ub]:
            sys.exit(f"ERROR: {label}.{sha_k} does not match stock_ub_sha256[{ub}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single-stock", required=True)
    ap.add_argument("--whole-stock", required=True)
    ap.add_argument("--stock-8-vs-16", required=True)
    ap.add_argument("--stock-repeat", required=True)
    ap.add_argument("--stock-vec-vs-mat", default="", help="Optional stock-only 16-pair mat->vec reference JSON")
    ap.add_argument("--stock-ub-dir", required=True)
    ap.add_argument("--expected-stock-vk-sha256", required=True)
    ap.add_argument("--expected-stock-llama-sha256", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--driver", default="Mesa 26.3.2 RADV (STRIX_HALO)")
    ap.add_argument("--machine", default="Gorgon Halo, Radeon 8065S, 192 GB")
    args = ap.parse_args()

    # Refuse overwriting an existing tolerance file
    if os.path.exists(args.out):
        sys.exit(f"ERROR: output file already exists ({args.out}); move or archive it before re-freezing")

    single = json.load(open(args.single_stock))
    whole = json.load(open(args.whole_stock))
    s816_doc = json.load(open(args.stock_8_vs_16))
    srep_doc = json.load(open(args.stock_repeat))
    s816 = s816_doc["comparison"]
    srep = srep_doc["comparison"]

    check_clean_stock_provenance("single_stock", single, args.expected_stock_vk_sha256, args.expected_stock_llama_sha256)
    check_clean_stock_provenance("whole_stock", whole, args.expected_stock_vk_sha256, args.expected_stock_llama_sha256)

    # Check reference provenance: must have been built by stock libs with the 4 reference flags
    ref_meta = whole.get("ref_meta") or {}
    if ref_meta.get("libggml_vulkan_sha256") != args.expected_stock_vk_sha256:
        sys.exit(f"ERROR: ref_logits.bin was not produced by stock libggml-vulkan.so")
    ref_env = ref_meta.get("vk_env") or {}
    for req_flag in ("GGML_VK_DISABLE_INTEGER_DOT_PRODUCT", "GGML_VK_DISABLE_COOPMAT", "GGML_VK_DISABLE_COOPMAT2", "GGML_VK_DISABLE_F16"):
        if ref_env.get(req_flag) != "1":
            sys.exit(f"ERROR: ref_logits.bin missing required reference flag {req_flag}=1")

    if not srep["bitwise_equal"] or srep["max_logit_err"] != 0.0:
        sys.exit(f"ERROR: stock repeat was not bit-identical! max_logit_err={srep['max_logit_err']}")

    if single.get("device") != whole.get("device"):
        sys.exit(f"ERROR: device mismatch between single ({single.get('device')}) and whole ({whole.get('device')})")

    # Verify all 8 expected ubs exist in whole_stock and stock-ub-dir
    expected_ubs = [1, 4, 7, 8, 9, 12, 16, 17]
    got_ubs = [e["ub"] for e in whole["results"]]
    if sorted(got_ubs) != expected_ubs:
        sys.exit(f"ERROR: whole_stock ubs {got_ubs} != expected {expected_ubs}")

    stock_ub_sha256 = {}
    for ub in expected_ubs:
        p = os.path.join(args.stock_ub_dir, f"logits_ub{ub}.bin")
        if not os.path.isfile(p):
            sys.exit(f"ERROR: missing stock dump {p}")
        stock_ub_sha256[str(ub)] = sha256_file(p)

    # Verify comparison files come from clean stock dumps matching stock_ub_sha256
    check_compare_provenance("stock_8_vs_16", s816_doc, args.expected_stock_vk_sha256, args.expected_stock_llama_sha256, stock_ub_sha256)
    check_compare_provenance("stock_repeat", srep_doc, args.expected_stock_vk_sha256, args.expected_stock_llama_sha256, stock_ub_sha256)

    stock_mat_vs_vec = {}
    if args.stock_vec_vs_mat:
        svm_doc = json.load(open(args.stock_vec_vs_mat))
        for pdoc in svm_doc.get("pairs", []):
            check_compare_provenance("stock_vec_vs_mat", pdoc, args.expected_stock_vk_sha256, args.expected_stock_llama_sha256, stock_ub_sha256)
        stock_mat_vs_vec = svm_doc.get("worst_overall_and_per_section", {})

    # 1. Single-product per-(name, kind, path) limits + full manifest
    SINGLE_MULT = 3.0
    expected_cases = []
    per_case_limits = {}

    if len(single["cases"]) < 70:
        sys.exit(f"ERROR: single_stock has too few cases ({len(single['cases'])}); refusing incomplete calibration")

    for c in single["cases"]:
        if c.get("input_corrupted_bytes", 0) > 0:
            sys.exit(f"ERROR: stock single-product had input corruption in {c['name']}")
        rows = c["rows"]
        got_ns = [r["n"] for r in rows]
        if got_ns != list(range(1, 18)):
            sys.exit(f"ERROR: case {c['name']}:{c['kind']} has rows {got_ns} != 1..17")
        expected_cases.append({
            "name": c["name"], "type": c["type"], "kind": c["kind"],
            "M": c["M"], "K": c["K"], "rows": got_ns,
        })

        is_zero = c["kind"] in ("zeros_w", "zeros_x")
        abs_allow = 1e-6 if is_zero else 1e-4
        abs_allow_f64 = 1e-6 if is_zero else 1e-3

        # Split rows by active kernel path so tight paths aren't masked by loose paths:
        #   q4_K: "fp32_dequant" (N=1 and K<2048 on AMD) vs "q8_1" (N>1 or K>=2048)
        #   bf16: "vec_f32" (N<=8) vs "mat_bf16" (N>=9)
        buckets = {}
        for r in rows:
            if r["nan_count"] > 0 or r["inf_count"] > 0 or r.get("unwritten_count", 0) > 0 or r.get("guard_corrupted_bytes", 0) > 0:
                sys.exit(f"ERROR: stock single-product failed integrity in {c['name']} {c['kind']} n={r['n']}")
            if c["type"] == "q4_K":
                bname = "fp32_dequant" if (r["n"] == 1 and c["K"] < 2048) else "q8_1"
            else:
                bname = "vec_f32" if r["n"] <= 8 else "mat_bf16"
            buckets.setdefault(bname, []).append(r)

        case_key = f"{c['name']}:{c['kind']}"
        per_case_limits[case_key] = {}
        for bname, brows in buckets.items():
            w_q_max = max(r["max_abs_err_quant"] for r in brows)
            w_q_rms = max(r["rms_err_quant"] for r in brows)
            w_q_rmax = max(r.get("rel_max_err_quant", 0.0) for r in brows)
            w_q_rrms = max(r.get("rel_rms_err_quant", 0.0) for r in brows)
            w_f_max = max(r["max_abs_err_f64"] for r in brows)
            w_f_rms = max(r["rms_err_f64"] for r in brows)
            w_f_rmax = max(r.get("rel_max_err_f64", 0.0) for r in brows)
            w_f_rrms = max(r.get("rel_rms_err_f64", 0.0) for r in brows)
            ref_rms = max(r["ref_rms"] for r in brows)

            # exact_pow2 must match with ZERO error (no tolerance); verify stock itself achieved 0.0
            if c["kind"] == "exact_pow2":
                if w_q_max != 0.0 or w_f_max != 0.0:
                    sys.exit(f"ERROR: stock failed exact_pow2 zero-error check in {case_key}:{bname} (q={w_q_max}, f64={w_f_max})")
                per_case_limits[case_key][bname] = {
                    "ref_rms": ref_rms,
                    "worst_stock_max_abs_err_quant": 0.0,
                    "worst_stock_rms_err_quant": 0.0,
                    "worst_stock_rel_max_err_quant": 0.0,
                    "worst_stock_rel_rms_err_quant": 0.0,
                    "worst_stock_max_abs_err_f64": 0.0,
                    "worst_stock_rms_err_f64": 0.0,
                    "worst_stock_rel_max_err_f64": 0.0,
                    "worst_stock_rel_rms_err_f64": 0.0,
                    "limit_max_abs_err_quant": 0.0,
                    "limit_rms_err_quant": 0.0,
                    "limit_max_abs_err_f64": 0.0,
                    "limit_rms_err_f64": 0.0,
                }
                continue

            # Use tight 1e-5 floor for real_ffn and fp32_dequant instead of loose 1e-4
            q_floor = 1e-6 if is_zero else (1e-5 if c["kind"] == "real_ffn" else abs_allow)
            f_floor = 1e-6 if is_zero else (1e-5 if bname == "fp32_dequant" else abs_allow_f64)

            per_case_limits[case_key][bname] = {
                "ref_rms": ref_rms,
                "worst_stock_max_abs_err_quant": w_q_max,
                "worst_stock_rms_err_quant": w_q_rms,
                "worst_stock_rel_max_err_quant": w_q_rmax,
                "worst_stock_rel_rms_err_quant": w_q_rrms,
                "worst_stock_max_abs_err_f64": w_f_max,
                "worst_stock_rms_err_f64": w_f_rms,
                "worst_stock_rel_max_err_f64": w_f_rmax,
                "worst_stock_rel_rms_err_f64": w_f_rrms,
                "limit_max_abs_err_quant": round(SINGLE_MULT * w_q_max + q_floor, 12),
                "limit_rms_err_quant": round(SINGLE_MULT * w_q_rms + q_floor, 12),
                "limit_max_abs_err_f64": round(SINGLE_MULT * w_f_max + f_floor, 12),
                "limit_rms_err_f64": round(SINGLE_MULT * w_f_rms + f_floor, 12),
            }

    # 2. Whole-model vs reference (overall + per-section + top-20 + tightened greedy flips)
    ALLOW = 1.25
    worst_overall = {
        "mean_kl": 0.0, "p99_kl": 0.0, "worst_kl": 0.0,
        "top20_p99_logit_err": 0.0, "top20_max_logit_err": 0.0, "max_logit_err": 0.0,
        "changed_greedy_count": 0, "max_changed_base_margin": 0.0,
    }
    worst_sec = {}
    expected_ub_manifest = []
    per_ub_stock = []

    for entry in whole["results"]:
        r = entry["vs_ref"]
        if r["nan_count"] > 0 or r["inf_count"] > 0:
            sys.exit(f"ERROR: stock whole-model had NaN/Inf at ub={entry['ub']}")
        expected_ub_manifest.append({"ub": entry["ub"], "n_eval": r["n_eval"]})
        for k in worst_overall:
            worst_overall[k] = max(worst_overall[k], r[k])
        for sec in r["per_section"]:
            sn = sec["name"]
            ws = worst_sec.setdefault(sn, {
                "mean_kl": 0.0, "p99_kl": 0.0, "worst_kl": 0.0,
                "top20_p99_logit_err": 0.0, "top20_max_logit_err": 0.0, "max_logit_err": 0.0,
                "changed_greedy_count": 0, "max_changed_base_margin": 0.0,
            })
            for k in ws:
                ws[k] = max(ws[k], sec[k])
        per_ub_stock.append({
            "ub": entry["ub"], "n_eval": r["n_eval"],
            "mean_kl": r["mean_kl"], "p99_kl": r["p99_kl"], "worst_kl": r["worst_kl"],
            "top20_p99_logit_err": r["top20_p99_logit_err"],
            "top20_max_logit_err": r["top20_max_logit_err"],
            "max_logit_err": r["max_logit_err"],
            "changed_greedy_count": r["changed_greedy_count"],
            "max_changed_base_margin": r["max_changed_base_margin"],
        })

    sec_limits = {}
    for sn, ws in sorted(worst_sec.items()):
        sec_limits[sn] = {
            "worst_stock": ws,
            "limit_mean_kl": round(ALLOW * ws["mean_kl"], 12),
            "limit_p99_kl": round(ALLOW * ws["p99_kl"], 12),
            "limit_worst_kl": round(ALLOW * ws["worst_kl"], 12),
            "limit_top20_p99_logit_err": round(ALLOW * ws["top20_p99_logit_err"], 12),
            "limit_top20_max_logit_err": round(ALLOW * ws["top20_max_logit_err"], 12),
        }

    # 3. Patched vs stock at the SAME row count: strictly <= stock's 8-vs-16 difference
    s816_sec = {}
    for sec in s816["per_section"]:
        s816_sec[sec["name"]] = {
            "stock_8_vs_16_mean_kl": sec["mean_kl"],
            "stock_8_vs_16_p99_kl": sec["p99_kl"],
            "stock_8_vs_16_worst_kl": sec["worst_kl"],
            "limit_mean_kl": sec["mean_kl"],
            "limit_p99_kl": sec["p99_kl"],
            "limit_worst_kl": sec["worst_kl"],
        }

    vs_stock_limits = {
        "gate_mode": "bitwise_only_when_switches_off_otherwise_reported",
        "rule": (
            "Same-row-count vs_stock comparison is a HARD GATE only when --require-bitwise is set (switches off). "
            "For patched runs, vs_stock is REPORTED without pass/fail next to stock's own 16 vec-vs-mat pairs "
            "(direction base=mat in {9,12,16,17} -> cand=vec in {1,4,7,8}) and v2 stock(8 vs 16) diagnostic values."
        ),
        "stock_repeat_check": {
            "bitwise_equal": srep["bitwise_equal"],
            "mean_kl": srep["mean_kl"],
            "max_logit_err": srep["max_logit_err"],
            "changed_greedy_count": srep["changed_greedy_count"],
        },
        "stock_8_vs_16_measured": {
            "n_eval": s816["n_eval"],
            "mean_kl": s816["mean_kl"],
            "p99_kl": s816["p99_kl"],
            "worst_kl": s816["worst_kl"],
            "worst_kl_pos": s816["worst_kl_pos"],
            "top20_p99_logit_err": s816["top20_p99_logit_err"],
            "top20_max_logit_err": s816["top20_max_logit_err"],
            "max_logit_err": s816["max_logit_err"],
            "changed_greedy_count": s816["changed_greedy_count"],
            "max_changed_stock_margin": s816["max_changed_base_margin"],
        },
        "stock_mat_vs_vec_16pairs_worst": stock_mat_vs_vec,
        "limit_mean_kl": s816["mean_kl"],
        "limit_p99_kl": s816["p99_kl"],
        "limit_worst_kl": s816["worst_kl"],
        "limit_top20_p99_logit_err": s816["top20_p99_logit_err"],
        "limit_top20_max_logit_err": s816["top20_max_logit_err"],
        "limit_max_logit_err": s816["max_logit_err"],
        "limit_changed_greedy_count": s816["changed_greedy_count"],
        "limit_max_changed_stock_margin": s816["max_changed_base_margin"],
        "per_section": s816_sec,
    }

    doc = {
        "schema_version": 2,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "changelog_from_v1": (
            "Archived original file as tolerances-v1.json. v1 whole-model limits were too loose "
            "(all-vocab max_logit_err 14.9 gave greedy margin 29.7 > +-20 softcapped logits; worst_kl 3.9 "
            "was dominated by pos 1617) and lacked provenance/manifest/pipeline verification. "
            "v2 is re-frozen strictly from stock b13489 data with zero patched inputs: tightened greedy flip "
            "margin & count (1.25x stock), per-section mean/p99/worst KL, top-20 p99/max logit error, "
            "same-row-count patched-vs-stock <= stock 8-vs-16, per-case-and-path single-product limits "
            "with tie-free inputs, full expected manifests, and cryptographic provenance binding."
        ),
        "baseline": {
            "repo": "https://github.com/ggml-org/llama.cpp",
            "tag": "b13489",
            "commit": "b4db4ebf88c515e9d525c4065748741e0912e829",
            "machine": args.machine,
            "driver": args.driver,
            "device": single["device"],
            "stock_libggml_vulkan_sha256": args.expected_stock_vk_sha256,
            "stock_libllama_sha256": args.expected_stock_llama_sha256,
            "model_gguf_fingerprint": whole["provenance"]["model_gguf_fingerprint"],
            "model_gguf_sha256": whole["provenance"]["model_gguf_sha256"],
            "drafter_gguf_fingerprint": single["provenance"]["drafter_gguf_fingerprint"],
            "texts_sha256": ref_meta.get("texts_sha256", {}),
            "ref_logits_sha256": whole["ref_logits_sha256"],
            "stock_single_sha256": sha256_file(args.single_stock),
            "stock_ub_sha256": stock_ub_sha256,
        },
        "expected_manifest": {
            "stages": ["single_product", "whole_model", "server"],
            "single_cases": expected_cases,
            "whole_n_tokens_ref": whole["n_tokens_ref"],
            "whole_n_vocab": whole["n_vocab"],
            "whole_ub_ref": whole["ub_ref"],
            "whole_sections": sorted(worst_sec.keys()),
            "whole_ubs": expected_ub_manifest,
        },
        "prototype_scope": {
            "covered": [
                "Design section 8 item 2: GGML_VK_LOG_MUL_MAT=1 verified automatically via --expect across single, whole, and server stages; ignored: warnings fail",
                "Design section 8 item 3: single-product q4_K x f32 and bf16 x f32 at rows 1..17 with 8 KiB NaN output guards, W/B readback, narrow-column comparison, offset views, shared-activation reuse, synthetic + real GGUF tensors",
                "Design section 8 item 4 (reduced): whole-model next-token logits at ~2K context across code/reasoning/prose in micro-batches 1,4,7,8,9,12,16,17 vs pure-FP32 Vulkan reference AND vs stock at same row count",
                "Design section 8 item 5 (reduced): llama-server with random alias/api-key identity check, drafts 6 & 15 switch on/off + known answers + acceptance floors, two slots, cancelled request, prompt-cache reuse, tool call, image + text",
            ],
            "deferred_to_release": [
                "Design section 8 item 1: private packed-weight unpacking/fallback tests (not applicable until a private weight layout exists)",
                "Design section 8 item 4 (full): Hugging Face Transformers FP32 CPU reference and 32K context evaluation",
                "Design section 8 item 5 (full): >2 slots stress, forced rejected-first-draft test, and HIP async / graph-capture on/off matrix",
            ],
        },
        "single_product": {
            "rule": "Per-(case, kind, path) limits = 3.0 * worst_stock_err + floor; zero NaN/Inf/unwritten/guard/input corruption.",
            "per_case_path": per_case_limits,
        },
        "whole_model": {
            "n_tokens_ref": whole["n_tokens_ref"],
            "ub_ref": whole["ub_ref"],
            "allowance_multiplier": ALLOW,
            "vs_ref": {
                "worst_stock": worst_overall,
                "limit_mean_kl": round(ALLOW * worst_overall["mean_kl"], 12),
                "limit_p99_kl": round(ALLOW * worst_overall["p99_kl"], 12),
                "limit_worst_kl": round(ALLOW * worst_overall["worst_kl"], 12),
                "limit_top20_p99_logit_err": round(ALLOW * worst_overall["top20_p99_logit_err"], 12),
                "limit_top20_max_logit_err": round(ALLOW * worst_overall["top20_max_logit_err"], 12),
                "limit_max_logit_err": round(ALLOW * worst_overall["max_logit_err"], 12),
                "limit_changed_greedy_count": int(math.floor(ALLOW * worst_overall["changed_greedy_count"])),
                "limit_max_changed_ref_margin": round(ALLOW * worst_overall["max_changed_base_margin"], 12),
                "per_section": sec_limits,
                "stock_per_ub": per_ub_stock,
            },
            "vs_stock_same_ub": vs_stock_limits,
        },
        "server": {
            "require_pass": [
                "drafts_6_and_15",
                "two_slots",
                "cancelled_request",
                "prompt_cache_reuse",
                "tool_call",
                "image_followed_by_text",
            ],
        },
    }

    with open(args.out, "w") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
        f.flush()

    vr = doc["whole_model"]["vs_ref"]
    vs = doc["whole_model"]["vs_stock_same_ub"]
    print(f"wrote {args.out} (schema v2, sha256={sha256_file(args.out)[:16]}...)")
    print(f"  vs_ref overall: mean_kl<={vr['limit_mean_kl']:.6g} p99_kl<={vr['limit_p99_kl']:.6g} worst_kl<={vr['limit_worst_kl']:.6g} "
          f"top20_p99<={vr['limit_top20_p99_logit_err']:.6g} top20_max<={vr['limit_top20_max_logit_err']:.6g} max_le<={vr['limit_max_logit_err']:.6g} "
          f"flips<={vr['limit_changed_greedy_count']} flip_margin<={vr['limit_max_changed_ref_margin']:.6g}")
    for sn, sl in vr["per_section"].items():
        print(f"  vs_ref sec[{sn:9s}]: mean_kl<={sl['limit_mean_kl']:.6g} p99_kl<={sl['limit_p99_kl']:.6g} worst_kl<={sl['limit_worst_kl']:.6g} "
              f"top20_p99<={sl['limit_top20_p99_logit_err']:.6g} top20_max<={sl['limit_top20_max_logit_err']:.6g}")
    print(f"  vs_stock (reported only; stock 8-vs-16): mean_kl<={vs['limit_mean_kl']:.6g} p99_kl<={vs['limit_p99_kl']:.6g} worst_kl<={vs['limit_worst_kl']:.6g} "
          f"top20_p99<={vs['limit_top20_p99_logit_err']:.6g} top20_max<={vs['limit_top20_max_logit_err']:.6g} max_le<={vs['limit_max_logit_err']:.6g} "
          f"flips<={vs['limit_changed_greedy_count']} flip_margin<={vs['limit_max_changed_stock_margin']:.6g}")


if __name__ == "__main__":
    main()
