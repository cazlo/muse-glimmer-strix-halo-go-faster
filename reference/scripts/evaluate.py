#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Evaluate single-product, whole-model, server, and pipeline logs against frozen tolerances.json.

Gates enforced:
  - single_product: per-(case, kind, path) limits, exact zero error on exact_pow2, 0 NaN/Inf/unwritten/guard/input
    faults, optional --expect-narrow-exact and --expect-width-exact (N=9..16 vs N=17, 0 ULP).
  - whole_model vs_ref: frozen v2 limits unchanged (overall + per-section + top-20 + greedy flips).
  - whole_model vs_stock: hard gate ONLY when --require-bitwise is set (switches off); otherwise
    REPORTED alongside stock's own vec-vs-mat pairs and v2 diagnostic (not a pass/fail gate).
  - server: pinned prompt_date consistency + all 6 server subchecks.
  - Pipelines: requires non-empty logs from every requested stage, every expected row
    count observed, zero 'ignored:' warnings, shape-aware M/K routing rules, and fails on ANY
    unexpected path (including fused products falling back to stock path).
  - Provenance: records tested libggml-vulkan.so & libllama.so SHA-256 in verdict,
    requires all stages to match one library hash, rejects fault_mode != none, and verifies vk_env.
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict


def sha256_file(path: str) -> str:
    if not path or not os.path.isfile(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def le_ok(val, lim) -> bool:
    """Strict finite numeric check so NaN, Inf, None, or strings ALWAYS fail."""
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val <= lim


def parse_env_settings(env_str: str) -> dict:
    """Extract GGML_VK_* key=val pairs from --env-settings (excluding GGML_VK_LOG_MUL_MAT)."""
    out = {}
    if not env_str or not env_str.strip():
        return out
    for tok in env_str.split():
        if "=" not in tok:
            raise ValueError(f"invalid env token without '=': {tok!r}")
        k, v = tok.split("=", 1)
        if k.startswith("GGML_VK_") and k != "GGML_VK_LOG_MUL_MAT":
            out[k] = v
    return out


def _parse_bound(spec: str) -> tuple:
    """Parse 'lo-hi', 'lo-', '-hi', 'val', or '*' into (lo_or_None, hi_or_None)."""
    if not spec or spec == "*":
        return None, None
    if "-" in spec:
        a, b = spec.split("-", 1)
        lo = None if (not a or a == "*") else int(a)
        hi = None if (not b or b == "*") else int(b)
        return lo, hi
    v = int(spec)
    return v, v


def parse_expect_specs(spec_str: str) -> list:
    """Parse semicolon-separated rules:
        '<path>:<n_lo>-<n_hi>:<type1,type2>[:M=<lo>-<hi>][:K=<lo>-<hi>]'
    Examples:
        'vec:9-12:q4_K,bf16;vec_split:13-17:q4_K,bf16'
        'q4k_wide:9-17:q4_K:M=2048-:K=0-24576;vec_split:9-17:q4_K:M=0-2047;vec_split:9-17:bf16'
    """
    rules = []
    if not spec_str or not spec_str.strip():
        return rules
    for part in spec_str.split(";"):
        part = part.strip()
        if not part:
            continue
        fields = part.split(":")
        if len(fields) < 3:
            raise ValueError(f"invalid --expect rule {part!r}; want path:lo-hi:types[:M=lo-hi][:K=lo-hi]")
        path_name, rspan, types_s = fields[0], fields[1], fields[2]
        lo, hi = _parse_bound(rspan)
        if lo is None or hi is None:
            raise ValueError(f"invalid row range {rspan!r} in --expect rule {part!r}")
        types = [t.strip() for t in types_s.split(",") if t.strip()]
        m_lo = m_hi = k_lo = k_hi = None
        for extra in fields[3:]:
            if extra.startswith("M="):
                m_lo, m_hi = _parse_bound(extra[2:])
            elif extra.startswith("K="):
                k_lo, k_hi = _parse_bound(extra[2:])
            else:
                raise ValueError(f"unknown qualifier {extra!r} in --expect rule {part!r}; want M=... or K=...")
        rules.append({
            "path": path_name, "lo": lo, "hi": hi, "types": types,
            "m_lo": m_lo, "m_hi": m_hi, "k_lo": k_lo, "k_hi": k_hi,
        })
    return rules


def rule_matches(rule: dict, ty: str, n: int, m: int, k: int) -> bool:
    if ty not in rule["types"]:
        return False
    if not (rule["lo"] <= n <= rule["hi"]):
        return False
    if rule["m_lo"] is not None and m < rule["m_lo"]:
        return False
    if rule["m_hi"] is not None and m > rule["m_hi"]:
        return False
    if rule["k_lo"] is not None and k < rule["k_lo"]:
        return False
    if rule["k_hi"] is not None and k > rule["k_hi"]:
        return False
    return True


def parse_tagged_logs(spec_csv: str) -> list:
    """Parse comma-separated log entries of form '[stage:]path' where stage in single_product|whole_model|server."""
    entries = []
    valid_stages = {"single_product", "whole_model", "server"}
    for raw in spec_csv.split(","):
        raw = raw.strip()
        if not raw:
            continue
        stage = "all"
        path = raw
        if ":" in raw:
            cand_stage, rest = raw.split(":", 1)
            if cand_stage in valid_stages:
                stage, path = cand_stage, rest
        entries.append((stage, path))
    return entries


def eval_pipelines(tagged_logs: list, expect_rules: list, requested_stages: list, whole_ubs_checked: list) -> dict:
    """Verify per-stage GGML_VK_LOG_MUL_MAT=1 logs, all expected row counts,
    shape-aware routing (M/K), zero 'ignored:' warnings, and zero unexpected paths (including fused).
    """
    failures = []
    ignored_lines = []
    stage_lines = defaultdict(int)
    stage_files_present = defaultdict(int)
    # records: list of (stage, ty, M, N, K, fused, path, count)
    records = []
    fused_by_shape = defaultdict(int)
    total_mul_mat_lines = 0
    has_stage_tags = any(st != "all" for st, _ in tagged_logs)

    for stage, lp in tagged_logs:
        if not os.path.isfile(lp):
            failures.append({"reason": f"missing pipeline log file for stage={stage}: {os.path.basename(lp)}"})
            continue
        stage_files_present[stage] += 1
        with open(lp, errors="replace") as f:
            for line in f:
                if "ignored:" in line and ("GGML_VK_" in line or "ggml_vulkan" in line):
                    ignored_lines.append(line.strip()[:200])
                if "vk_mul_mat_total\t" not in line:
                    continue
                total_mul_mat_lines += 1
                stage_lines[stage] += 1
                parts = line.rstrip("\n").split("vk_mul_mat_total\t", 1)[1].split("\t")
                if len(parts) < 6:
                    continue
                cnt = int(parts[0].split("=", 1)[1])
                ty = parts[3].split("*", 1)[0]
                kv = dict(x.split("=", 1) for x in (parts[4] + " " + parts[5]).split() if "=" in x)
                m_val = int(kv.get("M", "0"))
                n_val = int(kv.get("N", "0"))
                k_val = int(kv.get("K", "0"))
                path_val = kv.get("path", "")
                fused = int(kv.get("fused", "0"))
                records.append((stage, ty, m_val, n_val, k_val, fused, path_val, cnt))
                if fused > 0:
                    fused_by_shape[f"{ty}:M={m_val}:N={n_val}:K={k_val}:{path_val}:fused={fused}"] += cnt

    if ignored_lines:
        failures.append({"reason": "ignored switch warning(s) in log", "samples": ignored_lines[:5]})

    # Require non-empty log lines from EVERY requested stage
    if has_stage_tags:
        for st in requested_stages:
            if stage_files_present.get(st, 0) == 0:
                failures.append({"reason": f"no pipeline log provided/present for requested stage {st}"})
            elif stage_lines.get(st, 0) == 0:
                failures.append({"reason": f"zero vk_mul_mat_total lines in pipeline log for requested stage {st}"})
    elif expect_rules and total_mul_mat_lines == 0:
        failures.append({"reason": "expected pipeline rules specified but zero vk_mul_mat_total lines found in logs"})

    # Check EVERY observed product (fused AND unfused) against matching shape/row/type rules
    unexpected_dispatches = defaultdict(int)
    for stage, ty, m_val, n_val, k_val, fused, path_val, cnt in records:
        if cnt <= 0:
            continue
        matching = [r for r in expect_rules if rule_matches(r, ty, n_val, m_val, k_val)]
        if not matching:
            continue
        allowed_paths = {r["path"] for r in matching}
        if path_val not in allowed_paths:
            key = f"{stage}:{ty}:M={m_val}:N={n_val}:K={k_val}:fused={fused}:got={path_val}:want={'|'.join(sorted(allowed_paths))}"
            unexpected_dispatches[key] += cnt

    for k, cval in sorted(unexpected_dispatches.items()):
        failures.append({"reason": f"unexpected path dispatch ({k}, count={cval})"})

    # Verify every expected row count actually ran on its expected path
    rule_results = []
    for r in expect_rules:
        r_ok = True
        exp_counts = defaultdict(int)
        exp_counts_by_stage = defaultdict(lambda: defaultdict(int))
        for stage, ty, m_val, n_val, k_val, fused, path_val, cnt in records:
            if path_val == r["path"] and rule_matches(r, ty, n_val, m_val, k_val):
                exp_counts[f"{ty}:N={n_val}"] += cnt
                exp_counts_by_stage[stage][f"{ty}:N={n_val}"] += cnt

        # Single-product stage covers EVERY N in 1..17 for both q4_K and bf16
        if "single_product" in requested_stages:
            st_key = "single_product" if has_stage_tags else "all"
            st_map = exp_counts_by_stage[st_key] if has_stage_tags else exp_counts
            for ty in r["types"]:
                for n_val in range(r["lo"], r["hi"] + 1):
                    if st_map.get(f"{ty}:N={n_val}", 0) == 0:
                        r_ok = False
                        failures.append({
                            "reason": f"single_product expected path={r['path']} count==0 for {ty} N={n_val} (M={r['m_lo']}..{r['m_hi']}, K={r['k_lo']}..{r['k_hi']})"
                        })

        # Whole-model stage covers every evaluated ub in whole_ubs_checked for q4_K shapes present in target model
        # Target model q4_K shapes span M in [256, 202048] and K in [4096, 19968].
        if "whole_model" in requested_stages and "q4_K" in r["types"]:
            m_overlaps_model = (r["m_lo"] is None or r["m_lo"] <= 202048) and (r["m_hi"] is None or r["m_hi"] >= 256)
            k_overlaps_model = (r["k_lo"] is None or r["k_lo"] <= 19968) and (r["k_hi"] is None or r["k_hi"] >= 4096)
            if m_overlaps_model and k_overlaps_model:
                st_map = exp_counts_by_stage["whole_model"] if has_stage_tags else exp_counts
                for ub in whole_ubs_checked:
                    if r["lo"] <= ub <= r["hi"]:
                        if st_map.get(f"q4_K:N={ub}", 0) == 0:
                            r_ok = False
                            failures.append({
                                "reason": f"whole_model expected path={r['path']} count==0 for q4_K N={ub} (M={r['m_lo']}..{r['m_hi']}, K={r['k_lo']}..{r['k_hi']})"
                            })

        # If neither single_product nor whole_model ran (e.g. --only server), still require >0 total on expected path
        if "single_product" not in requested_stages and "whole_model" not in requested_stages:
            if sum(exp_counts.values()) == 0:
                r_ok = False
                failures.append({"reason": f"server expected path={r['path']} count==0 for rule {r}"})

        # Also fail rule if any unexpected dispatch hit this rule
        for stage, ty, m_val, n_val, k_val, fused, path_val, cnt in records:
            if cnt > 0 and rule_matches(r, ty, n_val, m_val, k_val) and path_val != r["path"]:
                r_ok = False
                break

        rule_results.append({
            "rule": r,
            "pass": r_ok,
            "expected_path_counts": dict(sorted(exp_counts.items())),
        })

    # If server was requested alongside other stages and expect_rules is non-empty, ensure server hit at least one rule
    if "server" in requested_stages and has_stage_tags and expect_rules:
        srv_hits = sum(
            cnt for stage, ty, m_val, n_val, k_val, fused, path_val, cnt in records
            if stage == "server" and any(r["path"] == path_val and rule_matches(r, ty, n_val, m_val, k_val) for r in expect_rules)
        )
        if srv_hits == 0:
            failures.append({"reason": "server stage had zero dispatches matching any --expect rule"})

    return {
        "pass": len(failures) == 0,
        "logs_scanned": sum(stage_files_present.values()),
        "stage_log_lines": dict(stage_lines),
        "total_mul_mat_total_lines": total_mul_mat_lines,
        "ignored_warnings": len(ignored_lines),
        "rules": rule_results,
        "unexpected_dispatches": dict(sorted(unexpected_dispatches.items())),
        "fused_by_shape_count": len(fused_by_shape),
        "failure_count": len(failures),
        "failures": failures[:30],
    }


def eval_single(tol: dict, data: dict, expected_run_id: str, stock_single: dict,
                require_bitwise: bool, expect_narrow_exact: bool, expect_width_exact: bool,
                expect_rules: list, expected_vk_env: dict) -> dict:
    failures = []
    manifest = tol["expected_manifest"]["single_cases"]
    limits_map = tol["single_product"]["per_case_path"]
    base = tol["baseline"]

    bf16_vec_ns = set()
    for rule in (expect_rules or []):
        if "bf16" in rule.get("types", []) and rule.get("path") in ("vec", "vec_split"):
            for rn in range(rule["lo"], rule["hi"] + 1):
                bf16_vec_ns.add(rn)

    if expected_run_id and data.get("run_id") != expected_run_id:
        failures.append({"reason": f"run_id mismatch ({data.get('run_id')} != {expected_run_id})"})
    if data.get("device") != base["device"]:
        failures.append({"reason": f"device mismatch ({data.get('device')} != {base['device']})"})
    if data.get("fault_mode", "none") != "none" or data.get("corrupt_injected", False):
        failures.append({"reason": f"fault/corruption active in single_product ({data.get('fault_mode')})"})

    prov = data.get("provenance") or {}
    if base.get("model_gguf_fingerprint") and prov.get("model_gguf_fingerprint") != base["model_gguf_fingerprint"]:
        failures.append({"reason": "model_gguf_fingerprint mismatch"})
    if base.get("drafter_gguf_fingerprint") and prov.get("drafter_gguf_fingerprint") != base["drafter_gguf_fingerprint"]:
        failures.append({"reason": "drafter_gguf_fingerprint mismatch"})
    got_env = {k: v for k, v in (prov.get("vk_env") or {}).items() if k != "GGML_VK_LOG_MUL_MAT"}
    if got_env != expected_vk_env:
        failures.append({"reason": f"single_product vk_env mismatch ({got_env} != {expected_vk_env})"})

    # Build mandatory stock hash lookup
    stock_hashes = {}
    if stock_single is not None:
        for c in stock_single.get("cases", []):
            for r in c.get("rows", []):
                stock_hashes[(c["name"], c["kind"], r["n"])] = r.get("output_hash")
    elif require_bitwise:
        failures.append({"reason": "require_bitwise set but stock_single file missing"})

    cases_by_key = {}
    for c in data.get("cases", []):
        cases_by_key[(c.get("name"), c.get("kind"))] = c

    expected_keys = {(m["name"], m["kind"]) for m in manifest}
    got_keys = set(cases_by_key.keys())
    missing_cases = sorted(expected_keys - got_keys)
    extra_cases = sorted(got_keys - expected_keys)
    if missing_cases:
        failures.append({"reason": f"missing {len(missing_cases)} expected single-product cases", "samples": missing_cases[:10]})
    if extra_cases:
        failures.append({"reason": f"unexpected {len(extra_cases)} extra single-product cases", "samples": extra_cases[:10]})

    expected_total_rows = sum(len(m["rows"]) for m in manifest)
    checked_rows = 0
    bitwise_compared = 0
    bitwise_mismatches = 0
    max_narrow_diff_count = 0
    max_narrow_ulp = 0
    narrow_diff_cases = 0
    max_w17_diff_count = 0
    max_w17_ulp = 0
    w17_diff_cases = 0
    total_q4k_blocks = 0
    total_q4k_nonuniform_blocks = 0

    for m in manifest:
        c = cases_by_key.get((m["name"], m["kind"]))
        if c is None:
            continue
        if c.get("type") != m["type"] or c.get("M") != m["M"] or c.get("K") != m["K"]:
            failures.append({"case": m["name"], "kind": m["kind"], "reason": "shape/type mismatch vs manifest"})
            continue
        if c.get("input_corrupted_bytes", 0) > 0:
            failures.append({"case": m["name"], "kind": m["kind"], "reason": f"input buffer corrupted ({c['input_corrupted_bytes']} bytes)"})
        if m["type"] == "q4_K":
            total_q4k_blocks += int(c.get("total_blocks", 0))
            total_q4k_nonuniform_blocks += int(c.get("nonuniform_blocks", 0))

        rows_by_n = {r.get("n"): r for r in c.get("rows", [])}
        if sorted(rows_by_n.keys()) != m["rows"]:
            failures.append({"case": m["name"], "kind": m["kind"], "reason": f"row set mismatch (got {len(rows_by_n)}, expected {len(m['rows'])})"})
            continue

        case_key = f"{m['name']}:{m['kind']}"
        case_lims = limits_map.get(case_key, {})

        for n in m["rows"]:
            r = rows_by_n[n]
            checked_rows += 1
            if (r.get("nan_count", 1) > 0 or r.get("inf_count", 1) > 0 or
                r.get("unwritten_count", 1) > 0 or r.get("guard_corrupted_bytes", 1) > 0):
                failures.append({
                    "case": m["name"], "kind": m["kind"], "n": n,
                    "reason": f"integrity fault (nan={r.get('nan_count')}, inf={r.get('inf_count')}, unwritten={r.get('unwritten_count')}, guard_bytes={r.get('guard_corrupted_bytes')})",
                })
                continue

            if stock_single is not None:
                sh = stock_hashes.get((m["name"], m["kind"], n))
                if sh is None:
                    failures.append({"case": m["name"], "kind": m["kind"], "n": n, "reason": "missing stock hash entry"})
                else:
                    bitwise_compared += 1
                    if r.get("output_hash") != sh:
                        bitwise_mismatches += 1
                        if require_bitwise:
                            failures.append({"case": m["name"], "kind": m["kind"], "n": n, "metric": "output_hash", "value": r.get("output_hash"), "expected": sh})

            # Within-run narrow column comparison for N >= 9
            if n >= 9 and r.get("has_vs_narrow", False):
                dc = r.get("vs_narrow_diff_count", 0)
                ulp = r.get("vs_narrow_max_ulp", 0)
                if dc > max_narrow_diff_count:
                    max_narrow_diff_count = dc
                if ulp > max_narrow_ulp:
                    max_narrow_ulp = ulp
                if dc > 0:
                    narrow_diff_cases += 1
                    if expect_narrow_exact:
                        failures.append({
                            "case": m["name"], "kind": m["kind"], "n": n,
                            "metric": "vs_narrow_diff_count", "value": dc, "max_ulp": ulp, "limit": 0,
                        })

            # Width invariance: N=9..16 columns compared against N=17 from the same run
            if 9 <= n <= 16 and r.get("has_vs_w17", False):
                dc17 = r.get("vs_w17_diff_count", 0)
                ulp17 = r.get("vs_w17_max_ulp", 0)
                if dc17 > max_w17_diff_count:
                    max_w17_diff_count = dc17
                if ulp17 > max_w17_ulp:
                    max_w17_ulp = ulp17
                if dc17 > 0:
                    w17_diff_cases += 1
                    if expect_width_exact:
                        failures.append({
                            "case": m["name"], "kind": m["kind"], "n": n,
                            "metric": "vs_w17_diff_count", "value": dc17, "max_ulp": ulp17, "limit": 0,
                        })

            # Exact power-of-two case: ZERO tolerance against both FP64 and quant references
            if m["kind"] == "exact_pow2":
                if not (le_ok(r.get("max_abs_err_f64"), 0.0) and le_ok(r.get("max_abs_err_quant"), 0.0)):
                    failures.append({
                        "case": m["name"], "kind": m["kind"], "n": n, "metric": "exact_pow2_zero",
                        "max_abs_err_f64": r.get("max_abs_err_f64"),
                        "max_abs_err_quant": r.get("max_abs_err_quant"),
                        "limit": 0.0,
                    })
                continue

            if m["type"] == "q4_K":
                bname = "fp32_dequant" if (n == 1 and m["K"] < 2048) else "q8_1"
            else:
                bname = "vec_f32" if (n <= 8 or n in bf16_vec_ns) else "mat_bf16"
            lim = case_lims.get(bname)
            if not lim:
                failures.append({"case": m["name"], "kind": m["kind"], "n": n, "reason": f"missing tolerance bucket {bname}"})
                continue

            if not le_ok(r.get("max_abs_err_f64"), lim["limit_max_abs_err_f64"]):
                failures.append({"case": m["name"], "kind": m["kind"], "n": n, "metric": "max_abs_err_f64", "value": r.get("max_abs_err_f64"), "limit": lim["limit_max_abs_err_f64"]})
            if not le_ok(r.get("rms_err_f64"), lim["limit_rms_err_f64"]):
                failures.append({"case": m["name"], "kind": m["kind"], "n": n, "metric": "rms_err_f64", "value": r.get("rms_err_f64"), "limit": lim["limit_rms_err_f64"]})
            if bname != "fp32_dequant":
                if not le_ok(r.get("max_abs_err_quant"), lim["limit_max_abs_err_quant"]):
                    failures.append({"case": m["name"], "kind": m["kind"], "n": n, "metric": "max_abs_err_quant", "value": r.get("max_abs_err_quant"), "rel": r.get("rel_max_err_quant"), "limit": lim["limit_max_abs_err_quant"]})
                if not le_ok(r.get("rms_err_quant"), lim["limit_rms_err_quant"]):
                    failures.append({"case": m["name"], "kind": m["kind"], "n": n, "metric": "rms_err_quant", "value": r.get("rms_err_quant"), "rel": r.get("rel_rms_err_quant"), "limit": lim["limit_rms_err_quant"]})

    if checked_rows != expected_total_rows:
        failures.append({"reason": f"checked row count {checked_rows} != expected {expected_total_rows}"})
    if require_bitwise and bitwise_compared != expected_total_rows:
        failures.append({"reason": f"bitwise compared count {bitwise_compared} != expected {expected_total_rows}"})

    return {
        "pass": len(failures) == 0,
        "cases_checked": len(cases_by_key),
        "row_products_checked": checked_rows,
        "expected_row_products": expected_total_rows,
        "q4k_blocks_tested": total_q4k_blocks,
        "q4k_nonuniform_blocks_tested": total_q4k_nonuniform_blocks,
        "bitwise_compared": bitwise_compared,
        "bitwise_mismatches": bitwise_mismatches,
        "bitwise_equal_to_stock": (bitwise_compared == expected_total_rows and bitwise_mismatches == 0),
        "vs_narrow_n9_17": {
            "max_diff_count": max_narrow_diff_count,
            "max_ulp": max_narrow_ulp,
            "products_with_diff": narrow_diff_cases,
            "expect_exact": expect_narrow_exact,
        },
        "vs_w17_n9_16": {
            "max_diff_count": max_w17_diff_count,
            "max_ulp": max_w17_ulp,
            "products_with_diff": w17_diff_cases,
            "expect_exact": expect_width_exact,
        },
        "fault_mode": data.get("fault_mode", "none"),
        "corrupt_injected": data.get("corrupt_injected", False),
        "failure_count": len(failures),
        "failures": failures[:30],
    }


def eval_whole(tol: dict, data: dict, expected_run_id: str, require_bitwise: bool,
               allow_partial: bool, expected_vk_env: dict) -> dict:
    man = tol["expected_manifest"]
    base = tol["baseline"]
    vr_lim = tol["whole_model"]["vs_ref"]
    vs_ref_info = tol["whole_model"]["vs_stock_same_ub"]
    failures = []
    summary = []

    if expected_run_id and data.get("run_id") != expected_run_id:
        failures.append({"ub": -1, "reasons": [f"run_id mismatch ({data.get('run_id')} != {expected_run_id})"]})
    if data.get("device") != base["device"]:
        failures.append({"ub": -1, "reasons": [f"device mismatch ({data.get('device')} != {base['device']})"]})
    if data.get("fault_mode", "none") != "none" or data.get("corrupt_injected", False):
        failures.append({"ub": -1, "reasons": [f"fault/corruption active in whole_model ({data.get('fault_mode')})"]})
    if data.get("ref_logits_sha256") != base["ref_logits_sha256"]:
        failures.append({"ub": -1, "reasons": ["ref_logits_sha256 mismatch vs frozen tolerance baseline"]})
    if data.get("n_tokens_ref") != man["whole_n_tokens_ref"] or data.get("n_vocab") != man["whole_n_vocab"] or data.get("ub_ref") != man["whole_ub_ref"]:
        failures.append({"ub": -1, "reasons": ["reference header dimensions mismatch vs manifest"]})
    prov = data.get("provenance") or {}
    if base.get("model_gguf_fingerprint") and prov.get("model_gguf_fingerprint") != base["model_gguf_fingerprint"]:
        failures.append({"ub": -1, "reasons": ["model_gguf_fingerprint mismatch"]})
    got_env = {k: v for k, v in (prov.get("vk_env") or {}).items() if k != "GGML_VK_LOG_MUL_MAT"}
    if got_env != expected_vk_env:
        failures.append({"ub": -1, "reasons": [f"whole_model vk_env mismatch ({got_env} != {expected_vk_env})"]})

    expected_ub_map = {x["ub"]: x["n_eval"] for x in man["whole_ubs"]}
    expected_sections = set(man["whole_sections"])
    results_list = data.get("results", [])
    if not results_list:
        failures.append({"ub": -1, "reasons": ["empty whole-model results list"]})

    seen_ubs = set()
    is_partial = False
    v2_vs_stock_exceeded = []

    for entry in results_list:
        ub = entry.get("ub")
        seen_ubs.add(ub)
        ub_fail = []
        if ub not in expected_ub_map:
            ub_fail.append(f"unexpected ub={ub}")
        elif entry.get("n_eval") != expected_ub_map[ub]:
            ub_fail.append(f"n_eval {entry.get('n_eval')} != expected {expected_ub_map[ub]}")

        r = entry.get("vs_ref")
        if not isinstance(r, dict):
            ub_fail.append("missing vs_ref block")
        else:
            if r.get("nan_count", 1) > 0 or r.get("inf_count", 1) > 0:
                ub_fail.append(f"vs_ref non-finite outputs (nan={r.get('nan_count')}, inf={r.get('inf_count')})")
            if r.get("mean_kl") == 0.0:
                ub_fail.append("vs_ref mean_kl == 0.0 (reference flags likely leaked into candidate env)")
            for field, lim_k in (
                ("mean_kl", "limit_mean_kl"),
                ("p99_kl", "limit_p99_kl"),
                ("worst_kl", "limit_worst_kl"),
                ("top20_p99_logit_err", "limit_top20_p99_logit_err"),
                ("top20_max_logit_err", "limit_top20_max_logit_err"),
                ("max_logit_err", "limit_max_logit_err"),
                ("changed_greedy_count", "limit_changed_greedy_count"),
                ("max_changed_base_margin", "limit_max_changed_ref_margin"),
            ):
                if not le_ok(r.get(field), vr_lim[lim_k]):
                    ub_fail.append(f"vs_ref {field}={r.get(field)} exceeds {vr_lim[lim_k]}")

            got_secs = {sec.get("name"): sec for sec in r.get("per_section", [])}
            if set(got_secs.keys()) != expected_sections:
                ub_fail.append(f"vs_ref sections {sorted(got_secs.keys())} != expected {sorted(expected_sections)}")
            for sn in sorted(expected_sections):
                sec = got_secs.get(sn)
                sl = vr_lim["per_section"].get(sn)
                if not sec or not sl:
                    ub_fail.append(f"missing section {sn}")
                    continue
                for sf, lk in (
                    ("mean_kl", "limit_mean_kl"), ("p99_kl", "limit_p99_kl"), ("worst_kl", "limit_worst_kl"),
                    ("top20_p99_logit_err", "limit_top20_p99_logit_err"), ("top20_max_logit_err", "limit_top20_max_logit_err"),
                ):
                    if not le_ok(sec.get(sf), sl[lk]):
                        ub_fail.append(f"vs_ref sec[{sn}] {sf}={sec.get(sf)} exceeds {sl[lk]}")

        # Vs_stock data is MANDATORY (and bitwise gate when --require-bitwise),
        # but for patched runs vs_stock metrics are REPORTED ONLY (not a pass/fail gate).
        s = entry.get("vs_stock")
        vs_stock_row = None
        if not isinstance(s, dict):
            ub_fail.append("missing mandatory vs_stock comparison")
        else:
            exp_stock_sha = base.get("stock_ub_sha256", {}).get(str(ub))
            if exp_stock_sha and entry.get("stock_dump_sha256") != exp_stock_sha:
                ub_fail.append("stock_dump_sha256 mismatch vs frozen tolerance baseline")
            if s.get("nan_count", 0) > 0 or s.get("inf_count", 0) > 0:
                ub_fail.append(f"vs_stock non-finite outputs (nan={s.get('nan_count')}, inf={s.get('inf_count')})")
            if require_bitwise and not s.get("bitwise_equal", False):
                ub_fail.append(f"vs_stock NOT bitwise equal (max_logit_err={s.get('max_logit_err')})")

            # Diagnostic only: check whether v2 stock(8 vs 16) thresholds would have been exceeded
            ub_v2_diag = []
            for field, lim_k in (
                ("mean_kl", "limit_mean_kl"),
                ("p99_kl", "limit_p99_kl"),
                ("worst_kl", "limit_worst_kl"),
                ("top20_p99_logit_err", "limit_top20_p99_logit_err"),
                ("top20_max_logit_err", "limit_top20_max_logit_err"),
                ("max_logit_err", "limit_max_logit_err"),
                ("changed_greedy_count", "limit_changed_greedy_count"),
                ("max_changed_base_margin", "limit_max_changed_stock_margin"),
            ):
                if lim_k in vs_ref_info and not le_ok(s.get(field), vs_ref_info[lim_k]):
                    ub_v2_diag.append(f"{field}={s.get(field)}>{vs_ref_info[lim_k]}")
            got_s_secs = {sec.get("name"): sec for sec in s.get("per_section", [])}
            for sn in sorted(expected_sections):
                sec = got_s_secs.get(sn)
                sl = (vs_ref_info.get("per_section") or {}).get(sn)
                if sec and sl:
                    for sf, lk in (("mean_kl", "limit_mean_kl"), ("p99_kl", "limit_p99_kl"), ("worst_kl", "limit_worst_kl")):
                        if lk in sl and not le_ok(sec.get(sf), sl[lk]):
                            ub_v2_diag.append(f"sec[{sn}].{sf}={sec.get(sf)}>{sl[lk]}")
            if ub_v2_diag:
                v2_vs_stock_exceeded.append({"ub": ub, "exceeded": ub_v2_diag})

            vs_stock_row = {
                "gate_mode": "bitwise_gate" if require_bitwise else "reported_only",
                "bitwise_equal": s.get("bitwise_equal"),
                "mean_kl": s.get("mean_kl"), "p99_kl": s.get("p99_kl"), "worst_kl": s.get("worst_kl"),
                "top20_p99_logit_err": s.get("top20_p99_logit_err"),
                "top20_max_logit_err": s.get("top20_max_logit_err"),
                "max_logit_err": s.get("max_logit_err"),
                "changed_greedy_count": s.get("changed_greedy_count"),
                "max_changed_stock_margin": s.get("max_changed_base_margin"),
                "v2_stock_8_vs_16_exceeded": ub_v2_diag,
            }

        if ub_fail:
            failures.append({"ub": ub, "reasons": ub_fail})
        summary.append({
            "ub": ub,
            "n_eval": entry.get("n_eval"),
            "logits_sha256": entry.get("logits_sha256", ""),
            "vs_ref": None if not isinstance(r, dict) else {
                "mean_kl": r.get("mean_kl"), "p99_kl": r.get("p99_kl"), "worst_kl": r.get("worst_kl"),
                "top20_p99_logit_err": r.get("top20_p99_logit_err"), "top20_max_logit_err": r.get("top20_max_logit_err"),
                "max_logit_err": r.get("max_logit_err"), "changed_greedy_count": r.get("changed_greedy_count"),
                "max_changed_ref_margin": r.get("max_changed_base_margin"),
            },
            "vs_stock": vs_stock_row,
            "pass": len(ub_fail) == 0,
        })

    missing_ubs = sorted(set(expected_ub_map.keys()) - seen_ubs)
    if missing_ubs:
        is_partial = True
        if not allow_partial:
            failures.append({"ub": -1, "reasons": [f"missing expected ubs: {missing_ubs}"]})

    return {
        "pass": len(failures) == 0,
        "partial": is_partial,
        "fault_mode": data.get("fault_mode", "none"),
        "corrupt_injected": data.get("corrupt_injected", False),
        "require_bitwise": require_bitwise,
        "vs_stock_gate_mode": "bitwise_gate" if require_bitwise else "reported_only",
        "vs_stock_v2_diagnostic_would_pass": len(v2_vs_stock_exceeded) == 0,
        "stock_vec_vs_mat_reference": vs_ref_info.get("stock_mat_vs_vec_16pairs_worst", {}),
        "ubs_checked": sorted(seen_ubs),
        "per_ub": summary,
        "failure_count": len(failures),
        "failures": failures,
    }


def eval_server(tol: dict, data: dict, expected_run_id: str, expected_vk_env: dict) -> dict:
    req = tol["server"]["require_pass"]
    failures = []
    if expected_run_id and data.get("run_id") != expected_run_id:
        failures.append({"check": "run_id", "detail": f"mismatch ({data.get('run_id')} != {expected_run_id})"})
    if data.get("corrupt_injected", False):
        failures.append({"check": "corrupt_injected", "detail": "corruption injected in server_check"})
    prov = data.get("provenance") or {}
    got_env = {k: v for k, v in (prov.get("candidate_env") or {}).items()
               if k.startswith("GGML_VK_") and k != "GGML_VK_LOG_MUL_MAT"}
    if got_env != expected_vk_env:
        failures.append({"check": "vk_env", "detail": f"server candidate_env mismatch ({got_env} != {expected_vk_env})"})
    pdate = data.get("prompt_date")
    obs_dates = data.get("observed_prompt_dates")
    if not pdate or not isinstance(obs_dates, dict) or not obs_dates:
        failures.append({"check": "prompt_date", "detail": "missing pinned prompt_date or observed_prompt_dates"})
    else:
        bad_dates = {k: v for k, v in obs_dates.items() if v != pdate}
        if bad_dates or not data.get("prompt_dates_consistent", False):
            failures.append({"check": "prompt_date", "detail": f"expected {pdate!r}, mismatches={bad_dates}"})
    druns = (data.get("drafts_6_and_15") or {}).get("runs") or []
    for dr in druns:
        if dr.get("compared_switch_off_vs_on") and not dr.get("prompt_dates_match", False):
            failures.append({"check": "prompt_date_baseline_vs_candidate", "detail": dr})
    for name in req:
        sub = data.get(name)
        if not isinstance(sub, dict) or not sub.get("pass", False):
            failures.append({"check": name, "detail": sub})
    return {
        "pass": len(failures) == 0 and bool(data.get("pass", False)),
        "prompt_date": pdate or "",
        "observed_prompt_dates": obs_dates if isinstance(obs_dates, dict) else {},
        "corrupt_injected": data.get("corrupt_injected", False),
        "failure_count": len(failures),
        "failures": failures,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tolerances", required=True)
    ap.add_argument("--run-id", default="")
    ap.add_argument("--requested-stages", default="single_product,whole_model,server")
    ap.add_argument("--single", default="")
    ap.add_argument("--stock-single", default="")
    ap.add_argument("--whole", default="")
    ap.add_argument("--server", default="")
    ap.add_argument("--pipeline-logs", default="", help="Comma-separated [stage:]path logs for the path check")
    ap.add_argument("--expect", default="", help="Expected path rules: path:lo-hi:types[:M=lo-hi][:K=lo-hi];...")
    ap.add_argument("--expect-narrow-exact", action="store_true", help="Require vs_narrow_diff_count == 0 for N=9..17")
    ap.add_argument("--expect-width-exact", action="store_true", help="Require vs_w17_diff_count == 0 for N=9..16 vs N=17")
    ap.add_argument("--require-bitwise", action="store_true")
    ap.add_argument("--allow-partial", action="store_true", help="Emit PARTIAL instead of FAIL on omitted stages/ubs")
    ap.add_argument("--bin-name", default="")
    ap.add_argument("--env-settings", default="")
    ap.add_argument("--out", default="-")
    args = ap.parse_args()

    tol = json.load(open(args.tolerances))
    tol_sha = sha256_file(args.tolerances)
    requested = [s.strip() for s in args.requested_stages.split(",") if s.strip()]
    all_required = tol["expected_manifest"]["stages"]
    expected_vk_env = parse_env_settings(args.env_settings)
    expect_rules = parse_expect_specs(args.expect)

    stock_single = None
    if args.stock_single:
        if not os.path.isfile(args.stock_single):
            sys.exit(f"ERROR: --stock-single file does not exist: {os.path.basename(args.stock_single)}")
        stock_single = json.load(open(args.stock_single))

    verdict = {
        "schema_version": tol.get("schema_version", 2),
        "run_id": args.run_id,
        "bin_name": os.path.basename(args.bin_name) if args.bin_name else "",
        "env_settings": args.env_settings,
        "tested_libggml_vulkan_sha256": "",
        "tested_libllama_sha256": "",
        "tolerances_file": os.path.basename(args.tolerances),
        "tolerances_sha256": tol_sha,
        "requested_stages": requested,
        "require_bitwise": args.require_bitwise,
        "checks": {},
    }

    stage_passes = []
    stage_vk_hashes = {}
    stage_llama_hashes = {}
    whole_ubs_checked = []

    if "single_product" in requested:
        if not args.single or not os.path.isfile(args.single):
            verdict["checks"]["single_product"] = {"pass": False, "failure_count": 1, "failures": [{"reason": "single_product output file missing"}]}
            stage_passes.append(False)
        else:
            sdata = json.load(open(args.single))
            sprov = sdata.get("provenance") or {}
            stage_vk_hashes["single_product"] = sprov.get("libggml_vulkan_sha256", "")
            stage_llama_hashes["single_product"] = sprov.get("libllama_sha256", "")
            res = eval_single(
                tol, sdata, args.run_id, stock_single,
                args.require_bitwise, args.expect_narrow_exact, args.expect_width_exact,
                expect_rules, expected_vk_env
            )
            verdict["checks"]["single_product"] = res
            stage_passes.append(res["pass"])

    if "whole_model" in requested:
        if not args.whole or not os.path.isfile(args.whole):
            verdict["checks"]["whole_model"] = {"pass": False, "failure_count": 1, "failures": [{"reason": "whole_model output file missing"}]}
            stage_passes.append(False)
        else:
            wdata = json.load(open(args.whole))
            wprov = wdata.get("provenance") or {}
            stage_vk_hashes["whole_model"] = wprov.get("libggml_vulkan_sha256", "")
            stage_llama_hashes["whole_model"] = wprov.get("libllama_sha256", "")
            res = eval_whole(tol, wdata, args.run_id, args.require_bitwise, args.allow_partial, expected_vk_env)
            whole_ubs_checked = res.get("ubs_checked", [])
            verdict["checks"]["whole_model"] = res
            stage_passes.append(res["pass"])

    if "server" in requested:
        if not args.server or not os.path.isfile(args.server):
            verdict["checks"]["server"] = {"pass": False, "failure_count": 1, "failures": [{"reason": "server output file missing"}]}
            stage_passes.append(False)
        else:
            srvdata = json.load(open(args.server))
            srvprov = srvdata.get("provenance") or {}
            stage_vk_hashes["server"] = srvprov.get("libggml_vulkan_sha256", "")
            stage_llama_hashes["server"] = srvprov.get("libllama_sha256", "")
            res = eval_server(tol, srvdata, args.run_id, expected_vk_env)
            verdict["checks"]["server"] = res
            stage_passes.append(res["pass"])

    # Require all executed stages to report the same non-empty library SHA-256 hashes
    prov_failures = []
    vk_vals = {v for v in stage_vk_hashes.values() if v}
    ll_vals = {v for v in stage_llama_hashes.values() if v}
    if any(not v for v in stage_vk_hashes.values()):
        prov_failures.append({"reason": f"missing libggml_vulkan_sha256 in stage(s): {stage_vk_hashes}"})
    elif len(vk_vals) > 1:
        prov_failures.append({"reason": f"libggml_vulkan_sha256 differs across stages: {stage_vk_hashes}"})
    elif len(vk_vals) == 1:
        verdict["tested_libggml_vulkan_sha256"] = next(iter(vk_vals))
    if any(not v for v in stage_llama_hashes.values()):
        prov_failures.append({"reason": f"missing libllama_sha256 in stage(s): {stage_llama_hashes}"})
    elif len(ll_vals) > 1:
        prov_failures.append({"reason": f"libllama_sha256 differs across stages: {stage_llama_hashes}"})
    elif len(ll_vals) == 1:
        verdict["tested_libllama_sha256"] = next(iter(ll_vals))
    verdict["checks"]["provenance"] = {
        "pass": len(prov_failures) == 0,
        "stage_libggml_vulkan_sha256": stage_vk_hashes,
        "stage_libllama_sha256": stage_llama_hashes,
        "failure_count": len(prov_failures),
        "failures": prov_failures,
    }
    stage_passes.append(len(prov_failures) == 0)

    # Always evaluate pipeline logs when provided or when --expect is given
    tagged_logs = parse_tagged_logs(args.pipeline_logs)
    if tagged_logs or expect_rules:
        pres = eval_pipelines(tagged_logs, expect_rules, requested, whole_ubs_checked)
        verdict["checks"]["pipelines"] = pres
        stage_passes.append(pres["pass"])

    is_partial = (set(requested) != set(all_required)) or verdict["checks"].get("whole_model", {}).get("partial", False)
    if "single_product" in requested and stock_single is None:
        stage_passes.append(False)
        verdict["checks"]["single_product"]["pass"] = False
        verdict["checks"]["single_product"]["failures"].append({"reason": "stock_single mandatory for PASS"})

    all_ok = bool(stage_passes) and all(stage_passes)
    if not all_ok:
        verdict["pass"] = False
        verdict["status"] = "FAIL"
    elif is_partial:
        verdict["pass"] = False
        verdict["status"] = "PARTIAL"
    else:
        verdict["pass"] = True
        verdict["status"] = "PASS"

    js = json.dumps(verdict, indent=2) + "\n"
    if args.out == "-":
        sys.stdout.write(js)
        sys.stdout.flush()
    else:
        with open(args.out, "w") as f:
            f.write(js)
            f.flush()
    sys.exit(0 if verdict["status"] in ("PASS", "PARTIAL") and all_ok else 1)


if __name__ == "__main__":
    main()
