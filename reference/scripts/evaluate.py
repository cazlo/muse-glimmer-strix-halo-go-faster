#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Evaluate single-product, whole-model, server, and pipeline logs against frozen tolerances.

Supports both:
  - Vulkan schema_version=2 (reference/tolerances.json)
  - HIP schema="hip-1" (reference/hip/tolerances-hip.json, unchanged)

Gates enforced:
  - single_product: per-(case, kind, path) limits, exact zero error on exact_pow2, 0 NaN/Inf/unwritten/guard/input
    faults, optional --expect-narrow-exact and --expect-width-exact (N=9..16 vs N=17, 0 ULP).
  - whole_model vs_ref: frozen limits unchanged (overall + per-section + top-20 + greedy flips).
  - whole_model vs_stock: hard gate ONLY when --require-bitwise is set (switches off); otherwise
    REPORTED (for HIP, also compares logits_sha256 against stock_per_row_count in tolerances-hip.json).
  - server: pinned prompt_date consistency + all 6 server subchecks.
  - Pipelines (Vulkan): requires non-empty logs from every requested stage, every expected row
    count observed, zero 'ignored:' warnings, shape-aware M/K routing rules, and fails on ANY
    unexpected path (including fused products falling back to stock path).
  - HIP stats: when GGML_HIP_GLIMMER_Q4K=1 or --expect includes glimmer_q4k, verifies
    ggml_glimmer_q4k_stats lines report dispatched > 0.
  - Provenance: records tested backend & libllama.so SHA-256 in verdict,
    requires all stages to match one library hash, rejects fault_mode != none, and verifies env.
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict


HIP_ENV_PREFIXES = (
    "GGML_VK_", "GGML_CUDA_", "GGML_HIP_", "HIP_", "HSA_", "AMD_", "ROC_", "GPU_", "DEBUG_"
)
HIP_IGNORED_LOG_ENV = {
    "GGML_VK_LOG_MUL_MAT",
    "GGML_HIP_GLIMMER_Q4K_STATS",
    "GGML_CUDA_GRAPH_DEBUG",
    "AMD_LOG_LEVEL",
}
HIP_WHOLE_METRICS = (
    "mean_kl", "p99_kl", "worst_kl",
    "top20_p99_logit_err", "top20_max_logit_err",
    "changed_greedy_count", "max_changed_base_margin",
)
DEFAULT_SERVER_CHECKS = (
    "drafts_6_and_15", "two_slots", "cancelled_request",
    "prompt_cache_reuse", "tool_call", "image_followed_by_text",
)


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


def parse_env_settings(env_str: str, backend: str = "vulkan") -> dict:
    """Extract backend-relevant key=val pairs from --env-settings (excluding logging-only switches)."""
    out = {}
    if not env_str or not env_str.strip():
        return out
    for tok in env_str.split():
        if "=" not in tok:
            raise ValueError(f"invalid env token without '=': {tok!r}")
        k, v = tok.split("=", 1)
        if backend == "hip":
            if any(k.startswith(p) for p in HIP_ENV_PREFIXES) and k not in HIP_IGNORED_LOG_ENV:
                out[k] = v
        else:
            if k.startswith("GGML_VK_") and k != "GGML_VK_LOG_MUL_MAT":
                out[k] = v
    return out


def filter_reported_env(raw_env: dict, backend: str) -> dict:
    if not isinstance(raw_env, dict):
        return {}
    if backend == "hip":
        return {
            k: v for k, v in raw_env.items()
            if any(k.startswith(p) for p in HIP_ENV_PREFIXES) and k not in HIP_IGNORED_LOG_ENV
        }
    return {k: v for k, v in raw_env.items() if k != "GGML_VK_LOG_MUL_MAT"}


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

    if has_stage_tags:
        for st in requested_stages:
            if stage_files_present.get(st, 0) == 0:
                failures.append({"reason": f"no pipeline log provided/present for requested stage {st}"})
            elif stage_lines.get(st, 0) == 0:
                failures.append({"reason": f"zero vk_mul_mat_total lines in pipeline log for requested stage {st}"})
    elif expect_rules and total_mul_mat_lines == 0:
        failures.append({"reason": "expected pipeline rules specified but zero vk_mul_mat_total lines found in logs"})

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

    rule_results = []
    for r in expect_rules:
        r_ok = True
        exp_counts = defaultdict(int)
        exp_counts_by_stage = defaultdict(lambda: defaultdict(int))
        for stage, ty, m_val, n_val, k_val, fused, path_val, cnt in records:
            if path_val == r["path"] and rule_matches(r, ty, n_val, m_val, k_val):
                exp_counts[f"{ty}:N={n_val}"] += cnt
                exp_counts_by_stage[stage][f"{ty}:N={n_val}"] += cnt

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

        if "single_product" not in requested_stages and "whole_model" not in requested_stages:
            if sum(exp_counts.values()) == 0:
                r_ok = False
                failures.append({"reason": f"server expected path={r['path']} count==0 for rule {r}"})

        for stage, ty, m_val, n_val, k_val, fused, path_val, cnt in records:
            if cnt > 0 and rule_matches(r, ty, n_val, m_val, k_val) and path_val != r["path"]:
                r_ok = False
                break

        rule_results.append({
            "rule": r,
            "pass": r_ok,
            "expected_path_counts": dict(sorted(exp_counts.items())),
        })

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


def eval_hip_stats(tagged_logs: list, expect_spec: str, expected_env: dict, requested_stages: list) -> dict:
    """Parse ggml_glimmer_q4k_stats and ggml_glimmer_q4k_shape lines from HIP stderr logs and verify dispatch when requested.

    Within a single process log, multiple backend teardowns emit cumulative snapshots; we keep only
    the final cumulative block per log file rather than summing duplicate snapshots.
    """
    failures = []
    stage_stats = defaultdict(list)
    stage_shapes = defaultdict(lambda: defaultdict(int))
    shape_counts = defaultdict(int)
    files_scanned = 0
    for stage, lp in tagged_logs:
        if not os.path.isfile(lp):
            failures.append({"reason": f"missing HIP log file for stage={stage}: {os.path.basename(lp)}"})
            continue
        files_scanned += 1
        last_kv = None
        last_shapes = {}
        with open(lp, errors="replace") as f:
            for line in f:
                if "ggml_glimmer_q4k_stats:" in line:
                    tail = line.split("ggml_glimmer_q4k_stats:", 1)[1].strip()
                    kv = {}
                    for tok in tail.split():
                        if "=" in tok:
                            k, v = tok.split("=", 1)
                            try:
                                kv[k] = int(v)
                            except ValueError:
                                pass
                    if kv:
                        last_kv = kv
                        last_shapes = {}
                elif "ggml_glimmer_q4k_shape:" in line and last_kv is not None:
                    tail = line.split("ggml_glimmer_q4k_shape:", 1)[1].strip()
                    kv = dict(tok.split("=", 1) for tok in tail.split() if "=" in tok)
                    if all(k in kv for k in ("M", "N", "K", "dispatched")):
                        try:
                            skey = f"M={int(kv['M'])}:N={int(kv['N'])}:K={int(kv['K'])}"
                            last_shapes[skey] = int(kv["dispatched"])
                        except ValueError:
                            pass
        if last_kv is not None:
            stage_stats[stage].append(last_kv)
            for skey, cnt in last_shapes.items():
                stage_shapes[stage][skey] += cnt
                shape_counts[skey] += cnt

    require_glimmer = (expected_env.get("GGML_HIP_GLIMMER_Q4K") == "1") or ("glimmer_q4k" in (expect_spec or ""))
    totals = defaultdict(int)
    for st, items in stage_stats.items():
        for kv in items:
            for k, v in kv.items():
                if k == "packed_bytes_peak":
                    totals[k] = max(totals[k], v)
                else:
                    totals[k] += v

    if require_glimmer:
        if not any(stage_stats.values()):
            failures.append({"reason": "GGML_HIP_GLIMMER_Q4K=1 / glimmer_q4k expected, but no ggml_glimmer_q4k_stats line found in logs"})
        elif totals.get("dispatched", 0) == 0:
            failures.append({"reason": f"GGML_HIP_GLIMMER_Q4K=1 / glimmer_q4k expected dispatched > 0, got 0 (stats={dict(totals)})"})
        for st in requested_stages:
            if st not in ("single_product", "whole_model", "server"):
                continue
            items = stage_stats.get(st) or []
            if not items:
                failures.append({"reason": f"stage {st} missing ggml_glimmer_q4k_stats evidence in logs"})
                continue
            st_disp = sum(x.get("dispatched", 0) for x in items)
            if st_disp == 0:
                failures.append({"reason": f"stage {st} reported ggml_glimmer_q4k_stats with dispatched == 0"})
            if not any(v > 0 for v in stage_shapes[st].values()):
                failures.append({"reason": f"stage {st} missing per-shape ggml_glimmer_q4k_shape evidence (dispatched > 0)"})

    return {
        "pass": len(failures) == 0,
        "require_glimmer_dispatch": require_glimmer,
        "logs_scanned": files_scanned,
        "stats_lines_found": sum(len(v) for v in stage_stats.values()),
        "totals": dict(totals),
        "shapes": dict(sorted(shape_counts.items())),
        "stage_shapes": {st: dict(sorted(sm.items())) for st, sm in stage_shapes.items()},
        "failure_count": len(failures),
        "failures": failures[:30],
    }


def eval_single_vulkan(tol: dict, data: dict, expected_run_id: str, stock_single: dict,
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
    got_env = filter_reported_env(prov.get("vk_env") or {}, "vulkan")
    if got_env != expected_vk_env:
        failures.append({"reason": f"single_product vk_env mismatch ({got_env} != {expected_vk_env})"})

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

            if m["kind"] == "exact_pow2":
                for em in ("max_abs_err_f64", "rms_err_f64", "max_abs_err_quant", "rms_err_quant"):
                    if not le_ok(r.get(em), 0.0):
                        failures.append({
                            "case": m["name"], "kind": m["kind"], "n": n, "metric": em,
                            "value": r.get(em), "limit": 0.0,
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


def eval_single_hip(tol: dict, data: dict, expected_run_id: str, stock_single: dict,
                    require_bitwise: bool, expect_narrow_exact: bool, expect_width_exact: bool,
                    expected_env: dict) -> dict:
    """Evaluate single_product JSON against hip-1 tolerances (reference/hip/tolerances-hip.json)."""
    failures = []
    base = tol["baseline"]
    per_case_path = tol["single_product"]["per_case_path"]

    # Build (name, kind) -> {n: (path, limit_dict)} directly from tolerances-hip.json
    expected_by_case = defaultdict(dict)
    for key, spec in per_case_path.items():
        name, kind, path_name = key.rsplit(":", 2)
        lim = spec["limit"]
        for n in spec["rows"]:
            expected_by_case[(name, kind)][int(n)] = (path_name, lim)

    if expected_run_id and data.get("run_id") != expected_run_id:
        failures.append({"reason": f"run_id mismatch ({data.get('run_id')} != {expected_run_id})"})
    if data.get("fault_mode", "none") != "none" or data.get("corrupt_injected", False):
        failures.append({"reason": f"fault/corruption active in single_product ({data.get('fault_mode')})"})

    prov = data.get("provenance") or {}
    if not data.get("device"):
        failures.append({"reason": "missing device in single_product"})
    if not base.get("model_gguf_sha256") or prov.get("model_gguf_sha256") != base["model_gguf_sha256"]:
        failures.append({"reason": f"model_gguf_sha256 missing or mismatch vs frozen HIP baseline ({prov.get('model_gguf_sha256')!r} != {base.get('model_gguf_sha256')!r})"})
    got_env = filter_reported_env(prov.get("vk_env") or {}, "hip")
    if got_env != expected_env:
        failures.append({"reason": f"single_product env mismatch ({got_env} != {expected_env})"})

    stock_hashes = {}
    if stock_single is not None:
        for c in stock_single.get("cases", []):
            for r in c.get("rows", []):
                sk = (c.get("name"), c.get("kind"), int(r.get("n", -1)))
                if sk in stock_hashes:
                    failures.append({"reason": f"duplicate row in stock_single: {sk}"})
                stock_hashes[sk] = r.get("output_hash")
    elif require_bitwise:
        failures.append({"reason": "require_bitwise set but stock_single file missing"})

    cases_by_key = {}
    for c in data.get("cases", []):
        ck = (c.get("name"), c.get("kind"))
        if ck in cases_by_key:
            failures.append({"case": c.get("name"), "kind": c.get("kind"), "reason": f"duplicate single-product case {ck}"})
        else:
            cases_by_key[ck] = c
    expected_keys = set(expected_by_case.keys())
    got_keys = set(cases_by_key.keys())
    missing_cases = sorted(expected_keys - got_keys)
    extra_cases = sorted(got_keys - expected_keys)
    if missing_cases:
        failures.append({"reason": f"missing {len(missing_cases)} expected single-product cases", "samples": missing_cases[:10]})
    if extra_cases:
        failures.append({"reason": f"unexpected {len(extra_cases)} extra single-product cases", "samples": extra_cases[:10]})

    expected_total_rows = sum(len(rmap) for rmap in expected_by_case.values())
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

    for (name, kind), row_map in sorted(expected_by_case.items()):
        c = cases_by_key.get((name, kind))
        if c is None:
            continue
        if c.get("input_corrupted_bytes", 0) > 0:
            failures.append({"case": name, "kind": kind, "reason": f"input buffer corrupted ({c['input_corrupted_bytes']} bytes)"})
        if c.get("type") == "q4_K":
            total_q4k_blocks += int(c.get("total_blocks", 0))
            total_q4k_nonuniform_blocks += int(c.get("nonuniform_blocks", 0))

        rows_by_n = {}
        dup_rows = []
        for r in c.get("rows", []):
            rn = int(r.get("n", -1))
            if rn in rows_by_n:
                dup_rows.append(rn)
            else:
                rows_by_n[rn] = r
        if dup_rows:
            failures.append({"case": name, "kind": kind, "reason": f"duplicate row n values: {sorted(set(dup_rows))}"})
        expected_ns = sorted(row_map.keys())
        if sorted(rows_by_n.keys()) != expected_ns:
            failures.append({"case": name, "kind": kind, "reason": f"row set mismatch (got {len(rows_by_n)}, expected {len(expected_ns)})"})
            continue

        for n in expected_ns:
            r = rows_by_n[n]
            path_name, lim = row_map[n]
            checked_rows += 1
            if (r.get("nan_count", 1) > 0 or r.get("inf_count", 1) > 0 or
                r.get("unwritten_count", 1) > 0 or r.get("guard_corrupted_bytes", 1) > 0):
                failures.append({
                    "case": name, "kind": kind, "n": n, "path": path_name,
                    "reason": f"integrity fault (nan={r.get('nan_count')}, inf={r.get('inf_count')}, unwritten={r.get('unwritten_count')}, guard_bytes={r.get('guard_corrupted_bytes')})",
                })
                continue

            if stock_single is not None:
                sh = stock_hashes.get((name, kind, n))
                if sh is None:
                    failures.append({"case": name, "kind": kind, "n": n, "reason": "missing stock hash entry"})
                else:
                    bitwise_compared += 1
                    if r.get("output_hash") != sh:
                        bitwise_mismatches += 1
                        if require_bitwise:
                            failures.append({"case": name, "kind": kind, "n": n, "metric": "output_hash", "value": r.get("output_hash"), "expected": sh})

            if n >= 9 and r.get("has_vs_narrow", False):
                dc = r.get("vs_narrow_diff_count", 0)
                ulp = r.get("vs_narrow_max_ulp", 0)
                max_narrow_diff_count = max(max_narrow_diff_count, dc)
                max_narrow_ulp = max(max_narrow_ulp, ulp)
                if dc > 0:
                    narrow_diff_cases += 1
                    if expect_narrow_exact:
                        failures.append({"case": name, "kind": kind, "n": n, "metric": "vs_narrow_diff_count", "value": dc, "max_ulp": ulp, "limit": 0})

            if 9 <= n <= 16 and r.get("has_vs_w17", False):
                dc17 = r.get("vs_w17_diff_count", 0)
                ulp17 = r.get("vs_w17_max_ulp", 0)
                max_w17_diff_count = max(max_w17_diff_count, dc17)
                max_w17_ulp = max(max_w17_ulp, ulp17)
                if dc17 > 0:
                    w17_diff_cases += 1
                    if expect_width_exact:
                        failures.append({"case": name, "kind": kind, "n": n, "metric": "vs_w17_diff_count", "value": dc17, "max_ulp": ulp17, "limit": 0})

            if kind == "exact_pow2":
                for metric in ("max_abs_err_f64", "rms_err_f64", "max_abs_err_quant", "rms_err_quant"):
                    if not le_ok(r.get(metric), 0.0):
                        failures.append({
                            "case": name, "kind": kind, "n": n, "path": path_name,
                            "metric": metric, "value": r.get(metric), "limit": 0.0,
                        })
                continue

            for metric in ("max_abs_err_f64", "rms_err_f64", "max_abs_err_quant", "rms_err_quant"):
                if not le_ok(r.get(metric), lim[metric]):
                    failures.append({
                        "case": name, "kind": kind, "n": n, "path": path_name,
                        "metric": metric, "value": r.get(metric), "limit": lim[metric],
                    })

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
        "bitwise_equal_to_stock": (bitwise_compared == expected_total_rows and bitwise_mismatches == 0) if stock_single is not None else None,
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


def eval_whole_vulkan(tol: dict, data: dict, expected_run_id: str, require_bitwise: bool,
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
    got_env = filter_reported_env(prov.get("vk_env") or {}, "vulkan")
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


def eval_whole_hip(tol: dict, data: dict, expected_run_id: str, require_bitwise: bool,
                   allow_partial: bool, expected_env: dict) -> dict:
    """Evaluate whole_model JSON against hip-1 tolerances (reference/hip/tolerances-hip.json)."""
    base = tol["baseline"]
    wm = tol["whole_model"]
    together_lim = wm["together"]["limit"]
    sec_lims = wm["per_section"]
    stock_by_ub = wm.get("stock_per_row_count") or {}
    expected_ubs = [int(u) for u in wm["row_counts"]]
    expected_sections = set(sec_lims.keys())
    failures = []
    summary = []

    if expected_run_id and data.get("run_id") != expected_run_id:
        failures.append({"ub": -1, "reasons": [f"run_id mismatch ({data.get('run_id')} != {expected_run_id})"]})
    if data.get("fault_mode", "none") != "none" or data.get("corrupt_injected", False):
        failures.append({"ub": -1, "reasons": [f"fault/corruption active in whole_model ({data.get('fault_mode')})"]})
    if data.get("ref_logits_sha256") != base["ref_logits_sha256"]:
        failures.append({"ub": -1, "reasons": ["ref_logits_sha256 mismatch vs frozen HIP tolerance baseline"]})
    if not data.get("device"):
        failures.append({"ub": -1, "reasons": ["missing device in whole_model"]})
    n_tokens_ref = data.get("n_tokens_ref")
    if n_tokens_ref != 2040 or data.get("n_vocab") != 202048 or data.get("ub_ref") != 8:
        failures.append({"ub": -1, "reasons": [
            f"reference header dimensions mismatch (n_tokens_ref={n_tokens_ref}, n_vocab={data.get('n_vocab')}, ub_ref={data.get('ub_ref')}; expected 2040, 202048, 8)"
        ]})
    prov = data.get("provenance") or {}
    if not base.get("model_gguf_sha256") or prov.get("model_gguf_sha256") != base["model_gguf_sha256"]:
        failures.append({"ub": -1, "reasons": [f"model_gguf_sha256 missing or mismatch vs frozen HIP baseline ({prov.get('model_gguf_sha256')!r} != {base.get('model_gguf_sha256')!r})"]})
    got_env = filter_reported_env(prov.get("vk_env") or {}, "hip")
    if got_env != expected_env:
        failures.append({"ub": -1, "reasons": [f"whole_model env mismatch ({got_env} != {expected_env})"]})

    results_list = data.get("results", [])
    if not results_list:
        failures.append({"ub": -1, "reasons": ["empty whole-model results list"]})

    seen_ubs = set()
    is_partial = False

    for entry in results_list:
        ub = int(entry.get("ub", -1))
        ub_fail = []
        if ub in seen_ubs:
            ub_fail.append(f"duplicate ub={ub} in whole_model results")
        seen_ubs.add(ub)
        if ub not in expected_ubs:
            ub_fail.append(f"unexpected ub={ub} (expected subset of {expected_ubs})")
        else:
            expected_n_eval = (2040 // ub) * ub
            if entry.get("n_eval") != expected_n_eval:
                ub_fail.append(f"n_eval={entry.get('n_eval')} != expected {expected_n_eval} for ub={ub}")

        r = entry.get("vs_ref")
        if not isinstance(r, dict):
            ub_fail.append("missing vs_ref block")
        else:
            if ub in expected_ubs:
                expected_n_eval = (2040 // ub) * ub
                if r.get("n_eval") != expected_n_eval:
                    ub_fail.append(f"vs_ref n_eval={r.get('n_eval')} != expected {expected_n_eval} for ub={ub}")
            if r.get("nan_count", 1) > 0 or r.get("inf_count", 1) > 0:
                ub_fail.append(f"vs_ref non-finite outputs (nan={r.get('nan_count')}, inf={r.get('inf_count')})")
            if r.get("mean_kl") == 0.0:
                ub_fail.append("vs_ref mean_kl == 0.0 (reference flags likely leaked into candidate env)")
            for field in HIP_WHOLE_METRICS:
                if not le_ok(r.get(field), together_lim[field]):
                    ub_fail.append(f"vs_ref {field}={r.get(field)} exceeds {together_lim[field]}")

            got_secs = {}
            for sec in r.get("per_section", []):
                sn = sec.get("name")
                if sn in got_secs:
                    ub_fail.append(f"duplicate section {sn!r} in vs_ref.per_section")
                else:
                    got_secs[sn] = sec
            if set(got_secs.keys()) != expected_sections:
                ub_fail.append(f"vs_ref sections {sorted(got_secs.keys())} != expected {sorted(expected_sections)}")
            sec_eval_sum = 0
            expected_sec_len = {
                "code": 680,
                "reasoning": 680,
                "prose": ((2040 // ub) * ub - 1360) if ub in expected_ubs else None,
            }
            for sn in sorted(expected_sections):
                sec = got_secs.get(sn)
                sl = sec_lims.get(sn, {}).get("limit")
                if not sec or not sl:
                    ub_fail.append(f"missing section {sn}")
                    continue
                sec_n = sec.get("n_eval")
                if expected_sec_len.get(sn) is not None and sec_n != expected_sec_len[sn]:
                    ub_fail.append(f"vs_ref sec[{sn}] n_eval={sec_n} != expected {expected_sec_len[sn]}")
                if isinstance(sec_n, int):
                    sec_eval_sum += sec_n
                for sf in HIP_WHOLE_METRICS:
                    if sf in sl and not le_ok(sec.get(sf), sl[sf]):
                        ub_fail.append(f"vs_ref sec[{sn}] {sf}={sec.get(sf)} exceeds {sl[sf]}")
            if ub in expected_ubs and sec_eval_sum != (2040 // ub) * ub:
                ub_fail.append(f"vs_ref per_section n_eval sum={sec_eval_sum} != expected {(2040 // ub) * ub}")

        # Compare logits_sha256 against frozen stock_per_row_count in tolerances-hip.json
        stock_info = stock_by_ub.get(str(ub)) or {}
        stock_sha = stock_info.get("logits_sha256", "")
        got_sha = entry.get("logits_sha256", "")
        hash_eq = bool(stock_sha and got_sha and got_sha == stock_sha)
        if require_bitwise and not hash_eq:
            ub_fail.append(f"logits_sha256 != frozen HIP stock ({got_sha} != {stock_sha})")

        s = entry.get("vs_stock")
        vs_stock_row = {
            "gate_mode": "bitwise_gate" if require_bitwise else "reported_only",
            "bitwise_equal_to_stock_hash": hash_eq,
            "stock_logits_sha256": stock_sha,
        }
        if isinstance(s, dict):
            if s.get("nan_count", 0) > 0 or s.get("inf_count", 0) > 0:
                ub_fail.append(f"vs_stock non-finite outputs (nan={s.get('nan_count')}, inf={s.get('inf_count')})")
            if require_bitwise and not s.get("bitwise_equal", False):
                ub_fail.append(f"vs_stock NOT bitwise equal (max_logit_err={s.get('max_logit_err')})")
            vs_stock_row.update({
                "bitwise_equal": s.get("bitwise_equal"),
                "mean_kl": s.get("mean_kl"), "p99_kl": s.get("p99_kl"), "worst_kl": s.get("worst_kl"),
                "top20_p99_logit_err": s.get("top20_p99_logit_err"),
                "top20_max_logit_err": s.get("top20_max_logit_err"),
                "max_logit_err": s.get("max_logit_err"),
                "changed_greedy_count": s.get("changed_greedy_count"),
                "max_changed_stock_margin": s.get("max_changed_base_margin"),
            })

        if ub_fail:
            failures.append({"ub": ub, "reasons": ub_fail})
        summary.append({
            "ub": ub,
            "n_eval": entry.get("n_eval"),
            "logits_sha256": got_sha,
            "vs_ref": None if not isinstance(r, dict) else {
                "mean_kl": r.get("mean_kl"), "p99_kl": r.get("p99_kl"), "worst_kl": r.get("worst_kl"),
                "top20_p99_logit_err": r.get("top20_p99_logit_err"), "top20_max_logit_err": r.get("top20_max_logit_err"),
                "max_logit_err": r.get("max_logit_err"), "changed_greedy_count": r.get("changed_greedy_count"),
                "max_changed_ref_margin": r.get("max_changed_base_margin"),
            },
            "vs_stock": vs_stock_row,
            "pass": len(ub_fail) == 0,
        })

    missing_ubs = sorted(set(expected_ubs) - seen_ubs)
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
        "ubs_checked": sorted(seen_ubs),
        "per_ub": summary,
        "failure_count": len(failures),
        "failures": failures,
    }


def eval_server(tol: dict, data: dict, expected_run_id: str, expected_env: dict, backend: str = "vulkan") -> dict:
    req = (tol.get("server") or {}).get("require_pass", list(DEFAULT_SERVER_CHECKS))
    failures = []
    if expected_run_id and data.get("run_id") != expected_run_id:
        failures.append({"check": "run_id", "detail": f"mismatch ({data.get('run_id')} != {expected_run_id})"})
    if data.get("corrupt_injected", False):
        failures.append({"check": "corrupt_injected", "detail": "corruption injected in server_check"})
    prov = data.get("provenance") or {}
    got_env = filter_reported_env(prov.get("candidate_env") or {}, backend)
    if got_env != expected_env:
        failures.append({"check": "env", "detail": f"server candidate_env mismatch ({got_env} != {expected_env})"})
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
    ap.add_argument("--backend", default="auto", choices=("auto", "vulkan", "hip"))
    ap.add_argument("--tolerances", required=True)
    ap.add_argument("--run-id", default="")
    ap.add_argument("--requested-stages", default="single_product,whole_model,server")
    ap.add_argument("--single", default="")
    ap.add_argument("--stock-single", default="")
    ap.add_argument("--whole", default="")
    ap.add_argument("--server", default="")
    ap.add_argument("--pipeline-logs", default="", help="Comma-separated [stage:]path logs for the path/stats check")
    ap.add_argument("--expect", default="", help="Expected path rules (Vulkan) or glimmer_q4k (HIP)")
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
    is_hip = (args.backend == "hip") or (args.backend == "auto" and tol.get("schema") == "hip-1")
    backend = "hip" if is_hip else "vulkan"
    if is_hip and tol.get("schema") != "hip-1":
        sys.exit(f"ERROR: --backend hip requires a hip-1 tolerances file (got schema={tol.get('schema')!r})")

    requested = [s.strip() for s in args.requested_stages.split(",") if s.strip()]
    all_required = ["single_product", "whole_model", "server"] if is_hip else tol["expected_manifest"]["stages"]
    expected_env = parse_env_settings(args.env_settings, backend)
    expect_rules = [] if is_hip else parse_expect_specs(args.expect)

    stock_single = None
    if args.stock_single:
        if not os.path.isfile(args.stock_single):
            sys.exit(f"ERROR: --stock-single file does not exist: {os.path.basename(args.stock_single)}")
        stock_single = json.load(open(args.stock_single))

    lib_key = "libggml_hip_sha256" if is_hip else "libggml_vulkan_sha256"
    verdict = {
        "schema_version": tol.get("schema", tol.get("schema_version", 2)),
        "backend": backend,
        "run_id": args.run_id,
        "bin_name": os.path.basename(args.bin_name) if args.bin_name else "",
        "env_settings": args.env_settings,
        f"tested_{lib_key}": "",
        "tested_libllama_sha256": "",
        "tolerances_file": os.path.basename(args.tolerances),
        "tolerances_sha256": tol_sha,
        "requested_stages": requested,
        "require_bitwise": args.require_bitwise,
        "checks": {},
    }

    stage_passes = []
    stage_lib_hashes = {}
    stage_llama_hashes = {}
    whole_ubs_checked = []

    if "single_product" in requested:
        if not args.single or not os.path.isfile(args.single):
            verdict["checks"]["single_product"] = {"pass": False, "failure_count": 1, "failures": [{"reason": "single_product output file missing"}]}
            stage_passes.append(False)
        else:
            sdata = json.load(open(args.single))
            sprov = sdata.get("provenance") or {}
            stage_lib_hashes["single_product"] = sprov.get(lib_key, "")
            stage_llama_hashes["single_product"] = sprov.get("libllama_sha256", "")
            if is_hip:
                res = eval_single_hip(
                    tol, sdata, args.run_id, stock_single,
                    args.require_bitwise, args.expect_narrow_exact, args.expect_width_exact,
                    expected_env
                )
            else:
                res = eval_single_vulkan(
                    tol, sdata, args.run_id, stock_single,
                    args.require_bitwise, args.expect_narrow_exact, args.expect_width_exact,
                    expect_rules, expected_env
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
            stage_lib_hashes["whole_model"] = wprov.get(lib_key, "")
            stage_llama_hashes["whole_model"] = wprov.get("libllama_sha256", "")
            if is_hip:
                res = eval_whole_hip(tol, wdata, args.run_id, args.require_bitwise, args.allow_partial, expected_env)
            else:
                res = eval_whole_vulkan(tol, wdata, args.run_id, args.require_bitwise, args.allow_partial, expected_env)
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
            stage_lib_hashes["server"] = srvprov.get(lib_key, "")
            stage_llama_hashes["server"] = srvprov.get("libllama_sha256", "")
            res = eval_server(tol, srvdata, args.run_id, expected_env, backend)
            verdict["checks"]["server"] = res
            stage_passes.append(res["pass"])

    prov_failures = []
    lib_vals = {v for v in stage_lib_hashes.values() if v}
    ll_vals = {v for v in stage_llama_hashes.values() if v}
    if any(not v for v in stage_lib_hashes.values()):
        prov_failures.append({"reason": f"missing {lib_key} in stage(s): {stage_lib_hashes}"})
    elif len(lib_vals) > 1:
        prov_failures.append({"reason": f"{lib_key} differs across stages: {stage_lib_hashes}"})
    elif len(lib_vals) == 1:
        verdict[f"tested_{lib_key}"] = next(iter(lib_vals))
    if any(not v for v in stage_llama_hashes.values()):
        prov_failures.append({"reason": f"missing libllama_sha256 in stage(s): {stage_llama_hashes}"})
    elif len(ll_vals) > 1:
        prov_failures.append({"reason": f"libllama_sha256 differs across stages: {stage_llama_hashes}"})
    elif len(ll_vals) == 1:
        verdict["tested_libllama_sha256"] = next(iter(ll_vals))
    verdict["checks"]["provenance"] = {
        "pass": len(prov_failures) == 0,
        f"stage_{lib_key}": stage_lib_hashes,
        "stage_libllama_sha256": stage_llama_hashes,
        "failure_count": len(prov_failures),
        "failures": prov_failures,
    }
    stage_passes.append(len(prov_failures) == 0)

    tagged_logs = parse_tagged_logs(args.pipeline_logs)
    if is_hip:
        if tagged_logs or args.expect or expected_env.get("GGML_HIP_GLIMMER_Q4K") == "1":
            hres = eval_hip_stats(tagged_logs, args.expect, expected_env, requested)
            verdict["checks"]["hip_stats"] = hres
            stage_passes.append(hres["pass"])
    else:
        if tagged_logs or expect_rules:
            pres = eval_pipelines(tagged_logs, expect_rules, requested, whole_ubs_checked)
            verdict["checks"]["pipelines"] = pres
            stage_passes.append(pres["pass"])

    is_partial = (not set(all_required).issubset(set(requested))) or verdict["checks"].get("whole_model", {}).get("partial", False)
    if is_partial and not args.allow_partial:
        stage_passes.append(False)
        verdict["checks"]["completeness"] = {
            "pass": False,
            "missing_stages": sorted(set(all_required) - set(requested)),
            "reason": "partial run without --allow-partial cannot pass",
        }
    if not is_hip and "single_product" in requested and stock_single is None:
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
