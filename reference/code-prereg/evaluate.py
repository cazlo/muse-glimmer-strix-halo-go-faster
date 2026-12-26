#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pre-registered evaluator for the k-prereg HIP code follow-up.

Verifies prereg.json integrity, text SHA-256 hashes, run provenance, and TSV-vs-JSON
consistency; computes pooled metrics using exact percentile_sorted (matching
reference/src/vk_logits_check.cpp:253-260); evaluates the primary ub=3 pass rule and
secondary ub={4,8,9,16} checks; runs paired comparisons with 10,000-resample position,
piece-cluster, and two-stage bootstraps plus exact McNemar p-values; and includes a
comprehensive --self-test on synthetic data (including VKLOGIT2 binary round-trip).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from extract_perpos import DUMP_MAGIC, extract_perpos, percentile_sorted

REQUIRED_REF_FLAGS = (
    "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT",
    "GGML_VK_DISABLE_COOPMAT",
    "GGML_VK_DISABLE_COOPMAT2",
    "GGML_VK_DISABLE_F16",
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def combined_texts_sha256(pieces: Sequence[Dict[str, object]]) -> str:
    h = hashlib.sha256()
    for p in pieces:
        h.update(f"{p['file']}:{p['sha256']}\n".encode("utf-8"))
    return h.hexdigest()


def exact_mcnemar_pvalue(n10: int, n01: int) -> float:
    """Exact two-sided McNemar test p-value from discordant flip counts (stock_only=n10, packed_only=n01)."""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    # Sum 2 * sum_{i=0..k} C(n, i) * 0.5^n in log space to avoid overflow for large n.
    log_half_n = -n * math.log(2.0)
    log_terms = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        for i in range(k + 1)
    ]
    m = max(log_terms)
    tail = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    return min(1.0, 2.0 * tail)


def bootstrap_ci_95(samples: np.ndarray) -> Tuple[float, float]:
    """Exact 95% percentile bootstrap CI on sorted samples[0..B-1]:
    lo = sorted[floor(0.025 * (B - 1))], hi = sorted[ceil(0.975 * (B - 1))].
    """
    b = int(samples.size)
    if b == 0:
        return (0.0, 0.0)
    s = np.sort(samples)
    lo_idx = int(math.floor(0.025 * (b - 1)))
    hi_idx = int(math.ceil(0.975 * (b - 1)))
    return (float(s[lo_idx]), float(s[hi_idx]))


def percentile_sorted_np(arr: np.ndarray, q: float) -> float:
    """Numpy equivalent of percentile_sorted(vals, q): sorted[min(n-1, max(0, ceil(q*n)-1))]."""
    n = int(arr.size)
    if n == 0:
        return 0.0
    idx = math.ceil(q * float(n))
    if idx > 0:
        idx -= 1
    if idx >= n:
        idx = n - 1
    part = np.partition(arr, idx)
    return float(part[idx])


def load_perpos_tsv(path: str) -> Dict[str, np.ndarray]:
    kls: List[float] = []
    flips: List[int] = []
    margins: List[float] = []
    t20s: List[float] = []
    max_les: List[float] = []
    bws: List[int] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for idx, row in enumerate(reader):
            if int(row["pos"]) != idx:
                raise ValueError(f"{path}: non-contiguous pos {row['pos']} at row {idx}")
            kls.append(float(row["kl"]))
            flips.append(int(row["flipped"]))
            margins.append(float(row["base_margin"]))
            t20s.append(float(row["top20_max_err"]))
            max_les.append(float(row["max_le"]))
            bws.append(int(row["bw"]))
    return {
        "kl": np.array(kls, dtype=np.float64),
        "flipped": np.array(flips, dtype=np.int64),
        "base_margin": np.array(margins, dtype=np.float64),
        "top20_max_err": np.array(t20s, dtype=np.float64),
        "max_le": np.array(max_les, dtype=np.float64),
        "bw": np.array(bws, dtype=np.int64),
    }


def paired_bootstrap_comparison(
    piece_ids: Sequence[str],
    stock_by_piece: Dict[str, Dict[str, np.ndarray]],
    packed_by_piece: Dict[str, Dict[str, np.ndarray]],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, object]:
    """Paired packed - stock comparison at equal ub across all aligned (piece, pos) positions."""
    s_kls_list = [stock_by_piece[pid]["kl"] for pid in piece_ids]
    p_kls_list = [packed_by_piece[pid]["kl"] for pid in piece_ids]
    s_flp_list = [stock_by_piece[pid]["flipped"] for pid in piece_ids]
    p_flp_list = [packed_by_piece[pid]["flipped"] for pid in piece_ids]

    for pid, sk, pk in zip(piece_ids, s_kls_list, p_kls_list):
        if sk.size != pk.size:
            raise ValueError(f"paired length mismatch on {pid}: stock={sk.size} packed={pk.size}")

    s_kl = np.concatenate(s_kls_list)
    p_kl = np.concatenate(p_kls_list)
    s_flp = np.concatenate(s_flp_list)
    p_flp = np.concatenate(p_flp_list)

    n_eval = int(s_kl.size)
    n11 = int(np.sum((s_flp == 1) & (p_flp == 1)))
    n10 = int(np.sum((s_flp == 1) & (p_flp == 0)))
    n01 = int(np.sum((s_flp == 0) & (p_flp == 1)))
    n00 = int(np.sum((s_flp == 0) & (p_flp == 0)))
    delta_flips = int(n01 - n10)
    delta_flip_rate = float(delta_flips) / float(n_eval) if n_eval else 0.0
    delta_mean_kl = float(np.mean(p_kl - s_kl))
    delta_p99_kl = percentile_sorted_np(p_kl, 0.99) - percentile_sorted_np(s_kl, 0.99)
    mcnemar_p = exact_mcnemar_pvalue(n10, n01)

    d_flp = p_flp - s_flp
    d_kl = p_kl - s_kl

    rng = np.random.default_rng(seed)
    # 1) Position bootstrap (vectorized in batches to keep memory bounded)
    pos_dflips = np.empty(n_boot, dtype=np.float64)
    pos_dmean = np.empty(n_boot, dtype=np.float64)
    pos_dp99 = np.empty(n_boot, dtype=np.float64)
    p99_idx = min(n_eval - 1, max(0, math.ceil(0.99 * float(n_eval)) - 1))
    batch = 250
    for start in range(0, n_boot, batch):
        m = min(batch, n_boot - start)
        idx = rng.integers(0, n_eval, size=(m, n_eval))
        pos_dflips[start : start + m] = d_flp[idx].sum(axis=1)
        pos_dmean[start : start + m] = d_kl[idx].mean(axis=1)
        p_samp = np.partition(p_kl[idx], p99_idx, axis=1)[:, p99_idx]
        s_samp = np.partition(s_kl[idx], p99_idx, axis=1)[:, p99_idx]
        pos_dp99[start : start + m] = p_samp - s_samp

    # 2) Piece cluster bootstrap (resample K pieces with replacement)
    n_pieces = len(piece_ids)
    piece_dflips = np.empty(n_boot, dtype=np.float64)
    piece_dmean = np.empty(n_boot, dtype=np.float64)
    piece_dp99 = np.empty(n_boot, dtype=np.float64)
    piece_df_sums = np.array([int((p_flp_list[i] - s_flp_list[i]).sum()) for i in range(n_pieces)], dtype=np.float64)
    piece_dk_means = np.array([float((p_kls_list[i] - s_kls_list[i]).mean()) for i in range(n_pieces)], dtype=np.float64)
    # All pieces share the same n_eval per piece at a given ub
    piece_draws = rng.integers(0, n_pieces, size=(n_boot, n_pieces))
    piece_dflips[:] = piece_df_sums[piece_draws].sum(axis=1)
    piece_dmean[:] = piece_dk_means[piece_draws].mean(axis=1)
    # Deduplicate sorted piece multisets for fast exact p99 over cluster bootstrap (at most C(9,5)=126 unique multisets!)
    p99_cache: Dict[Tuple[int, ...], float] = {}
    for b_i in range(n_boot):
        key = tuple(sorted(int(x) for x in piece_draws[b_i]))
        val = p99_cache.get(key)
        if val is None:
            pk_cat = np.concatenate([p_kls_list[j] for j in key])
            sk_cat = np.concatenate([s_kls_list[j] for j in key])
            val = percentile_sorted_np(pk_cat, 0.99) - percentile_sorted_np(sk_cat, 0.99)
            p99_cache[key] = val
        piece_dp99[b_i] = val

    # 3) Two-stage cluster bootstrap (resample pieces, then positions within each drawn piece)
    two_dflips = np.empty(n_boot, dtype=np.float64)
    two_dmean = np.empty(n_boot, dtype=np.float64)
    two_dp99 = np.empty(n_boot, dtype=np.float64)
    # Stack pieces into [n_pieces, L] since every piece has identical n_eval at a given ub
    L = int(s_kls_list[0].size)
    if all(arr.size == L for arr in s_kls_list):
        p_kl_mat = np.stack(p_kls_list, axis=0)
        s_kl_mat = np.stack(s_kls_list, axis=0)
        d_flp_mat = np.stack([p_flp_list[i] - s_flp_list[i] for i in range(n_pieces)], axis=0)
        d_kl_mat = p_kl_mat - s_kl_mat
        for start in range(0, n_boot, batch):
            m = min(batch, n_boot - start)
            p_idx = rng.integers(0, n_pieces, size=(m, n_pieces, 1))
            t_idx = rng.integers(0, L, size=(m, n_pieces, L))
            df_b = d_flp_mat[p_idx, t_idx].reshape(m, n_pieces * L)
            dk_b = d_kl_mat[p_idx, t_idx].reshape(m, n_pieces * L)
            pk_b = p_kl_mat[p_idx, t_idx].reshape(m, n_pieces * L)
            sk_b = s_kl_mat[p_idx, t_idx].reshape(m, n_pieces * L)
            two_dflips[start : start + m] = df_b.sum(axis=1)
            two_dmean[start : start + m] = dk_b.mean(axis=1)
            p_s = np.partition(pk_b, p99_idx, axis=1)[:, p99_idx]
            s_s = np.partition(sk_b, p99_idx, axis=1)[:, p99_idx]
            two_dp99[start : start + m] = p_s - s_s
    else:
        for b_i in range(n_boot):
            drawn = rng.integers(0, n_pieces, size=n_pieces)
            pk_parts, sk_parts, df_parts = [], [], []
            for j in drawn:
                lj = int(s_kls_list[j].size)
                ti = rng.integers(0, lj, size=lj)
                pk_parts.append(p_kls_list[j][ti])
                sk_parts.append(s_kls_list[j][ti])
                df_parts.append((p_flp_list[j] - s_flp_list[j])[ti])
            pk_cat = np.concatenate(pk_parts)
            sk_cat = np.concatenate(sk_parts)
            df_cat = np.concatenate(df_parts)
            two_dflips[b_i] = float(df_cat.sum())
            two_dmean[b_i] = float((pk_cat - sk_cat).mean())
            two_dp99[b_i] = percentile_sorted_np(pk_cat, 0.99) - percentile_sorted_np(sk_cat, 0.99)

    def pack_ci(arr: np.ndarray) -> List[float]:
        lo, hi = bootstrap_ci_95(arr)
        return [lo, hi]

    return {
        "n_eval": n_eval,
        "stock_flips": int(s_flp.sum()),
        "packed_flips": int(p_flp.sum()),
        "both_flipped": n11,
        "stock_only_flipped": n10,
        "packed_only_flipped": n01,
        "neither_flipped": n00,
        "delta_flips": delta_flips,
        "delta_flip_rate": delta_flip_rate,
        "mcnemar_exact_p": mcnemar_p,
        "delta_mean_kl": delta_mean_kl,
        "delta_p99_kl": delta_p99_kl,
        "bootstrap": {
            "resamples": n_boot,
            "seed": seed,
            "ci_formula": "sorted_boot[floor(0.025*(B-1))], sorted_boot[ceil(0.975*(B-1))]",
            "delta_flips_95ci": {
                "position": pack_ci(pos_dflips),
                "piece": pack_ci(piece_dflips),
                "two_stage": pack_ci(two_dflips),
            },
            "delta_mean_kl_95ci": {
                "position": pack_ci(pos_dmean),
                "piece": pack_ci(piece_dmean),
                "two_stage": pack_ci(two_dmean),
            },
            "delta_p99_kl_95ci": {
                "position": pack_ci(pos_dp99),
                "piece": pack_ci(piece_dp99),
                "two_stage": pack_ci(two_dp99),
            },
        },
    }


def evaluate_run(
    prereg_path: str,
    run_dir: str,
    texts_dir: Optional[str] = None,
    allow_other_build: bool = False,
    n_boot: Optional[int] = None,
) -> Dict[str, object]:
    """Evaluate a complete k-prereg run directory against frozen prereg.json."""
    prereg = json.load(open(prereg_path, "r", encoding="utf-8"))
    prereg_sha = sha256_file(prereg_path)
    if texts_dir is None:
        texts_dir = os.path.join(os.path.dirname(os.path.abspath(prereg_path)), "texts")

    provenance_errors: List[str] = []
    warnings: List[str] = []

    # 1. Verify text hashes against prereg.json
    pieces = prereg["pieces"]
    piece_ids = [p["id"] for p in pieces]
    for p in pieces:
        tp = os.path.join(texts_dir, p["file"])
        if not os.path.isfile(tp):
            provenance_errors.append(f"missing text file: {p['file']}")
            continue
        actual_sha = sha256_file(tp)
        if actual_sha != p["sha256"]:
            provenance_errors.append(
                f"text sha256 mismatch for {p['file']}: expected {p['sha256']}, got {actual_sha}"
            )
    calc_combined = combined_texts_sha256(pieces)
    if calc_combined != prereg["combined_texts_sha256"]:
        provenance_errors.append(
            f"combined_texts_sha256 mismatch: expected {prereg['combined_texts_sha256']}, got {calc_combined}"
        )

    stock_ubs: List[int] = [int(u) for u in prereg["runs_per_piece"]["stock_ubs"]]
    packed_ubs: List[int] = [int(u) for u in prereg["runs_per_piece"]["packed_ubs"]]
    primary_ub = int(prereg["pass_rule"]["primary_ub"])
    secondary_ubs = [int(u) for u in prereg["pass_rule"]["secondary_ubs"]]
    mult = float(prereg["pass_rule"]["multiplier"])
    boot_cfg = prereg["paired_comparison"]["bootstrap"]
    B = int(n_boot if n_boot is not None else boot_cfg["resamples"])
    seed = int(boot_cfg["seed"])

    # 2. Load JSON results and per-position TSVs for every (piece, build, ub)
    # Expected layout produced by run.sh:
    #   <run_dir>/json/<piece_id>/<build>_*.json   (one or more JSONs covering all required ubs)
    #   <run_dir>/perpos/<piece_id>/<build>_ub<ub>.tsv
    #   <run_dir>/boots.log (optional reboot check)
    json_records: Dict[Tuple[str, str, int], Tuple[Dict[str, object], Dict[str, object]]] = {}
    perpos_data: Dict[Tuple[str, str, int], Dict[str, np.ndarray]] = {}

    stock_hip_shas = set()
    stock_llama_shas = set()
    packed_hip_shas = set()
    packed_llama_shas = set()
    ref_shas_by_piece: Dict[str, set] = {pid: set() for pid in piece_ids}

    for p in pieces:
        pid = p["id"]
        target_toks = int(p["target_tokens"])
        text_stem = os.path.splitext(p["file"])[0]
        jdir = os.path.join(run_dir, "json", pid)
        if not os.path.isdir(jdir):
            provenance_errors.append(f"missing json directory for piece {pid}: {jdir}")
            continue

        for build, req_ubs in (("stock", stock_ubs), ("packed", packed_ubs)):
            # Scan all JSON files starting with "<build>_" in json/<pid>/
            for fn in sorted(os.listdir(jdir)):
                if not (fn.startswith(f"{build}_") and fn.endswith(".json")):
                    continue
                jpath = os.path.join(jdir, fn)
                doc = json.load(open(jpath, "r", encoding="utf-8"))
                if doc.get("fault_mode", "none") != "none" or doc.get("corrupt_injected", False):
                    provenance_errors.append(f"{pid}/{fn}: non-clean fault_mode={doc.get('fault_mode')}")
                if int(doc.get("n_tokens_ref", 0)) != target_toks:
                    provenance_errors.append(
                        f"{pid}/{fn}: n_tokens_ref={doc.get('n_tokens_ref')} != target {target_toks}"
                    )
                prov = doc.get("provenance", {})
                hip_sha = prov.get("libggml_hip_sha256", "")
                llama_sha = prov.get("libllama_sha256", "")
                vk_env = prov.get("vk_env", {}) or {}
                if not hip_sha:
                    provenance_errors.append(f"{pid}/{fn}: missing libggml_hip_sha256")
                if build == "stock":
                    stock_hip_shas.add(hip_sha)
                    stock_llama_shas.add(llama_sha)
                    if vk_env.get("GGML_HIP_GLIMMER_Q4K") not in (None, "", "0"):
                        provenance_errors.append(
                            f"{pid}/{fn}: stock run has GGML_HIP_GLIMMER_Q4K={vk_env.get('GGML_HIP_GLIMMER_Q4K')}"
                        )
                else:
                    packed_hip_shas.add(hip_sha)
                    packed_llama_shas.add(llama_sha)
                    if vk_env.get("GGML_HIP_GLIMMER_Q4K") != "1":
                        provenance_errors.append(
                            f"{pid}/{fn}: packed run missing GGML_HIP_GLIMMER_Q4K=1 (got {vk_env.get('GGML_HIP_GLIMMER_Q4K')!r})"
                        )

                ref_sha = doc.get("ref_logits_sha256", "")
                if not ref_sha:
                    provenance_errors.append(f"{pid}/{fn}: missing ref_logits_sha256")
                else:
                    ref_shas_by_piece[pid].add(ref_sha)

                ref_meta = doc.get("ref_meta", {}) or {}
                ref_env = ref_meta.get("vk_env", {}) or {}
                for flag in REQUIRED_REF_FLAGS:
                    if str(ref_env.get(flag, "")) != "1":
                        provenance_errors.append(f"{pid}/{fn}: ref_meta missing {flag}=1")
                ref_texts = ref_meta.get("texts_sha256", {}) or {}
                if ref_texts.get(text_stem) != p["sha256"]:
                    provenance_errors.append(
                        f"{pid}/{fn}: ref_meta texts_sha256[{text_stem!r}] mismatch"
                    )

                for r in doc.get("results", []):
                    ub = int(r["ub"])
                    key = (pid, build, ub)
                    if key in json_records:
                        provenance_errors.append(f"duplicate JSON result for {key}")
                    json_records[key] = (doc, r)

            for ub in req_ubs:
                key = (pid, build, ub)
                if key not in json_records:
                    provenance_errors.append(f"missing JSON result for piece={pid} build={build} ub={ub}")
                    continue
                _, r = json_records[key]
                vr = r["vs_ref"]
                exp_eval = (target_toks // ub) * ub
                if int(r["n_eval"]) != exp_eval or int(vr["n_eval"]) != exp_eval:
                    provenance_errors.append(
                        f"{key}: n_eval={r['n_eval']} != expected {exp_eval}"
                    )
                if int(vr["nan_count"]) > 0 or int(vr["inf_count"]) > 0:
                    provenance_errors.append(
                        f"{key}: non-finite logits (nan={vr['nan_count']}, inf={vr['inf_count']})"
                    )

                tsv_path = os.path.join(run_dir, "perpos", pid, f"{build}_ub{ub}.tsv")
                if not os.path.isfile(tsv_path):
                    provenance_errors.append(f"missing per-position TSV: {tsv_path}")
                    continue
                arrs = load_perpos_tsv(tsv_path)
                if int(arrs["kl"].size) != exp_eval:
                    provenance_errors.append(
                        f"{tsv_path}: rows={arrs['kl'].size} != expected {exp_eval}"
                    )
                    continue
                if np.isnan(arrs["kl"]).any() or np.isinf(arrs["kl"]).any():
                    provenance_errors.append(f"{tsv_path}: contains NaN or Inf KL")
                    continue
                # Cross-check TSV against vk_logits_check JSON
                tsv_flips = int(arrs["flipped"].sum())
                json_flips = int(vr["changed_greedy_count"])
                if tsv_flips != json_flips:
                    provenance_errors.append(
                        f"{key}: TSV flips ({tsv_flips}) != JSON flips ({json_flips})"
                    )
                tsv_mean = float(arrs["kl"].mean())
                tsv_p99 = percentile_sorted(arrs["kl"].tolist(), 0.99)
                tsv_worst = float(arrs["kl"].max())
                for mname, tval in (("mean_kl", tsv_mean), ("p99_kl", tsv_p99), ("worst_kl", tsv_worst)):
                    jval = float(vr[mname])
                    tol = 1e-6 * max(1.0, abs(jval)) + 1e-9
                    if abs(tval - jval) > tol:
                        provenance_errors.append(
                            f"{key}: TSV {mname} ({tval:.12g}) != JSON {mname} ({jval:.12g})"
                        )
                perpos_data[key] = arrs

    # Library hash consistency across all pieces/parts
    if len(stock_hip_shas) != 1:
        provenance_errors.append(f"stock libggml_hip_sha256 not unique: {sorted(stock_hip_shas)}")
    if len(packed_hip_shas) != 1:
        provenance_errors.append(f"packed libggml_hip_sha256 not unique: {sorted(packed_hip_shas)}")
    if len(stock_llama_shas) != 1:
        provenance_errors.append(f"stock libllama_sha256 not unique: {sorted(stock_llama_shas)}")
    if len(packed_llama_shas) != 1:
        provenance_errors.append(f"packed libllama_sha256 not unique: {sorted(packed_llama_shas)}")
    for pid, rset in ref_shas_by_piece.items():
        if len(rset) != 1:
            provenance_errors.append(f"piece {pid}: inconsistent ref_logits_sha256 across runs: {sorted(rset)}")

    exp_stock_sha = prereg["stock_build"]["libggml_hip_sha256"]
    exp_packed_sha = prereg["target_build"]["libggml_hip_sha256"]
    got_stock_sha = next(iter(stock_hip_shas), "")
    got_packed_sha = next(iter(packed_hip_shas), "")
    if got_stock_sha and exp_stock_sha and got_stock_sha != exp_stock_sha:
        msg = f"stock libggml_hip_sha256 {got_stock_sha} != prereg stock {exp_stock_sha}"
        if allow_other_build:
            warnings.append(msg)
        else:
            provenance_errors.append(msg)
    if got_packed_sha and exp_packed_sha and got_packed_sha != exp_packed_sha:
        msg = f"packed libggml_hip_sha256 {got_packed_sha} != prereg target {exp_packed_sha}"
        if allow_other_build:
            warnings.append(msg)
        else:
            provenance_errors.append(msg)

    # Check reboot marker log if present
    boots_path = os.path.join(run_dir, "boots.log")
    unique_boots: List[str] = []
    if os.path.isfile(boots_path):
        lines = [ln.strip() for ln in open(boots_path, "r", encoding="utf-8") if ln.strip()]
        unique_boots = sorted(set(ln.split("\t")[-1] for ln in lines))
        if len(unique_boots) > 1:
            provenance_errors.append(f"machine rebooted during run (uptime -s values: {unique_boots})")

    if provenance_errors:
        return {
            "status": "INVALID",
            "disposition": "INVALID",
            "prereg_sha256": prereg_sha,
            "stock_libggml_hip_sha256": got_stock_sha,
            "packed_libggml_hip_sha256": got_packed_sha,
            "provenance_errors": provenance_errors,
            "warnings": warnings,
        }

    # 3. Compute pooled metrics per (build, ub) and per-piece table
    pooled: Dict[str, Dict[int, Dict[str, object]]] = {"stock": {}, "packed": {}}
    per_piece_rows: List[Dict[str, object]] = []

    for build, ubs in (("stock", stock_ubs), ("packed", packed_ubs)):
        for ub in ubs:
            all_kl = np.concatenate([perpos_data[(pid, build, ub)]["kl"] for pid in piece_ids])
            all_flp = np.concatenate([perpos_data[(pid, build, ub)]["flipped"] for pid in piece_ids])
            all_t20 = np.concatenate([perpos_data[(pid, build, ub)]["top20_max_err"] for pid in piece_ids])
            all_mle = np.concatenate([perpos_data[(pid, build, ub)]["max_le"] for pid in piece_ids])
            all_mgn = np.concatenate([perpos_data[(pid, build, ub)]["base_margin"] for pid in piece_ids])

            n_eval = int(all_kl.size)
            flips = int(all_flp.sum())
            max_mgn = float(all_mgn[all_flp == 1].max()) if flips > 0 else 0.0

            pooled[build][ub] = {
                "n_eval": n_eval,
                "changed_greedy_count": flips,
                "flip_rate": float(flips) / float(n_eval),
                "mean_kl": float(all_kl.mean()),
                "p99_kl": percentile_sorted(all_kl.tolist(), 0.99),
                "worst_kl": float(all_kl.max()),
                "top20_p99_logit_err": percentile_sorted(all_t20.tolist(), 0.99),
                "top20_max_logit_err": float(all_t20.max()),
                "max_logit_err": float(all_mle.max()),
                "max_changed_base_margin": max_mgn,
            }

            for pid in piece_ids:
                a = perpos_data[(pid, build, ub)]
                pf = int(a["flipped"].sum())
                per_piece_rows.append(
                    {
                        "build": build,
                        "ub": ub,
                        "piece": pid,
                        "n_eval": int(a["kl"].size),
                        "changed_greedy_count": pf,
                        "mean_kl": float(a["kl"].mean()),
                        "p99_kl": percentile_sorted(a["kl"].tolist(), 0.99),
                        "worst_kl": float(a["kl"].max()),
                        "top20_max_logit_err": float(a["top20_max_err"].max()),
                    }
                )

    # 4. Stock worst over stock_ubs and 1.25x limits
    stock_worst = {
        "changed_greedy_count": max(int(pooled["stock"][u]["changed_greedy_count"]) for u in stock_ubs),
        "mean_kl": max(float(pooled["stock"][u]["mean_kl"]) for u in stock_ubs),
        "p99_kl": max(float(pooled["stock"][u]["p99_kl"]) for u in stock_ubs),
    }
    limits = {
        "changed_greedy_count": int(math.floor(mult * stock_worst["changed_greedy_count"])),
        "mean_kl": mult * stock_worst["mean_kl"],
        "p99_kl": mult * stock_worst["p99_kl"],
    }

    def check_ub(ub: int) -> Dict[str, object]:
        m = pooled["packed"][ub]
        checks = {
            "changed_greedy_count": {
                "value": int(m["changed_greedy_count"]),
                "limit": limits["changed_greedy_count"],
                "ratio_vs_stock_worst": (
                    float(m["changed_greedy_count"]) / float(stock_worst["changed_greedy_count"])
                    if stock_worst["changed_greedy_count"] > 0
                    else (0.0 if m["changed_greedy_count"] == 0 else float("inf"))
                ),
                "pass": int(m["changed_greedy_count"]) <= limits["changed_greedy_count"],
            },
            "mean_kl": {
                "value": float(m["mean_kl"]),
                "limit": limits["mean_kl"],
                "ratio_vs_stock_worst": (
                    float(m["mean_kl"]) / stock_worst["mean_kl"] if stock_worst["mean_kl"] > 0 else 0.0
                ),
                "pass": float(m["mean_kl"]) <= limits["mean_kl"],
            },
            "p99_kl": {
                "value": float(m["p99_kl"]),
                "limit": limits["p99_kl"],
                "ratio_vs_stock_worst": (
                    float(m["p99_kl"]) / stock_worst["p99_kl"] if stock_worst["p99_kl"] > 0 else 0.0
                ),
                "pass": float(m["p99_kl"]) <= limits["p99_kl"],
            },
        }
        return {
            "ub": ub,
            "pass": all(c["pass"] for c in checks.values()),
            "checks": checks,
        }

    primary_eval = check_ub(primary_ub)
    secondary_eval = {str(u): check_ub(u) for u in secondary_ubs}

    primary_pass = bool(primary_eval["pass"])
    secondary_all_pass = all(bool(v["pass"]) for v in secondary_eval.values())

    if primary_pass and secondary_all_pass:
        disposition = "PASS"
        consequence_key = "on_pass"
    elif (not primary_pass) and secondary_all_pass:
        disposition = "FAIL_3_ROWS_ONLY"
        consequence_key = "on_fail_3_rows_only"
    else:
        disposition = "FAIL_ELSEWHERE"
        consequence_key = "on_fail_elsewhere"

    # 5. Paired comparisons at equal row counts (ub=3 primary; ub in {8,9,16} secondary)
    paired_ubs = [u for u in packed_ubs if u in stock_ubs]
    paired_results: Dict[str, object] = {}
    for ub in paired_ubs:
        s_map = {pid: perpos_data[(pid, "stock", ub)] for pid in piece_ids}
        p_map = {pid: perpos_data[(pid, "packed", ub)] for pid in piece_ids}
        paired_results[str(ub)] = paired_bootstrap_comparison(
            piece_ids=piece_ids,
            stock_by_piece=s_map,
            packed_by_piece=p_map,
            n_boot=B,
            seed=seed,
        )

    return {
        "status": "PASS" if disposition == "PASS" else "FAIL",
        "primary_verdict": "PASS" if primary_pass else "FAIL",
        "disposition": disposition,
        "decision_consequence": prereg["decision_consequences"][consequence_key],
        "prereg_sha256": prereg_sha,
        "combined_texts_sha256": calc_combined,
        "provenance": {
            "stock_libggml_hip_sha256": got_stock_sha,
            "stock_libllama_sha256": next(iter(stock_llama_shas), ""),
            "packed_libggml_hip_sha256": got_packed_sha,
            "packed_libllama_sha256": next(iter(packed_llama_shas), ""),
            "ref_logits_sha256_by_piece": {pid: next(iter(s)) for pid, s in ref_shas_by_piece.items()},
            "boots_seen": unique_boots,
        },
        "warnings": warnings,
        "stock_worst": stock_worst,
        "limits_1_25x": limits,
        "primary_ub3_gate": primary_eval,
        "secondary_gates": secondary_eval,
        "paired_primary_ub3": paired_results[str(primary_ub)],
        "paired_secondary": {str(u): paired_results[str(u)] for u in paired_ubs if u != primary_ub},
        "pooled": {
            "stock": {str(u): pooled["stock"][u] for u in stock_ubs},
            "packed": {str(u): pooled["packed"][u] for u in packed_ubs},
        },
        "per_piece": per_piece_rows,
    }


def _write_synthetic_vklogit2(
    path: str,
    tokens: np.ndarray,
    logits: np.ndarray,
    ub_ref: int,
    meta_json: str,
    sec_name: str,
) -> None:
    n_tokens, n_vocab = logits.shape
    meta_b = meta_json.encode("utf-8")
    sec_b = sec_name.encode("utf-8")
    with open(path, "wb") as f:
        f.write(DUMP_MAGIC)
        f.write(struct.pack("<5I", n_tokens, n_vocab, ub_ref, 1, len(meta_b)))
        f.write(meta_b)
        f.write(struct.pack("<I", len(sec_b)))
        f.write(sec_b)
        f.write(struct.pack("<2I", 0, n_tokens))
        f.write(tokens.astype("<i4").tobytes())
        f.write(logits.astype("<f4").tobytes())


def _build_synthetic_run(
    prereg: Dict[str, object],
    run_dir: str,
    seed: int = 100,
    extra_flips_by_ub: Optional[Dict[int, int]] = None,
    kl_scale_by_ub: Optional[Dict[int, float]] = None,
    p99_override_by_ub: Optional[Dict[int, Tuple[int, float]]] = None,
    inject_fault: Optional[str] = None,
) -> None:
    """Create a complete synthetic run_dir matching run.sh's output schema."""
    rng = np.random.default_rng(seed)
    extra_flips_by_ub = extra_flips_by_ub or {}
    kl_scale_by_ub = kl_scale_by_ub or {}
    p99_override_by_ub = p99_override_by_ub or {}

    stock_ubs = [int(u) for u in prereg["runs_per_piece"]["stock_ubs"]]
    packed_ubs = [int(u) for u in prereg["runs_per_piece"]["packed_ubs"]]
    stock_sha = prereg["stock_build"]["libggml_hip_sha256"]
    packed_sha = prereg["target_build"]["libggml_hip_sha256"]
    llama_sha = prereg["stock_build"]["libllama_sha256"]

    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "boots.log"), "w", encoding="utf-8") as bf:
        bf.write("start\t2026-12-25 10:00:00\n")

    for p_idx, piece in enumerate(prereg["pieces"]):
        pid = piece["id"]
        target_toks = int(piece["target_tokens"])
        stem = os.path.splitext(piece["file"])[0]
        ref_sha = hashlib.sha256(f"ref-{pid}".encode()).hexdigest()

        jdir = os.path.join(run_dir, "json", pid)
        pdir = os.path.join(run_dir, "perpos", pid)
        os.makedirs(jdir, exist_ok=True)
        os.makedirs(pdir, exist_ok=True)

        # Shared baseline susceptibility across positions (45% shared flips + per-ub noise)
        base_kl = rng.exponential(scale=0.00055, size=target_toks)
        shared_flip = rng.random(target_toks) < 0.0018
        base_margin = rng.uniform(0.01, 2.5, size=target_toks)

        for build, ubs in (("stock", stock_ubs), ("packed", packed_ubs)):
            results_entries = []
            for ub in ubs:
                n_eval = (target_toks // ub) * ub
                kl = base_kl[:n_eval] * rng.uniform(0.85, 1.15, size=n_eval)
                flp = (shared_flip[:n_eval] | (rng.random(n_eval) < 0.0022)).astype(np.int64)

                if build == "packed":
                    if ub in kl_scale_by_ub:
                        kl = kl * kl_scale_by_ub[ub]
                    if ub in extra_flips_by_ub:
                        # Spread extra flips across all 5 pieces
                        per_p = extra_flips_by_ub[ub] // len(prereg["pieces"]) + (
                            1 if p_idx < (extra_flips_by_ub[ub] % len(prereg["pieces"])) else 0
                        )
                        zeros = np.flatnonzero(flp == 0)
                        flp[zeros[:per_p]] = 1
                    if ub in p99_override_by_ub and p_idx == 0:
                        # Set top `count` entries in piece 0 (or spread across all pieces)
                        pass

                # Exact pooled p99 boundary injection if requested
                if build == "packed" and ub in p99_override_by_ub:
                    count_total, spike_val = p99_override_by_ub[ub]
                    # Put count_total/5 (plus remainder) spikes at the start of each piece,
                    # and cap remaining entries well below spike_val to test the exact rank boundary.
                    c_here = count_total // len(prereg["pieces"]) + (
                        1 if p_idx < (count_total % len(prereg["pieces"])) else 0
                    )
                    kl[:] = np.minimum(kl, 0.0020)
                    kl[:c_here] = spike_val

                t20 = kl * 50.0 + 0.1
                mle = t20 * 1.5
                mgn = base_margin[:n_eval]

                tsv_path = os.path.join(pdir, f"{build}_ub{ub}.tsv")
                if inject_fault == "nan_tsv" and build == "packed" and ub == 3 and p_idx == 0:
                    kl[10] = float("nan")

                with open(tsv_path, "w", encoding="utf-8", newline="\n") as tf:
                    tf.write("pos\tkl\tflipped\tbase_tok\tcand_tok\tbase_margin\ttop20_max_err\tmax_le\tbw\n")
                    for pos in range(n_eval):
                        tf.write(
                            f"{pos}\t{kl[pos]:.12g}\t{int(flp[pos])}\t10\t{11 if flp[pos] else 10}\t"
                            f"{mgn[pos]:.9g}\t{t20[pos]:.9g}\t{mle[pos]:.9g}\t0\n"
                        )

                flips_json = int(flp.sum())
                if inject_fault == "tsv_json_mismatch" and build == "packed" and ub == 3 and p_idx == 0:
                    flips_json += 1

                valid_kl = kl[~np.isnan(kl)]
                results_entries.append(
                    {
                        "ub": ub,
                        "n_eval": n_eval,
                        "elapsed_s": 10.0,
                        "logits_sha256": hashlib.sha256(f"{pid}-{build}-{ub}".encode()).hexdigest(),
                        "vs_ref": {
                            "n_eval": n_eval,
                            "bitwise_equal": False,
                            "mean_kl": float(valid_kl.mean()),
                            "p99_kl": percentile_sorted(valid_kl.tolist(), 0.99),
                            "worst_kl": float(valid_kl.max()),
                            "top20_p99_logit_err": percentile_sorted(t20.tolist(), 0.99),
                            "top20_max_logit_err": float(t20.max()),
                            "max_logit_err": float(mle.max()),
                            "nan_count": 0,
                            "inf_count": 0,
                            "changed_greedy_count": flips_json,
                            "max_changed_base_margin": float(mgn[flp == 1].max()) if flips_json > 0 else 0.0,
                        },
                    }
                )

            use_hip_sha = stock_sha if build == "stock" else packed_sha
            if inject_fault == "mixed_build_sha" and build == "packed" and p_idx == 1:
                use_hip_sha = "0" * 64
            env_map = {} if build == "stock" else {"GGML_HIP_GLIMMER_Q4K": "1"}
            fault_str = "scale10" if (inject_fault == "fault_mode" and build == "packed" and p_idx == 0) else "none"

            if inject_fault == "missing_ub" and build == "packed" and p_idx == 2:
                results_entries = [r for r in results_entries if r["ub"] != 9]

            doc = {
                "tool": "vk_logits_check",
                "schema_version": 2,
                "run_id": f"synth-{pid}-{build}",
                "device": "ROCm0",
                "provenance": {
                    "libggml_hip_sha256": use_hip_sha,
                    "libllama_sha256": llama_sha,
                    "vk_env": env_map,
                },
                "ref_logits_sha256": ref_sha,
                "ref_meta": {
                    "vk_env": {f: "1" for f in REQUIRED_REF_FLAGS},
                    "texts_sha256": {stem: piece["sha256"]},
                },
                "n_tokens_ref": target_toks,
                "n_vocab": 202048,
                "ub_ref": 8,
                "fault_mode": fault_str,
                "corrupt_injected": fault_str != "none",
                "results": results_entries,
            }
            with open(os.path.join(jdir, f"{build}_all.json"), "w", encoding="utf-8") as jf:
                json.dump(doc, jf, indent=2)


def run_self_test(prereg_path: str) -> int:
    """Comprehensive synthetic self-test covering PASS, FAIL_3_ROWS_ONLY, FAIL_ELSEWHERE,
    exact percentile_sorted boundary, provenance rejections, and VKLOGIT2 binary round-trip.
    """
    prereg = json.load(open(prereg_path, "r", encoding="utf-8"))
    texts_dir = os.path.join(os.path.dirname(os.path.abspath(prereg_path)), "texts")

    with tempfile.TemporaryDirectory(prefix="k_prereg_selftest_") as tmp:
        # Test 1: Exact percentile_sorted formula vs floor(0.99*(n-1)) on n=2034 and n=10170
        for n_test in (2034, 2040, 10160, 10170, 10200):
            arr = [float(i) for i in range(n_test)]
            got = percentile_sorted(arr, 0.99)
            expected_idx = math.ceil(0.99 * n_test) - 1
            assert got == float(expected_idx), f"n={n_test}: got {got}, expected {expected_idx}"
        # Confirm 10170 differs from floor(0.99*(n-1)) by 1:
        assert math.ceil(0.99 * 10170) - 1 == 10068
        assert math.floor(0.99 * (10170 - 1)) == 10067
        print("[self-test 1] PASS: percentile_sorted matches ceil(0.99*n)-1 on all lengths")

        # Test 2: VKLOGIT2 binary round-trip via extract_perpos.py
        vk_dir = os.path.join(tmp, "vk_bin")
        os.makedirs(vk_dir)
        rng = np.random.default_rng(7)
        n_tok, n_voc = 48, 64
        toks = np.arange(100, 100 + n_tok, dtype=np.int32)
        ref_l = rng.normal(0.0, 2.0, size=(n_tok, n_voc)).astype(np.float32)
        cand_l = ref_l + rng.normal(0.0, 0.05, size=(n_tok, n_voc)).astype(np.float32)
        cand_l[0] = ref_l[0]  # bitwise equal row
        # Force an exact flip on row 5
        top1 = int(np.argmax(ref_l[5]))
        victim = (top1 + 1) % n_voc
        cand_l[5, victim] = ref_l[5, top1] + 1.5
        ref_bin = os.path.join(vk_dir, "ref.bin")
        cand_bin = os.path.join(vk_dir, "cand_ub3.bin")
        _write_synthetic_vklogit2(ref_bin, toks, ref_l, 8, "{}", "c1")
        _write_synthetic_vklogit2(cand_bin, toks, cand_l, 3, "{}", "c1")
        tsv_out = os.path.join(vk_dir, "out.tsv")
        ext_sum = extract_perpos(ref_bin, cand_bin, tsv_out)
        # Scalar brute-force verification on row 0 (bitwise) and row 5 (flipped)
        loaded = load_perpos_tsv(tsv_out)
        assert loaded["bw"][0] == 1 and loaded["kl"][0] == 0.0
        assert loaded["flipped"][5] == 1
        r5 = ref_l[5].astype(np.float64)
        c5 = cand_l[5].astype(np.float64)
        p5 = np.exp(r5 - r5.max())
        p5 /= p5.sum()
        q5 = np.exp(c5 - c5.max())
        q5 /= q5.sum()
        kl5_ref = float(np.sum(p5 * np.log(p5 / q5)))
        assert abs(loaded["kl"][5] - kl5_ref) < 1e-12, f"kl5 mismatch: {loaded['kl'][5]} vs {kl5_ref}"
        assert ext_sum["n_eval"] == n_tok
        print("[self-test 2] PASS: VKLOGIT2 binary extraction exact to <1e-12")

        # Test 3: Clean PASS scenario
        d_pass = os.path.join(tmp, "pass")
        _build_synthetic_run(prereg, d_pass, seed=101)
        res_pass = evaluate_run(prereg_path, d_pass, texts_dir=texts_dir, n_boot=500)
        assert res_pass["disposition"] == "PASS", f"expected PASS, got {res_pass['disposition']}"
        assert res_pass["primary_verdict"] == "PASS"
        assert res_pass["status"] == "PASS"
        print(
            f"[self-test 3] PASS: clean synthetic run -> PASS "
            f"(ub3 flips={res_pass['pooled']['packed']['3']['changed_greedy_count']}/"
            f"{res_pass['limits_1_25x']['changed_greedy_count']}, "
            f"paired delta_flips={res_pass['paired_primary_ub3']['delta_flips']})"
        )

        # Test 4: FAIL_3_ROWS_ONLY scenario (excess flips at ub=3 only)
        d_f3 = os.path.join(tmp, "fail3")
        _build_synthetic_run(prereg, d_f3, seed=101, extra_flips_by_ub={3: 45})
        res_f3 = evaluate_run(prereg_path, d_f3, texts_dir=texts_dir, n_boot=500)
        assert res_f3["disposition"] == "FAIL_3_ROWS_ONLY", f"expected FAIL_3_ROWS_ONLY, got {res_f3['disposition']}"
        assert res_f3["primary_verdict"] == "FAIL"
        assert res_f3["paired_primary_ub3"]["mcnemar_exact_p"] < 1e-4
        assert res_f3["paired_primary_ub3"]["bootstrap"]["delta_flips_95ci"]["position"][0] > 0
        print(
            f"[self-test 4] PASS: ub=3-only fault -> FAIL_3_ROWS_ONLY "
            f"(ub3 flips={res_f3['pooled']['packed']['3']['changed_greedy_count']}/"
            f"{res_f3['limits_1_25x']['changed_greedy_count']}, "
            f"mcnemar_p={res_f3['paired_primary_ub3']['mcnemar_exact_p']:.2e})"
        )

        # Test 5: FAIL_ELSEWHERE scenario (ub=3 passes, ub=8 fails mean_kl)
        d_fe = os.path.join(tmp, "failelse")
        _build_synthetic_run(prereg, d_fe, seed=101, kl_scale_by_ub={8: 1.6})
        res_fe = evaluate_run(prereg_path, d_fe, texts_dir=texts_dir, n_boot=500)
        assert res_fe["disposition"] == "FAIL_ELSEWHERE", f"expected FAIL_ELSEWHERE, got {res_fe['disposition']}"
        assert res_fe["primary_verdict"] == "PASS"
        assert res_fe["secondary_gates"]["8"]["pass"] is False
        print("[self-test 5] PASS: secondary ub=8 fault -> FAIL_ELSEWHERE")

        # Test 6: Exact p99_kl boundary sensitivity at ub=9 (n_eval=10,170 where ceil(0.99*n)-1=10068 != 10067)
        # Spike value 0.006 exceeds 1.25x stock p99_kl (~0.0031) without pushing mean_kl over 1.25x.
        # Exactly 102 spikes -> index 10068 (102nd largest: indices 10068..10169) IS spiked -> FAIL_ELSEWHERE,
        # while index 10067 (floor(0.99*(n-1))) is NOT spiked!
        d_p99 = os.path.join(tmp, "p99_edge")
        _build_synthetic_run(prereg, d_p99, seed=101, p99_override_by_ub={9: (102, 0.006)})
        res_p99 = evaluate_run(prereg_path, d_p99, texts_dir=texts_dir, n_boot=200)
        assert res_p99["pooled"]["packed"]["9"]["p99_kl"] == 0.006
        assert res_p99["secondary_gates"]["9"]["checks"]["p99_kl"]["pass"] is False
        assert res_p99["secondary_gates"]["9"]["checks"]["mean_kl"]["pass"] is True
        assert res_p99["disposition"] == "FAIL_ELSEWHERE"
        # With 101 spikes (indices 10069..10169), index 10068 is NOT spiked -> PASS!
        d_p99_ok = os.path.join(tmp, "p99_edge_ok")
        _build_synthetic_run(prereg, d_p99_ok, seed=101, p99_override_by_ub={9: (101, 0.006)})
        res_p99_ok = evaluate_run(prereg_path, d_p99_ok, texts_dir=texts_dir, n_boot=200)
        assert res_p99_ok["pooled"]["packed"]["9"]["p99_kl"] < 0.004
        assert res_p99_ok["secondary_gates"]["9"]["checks"]["p99_kl"]["pass"] is True
        assert res_p99_ok["disposition"] == "PASS"
        print("[self-test 6] PASS: exact p99_kl boundary (102 vs 101 spikes on n=10,170) matches ceil(0.99*n)-1")

        # Test 7: Provenance & integrity fault rejections
        for fault in ("nan_tsv", "tsv_json_mismatch", "mixed_build_sha", "fault_mode", "missing_ub"):
            df = os.path.join(tmp, f"fault_{fault}")
            _build_synthetic_run(prereg, df, seed=101, inject_fault=fault)
            rf = evaluate_run(prereg_path, df, texts_dir=texts_dir, n_boot=100)
            assert rf["status"] == "INVALID", f"fault {fault} was not rejected (got {rf['status']})"
        print("[self-test 7] PASS: all 5 integrity/provenance faults rejected as INVALID")

    print("ALL SELF-TESTS PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--prereg",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "prereg.json"),
        help="Path to frozen prereg.json",
    )
    ap.add_argument("--run-dir", default=None, help="Output directory produced by run.sh")
    ap.add_argument("--texts-dir", default=None, help="Directory with code text files (default: sibling texts/)")
    ap.add_argument("--out", default=None, help="Optional path to write full JSON verdict")
    ap.add_argument(
        "--allow-other-build",
        action="store_true",
        help="Warn instead of failing if libggml_hip_sha256 differs from prereg.json (e.g., rc2)",
    )
    ap.add_argument("--resamples", type=int, default=None, help="Override bootstrap resamples (default: from prereg.json)")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic self-test suite and exit")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test(args.prereg)

    if not args.run_dir:
        ap.error("--run-dir is required unless --self-test is given")

    verdict = evaluate_run(
        prereg_path=args.prereg,
        run_dir=args.run_dir,
        texts_dir=args.texts_dir,
        allow_other_build=args.allow_other_build,
        n_boot=args.resamples,
    )
    text = json.dumps(verdict, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)
    return 0 if verdict["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
