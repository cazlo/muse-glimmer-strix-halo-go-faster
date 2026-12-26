#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Extract exact FP64 per-position KL, flips, margins, and logit errors from VKLOGIT2 dumps.

Cross-checks every aggregate metric against vk_logits_check's JSON output before accepting.
Binary format matches reference/src/vk_logits_check.cpp (save_dump / load_dump).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

DUMP_MAGIC = b"VKLOGIT2"
TOPK = 20


def percentile_sorted(vals: List[float], q: float) -> float:
    """Exact match to percentile_sorted(vals, q) in reference/src/vk_logits_check.cpp:253-260.

    Formula for 0-indexed sorted array v[0..n-1] (n >= 1):
        v[min(n - 1, max(0, ceil(q * n) - 1))]
    """
    n = len(vals)
    if n == 0:
        return 0.0
    s = sorted(vals)
    idx = math.ceil(q * float(n))
    if idx > 0:
        idx -= 1
    if idx >= n:
        idx = n - 1
    return float(s[idx])


def read_vklogit2_header(path: str) -> Dict[str, object]:
    """Read VKLOGIT2 header, sections, token IDs, and byte offset of the float32 logits array."""
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != DUMP_MAGIC:
            raise ValueError(f"{path}: bad magic {magic!r}")
        hdr = f.read(20)
        if len(hdr) != 20:
            raise ValueError(f"{path}: truncated header")
        n_tokens, n_vocab, ub_ref, n_sec, mlen = struct.unpack("<5I", hdr)
        if n_tokens == 0 or n_vocab == 0 or n_sec > 64 or mlen > (1 << 20):
            raise ValueError(f"{path}: implausible header fields")
        meta_raw = f.read(mlen)
        if len(meta_raw) != mlen:
            raise ValueError(f"{path}: truncated meta_json")
        sections: List[Tuple[str, int, int]] = []
        for _ in range(n_sec):
            slen_b = f.read(4)
            if len(slen_b) != 4:
                raise ValueError(f"{path}: truncated section len")
            (slen,) = struct.unpack("<I", slen_b)
            name = f.read(slen).decode("utf-8")
            start, end = struct.unpack("<2I", f.read(8))
            sections.append((name, start, end))
        tok_bytes = f.read(n_tokens * 4)
        if len(tok_bytes) != n_tokens * 4:
            raise ValueError(f"{path}: truncated tokens")
        tokens = np.frombuffer(tok_bytes, dtype="<i4").copy()
        logits_offset = f.tell()
        file_size = os.fstat(f.fileno()).st_size
        expected_size = logits_offset + int(n_tokens) * int(n_vocab) * 4
        if file_size != expected_size:
            raise ValueError(
                f"{path}: size mismatch (got {file_size}, expected {expected_size})"
            )
    return {
        "n_tokens": int(n_tokens),
        "n_vocab": int(n_vocab),
        "ub_ref": int(ub_ref),
        "meta_json": meta_raw.decode("utf-8") if mlen else "{}",
        "sections": sections,
        "tokens": tokens,
        "logits_offset": logits_offset,
    }


def extract_perpos(
    ref_path: str,
    cand_path: str,
    out_tsv: str,
    check_json_path: Optional[str] = None,
    check_ub: Optional[int] = None,
    chunk_tokens: int = 32,
) -> Dict[str, object]:
    """Compute exact per-position metrics from VKLOGIT2 ref and candidate dumps."""
    ref_h = read_vklogit2_header(ref_path)
    cand_h = read_vklogit2_header(cand_path)

    n_vocab = int(ref_h["n_vocab"])
    if int(cand_h["n_vocab"]) != n_vocab:
        raise ValueError(f"vocab mismatch: ref={n_vocab} cand={cand_h['n_vocab']}")

    n_ref = int(ref_h["n_tokens"])
    n_cand = int(cand_h["n_tokens"])
    ub_cand = int(cand_h["ub_ref"])
    expected_n = (n_ref // ub_cand) * ub_cand
    if n_cand != expected_n:
        raise ValueError(
            f"candidate n_tokens={n_cand} != expected floor({n_ref}/{ub_cand})*{ub_cand}={expected_n}"
        )

    ref_toks = ref_h["tokens"][:n_cand]
    cand_toks = cand_h["tokens"]
    if not np.array_equal(ref_toks, cand_toks):
        bad = int(np.flatnonzero(ref_toks != cand_toks)[0])
        raise ValueError(
            f"token mismatch at pos {bad}: ref={int(ref_toks[bad])} cand={int(cand_toks[bad])}"
        )

    k = min(TOPK, n_vocab)
    rows_out: List[str] = [
        "pos\tkl\tflipped\tbase_tok\tcand_tok\tbase_margin\ttop20_max_err\tmax_le\tbw\n"
    ]
    kls: List[float] = []
    t20s: List[float] = []
    max_le_all = 0.0
    t20_max_all = 0.0
    worst_kl = 0.0
    flips = 0
    max_changed_margin = 0.0
    nan_count = 0
    inf_count = 0

    row_bytes = n_vocab * 4
    with open(ref_path, "rb") as f_ref, open(cand_path, "rb") as f_cand:
        f_ref.seek(int(ref_h["logits_offset"]))
        f_cand.seek(int(cand_h["logits_offset"]))

        pos = 0
        while pos < n_cand:
            batch = min(chunk_tokens, n_cand - pos)
            raw_r = f_ref.read(batch * row_bytes)
            raw_c = f_cand.read(batch * row_bytes)
            arr_r = np.frombuffer(raw_r, dtype="<f4").reshape(batch, n_vocab)
            arr_c = np.frombuffer(raw_c, dtype="<f4").reshape(batch, n_vocab)
            # Raw uint32 views for exact memcmp bitwise check (matching vk_logits_check.cpp)
            u_r = np.frombuffer(raw_r, dtype="<u4").reshape(batch, n_vocab)
            u_c = np.frombuffer(raw_c, dtype="<u4").reshape(batch, n_vocab)

            for bi in range(batch):
                br = arr_r[bi]
                bc = arr_c[bi]
                bw = 1 if np.array_equal(u_r[bi], u_c[bi]) else 0

                n_nan = int(np.isnan(bc).sum())
                n_inf = int(np.isinf(bc).sum())
                nan_count += n_nan
                inf_count += n_inf

                # Exact top-k matching compute_base_precomp (tie-breaking by lowest index via stable sort)
                if k < n_vocab:
                    part = np.argpartition(-br, k - 1)[:k]
                    topk_ids = part[np.lexsort((part, -br[part]))]
                else:
                    topk_ids = np.lexsort((np.arange(n_vocab), -br))

                base_top1 = int(topk_ids[0])
                base_top2 = int(topk_ids[1]) if n_vocab > 1 else base_top1
                base_margin = float(br[base_top1] - br[base_top2])

                # Exact argmax on candidate matching compute_top2 (strict > keeps lowest index on ties)
                cand_top1 = int(np.argmax(bc))
                flipped = 1 if cand_top1 != base_top1 else 0

                if n_nan > 0 or n_inf > 0:
                    kl = float("nan")
                    t20_err = float("nan")
                    max_le = float("nan")
                else:
                    br64 = br.astype(np.float64)
                    bc64 = bc.astype(np.float64)
                    diff = np.abs(bc64 - br64)
                    max_le = float(diff.max())
                    t20_err = float(diff[topk_ids].max())
                    if bw:
                        kl = 0.0
                    else:
                        mb = float(br64.max())
                        mc = float(bc64.max())
                        eb = np.exp(br64 - mb)
                        ec = np.exp(bc64 - mc)
                        lse_b = mb + math.log(float(eb.sum()))
                        lse_c = mc + math.log(float(ec.sum()))
                        log_p = br64 - lse_b
                        p = np.exp(log_p)
                        log_q = bc64 - lse_c
                        kl = float(np.sum(p * (log_p - log_q)))
                    kls.append(kl)
                    t20s.append(t20_err)
                    if kl > worst_kl:
                        worst_kl = kl
                    if t20_err > t20_max_all:
                        t20_max_all = t20_err
                    if max_le > max_le_all:
                        max_le_all = max_le

                if flipped:
                    flips += 1
                    if base_margin > max_changed_margin:
                        max_changed_margin = base_margin

                rows_out.append(
                    f"{pos + bi}\t{kl:.12g}\t{flipped}\t{base_top1}\t{cand_top1}\t"
                    f"{base_margin:.9g}\t{t20_err:.9g}\t{max_le:.9g}\t{bw}\n"
                )
            pos += batch

    os.makedirs(os.path.dirname(os.path.abspath(out_tsv)), exist_ok=True)
    with open(out_tsv, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(rows_out)

    summary = {
        "n_eval": n_cand,
        "ub": ub_cand,
        "mean_kl": (sum(kls) / len(kls)) if kls else 0.0,
        "p99_kl": percentile_sorted(kls, 0.99),
        "worst_kl": worst_kl,
        "top20_p99_logit_err": percentile_sorted(t20s, 0.99),
        "top20_max_logit_err": t20_max_all,
        "max_logit_err": max_le_all,
        "changed_greedy_count": flips,
        "max_changed_base_margin": max_changed_margin,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "tsv_sha256": hashlib.sha256(open(out_tsv, "rb").read()).hexdigest(),
    }

    if check_json_path:
        jdoc = json.load(open(check_json_path, "r", encoding="utf-8"))
        want_ub = check_ub if check_ub is not None else ub_cand
        matches = [r for r in jdoc.get("results", []) if int(r["ub"]) == want_ub]
        if len(matches) != 1:
            raise ValueError(
                f"{check_json_path}: expected 1 result entry for ub={want_ub}, found {len(matches)}"
            )
        vr = matches[0]["vs_ref"]
        if int(vr["n_eval"]) != n_cand:
            raise ValueError(f"n_eval mismatch: tsv={n_cand} json={vr['n_eval']}")
        if int(vr["changed_greedy_count"]) != flips:
            raise ValueError(
                f"changed_greedy_count mismatch for ub={want_ub}: tsv={flips} json={vr['changed_greedy_count']}"
            )
        if int(vr["nan_count"]) != nan_count or int(vr["inf_count"]) != inf_count:
            raise ValueError(f"nan/inf mismatch for ub={want_ub}")
        for key in ("mean_kl", "p99_kl", "worst_kl", "top20_p99_logit_err", "top20_max_logit_err", "max_logit_err"):
            a = float(summary[key])
            b = float(vr[key])
            tol = 1e-6 * max(1.0, abs(b)) + 1e-9
            if abs(a - b) > tol:
                raise ValueError(
                    f"metric {key} mismatch for ub={want_ub}: tsv={a:.12g} json={b:.12g} (diff={abs(a-b):.3e})"
                )

    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref", required=True, help="Path to VKLOGIT2 FP32 reference dump")
    ap.add_argument("--cand", required=True, help="Path to VKLOGIT2 candidate ub dump")
    ap.add_argument("--out", required=True, help="Output per-position TSV path")
    ap.add_argument("--check-json", default=None, help="Optional vk_logits_check JSON to cross-check")
    ap.add_argument("--ub", type=int, default=None, help="Expected ub in --check-json (default: from cand header)")
    ap.add_argument("--chunk-tokens", type=int, default=32, help="Tokens per numpy chunk (default: 32)")
    args = ap.parse_args()

    summary = extract_perpos(
        ref_path=args.ref,
        cand_path=args.cand,
        out_tsv=args.out,
        check_json_path=args.check_json,
        check_ub=args.ub,
        chunk_tokens=args.chunk_tokens,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
