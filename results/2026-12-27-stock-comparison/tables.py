#!/usr/bin/env python3
"""Rebuilds the tables of README.md from runs.csv. Standard library only."""
import collections
import csv
import itertools
import math
import os
import statistics as st

D = os.path.dirname(os.path.abspath(__file__))
# Two-sided t critical values (alpha = 0.05) and Bonferroni-4 (alpha = 0.0125)
T95 = {3: 3.182446, 4: 2.776445, 7: 2.364624, 9: 2.262157}
T95_B4 = {3: 4.540703, 4: 3.746947, 7: 3.188950, 9: 3.077684}
OFFSETS = (0, 100, 200, 300, 400)
MACHINES = (("strix_8060s", "Strix Halo (8060S)"), ("gorgon_8065s", "Gorgon Halo (8065S)"))
SETTINGS = ("A1", "A4", "B4", "C1", "C4")


def load_runs():
    out = []
    with open(os.path.join(D, "runs.csv")) as f:
        for r in csv.DictReader(f):
            for k in ("round", "seed_offset", "order", "concurrency", "valid",
                      "tasks_passed", "tasks_total", "hidden_tests_passed",
                      "hidden_tests_total", "edits_total", "failed_edits",
                      "thinking_tokens", "code_tokens", "prompt_eval_tokens",
                      "start_sclk_mhz"):
                r[k] = int(r[k])
            for k in ("minutes", "minutes_equal_text", "think_tok_s_all_k",
                      "code_tok_s_all_k", "think_tok_s_peak_k", "code_tok_s_peak_k",
                      "read_gt64_tok_s", "read_all_tok_s", "longest_wait_s",
                      "spec_tok_per_step", "gtt_peak_gib", "vram_peak_gib",
                      "gpu_mem_peak_gib", "gtt_growth_mib", "start_temp_c"):
                r[k] = float(r[k])
            out.append(r)
    return out


def head(title, *cols):
    print(f"\n{title}\n| " + " | ".join(cols) + " |\n|" + " --- |" * len(cols))


def line(*cols):
    print("| " + " | ".join(str(x) for x in cols) + " |")


def paired_stats(diffs, bonf=False):
    n = len(diffs)
    m = st.mean(diffs)
    se = st.stdev(diffs) / math.sqrt(n)
    t_crit = T95_B4[n - 1] if bonf else T95[n - 1]
    lo, hi = m - t_crit * se, m + t_crit * se
    # Exact two-sided sign-flip permutation p-value
    obs = abs(sum(diffs))
    ge = sum(
        1 for signs in itertools.product((-1, 1), repeat=n)
        if abs(sum(s * d for s, d in zip(signs, diffs))) >= obs - 1e-9
    )
    p_perm = ge / (2 ** n)
    return m, lo, hi, p_perm


def main():
    runs = load_runs()
    by_ms = collections.defaultdict(list)
    by_s = collections.defaultdict(list)
    idx = {}
    for r in runs:
        by_ms[r["machine"], r["setting"]].append(r)
        by_s[r["setting"]].append(r)
        idx[r["machine"], r["setting"], r["seed_offset"]] = r

    # 1. Headline table (means of 10 runs per setting)
    head("Headline comparison (means of 10 runs per setting)",
         "Metric", "Stock Vulkan, 4 agents", "Stock HIP, 4 agents",
         "This build, 4 agents", "Stock Vulkan, 1 agent", "This build, 1 agent")
    order = ("A4", "B4", "C4", "A1", "C1")
    line("Minutes for all four tasks", *(f"{st.mean(r['minutes'] for r in by_s[s]):.0f}" for s in order))
    line("Writing code, tok/s", *(f"{st.mean(r['code_tok_s_peak_k'] for r in by_s[s]):.0f}" for s in order))
    line("Thinking, tok/s", *(f"{st.mean(r['think_tok_s_peak_k'] for r in by_s[s]):.0f}" for s in order))
    line("Reading, tok/s", *(f"{round(st.mean(r['read_gt64_tok_s'] for r in by_s[s]), -1):.0f}" for s in order))
    line("Longest pause, s", *(f"{st.mean(r['longest_wait_s'] for r in by_s[s]):.1f}" if s.endswith("4") else "-" for s in order))
    line("Peak GPU memory, GiB", *(f"{st.mean(r['gpu_mem_peak_gib'] for r in by_s[s]):.0f}" for s in order))
    line("Tasks passed", *(f"{sum(r['tasks_passed'] for r in by_s[s])} of {sum(r['tasks_total'] for r in by_s[s])}" for s in order))

    # 2. Setting summaries by machine and pooled
    head("Setting summary by machine and pooled (mean +/- SD)",
         "Scope", "Setting", "n", "Minutes", "Eq-text min (pooled ref)",
         "Think tok/s (all / peak k)", "Code tok/s (all / peak k)",
         "Read >64 tok/s", "Longest wait (s)", "Spec tok/step", "Peak GPU mem (GiB)")
    scopes = [(m, label) for m, label in MACHINES] + [("pooled", "Pooled")]
    for m_key, m_label in scopes:
        for s in SETTINGS:
            rs = by_s[s] if m_key == "pooled" else by_ms[m_key, s]
            ms = lambda k: (st.mean(r[k] for r in rs), st.stdev(r[k] for r in rs))
            mn, mn_s = ms("minutes")
            eq, eq_s = ms("minutes_equal_text")
            ta, _ = ms("think_tok_s_all_k")
            tp, _ = ms("think_tok_s_peak_k")
            ca, _ = ms("code_tok_s_all_k")
            cp, _ = ms("code_tok_s_peak_k")
            rd, rd_s = ms("read_gt64_tok_s")
            wt, wt_s = ms("longest_wait_s")
            sp, sp_s = ms("spec_tok_per_step")
            gm, _ = ms("gpu_mem_peak_gib")
            line(m_label, s, len(rs), f"{mn:.2f} +/- {mn_s:.2f}", f"{eq:.2f} +/- {eq_s:.2f}",
                 f"{ta:.1f} / {tp:.1f}", f"{ca:.1f} / {cp:.1f}",
                 f"{rd:.1f} +/- {rd_s:.1f}", f"{wt:.2f} +/- {wt_s:.2f}",
                 f"{sp:.2f} +/- {sp_s:.2f}", f"{gm:.2f}")

    # 3. Paired intervals for Minutes (5-pair machine mean, per machine, pooled, without +0)
    head("Paired comparisons for minutes (candidate minus baseline)",
         "Scope", "Comparison", "Pairs", "Base mean", "Cand mean",
         "Diff (min)", "95% CI (paired t)", "Speedup (% chg)", "p (sign flip)")
    pairs = (("C4", "A4"), ("C4", "B4"), ("B4", "A4"), ("C1", "A1"))
    for cand, base in pairs:
        dj = [idx["strix_8060s", cand, o]["minutes"] - idx["strix_8060s", base, o]["minutes"] for o in OFFSETS]
        du = [idx["gorgon_8065s", cand, o]["minutes"] - idx["gorgon_8065s", base, o]["minutes"] for o in OFFSETS]
        dm = [(a + b) / 2 for a, b in zip(dj, du)]
        bm = st.mean(r["minutes"] for r in by_s[base])
        cm = st.mean(r["minutes"] for r in by_s[cand])
        m, lo, hi, pp = paired_stats(dm)
        line("5-pair machine mean (primary)", f"{cand} vs {base}", 5, f"{bm:.2f}", f"{cm:.2f}",
             f"{m:+.2f}", f"[{lo:+.2f}, {hi:+.2f}]", f"{bm/cm:.2f}x ({100*m/bm:+.1f}%)", f"{pp:.4f}")
    for m_key, m_label in MACHINES:
        for cand, base in pairs:
            ds = [idx[m_key, cand, o]["minutes"] - idx[m_key, base, o]["minutes"] for o in OFFSETS]
            bm = st.mean(r["minutes"] for r in by_ms[m_key, base])
            cm = st.mean(r["minutes"] for r in by_ms[m_key, cand])
            m, lo, hi, pp = paired_stats(ds)
            line(m_label, f"{cand} vs {base}", 5, f"{bm:.2f}", f"{cm:.2f}",
                 f"{m:+.2f}", f"[{lo:+.2f}, {hi:+.2f}]", f"{bm/cm:.2f}x ({100*m/bm:+.1f}%)", f"{pp:.4f}")
    for cand, base in pairs:
        dj = [idx["strix_8060s", cand, o]["minutes"] - idx["strix_8060s", base, o]["minutes"] for o in OFFSETS]
        du = [idx["gorgon_8065s", cand, o]["minutes"] - idx["gorgon_8065s", base, o]["minutes"] for o in OFFSETS]
        bm = st.mean(r["minutes"] for r in by_s[base])
        cm = st.mean(r["minutes"] for r in by_s[cand])
        m, lo, hi, pp = paired_stats(dj + du)
        line("Pooled (10 pairs, correlated)", f"{cand} vs {base}", 10, f"{bm:.2f}", f"{cm:.2f}",
             f"{m:+.2f}", f"[{lo:+.2f}, {hi:+.2f}]", f"{bm/cm:.2f}x ({100*m/bm:+.1f}%)", f"{pp:.4f}")
    # Sensitivity: without seed set +0 (m=4 machine-mean and m=8 pooled)
    for cand, base in pairs:
        dj = [idx["strix_8060s", cand, o]["minutes"] - idx["strix_8060s", base, o]["minutes"] for o in OFFSETS[1:]]
        du = [idx["gorgon_8065s", cand, o]["minutes"] - idx["gorgon_8065s", base, o]["minutes"] for o in OFFSETS[1:]]
        bm = st.mean(idx[m, base, o]["minutes"] for m, _ in MACHINES for o in OFFSETS[1:])
        cm = st.mean(idx[m, cand, o]["minutes"] for m, _ in MACHINES for o in OFFSETS[1:])
        m, lo, hi, pp = paired_stats(dj + du)
        line("Pooled without +0 (8 pairs)", f"{cand} vs {base}", 8, f"{bm:.2f}", f"{cm:.2f}",
             f"{m:+.2f}", f"[{lo:+.2f}, {hi:+.2f}]", f"{bm/cm:.2f}x ({100*m/bm:+.1f}%)", f"{pp:.4f}")

    # 4. Gorgon Halo (8065S) against Strix Halo (8060S), not planned in advance, 5 seed pairs
    head("Gorgon Halo (8065S) minus Strix Halo (8060S), paired by 5 seed sets (not planned)",
         "Setting", "Code tok/s (peak k)", "Thinking tok/s (peak k)",
         "Read >64 tok/s", "Minutes", "Minutes at equal text")
    for s in ("A1", "C1", "A4", "B4", "C4"):
        cells = []
        for field, prec in (("code_tok_s_peak_k", 1), ("think_tok_s_peak_k", 1),
                            ("read_gt64_tok_s", 1), ("minutes", 2), ("minutes_equal_text", 2)):
            g = [idx["gorgon_8065s", s, o][field] for o in OFFSETS]
            stx = [idx["strix_8060s", s, o][field] for o in OFFSETS]
            m, lo, hi, _ = paired_stats([a - b for a, b in zip(g, stx)])
            mg, msx = st.mean(g), st.mean(stx)
            pct = 100.0 * m / msx
            cells.append(f"{mg:.{prec}f} / {msx:.{prec}f}: {m:+.{prec}f} [{lo:+.{prec}f}, {hi:+.{prec}f}] ({pct:+.1f}%)")
        line(s, *cells)


if __name__ == "__main__":
    main()
