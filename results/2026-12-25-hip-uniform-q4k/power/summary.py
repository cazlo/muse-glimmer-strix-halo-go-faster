#!/usr/bin/env python3
"""Writes summary.csv from runs.jsonl and hw-<block>.tsv of this folder: python3 summary.py > summary.csv
Energy is the SoC power (one sample a second), linear between samples, summed over three windows of each request:
reading (from the start, for prompt_ms), generating (the last predicted_ms) and the whole request (t_start to t_end).
pm_sum.py is the script used on the machine during the runs. It expects one folder per block and reports generating only."""
import bisect, csv, json, os, sys
D = os.path.dirname(os.path.abspath(__file__))
GROUPS = [("JSON, 7 drafts", lambda r: r["kind"] == "json" and r["n_max"] == 7), ("JSON, 15 drafts", lambda r: r["kind"] == "json" and r["n_max"] == 15),
          ("3 code prompts", lambda r: r["kind"] == "code"), ("2K code prompt", lambda r: r["kind"] == "long2k"), ("30K prompt", lambda r: r["kind"] == "long30k")]
ORDER = ["stock", "hsmall", "packed", "wide16", "vkstock"]
runs = [json.loads(l) for l in open(D + "/runs.jsonl")]
def hw_of(block):
    L = [l.rstrip("\n").split("\t") for l in open(f"{D}/hw-{block}.tsv")]; head = L[0]
    return [dict(zip(head, [float(x) for x in r[:-2]] + r[-2:])) for r in L[1:] if len(r) == len(head)]
def energy(hw, t0, t1):
    ts = [h["epoch"] for h in hw]; ps = [h["power_W"] for h in hw]
    def at(t):
        i = bisect.bisect_left(ts, t)
        if i <= 0: return ps[0]
        if i >= len(ts): return ps[-1]
        f = (t - ts[i - 1]) / (ts[i] - ts[i - 1]); return ps[i - 1] + f * (ps[i] - ps[i - 1])
    pts = [(t0, at(t0))] + [(t, p) for t, p in zip(ts, ps) if t0 < t < t1] + [(t1, at(t1))]
    return sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(pts, pts[1:]))
def hottest(hw, t0, t1): return max([h["gpu_C"] for h in hw if t0 <= h["epoch"] <= t1] or [0])
c = csv.writer(sys.stdout, lineterminator="\n")
c.writerow(["block", "tuned_profile", "test", "setting", "requests", "tokens", "steps", "ms_per_step", "tok_s_generation", "wall_s", "tok_s_wall", "joule_generation", "tok_per_joule_generation",
            "joule_request", "tok_per_joule_request", "watt_generation", "prompt_tokens", "read_s", "read_tok_s", "watt_reading", "joule_per_1000_prompt_tokens", "gpu_C_max_reading", "gpu_C_max_generation", "replies", "finish"])
for b in ["balanced-1", "performance"]:
    hw = hw_of(b); rr = [r for r in runs if r.get("block") == b and not r.get("job")]
    for g, fn in GROUPS:
        for s in ORDER:
            rs = [r for r in rr if fn(r) and r["setting"] == s]
            if not rs: continue
            gen = [(r["t_end"] - r["predicted_ms"] / 1000, r["t_end"]) for r in rs]; rd = [(r["t_start"], r["t_start"] + r["prompt_ms"] / 1000) for r in rs]
            tok = sum(r["tokens"] for r in rs); ms = sum(r["predicted_ms"] for r in rs); steps = sum(r["steps"] for r in rs); wall = sum(r["t_end"] - r["t_start"] for r in rs)
            eg = sum(energy(hw, a, z) for a, z in gen); ew = sum(energy(hw, r["t_start"], r["t_end"]) for r in rs); er = sum(energy(hw, a, z) for a, z in rd)
            pt = sum(r["prompt_tokens"] for r in rs); pms = sum(r["prompt_ms"] for r in rs); tr = max(hottest(hw, a, z) for a, z in rd); tg = max(hottest(hw, a, z) for a, z in gen)
            c.writerow([b, rs[0]["profile"], g, s, len(rs), tok, steps, round(ms / steps, 2), round(tok / ms * 1000, 2), round(wall, 2), round(tok / wall, 2), round(eg, 1), round(tok / eg, 4), round(ew, 1), round(tok / ew, 4),
                        round(eg / ms * 1000, 1), pt, round(pms / 1000, 2), round(pt / pms * 1000, 1), round(er / pms * 1000, 1), round(er / pt * 1000, 1), tr or "", tg or "",
                        " ".join(sorted({r["reply"] for r in rs})), " ".join(sorted({r["finish"] for r in rs}))])
