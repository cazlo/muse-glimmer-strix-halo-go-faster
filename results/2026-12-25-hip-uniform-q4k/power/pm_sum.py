#!/usr/bin/env python3
"""pm_sum.py DIR            summary of one block: speed and energy per setting, hardware state from samples with the GPU busy
pm_sum.py --heat DIR     heat check: the run in slices of 30 s
pm_sum.py --compare BAL1 PERF BAL2   the three blocks side by side; the spread of the two balanced blocks is the noise
Energy: SoC power (amdgpu hwmon, one sample a second) integrated over the generation time of each request, linear between samples."""
import bisect, json, statistics as st, sys
def load(d):
    runs, jobs = [], []
    for l in open(d + "/runs.jsonl"):
        r = json.loads(l); (jobs if r.get("job") else runs).append(r)
    rows = [l.rstrip("\n").split("\t") for l in open(d + "/hw.tsv")]; head = rows[0]; hw = [dict(zip(head, r)) for r in rows[1:] if len(r) == len(head)]
    for h in hw:
        for k in head[:-2]: h[k] = float(h[k])
    return runs, jobs, hw
def energy(hw, t0, t1):
    ts = [h["epoch"] for h in hw]; ps = [h["power_W"] for h in hw]
    def at(t):
        i = bisect.bisect_left(ts, t)
        if i <= 0: return ps[0]
        if i >= len(ts): return ps[-1]
        f = (t - ts[i - 1]) / (ts[i] - ts[i - 1]); return ps[i - 1] + f * (ps[i] - ps[i - 1])
    pts = [(t0, at(t0))] + [(t, p) for t, p in zip(ts, ps) if t0 < t < t1] + [(t1, at(t1))]
    return sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(pts, pts[1:]))
GROUPS = [("JSON, 7 drafts", lambda r: r["kind"] == "json" and r["n_max"] == 7), ("JSON, 15 drafts", lambda r: r["kind"] == "json" and r["n_max"] == 15),
          ("3 code prompts", lambda r: r["kind"] == "code"), ("2K code prompt", lambda r: r["kind"] == "long2k"), ("30K prompt", lambda r: r["kind"] == "long30k")]
ORDER = ["stock", "hsmall", "packed", "wide16", "vkstock"]
NAMES = {"stock": "stock HIP", "hsmall": "small patch", "packed": "packed kernel + small patch", "wide16": "Vulkan prototype", "vkstock": "stock Vulkan, 6 drafts"}
def block(d):
    runs, jobs, hw = load(d); out = {"speed": {}, "hw": {}, "profiles": sorted({j["profile"] for j in jobs} | {j["profile_end"] for j in jobs}), "tuned_seen": sorted({h["tuned"] for h in hw}),
        "start": min(j["t_job_start"] for j in jobs), "end": max(j["t_job_end"] for j in jobs)}
    for g, f in GROUPS:
        for s in ORDER:
            rs = [r for r in runs if f(r) and r["setting"] == s]
            if not rs: continue
            tok = sum(r["tokens"] for r in rs); ms = sum(r["predicted_ms"] for r in rs); steps = sum(r["steps"] for r in rs)
            e = sum(energy(hw, r["t_end"] - r["predicted_ms"] / 1000, r["t_end"]) for r in rs)
            er = sum(energy(hw, r["t_start"], r["t_start"] + r["prompt_ms"] / 1000) for r in rs); pt = sum(r["prompt_tokens"] for r in rs)
            out["speed"][f"{g}|{s}"] = {"runs": len(rs), "ms_per_step": round(ms / steps, 2), "each": [r["ms_per_step"] for r in rs], "tok_s": round(tok / ms * 1000, 2), "tokens": tok, "joule": round(e, 1),
                "tok_per_joule": round(tok / e, 4), "watt": round(e / ms * 1000, 1), "read_tok_s": round(pt / sum(r["prompt_ms"] for r in rs) * 1000, 1), "read_tok_per_joule": round(pt / er, 3) if er else None,
                "replies": sorted({r["reply"] for r in rs}), "finish": sorted({r["finish"] for r in rs})}
    for s in ORDER + ["all"]:
        win = [(j["t_job_start"], j["t_job_end"]) for j in jobs if s in (j["setting"], "all")]
        hs = [h for h in hw if h["busy"] >= 50 and any(a <= h["epoch"] <= b for a, b in win)]
        if not hs: continue
        c = lambda k: [h[k] for h in hs]
        out["hw"][s] = {"samples": len(hs), "watt": round(st.mean(c("power_W")), 1), "sclk_median": st.median(c("sclk")), "sclk_min": min(c("sclk")), "sclk_mean": round(st.mean(c("sclk"))), "mclk": sorted(set(c("mclk"))), "fclk_mean": round(st.mean(c("fclk"))),
            "fclk_top_share": round(sum(1 for x in c("fclk") if x == max(c("fclk"))) / len(hs), 2), "gpu_C_mean": round(st.mean(c("gpu_C")), 1), "gpu_C_max": max(c("gpu_C")), "cpu_C_mean": round(st.mean(c("cpu_C")), 1), "cpu_C_max": max(c("cpu_C")),
            "fan_mean": round(st.mean(c("fan_rpm"))), "fan_max": max(c("fan_rpm")), "cpu_MHz_mean": round(st.mean(c("cpu_MHz_mean")))}
    return out
def show(d):
    b = block(d); json.dump(b, open(d + "/summary.json", "w"), indent=1)
    print(f"block {d.rstrip('/').split('/')[-1]}: profiles of the jobs {b['profiles']}, seen by the logger {b['tuned_seen']}, {round((b['end'] - b['start']) / 60, 1)} minutes")
    print("\n| Test | Setting | Runs | ms per step | tok/s | Tokens per joule | W while generating | Reading tok/s | Replies |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for k, v in b["speed"].items():
        g, s = k.split("|"); each = "" if v["runs"] == 1 or g == "3 code prompts" else " (" + ", ".join(str(x) for x in v["each"]) + ")"
        print(f"| {g} | {NAMES[s]} | {v['runs']} | {v['ms_per_step']}{each} | {v['tok_s']} | {v['tok_per_joule']} | {v['watt']} | {v['read_tok_s']} | {' '.join(x[:6] for x in v['replies'])} {'' if v['finish'] == ['stop'] else v['finish']} |")
    print("\n| Setting, GPU busy | Samples | W | GPU clock median (min) MHz | Memory clock | Fabric clock mean (share at top) | GPU C mean (max) | CPU C mean (max) | Fan rpm mean (max) | CPU MHz |\n| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for s, v in b["hw"].items():
        print(f"| {NAMES.get(s, s)} | {v['samples']} | {v['watt']} | {v['sclk_median']:.0f} ({v['sclk_min']:.0f}) | {' '.join('%d' % x for x in v['mclk'])} | {v['fclk_mean']} ({v['fclk_top_share']}) | {v['gpu_C_mean']} ({v['gpu_C_max']:.0f}) | {v['cpu_C_mean']} ({v['cpu_C_max']:.0f}) | {v['fan_mean']} ({v['fan_max']:.0f}) | {v['cpu_MHz_mean']} |")
def heat(d):
    runs, jobs, hw = load(d); rs = [r for r in runs if r["kind"] == "heat"]; t0 = rs[0]["t_start"]; t1 = rs[-1]["t_end"]; out = []
    print(f"heat check {d.rstrip('/').split('/')[-1]}: profile {sorted({r['profile'] for r in rs})}, {len(rs)} requests in {t1 - t0:.0f} s, replies {sorted({r['reply'][:6] for r in rs})}")
    print("\n| Seconds | Requests | ms per step mean (min to max) | tok/s | W | GPU clock median (min) | Fabric clock mean | GPU C | CPU C | Fan rpm |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    a = t0
    while a < t1 - 5:
        b = min(a + 30, t1); q = [r for r in rs if a <= r["t_end"] - r["predicted_ms"] / 2000 < b]; hs = [h for h in hw if a <= h["epoch"] < b]
        if q and hs:
            m = [r["ms_per_step"] for r in q]; row = {"from": round(a - t0), "ms": round(st.mean(m), 2), "tok_s": round(sum(r["tokens"] for r in q) / sum(r["predicted_ms"] for r in q) * 1000, 1), "watt": round(st.mean(h["power_W"] for h in hs), 1),
                "sclk": st.median(h["sclk"] for h in hs), "gpu_C": round(st.mean(h["gpu_C"] for h in hs), 1), "fan": round(st.mean(h["fan_rpm"] for h in hs))}; out.append(row)
            print(f"| {a - t0:.0f} to {b - t0:.0f} | {len(q)} | {row['ms']} ({min(m)} to {max(m)}) | {row['tok_s']} | {row['watt']} | {row['sclk']:.0f} ({min(h['sclk'] for h in hs):.0f}) | {st.mean(h['fclk'] for h in hs):.0f} | {row['gpu_C']} | {st.mean(h['cpu_C'] for h in hs):.1f} | {row['fan']} |")
        a = b
    f, l = out[0], out[-1]; json.dump({"slices": out, "requests": len(rs)}, open(d + "/summary.json", "w"), indent=1)
    print(f"\nfirst slice to last slice: ms per step {f['ms']} to {l['ms']} ({(l['ms'] / f['ms'] - 1) * 100:+.1f}%), W {f['watt']} to {l['watt']}, GPU clock {f['sclk']:.0f} to {l['sclk']:.0f}, GPU C {f['gpu_C']} to {l['gpu_C']}, fan {f['fan']} to {l['fan']}")
def compare(a, p, c):
    A, P, C = block(a), block(p), block(c)
    print("| Test | Setting | ms per step: balanced 1 / balanced 2 (noise) | performance | Against balanced mean | tok/s: balanced 1 / 2 | performance | Tokens per joule: balanced 1 / 2 | performance |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for k in A["speed"]:
        if k not in P["speed"] or k not in C["speed"]: continue
        x, y, z = A["speed"][k], P["speed"][k], C["speed"][k]; g, s = k.split("|"); m = (x["ms_per_step"] + z["ms_per_step"]) / 2
        print(f"| {g} | {NAMES[s]} | {x['ms_per_step']} / {z['ms_per_step']} ({abs(x['ms_per_step'] - z['ms_per_step']):.2f}) | {y['ms_per_step']} | {(y['ms_per_step'] / m - 1) * 100:+.1f}% | {x['tok_s']} / {z['tok_s']} | {y['tok_s']} | {x['tok_per_joule']} / {z['tok_per_joule']} | {y['tok_per_joule']} |")
    print("\n| Setting, GPU busy | W: balanced 1 / 2 | performance | GPU clock median: balanced 1 / 2 | performance | GPU C mean (max): balanced 1 / 2 | performance | CPU C max: balanced 1 / 2 | performance | Fan rpm: balanced 1 / 2 | performance |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for s in A["hw"]:
        if s not in P["hw"] or s not in C["hw"]: continue
        x, y, z = A["hw"][s], P["hw"][s], C["hw"][s]
        print(f"| {NAMES.get(s, s)} | {x['watt']} / {z['watt']} | {y['watt']} | {x['sclk_median']:.0f} / {z['sclk_median']:.0f} | {y['sclk_median']:.0f} | {x['gpu_C_mean']} ({x['gpu_C_max']:.0f}) / {z['gpu_C_mean']} ({z['gpu_C_max']:.0f}) | {y['gpu_C_mean']} ({y['gpu_C_max']:.0f}) | {x['cpu_C_max']:.0f} / {z['cpu_C_max']:.0f} | {y['cpu_C_max']:.0f} | {x['fan_mean']} / {z['fan_mean']} | {y['fan_mean']} |")
if sys.argv[1] == "--heat": heat(sys.argv[2])
elif sys.argv[1] == "--compare": compare(*sys.argv[2:5])
else: show(sys.argv[1])
