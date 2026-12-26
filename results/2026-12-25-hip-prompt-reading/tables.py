#!/usr/bin/env python3
"""Computes the tables of README.md from the files beside it. Needs numpy; about 10 seconds, most of it for the intervals."""
import collections, csv, json, math, os, statistics as st
import numpy as np
D = os.path.dirname(os.path.abspath(__file__))
def rows(n): return list(csv.DictReader(open(os.path.join(D, n))))
def lines(n): return [json.loads(l) for l in open(os.path.join(D, n))]
def group(v, *k):
    g = collections.defaultdict(list)
    for r in v: g[tuple(r[x] for x in k)].append(r)
    return g
def pct(a, b): return f"{100 * (b / a - 1):+.1f}%"
def head(t, *c): print(f"\n{t}\n| " + " | ".join(c) + " |\n|" + " --- |" * len(c))
def line(*c): print("| " + " | ".join(str(x) for x in c) + " |")

R = [r for r in lines("reads.jsonl") if not r["warm_up"]]; B = group(rows("read-batches.csv"), "setting", "prompt_tokens")
G = group([r for r in R if r["series"] == "wide"], "prompt_tokens", "setting")
head("Reading, wide kernel: medians in tok/s, full batches of 512 as means in ms", "Prompt", "Setting", "tok/s", "Against switches off", "Reads", "ms per full batch", "Batches")
for (n, s), v in sorted(G.items()):
    m = st.median(r["tok_s"] for r in v); b = [float(r["ms"]) for r in B[s, str(n)]]
    line(n, s, f"{m:.1f}", pct(st.median(r["tok_s"] for r in G[n, "stock"]), m), len(v), f"{st.mean(b):.0f}", len(b))

G = group([r for r in R if r["series"] == "fusion"], "prompt_tokens", "server_start", "setting"); ms = lambda v: st.mean(512e3 / r["tok_s"] for r in v); T = lambda v: st.mean(r["tok_s"] for r in v)
head("Reading, fusion: pairs of server starts, ms per 512 tokens", "Prompt", "Pair", "Stock, ms", "Fused, ms", "Saved, ms", "Stock, tok/s", "Fused, tok/s"); saved = collections.defaultdict(list)
for n, p in sorted({k[:2] for k in G}):
    a, b = G[n, p, "stock"], G[n, p, "fused"]; saved[n].append((ms(a) - ms(b), ms(a), T(a), T(b))); line(n, p, f"{ms(a):.1f}", f"{ms(b):.1f}", f"{ms(a) - ms(b):.1f}", f"{T(a):.1f}", f"{T(b):.1f}")
for n, v in saved.items(): s, a, x, y = (st.mean(c) for c in zip(*v)); print(f"{n} tokens: saved {s:.1f} of {a:.1f} ms per 512 tokens ({100 * s / a:.1f}%), {x:.1f} to {y:.1f} tok/s")

NAME = {("19968", "6656"): "FFN gate, up", ("6656", "19968"): "FFN down", ("4096", "6656"): "Q, output gate", ("6656", "4096"): "attention output (O)", ("6656", "33280"): "drafter's input projection"}
G = group(rows("products.csv"), "build", "weight_rows", "k", "rows", "variant"); M = lambda *k: st.median(float(r["us"]) for r in G[k])
head("Products alone, medians of 5 in us, rounding of the activations included", "Build", "Product", "Rows", "Stock", "Wide", "Wide / stock", "Tile 64 x 128")
for b, m, k, n in sorted({x[:4] for x in G}, key=lambda x: (x[0] == "earlier", x[1] + "x" + x[2], int(x[3]))):
    s, w, o = (M(b, m, k, n, v) for v in ("stock", "wide", "wide-64x128")); line(b, NAME[m, k], n, f"{s:,.0f}", f"{w:,.0f}", f"{w / s:.2f}", f"{o:,.0f}")

C = rows("check-fp64.csv"); print("\nSingle products against FP64, limits from stock"); f = [r for r in C if r["verdict"] != "ok"]
print(f"{len(C)} rows, {len(f)} failed: {sorted({r['case'] for r in f})}, rows {sorted({int(r['rows']) for r in f})}, largest error {f[0]['max']} against {f[0]['limit_max']}, values that differ from the 3-to-16-row kernel in all rows: {sum(int(r['values_differing_from_16_row_kernel']) for r in C)}")
print(f"guard values intact in {sum(r['guard_values'] == 'ok' for r in C)} rows, values that are not finite: {sum(int(r['not_finite']) for r in C)}, reasons of the failures: {sorted({r['over_limit'] for r in f})}")
O = rows("check-fp64-first-run.csv"); same = all(a[k] == b[k] for a, b in zip(O, C) for k in ("case", "rows", "variant", "verdict")) and all(a[k] == f"{float(b[k]):.6g}" for a, b in zip(O, C) for k in ("rms", "limit_rms", "max", "limit_max"))
print(f"first run: {len(O)} rows, same errors, limits and verdicts: {same}")

L = np.load(os.path.join(D, "logits.npz")); U = (32, 64, 256, 504, 512); met = lambda s, u: (int(L[f"flip_{s}_{u}"].sum()), float(L[f"kl_{s}_{u}"].astype("f8").mean()), float(np.sort(L[f"kl_{s}_{u}"].ravel())[math.ceil(0.99 * L[f"kl_{s}_{u}"].size) - 1]))
lim = [1.25 * max(met("stock", u)[i] for u in U) for i in range(3)]; lim[0] = math.floor(lim[0]); rng = np.random.default_rng(42)
print(f"\nWhole model against the FP32 reference; limits: {lim[0]} changed tokens, mean KL {lim[1]:.6f}, p99 KL {lim[2]:.5f}")
head("", "Rows", "Changed tokens, stock / wide", "only stock / only wide", "Mean KL x 1e-4, stock / wide", "Change", "95% interval of wide - stock, x 1e-4", "wide - stock per text, x 1e-4", "p99 KL x 1e-3, stock / wide", "Limits")
for u in (24,) + U:
    a, b = met("stock", u), met("wide", u); q = (L[f"kl_wide_{u}"].astype("f8") - L[f"kl_stock_{u}"]) * 1e4; v = q.ravel(); fs, fw = L[f"flip_stock_{u}"], L[f"flip_wide_{u}"]
    t = np.concatenate([v[rng.integers(0, v.size, (500, v.size))].mean(1) for _ in range(20)]); lo, hi = np.quantile(t, (0.025, 0.975))
    line(u, f"{a[0]} / {b[0]}", f"{int((fs & ~fw).sum())} / {int((fw & ~fs).sum())}", f"{a[1] * 1e4:.2f} / {b[1] * 1e4:.2f}", pct(a[1], b[1]), f"{lo:+.2f} to {hi:+.2f}", ", ".join(f"{x:+.2f}" for x in q.mean(1)), f"{a[2] * 1e3:.2f} / {b[2] * 1e3:.2f}", "not set beforehand" if u == 24 else "pass" if all(x <= y for x, y in zip(b, lim)) else "FAIL")

E = group(lines("decode.jsonl"), "pair"); q = [next(r["ms_per_step"] for r in v if r["setting"] == "wide") / next(r["ms_per_step"] for r in v if r["setting"] == "packed") for v in E.values()]
print(f"\n16-row steps, wide / without wide, {len(q)} pairs: {[round(x, 4) for x in q]}, median {st.median(q):.4f}; {len({r['reply'] for v in E.values() for r in v})} different answer(s)")
print("Greedy text, equal tokens:", ", ".join(f"{r['text']} {r['equal_tokens']} of {r['tokens']}" for r in rows("greedy.csv")))

G = group(lines("agents.jsonl"), "agents", "drafts", "text"); step = lambda v: sum(r["ms_step"] * r["steps_timed"] for r in v if r["steps_timed"]) / sum(r["steps_timed"] for r in v)
per = lambda v: sum(s["tokens"] for r in v for s in r["slots"]) / sum(s["steps"] for r in v for s in r["slots"])
head("Several slots: an ESTIMATE. tok/s = slots x tokens per step of whole answers / time of a full step while thinking", "Slots x drafts", "Rows", "Full step while thinking, ms (steps)", "Full steps timed in code", "Tokens per step, thinking / code", "Thinking, tok/s", "Code, tok/s")
for a, n in sorted({k[:2] for k in G}):
    t, c = G[a, n, "think"], G[a, n, "code"]; line(f"{a} x {n}", a * (n + 1), f"{step(t):.1f} ({sum(r['steps_timed'] for r in t)})", sum(r["steps_timed"] for r in c), f"{per(t):.2f} / {per(c):.2f}", f"{a * per(t) / step(t) * 1e3:.0f}", f"{a * per(c) / step(t) * 1e3:.0f}")

F = rows("fusion-bits.csv"); print(f"\nFusion, same bits: {sum(r['hash_switch_off'] == r['hash_switch_on'] for r in F)} of {len(F)} comparisons, {collections.Counter(r['test'] for r in F)}")
G = group(rows("fusion-products.csv"), "rows", "setting"); head("Fusion, gate + up + SwiGLU alone: medians of three pairs in us", "Rows", "Stock", "Fused", "Saved in 51 layers, ms (mean of the pairs)")
for n in ("17", "64", "256", "512"):
    a, b = ([float(r["median_us"]) for r in G[n, s]] for s in ("stock", "fused")); line(n, f"{st.median(a):,.0f}", f"{st.median(b):,.0f}", f"{51 * (st.mean(a) - st.mean(b)) / 1e3:.1f}")
print("Fusion, one answer:", [(r["setting"], r["ms_per_step"], r["reply"]) for r in lines("fusion-answer.jsonl")])

T = rows("trace-batches.csv"); q = [c for c in T[0] if c.startswith("products")]
head("Where the time goes without the wide kernel, one full batch, medians in ms", "First token", "Batches", "Total", "Q4_K products", "Share", "Attention, 13 global layers", "Attention, 39 sliding layers", "Everything else")
for name, sel in (("1,024 (2K prompt)", lambda r: r["read"] == "1" and r["first_token"] == "1024"),) + tuple((f"about {k}K", lambda r, k=k: r["read"] == "2" and abs(int(r["first_token"]) - k * 1000) <= 1000) for k in (20, 30, 45)) + (("from 59K", lambda r: r["read"] == "2" and int(r["first_token"]) >= 59000),):
    v = [r for r in T if sel(r)]; m = lambda c: st.median(sum(float(r[x]) for x in c) for r in v); t = m(["total_ms"]); p = m(q); g, s = m(["attention 13 global layers"]), m(["attention 39 sliding layers"]); line(name, len(v), f"{t:.0f}", f"{p:.0f}", f"{100 * p / t:.0f}%", f"{g:.0f}", f"{s:.0f}", f"{t - p - g - s:.0f}")
