#!/usr/bin/env python3
"""Computes the tables of README.md from the files beside it. Standard library only."""
import collections, csv, json, os, statistics as st
D = os.path.dirname(os.path.abspath(__file__))
def rows(n): return list(csv.DictReader(open(os.path.join(D, n))))
def group(v, *k):
    g = collections.defaultdict(list)
    for r in v: g[tuple(r[x] for x in k)].append(r)
    return g
def head(t, *c): print(f"\n{t}\n| " + " | ".join(c) + " |\n|" + " --- |" * len(c))
def line(*c): print("| " + " | ".join(str(x) for x in c) + " |")

R = [r for r in map(json.loads, open(os.path.join(D, "reads.jsonl"))) if not r["warm_up"]]; G = group(R, "build", "prompt_tokens", "setting"); B = group(rows("read-batches.csv"), "build", "prompt_tokens", "setting")
head("Reading: medians in tok/s, full batches of 512 rows in ms", "Build", "Prompt", "Setting", "Reads", "tok/s", "Against wide", "Full batch, median", "Batches", "Saved per batch against wide, round by round (difference of the means)", "Median", "Share")
for (b, n, s), v in G.items():
    m = st.median(r["tok_s"] for r in v); w = st.median(r["tok_s"] for r in G["C1" if b == "C2" else b, n, "wide"]); q = B.get((b, str(n), s), []); by = lambda x: {k: st.mean(float(r["ms"]) for r in c) for (k,), c in group(B[b, str(n), x], "round").items()}
    d = [by("wide")[k] - by(s)[k] for k in sorted(by(s))] if q and s != "wide" else []
    line(b, n, s, len(v), f"{m:.1f}", f"{100 * (m / w - 1):+.1f}%", f"{st.median(float(r['ms']) for r in q):.1f}" if q else "", len(q) or "", ", ".join(f"{x:.1f}" for x in d), f"{st.median(d):.1f}" if d else "", f"{100 * st.median(d) / st.mean(float(r['ms']) for r in B[b, str(n), 'wide']):.1f}%" if d else "")

T = group(rows("layer-times.csv"), "run", "nodes", "rows", "setting"); us = lambda k: {r["repeat"]: float(r["us_per_layer"]) for r in T[k]}
head("One layer through the dispatch, us; saved = median of the paired differences against separate", "Run", "Nodes", "Rows", "Setting", "Median", "Saved", "Saved in 51 layers, ms", "Repeats")
for k in T:
    a, b = us(k[:3] + ("separate",)), us(k); d = st.median(a[i] - b[i] for i in b); line(*k, f"{st.median(b.values()):,.0f}", "" if k[3] == "separate" else f"{d:.0f}", "" if k[3] == "separate" else f"{51 * d / 1e3:.1f}", len(b))

print("\nBits, small shapes:"); [print(" ", dict(r)) for r in rows("bits-small-shapes.csv")]
for (b, c), v in group(rows("bits-real-weights.csv"), "build", "compared").items(): print(f"Bits, real weights, build {b}, {c}: {len(v)} cases, {sum(int(r['values']) for r in v):,} values, {sum(int(r['values_differing']) for r in v)} differ")
H = group(rows("logits-hashes.csv"), "rows"); print("Whole model, different hashes over the four settings, by rows:", {k[0]: len({r["sha256_of_tokens_and_logits"] for r in v}) for k, v in H.items()})
for (f, g, s), v in group(rows("dispatch.csv"), "replay_fix", "graph", "setting").items():
    w = [r for r in v if r["case"].startswith("view:")]; print(f"Dispatch, {f} replay fix | {g} | {s}: {sum(r['verdict'] == 'ok' for r in v)} of {len(v)} right; views {sum(r['verdict'] == 'ok' for r in w)} of {len(w)}")
print("Registers:", [(r["kernel"], r["vector_registers"], "waves per SIMD " + r["waves_per_simd"], "spills " + r["vector_spills"]) for r in rows("registers.csv")])
