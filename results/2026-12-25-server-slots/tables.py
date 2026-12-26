#!/usr/bin/env python3
"""Computes the tables of README.md from the files beside it. Standard library only."""
import collections, csv, json, os, statistics as st
D = os.path.dirname(os.path.abspath(__file__))
def rows(n): return list(csv.DictReader(open(os.path.join(D, n))))
def head(t, *c): print(f"\n{t}\n| " + " | ".join(c) + " |\n|" + " --- |" * len(c))
def line(*c): print("| " + " | ".join(str(x) for x in c) + " |")

S = collections.defaultdict(list)
for r in rows("steps.csv"): S[r["setting"]].append(r)
head("Full steps: median time from one step to the next with the same slots and rows, no prompt rows", "Setting", "Slots", "Rows per slot", "Pieces", "ms", "Steps")
for s, v in S.items():
    G = collections.defaultdict(list)
    for a, b in zip(v, v[1:]):
        x = [p.split(":") for p in a["rows_by_slot"].split()]; n = {c for _, c in x}
        if a["prompt_rows"] == b["prompt_rows"] == "0" and a["rows_by_slot"] == b["rows_by_slot"] and a["rows_by_piece"].count("+") == b["rows_by_piece"].count("+") and len(n) == 1: G[" ".join(k for k, _ in x), n.pop(), a["rows_by_piece"].count("+") + 1].append(float(a["ms_to_next_step"]))
    for k, w in sorted(G.items()):
        if len(w) > 1: line(s, *k, f"{st.median(w):.1f}", len(w))

A = collections.defaultdict(list)
for r in rows("answers.csv"): A[r["setting"]].append(r)
head("Answers against the build without the patches", "Setting", "Same tokens", "Longer answers (over 8 tokens) with the same tokens", "Others part after", "Code words wrong")
for s, v in A.items():
    e = lambda r: r["equal_tokens_to_the_build_without_the_patches"] == r["tokens"] and r["hash_of_tokens"] == next(q for q in A["without the patches"] if all(q[k] == r[k] for k in ("traffic", "slot", "number", "tokens_asked")))["hash_of_tokens"]; w = [r for r in v if int(r["tokens"]) > 8]
    line(s, f"{sum(map(e, v))} of {len(v)}", f"{sum(map(e, w))} of {len(w)}", ", ".join(r["equal_tokens_to_the_build_without_the_patches"] for r in w if not e(r)), sum(r["only_its_own_code_word"] == "NO" for r in v))

I = [json.loads(l) for l in open(os.path.join(D, "isolation.jsonl"))]; by = lambda a, k=None: [r for r in I if r["arm"] == a and (k is None or r["kind"] == k)]
mark = lambda x: (x["largest_logit_difference"], x["kl"], x["changed_tokens"], x["same_bits"]); n = same = 0
for a, b in zip(by("split", "joint"), by("gaps", "joint")):
    if b["prompts"] == "window wrapped" and len({x["rows"] for x in b["slots"]}) == 1: n += len(b["slots"]); same += sum(mark(x) == mark(y) for x, y in zip(a["slots"], b["slots"]))
print(f"\nWrapped windows: {same} of {n} results of slots have the same marks with gaps as with stock's pieces")
for a in ("split", "gaps"):
    for r in by(a):
        if r["kind"] != "joint": print(f"{a}, {r['kind']}: same bits in {[x['slot'] for x in r['slots'] if x['same_bits']]}, compared {[x['slot'] for x in r['slots'] if x['rows_compared']]}")
    print(f"{a}: largest logit difference to the same slot alone: {max(x['largest_logit_difference'] for r in by(a, 'joint') for x in r['slots']):.2f}")
for r in [by("gaps", "joint")[0]] + [r for r in I if r["arm"].startswith("planted")]: print(f"first step, {r['arm']}: largest logit difference by slot { {x['slot']: round(x['largest_logit_difference'], 3) for x in r['slots']} }")
