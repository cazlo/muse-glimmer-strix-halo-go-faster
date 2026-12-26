#!/usr/bin/env python3
"""Checks one attention call of the drafter that was run with four different neighbours (needs numpy).

The first slot's queries, mask, visible keys and visible values are the same bits in all four runs
(attention-inputs.jsonl). Its results are not. Question: does every changed output follow a sign change of a
masked value that shares a pair (cell XOR 1) with a visible cell? XOR 2 and XOR 4 are the controls.

usage: attention-signs.py [attention-check.npz]"""
import itertools, os, sys
import numpy as np

D = np.load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "attention-check.npz"))
visible, cells, near = D["visible"], D["cells"], D["near_cells"]
bits = D["result_bits_xor_first"].copy()
bits[1:] ^= bits[0]
result = bits.view(np.float32)                                              # run, query, head, component
shape = (4, len(cells), 8, 128)                                             # run, cell, key/value head, component
negative = np.unpackbits(D["negative"], count=int(np.prod(shape))).reshape(shape).astype(int)
print(f"{visible.sum()} of {len(visible)} cells visible; {result[0].size} outputs per run")

def check(xor):
    partner = np.flatnonzero(~visible & visible[np.arange(len(visible)) ^ xor])
    n = dict(changed=0, unexplained=0, one=0, one_follows=0, quiet=0, quiet_changed=0)
    for a, b in itertools.combinations(range(4), 2):
        sign = (negative[a] - negative[b])[np.isin(cells, partner)]         # +1: became positive, -1: became negative
        sign = np.repeat(sign, 4, axis=1)[:, None]                          # four query heads share a key/value head
        delta = result[b] - result[a]
        follows, changed, flips = (sign * delta[None] > 0).any(0), delta != 0, np.broadcast_to((sign != 0).sum(0), delta.shape)
        n["changed"] += changed.sum(); n["unexplained"] += (changed & ~follows).sum()
        n["one"] += (changed & (flips == 1)).sum(); n["one_follows"] += (changed & follows & (flips == 1)).sum()
        n["quiet"] += (flips == 0).sum(); n["quiet_changed"] += (changed & (flips == 0)).sum()
    print(f"XOR {xor}: {len(partner)} masked cells beside a visible one. Changed outputs over the six pairs of runs: {n['changed']}, not explained by a sign change: {n['unexplained']}. "
          f"With exactly one sign change {n['one_follows']} of {n['one']} follow its direction. Without a sign change {n['quiet_changed']} of {n['quiet']} outputs changed.")

for x in (1, 2, 4):
    check(x)
delta = np.abs(result[1] - result[0])
print(f"runs 0 and 1: {(delta > 0).sum()} outputs differ ({100 * (delta > 0).mean():.2f}%), by at most {delta.max():.7f}")
v = D["near_values"]; i = list(near).index(307)
print("example: value of masked cell 307, head 7, component 24:", v[0, i, 7, 24], "->", v[1, i, 7, 24], "; output of query 1, head 29:", result[0, 1, 29, 24], "->", result[1, 1, 29, 24])
