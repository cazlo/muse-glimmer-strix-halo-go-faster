#!/usr/bin/env python3
"""Time single products with test-backend-ops, settings in alternating order, and compare the values with the first setting.
usage: variants.py OUTDIR REPEATS PARAM_REGEX NAME=BINARY[;ENV=VALUE...] ...   Writes runs.csv, prints a markdown table and value differences.
Every run starts a new process; the order reverses with each repeat. The dumps are kept only for the last repeat."""
import array, math, os, re, statistics as st, subprocess, sys
from collections import defaultdict
out, reps, rx = sys.argv[1], int(sys.argv[2]), sys.argv[3]; V = []
for a in sys.argv[4:]:
    name, rest = a.split("=", 1); b, *env = rest.split(";"); V.append((name, b, dict(e.split("=", 1) for e in env)))
os.makedirs(out, exist_ok=True); g = defaultdict(list); paths = defaultdict(set)
with open(out + "/runs.csv", "a") as raw:
    for rep in range(reps):
        for name, b, env in (V if rep % 2 == 0 else V[::-1]):
            d = f"{out}/dump-{name}"; os.makedirs(d, exist_ok=True)
            p = subprocess.run([b, "perf", "-b", "Vulkan0", "-o", "MUL_MAT", "-p", rx], env={**os.environ, **env, "TEST_MUL_MAT_DUMP": d, "GGML_VK_LOG_MUL_MAT": "1"}, capture_output=True, text=True)
            if p.returncode: print(f"# {name}: exit {p.returncode}: {p.stderr[-500:]}")
            for l in p.stderr.splitlines():
                m = re.search(r"vk_mul_mat\t.*M=(\d+) N=(\d+) K=(\d+).*path=(\S+)", l)
                if m: paths[(name, int(m[1]), int(m[3]), int(m[2]))].add(m[4] + " " + " + ".join(re.findall(r"\| ((?:matmul|mul_mat_vec|mul_mat_q4k_wide)\S*)", l)[:4]))
            for r in re.finditer(r"MUL_MAT\((type_a=\S+,mats=\d+)\):\s+\d+ runs -\s+([\d.]+) us/run", p.stdout):
                q = dict(x.split("=") for x in r[1].split(",")); k = (q["type_a"], int(q["m"]), int(q["k"]), int(q["n"]))
                g[(k, name)].append(float(r[2])); raw.write(",".join(map(str, (rep, name, *k, q["mats"], r[2]))) + "\n"); raw.flush()
names = [v[0] for v in V]
print("Median microseconds per product (half the range between repeats), and time against " + names[0] + "\n\n| Type | Output x input | Rows | " + " | ".join(names) + " |\n| --- | --- | ---: |" + " ---: |" * len(names))
for k in sorted({k for k, _ in g}, key=lambda k: (k[0] != "q4_K", -k[1] * k[2], k[1], k[3])):
    c = []; base = st.median(g[(k, names[0])]) if g[(k, names[0])] else math.nan
    for n in names:
        v = g[(k, n)]; c.append(f"{st.median(v):.0f} ({(max(v) - min(v)) / 2:.0f}) {st.median(v) / base:.2f}" if v else "-")
    print(f"| {k[0]} | {k[1]} x {k[2]} | {k[3]} | " + " | ".join(c) + " |")
print("\nPaths taken:")
for k, v in sorted(paths.items(), key=lambda x: (names.index(x[0][0]), x[0][1:])): print(f"- {k[0]} {k[1]}x{k[2]} n={k[3]}: " + " / ".join(sorted(v)))
def load(p):
    a = array.array("f"); a.frombytes(open(p, "rb").read()); return a
print(f"\nValues against {names[0]} at the same rows: normalized mean squared error, largest difference over largest value")
for f in sorted(os.listdir(f"{out}/dump-{names[0]}")):
    a = load(f"{out}/dump-{names[0]}/{f}")[:4_000_000]; res = []
    for n in names[1:]:
        p = f"{out}/dump-{n}/{f}"
        if not os.path.exists(p): continue
        x = load(p)[:4_000_000]; e = s = mx = top = 0.0
        for u, w in zip(a, x): dd = u - w; e += dd * dd; s += u * u; mx = max(mx, abs(dd)); top = max(top, abs(u))
        res.append(f"{n} {'identical' if mx == 0 and s > 0 else f'{e / s:.1e} {mx / top:.1e}'}" if s and math.isfinite(e) else f"{n} BAD (sum {s}, err {e})")
    print(f"- {f[:-4]}: " + "; ".join(res))
