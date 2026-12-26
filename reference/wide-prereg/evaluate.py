#!/usr/bin/env python3
"""Results: ID/stock.json and ID/wide.json of vk_logits_check with every row count, ID/SETTING-ROWS.tsv of perpos.
evaluate.py --verify DIR | --shell DIR | --stock DIR RESULTS LIBRARY MODEL | --run DIR RESULTS | --self-test: the rule of prereg.json, standard library only"""
import hashlib, json, math, os, random, sys, tempfile
class NonFinite(ValueError): pass
def pre(d):
    p = json.load(open(d + "/prereg.json"))
    for x in p["pieces"]:
        if hashlib.sha256(open(f"{d}/texts/{x['file']}", "rb").read()).hexdigest() != x["sha256"]: sys.exit("text changed: " + x["file"])
    return p
def p99(v): return sorted(v)[max(0, math.ceil(0.99 * len(v)) - 1)]
def load(f, n):
    r = [l.split("\t") for l in open(f).read().splitlines()[1:]]
    if len(r) < n or [int(x[0]) for x in r[:n]] != list(range(n)): raise ValueError(f"{f}: positions missing")
    if any(int(x[3]) for x in r) or not all(math.isfinite(float(x[1])) for x in r): raise NonFinite(f"{f}: values that are not finite")
    return [(float(x[1]), int(x[2])) for x in r[:n]], [float(x[1]) for x in r], sum(int(x[2]) for x in r)
def mcnemar(a, b):
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)
def collect(d, res, settings):
    "reads and checks the results of the given settings"
    p = pre(d); n = p["scored_positions"]; ubs = p["ubs"]; D = {}; sha = {"stock": set(), "wide": set()}; refs = {}
    env = {s: dict(x.split("=") for x in p[s + "_env"].split()) for s in ("stock", "wide")}
    if os.path.exists(res + "/boots.txt") and len({l.split(" ", 1)[1] for l in open(res + "/boots.txt").read().splitlines()}) != 1: raise ValueError("the machine was rebooted between the runs")
    for s in settings:
        for u in ubs:
            D[s, u] = []
            for x in p["pieces"]:
                f = f"{res}/{x['id']}/{s}-{u}"; rows, kls, fl = load(f + ".tsv", n); j = json.load(open(f"{res}/{x['id']}/{s}.json")); v = [y for y in j["results"] if y["ub"] == u]; pv = j["provenance"]
                if len(v) != 1 or sorted(y["ub"] for y in j["results"]) != sorted(ubs) or j["fault_mode"] != "none": raise ValueError(f + ": not the frozen row counts")
                v = v[0]; want = x["target_tokens"] // u * u
                if j["n_tokens_ref"] != x["target_tokens"] or v["n_eval"] != want or len(kls) != want: raise ValueError(f + ": wrong number of tokens")
                if v["vs_ref"]["changed_greedy_count"] != fl or abs(v["vs_ref"]["mean_kl"] - sum(kls) / len(kls)) > 1e-6: raise ValueError(f + ": table and tool disagree")
                if {k: w for k, w in pv["vk_env"].items() if k.startswith(("GGML_HIP_", "GGML_CUDA_")) and k != "GGML_HIP_GLIMMER_Q4K_STATS"} != env[s]: raise ValueError(f + ": other switches")
                if list(j["ref_meta"]["texts_sha256"].values()) != [x["sha256"]] or refs.setdefault(x["id"], j["ref_logits_sha256"]) != j["ref_logits_sha256"]: raise ValueError(f + ": other reference")
                sha[s].add((pv["libggml_hip_sha256"], pv["libllama_sha256"], pv["model_gguf_sha256"])); D[s, u] += rows
    if any(len(sha[s]) != 1 for s in settings): raise ValueError(f"more than one library: {sha}")
    return p, D, sha
def limits(D, ubs):
    M = {k: {"flips": sum(f for _, f in v), "mean_kl": sum(a for a, _ in v) / len(v), "p99_kl": p99([a for a, _ in v])} for k, v in D.items()}
    lim = {m: 1.25 * max(M["stock", u][m] for u in ubs) for m in ("flips", "mean_kl", "p99_kl")}; lim["flips"] = math.floor(lim["flips"])
    if not all(math.isfinite(x) and x > 0 for x in lim.values()): raise ValueError(f"limits that make no sense: {lim}")
    return M, lim
def stock(d, res, library, model):
    "stock alone, before the wide kernel runs: complete, from the pinned library and model, with limits that can be used"
    p, D, sha = collect(d, res, ("stock",)); (lib, _, mod), = sha["stock"]
    if lib != library or mod != model: raise ValueError(f"stock ran with another library or model: {lib}, {mod}")
    lim = limits(D, p["ubs"])[1]; json.dump(lim, open(res + "/limits.json", "w")); print("limits from stock:", lim)
def run(d, res, boot=10000):
    p, D, sha = collect(d, res, ("stock", "wide")); ubs = p["ubs"]; M, lim = limits(D, ubs); ok = True
    if os.path.exists(res + "/limits.json") and json.load(open(res + "/limits.json")) != lim: raise ValueError("the limits are not those frozen from stock")
    print(f"{len(D['stock', ubs[0]])} positions; limits: flips {lim['flips']}, mean KL {lim['mean_kl']:.6f}, p99 KL {lim['p99_kl']:.5f}\n\n| rows | setting | flips | mean KL | p99 KL | |\n|---:|---|---:|---:|---:|---|")
    for u in ubs:
        for s in ("stock", "wide"):
            m = M[s, u]; bad = [k for k in lim if m[k] > lim[k]] if s == "wide" else []; ok &= not bad
            print(f"| {u} | {s} | {m['flips']} | {m['mean_kl']:.6f} | {m['p99_kl']:.5f} | {'' if s == 'stock' else 'FAIL ' + ', '.join(bad) if bad else 'pass'} |")
    print("\n| rows | both | stock only | wide only | p | mean KL, wide - stock | 95% |\n|---:|---:|---:|---:|---:|---:|---|"); rng = random.Random(42)
    for u in ubs:
        a, b = D["stock", u], D["wide", u]; so = sum(x[1] and not y[1] for x, y in zip(a, b)); wo = sum(y[1] and not x[1] for x, y in zip(a, b)); q = [y[0] - x[0] for x, y in zip(a, b)]
        t = sorted(sum(rng.choices(q, k=len(q))) / len(q) for _ in range(boot))
        print(f"| {u} | {sum(x[1] and y[1] for x, y in zip(a, b))} | {so} | {wo} | {mcnemar(so, wo):.3f} | {sum(q) / len(q):+.2e} | {t[int(0.025 * (boot - 1))]:+.2e} to {t[math.ceil(0.975 * (boot - 1))]:+.2e} |")
    print("\nVERDICT", "PASS" if ok else "FAIL"); return ok
def selftest():
    d = os.path.dirname(os.path.abspath(__file__)); p = pre(d)
    def make(t, fault=None):
        r = random.Random(3)
        for x in p["pieces"]:
            os.makedirs(f"{t}/{x['id']}")
            for s in ("stock", "wide"):
                w = s == "wide"; R = []
                for u in p["ubs"]:
                    n = 2048 // u * u; k = [r.expovariate(1 / 2e-4) * (1.6 if fault == "kl" and w and u == 504 else 1) for _ in range(n)]; f = [int(r.random() < (0.006 if fault == "flips" and w and u == 64 else 0.002)) for _ in range(n)]
                    if fault == "nan" and w and u == 32: k[5] = float("nan")
                    open(f"{t}/{x['id']}/{s}-{u}.tsv", "w").write("pos\tkl\tflipped\tbad\tmargin\n" + "".join(f"{i}\t{a:.12g}\t{b}\t0\t1\n" for i, (a, b) in enumerate(zip(k, f))))
                    if not (fault == "missing" and w and u == 256): R.append({"ub": u, "n_eval": n, "vs_ref": {"changed_greedy_count": sum(f) + (fault == "tool"), "mean_kl": sum(k) / n}})
                env = dict(e.split("=") for e in p[s + "_env"].split()); env.update({"GGML_HIP_GLIMMER_Q4K_STATS": "1"} if w else {}); env.pop("GGML_HIP_GLIMMER_Q4K_WIDE", None) if fault == "env" else 0
                json.dump({"n_tokens_ref": 2048 if fault != "short" else 2040, "fault_mode": "none", "ref_logits_sha256": x["id"] + (s if fault == "ref" else ""), "ref_meta": {"texts_sha256": {"t": x["sha256"]}},
                           "provenance": {"libggml_hip_sha256": s + (x["id"] if fault == "library" else ""), "libllama_sha256": s, "model_gguf_sha256": "m", "vk_env": env}, "results": R}, open(f"{t}/{x['id']}/{s}.json", "w"))
    for fault, want in ((None, True), ("kl", False), ("flips", False)) + tuple((f, "error") for f in ("nan", "short", "tool", "missing", "env", "ref", "library")):
        with tempfile.TemporaryDirectory() as t:
            make(t, fault); so = sys.stdout; sys.stdout = open(os.devnull, "w")
            try: got = run(d, t, 50)
            except ValueError: got = "error"
            finally: sys.stdout = so
            assert got == want, (fault, got); print("self-test", fault, "->", got)
    assert p99(list(range(100))) == 98 and abs(mcnemar(1, 9) - 0.021484375) < 1e-12
a = sys.argv[1:]
if a[:1] == ["--verify"]: pre(a[1]); print("prereg and texts verified")
elif a[:1] == ["--shell"]: p = pre(a[1]); print("PIECES='" + " ".join(x["id"] + ":" + x["file"] for x in p["pieces"]) + "' UBS=" + ",".join(map(str, p["ubs"])) + f" WIDE_ENV='{p['wide_env']}'")
elif a[:1] == ["--stock"]:                                                     # 0 valid, 3 not finite, 1 not valid
    try: stock(*a[1:5])
    except NonFinite as e: print(f"STOP: {e}"); sys.exit(3)
    except (ValueError, OSError, KeyError) as e: sys.exit(f"INVALID: {e!r}")
elif a[:1] == ["--run"]:                                                       # 0 pass, 3 a frozen limit failed, 1 not valid
    try: sys.exit(0 if run(a[1], a[2]) else 3)
    except NonFinite as e: print(f"STOP: {e}"); sys.exit(3)
    except (ValueError, OSError, KeyError) as e: sys.exit(f"INVALID: {e!r}")
elif a[:1] == ["--self-test"]: selftest()
else: sys.exit(__doc__)
