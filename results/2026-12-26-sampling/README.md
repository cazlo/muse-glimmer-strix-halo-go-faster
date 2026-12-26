# Sampling: EOG rejection fix, rejection guards and fast top-k selection, 2026-12-26

**Measured on one machine (Gorgon Halo, Radeon 8065S).** [Patches 0008 to 0011](../../patches/server/README.md#sampling-0008-to-0011) contain two sampling changes:

1. **Rejection verification EOG stop fix and guards (`0008`, `0009`; always on):** fixes a llama.cpp b13489 bug where `common_sampler_sample_and_accept_n_rejection` continued verifying tokens after an accepted end-of-generation (EOG) token, leaving trailing tokens in the context and sampler history. Also guards probabilistic drafting so only plain exact-verification chains (temperature, top-k, top-p, min-p, grammar, logit biases, ignored EOG) use sampled drafts; Mirostat, adaptive-p, XTC, penalties, DRY, typical-p, top-n-sigma, dynamic temperature, infill, backend sampling, positive `--spec-draft-p-min`, and checkpoint-dependent targets fall back to greedy drafts with one log line.
2. **Fast top-k selection (`0010`, `0011`; off by default behind `LLAMA_SAMPLER_FAST_TOPK=1`):** selects the top `k` candidates (`1 <= k <= 128`) directly from the raw logit array instead of copying and sorting the full 202,048-token vocabulary whenever six exact-equivalence conditions hold (otherwise falls back to stock's full list). Also fixes an existing `common_sampler_clone` bug where `cur_p.data` pointed into the source sampler's vector buffer (always active).

- **GPU step time for `LLAMA_SAMPLER_FAST_TOPK=1` (measured at 40,964 tokens/slot, runs in the order off, on, on, off):** **about 2.9 ms per full four-slot step** (117.4 to 114.5 ms, 2.5%; 2.3 to 3.4 ms depending on which runs are paired; pooled 229 vs 248 steps: 117.27 to 114.44 ms mean, 117.28 to 114.16 ms median). **One slot: no measurable change** (91.91 to 91.76 ms mean, 91.60 to 91.54 ms median).
- **No throughput claim:** per-slot server ms/step did not fall in the two four-slot card rounds (+0.48 and +0.10 ms, with different text between runs), and no end-to-end replay was run for `0010`.
- **Unexplained 1.0 ms:** about 1.9 ms of the 2.9 ms four-slot reduction occurs between the drafter's two passes (matching the host sampling gap measured earlier); **about 1.0 ms lies outside that stretch** (mostly between the noise pass and the next target pass) across every round and is **unexplained**.
- **Direct GPU verification (measured, 4,030 tokens):** under a separate test-only `verify` build (not in production `0010`) that compares both paths on every token, **4,027 of 4,030 tokens (99.93%)** took the fast path, **3** fell back (`tie_internal`), and **0 differed** in either the top-k candidate list or the final sampled token.
- **Rejection EOG fix (measured, CPU):** before `0009`, tokens followed an accepted EOG in **47 of 126** random test cases; with `0009`, **0 of 252 cases** emit tokens after EOG, with 0 failures (highest chi-square score 2.51, limit 5).

`python3 tables.py` computes the tables from the files in this folder.

## Setup

Gorgon Halo, Radeon 8065S, 192 GB, llama.cpp b13489, ROCm 10.2.0, `throughput-performance`. GPU measurements of `0010` ran on the combined build with all switches on (40,964 tokens per slot, 32-row four-slot steps). **The step times come from the build before the code review;** it still counted fast and slow choices and lacked the `common_sampler_clone` fix. The selection code is the same. The direct verification ran on the published `0010` plus a separate test-only patch with the `verify` mode, the unit tests on the published code. The CPU benchmark is a program of its own with a copy of the selection function. The exact published patch set has not been built.

## Fast top-k GPU step times (measured at 40,964 tokens/slot)

One series per slot count (`off1`, `on1`, `on2`, `off2`), 240 tokens per slot per round. [`gpu-steps-abba.csv`](gpu-steps-abba.csv).

| Slots | Round (40,964 tokens/slot) | Full-step OFF mean / med, ms | Full-step ON mean / med, ms | Delta mean / med, ms | Server ms/step OFF -> ON |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `code/card` | 92.17 / 91.66 | 91.89 / 91.53 | -0.28 / -0.12 | 92.67 -> 92.34 (-0.32) |
| 1 | `think/card` | 91.65 / 91.49 | 91.66 / 91.56 | +0.01 / +0.08 | 90.34 -> 90.33 (-0.01) |
| 1 | `code/greedy` | 92.02 / 91.65 | 91.75 / 91.59 | -0.27 / -0.06 | 89.34 -> 89.06 (-0.28) |
| **1** | **Pooled (304 vs 304 steps)** | **91.91** | **91.76** | **-0.15** | |
| 4 | `code/card` | 117.64 / 117.63 | 114.75 / 114.41 | -2.90 / -3.22 | 115.03 -> 115.51 (+0.48) |
| 4 | `think/card` | 116.38 / 116.44 | 114.14 / 113.97 | -2.24 / -2.48 | 124.28 -> 124.38 (+0.10) |
| 4 | `code/greedy` | 118.23 / 118.10 | 114.65 / 114.38 | -3.58 / -3.72 | 119.18 -> 115.14 (-4.04) |
| **4** | **Pooled (229 vs 248 steps)** | **117.27** | **114.44** | **-2.83** | |

- **Cross-run text equality:** with one slot, 720/720 tokens and both chat+tool replies (`content`, `reasoning_content`, `tool_calls`, `finish_reason`) were identical across all four runs. With four slots, separate runs did **not** show equal text (`off1`/`on1`: 1, 1, 2 of 4 slots; `on2`/`off2`: 0, 0, 4 of 4; `off1`/`off2` both OFF: 4, 1, 3 of 4) because prefill splits differed in the fixed-seed rounds, and `off1` differed on slot 1 at token 139 in greedy (cause open). Four-slot exactness is established instead by the per-token `verify` run below.

## Direct GPU verification (measured, one run)

Separate test-only `verify` build comparing stock's full-list path and `0010`'s fast path on every token. [`gpu-verify.csv`](gpu-verify.csv).

| Session | Workload | Checked | Fast | Fallback | Fallback reason | `diff_topk` | `diff_final` |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| `four_card` (4 slots, `T=1, top_p=0.95, top_k=64`) | 2 waves x 4 chat+thinking+tools (6 tool calls) + 4 x 240 at 40,964 ctx | 3,258 | 3,255 (99.91%) | 3 | `tie_internal=3` | **0** | **0** |
| `one_greedy` (1 slot, `T=0, top_k=64`) | 2 chat+thinking+tools turns (1 tool call) + 240 at 40,964 ctx | 772 | 772 (100.00%) | 0 | none | **0** | **0** |
| **Total** | | **4,030** | **4,027 (99.93%)** | **3** | **`tie_internal=3`** | **0** | **0** |

## CPU benchmark on saved logits (measured)

2,032 saved logits (vocab 202,048, GCC 11 `-O3 -DNDEBUG -fPIC`, plain SSE2). **Provenance caveat:** these 2,032 logits come from three raw texts (~680 tokens each of code, reasoning and prose) — no chat format, no generated thinking and no tool calls. That limits the CPU speed and tie-rate figures, not correctness. [`cpu-bench.csv`](cpu-bench.csv), [`cpu-checks.csv`](cpu-checks.csv).

| Case (5 reps at 2,032 rows; 50 at 16 rows) | Old ms/tok (set + chain) | New ms/tok (sel + chain) | Speedup | Mismatches | Tie fallbacks |
| --- | ---: | ---: | ---: | ---: | ---: |
| `card_k64` (2,032 rows, cold DRAM) | 0.1238 (0.0673 + 0.0564) | **0.0349** (0.0340 + 0.0009) | 3.54x | 0 | 2 / 2,032 |
| `greedy_k64` (2,032 rows, cold DRAM) | 0.1239 (0.0676 + 0.0563) | **0.0345** (0.0338 + 0.0007) | 3.59x | 0 | 2 / 2,032 |
| `card_k64` (16 rows, L3-warm) | 0.1164 (0.0604 + 0.0560) | **0.0198** (0.0188 + 0.0010) | 5.88x | 0 | 0 / 16 |
| `greedy_k64` (16 rows, L3-warm) | 0.1166 (0.0606 + 0.0560) | **0.0197** (0.0189 + 0.0008) | 5.92x | 0 | 0 / 16 |

Additional exactness checks across all 2,032 rows (`k=1`, `40`, `128`, and `k=64` with 4 `-INFINITY` biases): 0 token, candidate-size or order mismatches (4 tie fallbacks at `k=128`, 0 at `k=1` and `k=40`).

## Unit tests and rejection guards (measured)

[`unit-tests.csv`](unit-tests.csv).

- **`test-spec-draft-rejection` (`0008` + `0009`):** 252 random cases (1 to 3 drafts, top-k, top-p, min-p, penalties, grammar, ignored EOG, disjoint support; 10,000 sequences with drafts vs 10,000 without per case; chi-square limit 5): **0 failures**, highest score **2.51**, **0 tokens after EOG** (down from 47 of 126 cases before `0009`). Passed identically with `LLAMA_SAMPLER_FAST_TOPK` off, on and under `verify` (13,691,520 tokens checked, 0 differences). Live guard checks on one prompt each (at most 250 tokens): Mirostat, XTC, adaptive-p, penalties and draft `p_min` each fell back to greedy drafts with identical tokens and one log line.
- **`test-sampler-fast-topk` (`0011`):** **59/59 cases passed** covering all six eligibility conditions, ties, `NaN`/`±INF`, grammar resampling, reasoning-budget forcing, model `suppress_tokens`, multi-draft acceptance, and `common_sampler_clone` buffer independence.

## Not covered

- The cause of ~1.0 ms of the ~2.9 ms four-slot step reduction (outside the between-drafts stretch) is unexplained.
- No throughput claim and no end-to-end replay for `LLAMA_SAMPLER_FAST_TOPK=1`.
- A temperature table for sampled drafts is not part of these patches.
- Checkpoint-dependent target guard in `0009` is unit-tested for its decision logic only (no such target model was run live).
- Step times of the published code, a Radeon 8060S, repeats beyond off, on, on, off, or running the exact published patches.
