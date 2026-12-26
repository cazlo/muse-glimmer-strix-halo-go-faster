# Sampled DFlash2 drafts with a temperature table and resume RNG fix, 2026-12-26

**Measured on two machines:** six real-agent runs, and the logged starts of all agent text and 20 of the 26 chat prompts, on Strix Halo, Radeon 8060S, 128 GB; the other 6 chat prompts and the CPU tests of the exact published series on Gorgon Halo, Radeon 8065S, 192 GB. [Patches 0012 to 0015](../../patches/server/README.md#sampled-drafts-0012-to-0015).

- **Two results, both reported:**
  - **Expected tokens per step at identical logged starts (15 drafts, `T=1.0, top_p=0.95, top_k=64`):** **+7.3%** (95% CI 6.4 to 8.2, 4,931 steps) on agent thinking text, missing our 8% target; +11.1% on 26 new chat prompts (18,092 steps); code +0.60% (-0.1 to +1.4, no gain shown).
  - **Six real-agent runs (4 planned tasks each, card sampling `T=1.0, top_p=0.95, top_k=64`, 4 agents ABBA then 1 agent AB):** thinking tok/s rose **+14%** (`+13.7%`, resampled 95% CI **8.5 to 19.8**) with four agents (4 writers, 7 drafts) and **+17%** (`+17.4%`, resampled 95% CI **6.4 to 29.4**) with one agent (15 drafts). Code was unchanged (+2.2%, -0.1 to 4.7 with four writers; +0.1%, -4.1 to 4.6 with one). **No shorter whole-task time was shown with four agents** (11.01 and 10.76 minutes sampled against 10.92 and 10.39 plain), because thinking length varies freely at temperature 1.
- **Quality:** 24 of 24 tasks passed all 40 hidden tests per run (12 plain, 12 sampled), 0 of 281 failed edits plain and 0 of 282 sampled, 482 tool calls in the sampled runs all valid JSON, no garbling or loops across 24 audited answers and 831 script-checked answers.
- **`default` table scope:** fitted for Glimmer 1.5 at temperature 1, off by default (`--spec-draft-temp-table`). The four tasks of these runs are the tasks whose recorded log the `default` table was fitted on, and five contexts of the agent sample come from them too; only the answers are new. Exact target distribution is preserved with any table.
- **Exact published series built and tested on CPU:** llama.cpp b13489 + `0008, 0009, 0012` to `0015` (tree `7df6da1c359207a2674d56ef930e0f5c3dd47bdb`, `GGML_HIP=OFF`, 0 compiler warnings): all three CPU suites pass, and reverting `0012` makes both pause/resume tests fail.

`python3 tables.py` computes the tables from the files in this folder.

## Six real-agent runs (Strix Halo, Radeon 8060S, 128 GB)

Four planned tasks per run (same tasks, prompts, seeds 2 to 5, opencode 2.6.4, reasoning effort `high`, prompt date 2026-12-25, `--parallel 4`, `131,072` tok/slot, `15,7,7,7` drafts, `--no-kv-unified`, `--cache-ram 8192`, on the combined HIP+server build). Setting `sampled` adds `--spec-draft-sampling probabilistic --spec-draft-temp-table default`. [`runs.csv`](runs.csv).

| Run | Agents | Setting | Minutes | Tasks (hidden) | Failed edits | Think tok | Code tok | Think tok/st | Pure think tok/s | Pure code tok/s | Step ms |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `w4-plain-1` | 4 | plain | 10.92 | 4/4 (40/40) | 0/91 | 17,904 | 36,542 | 3.43 | 109.2 | 247.1 | 120.44 |
| `w4-sampled-1` | 4 | sampled | 11.01 | 4/4 (40/40) | 0/94 | 21,518 | 36,885 | 3.71 | 120.1 | 253.0 | 119.77 |
| `w4-sampled-2` | 4 | sampled | 10.76 | 4/4 (40/40) | 0/93 | 19,225 | 35,737 | 3.79 | 120.3 | 248.5 | 121.53 |
| `w4-plain-2` | 4 | plain | 10.39 | 4/4 (40/40) | 0/96 | 14,549 | 36,842 | 3.25 | 102.3 | 244.4 | 122.07 |
| `w1-plain-1` | 1 | plain | 17.33 | 4/4 (40/40) | 0/94 | 17,545 | 36,235 | 3.64 | 37.0 | 127.2 | 99.28 |
| `w1-sampled-1` | 1 | sampled | 15.12 | 4/4 (40/40) | 0/95 | 15,141 | 35,820 | 4.27 | 43.5 | 128.2 | 99.68 |

Pure-decode columns isolate `k=4` (all 4 slots writing, 7 drafts) for 4-agent runs and `k=1` (15 drafts) for 1-agent runs. Tokens per step are counted over the whole run from the step log; a step that ends the thinking is split by its tokens. Resampling by request (10,000 draws) gives thinking tok/s **+13.7% (8.5 to 19.8)** for four writers and **+17.4% (6.4 to 29.4)** for one agent; code is **+2.2% (-0.1 to 4.7)** for four writers and **+0.1% (-4.1 to 4.6)** for one. This was a separate evaluation of the same logs, so for code its centres differ a little from the ratios of the columns (+2.0% and +0.8%). With four agents both sampled runs beat both plain runs in each of the four tasks while thinking; with one agent the sampled run won all four tasks. The 17.33 to 15.12 minute drop in the single one-agent pair also contains 14% less thinking.

## Expected tokens per step at identical starts

Computed for both greedy and `default` table on identical logged DFlash2 lattices and target probabilities (1 slot, 15 drafts, `T=1.0, top_p=0.95, top_k=64`, using a separate test-only logging patch not included in the published series). [`expected.csv`](expected.csv).

| Dataset | Steps | Plain -> Table | Gain (95% CI) | Note |
| --- | ---: | --- | --- | --- |
| 26 new chat prompts (out of fit) | 18,092 | 2.73 -> 3.04 | +11.1% (10.6 to 11.7) | thinking |
| Agents: new answers in 5 recorded contexts + 3 new tasks | 4,931 | 3.48 -> 3.73 | **+7.3%** (6.4 to 8.2) | thinking, misses 8% target |
| of these: 3 new tasks (short first turns) | 176 | 2.81 -> 2.85 | +1.5% (-1.0 to 4.4) | too few steps to judge |
| Recorded log of 4 tasks (fit on 2, judged on 2) | 5,204 | 3.53 -> 3.87 | +9.4% (8.4 to 10.4) | 6 splits |
| Code (8 prompts) | 1,850 | | +0.60% (-0.1 to 1.4) | no loss found, no gain shown |
| Agent tool calls | 350 | | +1.2% (0.2 to 2.3) | expected at identical starts |

## CPU build and tests of the exact published series

Built on Gorgon Halo, Radeon 8065S (CPU only, `GGML_HIP=OFF`, 6 jobs, 0 compiler warnings) directly from stock llama.cpp b13489 (`b4db4ebf88c5`) + `0008, 0009, 0012, 0013, 0014, 0015` (git tree `7df6da1c359207a2674d56ef930e0f5c3dd47bdb`). [`unit-tests.csv`](unit-tests.csv).

- **`test-server-spec-draft` (`0015`) — PASS (3/3):**
  1. `common_speculative_begin(..., resume=true)` preserves the DFlash2 draft RNG stream across a pause while `resume=false` resets it for a new request on the same slot.
  2. Real server unified-KV preemption (`--kv-unified`, atomic `post_tasks` on a synthetic fair-coin target+DFlash2 pair with `p == q == 1/6`, 100% draft acceptance) continues the RNG stream past preemption instead of repeating slice 0.
  3. Startup warnings fire when `--spec-draft-temp-table` is given with greedy sampling, `ngram-simple`, `draft-simple`, no drafter, or `--spec-draft-p-min > 0`; no warning with `--spec-draft-sampling probabilistic` + `draft-dflash2` (`p_min = 0`); help text mentions Glimmer 1.5 at temperature 1.
- **Without `0012` fix (failing run on the same build with resume guard reverted):** Test 1 fails (`draft after resume did not continue random stream`, exit 1) and Test 2 fails on real unified-KV preemption (`draft after resume repeated/rewound RNG stream (got slice 0 after slice 1 - reseeded on resume!)`, exit 1).
- **`test-spec-draft-rejection` (`0008 + 0009 + 0013 + 0014`) — PASS:** 252 random cases covering 1 to 8 drafts (`{1, 2, 3, 4, 7, 8}`) with full-sequence and per-position chi-square, max score **3.38** (limit 5.0), **0** post-EOG tokens; 8-draft `default`-table walk verified across all rows (`1:`, `2:`, `4:`, `7:`); high-acceptance 8-draft `default`-table case accepted **6.07** drafts/step (score **1.51**), with negative controls corrupting `q` from position 4 on (**25.7**) and from position 7 on (**16.6**).
- **`test-server-component` — PASS:** 83 tests, 517 assertions, 0 failures.

## Not covered

- Temperatures other than 1, images/multimodal inputs, harder tasks where task pass rate could move, or live GPU runs of the exact published series alone without the other HIP/server patches.
- Running a unified target KV cache live on GPU (our real-agent runs used `--no-kv-unified`; unified-KV preemption resume is verified on CPU in `test-server-spec-draft`).
- Models other than Glimmer 1.5 with DFlash2.
