# DFlash2 draft branch trees (`--spec-draft-branch`), 2026-12-26

**Prototype, off by default (`--spec-draft-branch`). Measured on two machines:** controlled 1-agent thinking starts, short fixed-tree replays, and CPU/GPU unit suites on Gorgon Halo, Radeon 8065S, 192 GB; controlled 1-agent code, 4-agent thinking/code, and four single real-agent runs on Strix Halo, Radeon 8060S, 128 GB. [Patches 0019 to 0025](../../patches/server/README.md#draft-branch-trees-0019-to-0025).

**Provenance:** Designed after reading [glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo/tree/d5837e4df34aa265ec292a3c0cb5f7c82d5e4c98)'s patch (MIT, by NevermindNilas). These ideas are credited to it: a draft tree with a drawn first guess and fixed backups; making a draw only when its entry is reached; scoring backups by the chance of a refusal; and, in the cache, freeing the losing rows in place from a log of the decoded cells, with an optional check of the positions afterwards. No code was copied. The growth model was fitted on our own recording, and the handling of split batches and of several slots is ours.

- **Controlled 12-start benchmarks (card sampling `T = 1.0, top_p = 0.95, top_k = 64`, 95% CIs cluster-bootstrapped by start):**
  - **Thinking:** drawn tree (`--spec-draft-branch --spec-draft-sampling probabilistic`, uncut proposal `T_q = T_req`) raises tokens/step by **+29.5%** (~+30%, 95% CI +21.5% to +38.8%, `3.620 -> 4.688`) with one agent (16 rows, `51.48` vs `39.72 tok/s`) and **+12.1%** (~+12%, +7.7% to +17.2%, `3.378 -> 3.786`; fixed tree `+12.8%`) with four agents (8 rows/slot), with flat step times (`91.08` vs `91.15 ms/step` solo).
  - **Code:** **+2.4%** (-0.4% to +5.7%, `12.149 -> 12.446`) with one agent and **+1.1%** (+0.1% to +2.2%, `7.107 -> 7.186`) with four agents; no regression.
- **Short fixed-tree replays (Gorgon Halo, Radeon 8065S, 2 alternating runs each, `--cache-ram 0`, `15,7,7,7` drafts, 32 rows, `LLAMA_SERVER_CKPT_SPACING=1024`):** **-10.7%** total wall time with one agent (`172.73 -> 154.17 s`, thinking `-20.9%`) and **-4.3%** with four agents (`155.72 -> 149.08 s`, thinking `-11.5%`) against our combined build from before the tree, with the same HIP code (`+0.3%` to `+0.5%` step ms). With one binary, switch on against off and no checkpoint spacing, total time drops **-10.7%** (1 agent) and **-3.3%** (4 agents).
- **No shorter whole-task time is shown with four agents:** one run with the drawn tree took 10.40 minutes, two with the plain chain 10.92 and 10.39.
- **Growth model fit scope:** the 5-float logistic acceptance and residual-share model in `common/draft-branch.cpp` was fitted on an 8,265-block recording of one agent doing the same four planned tasks. The one-agent replay forces text of that very recording, so its gain is measured on the data of the fit. The four-agent replay uses another recording of the same tasks. The controlled starts and the real-agent runs share the tasks, and only their answers are new. Other tasks may gain less.
- **Greedy text can differ from the chain's:** on a 1,000-token greedy check, tree and chain first diverged at token 128 on a narrow logit gap (`0.052` chain / `0.014` tree); a 5-way stock-HIP check and 7,948 forced-replay probabilities (`0.0017` mean difference vs `0.0018`–`0.0025` across older chain builds) show ordinary 16-row FP16/WMMA batch-row variance, with no drift.
- **Correctness:** all 3 new CPU suites pass (`test-kv-branch` 10/10, `max NMSE 1.037e-11`; `test-branch-dist` 240 exact-sum `max |P_branch - P_serial| = 1.949e-07`, 16 guards, 12 Monte Carlo `max z = 2.15`, negative controls `z = 116.9` and `48.9`; `test-server-branch` 7/7 with 48 accepted tree drafts), plus wrapped 24/32-row slot isolation (`56/56` + `46/46`), frozen logits (`16/32/512` rows), and 4-slot `LLAMA_KV_BRANCH_AUDIT=1` drawn-tree verification (`732` accepted drafts, 0 audit asserts).

`python3 tables.py` computes the tables from the CSV files in this folder.

## 25-run comparison per machine (50 runs, measured)

The 25 runs per machine (50 runs total across Strix Halo, Ryzen AI Max+ 395, Radeon 8060S, 128 GB and Gorgon Halo, Ryzen AI Max+ PRO 495, Radeon 8065S, 192 GB) used our own combined build, whose runtime files (`common/`, `src/`, `tools/`, `ggml/`) are the same as those of the public series byte for byte, apart from one warning text in `hip/0020` that was changed afterwards, with drawn draft trees (`--spec-draft-branch --spec-draft-sampling probabilistic`) and in-place packing active alongside unpatched stock Vulkan and stock HIP (`llama.cpp` b13489). Means of ten runs per setting (five seed sets on each machine):

| | Stock Vulkan, 4 agents | Stock HIP, 4 agents | This build, 4 agents | Stock Vulkan, 1 agent | This build, 1 agent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Draft length (tokens) | 6 | 6 | 15 for one writer, 7 each for two to four | 6 | 15 |
| Minutes for all four tasks | 24 | 18 | **10** | 25 | **15** |
| Writing code, tok/s | 79 | 119 | **254** | 63 | **132** |
| Thinking, tok/s | 38 | 57 | **127** | 30 | **49** |
| Reading, tok/s | 340 | 390 | **510** | 370 | **570** |
| Longest pause while another agent's prompt is read, s | 18 | 16 | **3.5** | - | - |
| Peak GPU memory, GiB | 28 | 26 | 27 | 28 | 27 |
| Tasks passed | 40 of 40 | 40 of 40 | 40 of 40 | 40 of 40 | 40 of 40 |

Minutes saved, 95% interval over the five seed sets: **13.7 (12.1 to 15.3)** against stock Vulkan and **8.1 (6.6 to 9.7)** against stock HIP with four agents; **10.5 (9.5 to 11.5)** against stock Vulkan with one agent.

**Conditions:**
- Muse Glimmer 1.5 30B, Q4_K, with its draft model; llama.cpp b13489 as stock; opencode, thinking `high`, temperature 1.0.
- Four small coding tasks. This build's draft settings were chosen on the same four tasks; other work may gain less.
- This build drafts a tree with sampled drafts, the stock builds a plain chain. 6 is the value in daily use here; for stock HIP with four agents only 3 and 6 were compared.
- Tok/s with four agents are totals over the four, measured while all four write and none reads. Divide by 4 for one agent.
- Reading is the time from request to first token for prompts above 64 new tokens; with four agents it includes waiting for the others.

All 50 of 50 runs were valid, 200 of 200 tasks (2,000 of 2,000 hidden tests) passed, with 0 GPU kernel log errors and `0.000 GiB` idle-to-idle GTT growth on every run. Because every setting passed all tasks, these tasks cannot show a small quality difference. One agent on stock HIP was not run, so the one-agent gain is against stock Vulkan with 6 drafts, not against the best stock setting. The comparison measures all patches together, not this part alone.

## Public-series builds and checks (measured)

- **Server-only CPU build (`GGML_HIP=OFF`):** 24 patches (`server/0001..0025` without `0007`, with the `sed` line on `0013`), git tree `6121c88056db`, **0 compiler warnings**, and **7/7 CPU test suites passed** (`test-server-spec-draft` 3/3, `test-server-branch` 7/7 with 48 accepted tree drafts, `test-server-component` 84 tests / 538 assertions, `test-spec-draft-rejection` 252 cases max score 3.38, `test-sampler-fast-topk`, `test-kv-branch`, `test-branch-dist` 240 exact-sum max diff `1.949e-07` / 12 MC max `z = 2.15`).
- **Combined 45-patch HIP + server public build:** git tree `a70d6e2fb0b8` (`a5d6879b83de` since one warning text in `hip/0020` was changed, not built again) on Gorgon Halo (Radeon 8065S), 41 compiler warnings (0 new vs the tested combined build), all 8 core llama.cpp libraries and `llama-server` byte-equal to the tested combined build, **7/7 CPU suites passed**, `166/166` matching `gfx1151` code objects, and 4 concurrent writers with drawn trees + in-place packing + `LLAMA_KV_BRANCH_AUDIT=1` passed (`inplace_total=282`, `789` accepted drawn-tree drafts, 0 Hard Stops, 0 audit asserts, 4 sensible answers).

## Controlled 12-start benchmarks (measured)

Saved KV cache starts restored via slot files (`prompt_n = 1`), card sampling (`T = 1.0, top_p = 0.95, top_k = 64, min_p = 0.0`, no `ignore_eos`), 12 thinking starts (`35.3K`–`48.4K` deep, `400` tok) and 12 code starts (`32.3K`–`50.8K` deep, `700` tok) taken from the four recorded tasks (answers are newly generated). Four-agent suites run 3 simultaneous 4-slot groups with `7,7,7,7` drafts (32 rows max). [`controlled-starts.csv`](controlled-starts.csv).

- **P:** plain chain (`--spec-draft-n-max 15`, no `--spec-draft-branch`).
- **S:** sampled chain + `--spec-draft-temp-table default`.
- **F:** fixed tree (`--spec-draft-branch`).
- **D:** drawn tree (`--spec-draft-branch --spec-draft-sampling probabilistic`, uncut proposal `T_q = T_req`).

| Suite (Machine) | Cand | Runs | Steps | `tok/step` (95% CI) | `ms/step` | `tok/s` | vs Plain `tok/step` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1-agent thinking, 16 rows (8065S) | **P** | 60 | 6,254 | 3.620 [3.350, 3.960] | 91.15 | 39.72 | — |
| 1-agent thinking, 16 rows (8065S) | **S** | 60 | 5,699 | 3.983 [3.749, 4.263] | 91.19 | 43.68 | +10.0% [+3.2, +17.5] |
| 1-agent thinking, 16 rows (8065S) | **F** | 60 | 5,078 | 4.446 [4.235, 4.705] | 91.16 | 48.78 | +22.8% [+16.9, +28.7] |
| 1-agent thinking, 16 rows (8065S) | **D** | 60 | 4,730 | **4.688** [4.434, 5.002] | 91.08 | **51.48** | **+29.5%** [+21.5, +38.8] |
| 1-agent code, 16 rows (8060S) | **P** | 24 | 1,331 | 12.149 [11.810, 12.453] | 96.45 | 125.96 | — |
| 1-agent code, 16 rows (8060S) | **S** | 24 | 1,311 | 12.289 [11.734, 12.901] | 96.29 | 127.62 | +1.2% [-1.3, +4.3] |
| 1-agent code, 16 rows (8060S) | **F** | 24 | 1,317 | 12.293 [11.881, 12.719] | 96.07 | 127.96 | +1.2% [-0.3, +2.8] |
| 1-agent code, 16 rows (8060S) | **D** | 24 | 1,297 | **12.446** [11.894, 13.062] | 96.39 | **129.12** | **+2.4%** [-0.4, +5.7] |
| 4-agent thinking, 8 rows/slot (8060S) | **P** | 48 | 5,377 (1,678 srv) | 3.378 [3.184, 3.587] | 113.99 (116.61 4w) | 29.63 (115.9 4w) | — |
| 4-agent thinking, 8 rows/slot (8060S) | **S** | 48 | 5,099 (1,506 srv) | 3.573 [3.426, 3.749] | 114.78 (117.09 4w) | 31.13 (122.1 4w) | +5.8% [+2.1, +9.6] |
| 4-agent thinking, 8 rows/slot (8060S) | **F** | 48 | 4,707 (1,447 srv) | **3.810** [3.620, 4.005] | 114.28 (118.65 4w) | **33.34** (128.5 4w) | **+12.8%** [+9.0, +16.5] |
| 4-agent thinking, 8 rows/slot (8060S) | **D** | 48 | 4,797 (1,430 srv) | **3.786** [3.614, 4.003] | 115.12 (119.23 4w) | **32.89** (127.0 4w) | **+12.1%** [+7.7, +17.2] |
| 4-agent code, 8 rows/slot (8060S) | **P** | 24 | 2,286 (610 srv) | 7.107 [7.005, 7.203] | 117.33 (120.97 4w) | 60.57 (235.0 4w) | — |
| 4-agent code, 8 rows/slot (8060S) | **S** | 24 | 2,280 (613 srv) | 7.136 [7.023, 7.242] | 116.74 (120.70 4w) | 61.13 (236.5 4w) | +0.4% [-0.6, +1.4] |
| 4-agent code, 8 rows/slot (8060S) | **F** | 24 | 2,265 (602 srv) | 7.161 [7.076, 7.239] | 117.67 (121.30 4w) | 60.86 (236.1 4w) | +0.8% [+0.1, +1.6] |
| 4-agent code, 8 rows/slot (8060S) | **D** | 24 | 2,246 (604 srv) | **7.186** [7.068, 7.300] | 116.00 (120.22 4w) | **61.95** (239.1 4w) | **+1.1%** [+0.1, +2.2] |

Pairwise tree contrasts (95% CI):
- **1-agent thinking:** `D vs F` = **+5.44%** [+2.01%, +9.60%] `tok/step` (`+5.53%` `tok/s`), `D vs S` = **+17.70%** [+14.83%, +20.75%].
- **4-agent thinking:** both trees beat `S` (`F vs S` = +6.63% [+2.75%, +9.71%], `D vs S` = +5.95% [+3.32%, +8.85%]); `D` and `F` are statistically tied (`D vs F` = `-0.64%` [-4.65%, +5.14%], with `D` taking fewer total server steps: `1,430` vs `1,447`).
- **4-agent code:** `D vs F` = `+0.35%` [-0.88%, +1.52%] `tok/step`, `+1.80%` [+0.35%, +3.30%] `tok/s`.

## Short fixed-tree replays (measured)

Gorgon Halo, Radeon 8065S, 192 GB; forced-output short replay (`15,7,7,7` drafts, 32 rows, `--cache-ram 0`, all HIP and server switches on, 2 alternating runs each). Forced replay uses fixed trees (`--spec-draft-branch` without probabilistic draws) and forces recorded tokens, so it measures time only. The one-agent text is part of the recording the growth model was fitted on. [`replays.csv`](replays.csv).

| Series (`CKPT_SPACING`) | Agents | Setting | Runs, s | Mean, s (vs chain) | Thinking s (`tok/st`) | Code s (`tok/st`) | Max-writer `ms/step` |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| Final replay (`1024`) | 4 | chain | 154.18, 157.25 | 155.72 | 46.71 (3.20) | 41.37 (7.65) | 114.15 |
| Final replay (`1024`) | 4 | **fixed tree** | 147.81, 150.35 | **149.08 (-4.3%)** | **41.36 (3.62)** | **40.31 (7.84)** | 114.68 |
| Final replay (`1024`) * | 1 | chain | 172.64, 172.82 | 172.73 | 85.88 (3.12) | 41.14 (11.83) | 93.95 |
| Final replay (`1024`) * | 1 | **fixed tree** | 154.13, 154.21 | **154.17 (-10.7%)** | **67.95 (3.91)** | **40.52 (12.08)** | 94.25 |
| Same binary (`0`) | 4 | chain | 159.68, 158.88 | 159.28 | 45.10 (3.20) | 40.47 (7.69) | 111.96 |
| Same binary (`0`) | 4 | **fixed tree** | 155.53, 152.36 | **153.94 (-3.3%)** | **39.84 (3.58)** | **39.24 (7.86)** | 111.95 |
| Same binary (`0`) | 1 | chain | 174.81, 175.07 | 174.94 | 85.70 (3.055) | 41.44 (11.979) | 94.18 |
| Same binary (`0`) | 1 | **fixed tree** | 156.07, 156.28 | **156.18 (-10.7%)** | **67.72 (3.868)** | **40.61 (12.235)** | 94.44 |

\* With `LLAMA_SERVER_CKPT_SPACING=1024`, both one-agent settings carry the identical known replay-harness flag for one cut-back request reading 785 instead of 699 tokens (+86); written tokens (`7,948`) and read tokens (`24,265`) are identical between chain and tree. The `1024` series compares two builds, before and after the tree, with identical `libggml-hip.so` code objects (`166/166`); the later one also has the last corrections to `0012` and `0013`. The series without spacing uses one binary.

## Single real-agent runs beside plain and sampled chains (measured)

Strix Halo, Radeon 8060S, 128 GB; 4 planned coding-agent tasks per run, card sampling (`T = 1.0, top_p = 0.95, top_k = 64`), `--parallel 4` (`131,072` tok/slot), `--no-kv-unified`, `--cache-ram 8192`, `--mmproj` loaded, `15,7,7,7` drafts, 32 rows. **Single run per tree setting**; thinking length varies freely at temperature 1, so whole-task minutes are trajectory-dependent. [`real-agents.csv`](real-agents.csv).

| Run | Agents | Setting | Minutes | Tasks (hidden) | Failed edits | Think tok | Code tok | `k` Think `tok/st` | `k` Think `tok/s` | `k` Code `tok/s` | `k` Step ms |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `w1-plain-1` | 1 | plain | 17.33 | 4/4 (40/40) | 0/94 | 17,545 | 36,235 | 3.614 | 37.0 | 127.2 | 99.28 |
| `w1-sampled-1` | 1 | sampled | 15.12 | 4/4 (40/40) | 0/95 | 15,141 | 35,820 | 4.243 | 43.5 | 128.2 | 99.68 |
| `w1-fixed-tree-1` | 1 | fixed tree | 15.51 | 4/4 (40/40) | 0/93 | 16,930 | 36,423 | 4.556 | 46.8 | 128.1 | 99.61 |
| `w1-drawn-tree-1` | 1 | drawn tree | 15.28 | 4/4 (40/40) | 0/98 | 15,320 | 38,135 | **4.646** | **47.6** | 126.3 | 99.82 |
| `w4-plain-1` | 4 | plain | 10.92 | 4/4 (40/40) | 0/91 | 17,904 | 36,542 | 3.291 | 109.2 | 247.1 | 120.44 |
| `w4-plain-2` | 4 | plain | 10.39 | 4/4 (40/40) | 0/96 | 14,549 | 36,842 | 3.172 | 102.3 | 244.4 | 122.07 |
| `w4-sampled-1` | 4 | sampled | 11.01 | 4/4 (40/40) | 0/94 | 21,518 | 36,885 | 3.611 | 120.1 | 253.0 | 119.77 |
| `w4-sampled-2` | 4 | sampled | 10.76 | 4/4 (40/40) | 0/93 | 19,225 | 35,737 | 3.684 | 120.3 | 248.5 | 121.53 |
| `w4-fixed-tree-1` | 4 | fixed tree | 10.57 | 4/4 (40/40) | 0/93 | 19,907 | 35,548 | 3.662 | 119.5 | 244.7 | 121.80 |
| `w4-drawn-tree-1` | 4 | drawn tree | 10.40 | 4/4 (40/40) | 0/94 | 18,573 | 36,507 | **3.871** | **127.7** | **251.3** | 120.32 |

All four tree runs passed 16/16 tasks (40/40 hidden tests per run), 0/378 failed edits, 0 invalid JSON tool calls, 0 server asserts, 0 GPU/KFD/DRM kernel log errors, and `0.000 GiB` idle-to-idle GTT delta (`0.207 -> 0.207 GiB`). `k` columns isolate `k = 1` for 1-agent runs and `k = 4` (all four slots writing) for 4-agent runs.

## Correctness and greedy-text check (measured)

[`unit-tests.csv`](unit-tests.csv).

- **KV, masks, splits, and pruning (`test-kv-branch`, CPU, 10 groups):** Gate (a) isolation with poisoned losing branches is bit-equal in every group; Gate (b) vs serial decode passes `< 1e-9` (`max NMSE = 1.037e-11`, 0 argmax flips), including `8,8,8,5` and `8,8,8,1` split ubatches, wrapped 2,560-cell SWA rings, stream gaps, concurrent prompt reader, wrapped-SWA unified drafter, SWA eviction-cap trigger (`pos_min == 6` on streams 0–2), unpruned tree recovery via `seq_rm`, and 3 negative controls (omitted mask, cross-split omitted mask, wrong pruned node).
- **Exact distribution (`test-branch-dist`, CPU):** 240 exact-sum cases (`2,354` trees, `1,055` internal-EOG and `1,447` leaf-EOG nodes) running the real builder and real single-node check give `max |P_branch - P_serial| = 1.949e-07` (limit `1e-5`), 0 post-EOG tokens; 16 fallback guards verified; 12 Monte Carlo cases (`100,000` trials each) give `max z = 2.15` (`< 4.0`); negative controls fail loudly (wrong `q` `z = 116.9`, draw dropped `z = 48.9`, walk ignoring backups aborts).
- **Server integration (`test-server-branch`, CPU):** 7/7 pass on synthetic Glimmer + DFlash2 GGUFs with `LLAMA_KV_BRANCH_AUDIT=1` (startup refusals for `--kv-unified`, non-DFlash2, `p_min > 0`, `n_max = 64`; 48 accepted tree drafts; top-3 printed probability token parity; EOG stop on fixed and drawn trees; `SLOT_SAVE`/`SLOT_RESTORE` parity; grammar exception trim before `release()`; mid-generation reader).
- **Greedy text can differ from the chain's:** in a 1-slot greedy 1,000-token check on Gorgon Halo, fixed tree and chain first differed at token 128 (`" height"` vs `" empty"`, logit gap `0.052` chain / `0.014` tree). In a 5-way stock-HIP check (140 tokens), `serial` vs `tree15` matched 140/140 (worst diff `0.1076`), while `serial` vs `chain7` (`0.1089`) and `chain15` (`0.0628`) diverged at token 89, with `--flash-attn off` matching the same diff. Across all 7,948 forced-replay token probabilities, tree vs chain differs by `0.0017` on average, compared to `0.0018`–`0.0025` across three older chain builds, with no drift.
- **GPU regression checks (combined build, Gorgon Halo):** `test-kv-stream-gaps` `3x8` & `4x8` wrapped slot isolation `56/56` bit-equal + `46/46` neighbour checks; frozen whole-model logits pass at 16, 32 and 512 rows (`67/77/60` flips <= 90, mean KL `0.000394/0.000452/0.000421` <= `0.000508`); 4-slot staggered card-sampling audit (`LLAMA_KV_BRANCH_AUDIT=1`) accepted 732 drawn-tree drafts with 0 audit asserts.

## Not covered

- **Out-of-distribution tasks and temperatures other than 1:** the 5-float growth model was fitted on a recording of the same four tasks; temperatures other than `1.0` (beyond synthetic CPU tests) and models other than Muse Glimmer 1.5 with DFlash2 are untested.
- **Unified target KV cache (`--kv-unified`):** explicitly refused at startup when `--spec-draft-branch` is set.
- **Live GPU replay of drawn trees:** forced replay runs fixed trees only (drawn trees are evaluated in controlled starts and live agent runs).
