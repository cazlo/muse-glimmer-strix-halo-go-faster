# Performance tables and accuracy

Full measured tables behind [README.md](../README.md), covering both **Strix Halo (Ryzen AI Max+ 395, Radeon 8060S, 128 GB)** and **Gorgon Halo (Ryzen AI Max+ PRO 495, Radeon 8065S, 192 GB)**, stock Vulkan and stock HIP baselines, component timings, and recorded accuracy checks.

## Final randomized comparison against stock Vulkan and stock HIP (50 runs)

50 valid runs across both machines (25 per machine, five seed sets `+0` to `+400` in frozen randomized order), comparing our combined build (runtime files identical to the full 45-patch public series apart from one warning text in `hip/0020` changed afterwards) against unpatched stock Vulkan (`b13489`) and unpatched stock HIP (`b13489`, ROCm 10.2.0). Full data and per-machine tables in [`results/2026-12-27-stock-comparison/`](../results/2026-12-27-stock-comparison/README.md).

Means of ten runs per setting (five seed sets on each of two machines):

| | Stock Vulkan, 4 agents | Stock HIP, 4 agents | This build, 4 agents | Stock Vulkan, 1 agent | This build, 1 agent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Writing code, tok/s | 79 | 119 | **254** | 63 | **132** |
| Thinking, tok/s | 38 | 57 | **127** | 30 | **49** |
| Reading, tok/s | 340 | 390 | **510** | 370 | **570** |
| Minutes for all four tasks | 24 | 18 | **10** | 25 | **15** |
| Longest pause while another agent's prompt is read, s | 18 | 16 | **3.5** | - | - |
| Peak GPU memory, GiB | 28 | 26 | 27 | 28 | 27 |
| Draft length (tokens) | 6 | 6 | 15 for one writer, 7 each for two to four | 6 | 15 |
| Tasks passed | 40 of 40 | 40 of 40 | 40 of 40 | 40 of 40 | 40 of 40 |

- **Minutes saved (95% interval over the five seed sets, machine means):** **13.7 (12.1 to 15.3)** against stock Vulkan (`-57.2%`, `2.34x`) and **8.1 (6.6 to 9.7)** against stock HIP (`-44.2%`, `1.79x`) with four agents; **10.5 (9.5 to 11.5)** against stock Vulkan (`-41.4%`, `1.71x`) with one agent. (Pooled 10-pair intervals share the same 5 seed sets and correlate at `0.79` for `C4 vs A4`, so quote the 5-pair intervals.)
- **Conditions:** Muse Glimmer 1.5 30B, Q4_K, with its draft model; `llama.cpp` b13489 as stock; opencode, thinking `high`, temperature 1.0. Four small coding tasks; this build's draft settings were chosen on the same four tasks, so other work may gain less. This build drafts a tree with sampled drafts, stock builds a plain chain; 6 is daily use here, and for stock HIP with four agents only 3 and 6 were compared. Tok/s with four agents are totals over the four while all four write and none reads (divide by 4 for one agent). Reading is request-to-first-token for prompts above 64 new tokens; with four agents it includes waiting for the others.
- **One agent on stock HIP was not run here:** the 1-agent comparison is against 6 drafts on stock Vulkan, not the best stock setting. In the replay below, stock HIP with one agent took 18% less time with 15 drafts than with 6.
- **Gorgon Halo vs Strix Halo (not planned in advance, one machine of each kind):** with one agent, the 8065S writes code `2.8%` (stock Vulkan) and `4.9%` (this build) faster (`-2.8%` minutes at equal text under `C1`). With four agents no difference in minutes was found, though up to about 10% either way is not excluded.

## Earlier fixed-output replay against stock HIP (8060S, one run each)

Fixed-output replay of four coding-agent tasks on **Strix Halo, Radeon 8060S, 128 GB** (54–56K tokens written, 149K prompt tokens read, `--cache-ram 0`, one run per setting except `combined` 4 agents = 3 runs). In this replay, "stock HIP" was our build 3 binary with every kernel and server switch unset (verified by counters). Full tables in [`results/2026-12-26-stock-hip-replay/`](../results/2026-12-26-stock-hip-replay/README.md).

| Replayed four-task job (8060S, 1 run each) | Stock HIP (3 drafts) | Stock HIP (6 drafts) | Stock HIP (15 drafts) | Earlier combined set | Build 4 (before tree/in-place) | Build 4 vs stock HIP |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Four agents at once** | 23.6 min | **20.2 min** | — | 12.8 min | **11.0 min** | **-46% (1.85x) vs 6; -53% (2.15x) vs 3** |
| **One agent, four tasks in turn** | — | **29.9 min** | **24.5 min** | 19.5 min | **18.1 min** | **-26% (1.36x) vs 15; -40% (1.66x) vs 6** |

- **Host load caveat:** stock 3-draft (four agents) and stock 6-draft (one agent) runs saw brief unrelated CPU load bursts (projected +1 to 2%). All other replay runs ran on a quiet host.
- **Short replays on Gorgon Halo (8065S, two alternating runs each, `--cache-ram 0`):** adding grouped attention, column groups, opt-in `O`, checkpoint spacing and fast top-k cut the earlier combined set by **-13.5%** with four agents (`178.0` to `154.0 s`) and **-9.0%** with one (`189.5` to `172.4 s`). Adding fixed draft trees cut another **-10.7%** (1 agent) and **-4.3%** (4 agents; `-3.3%` on one binary without spacing). Adding in-place packing added **+0.7% to +1.9%** total time in short replay (warm writing steps flat; overhead from first-step pack, prompt-end 1-row head rebuilds, and Hard Stop 1 scan).

## Code generation, both GPUs

Measured throughput in `tok/s` with `ms per step` in brackets (earlier single-prompt and replay benchmarks; see the 50-run table above for full real-agent means).

| Scenario | GPU | Stock Vulkan | Stock HIP | Patched HIP |
| --- | --- | ---: | ---: | ---: |
| One agent, 9 short code prompts | 8065S | 51.3 (95 ms, 6 drafts) | 57.9 (118 ms, 15 drafts) | — |
| One agent, 3 short code prompts (one run) | 8065S | — | 65.5 (117–122 ms, 15 drafts) | 87.2 (86–90 ms, packed kernel) |
| One agent, 3 short code prompts (one run) | 8060S | — | 66.8 (117 ms, 15 drafts) | 81.5 (90 ms, packed kernel) |
| One agent, 2K code prompt | 8065S | 58.5 (106 ms, 7 drafts, two runs) | 71.3 (124 ms, 15 drafts, two runs) | 101.5 (93 ms, packed, one run) |
| One agent, 30K single prompt (`balanced`) | 8065S | 54.6 (113 ms, 7 drafts, two runs) | 64.3 (130 ms, 15 drafts, two runs) | 75.2 (98 ms, packed, 800-token cut, one run) |
| One agent, 30–55K replay (one run, pre-tree) | 8060S | — | 90.6 (135 ms, 15 drafts) | **120.3 (100 ms, build 4)** |
| Four agents, short code (all four slots, two passes) | 8065S | — | 80.8 (196 ms, 7 drafts, separate) | 104.7 (155 ms, packed + joined drafter) |
| Four agents, 30–55K replay (all four, one run, pre-tree) | 8060S | — | 112.7 (225 ms, 6 drafts) | **248.0 (115 ms, build 4)** |
| Single-row decode **without a drafter** (2x256 tok, T=0) | 8065S | — | 14.37 (69.6 ms) | 14.35 (in-place off) / **2.36 (in-place on, 6.1x slower)** |

## Prompt reading, both GPUs

Measured prompt processing in `tok/s` with `ms per 512-token batch` in brackets (`-b 512 -ub 512`, uncached).

| Prompt length | GPU | Stock Vulkan | Stock HIP | Wide kernel | Wide + fusion | All patches |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2K tokens | 8065S | 387 (two runs) | 461 (1,048 ms, 6 reads) | 591 (813 ms, 6 reads) | 616 (778 ms, 6 reads) | **642** (two reads) |
| 2K tokens | 8060S | — | 463 (1,051 ms, two reads) | 581 (832 ms, two reads) | — | — |
| 20K tokens | 8065S | — | 450 (1,131 ms, two reads) | 564 (901 ms, two reads) | 587 (871 ms, 3 reads) | **608** (one read) |
| 20K tokens | 8060S | — | 450 (1,131 ms, one read) | 562 (906 ms, one read) | — | — |
| 60K tokens | 8065S | — | 399 (1,281 ms, one read) | 471 (1,082 ms, one read) | — | — |
| 60K tokens | 8060S | — | 396 (1,288 ms, one read) | 470 (1,086 ms, one read) | — | — |

At 40,000 tokens per slot on the 8065S, grouped attention (`GGML_HIP_FATTN_GQA16=1`) cuts a 512-row reading batch by **12%** (`1,072` to `949 ms`, two runs).

## Component details and caveats

- **Packed kernel, 3–16 rows (`patches/hip/0001`–`0003`):** 16-row step drops from 115.6 to 85.5 ms on 8065S (two runs) and 114 to 88 ms on 8060S (two runs) ([results](../results/2026-12-25-hip-uniform-q4k/README.md), [8060S](../results/2026-12-25-radeon-8060s/README.md)).
- **In-place weight packing (`patches/hip/0019`–`0021`):** packs 282 uniform Q4_K tensors in place inside their original GPU slots (64 KiB internal alignment; 57 `O` tensors stay doubled at 0.77 GiB), cutting steady GTT by **13.6 GiB** (`33.39` to `19.77 GiB` with `--mmproj`; `31.58` to `18.22 GiB` without) with 22/22 bit-identical FP32 logits. Misses the `+0.5%` short-replay speed limit (`+0.7%` to `+1.9%`; first answers after load/wake slower), and without a drafter runs at **2.36 tok/s** (**6.1x slower** than stock HIP's `14.37 tok/s`; warning logged by `0020`) ([results](../results/2026-12-26-hip-pack-in-place/README.md)).
- **Reading kernel with fusion (`patches/hip/0006`, `0009`, `0011`, `0013`):** wide kernel gains +28% at 2K, +25% at 20K and +18% at 60K on 8065S; fusing FFN gate, up, SwiGLU and down-rounding adds +3.8% at 2K and +4.1% at 20K ([wide](../results/2026-12-25-hip-prompt-reading/README.md), [fusion](../results/2026-12-26-hip-wide-fusion/README.md)).
- **Several-slot scheduling (`patches/server/0001`–`0003`):** joining the drafter KV cache adds +13.0% tok/s at four slots, 7 drafts, short code prompts (two passes; cross-slot isolation not established on HIP) ([results](../results/2026-12-25-draft-kv-unified/README.md)). Dynamic drafts (`15,7,7,7`, 32 rows max) raise four-writer code throughput from 125 to 197 tok/s against `15,7,3,3` on the 8060S [replay](../results/2026-12-26-stock-hip-replay/README.md) (one run). Merging slot gaps cuts a step with slots 0, 1 and 3 from 157 to 91 ms ([one run](../results/2026-12-25-server-slots/README.md)).
- **Grouped attention (`patches/hip/0015`):** at 40,000 tokens per slot (two runs, 8065S), saves 6.8 ms at 1x16 rows, 11.7 ms at 4x4, 14.6 ms at 4x8 (-12.9%), and 124 ms (-12%) on a 512-row read; gains are smaller at shorter contexts ([results](../results/2026-12-26-hip-grouped-attention/README.md)).
- **Column groups and opt-in `O` (`patches/hip/0017`):** cuts a traced 32-row step at 40,964 tokens/slot on 8065S by 5.31 ms (`139.99` to `134.69 ms`, -3.8%, one run). Enabling `GGML_HIP_GLIMMER_Q4K_WIDE_O=1` (accepted exception at 17–32 columns only) saves another 3.41 ms (`131.28 ms`, -6.2% total) ([results](../results/2026-12-26-hip-column-groups/README.md)).
- **Host tokenization (`patches/server/0005`–`0006`):** across 145 recorded agent requests with `--mmproj` (CPU only, one run), pre-step tokenization drops from 22.52 s to 6.33 s (compiled regex cache, on by default) and 0.14 s (opt-in chat part token cache; total host prep 24.41 to 1.46 s at 0.98 MiB RAM) ([results](../results/2026-12-26-host-latency/README.md)).
- **Sampling (`patches/server/0009`–`0010`):** fixes `llama.cpp` b13489 continuing after an accepted EOG token on the rejection path (47/126 random cases dropped to 0/252) with fallback guards. Opt-in fast top-k (`LLAMA_SAMPLER_FAST_TOPK=1`) saves about **2.9 ms** per full four-slot step (`117.3` to `114.4 ms`, -2.5%, paired ABBA runs at 40K on 8065S; about `1.0 ms` unexplained; no measurable change at one slot; no throughput gain claimed) ([results](../results/2026-12-26-sampling/README.md)).
- **Sampled drafts (`patches/server/0012`–`0015`):** keeps draft RNG continuity across unified-KV resumes (`0012`, always on) and adds an opt-in temperature table (`0013`), lifting real-agent thinking tok/s by +14% (4a) and +17% (1a) in plain chains ([results](../results/2026-12-26-sampled-drafts/README.md)).
- **Cheaper turns and safe restore (`patches/server/0016`–`0018`):** checkpoint spacing (`LLAMA_SERVER_CKPT_SPACING=1024`), full prompt pieces beside writers, lazy sampler copy, joined state reads (`LLAMA_STATE_JOIN_READS=1`), and always-on SWA window-completeness restore (`0018`); cuts 4-agent short replay by ~3% ([results](../results/2026-12-26-cheaper-turns/README.md)).
- **Draft branch trees (`patches/server/0019`–`0025`):** drawn first guess with fixed backup branches (`--spec-draft-branch --spec-draft-sampling probabilistic`); raises controlled 12-start thinking tokens/step by **+29.5%** (1 agent) and **+12.1%** (4 agents) with code +1.1% to +2.4% and flat step times; growth model fitted on the same four tasks ([results](../results/2026-12-26-draft-tree/README.md)).

## Accuracy and recorded misses

- **Combined whole-model logits (all switches including `GGML_HIP_GLIMMER_Q4K_WIDE_O=1`):** pass our limits against an FP32 Vulkan reference across five texts (10,080 positions) at 16, 32 and 512 rows. The limits were fixed beforehand for 32 and 512 rows, not for 16. The build with draft trees gave the same figures:
  - 16 rows: 67 flips (limit 90), mean KL `0.000394` (limit `0.000508`), p99 KL `0.00420` (limit `0.00641`).
  - 32 rows: 77 flips (stock 72, limit 90), mean KL `0.000452` (stock `0.000384`, limit `0.000508` — 89% of limit; 91% in standalone grouped attention), p99 KL `0.00469` (stock `0.00434`, limit `0.00641`).
  - 512 rows: 60 flips (stock 67), mean KL `0.000421` (stock `0.000381`), p99 KL `0.00503` (stock `0.00483`).
  - In-place packing (`GGML_HIP_GLIMMER_Q4K_INPLACE=1`) matches unset **bit-for-bit in 22 of 22 checks** across 1 slot, 4 slots, and a second shared context (`1` to `512` rows).
- **Real coding agents:** **200 of 200** tasks (2,000 of 2,000 hidden tests) passed across all 50 final runs on two machines (`40/40` per setting, `0` GPU kernel log errors). Because every setting passed all tasks, these four tasks cannot show a small quality difference ([results](../results/2026-12-27-stock-comparison/README.md)).
- **Recorded miss 1 — grouped attention (`GGML_HIP_FATTN_GQA16=1`) at 60K tokens:** on non-repeating text (20 places), reading the full 60K prompt and decoding with `GQA16=1` vs `GQA16=0` missed our `4.2e-4` mean KL limit (`4.49e-4` at 4 rows, **`7.96e-4` at 8 rows** = `3.46x` stock `8 vs 16`, `7.45e-4` at 16 rows, `6.97e-4` at 32 rows; `0` flips at 4 and 8 rows, `3`/`2` flips at 16/32 rows). Decode-only on the same OFF-read KV cache passed (`2.59`–`3.13e-4`), and end-to-end 130K passed all four shapes (`1.64`–`3.65e-4`). The raw data of this check is not published.
- **Recorded miss 2 — uniform kernel at 3 rows:** on the initial 3-text suite, the 3–16 row kernel changed 6 greedy tokens on the code text against a pre-registered limit of 5 (stock changed 1). A registered follow-up on five new code texts (10,200 tokens) passed at 3 rows (20 changed vs stock 23, limit 28), and the initial miss remains on record ([details](../results/2026-12-25-hip-uniform-q4k/README.md#whole-model)).
- **Recorded miss 3 — `attn_output` (`O`) in the wide kernel:** on the single-matrix check with -1/+1 inputs, the `6,656 x 4,096` attention output projection reached `1.52` times stock's largest error against a pre-registered limit of `1.5` (0.02756 vs 0.02722; RMS error passed and all values were finite with intact guards). `O` stays on stock above 16 columns unless `GGML_HIP_GLIMMER_Q4K_WIDE_O=1` is set as an explicit accepted exception for 17–32 columns only ([wide results](../results/2026-12-25-hip-prompt-reading/README.md#single-products), [column groups](../results/2026-12-26-hip-column-groups/README.md)).
