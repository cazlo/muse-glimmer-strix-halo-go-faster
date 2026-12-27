# Full fixed-output replay against stock HIP on a Radeon 8060S (builds up to 4), 2026-12-26

**Measured on one machine (Strix Halo, Radeon 8060S, 128 GB), one run per setting except `combined` with four agents (3 runs). These baselines are stock HIP (`llama.cpp` b13489 on ROCm/HIP), not stock Vulkan, and in this replay "stock HIP" was our build 3 binary with every kernel and server switch unset (verified by counters below).** For the newer 50-run randomized real-agent comparison against unpatched stock Vulkan and unpatched stock HIP binaries on both machines, see [results/2026-12-27-stock-comparison](../2026-12-27-stock-comparison/README.md).

Earlier [runs with real coding agents](../2026-12-26-planned-tasks/README.md) had no stock kernel baseline, and thinking length varied by more than a minute from run to run. Here every setting replays the exact same recorded token streams (four agents in parallel, 133 requests, 149,387–149,419 prompt tokens read, 54,195 tokens written; one agent running the four tasks in turn, 145 requests, 149,705–149,738 prompt tokens read, 55,831 tokens written), comparing **stock HIP** (build 3 with switches unset) against our builds up to build 4 (`rc2`, `combined`, `combined 15,7,7,7`, `build 3`, and `build 4`).

- **Four agents (measured, one run per stock setting):**
  - Stock HIP, 3 drafts (llama.cpp default): **1,414.1 s** (38.32 written tok/s over total time).
  - Stock HIP, 6 drafts (our recommended stock draft length): **1,213.9 s** (44.65 tok/s) — **-14.2%** vs stock 3 drafts.
  - Against stock HIP, **build 3 (769.8 s, 70.40 tok/s)** takes **45.6% less time than stock 3 drafts (1.84x faster)** and **36.6% less time than stock 6 drafts (1.58x faster)**.
  - **Build 4 (657.9 s, 82.38 tok/s)** takes **53.5% less time than stock 3 drafts (2.15x faster)**, **45.8% less time than stock 6 drafts (1.85x faster)**, and **14.5% less than build 3 (1.17x)**.
- **One agent, four tasks in turn (measured, one run each):**
  - Stock HIP, 6 drafts: **1,795.5 s** (31.09 written tok/s over total time).
  - Stock HIP, 15 drafts: **1,471.3 s** (37.95 tok/s) — **-18.1%** vs stock 6 drafts, almost entirely in code (715.0 to 411.1 s).
  - Against stock HIP, **build 3 (1,172.5 s, 47.62 tok/s)** takes **34.7% less time than stock 6 drafts (1.53x faster)** and **20.3% less time than stock 15 drafts (1.25x faster)**.
  - **Build 4 (1,084.3 s, 51.49 tok/s)** takes **39.6% less time than stock 6 drafts (1.66x faster)**, **26.3% less time than stock 15 drafts (1.36x faster)**, and **7.5% less than build 3 (1.08x)**.
- **Host load caveat (measured):** `stock HIP 6` (4 agents), `stock HIP 15` (1 agent), and both `build 4` runs ran on a completely quiet host (`load < 4` throughout; `build 4` max load `1.83` and `2.76`). `stock HIP 3` (4 agents, last ~4 min) and `stock HIP 6` (1 agent, mid-run ~5.4 min) each saw an unrelated host CPU load burst (load 12 to 15), adding a **projected ~11 to 25 s (~1 to 1.8%)** to `stock HIP 3` (quiet projected ~1,390 s; build 3 still ~44.6% faster, build 4 ~52.7% faster) and **~26 s (~1.5%)** to `stock HIP 6` (quiet projected ~1,769 s; build 3 still ~33.7% faster, build 4 ~38.7% faster).
- **What each build contains:** `rc2` has the uniform 3-to-16-row kernels (`patches/hip/` 0001 to 0003) and joined drafter (`patches/server/` 0001); `combined` adds the wide reading kernel, wide fusion, draft table (`15,7,3,3`, or `15,7,7,7` at 32 rows) and stream gaps (`patches/hip/` 0006 to 0012, `patches/server/` 0002 to 0003); `build 3` adds the graph-replay fix (`0013`), [host tokenization patches](../../patches/server/README.md#host-tokenization-0005-to-0007) (`0005`, `0006`) and earlier turn-handling patches; `build 4` adds grouped attention (`hip/0015`), column groups and opt-in `O` (`hip/0017`, `GGML_HIP_GLIMMER_Q4K_WIDE_O=1`), fast top-k (`server/0010`), checkpoint spacing (`1024`), and safe checkpoint restore (`server/0016` to `0018`). Neither `build 3` nor `build 4` includes draft branch trees or in-place weight packing.

`python3 tables.py` computes the tables from the files in this folder.

## Setup and proof that stock HIP ran

Strix Halo, Radeon 8060S, 128 GB, llama.cpp b13489, ROCm 10.2.0, `--no-kv-unified`, `--cache-ram 0`, `--ctx-size 524288` (`131,072` per slot for 4 slots), `-b 512 -ub 512`, no `--mmproj`. Fixed-output replay uses a test-only forced-output patch (off without its variable; not published).

For the stock HIP runs, **the build 3 binary ran with every kernel and server switch unset**, no `--spec-draft-kv-unified`, no `--spec-draft-n-by-slots`, and `LLAMA_UNICODE_REGEX_CACHE=0`. A two-slot concurrent proof run (slots 0 and 2 on a 4-slot server, 3 drafts, with `GGML_HIP_GLIMMER_Q4K_STATS=1` enabled in that proof run only) and checks on all four timed runs verified that stock HIP executed throughout ([`stock-verification.csv`](stock-verification.csv)):

- **Kernel counters (proof run):** `dispatched=0`, `tensors_packed=0`, `packed_bytes_total=0`, `fused=0`, `rounded_for_down=0`.
- **Timed runs:** zero `GGML_*` environment variables, zero patched kernel or server banners in startup logs, `kv_unified = 'false'`, **100% of drafter ubatches had `n_seqs = 1`** (33,263; 23,732; 17,078; 23,688 across the four runs), and **0 non-contiguous target ubatches**.

## Four agents (measured)

133 requests, 149,387–149,419 prompt tokens read, 54,195 tokens written, 0 failures. `combined` is the mean of 3 runs (`870.67`, `874.31`, `878.12 s`); every other column is **one run**. [`runs.csv`](runs.csv).

| Metric (measured) | stock HIP 3 (1 run) | stock HIP 6 (1 run) | rc2 (1 run) | combined (mean of 3) | combined 15,7,7,7 (1 run) | build 3 (1 run) | build 4 (1 run) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Total seconds** | **1,414.1** | **1,213.9** | 1,094.7 | 874.4 | 792.4 | 769.8 | **657.9** |
| vs stock HIP 3 | — | -14.2% (1.16x) | -22.6% (1.29x) | -38.2% (1.62x) | -44.0% (1.78x) | -45.6% (1.84x) | **-53.5% (2.15x)** |
| vs stock HIP 6 | +16.5% (0.86x) | — | -9.8% (1.11x) | -28.0% (1.39x) | -34.7% (1.53x) | -36.6% (1.58x) | **-45.8% (1.85x)** |
| **Written tok/s (total time)** | **38.32** | **44.65** | 49.51 | 61.98 | 68.39 | 70.40 | **82.38** |
| Reading (>64 prompt tok), s | 392.1 | 403.5 | 383.9 | 304.9 | 310.5 | 301.3 | 280.1 |
| **Reading (>64 prompt tok), tok/s** | **372.0** | **361.8** | 380.1 | 478.5 | 470.0 | 484.8 | **522.5** |
| Reading small (<=64 prompt tok), s | 72.1 | 80.2 | 62.1 | 50.4 | 59.4 | 51.1 | 20.3 |
| **All reading, tok/s** | **321.8** | **308.9** | 335.0 | 420.4 | 403.9 | 423.8 | **497.5** |
| Thinking, s | 430.3 | 392.3 | 294.4 | 249.3 | 242.5 | 240.8 | 206.5 |
| **Thinking, tok/s (tok/step)** | **40.8 (2.60)** | **43.1 (3.05)** | 59.5 (2.59) | 70.4 (2.72) | 68.8 (3.15) | 70.1 (3.18) | **83.7 (3.18)** |
| Code and tool calls, s | 519.3 | 337.7 | 354.1 | 269.4 | 179.8 | 176.3 | 150.8 |
| **Code, tok/s (tok/step)** | **61.9 (3.84)** | **91.2 (6.38)** | 90.9 (3.84) | 119.5 (4.16) | 171.3 (7.36) | 174.6 (7.35) | **210.8 (7.35)** |
| Longest writer wait, s | 1.71 | 1.73 | 1.72 | 1.57 | 1.43 | 1.38 | 1.15 |
| Longest first-token wait, s | 219.4 | 225.8 | 213.9 | 172.9 | 177.8 | 168.1 | 155.6 |

### Pure writing steps by number of writers (four agents, measured)

Steps with zero prompt tokens, shown as `tok/s (ms/step)`. [`by-writers.csv`](by-writers.csv).

| Writers / phase (measured) | stock HIP 3 | stock HIP 6 | rc2 | combined (mean of 3) | combined 15,7,7,7 | build 3 | build 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4 writers, all** | **69.2 (189.8)** | **80.8 (225.7)** | 106.7 (123.2) | 107.0 (123.0) | 133.6 (144.6) | 134.1 (144.7) | **169.7 (114.7)** |
| 4 writers, thinking | 54.6 (190.1) | 53.8 (225.9) | 84.0 (123.4) | 84.4 (123.2) | 85.3 (144.6) | 86.5 (144.9) | 109.3 (114.7) |
| 4 writers, code | 81.0 (189.5) | 112.7 (225.4) | 124.8 (123.0) | 125.0 (122.9) | 196.9 (144.5) | 196.9 (144.4) | 248.0 (114.7) |
| **3 writers, all** | **40.9 (246.5)** | **59.2 (259.9)** | 54.7 (184.1) | 81.5 (123.9) | 116.5 (145.3) | 123.8 (137.9) | **142.7 (117.8)** |
| 3 writers, thinking | 31.6 (245.0) | 35.9 (256.3) | 42.8 (182.6) | 63.7 (124.0) | 62.8 (148.9) | 65.9 (139.3) | 75.8 (119.0) |
| 3 writers, code | 46.1 (247.4) | 73.0 (262.2) | 61.9 (185.1) | 92.2 (123.8) | 149.7 (143.1) | 156.0 (137.1) | 182.0 (117.2) |
| **2 writers, all** | **24.9 (256.4)** | **36.4 (237.2)** | 36.4 (174.5) | 81.2 (115.0) | 79.6 (116.0) | 80.6 (112.8) | **87.1 (105.4)** |
| 2 writers, thinking | 19.8 (254.1) | 24.3 (237.4) | 28.4 (174.3) | 52.5 (113.8) | 52.1 (113.7) | 52.4 (112.0) | 56.1 (105.0) |
| 2 writers, code | 29.8 (258.6) | 53.8 (236.9) | 44.1 (174.6) | 122.2 (116.9) | 120.0 (119.5) | 124.7 (114.2) | 136.3 (106.1) |
| **1 writer, all** | **25.3 (130.1)** | **38.0 (119.4)** | 35.0 (94.0) | 60.1 (109.5) | 57.4 (109.1) | 57.9 (107.6) | **63.7 (98.8)** |
| 1 writer, thinking | 21.4 (128.8) | 28.0 (118.8) | 29.2 (93.5) | 36.6 (107.6) | 36.4 (107.2) | 36.8 (106.2) | 40.6 (98.1) |
| 1 writer, code | 29.8 (131.5) | 55.4 (120.6) | 41.5 (94.5) | 122.9 (114.8) | 120.5 (115.4) | 125.8 (112.6) | 136.2 (100.9) |

- Without `--spec-draft-kv-unified` and `LLAMA_KV_STREAM_GAPS=1`, 2 and 3 writers on stock HIP are slower per step than 4 writers (**246.5 to 259.9 ms/step** for 3 writers and **237.2 to 256.4 ms/step** for 2 writers vs 189.8 to 225.7 ms for 4 writers), because non-contiguous slots split into two target passes while each slot runs DFlash separately.
- Even on stock HIP, 6 drafts beats llama.cpp's default 3 drafts with 4 agents (**-14.2%**, 1,213.9 vs 1,414.1 s): code acceptance rises from 3.84 to 6.38 tokens/step, cutting code time by 181.6 s.

## One agent, four tasks in turn (measured, one run each)

145 requests, 149,705–149,738 prompt tokens read, 55,831 tokens written, 0 failures. `combined 15,7,7,7` uses 15 drafts for 1 writer (same as `combined`). [`runs.csv`](runs.csv), [`by-writers.csv`](by-writers.csv).

| Metric (measured, one run each) | stock HIP 6 | stock HIP 15 | rc2 | combined | build 3 | build 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Total seconds** | **1,795.5** | **1,471.3** | 1,250.4 | 1,179.8 | 1,172.5 | **1,084.3** |
| vs stock HIP 6 | — | -18.1% (1.22x) | -30.4% (1.44x) | -34.3% (1.52x) | -34.7% (1.53x) | **-39.6% (1.66x)** |
| vs stock HIP 15 | +22.0% (0.82x) | — | -15.0% (1.18x) | -19.8% (1.25x) | -20.3% (1.25x) | **-26.3% (1.36x)** |
| **Written tok/s (total time)** | **31.09** | **37.95** | 44.65 | 47.32 | 47.62 | **51.49** |
| Reading (>64 prompt tok), s | 347.3 | 346.2 | 344.3 | 269.4 | 269.6 | 256.4 |
| **Reading (>64 prompt tok), tok/s** | **420.0** | **421.4** | 423.7 | 541.4 | 541.1 | **568.7** |
| Reading small (<=64 prompt tok), s | 38.2 | 37.4 | 35.0 | 29.4 | 29.5 | 14.2 |
| **All reading, tok/s** | **388.4** | **390.3** | 394.7 | 500.9 | 500.6 | **553.2** |
| **1 writer, all: tok/s (ms/step)** | **39.6 (121.5)** | **51.5 (131.1)** | 64.3 (104.8) | 63.6 (106.0) | 64.2 (105.1) | **68.9 (98.1)** |
| Thinking, s | 689.6 | 671.1 | 534.5 | 539.8 | 539.1 | 505.0 |
| **Thinking: tok/s (ms/step, tok/step)** | **27.0 (120.0, 3.23)** | **27.5 (129.0, 3.54)** | 34.8 (102.5, 3.57) | 34.6 (103.8, 3.59) | 34.9 (103.6, 3.62) | **38.1 (97.1, 3.70)** |
| Code, s | 715.0 | 411.1 | 331.2 | 335.7 | 328.9 | 303.2 |
| **Code: tok/s (ms/step, tok/step)** | **51.9 (123.0, 6.38)** | **90.6 (134.7, 12.21)** | 112.0 (108.8, 12.18) | 110.2 (109.9, 12.11) | 112.1 (107.7, 12.07) | **120.3 (99.8, 12.00)** |
| Longest writer wait, s | 0.49 | 0.50 | 0.50 | 0.50 | 0.47 | 0.36 |
| Longest first-token wait, s | 66.5 | 66.5 | 66.1 | 52.0 | 52.1 | 49.5 |

## Host telemetry during stock HIP runs (measured)

5-second samples during each run. [`telemetry.csv`](telemetry.csv).

| Run | Samples | Load med / max | Samples load >= 4 | Temp med / max, C | Power med, W | Clock med, MHz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Four agents, stock HIP 3 | 284 | 1.16 / 15.89 | 49 (last ~4 min) | 56.0 / 70.0 | 108.1 | 2,888 |
| Four agents, stock HIP 6 | 244 | 1.25 / 3.87 | 0 (quiet) | 58.0 / 71.0 | 111.3 | 2,888 |
| One agent, stock HIP 15 | 296 | 1.22 / 2.44 | 0 (quiet) | 57.0 / 69.0 | 113.0 | 2,891 |
| One agent, stock HIP 6 | 361 | 1.29 / 14.31 | 65 (mid-run ~5.4 min) | 55.0 / 68.0 | 104.0 | 2,893 |

## Not covered

- Repeats for stock HIP, `rc2`, `combined 15,7,7,7`, `build 3` or `build 4` (one run each).
- Stock Vulkan (not measured in this replay; these baselines are stock HIP only).
- Draft branch trees and in-place weight packing (covered in [results/2026-12-27-stock-comparison](../2026-12-27-stock-comparison/README.md)).
- Real agent output quality (fixed-output replay forces recorded tokens; it measures timing only).
- `--cache-ram` at default and `--mmproj` loaded (all replays ran with `--cache-ram 0` and no projector).
