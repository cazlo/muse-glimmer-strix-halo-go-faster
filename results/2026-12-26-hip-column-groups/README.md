# Column groups for 17 to 32 columns, and opt-in O at 17 to 32 columns, 2026-12-26

**Both switches off by default, prototype, one machine (Gorgon Halo, Radeon 8065S).** [Patches 0017 and 0018](../../patches/hip/README.md#column-groups-0017-to-0018) add:

1. **`GGML_HIP_GLIMMER_STEP_GROUPS=1`:** routes small products with 17 to 32 columns (`Q4_K` with at most 1,024 weight rows — K, V and the drafter's small matrices — and `BF16` drafter products) through the existing 16-column kernels in groups of 16 columns, in one launch (no new kernel).
2. **`GGML_HIP_GLIMMER_Q4K_WIDE_O=1` (accepted exception, off by default):** lets the [wide kernel](../2026-12-25-hip-prompt-reading/README.md) take the attention output projection `O` (`6,656 x 4,096`, target and drafter) **at 17 to 32 columns only**. On the single-matrix check, `attn_output` failed the pre-registered limit of `1.5` at **`1.52` times stock's largest error**; that recorded miss stands, and this switch is an explicit opt-in exception restricted to 17 to 32 columns (above 32 columns, `O` stays on stock).

- **Traced 32-row step at 40,964 tokens per slot (measured, one run per setting, medians of 104 to 108 steps):** `GGML_HIP_GLIMMER_STEP_GROUPS=1` cuts the step by **5.31 ms** (139.99 to **134.69 ms**, **-3.8%**): K and V drop 5.98 to 1.89 ms (-4.09 ms), drafter BF16 drops 2.74 to 1.40 ms (-1.34 ms), drafter 1,024-row Q4_K drops 1.21 to 0.74 ms (-0.47 ms), and all other parts together rise by 0.59 ms (noise). Adding `GGML_HIP_GLIMMER_Q4K_WIDE_O=1` cuts another **3.41 ms** (134.69 to **131.28 ms**, **-2.5%**; total **-8.71 ms**, **-6.2%**), with target `O` dropping 6.40 to 3.97 ms (-2.43 ms) plus the drafter's five `O` products (-0.24 ms). The other 0.7 ms lie in parts that the switch does not touch, such as norms and gaps, so they may be chance.
- **16-row step:** unchanged (the switches act only from 17 columns up).
- **Short fixed-output replay, column groups alone (measured, one run per setting):** 4-writer steps drop **-3.3%** (140.77 to 136.07 ms), 3-writer steps **-1.1%** (132.62 to 131.14 ms), 1- and 2-writer steps unchanged; total four-agent time moved 182.62 to 179.54 s (-1.7%; -0.9% against the earlier 181.24 s reference, because reading varied 2.1% between runs and groups do not touch reading).
- **Correctness (measured on the final build):** unit test passes 69/69 cases across all five settings (30/30 required shapes bit-exact with 16-column products; 50/50 with max columns raised to 64; 9/9 misaligned or padded BF16 views refused and left on stock). Whole-model frozen logit limits pass at 32 rows with groups and `O` together (`60` flips <= 90, mean KL `0.000414` <= `0.000508`, p99 KL `0.00473` <= `0.00641`).

`python3 tables.py` computes the tables from the files in this folder.

## Setup

Gorgon Halo, Radeon 8065S, 192 GB, llama.cpp b13489, ROCm 10.2.0, `throughput-performance`. Built on top of the published HIP and server patches plus 0017 and 0018.

**Published and measured builds:** after code review, four changes went into the published patches (`0017` and `0018`): stricter BF16 view alignment/stride checks (rows multiple of 8 bytes, weights aligned to 4 bytes, activations to 8 bytes), restricting to `gfx1151`, atomic one-time logging + dispatch counter, and restricting `GGML_HIP_GLIMMER_Q4K_WIDE_O=1` to 17 to 32 columns only. **The traced step timings and short replay come from the build before those fixes; the unit test with 9 view cases, dispatch-count trace verifying >32 columns stay on stock for `O`, and combined 32-row logits ran on the final build.** That build also held the separate `fuse-glu` patch, which took no product. The exact published patch set has not been built.

## Traced 32-row step at 40,964 tokens per slot (measured, one run per setting)

Four slots of 8 rows (`rocprofv3` traced medians of 108, 104 and 108 steps). [`step-32-trace.csv`](step-32-trace.csv).

| Part of step (ms, median) | Unset | Groups (`STEP_GROUPS=1`) | Groups + `WIDE_O=1` | Groups - Unset | Groups + O - Unset |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Whole step** | **139.99** | **134.69** | **131.28** | **-5.31 (-3.8%)** | **-8.71 (-6.2%)** |
| K and V (104 products) | 5.98 | 1.89 | 1.93 | -4.09 | -4.04 |
| Target `O` (52 products) | 6.39 (stock) | 6.40 (stock) | 3.97 (wide) | +0.02 | -2.42 |
| Drafter BF16 (12 products) | 2.74 (BLAS) | 1.40 (groups) | 1.39 (groups) | -1.34 | -1.35 |
| Drafter Q4_K, 1,024 rows (20 products) | 1.21 | 0.74 | 0.76 | -0.47 | -0.45 |
| Drafter Q4_K, 6,656 rows (5 products) | 0.68 | 0.65 | in packed wide | -0.02 | — |

Differences come from unrounded medians and can differ by 0.01 from the rounded columns.

- One launch for all groups against one launch per group gave 134.69 vs 135.04 ms (no whole-step difference); default stays one launch.
- At 512 rows on the earlier unrestricted build, an 8,196-token read gave 573.1 tok/s unset vs 573.8 tok/s with `O` on (+0.1%, one run each), and 256-row logits hit 87/90 flips. Restricting `GGML_HIP_GLIMMER_Q4K_WIDE_O=1` to 17 to 32 columns keeps the 32-row step gain while leaving prompt reading on stock.

## Short replay, column groups alone (measured, one run per setting)

Fixed-output replay (`15,7,7,7` drafts, 32 rows, `--cache-ram 0`, `WIDE_O` off). [`replay.csv`](replay.csv).

| Metric | Unset | Groups | Change |
| --- | ---: | ---: | ---: |
| Four agents, 4 writers, ms/step | 140.77 | **136.07** | **-3.3%** |
| Four agents, 3 writers, ms/step | 132.62 | 131.14 | -1.1% |
| Four agents, 2 / 1 writers, ms/step | 105.80 / 108.21 | 105.85 / 107.94 | 0.0% / -0.2% |
| Four agents, thinking + code, s | 99.85 | 98.22 | -1.6% |
| Four agents, total, s | 182.62 | 179.54 | -1.7% (-0.9% vs 181.24 s ref) |
| One agent, total, s | 190.51 | 190.17 | -0.2% (noise) |
| Accepted drafts (4 agents / 1 agent) | 10,006 / 6,575 | 10,005 / 6,579 | |

## Correctness (measured)

Whole-model logits against the [registered limits](../../reference/wide-prereg/README.md) (five texts, 10,080 positions; limits: 90 flips, mean KL `0.000508`, p99 KL `0.00641`). [`logits.csv`](logits.csv).

| Build | Setting | Rows | Flips (<= 90) | Mean KL (<= 0.000508) | p99 KL (<= 0.00641) | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Reference | Stock (frozen) | 32 | 72 | 0.000384 | 0.00434 | |
| Reference | Wide (frozen) | 32 | 63 | 0.000400 | 0.00480 | |
| Before review | `STEP_GROUPS=1` | 24 | 73 | 0.000440 | 0.00533 | row count not frozen beforehand |
| Before review | `STEP_GROUPS=1` | 32 | 73 | 0.000446 | 0.00527 | pass |
| Before review | `WIDE_O=1` (unrestricted) | 32 | 74 | 0.000432 | 0.00500 | pass |
| Before review | `WIDE_O=1` (unrestricted) | 256 | **87** | 0.000400 | 0.00457 | earlier build; published switch leaves >32 on stock |
| **Final** | **Groups + `WIDE_O=1` (all switches)** | **32** | **60** | **0.000414** | **0.00473** | **pass** |

- **Untouched widths:** text 1 logits at 16, 64 and 512 rows match unset bit for bit (`STEP_GROUPS=1` takes 17 to 32 columns only).
- **Unit tests on the final build ([`unit-checks.csv`](unit-checks.csv)):** `test-glimmer-step-groups` passed all 5 settings (`on`, `plain`, `calls`, `c64`, `off`), 69 cases each, 0 failures: 30/30 required shapes bit-exact with 16-column products (50/50 at max 64 columns), and 9/9 misaligned or padded BF16 view cases refused (0 dispatches to groups).
- **Multi-slot greedy schedule note:** in an earlier four-slot check at 40,964 tokens, slots 0 and 1 diverged from slots 2 and 3 at token 14 with groups unset. Forced-schedule checks showed the same divergence occurs with stream gaps unset and with all switches unset (stock kernels) whenever slots 0 and 1 share a prefill batch while slots 2 and 3 read alone; when all four read with equal batch widths, all four write identical tokens with groups unset and set.

## Not covered

- Repeating the traced step timings and short replay on the final build (the review fixes change dispatch guards and cap `O` to 17 to 32 columns, not the 32-row kernel arithmetic).
- Bitwise wrapped-window slot-isolation test specifically at 17 to 32 rows (the existing gap isolation test uses 8 to 16 or 36 rows; risk is low because column groups are bit-exact per column against 16-column products).
- Building and running the exact published patches.
- Steps of 17 to 23 rows, Radeon 8060S, power, Vulkan, or a soak test.
