# Grouped attention for 16 query heads per K/V head, 2026-12-26

**Off by default (`GGML_HIP_FATTN_GQA16=1`), prototype, one machine (Gorgon Halo, Radeon 8065S).** Where 16 query heads share one K/V head (Muse Glimmer 1.5 has 32 query heads and 2 K/V heads), stock llama.cpp grouped at most 8 query heads per tile, reading K and V two to four times per slot. [Patches 0015 and 0016](../../patches/hip/README.md#grouped-attention-0015-to-0016) add 64-, 128- and 256-column tiles covering 4, 8 and 16 rows across all 16 query heads with a double-buffered K/V loop.

- **Whole target steps at 40,000 tokens per slot (measured, two runs each):** saves **6.8 ms** at 1 x 16 rows (84.0 to 77.3 ms), **11.7 ms** at 4 x 4 rows (96.6 to 84.9 ms), **14.6 ms** at 4 x 8 rows (113.3 to 98.6 ms), and **124 ms (12%)** on a 512-row reading batch (1,072 to 949 ms). **These step gains are measured at 40K tokens per slot; gains are smaller at shorter contexts.**
- **Short fixed-output replay (measured, one run per on setting):** total time drops **-5.9%** with four agents (181.2 to 170.5 s; 4-writer step 140.5 to 125.9 ms, -10.4%) and **-7.2%** with one agent (190.7 mean of 3 runs to 177.0 s; 1-writer step 102.8 to 95.4 ms).
- **Whole-model logits (measured on the final build):** passes the frozen limits at 4, 16, 32 and 512 rows, **but 32 rows sits at 91% of the mean KL limit (`4.64e-4` of `5.08e-4`) and 93% of the p99 KL limit (`0.00594` of `0.00641`)**, leaving little room for further approximations.
- **Slots stay separate:** 33 of 33 wrapped-window gap checks equal stock's split pieces to the last digit; repeat, masked-cell and cross-stream bit tests show zero changed bits across all 120 FP64 test cases.

`python3 tables.py` computes the tables from the files in this folder.

## Setup

Gorgon Halo, Radeon 8065S, 192 GB, llama.cpp b13489, ROCm 10.2.0, `throughput-performance`. Built on top of the published HIP and server patches plus 0015 and 0016 (plus a replay test patch for the replay run only).

**Published and measured builds:** after code review, four changes went into the published code (`0015` and `0016`): HIP-only guards with stubs on non-RDNA3 targets (compile-probed for `gfx1201`, `gfx90a`, `gfx1030` and `gfx942`), stricter alignment/mask/V-extent dispatch checks, empty-row accounting in the FP64 test driver, and changing the softmax exponential from fused FMA-then-`exp2` to subtract-max, scale, then `exp2`. **The short replay and full 40K step table come from the build just before the exponential change; the attention-alone table comes from an earlier build where only Q loading differed.** The three exponential forms were timed against each other on the final build (below). The exact published set has not been built; our builds held other patches too.

## Short replay (measured, one run per on setting)

Same fixed-output workload (`15,7,7,7` drafts, 32 rows, `--cache-ram 0`). Off baselines come from the published HIP+server build (1 run for four agents, mean of 3 runs for one agent; replay spread 0.1 to 0.5%). [`replay.csv`](replay.csv).

| Workload | Off | On (`GGML_HIP_FATTN_GQA16=1`) | Change |
| --- | ---: | ---: | ---: |
| Four agents, total (one run each) | 181.2 s | **170.5 s** | **-5.9%** |
| Four agents, 4 writers, ms/step | 140.5 | 125.9 | -10.4% |
| One agent, total (3 runs off, 1 run on) | 190.7 s | **177.0 s** | **-7.2%** |
| One agent, 1 writer, ms/step | 102.8 | 95.4 | -7.2% |
| Reading, full steps, 4 agents / 1 agent, tok/s | 477 / 515 | 498 / 555 | +4.3% / +7.8% |

## Whole target steps at 40,000 tokens per slot (measured)

Two runs per setting in the order off, on, on, off; median of 15 steps each. [`whole-steps-40k.csv`](whole-steps-40k.csv).

| Slots x rows (40,000 tokens per slot) | Off, ms | On, ms | Saved, ms |
| --- | ---: | ---: | ---: |
| 1 x 16 | 84.0 | 77.3 | 6.8 |
| 2 x 8 | 84.7 | 80.5 | 4.2 |
| 3 x 4 (slots 0, 1, 3 with a stream gap) | 86.0 | 83.9 | 2.1 |
| 4 x 4 | 96.6 | 84.9 | 11.7 |
| 4 x 8 | 113.3 | 98.6 | 14.6 |
| Reading, 1 x 512 | 1,072.4 | 948.7 | 123.7 (12%) |

### Three exponential forms (measured on final build)

Two runs of 30 steps each at 40,000 tokens per slot, and 16-row logits across all five texts (10,080 positions). [`exp-forms-steps.csv`](exp-forms-steps.csv), [`logits-pooled.csv`](logits-pooled.csv).

| Form | 16-row mean KL | 16-row flips | 1 x 16 step, ms | 4 x 8 step, ms |
| --- | ---: | ---: | ---: | ---: |
| Switch off (steps from the table above, earlier build) | 3.80e-4 | 57 | 84.0 | 113.3 |
| Before review: fused FMA, then `exp2` | 4.74e-4 | 63 | 77.23 | 98.61 |
| Stock's `expf(score - max)` | 4.05e-4 | 65 | 77.54 | 98.92 |
| **Published: subtract, scale, `exp2`** | **3.94e-4** | 67 | **77.36** | **98.46** |

Subtracting the maximum before scaling lowers 16-row mean KL by `0.80e-4` against the earlier fused form (95% interval 0.44 to 1.20e-4; against off, `+0.14e-4`, 95% interval -0.16 to +0.49e-4) and restores position 0 KL to match off, at +0.13 ms for 1 x 16 and no cost at 4 x 8.

## Attention alone (measured)

Two runs each (within 2%). [`attention-alone.csv`](attention-alone.csv).

| 13 global layers at 40,960 tokens (slots x rows) | Off, ms | On, ms | Speedup |
| --- | ---: | ---: | ---: |
| 1 x 4 | 4.3 | 3.4 | 1.25x |
| 1 x 8 | 5.6 | 3.6 | 1.56x |
| 1 x 16 | 10.3 | 5.3 | 1.95x |
| 1 x 32 | 20.4 | 9.6 | 2.13x |
| 4 x 4 | 23.1 | 11.3 | 2.04x |
| 4 x 8 | 25.6 | 13.2 | 1.95x |
| 4 x 16 | 50.7 | 18.8 | 2.70x |
| 4 x 32 | 101.9 | 39.7 | 2.57x |

512-row reading batch, 13 global layers:

| Depth, tokens | Off, ms | On, ms | Saved, ms |
| ---: | ---: | ---: | ---: |
| 2,048 | 13.3 | 9.5 | 3.8 |
| 20,480 | 122.8 | 84.7 | 38.1 |
| 40,960 | 286.7 | 168.2 | 118.4 |
| 60,416 | 441.0 | 254.1 | 186.9 |

The 39 sliding-window layers (2,560 keys) fall from 48.0 to 34.9 ms at 512 rows; with one slot and 2 to 4 rows they take about 0.2 ms more per step.

## Correctness (measured)

Whole-model logits against the [registered limits](../../reference/wide-prereg/README.md) (five texts of 2,048 tokens, 10,080 positions; limits: 90 flips, mean KL `5.08e-4`, p99 KL `0.00641`). [`logits-pooled.csv`](logits-pooled.csv), [`logits.csv`](logits.csv).

| Rows | Setting (final build unless noted) | Flips (<= 90) | Mean KL (<= 5.08e-4) | % of limit | p99 KL (<= 0.00641) | % of limit |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4 | on | 66 | 3.68e-4 | 72.5% | 0.00401 | 62.6% |
| 16 | off (before review) | 57 | 3.80e-4 | 74.8% | 0.00434 | 67.8% |
| 16 | on | 67 | 3.94e-4 | 77.5% | 0.00420 | 65.5% |
| **32** | **on** | **67** | **4.64e-4** | **91.4%** | **0.00594** | **92.7%** |
| 512 | off (before review) | 65 | 4.28e-4 | 84.3% | 0.00535 | 83.4% |
| 512 | on | 60 | 4.21e-4 | 82.9% | 0.00503 | 78.4% |

- **32 rows is at 91% of the mean KL limit (93% of p99)** and did not drop with the new exponential form (4.64e-4 vs 4.37e-4 before); there is no switch-off run at 32 rows on this build. 8 rows was not rerun on the final build (on the earlier build it had the same bits as 4 rows).
- **FP64 attention checks on the final build ([`fp64-checks.csv`](fp64-checks.csv)):** 120 cases covering 1 to 4 streams, 256 to 40,960 keys, 2 to 512 rows, and wrapped 2,048-token windows; 0 repeat, masked-cell or cross-stream bit changes; rows seeing no key are verified zero. At 40K keys, RMS error is +2% at 4 rows and 11 to 21% lower than stock at 8 and 16 rows. **It is higher than stock's in some cases:** 2 rows at 8K keys 19 to 40% (at most 4.6e-4 RMS), 4 rows at 256 to 2,048 keys 18 to 33% (at most 3.6e-4 RMS), 512 rows at 256 to 2,048 keys 5 to 8%, and with a wrapped window of 2,048 tokens 12% at 4 and 512 rows with one slot. An earlier build had 13% at 512 rows and 8K keys. At short caches 8, 16 and 32 rows are equal or lower.
- **Whole model at 40K tokens (build before the exponential change):** same best token in all 92 checked positions, mean KL at most `4.2e-4`.
- **Slot isolation:** passed on the final build (`33` wrapped-window results equal to stock's split pieces).
- **Switch off:** all 673 device functions of the changed files compile to identical instructions except source line numbers in stubs and print helpers.
- **Registers and scratch:** 192 vector registers (compiler estimate 8 waves per SIMD vs 5 at 256; not measured directly), with 704, 532 and 312 bytes of scratch per lane for the 64-, 128- and 256-column tiles.

## Not covered

- Repeating the full replay and 40K step table on the final exponential build (the three forms were timed directly against each other instead).
- Building and running the exact published patches.
- Testing the new dispatch refusals (misaligned or undersized views) with a live test case; they were checked by code reading only.
- Real coding-agent runs with hidden tests, a second machine (Radeon 8060S), contexts above 60K tokens, more than four slots, or a soak test.
- With one slot and 2 to 4 rows, the 39 sliding-window layers take about 0.2 ms more per step.
