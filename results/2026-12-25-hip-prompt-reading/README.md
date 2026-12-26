# Faster prompt reading on HIP, 2026-12-25

**Two prototypes, both off by default. One machine, one evening, one boot, few reads.** A test on a Radeon 8060S follows in its own results.

- **The wide kernel** multiplies the converted `Q4_K` weights of the [kernel for 3 to 16 rows](../../patches/hip/README.md#the-uniform-kernel-0002-to-0005) with 17 to 512 rows. It reads prompts 28% faster at 2K tokens, 25% at 20K and 18% at 60K.
- **The fusion** opens llama.cpp's fused gate, up and SwiGLU kernel, made for NVIDIA, for this chip. It saves 2.6 to 2.9% of the reading time, with the bits of stock.
- **The two gains do not add up.** The wide kernel replaces the products that the fusion speeds up. The two series were never built together.

What to know before the numbers:

- **One matrix stays on stock.** `attn_output` failed a limit for single products that was fixed beforehand, so the wide kernel does not take it. Only its largest error is over the limit: nothing was written outside the result and every value is finite. [Details](#single-products).
- **A speed limit was missed first and met later.** An FFN product at 512 rows was to take at most 4.1 ms. An earlier build took 4.14 ms for FFN down. The maintainer then raised the limit to 4.51 ms, after the miss. The published kernel takes 3.89 ms and meets the first limit too.
- **Slightly less accurate than stock:** the mean KL is 1 to 17% above stock's, inside the registered limit of 1.25 times stock's worst. [What that means](#whole-model).
- **Figures for several slots are estimates.**

`python3 tables.py` computes the tables from the files in this folder.

## Setup

Machine and model files as in the [stock HIP baseline](../2026-12-25-hip-baseline/README.md#setup): Gorgon Halo, Radeon 8065S, 192 GB, llama.cpp b13489, ROCm 10.2.0. Power profile `throughput-performance` of `tuned`. Temperature 0 and seed 1 unless stated, prompt date 2026-12-25.

| Name in the files | Meaning |
| --- | --- |
| `stock` | The build of the series with no switch set. For whole-model logits: a build of b13489 without these patches |
| `packed` | `GGML_HIP_GLIMMER_Q4K=1 GGML_HIP_FEW_WIDE=1`: our kernels at 3 to 16 rows, stock above |
| `wide` | `packed` and `GGML_HIP_GLIMMER_Q4K_WIDE=1` |
| `fused` | `GGML_HIP_FUSE_GLU=1`. In reads, the 400-token answer, whole-model logits and the comparisons named `packed-low`, both sides also had the `packed` switches; in `packed-high` only the fused side |

**Builds.** The wide kernel and the fusion are two builds, `libggml-hip.so` sha256 `a694005c...a874` and `0a3b5955...95e2`. The fusion patches are the measured files. The wide build also held things that are not in the published series: an experiment that rounds the activations once for gate and up (off; it [gained nothing](#wide-kernel)), a log of every batch, and the [server patch](../../patches/server/README.md) (on only for several slots). **The published wide series without these extras is a third build,** `4040aedf...11fe`. Its wide kernel has the same instructions as the measured one, and it passed the driver's checks, the dispatch tests and `test-backend-ops` like the measured build; the `attn_output` case fails its limit in both. Speed, whole-model logits and text were not measured again on it. All three builds also had the three test patches named in [`packaging/hip/`](../../packaging/hip/README.md).

## Reading prompts

One slot, drafter loaded, batches of 512 (`-b 512 -ub 512`), nothing from the cache. The prompt is the start of a coding agent's context. Its text is not published. Every server start first read 516 tokens, which also converted the weights; that read is not counted. [`reads.jsonl`](reads.jsonl), [`read-batches.csv`](read-batches.csv).

### Wide kernel

Same library for all settings, alternating order. Speeds are medians, batch times means over all full batches.

| Prompt, tokens | Reads each | Stock, tok/s | `packed`, tok/s | Wide, tok/s | Wide against stock | Full batch, stock and wide, ms |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2,052 | 6 | 460.6 | 465.1 | **590.7** | +28.2% | 1,048, 813 |
| 20,484 | 2 | 449.9 | 453.9 | **564.0** | +25.4% | 1,131, 901 |
| 60,932 | **1** | 398.5 | 395.8 | **471.3** | +18.3% | 1,281, 1,082 |

- Six reads are three server starts with two reads each. **The 60K figure is one read per setting.**
- One rounding for gate and up: 584.5 tok/s in four reads at 2K, against 590.7 without. Dropped and not published.
- Only batches of up to 512 were tested. The kernel does not take more than 512 rows.

### Fusion

Pairs of server starts, stock then fused.

| Prompt, tokens | Pairs | Reads per start | Stock, tok/s | Fused, tok/s | Saved per 512 tokens |
| ---: | ---: | ---: | ---: | ---: | --- |
| 2,052 | 3 | 3 | 465.3 | 477.7 | 28.5 ms of 1,100 (2.6%); pairs 31.8, 29.1, 24.7 |
| 20,484 | **1** | 1 | 452.5 | 466.2 | 33.3 ms of 1,131 (2.9%) |

### Why the gain falls with length

A trace of `packed`, so with stock's kernels above 16 rows. Medians in ms for one full batch, [`trace-batches.csv`](trace-batches.csv).

| Position in the prompt | Batches | Total | `Q4_K` products | Attention, 13 global layers | Attention, 39 sliding layers | Everything else |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 (2K prompt) | 1 | 1,052 | 910 (87%) | 11 | 33 | 98 |
| about 20K | 4 | 1,186 | 907 (76%) | 126 | 49 | 105 |
| about 45K | 4 | 1,394 | 908 (65%) | 331 | 49 | 106 |
| from 59K | 2 | 1,512 | 908 (60%) | 451 | 49 | 104 |

The products cost the same at every depth. What grows is the attention of the global layers, which neither prototype touches.

## Products alone

Random weights, medians of five alternating repeats in us, rounding of the activations included. [`products.csv`](products.csv). `sensor_MHz` in that file lags behind the real clock.

| Product | 17 rows, stock and wide | 32 rows, stock and wide | 512 rows, stock and wide | 512 rows, earlier build |
| --- | --- | --- | --- | --- |
| FFN gate or up | 497, 317 | 503, 327 | 5,024, 3,636 | 5,022, 3,852 |
| FFN down | 618, 335 | 663, 342 | 4,930, 3,887 | 4,960, **4,144** |
| Q or output gate | 133, 74 | 137, 77 | not timed | |

- **Not timed: 33 to 511 rows.** Do not infer the gain there.
- The earlier build missed the limit of 4.1 ms with FFN down. The new one arranges the activations differently in shared memory. The bits are the same.
- A check before the work, 939 of at most 950 cycles for the arithmetic, passed narrowly. The clock sensor lags, so the true figure was probably just above the limit. It was not repeated for later builds.
- Fusion: gate, up and SwiGLU together take 9.93 ms instead of 10.45 at 512 rows, and 0.97 instead of 1.02 at 17 rows. Over 51 layers that is 27.0 ms per batch of 512 and 2.5 ms per batch of 17. [`fusion-products.csv`](fusion-products.csv).
- Registers, [`registers.csv`](registers.csv): the wide kernel uses 191 and spills none. **The fused kernel at 128 columns uses 255 of 256,** also without spills. Any addition to it will spill.

## Correctness

### Single products

The wide kernel against an FP64 sum of every 7th weight row, seven cases of weights (six real tensors, one with extreme codes) with two kinds of input each, 17 to 512 rows, two tile shapes. The limits come from stock, measured and frozen first: 1.1 times its RMS error, 1.5 times its largest error. [`check-fp64.csv`](check-fp64.csv).

- **13 of 14 cases pass** at all seven row counts with both tiles.
- **`attn_output` with inputs of -1 and +1 failed,** at all seven row counts with both tiles: largest error 0.02756, limit 0.02722. Its RMS error is within the limit, and with random inputs it passes. The limit was not changed. The wide kernel does not take this shape (6,656 x 4,096: 6,656 rows of 4,096 weights); stock does it.
- **At 3 to 16 rows our earlier kernel has the same error and still takes this matrix.** Its own test allowed 2 times stock's largest error.
- **Every value of the 196 rows has the bits of the kernel for 3 to 16 rows,** the failed case included. So do 2,784 products of small shapes at 29 row counts, with guard values behind the result.
- **In all 196 rows the guard values behind the result are intact and every value is finite.** The 14 failed rows are over the limit of the largest error and nothing else.
- **The check ran twice.** In the first run the driver printed FAIL without a reason, so guard values and finite values were not shown for the failed rows. The published driver names every reason. The second run, with the build of the published files, gave the same errors. First run: [`check-fp64-first-run.csv`](check-fp64-first-run.csv).

### Whole model

Five new texts, 10,080 positions, reference Vulkan in FP32. [Rule and texts were frozen before the first run](../../reference/wide-prereg/README.md), stock ran first. **Passed at all five row counts.** 24 rows was added later, without limits set beforehand and with 10,200 positions. [`logits.npz`](logits.npz).

| Rows | Changed greedy tokens, stock and wide (limit 90) | Mean KL x 10⁻⁴, stock and wide (limit 5.08) | Change | 95% interval of the difference, x 10⁻⁴ | 99th percentile of KL x 10⁻³, stock and wide (limit 6.41) |
| ---: | --- | --- | ---: | --- | --- |
| 24 | 74, 64 | 3.93, 4.06 | +3.3% | -0.17 to +0.42 | 4.88, 4.90 |
| 32 | 72, 63 | 3.84, 4.00 | +4.2% | -0.11 to +0.42 | 4.34, 4.80 |
| 64 | 63, 65 | 3.73, 4.36 | **+17.0%** | +0.34 to +0.94 | 3.82, 4.76 |
| 256 | 66, 73 | 4.07, 4.10 | +1.0% | -0.27 to +0.34 | 4.99, 4.81 |
| 504 | 66, 72 | 3.94, 4.28 | **+8.8%** | +0.08 to +0.63 | 5.13, 5.34 |
| 512 | 67, 65 | 3.81, 4.28 | **+12.5%** | +0.20 to +0.77 | 4.83, 5.35 |

**What the higher mean KL means.** The model's probabilities are on average slightly further from the FP32 reference than stock's. At 64, 504 and 512 rows the interval excludes zero. The intervals resample positions as if they were independent; there are only five texts, and `tables.py` shows that they differ. The number of changed tokens shows no clear difference. Answers can differ from stock's. **Whether tasks are solved less well was not measured.** The likely cause is the rounding that the wide kernel shares with the one for 3 to 16 rows: it applies the scale after the sum over a block. We have not tested that.

**Greedy text,** wide against `packed`, 512 rows, up to 200 tokens: the first token is the same for all five texts. Three answers are the same to the end; two part after 8 and 138 tokens. [`greedy.csv`](greedy.csv).

**Steps of 16 rows are unchanged:** 0.9998 times the time without the wide switch, median of four pairs at 15 drafts, same answer. [`decode.jsonl`](decode.jsonl).

**Dispatch:** graph and replay, too little memory for the scratch buffer (the products then run on stock), and `test-backend-ops` on uniform cases in four settings (82 of 82 each) passed.

### Fusion

**50 of 50 comparisons have the same bits** with the switch and without: gate, up and SwiGLU on real weights at 17 to 512 rows, the drafter's weights, short rows, 3 to 16 rows (never fused), and the logits of the whole model at 17, 64 and 512 rows. One answer of 400 tokens was the same, at 84.85 and 84.84 ms per step. [`fusion-bits.csv`](fusion-bits.csv), [`fusion-answer.jsonl`](fusion-answer.jsonl).

## Several slots: estimates

A server with several busy slots makes steps of 17 to 32 rows. Setting: 62,510 tokens of context per slot, one [drafter pass for all slots](../../patches/server/README.md), sampling at temperature 1, three passes, wide switch on in every row. Up to 16 rows that is the kernel for 3 to 16 rows. [`agents.jsonl`](agents.jsonl).

| Slots x drafts | Rows | Full step while thinking, ms (steps timed) | Tokens per step and slot, thinking and code | Thinking, tok/s, all slots (**estimate**) | Code, tok/s, all slots (**projected**) | Full steps timed in code |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| 4 x 3 | 16 | 127.2 (273) | 2.44, 3.29 | 77 | 104 | 7 |
| 4 x 7 | 32 | 151.8 (228) | 2.85, 5.29 | 75 | 139 | **1** |
| 3 x 3 | 12 | 107.1 (275) | 2.51, 3.44 | 70 | 96 | 73 |
| 3 x 4 | 15 | 114.4 (251) | 2.57, 3.83 | 68 | 101 | 59 |
| 3 x 9 | 30 | 155.4 (222) | 2.81, 5.38 | 54 | 104 | 32 |

- **Only the step times are measured.** tok/s = slots x tokens per step of whole answers / time of a full step while thinking. In code one slot often stopped after a few tokens, so almost no full steps could be timed with four slots.
- For four slots it suggests 7 drafts instead of 3 when they write code, and no difference while thinking. For three slots 9 drafts do not pay.
- No comparison with the wide kernel off in this setting. These are fixed prompts, not agents at work.

## Memory

The wide kernel uses the converted weights of the kernel for 3 to 16 rows and needs no second copy. Those [cost 15.3 GB](../2026-12-25-hip-uniform-q4k/README.md) with target and drafter. New is one scratch buffer per context for the rounded activations, 19 MB with this model (calculated). The fusion needs no extra memory.

## Not covered

- Speed, whole-model logits and text on the build of the published wide series. Its kernel instructions are those of the measured build.
- A second day, another machine, other prompts, other batch sizes, more than one read at 60K.
- Product times at 33 to 511 rows. Whole-model accuracy at other row counts than the six above.
- Quality of answers on tasks. Real agents.
- Power and temperature were not compared.
- The two series together, `Q4_K` weights that are not uniform (the wide kernel leaves them on stock), other chips.
- A soak test. The open [queue hang](../../packaging/hip/README.md) on this chip is not ruled out; no run here hung.
