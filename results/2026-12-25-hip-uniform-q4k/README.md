# Uniform Q4_K kernel for HIP, quick samples, 2026-12-25

**These are quick samples from one day on one machine. On the first candidate (rc1): one short prompt in two runs, three code prompts and one prompt of 2K tokens in one run each. On the second (rc2): the same once per power profile, and a prompt of 30K tokens with two of the HIP settings only. One limit that was fixed before the work failed.** The samples show what the [kernel](../../patches/hip/README.md#the-uniform-kernel-0002-to-0005) does on this machine. They are not a full test, and the kernel is not released.

Does a kernel with converted weights make 3 to 16 rows faster than the [small patch](../2026-12-25-hip-small-patch/README.md), and are its answers still right?

- **Faster, in these samples.** A 16-row step takes 85.5 ms with the kernel and the small patch together, against 96.8 with the small patch alone, 115.6 stock HIP and 107.1 for our [Vulkan prototype](../2026-12-25-vulkan-prototype/README.md). Alone, a feed-forward product at 16 rows takes 311 to 316 us instead of 435 to 492.
- **One fixed limit fails.** Whole-model logits at 3 rows change 6 greedy tokens of the code text; the limit is 5 and stock changes 1. We could not explain it. Every other fixed limit passes at 1, 2, 3, 8, 9, 12 and 16 rows.
- **A follow-up passes.** It was registered before its five new texts were run. On these code texts, 10,200 tokens, the kernel changes 20 greedy tokens at 3 rows and stock 23. It does not replace the failure above, and it cannot rule out a small effect.
- **It costs memory:** 15.3 GB more GPU memory for target and drafter, and about 0.55 s once, in the first request.
- **With the `throughput-performance` power profile long tasks finished 3 to 5% sooner**, in the one block per profile, without a repeat and so without measured noise. Energy rose 6 to 13% on the three code prompts and the 2K prompt, with stock Vulkan 18%, and at 30K 25% with stock HIP and 26% with the kernel.

## Setup

Machine, model files, prompts, seed, prompt date (2026-12-25) and context as in the [stock HIP baseline](../2026-12-25-hip-baseline/README.md#setup): Gorgon Halo, Radeon 8065S, 192 GB, llama.cpp b13489, ROCm 10.2.0. One request at a time, `cache_prompt` false, the server's prompt cache off (`--cache-ram 0`), a new server start for every cell unless stated. Every run was watched by [`bench/watch.py`](../../bench/watch.py). All runs are from one boot.

| Name in the files | Build |
| --- | --- |
| `stock` | The patched HIP build with no switch set |
| `hsmall` | The same build with `GGML_HIP_FEW_WIDE=1`, the small patch |
| `packed` | The same build with `GGML_HIP_GLIMMER_Q4K=1 GGML_HIP_FEW_WIDE=1` |
| `ffn` | `packed`, so with the small patch on, limited to tensors of at most 19,968 rows and at least 132 million weights (`GGML_HIP_GLIMMER_Q4K_MAX_ROWS=19968 GGML_HIP_GLIMMER_Q4K_MIN_MWEIGHTS=132`). That is the feed-forward tensors **and the drafter's input projection** (6,656 x 33,280): 172 tensors, 12.19 GB |
| `wide16` | The Vulkan prototype with `GGML_VK_Q4K_WIDE16=1` |
| `vkstock` | Stock Vulkan, 6 drafts |

Two candidates were built from the [series](../../patches/hip/README.md):

- **rc1:** correctness, time per step, code prompts, memory. `libggml-hip.so` sha256 `f657f6d4...4873`.
- **rc2, the published files:** rc1 with an atomic write in the check kernel and a longer comment. The tests of the series, one step-time run, and all [power-mode](#power-modes) runs. `libggml-hip.so` sha256 `98d24650...5e5c`. The multiply kernels and the converter have the same instructions in both ([`device-code-rc1-rc2.txt`](device-code-rc1-rc2.txt): name, number of instruction words and their hash, rc1 then rc2). The check kernel has 86 words instead of 81.

Between the rc1 runs and the power-mode runs the machine got a new fan curve, which starts earlier and runs faster, and swap. **Step times from before and after that change are not compared here.**

## Correctness

### Tests of the series

All tests that were run on a candidate passed ([`tests.csv`](tests.csv)). The driver's tests on real tensors ran on rc1 only; the others on rc1 and rc2.

| Test | Result |
| --- | --- |
| Buffer test: switch unset; defaults; every size from 3 columns | passes in all three. It covers lookup and dropping on write, clear and copy, two contexts at once, a failed allocation, the budget, and that nothing leaks |
| `test-backend-ops`, uniform `Q4_K` cases, four settings | 82 of 82 in each. Products in the new kernel: 0 unset, 22 with defaults, 58 from 1 row of weights, 72 from 1 row and 1 column |
| Kernel driver, 7 small shapes with random and extreme codes. It calls the kernel directly at 1 to 16 columns | all OK. A tensor with one uneven block is refused |
| Kernel driver, real tensors: FFN gate and up, FFN down, attention (rc1 only) | all OK. The copy decodes to the bits of the file. Called directly at 1 to 16 columns, the kernel gives a column the same bits at every number of columns. Kernel and stock were both compared with an FP64 sum, and the kernel stayed inside the driver's bounds relative to stock |

**The driver's bounds:** against the FP64 sum, at most 1.5 times stock's RMS error and 2 times its largest error, plus a small floor. Example, FFN down at 10 columns: largest error 0.04532 with the kernel and 0.04531 with stock. With defaults, 1 and 2 columns run in stock's kernel, so the equal bits across widths hold from 3 columns on.

### Single products

The [HIP harness](../../reference/hip/README.md) on rc1 with both switches: **0 failures** in 1,717 scored results from 101 cases, against the [limits fixed before](../../reference/hip/tolerances-hip.json). The harness reports `PARTIAL` because one stage of three was requested. Chosen fields: [`correctness-products.json`](correctness-products.json).

**Only 70 of the 1,717 scored results ran in the new kernel:** 42 on three real FFN tensors (gate, down and up) and 28 on two shapes with zero weights (4,096 x 6,656 and 6,656 x 4,096), each at 3 to 16 columns. The other 1,647 ran in stock's kernels, for one of the reasons the kernel refuses a product: mixed blocks, fewer than 2,048 rows, short rows, a view, BF16 weights, or 1, 2 or 17 columns. So this stage shows that nothing else changed, and checks the kernel on real FFN weights and on zeros. It does not check it on random or extreme codes.

- The kernel's counter reads 75. The five more are a comparison call of the harness at 8 columns, one per case, which is not scored.
- 42 scored results differ from stock in their bits. The other order of rounding makes that expected for results from the new kernel.
- **What else covers the kernel:** the driver above (random and extreme codes, four real tensors with attention among them, 1 to 16 columns, against an FP64 sum and against stock); `test-backend-ops` on uniform cases against the CPU backend (22 products in the kernel with defaults, 58 and 72 in the wider settings); and the whole model below, where 313 tensors per graph run in it.

### Whole model

Logits against the FP32 reference on three texts of 680 tokens each, rc1. Changed greedy tokens are code / reasoning / prose. Stock is from the [baseline](../2026-12-25-hip-baseline/correctness.csv). All rows: [`correctness-logits.csv`](correctness-logits.csv).

| Rows | Mean KL, kernel | Mean KL, stock | Changed, kernel | Changed, stock | Verdict |
| ---: | ---: | ---: | --- | --- | --- |
| 1 | 0.00177 | 0.00177 | 3 / 9 / 19 | 3 / 9 / 19 | pass, the bits of stock: the kernel takes nothing here |
| 2 | 0.00148 | 0.00148 | 4 / 7 / 18 | 4 / 7 / 18 | pass, the bits of stock |
| 3 | 0.00167 | 0.00190 | **6** / 4 / 14 | 1 / 4 / 13 | **FAIL: code, 6 changed, limit 5** |
| 8 | 0.00185 | 0.00241 | 3 / 8 / 18 | 2 / 6 / 25 | pass |
| 9 | 0.00158 | 0.00180 | 2 / 5 / 19 | 2 / 8 / 22 | pass |
| 12 | 0.00178 | 0.00208 | 3 / 8 / 22 | 2 / 5 / 19 | pass |
| 16 | 0.00321 | 0.00192 | 3 / 7 / 17 | 2 / 7 / 20 | pass. Worst KL 3.31, limit 4.31; mean limit 0.00428 |

4, 7 and 17 rows, which the limits also cover, were not run.

**The failure at 3 rows:**

- The limit is 1.25 times stock's worst count over ten row counts, which is 4, rounded down: 5.
- Two more runs at 3 rows: with the kernel alone, the same 6 changes. With the small patch alone, the bits of stock.
- The six tokens are at positions 76, 179, 193, 252, 278 and 329, with margins of 0.016, 0.221, 0.107, 0.025, 0.290 and 0.280 in the reference. Three of them (179, 252, 329) also change at 8, 12 and 16 rows with the kernel, and three (193, 252, 329) at 1 row, where the bits are stock's. [`correctness-changed-code.csv`](correctness-changed-code.csv).
- We found no error in the kernel: the 70 single products that ran in it pass at 3 to 16 columns; called directly, it gives a column the same bits at every number of columns; and its error against FP64 is inside the driver's bounds relative to stock. **But we cannot say why 3 rows gives 6.**
- Stock depends on the row count too. Its records of changed code tokens are identical at 8, 12 and 16 rows and differ at each of 1, 2, 3, 4, 7, 9 and 17. The kernel shows the same grouping. Stock's count at 3 rows, 1, is the lowest of its ten; the kernel's 6 is the highest of its seven. That describes the failure and does not explain it.
- **Nothing was adjusted.** The default still starts at 3 columns. Starting at 4 would hide the failure, not fix it.

**1 and 2 columns stay on stock.** With `GGML_HIP_GLIMMER_Q4K_MIN_COLS=1`, 1 row passes and **2 rows fails**: in the code text a token with a margin of 0.559 changes, and the limit is 0.350.

**A fault in our runs, fixed:** `check.sh` printed `FAIL` for all three logits runs with defaults, because a variable of our wrapper whose name starts with `GPU_` was recorded as a setting of the backend. `evaluate.py` was run again on the same result files with the real settings. The verdicts above are from that second evaluation; the variable has another name now.

### Registered follow-up on new code texts

After the failure and the two diagnostic runs at 3 rows on the original text, a second test was registered, before any of its five new texts was run: [`reference/code-prereg/`](../../reference/code-prereg/README.md). Five new code texts in five languages, 2,040 tokens each, 10,200 in all. The question: at 3 rows, is the kernel worse than stock on code? The limit: at most 1.25 times stock's worst value over 3, 8, 9 and 16 rows, for changed greedy tokens, mean KL and the 99th percentile of KL. Rows 4, 8, 9 and 16 are secondary checks. The kernel ran alone (`GGML_HIP_GLIMMER_Q4K=1`) on rc1.

**It passed** ([`code-followup/verdict.json`](code-followup/verdict.json)). One deviation from the registered scripts: the values per position were written on the test machine by a C++ program with the same formulas, [not by the registered Python script](../../reference/code-prereg/README.md#how-it-was-run).

| Build | Rows | Changed greedy tokens | Mean KL | p99 KL | Largest margin of a changed token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock HIP | 3 | 23 | 0.0002310 | 0.003971 | 0.287 |
| Stock HIP | 8 | 19 | 0.0002261 | 0.004232 | 0.287 |
| Stock HIP | 9 | 23 | 0.0002234 | 0.003883 | 0.162 |
| Stock HIP | 16 | 20 | 0.0002197 | 0.004113 | 0.217 |
| **Limit** | | **28** | **0.0002888** | **0.005290** | |
| **Kernel, primary** | **3** | **20** | **0.0002171** | **0.003868** | 0.217 |
| Kernel | 4 | 16 | 0.0002251 | 0.003883 | 0.287 |
| Kernel | 8 | 18 | 0.0002144 | 0.003859 | 0.143 |
| Kernel | 9 | 21 | 0.0002788 | 0.004563 | 0.945 |
| Kernel | 16 | 17 | 0.0002106 | 0.003959 | 0.143 |

- At 3 rows, kernel against stock position by position: 3 changes fewer (11 only with the kernel, 14 only with stock, 9 with both), exact McNemar p = 0.69. The 95% interval of the difference is -13 to +7 over positions.
- **Its limits:** the original failure stays on record. Rows 5, 6 and 7 are not covered. Five texts cannot tell a ratio of 1.25 from chance. The registration estimates two things for it: the chance of failing the primary limit, 19.3 to 24.5%, and the chance that the interval of the paired difference excludes zero, 23.0 to 33.8%. At a ratio of 1.5 they are 63.5 to 77.8% and 62.2 to 81.5%. Stock changed fewer tokens than the registration assumed (0.19 to 0.23% of positions, not 0.32 to 0.50%), so the intervals are wide.
- **9 rows is the weakest:** mean KL is 1.21 times stock's worst, inside the limit of 1.25, and one changed token had a margin of 0.945 (stock at most 0.287). Seen in one text of the five.
- The per-position tables (6.3 MB) are not in this repository. `code-followup/runs/` has the output of the check program for each of the 20 runs.

## Time per step

rc1, the JSON prompt, median of two runs in alternating order, ms. All answers finished. The two runs of a cell are at most 0.6 ms apart. [`steps.jsonl`](steps.jsonl).

| Drafts | Rows | Stock HIP | Small patch | Kernel and small patch | Vulkan prototype |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 8 | 108.1 | 95.7 | **81.2** | 99.1 |
| 11 | 12 | 114.3 | 95.4 | **83.7** | 100.1 |
| 15 | 16 | 115.6 | 96.8 | **85.5** | 107.1 |

- The reply with the kernel is that of stock at 7 and 15 drafts, and another one at 11.
- **Feed-forward tensors and the drafter's input projection only** (`ffn`, with the small patch on, 15 drafts, two runs of 90.02 and 90.11): 90.1 ms. That keeps 25.5 of the 30.1 ms gained over stock. [`steps-ffn-only.jsonl`](steps-ffn-only.jsonl).
- **rc2**, one run at 15 drafts: 85.3 ms, the reply of rc1. [`steps-rc2.jsonl`](steps-rc2.jsonl).

## Code prompts

rc1, 15 drafts, one run each, every answer to its end, tok/s with ms per step in brackets. [`prompts-code.jsonl`](prompts-code.jsonl), [`prompt-2k.jsonl`](prompt-2k.jsonl).

| Prompt | Stock HIP | Small patch | Kernel and small patch | Vulkan prototype |
| --- | ---: | ---: | ---: | ---: |
| code-py | 70.6 (122.0) | 84.3 (102.2) | 88.5 (89.9) | 77.2 (111.7) |
| new-code-sql | 62.0 (118.0) | 74.0 (98.9) | 87.6 (86.7) | 66.5 (106.7) |
| new-code-rust-fix | 51.7 (116.7) | 61.9 (97.5) | 82.2 (86.0) | 65.3 (106.6) |
| All tokens / all time | 65.5 | 78.2 | 87.2 | 72.7 |
| Code prompt of 2,157 tokens | 71.2 (124.1) | 84.7 (104.4) | 101.5 (93.2) | 82.5 (115.7) |

- **Compare ms per step, not tok/s.** With the kernel the replies differ from stock's (other rounding, another greedy text), so tok/s also contains another number of tokens per step. Stock and the small patch give the same replies.
- Reading the 2,157 tokens is as fast as on stock (438 against 434 tok/s): batches wider than 16 stay on stock's kernels.
- Three prompts in one run are too few for an interval.

## Products alone

Microseconds per product from the driver of patch 0005, median of three repeats, `Q4_K` weights with uniform blocks. **A development build of the same day, before rc1**; the kernel was not timed alone again afterwards. [`products-standalone.csv`](products-standalone.csv), series `time2` to `time4`.

The driver cycles over several matrices, to keep the weights out of the caches: 4 for the feed-forward shapes (285 MiB), 36 at 2,048 rows, 281 at 256 rows, **4 at 1,024 rows (15 MiB only)** and **one for the output head**. Whether the weights really came from memory was not measured.

| Rows x weights per row | Columns: 1 | 3 | 8 | 9 | 16 | Stock at 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 19,968 x 6,656 (FFN gate and up) | 300 | 301 | 305 | 306 | 311 | 435 |
| 6,656 x 19,968 (FFN down) | 307 | 307 | 309 | 312 | 316 | 492 |
| 6,656 x 4,096 | 70 | 71 | 73 | 73 | 75 | 107 |
| 4,096 x 6,656 | 70 | 70 | 71 | 72 | 73 | 115 |
| 2,048 x 6,656 | 46 | 46 | 46 | | 49 | 61 |
| 202,048 x 6,656 (output head) | 2,930 | 2,950 | 2,980 | | 3,031 | 3,905 |
| **1,024 x 6,656** | 29 | 29 | 30 | 31 | **32** | **23** |
| **256 x 6,656** | 39 | 39 | 40 | | **42** | **27** |

- **Tensors of 256 and 1,024 rows are slower than stock**, so the default takes only tensors of 2,048 rows and more. The 1,024-row figure comes from the small set of 15 MiB.
- With the multiplication removed and only the weights read, the kernel takes 308 and 296 us for the two feed-forward shapes at 16 columns. That is from another series (`time1`, four repeats), in which the whole kernel took 314 and 315 us and stock 431 and 487. So about 314 us is close to what this layout can reach.

## Memory and the first request

rc1, GPU memory from the driver's counters. The first two rows are the first of two runs each; the second run gave the same memory. The others are one run each. [`memory-first-request.jsonl`](memory-first-request.jsonl).

| Loaded | Setting | GTT after loading | GTT at the peak | Free at the peak, GTT and VRAM together |
| --- | --- | ---: | ---: | ---: |
| Target and drafter | stock | 17.0 GiB | 17.1 GiB | 78.6 GiB |
| Target and drafter | kernel | 17.0 GiB | 31.5 GiB | 64.2 GiB |
| Target and drafter | kernel, feed-forward tensors and the drafter's input projection only | 17.0 GiB | 28.6 GiB | 67.2 GiB |
| With the vision file, two slots | stock | 19.0 GiB | 19.1 GiB | 76.7 GiB |
| With the vision file, two slots | kernel | 19.0 GiB | 33.5 GiB | 62.3 GiB |

- **15.3 GB of copies** for 339 tensors of target and drafter; 12.2 GB for the 172 tensors of the filtered setting.
- **The first request after loading takes about 0.55 s longer, once.** Its reading phase takes 1,166 ms instead of 554. It still ends earlier than stock's first request (4.07 s against 4.65 s for 200 tokens). The 0.55 s is an estimate from request timings; the converter was not timed directly.
- Two requests at once ran to their end with the kernel. The vision file was loaded, but no image was sent.

## Power modes

How much do the profiles `balanced` and `throughput-performance` of `tuned` change speed, energy and heat? rc2, after the change of the fan curve.

**One block per profile, and no repeat.** A second `balanced` block was planned as the measure of noise and was not run. So there is no measured noise between blocks. The 3 to 5% below rest on two things: all five builds move the same way, and two heat checks agree with them.

| | `balanced` | `throughput-performance` |
| --- | --- | --- |
| Platform profile, CPU governor, energy preference, read by the script at the start and end of the block | balanced, powersave, balance_performance | performance, performance, performance |
| Block | 16.6 minutes | 15.4 minutes |
| State at its start: first sample, and what ran before by the times of our jobs. The machine was not logged in between | 38 C, fan at 1,750 rpm; straight after another job | 25 C, fan at 935 rpm; about 27 minutes after our last job |
| Power while the GPU is busy, mean (highest sample) | 99 W (113) | 117 W (140) |
| GPU clock, median | 2,868 MHz | 2,993 MHz |
| Memory clock | 1,066 MHz | 1,066 MHz |
| GPU temperature, mean (highest) | 63 C (71) | 66 C (82) |
| Fan, mean (highest) | 1,858 rpm (2,114) | 1,960 rpm (2,275) |

Power is the SoC power the GPU driver reports, sampled once a second; clocks, temperatures and fan likewise. Energy is that power summed over the time of a request. The same order of jobs in both blocks. [`power/summary.csv`](power/summary.csv), [`power/runs.jsonl`](power/runs.jsonl), samples in `power/hw-*.tsv`.

### Time per step

ms per step, `balanced` then `throughput-performance`:

| Test | Stock HIP | Small patch | Kernel and small patch | Vulkan prototype | Stock Vulkan, 6 drafts |
| --- | ---: | ---: | ---: | ---: | ---: |
| JSON, 7 drafts, 2 runs | 108.5, 107.7 | 95.6, 95.0 | 81.3, 80.6 | 98.8, 96.6 | |
| JSON, 15 drafts, 2 runs | 115.5, 114.8 | 96.7, 95.3 | 85.2, 84.2 | 106.5, 104.0 | |
| Three code prompts | 120.9, 117.3 | 101.0, 97.8 | 89.0, 86.0 | 111.1, 106.3 | 96.2, 92.4 |
| Code prompt of 2,157 tokens | 124.2, 119.8 | 104.5, 100.4 | 93.2, 89.4 | 115.7, 109.6 | |
| Prompt of 30,152 tokens, answer cut at 800 tokens | 128.5, 126.1 | | 97.6, 95.1 | | |

- Code and long prompts: steps are 3.0 to 5.3% shorter in `throughput-performance` (1.9 and 2.5% behind the 30K prompt).
- The short JSON prompt: 0.5 to 2.3% shorter. The two runs of a cell differ by up to 1.4%, so this is not clearly more than chance.
- The order of the builds is the same in both profiles.

### Time and energy per finished task

Seconds from sending the request to the end of the answer, reading included, `balanced` then `throughput-performance`:

| Task | Stock HIP | Small patch | Kernel and small patch | Vulkan prototype | Stock Vulkan, 6 drafts |
| --- | ---: | ---: | ---: | ---: | ---: |
| JSON, 15 drafts, one request | 7.79, 7.72 | 6.62, 6.50 | 5.97, 5.88 | 7.47, 7.29 | |
| Three code prompts, sum | 79.1, 76.7 (-3.0%) | 66.5, 64.3 (-3.3%) | 55.8, 53.8 (-3.6%) | 65.4, 62.5 (-4.4%) | 85.3, 81.8 (-4.1%) |
| Code prompt of 2,157 tokens | 34.0, 32.7 (-3.7%) | 29.4, 28.2 (-4.2%) | 24.9, 23.9 (-4.0%) | 30.2, 28.7 (-5.0%) | |
| Prompt of 30,152 tokens, 800 tokens of answer | 84.9, 80.7 (-4.9%) | | 82.7, 78.9 (-4.6%) | | |

Energy per task, joules, and tokens of answer per joule over the whole request:

| Task | Stock HIP | Small patch | Kernel and small patch | Vulkan prototype | Stock Vulkan, 6 drafts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three code prompts, J | 7,902, 8,463 (+7%) | 6,684, 7,475 (+12%) | 5,599, 6,151 (+10%) | 6,531, 6,897 (+6%) | 8,579, 10,135 (+18%) |
| Three code prompts, tokens per joule | 0.628, 0.587 | 0.743, 0.664 | 0.792, 0.721 | 0.674, 0.639 | 0.534, 0.452 |
| Code prompt of 2,157 tokens, J | 3,430, 3,713 (+8%) | 2,969, 3,366 (+13%) | 2,523, 2,805 (+11%) | 3,037, 3,268 (+8%) | |
| Prompt of 30,152 tokens, J | 8,506, 10,663 (+25%) | | 8,294, 10,452 (+26%) | | |

- **Long tasks finished 3 to 5% sooner in `throughput-performance`.** Energy rose 6 to 13% on the three code prompts and on the 2K prompt, except for stock Vulkan on the code prompts (18%). At 30K, stock HIP used 25% more and the kernel 26% more.
- While generating, the kernel with the small patch gives 0.82 tokens per joule on the code prompts in `balanced` and 0.75 in `throughput-performance`; stock HIP 0.65 and 0.60.
- With the kernel the code prompts give other replies than with stock, so tokens per joule also contain another number of tokens. Stock and the small patch give the same replies.

### Reading

Prompt tokens per second, `balanced` then `throughput-performance`:

| Prompt | Stock HIP | Small patch | Kernel and small patch | Vulkan prototype |
| --- | ---: | ---: | ---: | ---: |
| 2,157 tokens | 436, 459 | 436, 461 | 441, 459 | 388, 403 |
| 30,152 tokens | 418, 442 | | 419, 440 | |

- Reading is 4 to 6% faster in `throughput-performance`. The kernel does not change it: batches wider than 16 stay on stock.
- Reading draws more power than generating: with the HIP builds 100 to 107 W in `balanced` and 128 to 136 W in `throughput-performance`, at most 140. Reading 1,000 prompt tokens of the 30K prompt costs 240 J and 307 J.

### Where the 82 C came from

- **From reading the 30K prompt in `throughput-performance`:** about 68 seconds at 130 to 140 W. The GPU reached 81 C with stock HIP and 82 C with the kernel. Reading the 2K prompt reached 75 to 77 C.
- Generating stayed at or below 73 C in that profile, and at or below 67 C in `balanced`.
- `balanced` never went above 71 C, also while reading the 30K prompt.
- One single sample of 82 C also appears in the heat check in `throughput-performance`, below. The samples before and after it read 70 and 72 C, and the mean of that check was 68 C.

### Heat checks

The kernel with the small patch, the JSON request at 15 drafts again and again for 4.5 minutes in one server start. `block` is `heat-balanced` and `heat-performance` in [`power/runs.jsonl`](power/runs.jsonl).

| | `balanced` | `throughput-performance` |
| --- | ---: | ---: |
| Requests | 45 | 47 |
| ms per step, requests 1 and 2 | 85.2, 85.8 | 83.8, 83.6 |
| ms per step, request 3 to the last, median (range) | 87.86 (87.8 to 88.6) | 83.76 (83.6 to 83.9) |
| Power, mean | 100 W | 116 W |
| GPU clock, median | 2,858 MHz | 2,995 MHz |
| GPU temperature, mean (highest sample) | 64 C (67) | 68 C (82) |
| Fan, mean | 1,881 rpm | 2,029 rpm |

- **`balanced` slowed by about 3% after the first two requests.** `throughput-performance` shows no such step.
- **Neither profile showed a continuing slowdown** from the third request to the end of the 4.5 minutes.
- Whether heat causes the step in `balanced` is not resolved. The step may also be why the short JSON prompt shows less difference between the profiles than the long tasks do; we did not test that.
- From the third request on, the median in `throughput-performance` is 4.7% lower (83.76 against 87.86 ms).

## Replies change within one server start

In both heat checks the first request gave one reply, the second another, and the third to the last a third one. The requests are identical, with a fixed seed and temperature 0. A control with five requests in a row (`block` `control` in [`power/runs.jsonl`](power/runs.jsonl), `throughput-performance`):

| Build | `cache_prompt` | Replies of requests 1 to 5 |
| --- | --- | --- |
| Stock HIP | false | A, A, B, B, B |
| Kernel and small patch | false | A, B, C, C, C |
| Stock HIP | true | A, A, D, E, E |
| Kernel and small patch | true | A, E, F, F, F |

- **Stock HIP changes its reply too**, and the changes occurred with either cache setting. So this is not a fault of the kernel alone, and not of the request's prompt cache.
- The first request of a server start gives the same reply in every run of that build.
- **We did not look for the cause.** Until it is known, compare replies and tok/s only between requests at the same place in a server start.
- It affects the power-mode tables: there the three code prompts ran in one server start, in the rc1 table above each had its own. The first prompt gives the same reply in both. The second and third give other replies than in the rc1 run, with stock (982 and 667 tokens against 967 and 695) as with the kernel (960 and 640 against 859 and 736). ms per step agrees between the two. **So tok/s of the code prompts must not be compared between the rc1 table and the power-mode files.**

## Not covered

- Why 3 rows fails. In the original suite of three texts: whole-model logits at 4 to 7, 10, 11, 13 to 15 and 17 rows. The follow-up ran 4 rows on its own texts.
- Single products in the kernel on random or extreme codes: the harness reaches it with real FFN tensors and zero weights only. The driver and `test-backend-ops` cover such codes.
- A second block per power profile; any measure of noise between blocks; the blocks did not start from the same temperature.
- Repeats per prompt, other prompts, a second day. Prose and reasoning in the follow-up.
- The server stage of the harness on HIP, an image request, more than two slots, cancelled requests.
- Single products and whole-model logits on rc2. They ran on rc1; the tests of the series and one step-time run ran on rc2.
- A direct timing of the converter. Converting at load time.
- The kernel timed alone on rc1 or rc2.
- A soak test. The [open queue hang](../../docs/references.md#r44) is not ruled out. No run here hung.
- Other chips. The kernel is written for `gfx1151`.

## Files

| File | Content |
| --- | --- |
| `tests.csv` | Tests of the series on rc1 and rc2 |
| `correctness-products.json` | Single products: verdict, the scored results that ran in the kernel by case, counters of the kernel, all its products by shape (scored or not) |
| `correctness-logits.csv` | Whole model: every run, row count and text, with its limits |
| `correctness-changed-code.csv` | Whole model: every changed greedy token of the code text in the kernel's runs |
| `code-followup/` | Verdict of the registered follow-up and the output of the check program for its 20 runs |
| `steps.jsonl`, `steps-ffn-only.jsonl`, `steps-rc2.jsonl` | Time per step |
| `prompts-code.jsonl`, `prompt-2k.jsonl` | Code prompts on rc1 |
| `products-standalone.csv` | Every timing of the kernel alone |
| `memory-first-request.jsonl` | GPU memory and the first three requests after loading |
| `device-code-rc1-rc2.txt` | Device code of rc1 and rc2 compared |
| `power/runs.jsonl` | Every request of the power-mode blocks, the heat checks and the control |
| `power/summary.csv` | Per block, test and build: time, energy, reading, temperatures |
| `power/hw-*.tsv` | One sample a second: power, clocks, temperatures, fan, GPU load, memory, profile |
| `power/summary.py` | Makes `summary.csv` from `runs.jsonl` and the samples: it splits the runs by block and sums the energy over the whole request, over reading and over generating |
| `power/pm_hw.py`, `power/pm_sum.py` | The sampler, and the summary script used on the machine. That one expects a folder per block and reports energy while generating only |

The first six characters of a reply hash stand for a reply. In the control table A is `88170b`, B `53eaf7`, C `547129`, D `815ad6`, E `c1bd59`, F `f79f27`.
