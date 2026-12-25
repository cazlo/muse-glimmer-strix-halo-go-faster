# Stock HIP baseline, 2026-12-25

How fast is stock llama.cpp b13489 on HIP, against stock Vulkan and our [Vulkan prototype](../2026-12-25-vulkan-prototype/README.md), and are its answers right?

- **Stock HIP has no jump above 8 rows.** A 16-row step takes 115.6 ms, against 268.5 on stock Vulkan and 106.0 with the prototype. Below 9 rows HIP is the slowest of the three.
- **On code it is slightly slower than the prototype.** Nine prompts, all tokens divided by all time: 57.9 tok/s at 15 drafts, prototype 60.7, stock Vulkan 51.3 at 6 drafts. The gain over stock Vulkan is 9% in the median, but the interval includes zero (-3 to +22%). Against the prototype at 15 drafts it is 6% slower (3 to 12%).
- **It reads prompts 12 to 13% faster** than both Vulkan builds.
- **Its answers are right.** Against the FP32 reference it is as accurate as stock Vulkan at every row count tested. The wrong batched output that others report for this chip did not occur in our checks.
- **A new kernel is worth a try, and the feed-forward products come first.** They take 69 of the 119 ms of a profiled step and read the weights at 154 to 176 GB/s, where one row reaches 234 to 238 on this machine with Vulkan. A kernel at 330 us per product, with repacked weights, would bring code to about 68 tok/s (projected). That is 12% more than the prototype, but part of it is luck with the replies: at equal tokens per step a kernel near the memory limit would be **8 to 13%** faster than the prototype (projected).

## Setup

Machine, model files, prompts, seed, prompt date and context are those of the [prototype's results](../2026-12-25-vulkan-prototype/README.md#setup): Gorgon Halo, Radeon 8065S, 192 GB, Linux 7.3.10, Mesa 26.3.2. All three builds ran in the same session, in alternating order, one request at a time.

| Name in the files | Build |
| --- | --- |
| `hip` | b13489, HIP, ROCm 10.2.0, built with [our script](../../packaging/hip/README.md). Nothing outside `tests/` is patched. Default settings: launches not blocking, HIP graphs on |
| `stock` | b13489, Vulkan, unpatched |
| `wide16` | b13489, Vulkan, with the [patch series](../../patches/vulkan/README.md) and `GGML_VK_Q4K_WIDE16=1` |

Differences between HIP and Vulkan besides the kernels: the HIP runtime came from the build folder. Flash attention is on in both, chosen by llama.cpp; the key/value cache is FP16 in both.

## Launch blocking and HIP graphs

[strix-llama.cpp](https://github.com/halo-box/strix-llama.cpp/tree/0d74e79f9a7c06806e15ae029ca9e3b841b21031) reports badly wrong output from batched HIP inference on `gfx1151` unless `HIP_LAUNCH_BLOCKING=1` is set. Checked before any timing:

| Check | Settings compared | Result |
| --- | --- | --- |
| Target model, one sequence, 2,032 tokens in batches of 16 | blocking unset and 1, each with graphs on and off, and the default twice | all logits bit-identical |
| Server with the drafter, one JSON answer at 15 drafts | the same four | same reply, same number of accepted drafts |
| `llama-perplexity`, 8 sequences of 256 tokens in batches of 2,048, computed 512 at a time, 74 chunks | default; blocking; graphs off | 8.4267 in all three, and equal per chunk. Stock Vulkan: 8.4292 |

The debug log confirmed the graph state: 8 captures and 119 replays with graphs on, none with graphs off. **Not covered:** row counts other than 16 in the first check, blocking together with graphs off in the third, several server slots, cancelled requests, images, and any run longer than a few minutes.

## Time per step

The JSON prompt, median of two runs per cell, ms. All answers finished. Raw data: [`steps.jsonl`](steps.jsonl).

| Drafts | Rows | Stock Vulkan | Prototype | Stock HIP | HIP, tokens per step | HIP, tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 67.0 | 67.0 | 69.6 | 1.00 | 14.3 |
| 1 | 2 |  |  | 83.8 | 1.94 | 23.1 |
| 2 | 3 |  |  | 106.4 | 2.80 | 26.3 |
| 3 | 4 |  |  | 106.5 | 3.62 | 34.0 |
| 4 | 5 |  |  | 107.4 | 4.32 | 40.1 |
| 5 | 6 |  |  | 107.4 | 4.85 | 45.1 |
| 6 | 7 | 92.2 | 92.8 | 107.9 | 5.63 | 52.1 |
| 7 | 8 | 99.4 | 99.3 | 108.0 | 6.27 | 57.9 |
| 8 | 9 |  |  | 113.0 | 6.74 | 59.6 |
| 9 | 10 |  |  | 113.3 | 7.21 | 63.5 |
| 10 | 11 |  |  | 113.6 | 7.65 | 67.2 |
| 11 | 12 | 266.5 | 100.7 | 114.3 | 8.16 | 71.2 |
| 12 | 13 |  |  | 114.9 | 8.38 | 72.8 |
| 13 | 14 |  |  | 115.1 | 8.38 | 72.7 |
| 14 | 15 |  |  | 115.1 | 8.58 | 74.4 |
| 15 | 16 | 268.5 | 106.0 | 115.6 | 9.00 | 77.7 |

HIP climbs to 106 ms at 3 rows, where its kernel for 3 to 16 columns takes over, and then stays almost flat. So the longest draft is its best: 15, then 14.

## Speed on code

Nine prompts, one pass, every answer to its end. HIP at its two best lengths, and at 11 for a comparison with the prototype at the same length. Every prompt is in [`speed-by-prompt.md`](speed-by-prompt.md).

| | Stock Vulkan, 6 | Prototype, 11 | Prototype, 15 | HIP, 11 | HIP, 14 | HIP, 15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All tokens / all time, tok/s | 51.3 | 60.0 | 60.7 | 53.4 | 55.3 | 57.9 |
| Median over prompts, tok/s | 50.1 | 56.7 | 55.5 | 49.9 | 52.2 | 51.6 |
| Tokens per step | 4.89 | 6.13 | 6.58 | 6.21 | 6.51 | 6.85 |
| ms per step | 95.2 | 102.2 | 108.3 | 116.2 | 117.7 | 118.2 |

| Paired gain in tok/s | Median | 95% interval over prompts | Prompts slower |
| --- | ---: | ---: | ---: |
| HIP at 15 against stock Vulkan at 6 | +8.7% | -3.0 to +21.6% | 2 of 9 |
| HIP at 14 against stock Vulkan at 6 | +3.3% | -1.2 to +16.3% | 2 of 9 |
| Prototype at 11 against stock Vulkan at 6 | +14.0% | +9.4 to +25.4% | 0 of 9 |
| Prototype at 15 against stock Vulkan at 6 | +16.1% | +8.1 to +32.2% | 1 of 9 |
| HIP at 15 against the prototype at 15 | -6.3% | -11.8 to -2.9% | 8 of 9 |
| HIP at 11 against the prototype at 11 | -13.4% | -19.3 to -9.5% | 8 of 9 |

At 15 drafts HIP's replies happened to accept 4% more tokens per step than the prototype's. That hides part of its slower step.

**The other twelve prompts** (reasoning, prose, JSON): 39.6 tok/s for HIP at 15 drafts and 37.5 at 11, 40.9 for the prototype at 11, 38.8 for stock Vulkan at 6. HIP at 15 against stock Vulkan: +14% in the median, -4 to +28%. Against the prototype at 11: -4%, -10 to +3%. Single prompts range from -14 to +45%, because the replies differ. No difference to stock Vulkan is shown here.

## Long prompts

Two runs in opposite order, medians. Both runs gave the same reply each time.

| Prompt tokens | Answer | Setting | ms per step | Tokens per step | tok/s | Reading, tok/s |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 2,157 | code | stock Vulkan, 7 | 106.2 | 6.21 | 58.5 | 387 |
| 2,157 | code | prototype, 15 | 115.5 | 9.54 | 82.6 | 386 |
| 2,157 | code | stock HIP, 11 | 122.0 | 7.98 | 65.4 | 434 |
| 2,157 | code | stock HIP, 15 | 123.9 | 8.84 | 71.3 | 434 |
| 2,149 | prose | stock Vulkan, 7 | 104.8 | 2.54 | 24.2 | 380 |
| 2,149 | prose | prototype, 15 | 112.3 | 2.55 | 22.7 | 379 |
| 2,149 | prose | stock HIP, 11 | 118.3 | 2.47 | 20.9 | 427 |
| 2,149 | prose | stock HIP, 15 | 120.6 | 2.42 | 20.1 | 427 |
| 30,152 | code | stock Vulkan, 7 | 113.1 | 6.18 | 54.6 | 367 |
| 30,152 | code | prototype, 15 | 127.7 | 8.47 | 66.3 | 367 |
| 30,152 | code | stock HIP, 11 | 128.0 | 7.67 | 59.9 | 416 |
| 30,152 | code | stock HIP, 15 | 130.4 | 8.40 | 64.3 | 415 |
| 30,144 | prose | stock Vulkan, 7 | 111.2 | 2.34 | 21.0 | 366 |
| 30,144 | prose | prototype, 15 | 124.9 | 2.22 | 17.7 | 367 |
| 30,144 | prose | stock HIP, 11 | 125.0 | 2.34 | 18.7 | 415 |
| 30,144 | prose | stock HIP, 15 | 126.6 | 2.45 | 19.3 | 415 |

The gap between HIP and the prototype at 16 rows shrinks from 7% at 2K to 1 to 2% at 30K. No context beyond 30K was run.

## Single products

Median microseconds from `test-backend-ops`, `Q4_K` weights with uniform blocks as in this model, cycling over 256 MiB so that the weights come from memory. Four repeats for HIP and the prototype, three for stock Vulkan. All shapes, the BF16 products included, are in [`products.csv`](products.csv).

| Output x input | Build | 1 | 2 | 3 | 4 | 8 | 9 | 12 | 16 | 17 | 32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 19,968 x 6,656, FFN gate and up | stock HIP | 343 | 330 | 411 | 410 | 415 | 434 | 434 | 437 | 501 | 504 |
|  | stock Vulkan | 314 | 317 | 320 | 320 | 354 | 934 | 921 | 917 | 916 | 928 |
|  | Vulkan prototype | 314 | 315 | 318 | 320 | 353 | 366 | 375 | 386 | 396 | 927 |
| 6,656 x 19,968, FFN down | stock HIP | 335 | 339 | 463 | 463 | 469 | 492 | 493 | 498 | 638 | 661 |
|  | stock Vulkan | 319 | 321 | 329 | 339 | 348 | 1,221 | 1,204 | 1,213 | 1,215 | 1,233 |
|  | Vulkan prototype | 319 | 321 | 329 | 339 | 348 | 360 | 366 | 383 | 389 | 1,234 |
| 4,096 x 6,656, Q and output gate | stock HIP | 79 | 85 | 107 | 108 | 109 | 118 | 120 | 120 | 139 | 141 |
|  | stock Vulkan | 66 | 67 | 70 | 74 | 82 | 185 | 181 | 185 | 182 | 190 |
|  | Vulkan prototype | 66 | 67 | 70 | 74 | 82 | 76 | 80 | 89 | 91 | 190 |
| 6,656 x 4,096, O | stock HIP | 70 | 71 | 106 | 106 | 106 | 107 | 107 | 107 | 138 | 138 |
|  | stock Vulkan | 65 | 65 | 68 | 70 | 77 | 234 | 236 | 238 | 233 | 235 |
|  | Vulkan prototype | 65 | 65 | 68 | 70 | 77 | 72 | 74 | 78 | 79 | 235 |
| 256 x 6,656, K and V | stock HIP | 12 | 13 | 17 | 18 | 18 | 25 | 26 | 26 | 63 | 64 |
|  | stock Vulkan | 7 | 7 | 8 | 9 | 15 | 29 | 30 | 31 | 31 | 34 |
|  | Vulkan prototype | 7 | 7 | 8 | 9 | 14 | 18 | 19 | 16 | 20 | 34 |
| 202,048 x 6,656, output head | stock HIP | 3,147 | 3,144 | 3,708 | 3,820 | 3,733 | 3,882 | 3,888 | 3,901 | 4,731 | 4,748 |
|  | stock Vulkan | 3,127 | 3,152 | 3,182 | 3,196 | 3,326 | 7,673 | 7,746 | 7,826 | 7,851 | 8,158 |
|  | Vulkan prototype | 3,128 | 3,181 | 3,182 | 3,198 | 3,325 | 3,609 | 3,726 | 3,618 | 3,644 | 8,155 |
| 6,656 x 33,280, drafter input projection | stock HIP | 554 | 564 | 716 | 717 | 718 | 784 | 790 | 1,079 | 1,095 | 1,146 |
|  | stock Vulkan | 536 | 540 | 549 | 570 | 571 | 2,008 | 2,156 | 2,065 | 2,054 | 2,038 |
|  | Vulkan prototype | 536 | 540 | 549 | 569 | 570 | 767 | 779 | 766 | 953 | 2,036 |

- At 16 rows HIP is 13% slower than the prototype on FFN gate and up, 30% on FFN down, 36% on Q and the output gate, and 38% on O.
- From 3 to 8 rows HIP is 17 to 40% slower than Vulkan on the FFN matrices.
- The kernel for 3 to 16 columns, `mul_mat_q_few_wmma`, uses 109 VGPRs at 9 to 16 columns and 114 at 3 to 8, no scratch and no spills, with 12 waves per SIMD ([`registers.csv`](registers.csv)). So spills do not explain its speed.
- Repeats of HIP lie within 2.5% on the FFN matrices. The drafter's input projection scatters most: at 16 rows one of four runs took 818 us, the others 1,073 to 1,114.

## Where the time goes

One 16-row step from a kernel trace, median of 28 steps, 119 ms from output head to output head ([`step-split.md`](step-split.md)).

**Three figures for a step.** The tables of this project count steps as output tokens minus accepted drafts, which includes the first token, although reading the prompt produces it. In the traced run that gives 30 steps of 117 ms, while 29 verifications really ran, 121 ms each on average; the median of the 28 intervals between them is 119. Counted per verification, the 115.6 ms of the JSON prompt become 117.5, and the 118.2 ms of the code prompts above become 119.0. All builds are counted the same way, so comparisons hold. The traced run used another prompt, and the cost of tracing was not measured separately.

| Part | ms | Share |
| --- | ---: | ---: |
| FFN gate and up, 104 products | 44.2 | 37% |
| FFN down, 52 products | 25.2 | 21% |
| Q, output gate, O, K, V | 17.9 | 15% |
| Target's output head | 3.9 | 3% |
| Flash attention | 1.9 | 2% |
| Rounding activations, norms, SwiGLU, cache writes | 4.9 | 4% |
| Drafter | 15.9 | 13% |
| Gaps between the 1,875 kernels, about 2 us each | 3.7 | 3% |
| Waiting for the CPU | 1.9 | 2% |

- **Attention is not the problem**, and neither are the server or the drafter's small steps.
- In the model an FFN gate or up product takes 425 us and FFN down 485, about as long as alone. One weight matrix has 74.8 MB, so that is 176 and 154 GB/s. With one row the same products reach 218 and 223 GB/s on HIP, and 238 and 234 on Vulkan.
- **BLAS is used.** The drafter calls rocBLAS once per draft, for a small batched product in its selector (11 us). BF16 products with more than 16 columns, or whose rows are not a multiple of 32, also go there. A build without BLAS needs a replacement for these.

## Is a new kernel worth writing?

**Yes, as one step with a gate, starting with the feed-forward products.** Projections from the split above. They change only the target's 156 FFN products. The last column uses the prototype's 6.58 tokens per step instead of HIP's 6.85, because that difference comes from the replies, not from the kernels:

| FFN product takes | Based on | Saved per step, ms | ms per step on code | tok/s on code | The same at equal tokens per step |
| --- | --- | ---: | ---: | ---: | ---: |
| 425 and 485 us | measured, stock HIP | | 118.2 | 57.9 | 55.6 (projected) |
| 386 and 383 us (projected) | our Vulkan shader, measured alone | 9.4 | 108.9 | 62.8 | 60.4 |
| 330 us (projected) | repacked weights read at 219 GB/s | 17.9 | 100.3 | 68.2 | 65.6 |
| 300 us (projected) | repacked weights read at 240 GB/s | 22.6 | 95.6 | 71.5 | 68.8 |
| *Prototype, for comparison* | measured | | 108.3 | 60.7 | 60.7 |

**330 and 300 us are lower bounds, not forecasts.** They come from the [kernel note](../../docs/design/hip-16-row-ffn-kernel.md#5-format-differences-and-arithmetic-projected) and assume that the weights are repacked into blocks of 136 bytes and that nothing but memory costs time. With the 144-byte blocks of the file the weights alone take 341 us at 219 GB/s and 312 at 240. The 240 GB/s were reported for another chip, the Radeon 8060S with slightly slower memory [[35]](../../docs/references.md#r35). We ran no memory benchmark here; the products with one row reach 234 to 238 GB/s on Vulkan.

- Matching our Vulkan shader is not enough: at equal tokens per step that gives the prototype's speed, which we already have.
- A kernel near the memory limit would beat the prototype by 8 to 13% at equal tokens per step, and by 12 to 18% with the replies HIP gave here (projected).
- **FFN down loses most per product, gate and up lose most in total.** One kernel serves both. The drafter's products and the attention matrices use the same stock kernel and could follow.
- Before the full design with repacked weights, a small patch of `mul_mat_q_few_wmma` is worth a short test, for example wider weight loads. It could go upstream. If it stalls near 380 us per product, the next step is the repacked layout, not more patches.

## Correctness of stock HIP

Harness: [`reference/`](../../reference/README.md) with [changes for HIP](../../reference/hip/README.md). Raw figures: [`correctness.csv`](correctness.csv).

**Single products**, 101 cases at 1 to 17 rows, no NaN, no write outside the result:

| Kernel | Columns | Largest error against the scalar reference, relative, real FFN weights | Exact cases |
| --- | --- | ---: | --- |
| `mul_mat_vec_q` | 1, 2 | 1.9e-6 | exactly 0 |
| `mul_mat_q_few_wmma` | 3 to 16 | 6.3e-6 | exactly 0 |
| `mul_mat_q` | 17 and more | 1.7e-2 | exactly 0 |

The last kernel rounds the products of weight scales to FP16 ([`mmq-load-tiles.cuh`, lines 816 to 820](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-cuda/mmq-load-tiles.cuh#L816-L820)); it runs when prompts are read. Against the FP64 sum all three are about equal, because rounding the activations dominates. At 9 to 16 columns each column has the same bits as in a run with 8; 3 to 7 columns were not compared in this way.

**Whole model** against the FP32 reference, 2,032 to 2,040 tokens (whole batches only), KL divergence:

| Rows | HIP, mean | Stock Vulkan, mean | HIP, 99th percentile | Stock Vulkan | HIP, changed greedy tokens | Stock Vulkan |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0018 | 0.0020 | 0.0295 | 0.0330 | 31 | 28 |
| 2 | 0.0015 | not run | 0.0171 | not run | 29 | not run |
| 3 | 0.0019 | not run | 0.0240 | not run | 18 | not run |
| 4 | 0.0034 | 0.0026 | 0.0239 | 0.0279 | 33 | 25 |
| 7 | 0.0034 | 0.0036 | 0.0267 | 0.0299 | 32 | 32 |
| 8 | 0.0024 | 0.0012 | 0.0309 | 0.0221 | 33 | 25 |
| 9 | 0.0018 | 0.0019 | 0.0206 | 0.0279 | 32 | 26 |
| 12 | 0.0021 | 0.0030 | 0.0211 | 0.0228 | 26 | 28 |
| 16 | 0.0019 | 0.0030 | 0.0264 | 0.0228 | 29 | 28 |
| 17 | 0.0014 | 0.0016 | 0.0203 | 0.0207 | 25 | 28 |

**The limits for any HIP kernel are fixed from this data**, before any tuning: [`tolerances-hip.json`](../../reference/hip/tolerances-hip.json), sha256 `1b7025b918ce5a3c76cc6d8972a6e7cb99ea752031211d2389aad18805f8e1e9`. The rules are those used for Vulkan.

**Not checked:** a reference outside llama.cpp, 32K of context, several slots, cancellation, images and tool calls on HIP.

## Safety

No hang, no reset and no GPU message in the kernel log in about three hours of short runs. **This is not a soak test.** The [open queue hang](../../docs/references.md#r44) on this chip is neither confirmed nor ruled out here. Every run was watched by [`bench/watch.py`](../../bench/watch.py).

## Discarded runs

| What | Why | Where |
| --- | --- | --- |
| HIP at 1, 2 and 3 drafts, first series, 6 runs | A competing CPU job started during this series: the load average rose from 1.7 at its start to 24.3 at its end. The whole series is discarded, although its first runs may be clean. Repeated | `steps-discarded.jsonl` |
| Stock Vulkan, first repeat of the single products | The load log shows seven to nine compiler and build processes and a CPU 20 to 64% busy from 7 seconds after its start to its end. For information: up to 160% slower than the median of the kept repeats. Repeated | `products-discarded.csv` |
| Single products against the scalar reference, first run | The reference did not model how the matrix-vector kernel (1 and 2 columns, up to 8 for short or misaligned rows) forms its sums. HIP's outputs were bit-identical in both runs | not included |

**Rule:** a series is discarded if a competing job ran during it, whatever its numbers look like. Load and compiler processes were logged every 5 seconds from just before the single products on, and no kept run after that overlapped another job. Two kept series started while the load average was still falling from such a job, with no compiler process running at the start: HIP at 4, 5 and 8 drafts (5.95 at the start, before the log began) and the first repeat of the prototype's single products (6.6, CPU below 3% busy). The first repeat of HIP's products started at 5.8, falling, after our own build. The step series at 0, 6, 7, 11 and 15 drafts ran at a load average below 3.
