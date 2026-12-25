# Small HIP patch, quick sample, 2026-12-25

**These are quick samples from one session on one machine: three code prompts, one pass each, and one short prompt for the time per step.** They show that the [patch](../../patches/hip/README.md) is worth a full test. They are not that test.

Does loading data earlier in llama.cpp's own HIP kernel, without converting the weights, make 3 to 16 rows faster?

- **Yes, in this sample.** At 16 rows the feed-forward products take 368 and 345 us instead of 437 and 489. A 16-row step takes 97.2 ms instead of 115.7.
- **Same output as stock** in everything compared, bit for bit. So on the three prompts the 19 to 20% more tok/s against stock HIP comes from shorter steps alone.
- **Against our [Vulkan prototype](../2026-12-25-vulkan-prototype/README.md) nothing is settled.** Steps were 8 to 9% shorter on the three prompts, but the replies differ, and the prototype was faster on one of them.

## Setup

Machine, model files, prompts, seed, prompt date and context as in the [stock HIP baseline](../2026-12-25-hip-baseline/README.md#setup): Gorgon Halo, Radeon 8065S, 192 GB, llama.cpp b13489, ROCm 10.2.0. The order of the settings changed between repeats and between prompts, one request at a time. Every run was watched by [`bench/watch.py`](../../bench/watch.py).

| Name in the files | Build |
| --- | --- |
| `stock`, `hip` | The patched HIP build with the switch unset. Its stock kernels are compiled to the same instructions as in an unpatched build |
| `patch` | The same build with `GGML_HIP_FEW_WIDE=1` |
| `wide16` | The Vulkan prototype with `GGML_VK_Q4K_WIDE16=1` |

**The published patch is not the exact file that was measured.** After the measurements the switch was limited to what had been tested (chip, columns, F32 activations, no batches, contiguous weights and results), and one type conversion was rewritten. The published version was built, and its GPU kernels have the same instructions as the measured ones. In the [kernel trace of the baseline](../2026-12-25-hip-baseline/step-split.md), every `Q4_K` product that took this kernel had F32 activations and no batch, so we expect the same products to take the new path.

**The published switch was run once**, in a short check on the same day: 16 rows of FFN gate and up 443 to 363 us, FFN down 489 to 341, Q 120 to 100 (two repeats each), a 16-row step 115.2 to 96.4 ms with the same reply (one run each). For FFN down the runtime log names the new kernel with `1` and stock's when unset; 2 rows, which the switch does not cover, run the same stock kernel and take the same time either way, and the value `2` gives stock's times.

## Single products

Microseconds, median of three alternating repeats, `Q4_K` weights with uniform blocks, cycling over 256 MiB. Repeats of a cell are at most 2.6% apart.

| Rows | FFN gate and up, stock | patch | | FFN down, stock | patch | | Q (4,096 x 6,656), stock | patch | |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 343 | 341 | -0.7% | 335 | 333 | -0.5% | 79 | 79 | 0.0% |
| 3 | 412 | 361 | -12.2% | 461 | 366 | -20.6% | 107 | 103 | -3.1% |
| 8 | 413 | 368 | -10.9% | 463 | 368 | -20.4% | 109 | 104 | -4.1% |
| 9 | 433 | 359 | -17.0% | 483 | 345 | -28.6% | 118 | 98 | -17.3% |
| 16 | 437 | 368 | -15.8% | 489 | 345 | -29.4% | 120 | 99 | -17.7% |

One row takes another kernel that the patch does not touch; it is here as a control. Rows 2, 4 to 7 and 10 to 15 were not timed, nor were the other shapes.

Our Vulkan shader took 386, 383 and 89 us at 16 rows in the baseline's session.

## Time per step

The JSON prompt, median of two runs, ms. All answers finished.

| Drafts | Rows | Stock HIP | Patch | Vulkan prototype |
| ---: | ---: | ---: | ---: | ---: |
| 7 | 8 | 108.1 | 95.4 | 99.1 |
| 15 | 16 | 115.7 | 97.2 | 106.8 |

At 16 rows the single products explain about 16.9 of the 18.5 ms: 14.7 from the feed-forward products and 2.2 from Q and the output gate. The rest probably comes from other `Q4_K` products, which use the same kernel. No trace was made to check that.

## Three code prompts

15 drafts, one pass, every answer to its end, tok/s.

| Prompt | Stock HIP | Patch | Vulkan prototype | Tokens per step, both HIP | Prototype |
| --- | ---: | ---: | ---: | ---: | ---: |
| code-py | 70.6 | 84.4 | 77.2 | 8.61 | 8.63 |
| new-code-sql | 62.2 | 74.3 | 66.0 | 7.33 | 7.10 |
| new-code-rust-fix | 51.7 | 61.7 | 65.2 | 6.04 | 6.97 |
| All tokens / all time | 65.5 | 78.3 | 72.6 | 7.88 | 7.98 |

With and without the patch the replies, the drafted and the accepted tokens are the same. Three prompts are too few for an interval, and they are not the nine of the baseline, so the totals cannot be compared with the figures there.

## What was tried

Microseconds at 16 rows. Every variant was timed once in a first round, where other builds on the machine were not kept away. The better ones had three more repeats, with builds kept away.

| Variant | FFN gate and up | FFN down | Repeats | Registers | Output |
| --- | ---: | ---: | ---: | ---: | --- |
| Stock | 435 | 490 | 3 | 109 | |
| 1: 16-byte loads written out | 435 | 487 | 1 | 111 | same arithmetic |
| 2: each half of a wave loads half of the weights | 436 | 459 | 3 | 128 | same arithmetic |
| 3: scale and minimum applied after the loop over a block | 403 | 360 | 3 | 225 | differs in the last bits |
| 4: next 256 weights loaded ahead | 433 | 401 | 1 | 222 | same arithmetic |
| 5: all weights of a block loaded at once | 417 | 416 | 3 | 187 | same arithmetic |
| 6: 24-bit multiplication | 450 | 496 | 1 | 111 | same arithmetic |
| 7: 1, with the row split evenly over 2 or 6 waves | 477 | 477 | 1 | 111 | another order of the sum |
| 8: 2 and 4 | 404 | 382 | 3 | 207 | same arithmetic |
| 9: 8, and the next activations ahead | 363 | 348 | 3 | 208 | same arithmetic |
| **10: 9 and 6, now the patch** | **363** | **342** | 3 | 208 | same bits, checked |
| 12: 10, with the row split evenly over 2 or 6 waves | 368 | 360 | 3 | 208 | another order of the sum |
| 14: 10 without 2 | 383 | 363 | 1 | 230 | same arithmetic |

Variants 11 and 13 (10 and 12 with 3) need scratch memory and were not timed. The table has the variants build; the patch was compiled again and timed in a later series, the one under [single products](#single-products). Code: [`variants.patch`](variants.patch).

- **Wider loads alone bring nothing at 16 rows.** The compiler already joins the 4-byte loads of the source into 16-byte loads.
- **When the loads are issued matters.** In the stock loop the compiler places most of them directly before their use: 41 loads per 256 weights in 24 groups, with a wait after each. In the patch it is 37 loads in 4 groups. That this is why it is faster is our reading; no variant isolates it.
- **What is left:** 345 us for FFN down is close to stock's 335 us for a single row.

## Correctness

**Single products**, the [HIP harness](../../reference/hip/README.md), 101 cases at 1 to 17 rows, 1,717 results:

| | Results |
| --- | ---: |
| Expected in the patched kernel: `Q4_K`, rows of at least 2,048 weights, aligned, 3 to 16 columns | **630** |
| `Q4_K` at 3 to 16 columns in a stock kernel: rows of 256 to 1,280 weights (490) or data that is not aligned (56) | 546 |
| `Q4_K` at 1, 2 and 17 columns, stock kernels | 252 |
| BF16 weights, stock kernels | 289 |

- All 1,717 have the same bits in the unpatched build, with the switch unset and with it on. Only the 630 say something about the new kernel. The other 1,087 show that nothing else changed.
- The 630 cover the six matrix shapes of the model, real feed-forward weights, uniform and mixed blocks, extreme values and odd row counts, with rows of 2,304, 4,096, 6,656 and 19,968 weights.
- Which kernel ran is worked out from shape and alignment. It was not logged.
- All are within the [limits fixed before](../../reference/hip/tolerances-hip.json), no NaN, no write outside the result.

**Whole model**, three texts: the logits have the same SHA-256 as in the [baseline](../2026-12-25-hip-baseline/correctness.csv) at 8, 9 and 16 rows (2,040, 2,034 and 2,032 tokens).

## Not covered

- Repeats per prompt, other prompts, prompts behind a long context, a second session.
- 4 to 7 and 10 to 15 rows, small matrices, the output heads and the drafter alone.
- A log of the kernel that ran for every shape and inside the model. For the published switch it was checked for FFN down only.
- Batched products and BF16 activations: the published switch leaves them on stock.
- Several slots, cancelled requests, prompt reuse, images, HIP graphs off, a soak test. The [open queue hang](../../docs/references.md#r44) is not ruled out.
- Other chips. The switch does nothing there.

## Files

| File | Content |
| --- | --- |
| `products.csv` | Every timing of a single product, in four series |
| `steps.jsonl`, `prompts-code.jsonl` | Time per step, code prompts |
| `steps-published-switch.jsonl` | Time per step in the short check of the published switch |
| `correctness-products.csv` | Every single product: hashes from three runs, the largest relative error against the FP64 sum, the kernel expected by shape |
| `correctness-logits.csv` | Whole model at three row counts |
| `registers.csv` | From the compiler |
| `variants.patch` | The experiment with all variants |
