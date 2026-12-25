# Vulkan prototype, 2026-12-25

On one short JSON prompt a 16-row step takes 107 ms with the prototype and 268 ms with stock llama.cpp b13489. Behind prompts of about 2,150 tokens it takes 112 to 115 ms, against 276 to 277. **The target of 110 ms at 2K context is therefore missed by 2 to 5%.**

On 12 new prompts the prototype was 16% faster at 11 drafts than stock at 6 or 7, whichever was faster for the prompt (95% interval 12 to 24%). With the 9 prompts used to choose the draft lengths it is 14% (9 to 21%).

**The 25% gain on code that we had aimed for is not shown:** at 15 drafts it was 17% on 6 new prompts (3 to 27%), and 18% with the 3 older ones (7 to 32%). This is a prototype, not a release. Other GPUs are untested. Whether the replies are as good is a separate question; the [correctness verdict](../../docs/design/muse-glimmer-1.5-gfx1151.md#8-numerics-and-correctness) records one failure and a passed follow-up.

## Setup

Gorgon Halo: Framework Desktop, Ryzen AI Max+ PRO 495, Radeon 8065S (`gfx1151`), 192 GB. Fedora 45, Linux 7.3.10, Mesa 26.3.2 RADV, `tuned` profile "balanced". Meta's [target and DFlash drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) in `Q4_K`. Temperature 0, seed 1, 16,384 tokens of context, one request at a time, no prompt cache.

| Build | What it is |
| --- | --- |
| Stock | b13489 (`b4db4ebf`), built with [our script](../../packaging/vulkan/README.md) without patches. Its speed equals that of the official release build: ms per step differ by 0.0, +0.5 and -0.7% at 0, 7 and 15 drafts (four alternating pairs) |
| Prototype | b13489 with the [patch series](../../patches/vulkan/README.md) and `GGML_VK_Q4K_WIDE16=1`. The measured build also held one more patch, for narrower INT8 tiles, whose switch was never set. The published series has the same shader, byte for byte, and chooses the same paths |

## Time per step

One prompt (JSON, `steps` in [`prompts.json`](prompts.json)), two runs per cell, all answers finished. Prompt and answer together stay below 1,000 tokens, so these are short-context figures. [Longer prompts](#long-prompts) take more time per step.

| Drafts | Rows | Stock, ms per step | Prototype, ms per step | Prototype, tokens per step | Prototype, tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | | 66.9 | 1.00 | 14.9 |
| 1 | 2 | | 82.1 | 1.94 | 23.6 |
| 2 | 3 | | 83.8 | 2.77 | 33.0 |
| 3 | 4 | | 86.2 | 3.62 | 41.9 |
| 4 | 5 | | 90.1 | 4.32 | 47.9 |
| 5 | 6 | | 91.6 | 4.89 | 53.3 |
| 6 | 7 | | 92.5 | 5.50 | 59.3 |
| 7 | 8 | 99.1 | 99.3 | 6.31 | 63.4 |
| 8 | 9 | 261.9 | 97.6 | 6.56 | 67.1 |
| 9 | 10 | | 98.4 | 7.15 | 72.6 |
| 10 | 11 | | 98.6 | 7.50 | 75.9 |
| 11 | 12 | | 100.4 | 8.33 | 82.8 |
| 12 | 13 | | 101.7 | 8.38 | 82.2 |
| 13 | 14 | | 103.3 | 8.58 | 83.0 |
| 14 | 15 | | 105.6 | 8.86 | 83.7 |
| 15 | 16 | 268.1 | 106.7 | 9.43 | 88.2 |

Up to 8 rows the prototype takes stock's paths. A row count of 17 cannot occur in the server with this drafter.

**The published series**, built with our script from the files in this repository and timed on its own: 97.6 ms at 9 rows and 106.5 at 16, against 264.9 and 268.7 for stock, with the same replies as above (two alternating runs each, `steps-published-series.jsonl`).

## Speed on 21 prompts

- **Nine old prompts**, used while the draft lengths were chosen: two passes.
- **Twelve new prompts**, written after all tuning and fixed by hash before the first run (`prompts_new.py`, sha256 `434a5f90fcfc30d29f8842da9314c16a3c10c35f0fff7ccfd821c19053ff3f09`): one pass. None was replaced.
- Every answer ran to its end: 135 of 135.

Gain of the prototype in tok/s, median over prompts, with a bootstrap 95% interval over prompts:

| Text | Drafts | Prompts | Against stock at 6 drafts | Against stock at 7 drafts | Against the better of both, per prompt |
| --- | ---: | --- | ---: | ---: | ---: |
| All | 9 | 9 old | +12% (+2 to +25) | +15% (+6 to +25) | +12% (+2 to +25) |
| | | 12 new | +9% (+3 to +15) | +14% (+7 to +21) | +9% (+3 to +15) |
| | | together | +9% (+7 to +16) | +15% (+9 to +22) | +9% (+7 to +15) |
| All | 11 | 9 old | +9% (-1 to +25) | +14% (-12 to +33) | +9% (-12 to +25) |
| | | 12 new | +16% (+12 to +24) | +22% (+15 to +30) | +16% (+12 to +24) |
| | | together | +14% (+9 to +21) | +20% (+14 to +26) | +14% (+9 to +21) |
| Code | 11 | 3 old | +9% (+8 to +25) | +22% (+10 to +33) | +9% (+8 to +25) |
| | | 6 new | +16% (+13 to +24) | +20% (+15 to +30) | +16% (+13 to +24) |
| | | together | +15% (+9 to +25) | +20% (+14 to +30) | +15% (+9 to +25) |
| Code | 15 | 3 old | +32% (+7 to +33) | +36% (+20 to +41) | +32% (+7 to +33) |
| | | 6 new | +17% (+3 to +27) | +21% (+6 to +33) | +17% (+3 to +27) |
| | | together | +18% (+7 to +32) | +24% (+17 to +36) | +18% (+7 to +32) |

Reasoning, prose and JSON are in [`gains.md`](gains.md), and every prompt in [`speed-by-prompt.md`](speed-by-prompt.md).

- **11 drafts is the best single setting.** 15 drafts were run only on code and JSON, where they led in the choosing pass. Over all nine old prompts they had lost there.
- Four of nine code prompts gained 25% or more at 15 drafts. One was 8% slower than stock.
- Both JSON prompts gained most: 28 and 53% at 15 drafts, against the better stock setting.
- Reasoning gained little: -2 to +21% per prompt at 11 drafts. Prose went from -45 to +56%.
- These intervals are rough. Three to nine prompts are few. A reply also changes its length and wording with the setting, so a gain mixes faster steps with how well that particular reply could be drafted.
- In all 40 cases of the old prompts both passes gave the same reply. So repeated passes show timing noise only (0.2% in the median, 1.3% at most), not how much the gain depends on the text.
- This is less than the [roadmap](../../docs/roadmap.md#how-speed-is-judged) asks for a release: one or two values per prompt instead of ten pairs, and only four long prompts.

All tokens divided by all time, tok/s:

| Prompts | Stock, 6 drafts | Stock, 7 | Prototype, 9 | Prototype, 11 |
| --- | ---: | ---: | ---: | ---: |
| Nine old | 41.4 | 41.2 | 44.6 | 44.6 |
| Twelve new | 41.2 | 40.5 | 44.7 | 47.2 |

**Choosing pass**, nine old prompts once: 43.8 tok/s at 8 drafts, 44.3 at 9, 44.6 at 11, 41.8 at 15.

## Long prompts

Two prompts at each length, each a source file of llama.cpp with a task: write a test program, or explain the file in prose. The published series against stock, two runs in opposite order, medians. All 36 answers finished with 1,002 to 2,252 tokens, and both runs always gave the same reply.

| Prompt tokens | Answer | Drafts | Build | ms per step | Tokens per step | tok/s | Against stock at 7 | Reading, tok/s |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2,157 | code | 7 | stock | 106.1 | 6.21 | 58.6 |  | 388 |
| 2,157 | code | 7 | prototype | 106.2 | 6.21 | 58.5 | 0% | 387 |
| 2,157 | code | 11 | prototype | 109.6 | 8.08 | 73.7 | +26% | 386 |
| 2,157 | code | 15 | stock | 277.1 | 9.36 | 33.7 | -42% | 386 |
| 2,157 | code | 15 | prototype | 115.2 | 9.54 | 82.8 | +41% | 387 |
| 2,149 | prose | 7 | stock | 104.7 | 2.54 | 24.2 |  | 380 |
| 2,149 | prose | 7 | prototype | 104.7 | 2.54 | 24.2 | 0% | 379 |
| 2,149 | prose | 11 | prototype | 106.6 | 2.35 | 22.0 | -9% | 380 |
| 2,149 | prose | 15 | stock | 276.2 | 2.43 | 8.8 | -64% | 390 |
| 2,149 | prose | 15 | prototype | 112.2 | 2.55 | 22.7 | -6% | 379 |
| 30,152 | code | 7 | stock | 112.7 | 6.18 | 54.8 |  | 367 |
| 30,152 | code | 7 | prototype | 112.7 | 6.18 | 54.8 | 0% | 367 |
| 30,152 | code | 11 | prototype | 121.4 | 7.53 | 62.0 | +13% | 367 |
| 30,152 | code | 15 | prototype | 127.5 | 8.47 | 66.4 | +21% | 367 |
| 30,144 | prose | 7 | stock | 111.1 | 2.34 | 21.0 |  | 365 |
| 30,144 | prose | 7 | prototype | 111.1 | 2.34 | 21.0 | 0% | 365 |
| 30,144 | prose | 11 | prototype | 119.0 | 2.18 | 18.3 | -13% | 365 |
| 30,144 | prose | 15 | prototype | 124.7 | 2.22 | 17.8 | -15% | 366 |

- **The 110 ms target is missed at 2K:** 16 rows take 112.2 and 115.2 ms. That is 7 to 9% more than stock's 8 rows, and 2.4 to 2.5 times faster than stock's 16.
- **At 30K** 16 rows take 124.7 and 127.5 ms, 12 to 13% more than stock's 8 rows. Stock was not run at 15 drafts there.
- **Code gains, prose loses.** Code is fastest at 15 drafts. On these two prose prompts longer drafts are 6 to 15% slower than 7, because no more drafts are accepted while every step costs more.
- At 7 drafts both builds run the same shaders; speed and replies are equal.
- **Reading speed is the same at 7 drafts. At 15 drafts, at 2K, stock reads slightly faster.** The table shows it for prose, 390 against 379 tok/s. We repeated it with 12 readings per prompt, build and draft length: 0.1% or less at 7 drafts, 1.1 and 1.5% at 15. The prototype reads as fast at 15 drafts as both builds do at 7; it is stock that gets faster. The difference is 0.6% after answers of 24 tokens and 2.2% after answers of 200. The cause is not known. The patches change products with 9 to 17 rows only.
- This is one prompt per length and kind, compared with stock at 7 drafts. Stock at 6, which was the better setting on short code prompts, was not run. Read the gains as examples, not as an average.

## The two small patches

Measured first, with the prompt date 2026-12-24. `WIDE` stands for `GGML_VK_MMV_WIDE`, `SPLIT` for `GGML_VK_MMV_SPLIT`. Median ms per step on the JSON prompt, two runs per cell, stock one or two:

| Rows | Stock | `WIDE=17:2` | `SPLIT=17:8` | `WIDE=12:2` and `SPLIT=17:8` |
| ---: | ---: | ---: | ---: | ---: |
| 9 | 264.4 | 98.8 | 119.1 | 98.8 |
| 10 | 267.4 | 102.5 | 124.5 | 102.1 |
| 11 | | 112.3 | 133.0 | 111.9 |
| 12 | 265.5 | 116.0 | 138.7 | 116.0 |
| 13 | | 122.1 | 128.7 | 128.4 |
| 14 | 267.8 | 130.4 | 133.5 | 132.6 |
| 15 | | 139.9 | 137.1 | 136.5 |
| 16 | 267.2 | 144.7 | 134.3 | 134.2 |

**Nine old prompts, a single pass**, prompt date 2026-12-25, all tokens divided by all time: stock 41.4 tok/s at 6 drafts and 41.1 at 7; both patches together 44.7 at 9, 39.7 at 11 and 35.7 at 15. At 9 drafts that equals the prototype. The new shader pays from 11 drafts on.

## Single products

Median microseconds from `test-backend-ops`, each case cycling over several matrices so that the weights come from memory.

| Output x input, `Q4_K` | Rows | Stock | `WIDE=17:2` | `SPLIT=17:8` | Narrow INT8 tile, 128 x 16 | New shader |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 19,968 x 6,656, FFN gate and up | 8 | 342 | 343 | 343 | | 343 |
| | 9 | 918 | 359 | 437 | 563 | 365 |
| | 16 | 902 | 509 | 519 | 583 | 391 |
| 6,656 x 19,968, FFN down | 8 | 345 | 344 | 345 | | 344 |
| | 9 | 1,231 | 372 | 412 | 567 | 360 |
| | 16 | 1,226 | 526 | 485 | 588 | 382 |

The columns come from three series, two or three repeats each. The new shader was timed on weights with uniform blocks, as in this model; without any uniform block it takes 409 and 406 us at 16 rows. A test that repeats one matrix would flatter the small shapes: from the 32 MiB cache they run up to four times as fast. The FFN matrices, the output head and the drafter's input projection are too large for that.

Inside the model the products are slower for some paths, see the [design](../../docs/design/muse-glimmer-1.5-gfx1151.md#vulkan).

## Failed and discarded runs

| What | Why | Where |
| --- | --- | --- |
| Correctness: prose at 9 rows over its limit | Recorded as a failure | [Design, section 8](../../docs/design/muse-glimmer-1.5-gfx1151.md#8-numerics-and-correctness) |
| Correctness: small patches over the first limit for the comparison with stock at the same row count | Recorded as a failure; the limit was later found unsound | same |
| Prototype at 9 to 11 drafts, first series: 98 to 111 ms | Something else used the CPU: the load average rose to 7.5, against about 1.5 in quiet series. Repeated | `steps-prototype-discarded.jsonl` |
| Small patches on code-py, agent-json and reason-math, first run | Ran before local midnight, so the prompts carried another date than the other six. Repeated | `prompts-small-patches-discarded.jsonl` |
| Narrow INT8 tiles, seven settings | Slower than the small patches at every row count. Not in the series | `products.csv`, series "narrow tile" |
| Timing of products over 8 GB of weights | The test program ran out of its own memory pool. Fixed, not repeated. Up to 1 GB the amount made no difference | not included |

## Method

- **The date in the prompt.** The model's chat template inserts today's date. A series that crosses midnight gives other replies for the same settings. The runners pass a fixed `current_date`; compare replies and tokens per step only within one date.
- Settings ran in alternating order, with nothing else using the GPU.
- Steps are counted as output tokens minus accepted drafts. This includes the first token and the edges of the request.

## Files

| File | Content |
| --- | --- |
| `steps-*.jsonl` | One line per run of the JSON prompt: `parity` (official build against ours), `small-patches`, `small-patches-first` (an earlier version of the same two patches), `prototype`, `prototype-discarded`, `published-series` |
| `reading-repeat.jsonl` | The repeat of the reading speed at 2K, one line per reading, `answer_limit` in tokens |
| `long-prompts.jsonl` | One line per answer behind the long prompts. The prompts are in [`bench/long.py`](../../bench/long.py) and are made from two files of llama.cpp b13489 |
| `prompts-*.jsonl` | One line per answer: `old`, `new`, `choosing`, `small-patches`, `small-patches-discarded` |
| `products.csv` | Every timing of a single product. The series "stock, rows 1 to 17" has three repeats of all shapes |
| [`correctness-first-check.csv`](correctness-first-check.csv) | Whole-model check at 1 to 17 rows for stock, the small patches and the prototype, failures included. The limits are in [`reference/`](../../reference/README.md) |
| [`correctness-prose.csv`](correctness-prose.csv) | The follow-up on new prose, per text and for all five, with both counts of the 99th percentile |
| [`prompts.json`](prompts.json) | Prompt texts, reasoning effort and hashes |
| [`gains.md`](gains.md), [`speed-by-prompt.md`](speed-by-prompt.md) | Tables made from these files with the scripts in [`bench/`](../../bench/README.md) |

Fields: `n_max` is `--spec-draft-n-max`, `date` the date in the prompt, `reply` the first characters of a hash of the reply, to see which replies are equal. In the `small-patches` files "stock" is the patched build with no variable set.
