# Drafts by busy slots and slot gaps, 2026-12-25

**A test of behaviour, not of speed. One machine, one evening, one run per setting.** It shows what the server patches [0002 and 0003](../../patches/server/README.md#draft-length-by-busy-slots-0002) do.

- **Slots with a gap share one pass:** a step with slots 0, 1 and 3 took 91 ms instead of 157.
- **The draft length follows the number of busy slots,** and a step stays within its row limit, also beside slots that read a prompt.
- **With both switches unset the answers were the same** as those of a build without the patches: 19 of 19.
- **With them, replies can differ:** with gaps 5 of 7 longer answers part from stock's after 12 to 136 tokens. Their quality was not compared.
- **The target keeps slots apart in the test.** For the [joined drafter](../2026-12-25-draft-kv-unified/README.md#neighbours), which all but one of the settings use, isolation between requests is not established.

`python3 tables.py` computes the tables from the files in this folder.

## Setup

Machine and model files as in the [stock HIP baseline](../2026-12-25-hip-baseline/README.md#setup): Gorgon Halo, Radeon 8065S, 192 GB, llama.cpp b13489, ROCm 10.2.0, power profile `throughput-performance` of `tuned`. `libggml-hip.so` is that of the [candidate rc2](../2026-12-25-hip-uniform-q4k/README.md#setup), with `GGML_HIP_GLIMMER_Q4K=1 GGML_HIP_FEW_WIDE=1`. Four slots of 4,096 tokens, prompts of about 1,900 tokens, temperature 0, seed 1, `-b 512 -ub 512`. The build also held a log of every batch and the test 0004.

| Setting in the files | Drafts | `LLAMA_KV_STREAM_GAPS` | Drafter |
| --- | --- | --- | --- |
| `without the patches` | 3 | not there | joined |
| `off` | 3 | unset | joined |
| `gaps` | 3 | 1 | joined |
| `table` | 15, 7, 3, 3 | unset | joined |
| `table, separate drafter` | 15, 7, 3, 3 | unset | one pass per slot |
| `table and gaps` | 15, 7, 3, 3 | 1 | joined |
| `table and gaps, 6 rows` | the same with `--spec-draft-rows-max 6`: 5, 2, 1, 0 | 1 | joined |

The traffic was the same in all: four answers that end one after the other; one long answer while other slots are asked again; one answer up to the end of its context beside another.

## Time per step

Median from one step to the next with the same slots and no prompt being read. Target, drafter and the rest of the loop together. The number of steps is in brackets. [`steps.csv`](steps.csv).

| Busy slots | `off`, 4 rows per slot | `gaps`, 4 rows per slot | `table` | `table and gaps` |
| --- | --- | --- | --- | --- |
| 0, 1, 2, 3 | 92.9 ms (27) | 91.8 (24) | 91.9, 4 rows each (27) | 91.5 (28) |
| 0, 1, 3 | 157.2, two passes (36) | **91.1** (27) | 156.6, 4 rows each, two passes (36) | **90.6** (24) |
| 1, 3 | 153.9, two passes (23) | **87.2** (36) | 160.0, 8 rows each, two passes (15) | **92.9** (24) |
| 0, 2 | 153.7, two passes (24) | **87.5** (24) | 160.0, 8 rows each, two passes (12) | **93.8** (13) |
| only 1 | 82.5 (78) | 82.5 (93) | 89.5, 16 rows (25) | 89.8 (23) |

- **One sample per setting.** Steps of one run are not independent repeats.
- The extra attention call for the second group of slots costs no time that shows here.
- **What it can bring:** the gain comes while slots finish one after the other. With a queue that keeps all slots busy we project 0 to 3% more tasks per hour from both patches together, from a replay of recorded runs with their requests, accepted drafts and step times. The replay is not published.

## Answers

Tokens against the build without the patches. [`answers.csv`](answers.csv).

| Setting | Same answers, of 19 | Longer answers that part, of 7, and after how many tokens | Wrong code words |
| --- | ---: | --- | ---: |
| `off` | 19 | 0 | 0 |
| `gaps` | 14 | 5: 12, 12, 20, 49, 136 | 0 |
| `table` | 17 | 2: 5, 91 | 0 |
| `table, separate drafter` | 16 | 3: 5, 91, 134 | 0 |
| `table and gaps` | 14 | 5: 5, 12, 12, 109, 109 | 0 |
| `table and gaps, 6 rows` | 15 | 4: 24, 39, 49, 109 | 0 |

Every slot had its own code word in its prompt and was asked for it, also while slots had a gap. No answer held a wrong or foreign one. The texts are not published. A step with other row counts runs other kernels, and that alone can change a reply.

## Isolation of the target

The test in patch 0004 decodes fixed tokens at fixed positions, first each slot alone, then together, and compares all logits. [`isolation.jsonl`](isolation.jsonl).

- **33 of 33 results** of slots, with prompts longer than the sliding window, have the same largest difference, the same KL and the same changed tokens against the slot alone with gaps as with stock's separate passes.
- **Another text in a neighbour changed no bit,** whether that slot was skipped or took part.
- **The test sees a fault:** with a read of the skipped slot planted into the sliding-window layers, slot 3 was off by 26.1 logits; planted into the global layers, by 10.4. In the clean run its difference was 0.
- **Stock itself is not equal to the slot alone:** decoded together with others, a slot differed by up to 9.5 logits, with gaps by up to 8.4. From the source we think that attention adds up its cache in a number of parts that depends on the number of slots. We did not test that.
- **The limit was changed after seeing data.** The first one allowed twice stock's largest difference, about 19 logits, and could not see a planted fault. The present rule compares runs of the same shape without a tolerance. All records were judged again with it.

This covers one text per slot and 24 steps per setting. It says nothing about the drafter.

## Other checks

- The table together with `--kv-unified` is refused at start.
- In every step the rows, the passes, the draft block and the rows handed to the drafter were those expected, for every entry of the table, for one writer beside two readers, and at the end of a context.
- The row checks and the isolation test ran again, once, on a build with the reading kernels. They passed. That data is not in this folder.
- Two reviews by another model came before the first run. They found, among other things, that a step could exceed the row limit and that the first tests could pass although every token had changed. Both were fixed before the run.

## Not covered

- Speed. Runs with real agents are in their own results.
- More than four slots, 14 and 15 rows, other models, Vulkan.
- How well a shorter drafter pass proposes against a full one. The quality of answers.
- Room for the second group of slots is not reserved at start. It is allocated at the first step with a gap, which worked in all runs.
- Cancelled requests, reused prompts, images, a soak test, and the open [queue hang](../../packaging/hip/README.md). No run here hung.
