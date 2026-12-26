# A Radeon 8060S with the HIP kernels, 2026-12-25

**One boot, 20 minutes, one server start per setting. Most figures are single runs.** The question was whether the kernels measured on a Radeon 8065S do the same on the more common 8060S. They do.

- **Reading:** the [wide kernel](../../patches/hip/README.md#the-wide-kernel-0006-to-0008) is 25% faster than stock at 2K and 20K tokens and 18% at 60K. On the 8065S it was 28, 25 and 18%.
- **Steps of 16 rows:** 88 ms instead of 114 with the [kernel for 3 to 16 rows](../../patches/hip/README.md#the-uniform-kernel-0002-to-0005). On the 8065S 84 instead of 115.
- **Four slots with 7 drafts:** 156 ms per step instead of 201 with the wide kernel.
- **The same limit fails:** `attn_output` with inputs of -1 and +1, by the same amount. It stays on stock from 17 rows on.

`python3 tables.py` computes the tables from the files in this folder.

## Setup

Strix Halo, Radeon 8060S (Ryzen AI Max+ 395), 128 GB, Linux 7.0.0 with the kernel parameter `amdgpu.cwsr_enable=0`, platform profile `performance`. Model files, llama.cpp b13489 and ROCm 10.2.0 as in the [stock HIP baseline](../2026-12-25-hip-baseline/README.md#setup). The build is the one measured [on the 8065S](../2026-12-25-hip-prompt-reading/README.md#setup), file by file, with `libggml-hip.so` `a694005c...a874`.

| Name in the files | Switches |
| --- | --- |
| `stock` | none |
| `packed` | `GGML_HIP_GLIMMER_Q4K=1 GGML_HIP_FEW_WIDE=1` |
| `wide` | also `GGML_HIP_GLIMMER_Q4K_WIDE=1` |

The settings ran one after the other, not in alternating order. The 8065S figures below come from its own published sessions of the same day, with the same prompts and settings.

## Reading prompts

One slot, `-b 512 -ub 512`, nothing from the cache, first a read of 516 tokens that is not counted. [`reads.jsonl`](reads.jsonl), [`read-batches.csv`](read-batches.csv).

| Prompt, tokens | Reads each | `stock`, tok/s | `packed` | `wide` | `wide` against `stock` | Full batch, `stock` and `wide`, ms | [8065S](../2026-12-25-hip-prompt-reading/README.md#wide-kernel), `stock` and `wide`, tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 2,052 | 2 | 463.3 | 466.4 | **581.0** | +25.4% | 1,051, 832 | 460.6, 590.7 |
| 20,484 | **1** | 450.1 | 449.3 | **561.5** | +24.8% | 1,131, 906 | 449.9, 564.0 |
| 60,932 | **1** | 396.4 | 395.1 | **469.7** | +18.5% | 1,288, 1,086 | 398.5, 471.3 |

The fusions, [separate](../2026-12-25-hip-prompt-reading/README.md#fusion) and inside the wide kernel, were not in this test.

## One slot, 15 drafts

ms per step, tok/s in brackets. One answer each, the JSON prompt twice. [`answers.jsonl`](answers.jsonl).

| Prompt | `stock` | `packed` | `wide` |
| --- | ---: | ---: | ---: |
| JSON | 113.8 (79.1), 114.6 (77.3) | 88.0 (100.7), 88.1 (103.2) | 88.9 (101.2), 88.4 (107.6) |
| `code-py` | 117.6 (73.2) | 91.4 (85.2) | 92.7 (93.1) |
| `new-code-sql` | 115.6 (59.4) | 88.9 (80.4) | 88.9 (84.0) |
| `new-code-rust-fix` | 115.6 (53.4) | 88.3 (69.2) | 88.6 (74.6) |

- **Compare the step times, not tok/s.** Only one of the replies is the same in all settings, so tok/s also contains another number of accepted drafts: 7.8, 7.4 and 8.0 tokens per step on the three code prompts.
- `wide` does not change steps of 16 rows by design. Here they took 0.9% longer on the code prompts. That is one start each.
- The 8065S took [114.8 and 84.2 ms](../2026-12-25-hip-uniform-q4k/README.md) on the JSON prompt with `stock` and `packed`, and 117.3 and 86.0 on the code prompts. Here the code prompts took 116.8 and 90.3. So the 8060S is about 5% slower with the kernel and as fast with stock.

## Four slots

62,510 tokens of context per slot, [one drafter pass for all slots](../../patches/server/README.md), temperature 1. Only steps in which all four slots write are timed. [`slots.jsonl`](slots.jsonl).

| Drafts | Rows | `packed`, ms (steps) | `wide`, ms (steps) | 8065S, `wide`, ms | Tokens per step and slot with `wide`, thinking and code |
| ---: | ---: | --- | --- | ---: | --- |
| 3 | 16 | 133.7 (93) | 133.6 (98) | 127.2 | 2.43, 3.47 |
| 7 | 32 | 201.0 (80) | **156.3** (85) | 151.8 | 2.57, 5.30 |

These are steps while thinking. In code, one slot stopped early: 3 full steps were timed with 3 drafts and none with 7. While thinking, 7 drafts were slower than 3 in this sample, 66 against 73 tok/s for all slots: the step takes 17% longer and brings only 6% more tokens.

## Single products

The limits are those [frozen on the 8065S](../2026-12-25-hip-prompt-reading/README.md#single-products), 98 rows with the default tile. [`check-fp64.csv`](check-fp64.csv).

- **91 of 98 pass.** The seven others are `attn_output` with inputs of -1 and +1 at all seven row counts: largest error 0.02756, limit 0.02722, the figures of the 8065S. The driver of this build names no reason, so guard values were not shown for these rows here.
- No value differs from the kernel for 3 to 16 rows, there or in 2,784 products of small shapes.
- **The whole model's logits were not checked on this machine.**

## Power and heat

Samples with the GPU busy, power of the whole chip. [`telemetry.csv`](telemetry.csv).

| Part | Mean, W | Highest, W | Clock, median, MHz | Highest temperature, °C |
| --- | ---: | ---: | ---: | ---: |
| Answers, one slot | 111 | 130 | 2,895 | 68 |
| Reading 2K and 20K | 135 | 152 | 2,885 | 69 |
| Reading 60K | 131 | 153 | 2,882 | 71 |
| Four slots | 105 | 132 | 2,883 | 64 |

## Not covered

- Repeats, alternating order, a second day, whole-model logits, prompts of other lengths.
- `balanced` power profile, other settings of the kernel parameter.
- Vulkan on this machine.
- A soak test. The open [queue hang](../../packaging/hip/README.md) was reported on machines with this chip. No run here hung, in 20 minutes.
