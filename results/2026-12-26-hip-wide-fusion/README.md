# Fusion inside the wide kernel, 2026-12-26

**A prototype, both switches off by default. One machine, one night, one boot, few reads.** The [patches 0009 to 0014](../../patches/hip/README.md#fusion-inside-the-wide-kernel-0009-to-0014) let the [wide HIP kernel](../2026-12-25-hip-prompt-reading/README.md) compute FFN gate, up and their SwiGLU together, and round the result for FFN down.

- **Reading gets 3 to 4% faster than with the wide kernel alone:** with both switches a batch of 512 tokens takes 30 to 36 ms less. That is 616 instead of 593 tok/s at 2K and 587 instead of 564 at 20K.
- **Same bits.** Tokens and logits of the whole model equal those of the wide kernel without the fusion, at all seven row counts tested. The accuracy against stock is that of the [wide kernel](../2026-12-25-hip-prompt-reading/README.md#whole-model): its mean KL is slightly above stock's.
- **A review found an error, which is fixed.** A replayed graph could leave old data for a new reader. [Details](#the-replay-error). The speeds and logits below are from the build before the fix.

`python3 tables.py` computes the tables from the files in this folder.

## Setup

Machine and model files as in the [stock HIP baseline](../2026-12-25-hip-baseline/README.md#setup): Gorgon Halo, Radeon 8065S, 192 GB, llama.cpp b13489, ROCm 10.2.0. Power profile `throughput-performance` of `tuned`.

| Setting | Switches, on top of `GGML_HIP_GLIMMER_Q4K=1 GGML_HIP_FEW_WIDE=1 GGML_HIP_GLIMMER_Q4K_WIDE=1` |
| --- | --- |
| `wide` | none |
| `fused` | `GGML_HIP_GLIMMER_Q4K_WIDE_FUSE=1` |
| `fused+round` | also `GGML_HIP_GLIMMER_Q4K_WIDE_FUSE_ROUND=1` |

| Build | `libggml-hip.so` | What it is |
| --- | --- | --- |
| A | `c303ff07...32ff` | Both switches, without the replay fix. Speed, layer times, logits, bits |
| B | `f7c0119e...c527` | A with the fix and its test. Bits and dispatch again, one round of reads |
| C1 | `24f94152...b7c3` | The published HIP code up to 0010 with server patches, without the fix |
| C2 | `06223998...32b7` | The published HIP code up to 0012 with server patches, without the fix |
| D1 | `cde43229...1bb4` | **The published set:** HIP 0001, 0002, 0003, 0006, 0009, 0011 and 0013 and server 0001 to 0003. Built only |
| D2 | `1e8320c8...b69c` | D1 with all published test patches. Built only |

### Published and tested code

- **Builds A and B also held an experiment that rounds the input once for two separate products.** It is off, [gained nothing](../2026-12-25-hip-prompt-reading/README.md#wide-kernel) and is not published. Without it and with the newer messages of the test driver, their HIP code and driver are the published files 0001 to 0014. They held a batch log and the patch for one drafter pass too.
- **Build C2 has exactly the published HIP code up to 0012.** All its GPU code objects have the bytes of build A's. The runs with agents on a Radeon 8060S, published separately, used C1 and C2.
- **The full published set, with the fix and without the experiment, was built afterwards, as D1 and D2. Nothing has been run on these two builds,** neither the driver's bit tests nor a server. The fix changes host code only: all 165 GPU code objects of D2 have the bytes of C2's. In D1 one of them lacks the test-only mode of 0007; the other 164 are the same.

## Reading prompts

One slot, drafter loaded, `-b 512 -ub 512`, nothing from the cache, the prompt of the [earlier test](../2026-12-25-hip-prompt-reading/README.md#reading-prompts). Every server start first read 516 tokens, which is not counted. The three settings in turn, three rounds per length: 6 reads per setting at 2K, 3 at 20K. Build A. [`reads.jsonl`](reads.jsonl), [`read-batches.csv`](read-batches.csv).

| Prompt, tokens | Setting | tok/s, median | Against `wide` | Full batch, ms | Saved per batch, ms, by round |
| ---: | --- | ---: | ---: | ---: | --- |
| 2,052 | `wide` | 593.1 | | 811.7 | |
| 2,052 | `fused` | 611.1 | +3.0% | 786.2 | 24.0, 24.9, 23.9 |
| 2,052 | `fused+round` | **615.8** | **+3.8%** | 778.2 | 33.6, 30.4, 31.5 |
| 20,484 | `wide` | 563.5 | | 903.6 | |
| 20,484 | `fused` | 581.3 | +3.2% | 880.6 | 22.9, 27.8, 25.6 |
| 20,484 | `fused+round` | **586.8** | **+4.1%** | 870.6 | 31.8, 35.9, 36.4 |

- The limit fixed beforehand was 15 ms per batch at 2K. It was met. After a review it was applied to both lengths.
- **Smaller checks on the other builds agree.** B, one round at 2K: 592.7, 609.1 and 616.9 tok/s. C1 (`wide`, `fused`) and C2 (`fused+round`), one server start per setting: 594.5, 610.1 and 618.8 at 2K, 565.1, 579.8 and 586.9 at 20K.

## One layer

Eight FFN layers of random weights through llama.cpp's dispatch, medians in us per layer, settings in turn. Saved is the median of the paired differences. Five repeats, three at 64 and 256 rows. Third of three runs. [`layer-times.csv`](layer-times.csv).

| Rows | Gate, up, SwiGLU: separate | fused | Saved | With down: separate | `fused` | `fused+round` | Saved, both |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 512 | 7,685 | 7,139 | 604 | 10,975 | 10,503 | 10,364 | 462, 610 |
| 256 | 3,832 | 3,595 | 237 | 5,489 | 5,338 | 5,230 | 152, 254 |
| 64 | 1,009 | 968 | 34 | 1,426 | 1,444 | 1,417 | **-18**, 9 |
| 32 | 690 | 660 | 28 | 1,028 | 992 | 974 | 36, 57 |
| 24 | 673 | 655 | 18 | 1,003 | 984 | 970 | 19, 28 |
| 17 | 653 | 650 | 7 | 987 | 975 | 968 | 11, 18 |

- **At 64 rows it is not settled:** with down, `fused` was slower once.
- At 17 to 32 rows the gain is 0.4 to 3 ms per step of 51 layers (projected). Such steps were not timed in a server with and without the fusion.
- The saving at 512 rows moves between runs: 24.9, 24.1 and 30.8 ms per 51 layers.
- A second tile, 64 rows of each matrix by 64 columns, saved 25.9, 21.0 and 31.9 ms. That is the same within the spread. The default is 128 by 32, because only it can round for down.
- Registers: 222 of 256, 229 with rounding, no spills. [`registers.csv`](registers.csv).

## Correctness

| Test | Build | Result |
| --- | --- | --- |
| Fused result against two separate products and stock's SwiGLU, 8 small shapes, 4 kinds of input, 26 row counts, both tiles | A, B | 1,664 results, 29.1 million values, 0 differ |
| The same with real weights of layers 0, 25 and 51 at 7 row counts | A, B | 84 cases, 0 differ |
| Rounded bytes against llama.cpp's own rounding of the separate result | A, B | 416 small and 42 real cases, 0 differ |
| Whole model, one text, 17, 24, 32, 64, 256, 504 and 512 rows, four settings | A | 28 runs, one hash per row count |
| Dispatch, direct, captured and replayed, twelve settings | B | 1,464 of 1,464 right |

[`bits-small-shapes.csv`](bits-small-shapes.csv), [`bits-real-weights.csv`](bits-real-weights.csv), [`logits-hashes.csv`](logits-hashes.csv), [`dispatch.csv`](dispatch.csv). The driver also plants errors and checks that it sees them.

The first comparison of the whole model reported a difference and stopped the tests. It had compared whole files, and their headers name the switches. Tokens and logits alone are equal.

### The replay error

The fused kernel does not store gate, up or, with rounding, the SwiGLU result, if the graph has no other reader of them. llama.cpp captures a graph and replays it when nodes and addresses are the same. The scheduler can evaluate a part of a larger graph, with the same nodes and one more reader behind that part. The replay then left old data for this reader. A review found it by reading the code. No server run showed it.

- **Fix (0013):** while the fusion is on, the number of readers of every node is part of the comparison.
- **Test (0014):** without the fix 8 of 18 such evaluations are wrong, in both settings tried. With it all 216 in twelve settings are right.
- **Not looked at:** whether one of stock's own fusions can meet the same situation. With the switch unset, stock's comparison is unchanged.
- A graph with the same non-zero identity number as the captured one is still replayed without a comparison, as in stock.

Other models reviewed all patches, the fix included. Changes between rows were checked by reading only.

## Not covered

- Speed at 20K, layer times and whole-model logits on the build with the fix.
- Any run of the full published set. It was only built.
- Prompts of 60K, other batch sizes, a second day. On a Radeon 8060S only runs with agents, without a direct comparison of these switches.
- Steps of 17 to 32 rows in a server, with and without the fusion.
- Answer quality on tasks against stock, power, a soak test. The open [queue hang](../../packaging/hip/README.md) on this chip is not ruled out; no run here hung.
