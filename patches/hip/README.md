# HIP: Q4_K products for verify steps and prompt reading (experiments)

**Tested only with quick samples on one machine.** Nothing here has had a full test. All figures are in the results: [small patch](../../results/2026-12-25-hip-small-patch/README.md), [uniform kernel](../../results/2026-12-25-hip-uniform-q4k/README.md), [prompt reading](../../results/2026-12-25-hip-prompt-reading/README.md), [fusion inside the wide kernel](../../results/2026-12-26-hip-wide-fusion/README.md).

A series for llama.cpp b13489 (`b4db4ebf88c515e9d525c4065748741e0912e829`), HIP backend. A speculative decoder with a drafter produces products with 3 to 16 columns at every step (0001 to 0005). Reading a prompt produces up to 512 (0006 to 0014, or the separate fusion). Everything is off by default: with no variable set, the code paths of stock run.

| Patch | Purpose | Switch |
| --- | --- | --- |
| `0001-hip-few-row-q4k-load-ahead.patch` | The small patch: a second version of `mul_mat_q_few_wmma` for `Q4_K` weights. Weights stay as in the file | `GGML_HIP_FEW_WIDE=1` |
| `0002-hip-uniform-q4k-weight-buffers.patch` | Buffer side of the uniform kernel: a table of converted copies per weight buffer, their lifetime, a memory budget, and the dispatch | `GGML_HIP_GLIMMER_Q4K=1` |
| `0003-hip-uniform-q4k-kernel.patch` | The uniform kernel: check, converter and multiply kernel for `Q4_K` tensors whose blocks have one scale and one minimum | same |
| `0004-tests-uniform-q4k-weight-buffers.patch` | Tests of the buffer side, and uniform cases for `test-backend-ops` | test only |
| `0005-tests-uniform-q4k-kernel-driver.patch` | A driver that checks and times the kernel alone | test only |
| `0006-hip-wide-q4k-kernel.patch` | The wide kernel: 17 to 512 columns on the converted weights of 0003 | `GGML_HIP_GLIMMER_Q4K_WIDE=1` with `GGML_HIP_GLIMMER_Q4K=1` |
| `0007-hip-q4k-kernel-test-mode.patch` | A mode of the kernel in 0003 for a cycle measurement, reached only from the driver in 0008. Wrong results on purpose | test only |
| `0008-tests-wide-q4k-kernel-driver.patch` | A driver that checks and times the wide kernel | test only, needs 0007 |
| `0009-hip-wide-q4k-fuse-gate-up-glu.patch` | FFN gate, up and SwiGLU in one kernel, inside the wide kernel | `GGML_HIP_GLIMMER_Q4K_WIDE_FUSE=1` with the switches of 0006 |
| `0010-tests-wide-q4k-fused-kernel.patch` | Tests of 0009 in the driver of 0008 | test only |
| `0011-hip-wide-q4k-fuse-round-for-down.patch` | The fused kernel also rounds its result for FFN down | `GGML_HIP_GLIMMER_Q4K_WIDE_FUSE_ROUND=1` with the switch of 0009 |
| `0012-tests-wide-q4k-fuse-round.patch` | Tests of 0011 | test only |
| `0013-hip-graph-replay-use-counts.patch` | A fix that 0009 and 0011 need: a captured graph is not replayed when a result has a new reader | same as 0009 |
| `0014-tests-graph-replay-use-counts.patch` | A test that fails without 0013 | test only |
| `0015-hip-fattn-gqa16.patch` | [Grouped attention](#grouped-attention-0015-to-0016): reads K/V once for 16 grouped Q heads (`gfx11`, head size 128) | `GGML_HIP_FATTN_GQA16=1` |
| `0016-tests-fattn-gqa16.patch` | Attention FP64/timing driver and whole-model step driver | test only |
| `0017-hip-step-column-groups.patch` | [Column groups](#column-groups-0017-to-0018): 17 to 32 columns in groups of 16 for small `Q4_K` and `BF16` products, plus opt-in `O` in the wide kernel at 17 to 32 columns | `GGML_HIP_GLIMMER_STEP_GROUPS=1`; `GGML_HIP_GLIMMER_Q4K_WIDE_O=1` with the switches of 0006 |
| `0018-tests-step-column-groups.patch` | Bit-exact unit test for 0017, including misaligned BF16 views | test only |
| `0019-hip-q4k-pack-in-place.patch` | [Packing weights in place](#packing-weights-in-place-0019-to-0021): reversible 142-byte in-place Q4_K packing (64 KiB aligned), row-sliced on-demand rebuild into 143 MiB scratch, host/2D restore, graph invalidation, and three hard stops | `GGML_HIP_GLIMMER_Q4K_INPLACE=1` with `GGML_HIP_GLIMMER_Q4K=1` (`_INPLACE_O=1` for `O`) |
| `0020-server-warn-q4k-inplace-no-drafter.patch` | [Packing weights in place](#packing-weights-in-place-0019-to-0021): logs a startup warning in `llama-server` when `GGML_HIP_GLIMMER_Q4K_INPLACE=1` is set without a draft model | same |
| `0021-tests-hip-q4k-pack-in-place.patch` | [Packing weights in place](#packing-weights-in-place-0019-to-0021): alignment place diagnostic in `test-glimmer-q4k-wide` and full in-place/rebuild/2D-gap/race/hard-stop suite in `test-glimmer-q4k` | test only |

A second series, after 0001 to 0005 and **instead of** 0006 to 0014:

| Patch | Purpose | Switch |
| --- | --- | --- |
| `fuse-glu/0006-hip-fuse-gate-up-glu.patch` | llama.cpp's fused gate, up and SwiGLU kernel on RDNA 3, for dense `Q4_K` | `GGML_HIP_FUSE_GLU=1` |
| `fuse-glu/0007-tests-fuse-gate-up-glu.patch` | A driver that compares fused and separate products bit by bit | test only |

The patches apply in this order. 0001 stands alone. 0002 does not build without 0003. **Use 0009 and 0011 only together with 0013.** `SHA256SUMS` lists the files. 0002 to 0005 are the files of the release candidate that was tested last (called rc2 in the results), byte for byte; together with 0001 they give its source tree. To build, add them to the command in [`packaging/hip/`](../../packaging/hip/README.md):

```bash
packaging/hip/build.sh --out out/hip --jobs 20 \
  --patch patches/hip/0001-hip-few-row-q4k-load-ahead.patch \
  --patch patches/hip/0002-hip-uniform-q4k-weight-buffers.patch \
  --patch patches/hip/0003-hip-uniform-q4k-kernel.patch
GGML_HIP_GLIMMER_Q4K=1 GGML_HIP_FEW_WIDE=1 out/hip/llama-server ...   # then the options of that README, 15 drafts
```

Our builds also had the three test patches named there, and 0004 and 0005. The command above, without them, is untested. Read about the [hang](../../packaging/hip/README.md) before running HIP on this chip.

- [The small patch (0001)](#the-small-patch-0001)
- [The uniform kernel (0002 to 0005)](#the-uniform-kernel-0002-to-0005)
- [The wide kernel (0006 to 0008)](#the-wide-kernel-0006-to-0008)
- [Fusion inside the wide kernel (0009 to 0014)](#fusion-inside-the-wide-kernel-0009-to-0014)
- [Grouped attention (0015 to 0016)](#grouped-attention-0015-to-0016)
- [Column groups (0017 to 0018)](#column-groups-0017-to-0018)
- [Packing weights in place (0019 to 0021)](#packing-weights-in-place-0019-to-0021)
- [The fusion (`fuse-glu/`)](#the-fusion-fuse-glu)

# The small patch (0001)

## What it does

- Loads the next 256 weights of a row, and the activations of the next 64, before it computes the current ones.
- Lets each half of a wave load half of the weights and exchange them. Stock loads them twice.
- Multiplies by the block scales with 24-bit instructions. The products fit, so they stay exact.

The weights stay as they are in the file, so there is no conversion and no second copy in memory. The order of the float operations is that of stock.

## When it is used

Only if all of this holds; everything else keeps stock's kernel:

- the variable is exactly `1` (read once per process),
- the chip is `gfx1151`,
- `Q4_K` weights, 3 to 16 columns of F32 activations, no batch dimensions, contiguous weights and result,
- stock's own conditions for this kernel: rows of at least 2,048 weights, a multiple of 256, at 16-byte addresses.

So it also covers attention, the output heads and the drafter's `Q4_K` products, not only the feed-forward network. Nothing is logged when it is used.

## Checks

- **Variable unset:** the compiler produces the same instructions for every GPU kernel of that file as without the patch. One line number in an error message differs.
- **Variable set:** 630 single products expected in the new kernel, and the logits of the whole model at 8, 9 and 16 rows, have the same bits as stock.
- **Registers:** 209 at 9 to 16 columns and 162 at 3 to 8 (stock 109 and 114), no scratch memory.
- **After the measurements** the conditions above were narrowed. The GPU code is unchanged. The narrowed check was [run once](../../results/2026-12-25-hip-small-patch/README.md#setup): it turned the new kernel on where it should, and left 2 columns on stock.

Not checked: see the [results](../../results/2026-12-25-hip-small-patch/README.md#not-covered). Another model reviewed the code before the narrowing.

A limit in stock, not changed here: for batched products with very large results, stock's launcher keeps the distance between batches in 32 bits, which can overflow. The new kernel takes no batched products.

## Origin and licence

Written for this patch against b13489, from the code of `mul_mat_q_few_wmma` in `ggml/src/ggml-cuda/mmq-few.cu`, MIT (Copyright (c) 2023-2026 The ggml authors). No code was taken from other repositories.

# The uniform kernel (0002 to 0005)

**One limit that was fixed before the work failed, and it stays on record:** whole-model logits at 3 rows changed 6 greedy tokens of the code text; the limit is 5. A follow-up on five new code texts, registered before it ran, passed. Both are in the [results](../../results/2026-12-25-hip-uniform-q4k/README.md#correctness).

In the `Q4_K` file of Muse Glimmer 1.5 most large weight tensors are uniform: all 8 sub-blocks of a block share one scale code and one minimum code. For such a tensor the block scale and minimum can be applied once per 256 weights instead of per sub-block.

## What it does

- **Check and convert, on the GPU, once per tensor.** A kernel checks that every block is uniform. If so, a second kernel writes a copy: the 128 bytes of 4-bit values and the two factors as FP32, 136 bytes per block instead of 144, in groups of 128 rows. The copy decodes to the same values as the file, bit for bit. The first request converts; nothing is converted at load time.
- **Multiply.** One workgroup of 8 waves computes 128 rows by up to 16 columns. Weights and activations are loaded one step ahead; the activations are staged in shared memory. The integer dot products and the rounding of the activations are those of stock's kernel for 3 to 16 columns.
- **Keep the copies safe.** The copies belong to the weight buffer. Writing, clearing or copying into a tensor drops its copy; freeing the buffer frees all. A copy is freed only after the device has finished the kernels that read it. If memory for a copy cannot be had, that tensor stays on stock.

The result differs from stock in rounding only: the scale is applied after the sum over a block, not per sub-block. Called directly, the kernel gives a column the same bits at every number of columns from 1 to 16. With defaults, 1 and 2 columns run in stock's kernel, so that holds from 3 on.

**It needs memory:** the copies are a second set of the converted weights. With target and drafter loaded that was 15.3 GB more GPU memory in our sample (31.5 GiB in use instead of 17.1).

## When it is used

Only if all of this holds; everything else keeps stock's kernels:

- `GGML_HIP_GLIMMER_Q4K` is read as 1 by `atoi`, once per process. So `1` turns it on, and so does `1x`. The chip is of the RDNA 3.5 class (tested on `gfx1151` only),
- a dense `Q4_K` weight tensor with two dimensions, in a weight buffer, not a view, at a 16-byte address, with every block uniform,
- rows of at least 2,048 weights, a multiple of 256,
- at least 2,048 rows (fewer rows were slower than stock when timed alone),
- 3 to 16 columns of activations, F32 result. In the model the activations are F32; the code also takes BF16 activations, which the model does not produce.

In the model that covers, per graph of the target, 313 tensors: FFN gate, up and down, the attention products of 4,096 and 6,656 rows, and the output head. 104 more `Q4_K` products per graph are refused for their shape and stay on stock. 1 and 2 columns stay on stock: the kernel is faster there too, but stock rounds the activations differently, and switching 2 columns on [failed a limit](../../results/2026-12-25-hip-uniform-q4k/README.md#correctness).

| Variable | Default | Meaning |
| --- | --- | --- |
| `GGML_HIP_GLIMMER_Q4K` | unset | A value that `atoi` reads as 1 turns the path on |
| `GGML_HIP_GLIMMER_Q4K_STATS` | unset | `1` prints counters when the backend is freed: tensors converted, bytes, products taken, and refusals by reason |
| `GGML_HIP_GLIMMER_Q4K_MIN_COLS`, `_MAX_COLS` | 3, 16 | Columns taken. Values below 3 are experimental |
| `GGML_HIP_GLIMMER_Q4K_MIN_ROWS`, `_MAX_ROWS` | 2048, none | Rows of the weight tensor |
| `GGML_HIP_GLIMMER_Q4K_MIN_MWEIGHTS` | 0 | Smallest tensor in millions of weights. For measurements |
| `GGML_HIP_GLIMMER_Q4K_MAX_BYTES` | 0, no limit | Budget for all copies |
| `GGML_HIP_GLIMMER_Q4K_RESERVE_BYTES` | 64 MiB | Memory left free when a copy is made, on top of an estimate of the scratch memory that the graph's products need |
| `GGML_HIP_GLIMMER_Q4K_SIMULATE_OOM` | unset | For the tests: every allocation of a copy fails |

The counters count decisions when a graph is built, not its replays.

## Checks

All on rc1, the candidate before the published one, unless rc2 is named. rc2 differs in the check kernel (an atomic write of its flag) and in comments. Its multiply kernels and its converter compile to the same instructions as rc1's.

- **Tests of the series:** the buffer test in three settings, `test-backend-ops` on the uniform cases in four settings (82 of 82 each), the kernel driver. All tests that were run on a candidate passed. The driver's tests on real tensors ran on rc1 only.
- **Single products** against the [limits fixed before](../../reference/hip/tolerances-hip.json): 0 failures in 1,717 scored results. **Only 70 of them ran in the new kernel**: 42 on real FFN tensors and 28 with zero weights. The kernel on random and extreme codes is covered by the driver and by `test-backend-ops`, not by this stage.
- **Whole model:** 1 and 2 rows have the bits of stock. 8, 9, 12 and 16 rows pass. **3 rows fails one limit**, see above.
- **Registered follow-up** on five new code texts, 10,200 tokens: passed at 3, 4, 8, 9 and 16 rows.
- **Variable unset:** not compared instruction by instruction with stock for this series, as it was for 0001. The tests above ran with it unset and passed.

Not checked: see the [results](../../results/2026-12-25-hip-uniform-q4k/README.md#not-covered).

## Limits to know

- A log callback set with `ggml_log_set` must not call back into this backend on the same thread while a graph is computed and the variable is set: no tensor write, clear or copy, and no freeing of any device buffer. The path holds a lock that is not recursive there. The header of 0003 has the full text.
- As in stock, whoever writes weights while a kernel reads them must synchronise that themselves. The lock protects the copies, not the raw weights.
- Two comments in 0003 name "lane i-buffers", and one message of the test in 0004 names "i-kernel". These are working names for the buffer side (0002) and the kernel side (0003). They stay, so that the files are those that were tested.

## Origin and licence

- **0002, 0004:** written for this series against b13489, inside `ggml/src/ggml-cuda/ggml-cuda.cu` and `tests/` of llama.cpp, MIT (Copyright (c) 2023-2026 The ggml authors). No code was taken from other repositories.
- **0003:** written for this series. The roles of the lanes, the layout of the activations and the arithmetic follow `mul_mat_q_few_wmma` in `ggml/src/ggml-cuda/mmq-few.cu` of llama.cpp (MIT). The row-group layout, the uniform check and the idea of one workgroup of 128 rows by 16 columns with staged activations follow `franzmoca/muse-glimmer-gufo-extension` at commit `ac5b641629477d4505e1bc6d734a4f735282b8fb`, files `hip/ggml_gemv.hip.cpp` and `hip/arena.hpp`, MIT, Copyright (c) 2026 Francesco Moca. That repository credits `mrsirg97-rgb/libosmos` (MIT, Copyright (c) 2026 mrsirg97-rgb) for the uniform `Q4_K` idea. Nothing was copied verbatim. The MIT notice of the first is kept in full at the top of `mmq-glimmer-q4k.cu`. We read these sources and did not build or run them.
- **0005:** written for this series.

# The wide kernel (0006 to 0008)

**Off by default, a prototype, measured on one machine on one evening.** It reads prompts 28% faster at 2K tokens (6 reads), 25% at 20K (2 reads) and 18% at 60K (1 read). [Results and limits](../../results/2026-12-25-hip-prompt-reading/README.md).

```bash
GGML_HIP_GLIMMER_Q4K=1 GGML_HIP_FEW_WIDE=1 GGML_HIP_GLIMMER_Q4K_WIDE=1 out/hip/llama-server ...
```

This is the combination we measured. To build it, add 0006 to the command above. **Our build held more:** 0004, 0005, 0007, the driver, the test patches and three extras that are [listed in the results](../../results/2026-12-25-hip-prompt-reading/README.md#setup). The series here without the extras was built and passed the driver's checks (except the known `attn_output` limit) and the dispatch tests. Its wide kernel has the same instructions as the measured one.

## What it does

- **Reads the converted weights of 0003.** No second copy. A tensor that 0003 does not convert stays on stock here too.
- **One workgroup of 8 waves computes 128 rows of weights by 64 columns.** A wave unpacks its weights once and multiplies them with four groups of 16 columns. The kernel for 3 to 16 columns unpacks them for every 16. A tile of 64 by 128 is compiled too (`GGML_HIP_GLIMMER_Q4K_WIDE_TILE=64`); it is about as fast at 512 columns and slower at 32.
- **Same arithmetic as the kernel for 3 to 16 columns:** same rounding of the activations, same order of float operations. In every product tested, a column has the same bits in both.
- **One scratch buffer per context** holds the rounded activations. It is reserved before the graph runs. If memory is short, the products stay on stock.

## When it is used

- `GGML_HIP_GLIMMER_Q4K_WIDE=1` and `GGML_HIP_GLIMMER_Q4K=1`, 17 to 512 columns, and the conditions of the [uniform kernel](#the-uniform-kernel-0002-to-0005) on the weights.
- **Not for weights of 6,656 x 4,096 (6,656 rows of 4,096 weights), the shape of `attn_output`:** with inputs of -1 and +1 its largest error was 1.52 times stock's, above the limit of 1.5 fixed beforehand. Stock multiplies this shape. The kernel for 3 to 16 columns has the same error and still takes it. Patch `0017` adds `GGML_HIP_GLIMMER_Q4K_WIDE_O=1` (off by default) as an accepted exception that opts `O` in at 17 to 32 columns only; above 32 columns it always stays on stock.

| Variable | Default | Meaning |
| --- | --- | --- |
| `GGML_HIP_GLIMMER_Q4K_WIDE` | unset | `1` turns the kernel on |
| `GGML_HIP_GLIMMER_Q4K_WIDE_MIN_COLS`, `_MAX_COLS` | 17, 512 | Narrow the range |
| `GGML_HIP_GLIMMER_Q4K_WIDE_TILE` | 128 | `64` selects the other tile |
| `GGML_HIP_GLIMMER_Q4K_WIDE_SIMULATE_OOM` | unset | For the tests: no memory for the scratch buffer |

## Checks

- **Whole model:** passed the [registered limits](../../reference/wide-prereg/README.md) at 32, 64, 256, 504 and 512 rows. **Mean KL is 1 to 17% above stock's,** so answers can differ. Effects on tasks were not measured.
- **Single products:** 13 of 14 cases pass; `attn_output` failed, see above. Only its largest error is over the limit; guard values are intact and all values finite in every case.
- **Not checked:** product times at 33 to 511 columns, a second machine, a soak test. [Full list](../../results/2026-12-25-hip-prompt-reading/README.md#not-covered).

0006 and 0007 are the measured files, byte for byte. 0008 differs from the driver of the speed measurements only in the reasons it prints and in its description. The single-product checks were run again with it.

# Fusion inside the wide kernel (0009 to 0014)

**Two switches, both off by default. A prototype, measured on one machine in one night with few reads.** On top of the wide kernel, reading gets 3.0% faster at 2K tokens with the first switch and 3.8% with both (6 reads each), and 3.2% and 4.1% at 20K (3 reads each). The logits have the same bytes as without the switches. [Results](../../results/2026-12-26-hip-wide-fusion/README.md).

```bash
GGML_HIP_GLIMMER_Q4K=1 GGML_HIP_FEW_WIDE=1 GGML_HIP_GLIMMER_Q4K_WIDE=1 \
  GGML_HIP_GLIMMER_Q4K_WIDE_FUSE=1 GGML_HIP_GLIMMER_Q4K_WIDE_FUSE_ROUND=1 out/hip/llama-server ...
```

To build it, add 0006, 0009, 0011 and 0013 to the command above. **This set was built, together with the server patches, but not run.** The builds we tested also held the test patches and more, see [published and tested code](../../results/2026-12-26-hip-wide-fusion/README.md#published-and-tested-code).

## What it does

- **0009:** one workgroup multiplies the input with 128 rows of gate *and* 128 rows of up, 32 columns at a time, and writes the SwiGLU of both. The input is rounded once instead of twice, gate and up are not stored, and each value staged in shared memory serves both matrices.
- **0011:** if FFN down is the next node and the only reader of the SwiGLU result, that result is not stored as FP32. The kernel rounds it itself, and down starts from the rounded values.
- **0013:** results that are not stored are safe only as long as nobody else reads them. llama.cpp replays a captured graph when the nodes and their addresses are the same. It did so too when a part of a larger graph had one more reader behind it, and that reader got old data. While the fusion is on, the number of readers is now part of the comparison. With the switch unset, stock's comparison stays.

## When it is used

- The switches of the wide kernel, 17 to 512 columns, and gate and up both converted.
- Gate, up and SwiGLU follow each other, with one common input and no other reader of gate or up. Otherwise the three run one by one, as before.
- 0011 only with the default tile, and only if down is a product that the wide kernel takes.

| Variable | Default | Meaning |
| --- | --- | --- |
| `GGML_HIP_GLIMMER_Q4K_WIDE_FUSE` | unset | `1` turns the fused kernel on |
| `GGML_HIP_GLIMMER_Q4K_WIDE_FUSE_ROUND` | unset | `1` lets it round its result for down. The scratch buffer of the target is then 23 MB instead of 11.5 (calculated) |
| `GGML_HIP_GLIMMER_Q4K_WIDE_FUSE_TILE` | 2 | `1`: 64 rows of each matrix by 64 columns. About as fast at 512 columns |
| `GGML_HIP_GLIMMER_Q4K_WIDE_FUSE_MIN_COLS`, `_MAX_COLS` | 17, 512 | Narrow the range |

The first fused product is logged as a warning, so that the server's log shows that a switch works.

## Checks

- **Same bits:** 1,664 small results, 84 cases with real weights and the logits of the whole model at seven row counts equal those of the separate products. So do 416 small and 42 real cases of the rounded bytes. What the [wide kernel](#the-wide-kernel-0006-to-0008) loses in accuracy against stock therefore stays the same.
- **Dispatch:** all cases right in twelve settings, among them a second reader, a result that is an output, weights that are not converted, and no scratch memory.
- **Not checked:** a full test, prompts of 60K, whole-model logits on the build with 0013, a stock fusion in the same replay situation. [Full list](../../results/2026-12-26-hip-wide-fusion/README.md#not-covered).

# Grouped attention (0015 to 0016)

**Off by default (`GGML_HIP_FATTN_GQA16=1`), prototype, measured on one machine (Gorgon Halo, Radeon 8065S).** At 40,000 tokens per slot, whole target steps save 6.8 ms at 1 x 16 rows (84.0 to 77.3 ms), 11.7 ms at 4 x 4 rows (96.6 to 84.9 ms), 14.6 ms at 4 x 8 rows (113.3 to 98.6 ms), and 124 ms (12%) on a 512-row reading batch. **The step gain is from 40K tokens; gains are smaller at shorter contexts.** [Results](../../results/2026-12-26-hip-grouped-attention/README.md).

## What it does

- **16 grouped Q heads per K/V head:** Muse Glimmer 1.5 has 32 Q heads and 2 K/V heads (16:1). Stock llama.cpp groups at most 8 Q heads in a 64-column tile, reading K and V two to four times per slot. `0015` adds 64-, 128- and 256-column tiles covering 4, 8 and 16 rows of all 16 heads (`fattn-mma-f16-gqa16.cu`).
- **Own K/V loop:** prefetches the next K, V and mask tiles while computing the current one, applies the mask only where needed, transposes V once per tile, and computes softmax weights with subtract-max, scale, then `exp2`. Uses 192 VGPRs with 704, 532 and 312 bytes of scratch per lane for the 64-, 128- and 256-column tiles.
- **Not bit-equal to stock:** the order of sums inside a tile is unchanged, but split-K cuts depend on tile count.

## When it is used

- `GGML_HIP_FATTN_GQA16=1`, HIP on `gfx11` (RDNA 3 / 3.5; non-RDNA3 targets compile stubs), head size 128, a multiple of 16 Q heads per K/V head, at least 2 rows per slot, aligned Q/K/V/mask views with full mask coverage and matching V extents.
- Single-row steps, the drafter (4:1), ALiBi, softcap, head-specific or absent masks, and non-matching views stay on stock.
- `GGML_HIP_FATTN_TILE=64|128|256` forces one tile size for testing only.

## Checks and dependencies

- **Whole-model logits (final build):** passes frozen limits at 4, 16, 32 and 512 rows, **with 32 rows at 91% of the mean KL limit (`4.64e-4` of `5.08e-4`) and 93% of p99 (`0.00594` of `0.00641`)**.
- **Slot isolation and FP64:** 33 of 33 wrapped-window gap checks match stock's split pieces; 0 repeat, masked-cell or cross-stream bit changes across 120 FP64 cases; switch off produces identical device code for all 673 functions of the changed files.
- **Applies:** `0015` applies alone on b13489 or after `0001` to `0014`. `0016` needs `0001` to `0008` and [`patches/server/0004`](../server/README.md) before it, for its `tests/CMakeLists.txt` context. To apply everything: `0001` to `0014`, then all server patches, then `0015` onward.

# Column groups (0017 to 0018)

**Both switches off by default, prototype, measured on one machine (Gorgon Halo, Radeon 8065S).** Cuts a 32-row step at 40,964 tokens per slot by 5.31 ms (139.99 to 134.69 ms, -3.8%) with `GGML_HIP_GLIMMER_STEP_GROUPS=1`, and by another 3.41 ms (to 131.28 ms, -6.2% total) with `GGML_HIP_GLIMMER_Q4K_WIDE_O=1`. 16-row steps are unchanged. [Results](../../results/2026-12-26-hip-column-groups/README.md).

## What it does

- **`GGML_HIP_GLIMMER_STEP_GROUPS=1` (`mm.cu`, no new kernel):** dispatches products of 17 to 32 columns whose weights the 16-column kernels handle well (`Q4_K` with at most 1,024 rows — K, V and small drafter matrices — and `BF16` drafter products) in groups of 16 columns in one launch, broadcasting the weight matrix across groups. The wide kernel and fusions run first; column groups take only what they refuse.
- **`GGML_HIP_GLIMMER_Q4K_WIDE_O=1` (`mmq-glimmer-q4k-wide.cu`, accepted exception, off by default):** opts the `6,656 x 4,096` attention output projection `O` (target and drafter) into the wide kernel **at 17 to 32 columns only**. The recorded single-matrix miss (`1.52` against the `1.5` limit in [the wide kernel](#the-wide-kernel-0006-to-0008)) stands; this switch is an explicit opt-in exception for 17 to 32 columns. Above 32 columns `O` stays on stock. It acts only with `GGML_HIP_GLIMMER_Q4K=1` and `GGML_HIP_GLIMMER_Q4K_WIDE=1`.

## When it is used

- `gfx1151` only, dense 2D F32 inputs and outputs, 17 to 32 columns (default; `_MAX_COLS` up to 64).
- `Q4_K` with at most 1,024 rows (`_MAX_ROWS`), or `BF16` with rows a multiple of 8 bytes apart, weights 4-byte aligned, and activations 8-byte aligned (`_TYPES=3` for both, `1` Q4_K only, `2` BF16 only; `_CALLS=1` uses separate launches per group).
- Misaligned or padded views and all other shapes stay on stock.

## Checks and dependencies

- **Unit test (`0018`, `test-glimmer-step-groups`):** passes all 5 settings on the final build (69 cases each, 0 failures): 30/30 required shapes bit-exact against 16-column products (50/50 at 64 max columns) and 9/9 misaligned/padded BF16 views refused.
- **Whole-model logits:** passes frozen 32-row limits with groups alone (`73` flips, mean KL `0.000446`, p99 `0.00527`) and with groups + `O` + all switches on the final build (`60` flips, mean KL `0.000414`, p99 `0.00473`).
- **Applies:** `0017` and `0018` apply cleanly on top of `patches/hip/` `0001` to `0014` (`0017` modifies `mmq-glimmer-q4k-wide.cu` from `0006`). They need no server patches, and not `0015` or `0016`.
- **Origin and licence:** written for these patches against b13489 inside `ggml/src/ggml-cuda/` and `tests/`, MIT (Copyright (c) 2023-2026 The ggml authors). No code was taken from other repositories.

# Packing weights in place (0019 to 0021)

**Off by default (`GGML_HIP_GLIMMER_Q4K_INPLACE=1`), prototype, measured on two machines (memory, alignment, short replay, and public-series checks on Gorgon Halo, Radeon 8065S, 192 GB; 25-run comparison per machine on both Radeon 8060S and 8065S).** Cuts steady GPU memory by **13.6 GiB** (`33.39` to `19.77 GiB` with `--mmproj`; `31.58` to `18.22 GiB` without) with **bit-for-bit identical FP32 logits in 22 of 22 checks**, while missing our +0.5% speed target in short replay (**+0.7% to +1.9%** total time) and running at **2.36 tok/s without a drafter (6.1x slower than stock HIP)**. Attention output `O` (57 tensors, 0.77 GiB) stays doubled by default. [Results](../../results/2026-12-26-hip-pack-in-place/README.md).

## What it does

- **Reversible 4-plane in-place layout (142 of 144 bytes/block):** packs each eligible uniform Q4_K weight tensor inside its own uploaded GPU slot: the existing 128-byte `qs` and 8-byte `(S, B)` planes stay identical so the three fast kernels (`0003`, `0006`, `0009`/`0011`) compile to the same machine code (`164/166` code objects unchanged), followed by two real-row-only planes holding the raw 4-byte `(d, dmin)` and 2-byte `(sc, mn)` codes.
- **64 KiB internal alignment:** an 8-round randomized place diagnostic showed `+128 B` alignment inside a large buffer lost 1.5% to 2.1% at 16 rows while `>= 4 KiB` eliminated the loss; `64 KiB` fits all 339 tensors with zero extra memory.
- **Verify before overwrite, pack head first:** every block of the temporary packed copy is checked on GPU against all 144 original bytes before overwriting the slot (a failing tensor stays canonical). The output head is packed first so its temporary is freed before doubled `O` copies and scratch allocate (`+0.57 GiB` peak above steady during first-request pack).
- **On-demand row-sliced rebuild:** 1- and 2-row products and refused stock fallbacks rebuild canonical Q4_K bytes into a per-context scratch buffer (up to 143 MiB; halves down to one row on OOM) on the same stream, using row slicing for tensors larger than the scratch (e.g. the 756.5 MiB output head).
- **Three hard stops and full lifecycle safety:**
  1. **Hard Stop 1 (graph prepare, Pass 2.5):** aborts if any non-`MUL_MAT`, non-`src[0]`, view, or mismatched-key read overlaps an in-place packed range.
  2. **Hard Stop 2 (stock kernel entry):** asserts in `mmvq`, `mmq`, `mmq-few`, `cublas`, `getrows`, and `convert` abort even if Hard Stop 1 is bypassed.
  3. **Hard Stop 3 (buffer/async host paths):** restores canonical bytes before host reads/copies and partial or strided-2D writes with gaps (`stride_tensor != size`, sync and async), drops entries on full overwrite/clear/free, and bumps the device graph epoch so captured HIP graphs recapture cleanly.
- **Attention output `O` stays doubled (`0.77 GiB`):** `4,096 x 6,656` (52 target + 5 drafter = 57 tensors) keeps doubled copies unless `GGML_HIP_GLIMMER_Q4K_INPLACE_O=1` is set (untested on 2K/20K prompt timings).
- **No-drafter startup warning (`0020`):** `llama-server` logs a warning (`about 6x slower`) if `GGML_HIP_GLIMMER_Q4K_INPLACE=1` is set without a draft model, because single-row decode rebuilds 256 tensors per step (**2.36 tok/s**, `424.5 ms/tok`, measured **6.1x slower than stock HIP** at `14.37 tok/s` and `6.1x` slower than packing off at `14.35 tok/s`). A packed 1/2-row kernel comes later.

| Variable | Default | Meaning |
| --- | --- | --- |
| `GGML_HIP_GLIMMER_Q4K_INPLACE` | unset | `1` (with `GGML_HIP_GLIMMER_Q4K=1`) packs eligible uniform Q4_K weights in place |
| `GGML_HIP_GLIMMER_Q4K_INPLACE_O` | unset | `1` also packs the 57 attention output `O` tensors in place (deferred; default keeps `O` doubled) |

## Checks, speed caveat, and dependencies

- **Memory (50 ms DRM polling, 1 slot, ctx 32,768):** steady GTT `33.39 -> 19.77 GiB` with `--mmproj` (**13.62 GiB saved**; `31.58 -> 18.22 GiB` without, **13.37 GiB**), first-pack peak `33.39 -> 20.34 GiB` (**13.05 GiB lower**), wake peak `33.43 -> 20.39 GiB` (**13.04 GiB lower**), packed copy pool `14.26 -> 0.77 GiB` + at most `143 MiB` scratch. Compared with the doubled copies of the packed kernels, not with stock: after the first request the server holds 0.9 GiB more than right after loading (`18.88` to `19.77 GiB`).
- **Correctness:** 340/340 CPU round-trip (`117,827,840` blocks), 339/339 GPU pack + readback SHA-256 equal to GGUF files (`282` in place, `57` doubled `O`), **22/22 whole-model FP32 logits bit-for-bit equal** to unset across 1 slot, 4 slots, and a second shared context (`1, 2, 3, 16, 17, 32, 33, 512` rows), all `test-glimmer-q4k --mode inplace` and hard-stop abort tests pass (including the five review fixes: sync/async full-span 2D gap writes, read-lock race, failed insert restore+abort, `ne[0] % 512 == 0` guard, OOM scratch halving).
- **Short replay speed (+0.5% limit missed):** four agents **+1.9%** mean over both pairs (`149.49 -> 152.34 s`, first pair `+2.5%` with a cold off run; warm runs `+0.67%` to `+1.37%`), one agent **+0.9%** (`153.95 -> 155.30 s`, one run each). Warm writing steps are flat (`-0.30%` to `+0.04%`); the extra time is `+0.42–0.44 s` one-time first-step pack+verify, `+0.56–0.82 s` from 24–33 one-row `head` rebuilds at prompt ends (~23–28 ms each in the current uncoalesced rebuild kernel), and `~0.16 ms/graph` in Hard Stop 1's scan. **First answers are slower:** in the memory test the first prompt after a load or wake took 0.43 s longer to read, and writing the first 32 to 48 tokens took 0.07 to 0.46 s longer (`466 -> 629`, `843 -> 914`, `550 -> 1,013 ms`; one run each, the second part not traced).
- **Measured and published code:** the 25 runs per machine (50 runs total across Radeon 8060S and 8065S; `inplace_total=282` and `Hard Stop=0` in all 20 runs of this build, peak GPU memory `27 GiB` vs `26 GiB` stock HIP and `28 GiB` stock Vulkan, `200/200` tasks passed) used our own combined build, whose runtime files are the same as those of the public series, apart from the warning text named below. The exact combined 45-patch public series (tree `a70d6e2fb0b8`) was built and passed all CPU tests, `166/166` matching `gfx1151` code objects, `test-glimmer-q4k --mode inplace` (default and `INPLACE_O=1`) and `--expect-disabled`, `22/22` exact FP32 logits, a 4-writer `AUDIT=1` check (`inplace_total=282`, 0 Hard Stops), and the no-drafter timing (`2.36` vs `14.37 tok/s`, `6.1x` slower). After that check, `0020` updated only the warning string from `"~3x slower"` to `"about 6x slower"` (tree `a5d6879b83de`, 1-line string diff, not built again). HIP patches without the server patches were not built alone.
- **Applies:** `0019` requires `patches/hip/` `0001` to `0014` and `0017` (`mm.cu` context); `0020` applies cleanly alone on `b13489` or with any server/HIP patches; `0021` requires `0001` to `0014`, `0017` and `0019`. Together `0019` to `0021` apply cleanly after `0001` to `0014` + `0017` to `0018` (with or without `0015`) and after the full combined HIP + server series; they need no server patches and not `0015` or `0016`.
- **Origin and licence:** written for these patches against b13489 inside `ggml/src/ggml-cuda/`, `tools/server/` and `tests/`, MIT (Copyright (c) 2023-2026 The ggml authors). No code was taken from other repositories.

# The fusion (`fuse-glu/`)

**Off by default, a prototype, measured on one machine on one evening.** It saves 28.5 ms per 512 tokens at 2K (2.6%, three pairs) and 33.3 ms at 20K (2.9%, one pair), with the bits of stock in all 50 comparisons. [Results](../../results/2026-12-25-hip-prompt-reading/README.md#fusion).

- **What it does.** llama.cpp has a kernel that computes gate and up in one tile and writes their SwiGLU. It is limited to NVIDIA because the write-back relies on how the accumulators are laid out. The 256-bit matrix instructions of RDNA 3 have a layout that fits. The patch opens the kernel there with `GGML_HIP_FUSE_GLU=1`.
- **When it is used.** Dense `Q4_K` gate and up with FP32 results, more than 16 columns. It needs no converted weights. Products that a kernel of 0003 takes are never fused.
- **It does not add to the wide kernel.** That kernel replaces the products that the fusion speeds up, and has [its own fusion](#fusion-inside-the-wide-kernel-0009-to-0014). The two series were not built together, and their test patches conflict in `tests/CMakeLists.txt`.
- **No room left:** the fused kernel uses 255 of 256 vector registers at 128 columns, without spills.
- The first fused product is logged as a warning, so that the server's log shows that the switch works.
- Both files are the measured ones, byte for byte.

## Origin and licence of 0006 to 0014 and `fuse-glu/`

Written for these patches against b13489, inside llama.cpp, MIT (Copyright (c) 2023-2026 The ggml authors). The wide kernel follows the kernel in 0003, whose [origin](#origin-and-licence-1) holds for it too. The rounding in 0011 is copied from `quantize_mmq_few_store` in `ggml/src/ggml-cuda/quantize.cu` of llama.cpp b13489. The fusion in `fuse-glu/` uses llama.cpp's own fused kernel. No code was taken from other repositories.
