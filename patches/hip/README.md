# HIP: Q4_K products with 3 to 16 activation columns (experiments)

**Tested only with quick samples on one machine.** Nothing here has had a full test. All figures are in the results: [small patch](../../results/2026-12-25-hip-small-patch/README.md), [uniform kernel](../../results/2026-12-25-hip-uniform-q4k/README.md).

A series for llama.cpp b13489 (`b4db4ebf88c515e9d525c4065748741e0912e829`), HIP backend. A speculative decoder with a drafter produces products with 3 to 16 columns at every step. Everything is off by default: with no variable set, the code paths of stock run.

| Patch | Purpose | Switch |
| --- | --- | --- |
| `0001-hip-few-row-q4k-load-ahead.patch` | The small patch: a second version of `mul_mat_q_few_wmma` for `Q4_K` weights. Weights stay as in the file | `GGML_HIP_FEW_WIDE=1` |
| `0002-hip-uniform-q4k-weight-buffers.patch` | Buffer side of the uniform kernel: a table of converted copies per weight buffer, their lifetime, a memory budget, and the dispatch | `GGML_HIP_GLIMMER_Q4K=1` |
| `0003-hip-uniform-q4k-kernel.patch` | The uniform kernel: check, converter and multiply kernel for `Q4_K` tensors whose blocks have one scale and one minimum | same |
| `0004-tests-uniform-q4k-weight-buffers.patch` | Tests of the buffer side, and uniform cases for `test-backend-ops` | test only |
| `0005-tests-uniform-q4k-kernel-driver.patch` | A driver that checks and times the kernel alone | test only |

The patches apply in this order. 0001 stands alone. 0002 does not build without 0003. `SHA256SUMS` lists the files. 0002 to 0005 are the files of the release candidate that was tested last (called rc2 in the results), byte for byte; together with 0001 they give its source tree. To build, add them to the command in [`packaging/hip/`](../../packaging/hip/README.md):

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
