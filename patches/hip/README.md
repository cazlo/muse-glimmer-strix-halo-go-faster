# HIP: Q4_K products with 3 to 16 activation columns (experiment)

**Tested only with quick samples from one session on one machine: three code prompts, one pass.** A full test is open. All figures are in the [results](../../results/2026-12-25-hip-small-patch/README.md).

One patch for llama.cpp b13489 (`b4db4ebf88c515e9d525c4065748741e0912e829`), HIP backend. A speculative decoder with a drafter produces products with 3 to 16 columns at every step. Stock already has a kernel for them; the patch adds a version that loads its data earlier. It is off by default.

| Patch | Purpose | Switch |
| --- | --- | --- |
| `0001-hip-few-row-q4k-load-ahead.patch` | Second version of `mul_mat_q_few_wmma` for `Q4_K` weights | `GGML_HIP_FEW_WIDE=1` |

`SHA256SUMS` lists the file. To build it, add it to the command in [`packaging/hip/`](../../packaging/hip/README.md):

```bash
packaging/hip/build.sh --out out/hip --jobs 20 --patch patches/hip/0001-hip-few-row-q4k-load-ahead.patch
GGML_HIP_FEW_WIDE=1 out/hip/llama-server ...   # then the options of that README, 15 drafts
```

Our build also had the three test patches named there. The command without them is untested. Read about the [hang](../../packaging/hip/README.md) before running HIP on this chip.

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
