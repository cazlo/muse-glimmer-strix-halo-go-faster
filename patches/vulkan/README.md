# Vulkan: Q4_K products with 9 to 17 activation columns (prototype)

Patches for llama.cpp b13489 (`b4db4ebf88c515e9d525c4065748741e0912e829`), Vulkan backend. They speed up
matrix products with 9 to 17 columns of activations, which a speculative decoder with a drafter produces at
every step. Everything is off by default: with no variable set, the build chooses paths as b13489 does.

Measured on one machine only: Gorgon Halo, Radeon 8065S, 192 GB, Mesa RADV 26.3.2.

## Patches

Apply in name order. `SHA256SUMS` lists the files.

| Patch | Purpose | Switch |
| --- | --- | --- |
| `0001-vulkan-mmv-wide.patch` | Mat-vec shaders for up to 17 columns | `GGML_VK_MMV_WIDE=N[:R]` |
| `0002-vulkan-mmv-split.patch` | Mat-vec shader in groups of eight columns over tiles of weight rows | `GGML_VK_MMV_SPLIT=N[:T]` |
| `0003-vulkan-q4k-wide16.patch` | New Q4_K shader with one weight row per invocation; one switch that picks the path per product | `GGML_VK_Q4K_WIDE16=1` |
| `0004-tests-time-cycled-mul-mat.patch` | Test only: `test-backend-ops perf` over many weight matrices | `perf -o MUL_MAT -p mats=` |
| `0005-tests-uniform-q4k-blocks.patch` | Test only: test weights with one scale and one minimum per Q4_K block | `TEST_MUL_MAT_UNIFORM=1` or `=N` |
| `0006-debug-vulkan-log-mul-mat-pipelines.patch` | Debug only: prints what each distinct product runs | `GGML_VK_LOG_MUL_MAT=1` |

0001 to 0003 are the series. 0003 needs 0001 and 0002. 0004 to 0006 are not needed to use it: 0005 needs
0004, and 0006 goes on top of 0003 because it names the paths 0002 and 0003 add.

## The switch

`GGML_VK_Q4K_WIDE16=1` is the one setting to use. For products with 9 to 17 columns of F32 activations it
sends

- Q4_K weights to the new shader `mul_mat_q4k_wide.comp`,
- Q4_K weights with fewer than 2048 weight rows, or with rows of more than 24576 weights, to the mat-vec
  shader in groups of eight columns,
- BF16 weights to the same column groups.

Unset or `0`: the path choice of b13489. A value in another form is refused with a warning. Fields for
experiments: `:sN` subgroups per workgroup (1, 2, 4 or 8; default 4), `:rN` fewest weight rows for the
shader, `:kN` longest weight row for the shader (0 = any).

When the backend is freed it prints on stderr how many products ran in the shader, how many went to the
column groups and how many were left to the stock choice.

`GGML_VK_MMV_WIDE` and `GGML_VK_MMV_SPLIT` remain as separate experiments. They are not needed with the
switch. Where `GGML_VK_MMV_WIDE` raises the mat-vec limit above eight columns, the switch stands back.

## What it needs

Full subgroups of exactly 64 invocations (subgroup size control), the signed 4x8-bit integer dot product
enabled on the device, workgroups of 512 invocations and 34816 bytes of shared memory. On a device without
these the switch changes nothing and says so in the log.

## What it touches

- Only `GGML_OP_MUL_MAT` with Q4_K or BF16 weights, F32 activations and F32 result, 9 to 17 activation
  columns, no batch dimensions, contiguous tensors at aligned buffer offsets, not fused with a following
  operation. Q4_K rows must be a multiple of 256 weights.
- For Q4_K the activations are quantized to Q8_1, as the stock mat-vec path does for up to eight columns.
  The integer dot products are exact; the order of the float sums differs from the stock shaders, so
  results differ from b13489 in the last bits.
- BF16 products in column groups keep F32 activations. The stock matmul shader rounds the activations to
  BF16 from nine columns on, so here the results differ from b13489 by more than rounding order, towards
  the exact product.

## What it does not touch

- Products with 1 to 8 or with 18 and more columns.
- Other weight types (Q4_0, Q5_K, Q6_K, Q8_0, F16, F32, IQ, FP8 and the rest), `MUL_MAT_ID`, batched
  products, fused products.
- Q4_K products when `GGML_VK_DISABLE_MMVQ` is set.
- Any device that does not meet the needs above.
- Model files, sampling, the server, other backends.

## Checks

On the machine above, single products compared with b13489 (85 cases of Q4_K and BF16 weights in the
shapes of a 30B model and its drafter, 1 to 17 columns, 1,445 results). Build: the six patches on b13489,
source tree `f2829c68bc24193e7b1bdcdad5d01f539ed231a1`, no compiler warnings.

- No variable set: all 1,445 results are bit-identical to b13489, and every product takes the pipeline it
  takes in b13489.
- `GGML_VK_Q4K_WIDE16=1`: 216 products ran in the shader, 414 Q4_K and 153 BF16 products in column groups,
  none was left to the stock choice. Results with 1 to 8 columns are bit-identical to b13489. All 612 Q4_K
  results with 9 to 17 columns are within the error limits calibrated on b13489 (largest 0.33 of the
  limit).
- The 153 BF16 results with 9 to 17 columns are bit-identical to the same columns computed in groups of at
  most eight. They exceed a limit that was calibrated on the stock matmul shader, which rounds the
  activations to BF16; against the exact product they are closer than b13489. For the prototype they are
  therefore judged by the limits for the mat-vec shaders, whose path they now take, and they pass
  ([details](../../docs/design/muse-glimmer-1.5-gfx1151.md#8-numerics-and-correctness)).
- The shader as the driver receives it (SPIR-V, 23,772 bytes, sha256
  `893d2826441e72bef5ec92aa269280d201e617b31d0612d6443f5f2f426838c4`) compiles to 5,593 instructions for
  16 columns.
- Speed: this build takes 97.6 ms per step at 9 rows and 106.5 ms at 16 rows with short prompts, b13489
  264.9 and 268.7 ms. The speed on 21 prompts was measured on an earlier build with the same shader, byte
  for byte, and the same path choice. All figures are in the
  [results](../../results/2026-12-25-vulkan-prototype/README.md).

Not checked: other GPUs and drivers; tensors larger than `maxStorageBufferRange` (refused, untested);
`GGML_VK_DISABLE_MMVQ` and weight offsets that are not a multiple of 16 bytes (refused, untested);
17 columns inside a running server (single products only).

## Origin and licences

llama.cpp b13489 is MIT (`LICENSE` in its tree, Copyright (c) 2023-2026 The ggml authors). Every patch
carries its own origin note in its header.

- 0001 adapts a constant and three array sizes from halo-box/strix-llama.cpp, commit
  `0d74e79f9a7c06806e15ae029ca9e3b841b21031`, MIT; paths, lines and the licence text are in the header.
- 0002 was written against b13489. Its header names two MIT repositories that split columns in a similar
  way; no code was taken from them.
- 0003 was written against b13489. The shader uses the buffer layouts `block_q4_K_packed128` and
  `block_q8_1_x4_packed128` of `vulkan-shaders/types.glsl` and the code layout that `get_scale_min_k4` in
  `ggml/src/ggml-quants.c` decodes, both from b13489. No code was taken from other repositories.
- 0004 to 0006 were written against b13489.

The patches change MIT-licensed files only. Nothing under another licence was used.
