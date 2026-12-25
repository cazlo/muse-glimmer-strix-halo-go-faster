# Muse Glimmer 1.5 30B on gfx1151

Status: design, 2026-12-24. No kernel has been written. This replaces an earlier research draft; what changed is in [corrections](../corrections.md).

Every number is marked **measured** (by this project), **reported** (by the cited project) or **projected** (calculated here). Sizes are decimal: 1 GB = 10^9 bytes.

## 1. Summary

- Without a drafter, stock Vulkan is already near the memory limit: 14.7 tok/s, about 219 GB/s of weights (section 4). A new kernel can gain little there.
- With a drafter, speed is tokens per step divided by time per step. Tokens per step keep rising up to 15 drafts on code (measured). Time per step jumps 2.7 times between 8 and 10 rows on stock Vulkan b13489 (measured). That jump is what stands in the way.
- **The goal: one 16-row step that costs about what an 8-row step costs today**, that is at most 110 ms from draft to draft at a short context. It applies to both tracks of the project: Vulkan first, then HIP. A kernel on Strix Halo already verifies 16 rows in 70 ms (reported [[17]](../references.md#r17)), so the chip can do it.
- llama.cpp merged a change for this kind of jump 19 builds after the one we measured (section 5). Measuring it comes before writing any Vulkan code.

## 2. The model

### Target

| Item | Value | Source |
| --- | --- | --- |
| Layers | 52: 13 global ones (3, 7, ..., 51, counted from 0), 39 with a sliding window of 2,048 | [[2]](../references.md#r2) |
| Width | hidden 6,656; FFN 19,968 (SwiGLU); vocabulary 202,048; up to 1,048,576 positions | [[2]](../references.md#r2) |
| Attention | 32 query heads, 2 key/value heads, 128 per head | [[2]](../references.md#r2) |
| Matrices per layer, output x input | Q, gate: 4,096 x 6,656. K, V: 256 x 6,656. O: 6,656 x 4,096. FFN gate, up: 19,968 x 6,656. FFN down: 6,656 x 19,968 | [[2]](../references.md#r2) |
| Matrix weights read per pass | 26,508,558,336, including the output head, without the embedding | computed from the shapes |
| Rotary positions | theta 500,000 on sliding layers only; global layers use none | [[2]](../references.md#r2) [[5]](../references.md#r5) |
| Q and K | RMS norm without weights, before the rotation; then Q only is multiplied by 3.87 | [[5]](../references.md#r5) |
| Output gate | attention output times sigmoid(gate), before O | [[5]](../references.md#r5) |
| Layer norms | four per layer, weight applied as 1 + w; eps 1e-5, and 1e-8 for the two post-norms | [[5]](../references.md#r5) |
| Logits | `20 * tanh(0.196116 * x / 20)` | [[5]](../references.md#r5) |

In the GGUF, 3.87 is stored as a Q-norm weight and the `1 +` is already added to the norm weights [[8]](../references.md#r8). A kernel fed from the GGUF must not apply either twice. Q and K rows of the target's GGUF are in interleaved rotary order, while the INT4 safetensors and both drafter files use half-split order. Mixing them up gives correct replies but poor drafts (reported [[18]](../references.md#r18), E28).

### Weights

Meta trained the INT4 version with the rounding it ships with: 4-bit codes in groups of 256, each with a 16-bit scale and a 16-bit fractional offset, so a weight is `(q + offset) * scale` [[2]](../references.md#r2).

| Format | Bytes per 256 weights | Read per target pass |
| --- | ---: | ---: |
| INT4 safetensors (`fractional_q4`) | 132 | 13.67 GB |
| Meta's GGUF (`Q4_K`) | 144 | 14.91 GB |
| NVFP4 | 144 | 14.91 GB |

The GGUF repeats one scale and one offset eight times per block. glimmer-turbo stores the same values in 133 bytes [[21]](../references.md#r21) and Gufo in 136 [[18]](../references.md#r18), both after checking every block. Rounding the two products to FP16 is not exact: FP16 holds 91% of the scales and 4% of the minimums (reported for Unsloth's `UD-Q4_K_XL`, [[18]](../references.md#r18), E27).

The GGUF is not bit-identical to the safetensors: codes and scales are kept, offsets are re-encoded, and 96.5% of sampled target weights are equal after rounding to BF16 (reported [[19]](../references.md#r19)). Whether that changes answers has not been measured.

Two more parts of Meta's recipe matter for numerics: activations entering each matrix are rounded to INT8 per token, and keys and values of the 13 global layers are rounded to 4 bits in groups of 32. The sliding layers keep BF16 [[2]](../references.md#r2).

The weights are Apache-2.0 and come with a usage policy [[4]](../references.md#r4).

### Drafter

A separate five-layer DFlash-2 model proposes up to 15 tokens in one pass [[3]](../references.md#r3) [[6]](../references.md#r6).

- 8 key/value heads, a 2,048 window on every layer, learned Q and K norms, no output gate [[3]](../references.md#r3).
- It reads the target's hidden state at the **output** of layers 1, 13, 25, 37 and 49. The GGUF numbers the same points as inputs of 2, 14, 26, 38 and 50 [[8]](../references.md#r8).
- It has no output head of its own and uses the target's [[3]](../references.md#r3).
- A selector of rank 256 scores transitions between the 16 best candidates of neighbouring positions [[6]](../references.md#r6). llama.cpp walks one chain through them, greedy or sampled. It has no tree verification at b13489 or b13709 [[9]](../references.md#r9).

## 3. Measurements on Gorgon Halo

<a id="measurements"></a>All **measured** by this project on 2026-12-24.

**Setup:** Framework Desktop, Ryzen AI Max+ PRO 495, Radeon 8065S (40 CUs), 192 GB LPDDR5X, Fedora 45, Linux 7.3.10, Mesa 26.3.2 RADV, llama.cpp b13489 Vulkan, `tuned` profile "balanced", no extra boot parameters. Meta's GGUF at revision `916bf4e6`: target, DFlash drafter, and `mmproj` in the baseline runs. One request at a time.

### Draft length

Temperature 0, seed 1, 16,384 tokens of context, short prompts, low reasoning effort, one run per setting. The code prompt asks for a tic-tac-toe game in one HTML file, up to 1,500 tokens. N drafts are verified in N + 1 rows.

| Drafts, at most | Rows | ms per step | Tokens per step | tok/s, code | Drafts accepted |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0, no drafter | 1 | 68 | 1 | 14.7 | |
| 3 (default) | 4 | 89 | 3.7 | 41.7 | |
| 5 | 6 | 101 | 5.19 | 51.3 | 84% |
| 7 | 8 | 108 | 6.44 | **59.8** | 78% |
| 9 | 10 | 291 | 7.46 | 25.6 | 72% |
| 11 | 12 | 288 | 8.47 | 29.4 | 69% |
| 15 | 16 | 292 | 9.68 | 33.1 | 58% |

- Between 8 and 10 rows a step gets 2.7 times slower, then stays flat to 16 rows. Nine rows were not run.
- A prose prompt gave the same step times and 25.6, 38.7, 23.3, 10.2, 9.2 and 8.9 tok/s. That is one noisy run per setting, cut off at 700 tokens, and up to 9 drafts it contained only reasoning. No conclusion about prose follows from it.
- This is one coding prompt. It is easier to draft than most text.

### Baseline with the default of 3 drafts

Default sampling and single runs unless noted.

| Test | Result |
| --- | --- |
| No drafter | 14.7 tok/s |
| One coding answer | reasoning 30.9 tok/s at 59% of drafts accepted; code 42.4 tok/s at 96% |
| Three whole coding tasks, 9,500 to 9,900 tokens each | 34.6, 32.2 and 30.9 tok/s |
| Fixed sampling, 2K context, three runs | 31.3, 31.8 and 32.4 tok/s |
| The same prompt with default sampling, two runs | 30.0 and 39.5 tok/s |
| Prompt reading | 372 tok/s at 2K, 351 at 26K, 324 at 53K, 279 at 108K |
| Writing at 108K context | 25.1 tok/s |
| GPU memory with drafter and vision | about 23 GiB at 262K context, 26 GiB at 512K |

The spread between 30.0 and 39.5 on one prompt is why comparisons here use fixed sampling.

## 4. Performance model

`tok/s = tokens per step / seconds per step`

**One row is limited by memory.** 14.7 tok/s is 68.0 ms per token. For 14.91 GB of weights that is 219 GB/s, 80% of the theoretical 273 GB/s. The best measured read rate on a Radeon 8060S is 238 to 240 of 256 GB/s, about 94% (reported [[36]](../references.md#r36)). At 242 GB/s the compact 13.67 GB would give 17.7 tok/s (projected). That is the most a better kernel can do without a drafter: about 20%.

**More rows can be nearly free.** The weights are read once for all rows. Forward times of the Gufo extension at a depth of 2,048 on a Radeon 8060S (reported):

| Rows | 1 | 4 | 8 | 12 | 16 | 17 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms, Meta's INT4 | 66.9 | 67.6 | 68.4 | 69.4 | 70.4 | 84.3 | 86.1 |

Rows 1 to 16 are from [[17]](../references.md#r17); 17 and 32 from experiment E25 in [[18]](../references.md#r18). So 16 rows cost 5% more than one, and 32 cost 29% more. Before a dedicated kernel, the same engine needed 139 to 144 ms for 16 rows and 76 to 78 ms for 8 (E8), a jump much like ours.

**The drafter is not free.** With Meta's GGUF a draft reads about 2.29 GB, including 0.76 GB for the target's output head, and refilling its context about 0.16 GB. This is a count of tensor sizes from the GGUF header, not a measurement. At 219 GB/s it is about 11 ms (projected). Gufo reports 11.4 ms per draft on a Radeon 8060S [[17]](../references.md#r17).

**What the goal is worth.** On the one coding prompt above, with the measured 9.68 tokens per step at 15 drafts:

| Step at 16 rows | tok/s | Against 59.8 today |
| ---: | ---: | ---: |
| 292 ms (measured, b13489) | 33.1 | -45% |
| 162 ms (projected) | 59.8 | break-even |
| 147 ms (projected) | 65.8 | +10% |
| 110 ms (projected) | 88 | +47% |

Text that is harder to draft gains less. With 7 drafts instead of 15 the drafter's extra guesses are lost, so the best draft length depends on both the text and the step time. An independent test on an NVIDIA DGX Spark saw only about 3 tokens per step with 15 drafts [[31]](../references.md#r31). For whole coding tasks, most of which is reasoning, an earlier estimate was 45 to 66 tok/s with kernels as good as Gufo's (projected, from 3.4 to 4.3 tokens per step while reasoning, 5.5 to 8 in code, 75 to 85 ms per step and 70% reasoning tokens). Milestone 1 replaces that estimate.

**Long context costs time in attention.** Gufo reports 16-row forwards of 69.2 ms at 2K, 89.8 at 131K, 147.0 at 524K and 215.9 at 1M ([[18]](../references.md#r18), E14). The weights are the same at every depth, so the difference is attention. We make no speed claim above 128K.

**Prompt reading has room.** 372 tok/s here on stock Vulkan. Reported on Strix Halo: 464 for stock ROCm and 793 for Gufo with Meta's weights [[17]](../references.md#r17), 600 for Loom at 2K with another GGUF [[25]](../references.md#r25). For work with long new prompts this may matter more than writing speed.

## 5. The jump above 8 rows

**What is established.** On b13489, stock Vulkan sends up to 8 rows (4 if the driver offers the second version of cooperative matrices) to matrix-vector shaders and more to matrix-matrix shaders [[10]](../references.md#r10). We measured the jump between 8 and 10 rows. We did not log which pipelines ran.

**The likely cause.** llama.cpp issue 34078 reports the same jump from 8 to 9 rows on a Radeon RX 7900 XTX. A commenter traced it on an RX 7900 XT: the weights go to the INT8 cooperative-matrix path, whose smallest tile has 32 columns, so with 9 rows 23 of 32 columns are wasted [[12]](../references.md#r12). The narrow tiles for 9 to 32 columns that b13489 has are only added to two other paths; [`cm1_create_mmq`](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L3231) does not get them. `Q4_K` on RDNA 3, which includes `gfx1151` in this backend, uses that path if the driver offers INT8 cooperative matrices. Two of our measurements fit this: the step time is flat from 10 to 16 rows, and a run with 9 drafts and llama.cpp's narrow tiles switched off (`GGML_VK_DISABLE_NARROW_MUL_MAT`) took the same time, 290.5 against 291.2 ms per step. The report on the RX 7900 XTX saw the same. The pipeline itself has not been logged on `gfx1151`.

**The upstream change.** Pull request 34507 adds 16- and 32-column tiles to that path. It was merged on 2026-12-19; the first build with it is b13508 [[13]](../references.md#r13). Its author reports, for a small `Q4_K` model on an RX 7900 XTX:

| Rows | Before, ms per step | After |
| ---: | ---: | ---: |
| 8 | 11.6 | 11.6 |
| 9 | 22.3 | 16.3 |
| 16 | 23.9 | 18.2 |

So there the jump became smaller but did not go away. An RX 7900 XTX has its own video memory, so these ratios need not carry over to `gfx1151`.

<a id="b13508"></a>**Results on Gorgon Halo with b13508: PENDING.** The same sweep, on the same machine with the same prompts, is under way. Nothing in these documents assumes its outcome.

| Drafts, at most | Rows | ms per step | Tokens per step | tok/s, code |
| ---: | ---: | ---: | ---: | ---: |
| 7 | 8 | pending | pending | pending |
| 9 | 10 | pending | pending | pending |
| 11 | 12 | pending | pending | pending |
| 15 | 16 | pending | pending | pending |

## 6. The hardware

| Item | Value | Source |
| --- | --- | --- |
| Radeon 8065S and 8060S | both `gfx1151`, RDNA 3.5, 40 CUs, identical in AMD's table | [[33]](../references.md#r33) |
| Peak clock, 8065S | 3,000 MHz | [[35]](../references.md#r35) |
| Memory, PRO 495 | 256-bit LPDDR5X-8533, 273 GB/s theoretical, shared with CPU and NPU | [[35]](../references.md#r35) |
| Caches | 32 MiB Infinity Cache, 2 MiB L2, 256 KiB L1, 32 KiB L0 vector | [[33]](../references.md#r33) |
| Matrix instructions | FP16, BF16 and INT8 at one rate, INT4 at twice that; no FP8 or FP4 | [[32]](../references.md#r32) [[34]](../references.md#r34) |
| Measured matrix rate, 8060S | 48 to 50 TFLOP/s for FP16 and BF16, 49 to 51 TOP/s for INT8 (reported) | [[36]](../references.md#r36) |
| Registers | 1,536 vector registers per SIMD in wave32, in steps of 24; up to 96 per wave keep all 16 waves | [[37]](../references.md#r37) |
| Local memory | 128 KiB per WGP, at most 64 KiB per workgroup | [[33]](../references.md#r33) [[37]](../references.md#r37) |

We found no published kernel measurement on a Radeon 8065S.

Rules a kernel must follow:

- In wave32, matrix operands A and B must be the same in lanes 0 to 15 and 16 to 31 ([[32]](../references.md#r32), section 7.9; [[34]](../references.md#r34)). A 16 x 16 tile of 4-bit codes is 128 bytes, 8 per lane.
- FP16 and BF16 matrix instructions take different bit patterns. There is no packed BF16 arithmetic to prepare BF16 operands; FP16 has one [[32]](../references.md#r32).
- A matrix instruction whose operand A or B depends on the previous one's result needs a `V_NOP` or an unrelated vector instruction in between ([[32]](../references.md#r32), section 7.9).
- Loads can carry hints that ask the caches not to keep the data ([[32]](../references.md#r32), section 4.1.1). We found no published gain from them on this chip. The Infinity Cache cannot be reserved for chosen data, and about 14 GB of weights pass by it every step.
- INT8 activations save bytes, not matrix time [[36]](../references.md#r36).

**Setup for users.** The model needs 23 to 26 GiB of GPU memory and our baseline used no boot parameters. The only host advice we can support is to set the smallest graphics memory carve-out the BIOS offers [[39]](../references.md#r39). Lemonade's documentation asks for Linux 6.18.4 or a backport for ROCm on `gfx1151` [[44]](../references.md#r44). We do not recommend turning the IOMMU off: the same guide keeps it on for normal use, because turning it off disables the NPU and can prevent sleep.

## 7. Options for faster kernels

The project plans a Vulkan track and a HIP track ([roadmap](../roadmap.md)). Open for each is where the speed comes from. [Milestone 1](../roadmap.md#m1-measurement) supplies the evidence.

### Vulkan, first

| Option | What it needs | For | Against |
| --- | --- | --- | --- |
| Newer stock build | b13508 or later | Targets this very jump; no ROCm install; upstream maintains it | Not yet measured on `gfx1151`; did not remove the jump on an RX 7900 XTX |
| Patch, offered upstream | Tile size, K-split, rows per wave, or the row count at which the path changes | Small; helps other models and RDNA 3 chips | Gain unknown until profiled |
| Port from a fork | strix-llama.cpp splits batched products into row counts that scale on this chip [[28]](../references.md#r28); NathanW's fork has its own matrix tiles for it [[29]](../references.md#r29). Both are MIT | Tuned on `gfx1151` | No published figures for this model found; both differ from upstream in many other ways |
| New shader | A 16-row shader for `Q4_K` | Could use the notes below | Less control than HIP over instructions and local memory |

The commenter who diagnosed the jump also tried the matrix-vector path for up to 16 rows on an RX 7900 XT. It was faster than the then stock path up to 13 rows and slower at 16 [[12]](../references.md#r12). That is one more variant to measure.

Prompt reading and other models with wide drafts use the same matrix shaders and belong to this track.

### HIP, second

| Option | What it needs | For | Against |
| --- | --- | --- | --- |
| Stock HIP | A ROCm build | b13489 already has a matrix kernel for `Q4_K` with [3 to 16 columns, tuned on a Radeon 8060S](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-cuda/mmq-few.cu#L1446) | Reported 39.7 to 49.6 tok/s on code, draft length not stated [[17]](../references.md#r17) |
| Patch, offered upstream | Changes to that kernel | Small, helps other models | Gain unknown until profiled |
| Port a proven design | Gufo's extension is MIT | 16 rows at 5% over one row | Written for INT4 safetensors, its own weight order and its own engine |
| New kernel | The notes below | Full control of layout and instructions | Most work, most upkeep |

How the HIP version is built and packaged is [to be decided](../roadmap.md#h2-hip-release).

A tree of drafts instead of a chain, a denser weight format and attention kernels are separate steps. They do not remove the jump and come later, if at all.

### Design notes for a new or ported kernel

1. **Add scale and offset outside the inner loop.** One group of 256 shares one scale `s` and one offset `o`, so for output row `n` and input column `m`:

   `y[n,m] = sum over groups g of s[n,g] * ( sum_k q[n,k] * x[k,m] + o[n,g] * sum_k x[k,m] )`

   The inner sum uses the raw codes. The second sum is the same for every output row and is computed once. Unpacking weights to FP16 one by one costs vector work that competes with the matrix instructions. Gufo's kernel keeps exact integer group sums [[18]](../references.md#r18).
2. **Use INT8 activations.** Stock `Q4_K` paths do so already, Meta trained the model with them, and integer sums do not depend on their order.
3. **Load the shared inputs once.** In Gufo's profile, going from 4 to 16 rows doubled the time because each row loaded the activations again. Keeping them in local memory and storing the weights of 128 rows together brought 16 rows from 139 to 144 ms down to 70 ms ([[18]](../references.md#r18), E8).
4. **Start with the FFN.** Its three matrices are 78% of the weight bytes.
5. **Watch register spills.** llama.cpp's authors found that a second group of 16 columns spills with ROCm 7.2 [[11]](../references.md#r11). Check the compiled code before trusting a timing.
6. **Row padding** of 128 bytes is reported to help some row-major kernels when the row size is a multiple of 1 or 2 KiB [[30]](../references.md#r30). It does not apply to tiled storage, which has no such rows. Test it only if a row-major layout is used.

### What the ggml interface allows

- **A private weight layout** is possible: the backend rearranges a tensor when it is loaded. llama.cpp already converts weights at load in its CUDA backend after b13489 ([pull request 35103](https://github.com/ggml-org/llama.cpp/pull/35103)). Reading a tensor back must undo it. Users convert nothing.
- **Fusing neighbouring operations** is possible by pattern matching on the graph, and breaks when the model code changes its order.
- **HIP graph capture** already exists and is on by default ([`GGML_HIP_GRAPHS`](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/CMakeLists.txt#L217)).
- **A new KV cache, sampling on the GPU, or one graph for drafting and verifying** are not backend changes. They alter llama.cpp's core and are out of scope for a first release.

If KV storage or trees are ever touched: a ring of exactly 2,048 entries loses history when drafts are rejected, so it needs room for the extra rows; sibling drafts share a position and need separate slots; and accepted rows of a tree must be moved together afterwards.

## 8. Numerics and correctness

**What "correct" means here.** The reference is the same llama.cpp build with the new code switched off, reading the same GGUF. We do not claim to match the safetensors. INT8 rounding of activations is part of both the stock paths and Meta's training. Without it, perplexity on one code text was slightly better (1.521 against 1.563, reported [[20]](../references.md#r20)), so it is a trade, not a gain.

**Different widths can give different text.** In our sweep the greedy code answers had 4,294 to 4,348 characters for the same 1,500 tokens, depending on the draft length. Kernels for different widths add in a different order, and near-ties flip. Gufo's kernels avoid this by design: a row has the same bits at any width [[19]](../references.md#r19). For our code this is a goal, not a promise.

A kernel must pass, in this order:

1. **Unpacking.** Every block read back from the GPU equals the GGUF's values. A block that does not have eight equal scales and offsets goes to the stock path.
2. **One matrix product.** Error against an FP64 result no larger than the stock kernel's, at 1, 2, 3, 4, 7, 8, 9, 16 and 17 rows, with extreme codes, uneven row counts and misaligned tensors. No NaN or infinity.
3. **The whole model.** On fixed texts at 2K and 32K: mean KL divergence from a higher-precision reference no worse than stock's, and every greedy difference explained by a near-tie.
4. **In the server.** Two requests at once, several times over (batched HIP runs are reported to go wrong on this chip in some builds [[28]](../references.md#r28)), cancellation, a rejected first draft, prompt-cache reuse, an image followed by text, and tool calls.
5. **Fallback.** Unsupported shapes, types and GPUs take the stock path, and the log says how often.

Compile attention without unsafe floating-point options. llama.cpp made them opt-in for HIP because they changed greedy output on RDNA 3.5 [[14]](../references.md#r14).
