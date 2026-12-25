# Muse Glimmer 1.5 30B on gfx1151

Status: design, 2026-12-24. No kernel has been written. **Measured** means by this project, **reported** by the cited source, **projected** calculated here. 1 GB = 10^9 bytes.

## 1. Summary

- Without a drafter, stock Vulkan writes 14.7 tok/s. That already means about 219 GB/s of weights, 80% of the memory's specification. A better kernel can gain little there.
- With a drafter, speed is tokens per step divided by time per step. On code, tokens per step keep rising up to 15 drafts. But on stock Vulkan b13489 a step takes 2.7 times as long at 9 rows as at 8. That jump is the obstacle.
- **The target is a 16-row step that costs about what an 8-row step costs today**, at most 110 ms from draft to draft at short context. A dedicated HIP kernel on Strix Halo comes close (reported). Nothing yet shows that Vulkan can.
- llama.cpp b13508 contains a change aimed at this jump. With it, a 16-row step took about 216 ms instead of 292. That is still twice the 8-row step, and 7 drafts remained faster than 15 on all five prompts.

## 2. The model

### Target

| Item | Value | Source |
| --- | --- | --- |
| Layers | 52: 13 global ones (3, 7, ..., 51, counted from 0), 39 with a sliding window of 2,048 | [[2]](../references.md#r2) |
| Width | hidden 6,656; FFN 19,968 (SwiGLU); vocabulary 202,048; up to 1,048,576 positions | [[2]](../references.md#r2) |
| Attention | 32 query heads, 2 key/value heads, 128 per head | [[2]](../references.md#r2) |
| Matrices per layer, output x input | Q, gate: 4,096 x 6,656. K, V: 256 x 6,656. O: 6,656 x 4,096. FFN gate, up: 19,968 x 6,656. FFN down: 6,656 x 19,968 | [[2]](../references.md#r2) |
| Matrix weights read per pass | 26,508,558,336, with the output head, without the embedding; 78% are in the FFN | computed |
| Q and K | RMS norm without weights; Q times 3.87; then rotary positions (theta 500,000), on sliding layers only | [[5]](../references.md#r5) |
| Output gate | attention output times sigmoid(gate), before O | [[5]](../references.md#r5) |
| Norms | four per layer with weight 1 + w; eps 1e-5, and 1e-8 for the two post-norms; plain final norm | [[5]](../references.md#r5) |
| Logits | `20 * tanh(0.196116 * x / 20)` | [[5]](../references.md#r5) |

The GGUF already contains the 3.87, as a Q-norm weight, and the `1 +` [[8]](../references.md#r8). A kernel must not apply them again. Q and K rows of the target's GGUF are in interleaved rotary order; the safetensors and both drafter files use half-split order. Mixing them up gives correct replies but poor drafts (reported [[18]](../references.md#r18), E28).

### Weights

Meta trained the INT4 version with the rounding it ships with: 4-bit codes in groups of 256, each with a 16-bit scale and a 16-bit fractional offset [[2]](../references.md#r2).

| Format | Bytes per 256 weights | Read per target pass |
| --- | ---: | ---: |
| INT4 safetensors (`fractional_q4`) | 132 | 13.67 GB |
| Meta's GGUF (`Q4_K`), which we use | 144 | 14.91 GB |

`Q4_K` stores a scale and a minimum for each of eight sub-blocks. In exports of these weights all eight are the same, so they can be stored once: glimmer-turbo checks Meta's file at load and keeps 133 bytes [[21]](../references.md#r21); Gufo found the same in Unsloth's export, keeps 136 bytes, and credits libosmos with the idea [[18]](../references.md#r18) (E27). The products must stay in FP32: FP16 holds 91% of the scales but 4% of the minimums (E27).

The GGUF is not bit-identical to the safetensors. Offsets are re-encoded, and 96.5% of sampled target weights are equal after rounding to BF16 (found by the muse-legacy extension, quoted in [[19]](../references.md#r19)). Whether that changes answers has not been measured.

Meta also trained with INT8 rounding of the activations, one scale per token, and 4-bit keys and values in the global layers [[2]](../references.md#r2). llama.cpp does not reproduce the first (section 8).

### Drafter

A separate five-layer DFlash-2 model proposes up to 15 tokens in one pass [[3]](../references.md#r3) [[6]](../references.md#r6).

- 8 key/value heads, a 2,048 window on every layer, learned Q and K norms [[3]](../references.md#r3).
- It reads the target's state at the **output** of layers 1, 13, 25, 37 and 49. The GGUF numbers these as inputs of 2, 14, 26, 38 and 50 [[8]](../references.md#r8).
- It uses the target's output head [[3]](../references.md#r3).
- A selector scores transitions between the 16 best candidates of neighbouring positions [[3]](../references.md#r3) [[6]](../references.md#r6). llama.cpp walks one chain through them and has no tree verification at b13489 or b13709 [[9]](../references.md#r9).

## 3. Measurements on Gorgon Halo

<a id="measurements"></a>Measured on 2026-12-24. Setup, raw data, prompts and script: [results](../../results/2026-12-24-draft-length/README.md). In short: Radeon 8065S, llama.cpp b13489 Vulkan, Mesa 26.3.2, Meta's `Q4_K` GGUF and drafter, temperature 0, short prompts, one request at a time.

### Draft length on one coding prompt

Up to 1,500 output tokens. Ranges are repeats. A full draft of N is verified in N + 1 rows. Step times are estimates from the server's counters and include the edges of the request.

| Drafts, at most | Rows | ms per step | Tokens per step | tok/s | Accepted |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 68.0 | 1 | 14.7 | |
| 3 (default) | 4 | 89.1 | 3.71 | 41.7 | 91% |
| 5 | 6 | 97.5 to 101.1 | 5.19 | 51.3 to 53.2 | 84% |
| 6 | 7 | 100.5 | 5.75 | 57.1 | 80% |
| 7 | 8 | 103.2 to 107.6 | 6.44 | 59.8 to 62.3 | 78% |
| 8 (1,000 tokens) | 9 | 290.5 | 6.49 | 22.3 | 69% |
| 9 | 10 | 291.2 | 7.46 | 25.6 | 72% |
| 11 | 12 | 287.9 | 8.47 | 29.4 | 69% |
| 15 | 16 | 292.2 to 292.3 | 9.68 | 33.1 | 58% |

- From 8 to 9 rows a step gets 2.7 to 2.8 times slower. It then stays flat to 16.
- Repeats at 7 drafts wrote the same number of tokens per step but differ by 4% in time. Smaller differences between single runs mean nothing.

### Other texts

The [README](../../README.md#settings-to-try-today) has the table for five prompts at 3, 5, 6 and 7 drafts. Seven drafts help code and reasoning. On the three prose prompts seven are level with three or slightly worse. Several prose runs and all reasoning runs reached their token limit before the answer began.

### Earlier baseline

Same machine and build, default sampling and single runs unless noted. The counters average about three proposals per estimated round. The maximum width was not logged.

| Test | Result |
| --- | --- |
| One coding answer | reasoning 30.9 tok/s, code 42.4 tok/s |
| Three whole coding tasks, 9,483 to 9,936 tokens each | 34.6, 32.2 and 30.9 tok/s |
| 2K context, fixed sampling, three runs | 31.3, 31.8 and 32.4 tok/s |
| 2K context, default sampling, two runs | 30.0 and 39.5 tok/s |
| Reading new prompt tokens, at about 2K, 26K, 53K and 108K of context | 372, 351, 324 and 279 tok/s |
| Writing at 108K context | 25.1 tok/s |
| GPU memory with drafter and vision | about 23 GiB at 262K context, 26 GiB at 512K |

## 4. Performance model

`tok/s = tokens per step / seconds per step`

**One row.** 68.0 ms for 14.91 GB of weights is 219 GB/s, 80% of the 273 GB/s in the specification [[34]](../references.md#r34). This is bytes divided by time, not a counter reading, and the time includes attention and sampling. On a Radeon 8060S with slightly slower memory, a read benchmark reached 238 to 240 GB/s (reported [[35]](../references.md#r35)). At 240 GB/s this GGUF would give 16.1 tok/s and 136-byte blocks 17.0 (projected): 10 to 16% more than today.

**More rows can be nearly free**, because the weights are read once for all of them. Gufo's target forwards on a Radeon 8060S at a depth of 2,048, before its release 0.6.0 (reported [[17]](../references.md#r17)):

| Rows | 1 | 4 | 8 | 12 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ms | 66.9 | 67.6 | 68.4 | 69.4 | 70.4 |

A draft adds 11.4 ms. Before Gufo had a dedicated kernel, 16 rows took 139 to 144 ms against 76 to 78 for 8 [[18]](../references.md#r18) (E8).

Stock Vulkan grows faster even below the jump: from 4 to 8 rows by 3.5 to 4.6 ms per row. Carried on, a 16-row step would take 131 to 145 ms (projected).

**The drafter** reads about 2.29 GB per draft, with the shared output head, and 0.16 GB to refill its context (counted from the GGUF). At 219 GB/s that is 11 ms (projected). At 15 drafts it takes far longer today, about 39 ms (section 5). Measured, 3 drafts add 21 ms to a step, which also pays for three more rows.

**What a faster 16-row step is worth.** On the coding prompt, measured with b13489: 33.1 tok/s at 292 ms. Projected at the same 9.68 tokens per step, against 59.8 tok/s, the lower of the runs with 7 drafts:

| Step at 16 rows, projected | tok/s | Change |
| --- | ---: | ---: |
| 162 ms | 59.8 | break-even |
| 147 ms | 65.8 | +10% |
| 131 to 145 ms, the slope from 4 to 8 rows carried on | 67 to 74 | +12 to +24% |
| 110 ms, the target | 88 | +47% |

Text that is harder to draft gains less. An independent test on another machine saw about 3 tokens per step with 15 drafts [[30]](../references.md#r30).

**Long context** costs time in attention. Gufo's 16-row forwards grow from 69.2 ms at 2K to 89.8 at 131K and 215.9 at 1M ([[18]](../references.md#r18), E14). We make no speed claim above 128K.

**Prompt reading** has room: 372 tok/s here. Reported on Strix Halo, in other setups: 464 for stock ROCm with Meta's GGUF and 793 for Gufo [[17]](../references.md#r17), 912 for libstrix [[23]](../references.md#r23).

## 5. The jump above 8 rows

**Established.** b13489 sends up to 8 rows to matrix-vector shaders and more to matrix-matrix shaders (the limit is 4 on drivers with the second version of cooperative matrices) [[10]](../references.md#r10). We measured the jump exactly there.

**Likely cause.** llama.cpp issue 34078, by illien-dev, reports the same jump on a Radeon RX 7900 XTX. sbmthakur traced it on an RX 7900 XT: the weights go to the INT8 cooperative-matrix path, whose smallest tile has 32 columns, so 9 rows waste 23 of them [[12]](../references.md#r12). The narrow tiles in b13489 are added to two other paths but not to [this one](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L3231).

Four measurements here fit that diagnosis:

| Observation | Fits because |
| --- | --- |
| The jump is between 8 and 9 rows | That is the limit in the code |
| Step time is flat from 9 to 16 rows | One 32-column tile serves them all |
| Turning narrow tiles off changes nothing: 290.5 and 294.7 ms at 10 and 16 rows | They are not used on this path |
| Turning integer dot products off slows 8 rows from about 105 to 235 ms, but leaves 10 and 16 rows at 286 and 294 ms | The fast path up to 8 rows needs them; the path above 8 is a different one, as in the issue |

The integer-dot toggle does not reach the INT8 cooperative-matrix path, so it does not test that path, and no toggle identifies the shader by itself. The runs with b13508 below also fit. The name and tile of the shader have not been logged.

**Where the time goes.** llama.cpp's timing log for b13489 with 15 drafts, target model only, mean time per matrix product in microseconds ([extract](../../results/2026-12-24-draft-length/timings-b13489-15-drafts.txt)):

| Matrix, output x input | 7 columns | 16 columns | 48 columns | ms per step at 16 |
| --- | ---: | ---: | ---: | ---: |
| FFN gate and up, 19,968 x 6,656 | 387 | 1,228 | 1,210 | 127.7 |
| FFN down, 6,656 x 19,968 | 340 | 1,568 | 1,643 | 81.6 |
| Q and output gate, 4,096 x 6,656 | 88 and 113 | 249 | 290 | 25.9 |
| O, 6,656 x 4,096 | 92 | 288 | 337 | 15.0 |
| Output head, 202,048 x 6,656 | 3,405 | 10,129 | | 10.1 |
| K and V, 256 x 6,656 | | 40 | 43 | 4.2 |

- The log confirms the change of path: 7 columns run as matrix-vector products, 16 as matrix-matrix products.
- From 7 to 16 columns, FFN gate and up take 3.2 times as long, FFN down 4.6 times. Sixteen columns take about as long as 48.
- The FFN takes 209 of the 264 ms, 79%, about its share of the weights. All large matrices slow down, FFN down the most.
- **The drafter is slow too.** It also runs at 16 columns, and its matrix products take about 39 ms per draft. A fix must cover its shapes as well.

The log slows the run by 11%. The values for 16 columns are means over 109 passes. Seven and 48 columns each appear in one pass only. The seven-column pass computed seven rows of logits, which fits a shortened last verification; the 48-column pass fits prompt reading. Take both as illustrations. K and V at 7 columns are left out because of an outlier.

**The upstream change.** Pull request 34507, by vnassar after a prototype by AccursedGalaxy, adds 16- and 32-column tiles to that path. b13508 is the first build with it, and b13507 the last without [[13]](../references.md#r13). Reported for Gemma 4 E4B in `Q4_K_M` on an RX 7900 XTX:

| Rows | Before, ms per step | After |
| ---: | ---: | ---: |
| 8 | 11.6 | 11.6 |
| 9 | 22.3 | 16.3 |
| 16 | 23.9 | 18.2 |

There the jump shrank but did not disappear.

<a id="b13508"></a>**b13508 on Gorgon Halo**, measured with the coding prompt and 1,000 output tokens, single runs:

| Drafts, at most | Rows | b13489, ms per step | b13508, ms per step | Tokens per step | b13508, tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 8 | 103.2 to 107.6 | 102.6 | 6.33 | 61.7 |
| 8 | 9 | 290.5 | 206.1 | 6.71 | 32.5 |
| 9 | 10 | 291.2 | 208.3 | 7.35 | 35.3 |
| 11 | 12 | 287.9 | 214.1 | 8.00 | 37.3 |
| 15 | 16 | 292.2 to 292.3 | 214.8 | 9.26 | 43.1 |

The b13489 column is from section 3, mostly with 1,500 tokens. With 1,500 tokens, b13508 gave 45.6 tok/s at 15 drafts and 61.8 at 7. On the other prompts 15 drafts with b13508 gave 13.8, 12.3 and 11.5 tok/s on prose and 24.3 on reasoning, against 24.2, 26.1, 23.1 and 45.4 with 7.

The b13508 runs were 26 to 29% shorter at 9 to 16 rows than those with b13489. Output lengths differed in most of these comparisons, and the builds are 19 tags apart; a matched pair of b13507 and b13508 would isolate the change. The step still doubles at 9 rows, so with narrow tiles in place something else remains, and long drafts do not yet pay on `gfx1151`. Whether better tiles, a K-split or the matrix-vector path closes the rest is the question for the Vulkan track.

## 6. The hardware

| Item | Value | Source |
| --- | --- | --- |
| Radeon 8065S and 8060S | both `gfx1151`, RDNA 3.5, 40 CUs, the same in AMD's table | [[32]](../references.md#r32) |
| Memory, PRO 495 | 256-bit LPDDR5X-8533, shared with CPU and NPU | [[34]](../references.md#r34) |
| Caches | 32 MiB Infinity Cache, 2 MiB L2, 256 KiB L1, 32 KiB L0 vector | [[32]](../references.md#r32) |
| Matrix instructions | FP16, BF16 and INT8 at one rate, INT4 at twice that; no FP8 or FP4 | [[31]](../references.md#r31) [[33]](../references.md#r33) |
| Matrix rate, 8060S (reported) | 48 to 50 TFLOP/s for FP16 and BF16, 49 to 51 TOP/s for INT8 | [[35]](../references.md#r35) |

We found no kernel measurement on a Radeon 8065S in the projects we looked at.

Before writing a HIP kernel, read sections 4.1.1 (cache hints) and 7.9 (lane layout and scheduling of matrix instructions) of the ISA guide [[31]](../references.md#r31). We found no published gain from cache hints on this chip.

**For users:** our baseline used no boot parameters. With drafter and vision it used about 23 GiB of GPU memory at 262K context and 26 GiB at 512K. Leave BIOS and IOMMU settings alone; the Strix Halo guide [[38]](../references.md#r38) discusses the trade-offs. ROCm on `gfx1151` needs Linux 6.18.4 or a kernel with the same fix [[49]](../references.md#r49).

## 7. Options for faster kernels

### Vulkan

| Option | For | Against |
| --- | --- | --- |
| Newer stock build | Steps above 8 rows were 26 to 29% shorter with b13508; upstream maintains it | Still twice the 8-row step; no gain over 7 drafts |
| Allow matrix-vector shaders above 8 rows | Tried by sbmthakur on an RX 7900 XT with `Q4_0`: faster than the old path up to 13 rows, slower at 16 [[12]](../references.md#r12) | A global limit; must not slow other shapes |
| Tune tiles, K-split or rows per wave, and send it upstream | Small, helps other models | Gain unknown |
| Port from a fork | strix-llama.cpp splits batches into row counts that scale on this chip [[28]](../references.md#r28); NathanW's fork has its own tiles [[29]](../references.md#r29). Both MIT | Both differ from upstream in many other ways |
| New 16-row shader for uniform `Q4_K` | Can use the notes below | Most work; the driver decides layout and registers |

### HIP

| Option | For | Against |
| --- | --- | --- |
| Stock HIP | b13489 has a `Q4_K` matrix kernel for [3 to 16 columns, tuned on a Radeon 8060S](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-cuda/mmq-few.cu#L1446) | Reported 39.7 to 49.6 tok/s on code at `e922afc6e`, draft length not stated [[17]](../references.md#r17) |
| Patch that kernel, and send it upstream | Small, helps other models | Gain unknown |
| Port Gufo's design (MIT) | 16 rows for 5% more than one | Written for INT4 safetensors, another activation rounding and its own engine |
| New kernel | Full control | Most work and upkeep |

A draft tree, denser weights and attention kernels do not remove the jump. They come later, if at all.

### Design notes for a new or ported kernel

For the full HIP kernel specification (private `GroupRows` layout, WMMA steps, buffer and graph-capture lifecycle, arithmetic bounds, licence audit and first three coding steps), see the [HIP 16-row uniform `Q4_K` FFN kernel note](hip-16-row-ffn-kernel.md).

1. **Take scale and minimum out of the inner loop.** For a uniform `Q4_K` block let `S = d * scale_code` and `B = -dmin * min_code`, both in FP32, so that a weight is `S * q + B`. llama.cpp rounds activations to INT8 in sub-blocks of 32, each with an FP32 scale `d_j` and codes `u_j`. It stores two values, each rounded to FP16 on its own: `a_j = FP16(d_j)` and `t_j = FP16(d_j * sum(u_j))` ([HIP](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-cuda/quantize.cu#L770-L800), [Vulkan](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-vulkan/vulkan-shaders/quantize_q8_1.comp#L80-L116)). The block then adds

   `S * sum over j of a_j * dot(q_j, u_j) + B * sum over j of t_j`

   Use both stored values. `t_j` computed again from `a_j` can differ. Only the integer products inside a sub-block are independent of order. A single integer sum over all 256 weights, as with Meta's one scale per token, would change the model's numerics; that would be a separate experiment.
2. **Load the shared inputs once.** In Gufo's profile, 16 rows took twice as long as 4 because each row loaded the activations again. Keeping them in local memory and storing 128 weight rows together brought 16 rows down to 70 ms [[18]](../references.md#r18) (E8).
3. **Start with the FFN**, 78% of the weight bytes.
4. **Watch spills and occupancy.** In stock HIP a second group of 16 columns spills with ROCm 7.2 [[11]](../references.md#r11). Check the compiled code before trusting a timing.

What a backend may and may not do is in the [architecture](../architecture.md#boundary-to-llamacpp-and-ggml). HIP graph capture exists and is [on by default](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/CMakeLists.txt#L217). A new KV cache, sampling on the GPU, or one graph for drafting and verifying would change llama.cpp's core and are out of scope.

## 8. Numerics and correctness

**Reference.** Speed and behaviour are compared with the same llama.cpp tag unpatched, and with the patched build with the new code off. We do not claim to match Meta's safetensors.

**Activations.** Meta trained with one INT8 scale per token. llama.cpp does not do that; its integer paths use one per 32 values. On Vulkan that includes 2 to 8 rows if the driver has fast signed integer dot products. On one Python text, perplexity was 1.563 with Meta's rounding, 1.521 without, and 1.520 in llama.cpp (reported [[20]](../references.md#r20)). We keep llama.cpp's behaviour.

**Text can change with the number of rows.** Our greedy code answers had 4,266 to 4,348 characters for 1,500 tokens, depending on the draft length, while repeats at the same length agreed in token counts and characters. Different summation order in different shaders is a likely reason; we did not trace it. Gufo's kernels give a row the same bits at any width [[18]](../references.md#r18) (E8, E25). That is a goal here, not a promise.

A change must pass this list. Tolerances are measured on stock and fixed **before** tuning starts.

1. **Unpacking** (for a private layout). Every value read back equals ggml's own decoding. Tests with one uneven block, odd tails, views, reload and failed allocation must end in the stock path.
2. **The path really ran.** Counters are above zero for every supported shape and zero for every refused one. A change that silently falls back must not pass.
3. **One matrix product**, at 1 to 17 rows, with zeros, extreme codes, uneven sub-block scales and misaligned tensors. Activation codes, `a_j` and `t_j` equal a scalar version of that backend's own quantizer, with `a_j` and `t_j` rounded separately; the two backends compute `d_j` differently. Integer dot products equal the scalar reference. The FP32 result stays within a fixed multiple of stock's error against an FP64 sum over the same inputs, plus a small absolute allowance. No NaN or infinity.
4. **The whole model**, token by token over fixed texts at 2K and 32K. The reference is Hugging Face Transformers [[5]](../references.md#r5) in FP32 on the CPU, with the GGUF's weights as decoded by ggml and no activation rounding. (llama.cpp's own CPU path [rounds activations for `Q4_K`](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-cpu/ggml-cpu.c#L320-L325).) Mean KL divergence, worst KL divergence and largest logit error against that reference are each bounded by the worst stock error over all row counts plus an allowance fixed beforehand. A changed greedy token is accepted only if stock's margin between its top two tokens is at most twice the permitted logit error.
5. **In the server.** Each reply in a batch is compared with the same request alone: two and more slots, cancellation, a rejected first draft, prompt-cache reuse, an image followed by text, tool calls. For HIP, repeatedly, in normal asynchronous mode, with graph capture on and off.

If stock itself fails a test, the release waits until that is understood. Attention is compiled without unsafe floating-point options, which changed greedy output on RDNA 3.5 [[14]](../references.md#r14).
