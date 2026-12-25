# Corrections to the initial research

This project started from a research draft written with an AI model. Checking it against the sources showed that some of its claims were wrong. The important ones are listed because they may have been copied elsewhere.

"Right in part" means that the observation holds but the explanation, number or source did not.

| Claim | Verdict | What the sources and measurements show |
| --- | --- | --- |
| Stock Vulkan stops at about 30 tok/s because verifying 16 rows falls off a fast path limited to 8 columns, `ggml-vulkan.cpp:7296`, llama.cpp issue 27544 | **Right in part** | The limit and the drop are real: on b13489 a step takes 103 to 108 ms at 8 rows and 288 to 292 ms at 9 to 16, and b13508 still needs 206 to 218 ms [[1]](references.md#r1). But the counters of the 30 tok/s runs average about three proposals per estimated round, which fits the default of 3 and is far below the limit; the maximum width was not logged. The limit is defined in [`ggml-vulkan-types.h`](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-vulkan/ggml-vulkan-types.h#L408). Issue 27544 is about MTP drafting with several parallel requests [[15]](references.md#r15); the matching report is 34078 [[12]](references.md#r12). |
| Verifying 16 to 32 rows costs the same as one | **Right in part** | With a dedicated kernel on a Radeon 8060S, 16 rows cost 5% more than one [[17]](references.md#r17), and 32 cost 23% more than 16 [[18]](references.md#r18) (E25). Stock kernels are far from that. The "ridge" of 53 rows ignored unpacking and attention. |
| Custom kernels will reach 68 to 88 tok/s, 70.9 at 128K and 59.8 at 1M context | **Unsupported** | Projections. Others report that range for code and maths at short context on Strix Halo [[17]](references.md#r17) [[22]](references.md#r22). For long context the estimate left out attention arithmetic: 16-row forwards grow from 69 ms at 2K to 216 ms at 1M [[18]](references.md#r18) (E14). |
| Smaller figures: 16.4 tok/s without a drafter at 242 GB/s; NVFP4 reads 8.33% more than INT4; at most 48 vector registers for 16 waves; a 16-bit ancestor mask for 32 tree nodes | **Wrong** | 17.7 tok/s for the INT4 safetensors, 16.2 for the GGUF; 9.1%; 96 registers [[36]](references.md#r36); 32 bits. |
| Repacking shrinks the model from 17.31 to 14.36 GB | **Wrong** | 17.31 GB is [another publisher's `Q4_K_M` file](https://huggingface.co/bartowski/Muse-Glimmer-1.5-30B-GGUF/tree/3c3ccdaf7ac7a143554f67852ad2979e7ceb3733). Meta's GGUF is 15.69 GB [[4]](references.md#r4), of which 14.91 GB is read per pass. At 132 bytes per block that would fall by 8.3%. |
| Unsloth's `UD-Q4_K_XL` has uneven group scales, so it cannot use a fast path for groups of 256 | **Wrong** | All of its `Q4_K` blocks were found to have one scale and one minimum [[18]](references.md#r18) (E27). |
| The drafter reads the hidden states **entering** layers 1, 13, 25, 37 and 49 | **Wrong** | It reads the **outputs** of those layers, which are the inputs of 2, 14, 26, 38 and 50 [[8]](references.md#r8). |
| Cutting the drafter's output head to 65,536 tokens is free | **Right in part** | The final text stays correct, but fewer drafts are accepted. A similar cut to 98,560 made most served prompts slower, for example JSON from 88.1 to 74.1 tok/s [[18]](references.md#r18) (E22). |
| The sliding-window cache can be a ring of 2,048 entries, rolled back by moving a pointer | **Wrong** | Writing drafts overwrites entries that are needed again if the drafts are rejected. |
| Building for the wrong GPU target corrupts output silently, llama.cpp issue 34242 | **Unsupported** | The issue asks for a wider kernel. It mentions 58 test cases with NaN or infinity on a generic target, which is not silent [[16]](references.md#r16). Building for `gfx1151` is still right. |
| Build with `GGML_HIP_ROCWMMA_FATTN=OFF` and `GGML_HIP_UMA=OFF` | **Wrong** | Neither option exists in b13489. `GGML_HIP_NO_VMM` and HIP graph capture are already on by default ([`CMakeLists.txt`](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/CMakeLists.txt#L216-L220)). |
| Set `GPU_MAX_HW_QUEUES=1` and `ROCBLAS_USE_HIPBLASLT=1` | **Unsupported** | The first comes from a report about another GPU, `gfx1201` [[39]](references.md#r39); on `gfx1151` it did not prevent queue stalls [[44]](references.md#r44). For the second, no benefit was shown for quantized weights. |
| Boot with `amdgpu.gttsize`, `amdgpu.cwsr_enable=0`, a large `ttm.page_pool_size` and `amd_iommu=off` | **Not needed** | The model runs without them. `gttsize` is deprecated in the kernel [[37]](references.md#r37). Turning the IOMMU off disables the NPU and can prevent sleep [[38]](references.md#r38). |
| Licences of hipEngine ("OSS") and the libstrix overlays (Apache-2.0) | **Incomplete, wrong** | hipEngine is AGPL-3.0 [[26]](references.md#r26) and libstrix GPL-3.0 [[23]](references.md#r23): open source, but not to be copied into an MIT project. The overlays' card defers to the base model's licence [[24]](references.md#r24). |
| The chat template puts the date at token 0 and must be patched to keep prompt caches valid after midnight | **Right in part** | The date does change the prompt every day [[53]](references.md#r53). No patch is needed: the template accepts `current_date` as a variable [[2]](references.md#r2). |

Some claims could not be checked because the source did not open or was never found; they are listed under [sources that could not be opened](references.md#sources-that-could-not-be-opened) and are not used.

## Corrections to our own documents

| Claim | Corrected on | What is right |
| --- | --- | --- |
| A changed greedy token is acceptable if stock's margin is at most twice the permitted logit error (first version of the correctness list) | 2026-12-25 | That rule accepts every change, because stock's own worst logit error is already 12 on a scale from -20 to +20. The [new rule](design/muse-glimmer-1.5-gfx1151.md#8-numerics-and-correctness) limits the number of changed tokens and their margins by what stock itself does. |
