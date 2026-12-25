# Corrections to the initial research

This project started from a research draft written with an AI model. Checking it against the sources showed that some of its claims were wrong. The important ones are listed here because they may have been copied elsewhere. Details are in the [design](design/muse-glimmer-1.5-gfx1151.md).

"Right in part" means that the observation holds but the explanation, number or source did not.

| Claim | Verdict | What the sources and measurements show |
| --- | --- | --- |
| Stock Vulkan stops at about 30 tok/s because verifying 16 rows falls off a fast path limited to 8 columns, `ggml-vulkan.cpp:7296`, llama.cpp issue 27544 | **Right in part** | Wide verification **is** slow on stock Vulkan b13489: we measured 108 ms per step at 8 rows and 288 to 292 ms at 10 to 16. But the 30 tok/s runs did not reach it: they used the default of 3 drafts, so 4 rows. With 7 drafts the same build wrote code at 59.8 tok/s [[1]](references.md#r1). The limit is defined in another file, [`ggml-vulkan-types.h`](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-vulkan/ggml-vulkan-types.h#L408), and issue 27544 is about MTP drafting with several parallel requests [[15]](references.md#r15). The matching report is issue 34078 [[12]](references.md#r12). |
| Verifying 16 to 32 rows costs the same as one | **Right in part** | On a Radeon 8060S with dedicated kernels, 16 rows cost 5% more and 32 rows 29% more [[17]](references.md#r17) [[18]](references.md#r18). Stock kernels are far from that. The "ridge" of 53 rows ignored unpacking and attention. |
| Custom kernels will reach 68 to 88 tok/s, 70.9 at 128K and 59.8 at 1M context | **Unsupported** | These were projections. For code and maths at short context, others have reached that range on Strix Halo [[17]](references.md#r17). At long context the estimate left out attention arithmetic: reported 16-row forwards grow from 69 ms at 2K to 216 ms at 1M [[18]](references.md#r18). |
| Memory at 242 GB/s limits decoding without a drafter to 16.4 tok/s | **Wrong** | 242 / 13.67 = 17.7 tok/s. |
| NVFP4 reads 8.33% more than INT4 | **Wrong** | 4.5 / 4.125 bits is 9.1% more. |
| Repacking shrinks the model from 17.31 to 14.36 GB | **Wrong** | 17.31 GB is another publisher's `Q4_K_M` file. Meta's GGUF is 15.69 GB [[4]](references.md#r4), of which 14.91 GB is read per pass. A denser format can save 8.3% of that at most. |
| Unsloth's `UD-Q4_K_XL` has uneven group scales, so it cannot use a fast path for groups of 256 | **Wrong** | All of its `Q4_K` blocks were found to have one scale and one minimum [[18]](references.md#r18) (E27). |
| The drafter reads the hidden states **entering** layers 1, 13, 25, 37 and 49 | **Wrong** | It reads the **outputs** of those layers, which are the inputs of 2, 14, 26, 38 and 50 [[8]](references.md#r8). |
| Cutting the drafter's output head to 65,536 tokens is free | **Right in part** | The final text stays correct, but fewer drafts are accepted. A similar cut to 98,560 tokens made most served prompts slower, for example JSON from 88.1 to 74.1 tok/s [[18]](references.md#r18) (E22). |
| The sliding-window cache can be a ring of 2,048 entries, rolled back by moving a pointer | **Wrong** | Writing drafts overwrites entries that are needed again if the drafts are rejected. |
| A 16-bit mask per node describes a draft tree of up to 32 nodes | **Wrong** | It needs one bit per possible ancestor, so 32. |
| Kernels must stay below 48 vector registers for 16 waves | **Wrong** | 16 waves fit up to 96 registers per wave [[37]](references.md#r37). |
| Building for the wrong GPU target corrupts output silently, llama.cpp issue 34242 | **Unsupported** | The issue is a request for a wider kernel. It mentions in passing that 58 tests fail with a generic target [[16]](references.md#r16). Building for `gfx1151` is still right. |
| Build with `GGML_HIP_ROCWMMA_FATTN=OFF` and `GGML_HIP_UMA=OFF` | **Wrong** | Neither option exists in b13489. `GGML_HIP_NO_VMM` and HIP graph capture are already on by default ([`CMakeLists.txt`](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/CMakeLists.txt#L216-L220)). |
| Set `GPU_MAX_HW_QUEUES=1` and `ROCBLAS_USE_HIPBLASLT=1` | **Unsupported** | The first comes from a report about a different GPU, `gfx1201` [[40]](references.md#r40). The second does not affect kernels for quantized weights. |
| Boot with `amdgpu.gttsize`, `amdgpu.cwsr_enable=0`, a large `ttm.page_pool_size` and `amd_iommu=off` | **Not recommended** | The model fits without any of them. `gttsize` is deprecated in the kernel [[38]](references.md#r38). Turning the IOMMU off disables the NPU and can prevent sleep [[39]](references.md#r39). |
| hipEngine is plain "open source" and the libstrix overlays are Apache-2.0 | **Wrong** | hipEngine is AGPL-3.0 [[26]](references.md#r26). libstrix is GPL-3.0 [[23]](references.md#r23), and the overlays' card names no licence tag of its own [[24]](references.md#r24). An MIT project cannot copy from the first two. |
| The chat template puts the date at token 0 and must be patched to keep prompt caches valid after midnight | **Right in part** | The date does change the prompt every day [[48]](references.md#r48). No patch is needed: the template accepts `current_date` as a variable [[2]](references.md#r2). |

Some claims could not be checked because the source did not open or was never found; they are listed under [sources that could not be opened](references.md#sources-that-could-not-be-opened) and are not used.
