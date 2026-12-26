# References

All sources were opened on 2026-12-24 or 2026-12-25 unless listed under [sources that could not be opened](#sources-that-could-not-be-opened). Links to code are pinned to the commit that was read. "Date" is the date of publication, or of the commit for code; "2026-12" means that only the month of the commit read was recorded. Licences of code were read from the licence file or GitHub's licence field. Check the file again before copying anything.

"None stated" applies to articles and issue threads: cite them, do not copy them.

## Credits

- **Initial research:** Google Gemini.
- **Audits of that research, and an independent design:** Claude models (Anthropic) and a GPT model (OpenAI).
- **These documents:** written by a Claude model from the audits, the sources below and this project's measurements.
- **Vulkan prototype:** patches, build, benchmark scripts and measurements by Claude models. The correctness harness and its test texts are by Google Gemini (Gemini 4 Neon).
- **Prior work this project learns from:** above all Francesco Moca's Muse Glimmer extension for Gufo, whose published experiments answer many questions this project would otherwise have to ask, the people behind llama.cpp issue 34078 and pull request 34507, and halo-box, whose strix-llama.cpp supplied a constant and three array sizes for the first Vulkan patch.

## Sources

### Measurements

| No. | Source | Author or project | Date | Licence | Used for |
| ---: | --- | --- | --- | --- | --- |
| <a id="r1"></a>1 | [Draft length on stock Vulkan](../results/2026-12-24-draft-length/README.md); [summary and earlier baseline](design/muse-glimmer-1.5-gfx1151.md#measurements) | This project | 2026-12-24 | MIT | Raw data, prompts and script. The earlier baseline is published as a table only |
| <a id="r60"></a>60 | [Vulkan prototype](../results/2026-12-25-vulkan-prototype/README.md) | This project | 2026-12-25 | MIT | Step times, speed on 21 prompts, single products, what was tried |
| <a id="r62"></a>62 | [Stock HIP baseline](../results/2026-12-25-hip-baseline/README.md) | This project | 2026-12-25 | MIT | Stock HIP against both Vulkan builds, the split of a step, HIP limits |

### Model

| No. | Source | Author or project | Date | Licence | Used for |
| ---: | --- | --- | --- | --- | --- |
| <a id="r2"></a>2 | [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf): `config.json`, `packed_quant_config.json`, `qat_quantization_spec.json`, `chat_template.jinja`, tensor headers | Meta | 2026-12-18 | Apache-2.0, usage policy | Shapes, weight format, trained rounding, template |
| <a id="r3"></a>3 | [Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/tree/1966a87abdb368b106ae19d1382667ecf6d0b928): configuration, tensor headers | Meta | 2026-12-18 | Apache-2.0 | Drafter structure |
| <a id="r4"></a>4 | [Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa), with [LICENSE](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/916bf4e6737f6e99751310a7d4c569f21da516aa/LICENSE) and [USAGE_POLICY.md](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/916bf4e6737f6e99751310a7d4c569f21da516aa/USAGE_POLICY.md) | Meta | 2026-12-18 | Apache-2.0, usage policy | The files we measured; sizes, tensor types, licence |
| <a id="r5"></a>5 | [`modeling_muse_glimmer.py`](https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py) | Hugging Face Transformers | 2026-12-24 | Apache-2.0 | Order of operations in the model |
| <a id="r6"></a>6 | [DFlash 2: Keep drafting parallel](https://inco.ai/blog/dflash2/) | Inco AI | 2026-08-18 | None stated | How the drafter and its selector work |

### llama.cpp

| No. | Source | Author or project | Date | Licence | Used for |
| ---: | --- | --- | --- | --- | --- |
| <a id="r7"></a>7 | [`common/common.h`, line 351](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/common/common.h#L351), tag b13489 | ggml-org | 2026-12-18 | MIT | Default draft length of 3 |
| <a id="r8"></a>8 | [`conversion/muse_glimmer.py`, lines 31 to 78](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/conversion/muse_glimmer.py#L31-L78) and [183 to 187](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/conversion/muse_glimmer.py#L183-L187), tag b13489 | ggml-org | 2026-12-18 | MIT | What the GGUF changes; the layers the drafter reads |
| <a id="r9"></a>9 | [`common/speculative.cpp`, lines 1687 to 1846](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/common/speculative.cpp#L1687-L1846), tag b13489; the same function at [b13709](https://github.com/ggml-org/llama.cpp/blob/4d2408eae12dd2c937c6ee5d3325f2fcbcd9b009/common/speculative.cpp) | ggml-org | 2026-12-18, 2026-12-25 | MIT | Drafting is a single chain |
| <a id="r10"></a>10 | [`ggml-vulkan.cpp`, lines 1810 to 1813](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L1810-L1813), [9289 to 9300](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L9289-L9300), tag b13489 | ggml-org | 2026-12-18 | MIT | Which row counts take which path |
| <a id="r11"></a>11 | [`mmq-few.cu`, lines 968 to 974](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-cuda/mmq-few.cu#L968-L974), tag b13489 | ggml-org | 2026-12-18 | MIT | The stock HIP kernel for 3 to 16 rows |
| <a id="r12"></a>12 | [Issue 34078: batches of 9-20 rows are slower than a batch of 8 on RX 7900 XTX](https://github.com/ggml-org/llama.cpp/issues/34078) | illien-dev; diagnosis by sbmthakur, prototype by AccursedGalaxy | 2026-12-08 | None stated | The same jump on another GPU, and its diagnosis |
| <a id="r13"></a>13 | [Pull request 34507: add narrow-N tile configs for RDNA 3/4 int8 MMQ](https://github.com/ggml-org/llama.cpp/pull/34507), commit [1467ed50](https://github.com/ggml-org/llama.cpp/commit/1467ed50f12bb7954be059ef66e311f03605c43d) | vnassar | 2026-12-19 | MIT | The upstream change; first in b13508. We tried our own version of its narrow tile on b13489 and dropped it; it is not in the patches |
| <a id="r14"></a>14 | [Pull request 26696: make -funsafe-math-optimizations opt-in](https://github.com/ggml-org/llama.cpp/pull/26696) | ggml-org/llama.cpp | 2026-08-13 | MIT | Numerics on RDNA 3.5 |
| <a id="r15"></a>15 | [Issue 27544: Performance Drop with MTP n-max > 1 and -np > 1](https://github.com/ggml-org/llama.cpp/issues/27544) | ggml-org/llama.cpp | 2026-08-22 | None stated | What the initial research cited for the 8-column limit |
| <a id="r61"></a>61 | Tag b13489: [`ggml-vulkan.cpp`, lines 7272 to 7317](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L7272-L7317), [`types.glsl`](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-vulkan/vulkan-shaders/types.glsl), [`quantize_q8_1.comp`](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-vulkan/vulkan-shaders/quantize_q8_1.comp), [`ggml-quants.c`, lines 889 to 896](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-quants.c#L889-L896), [`release.yml`](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/.github/workflows/release.yml#L246-L311) | ggml-org | 2026-12-18 | MIT | The K-split rule; block layouts and scale codes used by the new shader and the harness; the release build our script follows |
| <a id="r16"></a>16 | [Issue 34242: wider MMVQ block for few-row mat-vec on RDNA3.5](https://github.com/ggml-org/llama.cpp/issues/34242) | ggml-org/llama.cpp | 2026-12-09 | None stated | What the initial research cited for silent corruption |

### Other engines

| No. | Source | Author or project | Date | Licence | Used for |
| ---: | --- | --- | --- | --- | --- |
| <a id="r17"></a>17 | [Muse Glimmer 1.5 extension for Gufo: BENCHMARKS.md](https://github.com/franzmoca/muse-glimmer-gufo-extension/blob/ac5b641629477d4505e1bc6d734a4f735282b8fb/docs/models/muse-glimmer-1.5-30b/BENCHMARKS.md) | Francesco Moca | 2026-12-24 | MIT | Published speeds on Strix Halo; forward times per row count; stock ROCm figures |
| <a id="r18"></a>18 | [The same: EXPERIMENTS.md](https://github.com/franzmoca/muse-glimmer-gufo-extension/blob/ac5b641629477d4505e1bc6d734a4f735282b8fb/docs/models/muse-glimmer-1.5-30b/EXPERIMENTS.md) | Francesco Moca | 2026-12-24 | MIT | E8 (16-row kernel), E14 (depth), E22 (smaller drafter head), E25 (32 rows, same bits at every width), E27 (uniform `Q4_K`), E28 (rotary order) |
| <a id="r19"></a>19 | [The same: MODEL.md](https://github.com/franzmoca/muse-glimmer-gufo-extension/blob/ac5b641629477d4505e1bc6d734a4f735282b8fb/docs/models/muse-glimmer-1.5-30b/MODEL.md) | Francesco Moca | 2026-12-24 | MIT | GGUF against safetensors |
| <a id="r20"></a>20 | [The same: QUALITY.md](https://github.com/franzmoca/muse-glimmer-gufo-extension/blob/ac5b641629477d4505e1bc6d734a4f735282b8fb/docs/models/muse-glimmer-1.5-30b/QUALITY.md) | Francesco Moca | 2026-12-24 | MIT | Effect of INT8 activation rounding |
| <a id="r21"></a>21 | [glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo/tree/d5837e4df34aa265ec292a3c0cb5f7c82d5e4c98) | NevermindNilas | 2026-12-24 | MIT | 133-byte blocks and draft trees on NVIDIA |
| <a id="r22"></a>22 | [libosmos](https://github.com/mrsirg97-rgb/libosmos/tree/ec56a641376295edf985f7a0faf15427663070a0) | mrsirg97-rgb | 2026-12-24 | MIT | Published speeds: coding session and 2K-prompt test; origin of the uniform `Q4_K` check |
| <a id="r23"></a>23 | [libstrix](https://github.com/asf0/libstrix/tree/c40367f483f634e310de6508df42924613c32d59) | asf0 | 2026-12-22 | GPL-3.0 | Published speeds only. **Do not copy** |
| <a id="r24"></a>24 | [Muse-Glimmer-1.5-30B-Strix-Overlays](https://huggingface.co/asf0/Muse-Glimmer-1.5-30B-Strix-Overlays) | asf0 | 2026-12 | No licence tag; the card defers to the base model | Licence statement |
| <a id="r25"></a>25 | [Muse-Glimmer-1.5-30B-UD-Q4_K_XL-loom](https://huggingface.co/loom-fun/Muse-Glimmer-1.5-30B-UD-Q4_K_XL-loom/blob/f9c2605dc4ebf74df66d73342575b9e2718769b8/README.md); runtime [ROCm/hrx-system](https://github.com/ROCm/hrx-system/tree/ca2bea57ff07ab64cc8ec3b6ce21e08dd39e349b) | loom-fun; AMD | 2026-12-22 | Package MIT, runtime Apache-2.0 with LLVM exceptions | Published speeds and method, features |
| <a id="r26"></a>26 | [hipEngine](https://github.com/shisa-ai/hipEngine/tree/9306d234493de30e291e44f3f785370e46df2194) | Shisa AI | 2026-12-24 | AGPL-3.0 | Published speeds only. **Do not copy** |
| <a id="r27"></a>27 | [muse-inference: ROCm guide](https://github.com/meta-models/muse-inference/blob/2593f4f4ffe11e0786decd688aa620b3f4abf5c8/docs/rocm.md) | Meta | 2026-12-22 | Apache-2.0 | Published speeds when drafting 7 and 15 |
| <a id="r28"></a>28 | [strix-llama.cpp](https://github.com/halo-box/strix-llama.cpp/tree/0d74e79f9a7c06806e15ae029ca9e3b841b21031) | halo-box | 2026-12-16 | MIT | Row splitting on Vulkan, adaptive drafts, the HIP batching bug. **Code used:** the constant `mul_mat_vec_pipeline_cols`, three array sizes and an assert bound, in patch 0001 |
| <a id="r29"></a>29 | [llama.cpp fork, branch strix-halo-vulkan](https://github.com/Nathanw1014/llama.cpp/tree/629d2f7b45285e3f7556648c50c167159c532476) | Nathanw1014 | 2026-10-25 | MIT | Vulkan tuning for this chip; splits columns into groups of 8, as patch 0002 does. No code used |
| <a id="r30"></a>30 | [I ran Meta's Muse Glimmer 1.5 on an NVIDIA DGX Spark and compared it with 1.0](https://dev.classmethod.jp/en/articles/dgx-spark-muse-glimmer-1-5-first-touch/) | Classmethod | 2026-12-19 | None stated | Independent test of tokens per step with 15 drafts |

### Hardware

| No. | Source | Author or project | Date | Licence | Used for |
| ---: | --- | --- | --- | --- | --- |
| <a id="r31"></a>31 | ["RDNA3.5" Instruction Set Architecture Reference Guide](https://gpuopen.com/download/rdna35_instruction_set_architecture.pdf) | AMD | 2024-07-23 | AMD Specification Agreement: cite, do not reproduce | Matrix instructions, lane rules, cache hints |
| <a id="r32"></a>32 | [AMD GPU specifications](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html), ROCm 10.2.0 | AMD | undated | Not checked: link only | Compute units, caches, local memory |
| <a id="r33"></a>33 | [RDNA3 dense WMMA builtins](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/rdna/rdna3-dense-wmma-builtins.html) | AMD | undated | Not checked: link only | Matrix builtins and their rates |
| <a id="r34"></a>34 | [AMD Ryzen AI Max+ PRO 495](https://www.amd.com/en/products/processors/laptop/ryzen-pro/ai-max-pro-400-series/amd-ryzen-ai-max-plus-pro-495.html) | AMD | undated | Not checked: link only | Clock and memory speed |
| <a id="r35"></a>35 | [vla-hip: Real-Time Vision-Language-Action Inference on an AMD APU](https://arxiv.org/abs/2612.13120v1), table 1 | Alex He, Andy Luo (AMD) | 2026-12-08 | arXiv non-exclusive licence: cite, do not copy | Measured matrix and memory rates of the Radeon 8060S |
| <a id="r36"></a>36 | LLVM: [`AMDGPUTargetParser.cpp`](https://github.com/llvm/llvm-project/blob/ae6dd359c9c8591c07598b339902205c464c8b7f/llvm/lib/TargetParser/AMDGPUTargetParser.cpp#L434-L453), [`AMDGPUBaseInfo.cpp`](https://github.com/llvm/llvm-project/blob/ae6dd359c9c8591c07598b339902205c464c8b7f/llvm/lib/Target/AMDGPU/Utils/AMDGPUBaseInfo.cpp#L1455-L1462) | LLVM project | 2026-12 | Apache-2.0 with LLVM exceptions | Registers and waves |
| <a id="r37"></a>37 | Linux: [`amdgpu_drv.c`, lines 303 to 309](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/drivers/gpu/drm/amd/amdgpu/amdgpu_drv.c#L303-L309) | Linux kernel | 2026-12 | MIT header in this file; the kernel is GPL-2.0 | `gttsize` is deprecated |
| <a id="r38"></a>38 | [Strix Halo local LLM setup](https://github.com/hogeheer499-commits/strix-halo-guide/blob/06c4400bb300f89fb22aab33373b54e7bcb9b890/STRIX_HALO_LOCAL_LLM_SETUP.md) | hogeheer499-commits | 2026-12 | MIT | BIOS memory setting, IOMMU trade-offs |

### ROCm

| No. | Source | Author or project | Date | Licence | Used for |
| ---: | --- | --- | --- | --- | --- |
| <a id="r39"></a>39 | [TheRock issue 9228: R9700 (gfx1201) decode throughput is bimodal](https://github.com/ROCm/TheRock/issues/9228) | ROCm/TheRock | 2026-06-11 | None stated | Origin of the queue setting; another GPU |
| <a id="r40"></a>40 | [AMD's apt repository for ROCm](https://stable.repo.amd.com/rocm/core/packages/ubuntu2204/dists/stable/InRelease), index of 2026-11-12 | AMD | 2026-11-12 | Per package | Package sizes, computed from the index; its signature was checked with [AMD's key](https://stable.repo.amd.com/rocm/gpg/packages.gpg) |
| <a id="r41"></a>41 | [`rocm/dev-ubuntu-24.04:10.2.0-full`](https://hub.docker.com/r/rocm/dev-ubuntu-24.04) | AMD | 2026-11-18 | Per package | Size of the image for all GPUs |
| <a id="r42"></a>42 | [ROCm 10.2.0 compatibility matrix](https://rocm.docs.amd.com/en/docs-10.2.0/compatibility/compatibility-matrix.html) | AMD | 2026-11 | Not checked: link only | Supported chips |
| <a id="r43"></a>43 | [llamacpp-rocm, build of 2026-12-24](https://github.com/lemonade-sdk/llamacpp-rocm/actions/runs/51590577719) | Lemonade | 2026-12-24 | MIT | Build time for `gfx1151` on a hosted runner |
| <a id="r44"></a>44 | [TheRock issue 10959: Compute queue stalls with work pending](https://github.com/ROCm/TheRock/issues/10959) | lhl | 2026-12-24 | None stated | The queue stall. Its reproducer is AGPL-3.0: **do not copy** |
| <a id="r45"></a>45 | [TheRock issue 9243: 128K prefill queue stops retiring](https://github.com/ROCm/TheRock/issues/9243) | lhl | 2026-07-16 | None stated | The same symptom with long prompts |

### Lemonade

| No. | Source | Author or project | Date | Licence | Used for |
| ---: | --- | --- | --- | --- | --- |
| <a id="r46"></a>46 | [`server_models.json`, v2026.52.0](https://github.com/lemonade-sdk/lemonade/blob/de8703659375807591ec8e4ec0cee7c421f988a9/src/cpp/resources/server_models.json); [main at f3fbf79f](https://github.com/lemonade-sdk/lemonade/blob/f3fbf79f1a9b597130554910b369d8959c749987/src/cpp/resources/server_models.json) | Lemonade | 2026-12 | Apache-2.0 | Which version lists the model |
| <a id="r47"></a>47 | [Configuration: backend binary selection](https://github.com/lemonade-sdk/lemonade/blob/de8703659375807591ec8e4ec0cee7c421f988a9/docs/guide/configuration/README.md) | Lemonade | 2026-12 | Apache-2.0 | Using our own build |
| <a id="r48"></a>48 | [`llamacpp_server.cpp`, lines 667 to 699](https://github.com/lemonade-sdk/lemonade/blob/de8703659375807591ec8e4ec0cee7c421f988a9/src/cpp/server/backends/llamacpp/llamacpp_server.cpp#L667-L699) | Lemonade | 2026-12 | Apache-2.0 | Library path order |
| <a id="r49"></a>49 | [gfx1151 on Linux](https://github.com/lemonade-sdk/lemonade/blob/de8703659375807591ec8e4ec0cee7c421f988a9/docs/gfx1151_linux.html) | Lemonade | 2026-12 | Apache-2.0 | Kernel version for ROCm |
| <a id="r50"></a>50 | [Adding a backend](https://github.com/lemonade-sdk/lemonade/blob/de8703659375807591ec8e4ec0cee7c421f988a9/docs/dev/adding-a-backend.md) and [Spec-driven development](https://github.com/lemonade-sdk/lemonade/blob/de8703659375807591ec8e4ec0cee7c421f988a9/docs/dev/spec-driven-dev.md) | Lemonade | 2026-12 | Apache-2.0 | Rules for contributed backends |
| <a id="r51"></a>51 | [Pull request 4029: add the halobox container backend](https://github.com/lemonade-sdk/lemonade/pull/4029) | Lemonade | 2026-11-04 | Apache-2.0 | The example to follow |
| <a id="r52"></a>52 | [AI content policy](https://github.com/lemonade-sdk/lemonade/blob/de8703659375807591ec8e4ec0cee7c421f988a9/docs/dev/ai-content-policy.md) | Lemonade | 2026-12 | Apache-2.0 | Who may write proposals |

### Others

| No. | Source | Author or project | Date | Licence | Used for |
| ---: | --- | --- | --- | --- | --- |
| <a id="r53"></a>53 | [Muse Glimmer 1.5's Chat Template Invalidates Your Prompt Cache at Midnight](https://doug.sh/posts/glimmer-prompt-cache-midnight/) | Doug Calobrisi | 2026-12-19 | None stated | The date in the template |
| <a id="r54"></a>54 | [LM Studio CLI: runtime](https://lmstudio.ai/docs/cli/runtime/runtime) | LM Studio | undated | Not checked: link only | No option for a custom runtime |
| <a id="r55"></a>55 | [`llama_binary.go`](https://github.com/ollama/ollama/blob/74d2531df97827c4dad9e3fd1d4954eadd41d9c4/llm/llama_binary.go) | Ollama | 2026-12-24 | MIT | Where Ollama looks for its server |

### HIP kernel study

| No. | Source | Author or project | Date | Licence | Used for |
| ---: | --- | --- | --- | --- | --- |
| <a id="r56"></a>56 | `llama.cpp` tag `b13489` ([`ggml-cuda.cu`](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-cuda/ggml-cuda.cu), [`graph.cuh`](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-cuda/graph.cuh), [`mm.cu`](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-cuda/mm.cu), [`quantize.cu`](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-cuda/quantize.cu), [`ggml-hip/CMakeLists.txt`](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/ggml/src/ggml-hip/CMakeLists.txt), [`tests/test-backend-ops/`](https://github.com/ggml-org/llama.cpp/tree/b4db4ebf88c515e9d525c4065748741e0912e829/tests/test-backend-ops)) | ggml-org (`Copyright (c) 2023-2026 The ggml authors`) | 2026-12-18 | MIT | HIP dispatch, quantizer, buffer lifecycle, graph capture, build flags, tests |
| <a id="r57"></a>57 | `muse-glimmer-gufo-extension` ([`hip/`](https://github.com/franzmoca/muse-glimmer-gufo-extension/tree/ac5b641629477d4505e1bc6d734a4f735282b8fb/hip), [`LICENSE`](https://github.com/franzmoca/muse-glimmer-gufo-extension/blob/ac5b641629477d4505e1bc6d734a4f735282b8fb/LICENSE), [`LICENSES/`](https://github.com/franzmoca/muse-glimmer-gufo-extension/tree/ac5b641629477d4505e1bc6d734a4f735282b8fb/LICENSES)) | Francesco Moca | 2026-12-24 | MIT (`hip/` has no per-file headers; `unicode_tables.cpp` is Unicode-3.0) | 16-row INT8-WMMA kernel structure, uniform `Q4_K` check, `GroupRows` packing |
| <a id="r58"></a>58 | [TheRock issue 10272: 4-bit WMMA kernel ~4x slower on ROCm 10.0](https://github.com/ROCm/TheRock/issues/10272) | ROCm/TheRock | 2026-12 | None stated | Shared-memory alignment regression on Windows; explicit `__align__(16)` |
| <a id="r59"></a>59 | [TheRock issue 10702: WMMA result depends on the sign of zero](https://github.com/ROCm/TheRock/issues/10702) | ROCm/TheRock | 2026-12 | None stated | Reported FP16 WMMA sensitivity to signed zero. Possible explanation for the observed attention differences |

## Sources that could not be opened

Nothing in these documents relies on them.

| Source | Problem | What it was cited for |
| --- | --- | --- |
| [r/LocalLLaMA: Strix Halo NPU performance compared to GPU](https://www.reddit.com/r/LocalLLaMA/comments/1rj3i8m/strix_halo_npu_performance_compared_to_gpu_and/) | HTTP 403 | Slowdown when the NPU drafts |
| [r/StrixHalo: Two guides said disable the IOMMU](https://www.reddit.com/r/StrixHalo/comments/1v4egd0/two_guides_said_disable_the_iommu_on_strix_halo_i/) | HTTP 403 | Faster prompt reading with the IOMMU off |
| A test of the model on a Radeon RX 7900 XTX (66 to 88 tok/s, LiveCodeBench 83.3%) | No source found | Comparison |
| A DGX Spark result of 53.1 tok/s at 512K context in SGLang | No source found | Comparison |
