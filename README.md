# muse-glimmer-strix-halo-go-faster

**Patches that make Meta's Muse Glimmer 1.5 30B faster in llama.cpp's `llama-server` on AMD Strix Halo (Radeon 8060S) and Gorgon Halo (Radeon 8065S), on Linux.** They add HIP kernels and better drafting to llama.cpp b13489. Meta's GGUF files are used unchanged.

- **Time saved:** four coding agents working at once finish four small tasks in **10 minutes**, instead of 24 with stock Vulkan or 18 with stock HIP. One agent needs **15 minutes** for them, instead of 25 with stock Vulkan.
- **Writing code:** **132 tok/s** with one agent, **254 tok/s** in total with four.
- **Status:** a prototype. There is no ready-made build yet, but you can [build it yourself](#build-it-yourself) with one script.

| | Stock Vulkan, 4 agents | Stock HIP, 4 agents | This build, 4 agents | Stock Vulkan, 1 agent | This build, 1 agent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Writing code, tok/s | 79 | 119 | **254** | 63 | **132** |
| Thinking, tok/s | 38 | 57 | **127** | 30 | **49** |
| Reading, tok/s | 340 | 390 | **510** | 370 | **570** |
| Minutes for all four tasks | 24 | 18 | **10** | 25 | **15** |
| Longest pause while another agent's prompt is read, s | 18 | 16 | **3.5** | - | - |
| Peak GPU memory, GiB | 28 | 26 | 27 | 28 | 27 |

- **Runs:** means of ten per setting, five seed sets on each of two machines (Ryzen AI Max+ 395 and PRO 495). `Q4_K` weights with Meta's draft model, opencode, thinking `high`, temperature 1.0. [All 50 runs](results/2026-12-27-stock-comparison/README.md).
- **Minutes saved, 95% interval:** 13.7 (12.1 to 15.3) against stock Vulkan and 8.1 (6.6 to 9.7) against stock HIP with four agents; 10.5 (9.5 to 11.5) against stock Vulkan with one.
- **With four agents, tok/s are totals,** taken while all four write and none reads. Divide by 4 for one agent. Reading runs from the request to the first token, for prompts above 64 new tokens; with four agents it includes waiting for the others.
- **Drafts per step:** stock guesses a plain chain of 6 tokens, the value we use daily. This build guesses a tree of up to 15 for one writer, or 7 each for two to four. For stock HIP with four agents we compared only 3 and 6. One agent on stock HIP was not run, so the one-agent gain is not against the best stock setting.
- **Your work may gain less:** these are four small coding tasks, and we chose this build's draft settings on the same four.

More tables, for both GPUs and for short and long prompts: [performance](docs/performance.md).

## Highlights

Each change was measured on its own, most on one machine with few runs. The gains do not add up.

| Change | What it does | Gain |
| --- | --- | --- |
| [Packed kernel](patches/hip/README.md#the-uniform-kernel-0002-to-0005) | Checks long drafts faster | 16-row step in 85.5 instead of 115.6 ms (two runs) |
| [Reading kernel](patches/hip/README.md#fusion-inside-the-wide-kernel-0009-to-0014) | Reads prompts in batches of up to 512 tokens | 616 instead of 461 tok/s at 2K tokens (6 reads) |
| [Draft trees](patches/server/README.md#draft-branch-trees-0019-to-0025) | Adds backup guesses beside the first one | Thinking: +30% tokens per step with one agent, +12% with four; code +1 to +2% |
| [Drafts by busy agents](patches/server/README.md#draft-length-by-busy-slots-0002) | Lets four writers draft 7 tokens each, not 3 | Code: 197 instead of 125 tok/s with four agents (few runs) |
| [Packing in place](patches/hip/README.md#packing-weights-in-place-0019-to-0021) | Keeps one copy of the weights, not two | 13.6 GiB less than our earlier builds |
| [Grouped attention](patches/hip/README.md#grouped-attention-0015-to-0016) and [column groups](patches/hip/README.md#column-groups-0017-to-0018) | Read the KV cache less often; split wide steps | Four-agent step at 40K tokens: 13% and 4% shorter |
| [Cheaper turns](patches/server/README.md#cheaper-turns-and-safe-restore-0016-to-0018) | Saves the state less often between requests | About 3% less total time with four agents |

## Prefill Optimization (Phases 0–3: Lossless HIP, Opt-In W4A4 `IU4`, and XDNA2 NPU)

On top of the `everything` (`ev4-replay`) integration baseline, Phases 0–3 target cold prompt-processing (prefill) on `gfx1151` while leaving decode (`M < 256`) and DFlash2 branch-tree verification untouched (`0.0000` decode KLD, `0` register spills across all audited kernels). Full technical write-up: [reports/prefill-p0-p3-gfx1151.md](reports/prefill-p0-p3-gfx1151.md).

### `llama-bench` Prefill & Decode (Gorgon Halo, `gfx1151`, ROCm 10.2, `-ngl 99 -fa on -lm none -b 1024 -ub 1024 -r 3`)

| Build / Mode | Host Config | `pp512` (t/s) | `pp2048` (t/s) | `pp8192` (t/s) | `pp16384` (t/s) | `pp32768` (t/s) | `tg64` (t/s) | Quality (`c2048` / `c4096`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `ev4-replay` (baseline) | IOMMU ON / `iommu=pt` | 701.72 | 674.84 (`670.85` pt) | 641.79 | — | 580.93 | 15.00 | Reference |
| `ev4-replay` (baseline) | `amd_iommu=off` | 719.58 | 690.25 | 657.17 | — | 603.09 | 14.89 | Reference |
| `prefill-p1-v3` (Phase 1, lossless) | IOMMU ON | 703.75 | 758.67 (+12.4%) | 714.99 (+11.4%) | — | 640.66 (+10.3%) | 15.01 | `0.0000` KLD (`100.0%` Top-1) |
| **`next-all` Lossless (`IU4=0`, `f16` KV)** | `iommu=pt`, `DPM=high` | 717.43 | **766.35** (+14.2%) | **730.41** (+13.8%) | **711.52** | **683.10** (**+17.6%**) | **15.02** | `0.00007` / `0.00020` KLD (`99.85%` / `99.68%` Top-1) |
| `prefill-p1p2-v3` (P1 V3 + P2 V7, `IU4=1`) | `iommu=pt`, `DPM=high` | 1,122.75 | 1,173.05 (+74.9%) | 1,073.01 (+67.2%) | 1,010.57 | 918.22 (+58.1%) | 15.01 | `G=256` opt-in (`100%` 64K NIAH) |
| `next-all` IU4 FFN-only (`IU4=1, ATTN=0`) | `iommu=pt`, `DPM=high` | 1,164.74 | 1,199.99 (+78.9%) | 1,130.35 (+76.1%) | 1,093.86 | 1,012.92 (+74.4%) | 15.02 | `0.0573` / `0.0238` KLD (`93.98%` / `96.73%` Top-1) |
| `next-all` IU4 FFN+Attn (`IU4=1, ATTN=1`, `f16` KV) | `iommu=pt`, `DPM=high` | 1,347.07 | 1,318.75 | 1,222.60 | 1,165.36 | 1,094.85 | 15.01 | `0.0806` / `0.0356` KLD (3/3 64K NIAH) |
| **`next-all-v2` IU4 FFN+Attn (`IU4=1, ATTN=1`, `f16` KV)** | `iommu=pt`, `DPM=high` | **1,347.6** (**+92.0%**) | **1,353.5** (**+101.8%**) | **1,267.5** (**+97.5%**) | **1,217.0** | **1,139.8** (**+96.2%**) | **15.02** | `0.0820` / `0.0372` KLD (**3/3 100% 64K NIAH**, `0.0000` decode) |
| **`next-all-v2` IU4 FFN+Attn + Split `F16`-SWA / `Q8_0`-Global KV** | `iommu=pt`, `DPM=high` | **1,345.1** | **1,337.5** (+4.3% vs all-`Q8_0`) | **1,239.9** (+5.4%) | **1,176.3** (+6.3%) | **1,079.5** (+6.1%) | **14.95** | Split KV: `0.000088` `c2048` / `0.000078` `M=16` (`1.5×–4.5×` lower KLD) |

- **85.35 TOPS** sustained on IU4 FFN (`fused_glu_kernel` **87.01 TOPS**, `ffn_down` **82.22 TOPS**) — **2.12×** faster than baseline FP16 WMMA FFN (`40.32 TF`), reaching **76.7%** of the `111.3 TOPS` `v_wmma_i32_16x16x16_iu4` hardware ceiling ([bench/wmma_gfx1151_roofline.hip](bench/wmma_gfx1151_roofline.hip)).
- **Unified `next-all-v2` additions**: `fakv16` (`VGPR=190/192`, `0` spills) long-context GQA16 prefill FlashAttention, `Q_norm/K_norm → RoPE` fusion, `SIGMOID*attn_out + colscale F16` fusion (`o_proj`), Wave 3A+3B fused `SIGMOID(q_gate)*attn_out → o_proj` + single-launch dual `[attn_gate; attn_q]` IU4 GEMM (`VGPR=172`, `0` spills), opt-in `LLAMA_IU4_ATTN=1`, and Wave 4 **Split `F16` SWA-2048 (39L) / `Q8_0` Global-13 KV** + fused `rms_norm_mul_rope_set_rows_q8_0` (`+6.1%–6.3%` at 16K–32K over all-`Q8_0` KV, `1.5×–4.5×` lower KLD, and `+23.0%` 35K DFlash2 decode on Strix Halo: `40.4 → 49.7 t/s`).
- **Dead Ends & Negative Results (Do Not Repeat)**: documented with exact measured numbers & root causes in [reports/prefill-p0-p3-gfx1151.md#dead-ends--negative-results-do-not-repeat](reports/prefill-p0-p3-gfx1151.md#dead-ends--negative-results-do-not-repeat).

### Forced-Output OpenCode DFlash2 Replays (Gorgon Halo, `--spec-draft-branch`)

| Workload | Build | Total | Prompt Reading | Writing (Think / Code) | Step Medians | `>1.0s` Pauses (Max) | Speedup vs `master` |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| **1-Agent (`s15`, `w1-short`)** | `master` (`0d74e79f9`) | 275.32s | 65.09s | 37.95 t/s (19.9 / 74.2) | 152.3 ms | 0 (0.440s) | 1.00× |
| | `ev4-replay` (`everything`) | 160.77s | 44.24s | 68.7 t/s (39.6 / 119.2) | 98.9 ms | 0 (0.312s) | 1.71× |
| | `prefill-p1p2-v3-replay` (`IU4=1`) | 146.36s | 30.67s (-30.7%) | 69.2 t/s (39.8 / 120.5) | 98.3 ms | 0 (0.307s) | 1.88× |
| | **`next-all-replay`** (`IU4=1, ATTN=1`) | **144.91s** | **28.58s** (**-35.4%**) | **68.8 t/s** (39.5 / 119.8) | **98.6 ms** | **0 (0.308s)** | **1.90×** |
| **4-Agent (`t15_7`, `w4-short`)** | `master` (`s7`, `0d74e79f9`) | 286.32s | 114.46s | 65.8 t/s (44.5 / 88.8) | 140.3 / 172.6 / 212.9 / 243.4 ms | 114 (1.745s) | 1.00× |
| | `ev4-replay` (`everything`) | 160.48s | 69.74s | 127.9 t/s (89.8 / 167.9) | 100.8 / 103.8 / 124.1 / 134.8 ms | 39 (1.167s) | 1.78× |
| | `prefill-p1p2-v3-replay` (`IU4=1`) | 135.95s | 49.12s (-29.6%) | 133.6 t/s (94.7 / 174.1) | 99.2 / 102.3 / 115.5 / 125.2 ms | 0 (0.838s) | 2.11× |
| | **`next-all-replay`** (`IU4=1, ATTN=1`) | **135.18s** | **46.17s** (**-33.8%**) | **130.3 t/s** (91.7 / 170.5) | **99.7 / 102.8 / 121.7 / 129.5 ms** | **0 (0.813s)** | **2.12×** |

### Phase 3 XDNA2 NPU Co-Prefill Experiment (Mixed Results by TDP Envelope)

We built full-K accumulating 32-core AIE2P `W4A4 G=256` XDNA2 kernels (`17.74 TOPS` gate/up, `17.67 TOPS` down) behind opt-in `LLAMA_NPU_COPREFILL=1` (`split_m=256`, `LLAMA_NPU_MIN_M=1280`, `-b 2048 -ub 2048`) to split prefill batches across iGPU + NPU simultaneously:

- **Lower-TDP Strix Halo (~94–105 W)**: **+7.41% net speedup** on `pp2048` (`870.99 → 935.54 t/s`) and **+7.30%** on `pp8192` (`801.64 → 860.14 t/s`), with `0.0000` decode KLD and `PPL ratio = 0.9978` vs GPU-only IU4.
- **High-TDP Gorgon Halo (`auto` DPM, `iommu=pt`)**: activating `amdxdna` triggered a **~119 W `amd_pmf` power clamp**, dropping iGPU `sclk` by **221–548 MHz** (`2922–2959 → 2411–2701 MHz`) and regressing prefill (`-5.3%` to `-12.1%` at `-ub 2048`, `-32.8%` at `-ub 1024`).
- **Gorgon Halo with `DPM=high` + `platform_profile=performance`**: completely recovered iGPU `sclk` to **`2,974 MHz`** (`1,049.63 t/s` `pp2048`, **+1.4%** vs `-ub 2048` GPU-only `1,035.49 t/s`), but sustained `pp8192` still trailed by **-5.5%** (`897.12` vs `949.35 t/s`) due to shared LPDDR5X bandwidth contention and ~10 W lower average GPU power (`126.7 W` vs `136.4 W`).
- **Takeaway**: Pure-GPU Phase 2 V7 `IU4` (`1,173.05 t/s` `pp2048` / `1,010.57 t/s` `pp16384`) is the clear winner on high-TDP Gorgon Halo, whereas XDNA2 NPU co-prefill shines on lower-TDP Strix Halo (~95–105 W) or non-competing sidecar workloads.

### Prefill Runtime Flags & Host Tuning Notes

- **Default (Lossless Phase 1 V3)**: `LLAMA_IU4_PREFILL=0` and `LLAMA_NPU_COPREFILL=0` by default (`0.0000` KLD). Use `-b 1024 -ub 1024 --no-mmap`.
- **Opt-In Fast W4A4 Prefill**: set `LLAMA_IU4_PREFILL=1` for FFN-only (`1,200 t/s` `pp2048`), and add `LLAMA_IU4_ATTN=1` for FFN+Attn (`q/q_gate/o`, `1,347 t/s` `pp512` / `1,319 t/s` `pp2048`, 3/3 64K NIAH, `0.0000` decode KLD). Optional: `LLAMA_IU4_GROUP=256|128`, `LLAMA_IU4_MIN_M=256`, `LLAMA_IU4_SKIP_LAYERS`, `LLAMA_IU4_SKIP_PROJ`.
- **Split `F16` SWA / `Q8_0` Global-13 KV-Cache**: pass `-ctk q8_0 -ctv q8_0` — automatically keeps the 39 MALL-resident SWA-2048 layers in `F16` and quantizes only the 13 Global layers to `Q8_0` (`0.000088` `c2048` / `0.000078` `M=16` KLD, `+6.1%–6.3%` at 16K–32K over all-`Q8_0`, and `+23.0%` DFlash2 decode at 35K context; set `LLAMA_KV_SWA_QUANT=1` to opt out).
- **Opt-In XDNA2 NPU Co-Prefill**: set `LLAMA_IU4_PREFILL=1 LLAMA_NPU_COPREFILL=1 LLAMA_NPU_XCLBIN_DIR=<dir>` with `-b 2048 -ub 2048` (requires `iommu=pt` and `RLIMIT_MEMLOCK` >= 64 MiB — e.g. `<user> - memlock unlimited` in `/etc/security/limits.d/99-npu-memlock.conf`). Build the XDNA2 `.xclbin`s and `libglimmer_npu_xdna2.so` from source via [npu/README.md](npu/README.md).
- **IOMMU & DPM**: `amd_iommu=off` adds +7.9–8.4% on pure-GPU IU4 over `iommu=pt`, but hard-disables `amdxdna`. Pinning `power_dpm_force_performance_level=high` keeps `sclk` at `2996–3000 MHz`.
- **Delta patches** (against `cazlo/strix-llama.cpp` `everything` `4ca07960a`): **[patches/next-all-delta.patch](patches/next-all-delta.patch)** (recommended unified `next-all` patch combining all GPU + `fakv16` + `IU4_ATTN` + `Q8_0` KV gains), plus individual phase deltas [patches/prefill-p1-v3-delta.patch](patches/prefill-p1-v3-delta.patch), [patches/prefill-p2-v7-delta.patch](patches/prefill-p2-v7-delta.patch), [patches/p1p2-fix.patch](patches/p1p2-fix.patch), [patches/prefill-p3-npu-only.patch](patches/prefill-p3-npu-only.patch), and [patches/prefill-p1p2p3-delta.patch](patches/prefill-p1p2p3-delta.patch).

## Build it yourself

You need:

- Linux 6.18.4 or newer, with access to `/dev/kfd` and `/dev/dri/renderD*`
- `git` and rootless `podman`; ROCm comes with the build container
- the target and draft files (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, `dflash-...`) from [Meta's repository](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF); put both into the cloned folder before you run the last command

An open AMD report describes GPU hangs on this chip. **Read the [note](packaging/hip/README.md) before you start the server.**

> **Official builds are pending, probably on GitHub's container registry (GHCR). Until then, build it yourself:**

```bash
git clone https://github.com/cazlo/muse-glimmer-strix-halo-go-faster && cd muse-glimmer-strix-halo-go-faster
sed -i '/^@@ -18,6 +18,7 @@$/,+7d' patches/server/0013-speculative-draft-temp-table.patch
args=(); for p in patches/hip/00{01..14}-*.patch \
  patches/server/00{01..06}-*.patch patches/server/00{08..18}-*.patch \
  patches/hip/00{15..18}-*.patch patches/server/00{19..25}-*.patch \
  patches/hip/00{19..21}-*.patch; do args+=(--patch "$p"); done
packaging/hip/build.sh --out out/hip --jobs 12 "${args[@]}"

GGML_HIP_GLIMMER_Q4K=1 GGML_HIP_GLIMMER_Q4K_INPLACE=1 GGML_HIP_FEW_WIDE=1 \
GGML_HIP_GLIMMER_Q4K_WIDE=1 GGML_HIP_GLIMMER_Q4K_WIDE_FUSE=1 \
GGML_HIP_GLIMMER_Q4K_WIDE_FUSE_ROUND=1 GGML_HIP_FATTN_GQA16=1 \
GGML_HIP_GLIMMER_STEP_GROUPS=1 GGML_HIP_GLIMMER_Q4K_WIDE_O=1 \
LLAMA_KV_STREAM_GAPS=1 LLAMA_SERVER_TOK_CACHE=1 LLAMA_SERVER_FULL_PIECES=1 \
LLAMA_SERVER_LAZY_SAMPLER_COPY=1 LLAMA_STATE_JOIN_READS=1 \
LLAMA_SERVER_CKPT_SPACING=1024 LLAMA_SAMPLER_FAST_TOPK=1 \
out/hip/llama-server -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-type draft-dflash \
  --spec-draft-n-max 15 --spec-draft-n-by-slots 15,7,7,7 --spec-draft-rows-max 32 \
  --spec-draft-kv-unified --spec-draft-branch --spec-draft-sampling probabilistic \
  --parallel 4 --no-kv-unified --no-cache-idle-slots --ctx-size 524288 -b 512 -ub 512 \
  --jinja --host 127.0.0.1 --port 18080
```

The build took about 4 minutes with 12 jobs on Gorgon Halo; the first one also makes the container image. The kernels are on when the log shows these lines, the last one with the first prompt:

- `draft length with 1 to 4 slots in a step: 15, 7, 7, 7 (at most 32 rows)`
- `speculative draft branch trees enabled`
- `GGML_HIP_GLIMMER_Q4K_WIDE_FUSE: first fused gate/up/SwiGLU`

Good to know:

- **One command for one to four agents,** with 131,072 tokens of context each. Our runs used temperature 1.0, top-p 0.95 and top-k 64. At temperature 0 the tree uses fixed guesses only.
- **Images:** add `--mmproj` with Meta's vision file. Our runs had it loaded, and the 27 GiB include it.
- **Without a draft model,** leave out `GGML_HIP_GLIMMER_Q4K_INPLACE=1`. With it, writing is 6.1 times slower than stock HIP (2.36 against 14.37 tok/s).
- **For trusted users only:** with `--spec-draft-kv-unified`, one request can influence the drafts of another. Leave it out if that matters; it costs speed.

What each switch does: [patches and switches](patches/README.md).

## Known limits

- **Prototype** for llama.cpp b13489, tested on one machine of each kind. Not a release.
- **Quality:** every setting, stock included, passed all its tasks (200 of 200, with 2,000 hidden tests). So these tasks cannot show a small quality difference. Replies can differ from stock's.
- **Accuracy at 60K tokens:** grouped attention misses our limit there (mean KL 7.96e-4 at 8 rows, limit 4.2e-4). It passed at 130K. Two older, smaller misses are [on record](docs/performance.md#accuracy-and-recorded-misses).
- **Packing in place costs a little time:** 0.7 to 1.9% in short replays, above our limit of 0.5%. The first answer after loading is slower too.

## More

- **Results:** [performance and accuracy](docs/performance.md), [Phase 0–3 prefill report](reports/prefill-p0-p3-gfx1151.md), [50 runs against stock](results/2026-12-27-stock-comparison/README.md), [all results](results/)
- **Without our patches:** [settings for stock llama.cpp](docs/stock-llamacpp.md), [other projects that run this model fast on this chip](docs/other-engines.md)
- **Background:** [history and Vulkan prototype](docs/history-and-vulkan.md), [design](docs/design/muse-glimmer-1.5-gfx1151.md), [architecture](docs/architecture.md), [roadmap](docs/roadmap.md), [references](docs/references.md), [corrections](docs/corrections.md)
- **For developers:** [patches](patches/README.md), [HIP build](packaging/hip/README.md), [benchmark scripts](bench/README.md), [correctness checks](reference/README.md), [rules for coding agents](AGENTS.md)

## Licence

[MIT](LICENSE). The patches contain code from llama.cpp, also [MIT](LICENSES/llama.cpp.txt). Model weights are not included; they are Apache-2.0 and come with Meta's usage policy [[4]](docs/references.md#r4). Not affiliated with AMD, Meta, Lemonade or llama.cpp. Written and checked with AI models ([credits](docs/references.md#credits)).
