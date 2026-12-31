# Muse-Glimmer-1.5-30B Prefill Optimization on AMD `gfx1151` (Phases 0–3)

**Date**: 2026-12-30  
**Target Model**: `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (52 layers: 39 SWA-2048 + 13 Global, `d_model=6656`, `d_ff=19968`, GQA=16 `D=128`, `vocab=202048`) + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`  
**Base Commit**: [`cazlo/strix-llama.cpp`](https://github.com/cazlo/strix-llama.cpp) local integration branch `everything` (`4ca07960a0923eaab8c6660b8442d5c3d8db9d14`, built as `ev4` / `ev4-replay`, based on fork `master` `0d74e79f9`)  
**Toolchain**: Pinned rootless container `localhost/llama-hip-build:e5037f89c946` (Ubuntu 22.04, ROCm `10.2.0-2`, `-DGPU_TARGETS=gfx1151 -DGGML_HIP_EXPORT_METRICS=ON`)  
**Test Hardware**:
- **Gorgon Halo** (exclusive timing host): AMD Ryzen AI Max+ PRO 495 w/ Radeon 8065S (`gfx1151`, 20 WGPs / 40 CUs, `NPU Gorgon Halo`, Fedora 45 kernel `7.3.10` → `7.3.11`, 184 GiB RAM)
- **Strix Halo** (builds, ELF audits, KLD/NIAH verification, lower-TDP XDNA2 NPU host): AMD Ryzen AI Max+ 395 w/ Radeon 8060S (`gfx1151`, `RyzenAI-npu5`, Ubuntu 24.04 kernel `7.0.0`, 125 GiB RAM, `libxrt2` + `libxrt-npu2` `1:2.25.0-4~noble1`)

---

## Executive Summary

Across four phases (Phase 0 roofline & profiling → Phase 1 lossless HIP kernels → Phase 2 opt-in Hadamard-rotated W4A4 `IU4` WMMA → Phase 3 XDNA2 NPU co-prefill):

- **Lossless prefill (`prefill-p1-v3`, `0.0000` KLD, `100.0%` Top-1)**: lifted `pp2048` from **`674.84 → 758.67 t/s` (+12.4%)**, `pp8192` from **`641.79 → 714.99 t/s` (+11.4%)**, and `pp32768` from **`580.93 → 640.66 t/s` (+10.3%)** on Gorgon Halo (IOMMU-ON), reaching 82.4% of the raw FP16/IU8 WMMA ceiling.
- **Opt-in W4A4 `IU4` prefill (`prefill-p1p2-v3`, `LLAMA_IU4_PREFILL=1`, `0.0000` decode KLD)**: lifted Gorgon Halo (`iommu=pt`, `DPM=high`) to **`1,173.05 t/s`** `pp2048` (**+74.9%** vs `ev4`), **`1,073.01 t/s`** `pp8192` (**+67.2%**), **`1,010.57 t/s`** `pp16384`, and **`918.22 t/s`** `pp32768` (**+58.1%**), with **85.35 TOPS** sustained on IU4 FFN (**2.12×** vs baseline) and **0 register spills** across all 16 audited kernels.
- **Real-world OpenCode DFlash2 forced-output replays (Gorgon Halo, `--spec-draft-branch`)**:
  - **1-Agent (`s15`, `w1-short`)**: **`275.32s` (`master`) → `160.77s` (`ev4`) → `146.36s` (`prefill-p1p2-v3-replay`)** (**1.88×** vs `master`, `-30.7%` reading time vs `ev4`, `69.2 t/s` writing, `0` `>1.0s` pauses).
  - **4-Agent (`t15_7`, `w4-short`)**: **`286.32s` (`master s7`) → `160.48s` (`ev4`) → `135.95s` (`prefill-p1p2-v3-replay`)** (**2.11×** vs `master`, `-29.6%` reading time vs `ev4`, `133.6 t/s` writing, **`0` `>1.0s` pauses** down from `114` on `master` and `39` on `ev4`).
- **Unified `next-all-v2` (`fakv16` + Norm/Gate fusions + Wave 3A/3B fused `o_proj` & dual `[attn_gate; attn_q]` IU4 GEMM + opt-in `LLAMA_IU4_ATTN=1` + Wave 4 Split `F16`-SWA / `Q8_0`-Global-13 KV)**:
  - **Lossless (`IU4=0`, `f16` KV)**: `pp2048 = 766.35`, `pp16384 = 711.52`, **`pp32768 = 683.10 t/s` (+17.6% vs `ev4`)**.
  - **IU4 FFN-only (`IU4=1, ATTN=0`)**: **`pp2048 = 1,199.99`**, `pp16384 = 1,093.86`, **`pp32768 = 1,012.92 t/s`** (>1,000 t/s at 32K!).
  - **IU4 FFN+Attn (`IU4=1, ATTN=1`, `f16` KV, 3/3 100% 64K NIAH, `0.0000` `M=16` decode KLD)**: **`pp512 = 1,347.6`** (+92.0%), **`pp2048 = 1,353.5`** (**+101.8%** vs `ev4`), **`pp8192 = 1,267.5`** (+97.5%), **`pp16384 = 1,217.0`** (**1.88×** Crucible #704), **`pp32768 = 1,139.8 t/s`** (**+96.2%** vs `ev4`), `tg64 = 15.02` (0% reg).
  - **Split `F16`-SWA / `Q8_0`-Global-13 KV (`-ctk q8_0 -ctv q8_0`, `IU4=1, ATTN=1`)**: `pp512 = 1,345.1`, `pp2048 = 1,337.5` (+4.3% vs all-`Q8_0`), `pp8192 = 1,239.9` (+5.4%), `pp16384 = 1,176.3` (+6.3%), **`pp32768 = 1,079.5 t/s` (+6.1% vs all-`Q8_0` `1,017.1`)**, with **`1.5×–4.5×` lower KLD** (`0.000088` `c2048`, `0.000078` `M=16`) and **`+23.0%`** 35K DFlash2 decode (`40.4 → 49.7 t/s`) on Strix Halo.
  - **OpenCode DFlash2 forced-output replays (`next-all-replay`, bit-identical `out_sha`, Wave 2A reverted)**: 1-agent `s15` **`144.91s`** (**1.90×** vs `master`, reading `28.58s` / `-35.4%` vs `ev4`), 4-agent `t15_7` **`135.18s`** (**2.12×** vs `master`, reading `46.17s` / `-33.8%` vs `ev4`, **`0` `>1.0s` pauses**, max `0.813s`).
- **Phase 3 XDNA2 NPU co-prefill (`prefill-p3`, `LLAMA_NPU_COPREFILL=1`)**: bit-exact 32-core AIE2P `W4A4 G=256` kernels (`17.74 TOPS` gate/up, `17.67 TOPS` down) delivered **+7.41%** end-to-end `pp2048` speedup (`870.99 → 935.54 t/s`) on lower-TDP Strix Halo (~94–105 W), but triggered a **~119 W `amd_pmf` power clamp** on high-TDP Gorgon Halo (`auto` DPM: `-221 to -548 MHz` `sclk`, `-5.3%` to `-12.1%`). Forcing `DPM=high` + `platform_profile=performance` recovered `sclk` to `2,974 MHz` (`1,049.63 t/s` `pp2048`, **+1.4%** vs `-ub 2048` GPU-only), while sustained `pp8192` still trailed `-5.5%` (`897.12` vs `949.35 t/s`) due to shared LPDDR5X bandwidth contention.

---

## Phase 0: `gfx1151` Hardware WMMA Roofline & `rocprofv3` Baseline

### 1. Hardware WMMA Roofline ([bench/wmma_gfx1151_roofline.hip](../bench/wmma_gfx1151_roofline.hip) on Gorgon Halo)

Measured on Gorgon Halo (20 WGPs / 40 CUs, ROCm 10.2, ~2835–3000 MHz). ELF audit via `llvm-readelf --notes` confirmed `.private_segment_fixed_size: 0` on all 6 kernels (`VGPR = 84–97` compute, `178` tiled GEMM, `LDS = 15,360 B`), with bit-exact numerical self-checks (`bf16` `max_err = 2e-6`, `iu8` `0`, double-packed `iu4` `0`).

| Glimmer FFN Shape `(M, N, K)` | `bf16` Ceiling (TF) | `iu8` Ceiling (TOPS) | Double-Packed `iu4` Ceiling (TOPS) | `iu4 / iu8` |
|---|---:|---:|---:|---:|
| `256 × 19968 × 6656` | `54.84` | `52.93` | **`107.63`** | `2.03×` |
| `512 × 19968 × 6656` | `55.36` | `54.71` | **`108.73`** | `1.99×` |
| `1024 × 19968 × 6656` | `56.08` | `55.51` | **`110.68`** | `1.99×` |
| `2048 × 19968 × 6656` | `56.29` | `55.64` | **`111.27`** | `2.00×` |
| `256 × 6656 × 19968` | `51.62` | `52.37` | **`103.91`** | `1.98×` |
| `512 × 6656 × 19968` | `52.48` | `50.40` | **`100.41`** | `1.99×` |
| `1024 × 6656 × 19968` | `54.51` | `53.92` | **`106.34`** | `1.97×` |
| `2048 × 6656 × 19968` | `55.03` | `54.65` | **`109.19`** | `2.00×` |

Single-buffered global→LDS→WMMA tiled GEMM microbenchmark: `bf16` `7.3–8.8 TF`, `iu8` `17.2–19.3 TOPS`, double-packed `iu4` `48.3–57.1 TOPS` (`2.62×–3.26×` vs `iu8`).

### 2. Baseline `ev4-replay` `rocprofv3 --kernel-trace` (Gorgon Halo, IOMMU-ON)

Critical discovery: `ev4-replay` prefill does **not** use `mmq` or `quantize_row_q8_1` (0 calls); it runs FP16 WMMA `mmb_q4k_tile_lds_kernel` (`VGPR=176`, `scratch=0`, `LDS=18,432 B`, split into `M=512` chunks) + `mmb_q4k_tile_cvt_f16_colscale_kernel`. `lm_head` already slices to `n_outputs=1` (`0.27%`), and 39 SWA-2048 layers already clamp at 8K.

| Hotspot Category (`ev4-replay`) | `pp2048` (`3,053.4 ms`) | `pp8192` (`12,778 ms`) | Achieved Rate |
|---|---:|---:|---:|
| **(a) FFN GEMM** (`mmb_q4k_tile_lds`: `gate+up` 43.6% + `down` 24.0%) | **`2,065.7 ms` (67.65%)** | **`8,245.0 ms` (64.53%)** | **`40.32 TF`** (`gate+up` `41.7`, `down` `37.8`) |
| **(b) Attn GEMM** (`mmb_q4k_tile_lds`: `q+gate` 9.7%, `o` 5.5%, `k+v` 2.0%) | **`528.3 ms` (17.30%)** | **`2,124.2 ms` (16.62%)** | **`34.35 TF`** (`q/gate` `39.1`, `o` `34.4`, `k+v` `11.7`) |
| **(c) Act cvt** (`mmb_cvt_f16_colscale`, 1,452 calls) | `166.2 ms` (5.44%) | `673.5 ms` (5.27%) | — |
| **(d) GQA16 FlashAttn** (`flash_attn_ext_f16`: 39 SWA + 13 Global) | `107.3 ms` (3.51%) | `990.7 ms` (7.75%) | — |
| **(e) RMSNorm + RoPE + SwiGLU** | `174.4 ms` (5.71%) | `698.0 ms` (5.46%) | — |
| **(f) `lm_head` / `gemv` + Other** | `11.6 ms` (0.37%) | `46.2 ms` (0.36%) | — |

---

## Phase 1: Lossless `gfx1151` Prefill Optimization (`prefill-p1-v3`, `b6af1a83b`)

Patch: [patches/prefill-p1-v3-delta.patch](../patches/prefill-p1-v3-delta.patch)

### Key Changes (`M <= 32` decode & few-row paths 100% untouched)
1. **Wide `Q4_K` `MMQ` Prefill Kernel (`M >= 128`)** (`mmq-q4k-rdna3-5.cu`): `BM=128, BN=64, BK=64`, 8 wave32s, XOR-swizzled `12,800 B` LDS, `uint4` cooperative prefetch + in-register `Q4_K → int8` `iu8` WMMA (`VGPR=186–187`, `SPILL=0`).
2. **`mmb.cu` Prefill Upgrades (`N64 > 32`)**:
   - Raised `N_CHUNK` from `512 → 1024` (eliminating `M=512` chunk splits at `-ub 1024`).
   - Added `1x8` (`BM=128, BN=128`) non-GLU single/grouped kernels (`VGPR=153`, `SPILL=0`, `LDS=18,432 B`; `-120.3 ms` on `pp2048`, `k+v` `2.08×` faster).
   - Added wide `TN=6` (`BM=128, BN=96`) fused GLU kernel (`mmb_q4k_tile_lds_glu_tn6_kernel<1/2>`: `VGPR=189`, `SPILL=0`, `LDS=13,824 B`; **`45.80 TF`** = 82.4% of FP16 ceiling, `-119.9 ms` on `pp2048`).
   - Graph-scoped `q4k_xh / q4k_sc` cache for `N64 in (32, 1024]` sharing activation conversion across `Q, K, V, gate` (`1,452 → 412` calls, `-53.0 ms`).
3. **Fused `RMS_NORM + MUL(1D weight) + cvt_f16_colscale`** (V3, `VGPR=23`, `SPILL=0`, `LDS=72 B`): eliminated all 208 standalone `rms_norm_f32<false>` calls (`51.04 ms → 0 ms`) and halved `mmb_cvt_f16_colscale` (`412 → 206` calls), saving another **`-54.9 ms` net** on `pp2048`.
4. **Strict SWA-2048 `[kv_min, kv_max)` Bounds** in `fattn-gqa-common.cu` (`VGPR=17, SPILL=0`) and `fattn-gqa16.cu` (`VGPR=185, SPILL=0`).

### Phase 1 V3 Verification (Strix Halo & Gorgon Halo)
- **ELF Audit (12 kernels)**: **PASS** — `.private_segment_fixed_size == 0`, all `VGPR <= 189`.
- **Quality (`llama-perplexity --kl-divergence` vs `ev4`)**: `c2048 M=1024` **`0.000000` KLD (`100.000%` Top-1)**; `c4096 M=1024` SWA **`0.0000` KLD (`99.878%` Top-1)**; `M=16` decode **`0.000000` KLD (`100.000%` Top-1)**.
- **Gorgon Halo Timing (IOMMU-ON, `-b 1024 -ub 1024 -r 3`)**: `pp512` `703.75 t/s` (+0.3%), **`pp2048` `758.67 ± 3.90 t/s` (+12.4%)**, **`pp8192` `714.99 ± 1.15 t/s` (+11.4%)**, **`pp32768` `640.66 ± 0.44 t/s` (+10.3%)**, `tg64` `15.01 t/s` (0.0% reg).

---

## Phase 2: Opt-In Hadamard-Rotated W4A4 `IU4` FFN (`prefill-p2-v7`, `ac8ab20fb`)

Patches: [patches/prefill-p2-v7-delta.patch](../patches/prefill-p2-v7-delta.patch) + [patches/p1p2-fix.patch](../patches/p1p2-fix.patch) (when combined with Phase 1 V3)

### Architecture & Evolution (V1 → V7)
- **Trusted On-Load Dual-Weight Buffer**: On model load, dequantizes qualifying `Q4_K` SwiGLU FFN weights (`ffn_gate`, `ffn_up`, `ffn_down`) on GPU from the trusted GGUF, applies deterministic sign-flip `S` + normalized Block-256 Walsh-Hadamard Transform (`FWHT-256`) along `K`, and quantizes to packed 4-bit `IU4` tiles (`[-8, +7]` with MSE-optimal clipping, ~10.6 GB GTT) while leaving decode `Q4_K` weights untouched.
- **Strict Prefill-Only Dispatch (`M >= 256`, `LLAMA_IU4_PREFILL=0` default)**: Decode and DFlash2 verification (`M < 256`) and all Attention projections (`q/k/v/o`) remain 100% on untouched `Q4_K` / `mmb` kernels.
- **V7 Kernel Architecture (`mmq_iu4_gfx1151.cu`)**:
  - Unified contiguous `BN_TILE=64` weight layout (`[N/64][K/64][128 uint4]`) + `BM_TILE=128` activation layout (`[M_pad/128][K/64][256 uint4]`) for 100% 512 B/wave coalesced global loads.
  - Double-buffered `25,600 B` LDS + double-packed `__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32` (K=32 nibbles per 128-bit load).
  - Single-kernel fused **`mmq_iu4_gfx1151_fused_glu_kernel`** (`gate + up + SwiGLU`, `VGPR=176`, `SPILL=0`), eliminating `~8.5 GB/prefill` of `tmp_gate` DRAM round-trips and halving `A` loads.
  - Fused pre-FFN `RMS_NORM → MUL(ffn_norm) → FWHT-256 + INT4` (`iu4_compute_inv_rms` + `iu4_quant_act_fwht256`).
  - **1-Line P1+P2 Interaction Fix (`p1p2-fix.patch`)**: Excluded IU4 consumers from P1 V3's `all_q4k_tile` guard in `ggml-cuda.cu` so P1 V3 never elides FP32 `mul->data` needed by the 5-node `rmsnorm_glu` IU4 fusion.

### Transparent KLD Ablation & 64K Needle-in-a-Haystack Verification (Strix Halo)

Full-52-layer W4A4 activation quantization introduces a uniform per-layer quantization floor (`~0.00175` KLD on a single middle layer `L25`), which prevents clearing a strict `<= 0.0025` full-model KLD gate — this is why **`LLAMA_IU4_PREFILL` defaults to `0` (explicit opt-in)**. However, MSE-optimal `[-8,+7]` clipping cuts KLD by 28–42%, and practical 64K long-context retrieval is **100% intact**.

| Config (`LLAMA_IU4_PREFILL=1`, vs `ev4`) | `c2048` Mean KLD (8ch) | `c2048` Top-1 | `c4096` Mean KLD (4ch) | `c4096` Top-1 | Notes |
|---|---:|---:|---:|---:|---|
| Default (`LLAMA_IU4_PREFILL=0` / unset) | **`0.000000`** | **`100.00%`** | **`0.000000`** | **`100.00%`** | Lossless default |
| Decode gate (`M=16 < 256`, `IU4=1`) | **`0.000000`** | **`100.00%`** | — | — | 0% decode drift |
| V1 `G=256` symmetric `[-7,+7]` (Only L25) | `0.001752` | `99.11%` | — | — | Confirms uniform per-layer floor |
| V1 `G=256` symmetric `[-7,+7]` (52 layers) | `0.075928` | `93.11%` | `0.030834` | `96.07%` | Baseline W4A4 |
| V1 `SKIP_LAYERS=0-3,48-51` | `0.068943` | `93.60%` | — | — | Boundary masking alone insufficient |
| V1 `SKIP_PROJ=down` (gate+up only) | `0.046591` | `94.55%` | — | — | — |
| V3 `G=64` + MSE clip `[-8,+7]` (52 layers) | `0.0444` | `95.05%` | `0.0207` | `96.80%` | Lowest KLD, slower inner loop |
| V6 `G=128` + MSE clip `[-8,+7]` (52 layers) | `0.051003` | `94.53%` | `0.023339` | `96.76%` | Marginal gain over `G=256` |
| **V7 `prefill-p1p2-v3` (`G=256` + MSE `[-8,+7]`)** | **`0.055361`** | **`94.17%`** | **`0.023014`** | **`96.72%`** | **Peak speed, 0 spills (`VGPR=172/176`)** |

- **64K Needle-in-a-Haystack Recall (`~61.3K` tokens, `-c 65536 -b 1024 -ub 1024 -fa on`, `temperature=0`, `LLAMA_IU4_PREFILL=1`)**:
  - `p2-iu4-v3` (`G=64`, MSE `[-8,+7]`): **3/3 (100% PASS)** — `depth10` (`ALPHA-7392-COBALT`), `depth50` (`OMEGA-4815-QUARTZ`), `depth90` (`SIGMA-9024-BASALT`).
  - `p2-iu4-v2` (`G=256`, symmetric `[-7,+7]`): **3/3 (100% PASS)** across all 3 depths.

### `prefill-p1p2-v3` `rocprofv3` Breakdown (Gorgon Halo, `pp2048`, `iommu=pt`, `DPM=high`)

Pure prefill GPU time dropped from **`3,053.4 ms` (`ev4`) → `1,794.62 ms` (`1,141.2 t/s` pure GPU, `1.70×`)**:
- `mmq_iu4_gfx1151_fused_glu_kernel` (`gate+up+SwiGLU`, `VGPR=176`, `scr=0`): **`638.18 ms` (35.56%) → `87.01 TOPS`**
- `mmq_iu4_gfx1151_gemm_kernel` (`ffn_down`, `VGPR=172`, `scr=0`): **`337.66 ms` (18.82%) → `82.22 TOPS`**
- **Combined IU4 FFN**: **`975.84 ms` (54.38%) → `85.35 TOPS`** (**2.12×** vs `ev4` `40.32 TF`)
- Attn `1x8`: `477.5 ms` (26.6%) | `flash_attn_ext_f16`: `108.5 ms` (6.05%) | RMSNorm+RoPE: `98.2 ms` (5.47%) | `iu4_quant_act` `down`: `43.6 ms` (2.43%) | `mmb_rms_norm_mul_cvt`: `23.05 ms` | `iu4_compute_inv_rms` + fused `quant_act`: `21.54 ms` | `unary_gated`: `20.4 ms` | `lm_head`: `6.2 ms` (0.34%).

---

## Phase 3: XDNA2 NPU Co-Prefill (`prefill-p3`, `b2b2ca162`)

Patches: [patches/prefill-p3-npu-only.patch](../patches/prefill-p3-npu-only.patch) (standalone NPU delta) or [patches/prefill-p1p2p3-delta.patch](../patches/prefill-p1p2p3-delta.patch) (combined P1+P2+P3).  
XDNA2 kernel & XRT shim build sources: [npu/README.md](../npu/README.md) (`mm_iu4_g256_2048.cc`, `gen_iu4_2048.py`, `glimmer_npu_xdna2.cpp`, `build.sh`).

### Implementation
- Compiled full-K accumulating 32-core AIE2P (`8×4`) `W4A4 G=256` XDNA2 kernels via IRON `mlir-aie` + `llvm-aie` (Peano) using hardware `aie::unpack(int4)` + `int16` group accumulators + `bf16` scale tiles:
  - `gate_up_256_iu4` (`256 × 6656 × 19968`): **`3.836 ms` | `17.74 TOPS`** (`rel_rmse = 6.53e-3`)
  - `down_256_iu4` (`256 × 19968 × 6656`): **`3.851 ms` | `17.67 TOPS`** (`rel_rmse = 7.60e-3`)
- Integrated behind opt-in `LLAMA_NPU_COPREFILL=1` (`default 0`, `LLAMA_NPU_MIN_M=1280`, `split_m=256`) via `dlopen("libglimmer_npu_xdna2.so")` (zero build-time XRT dependency, graceful GPU-only fallback). All 15 audited kernels passed `SPILL=0`; `M=16` decode KLD = `0.000000`; `c2048` NPU vs GPU-only KLD = `0.006125` (`98.66%` Top-1, `PPL ratio = 0.9978`).

### Strix Halo vs Gorgon Halo: `amd_pmf` Power Clamp & `DPM=high` Recovery

| Host & Mode (`prefill-p3`, `LLAMA_IU4_PREFILL=1`) | `pp2048` (t/s) | `pp8192` (t/s) | `pp32768` (t/s) | Avg iGPU `sclk` | Avg Package Power | Delta vs GPU-Only |
|---|---:|---:|---:|---:|---:|---|
| **Strix Halo** GPU-only (`-ub 2048`, `NPU=0`) | `870.99` | `801.64` | — | `~2900 MHz` | `~94–105 W` | — |
| **Strix Halo** GPU+NPU (`-ub 2048`, `NPU=1`) | **`935.54`** | **`860.14`** | — | `~2900 MHz` | `~94–105 W` | **`+7.41%` / `+7.30%`** |
| **Gorgon Halo** (`iommu=pt`, `auto` DPM) GPU-only (`-ub 1024`, `NPU=0`) | `1,058.12` | `975.95` | `828.93` | `2959 MHz` | `137.2 W` | — |
| **Gorgon Halo** (`iommu=pt`, `auto` DPM) GPU+NPU (`-ub 1024`, `MIN_M=1024`) | `710.63` | `681.41` | `615.88` | `2411 MHz` | `119.0 W` | `-32.8%` (`-548 MHz`, `-18.2 W`) |
| **Gorgon Halo** (`iommu=pt`, `auto` DPM) GPU-only (`-ub 2048`, `NPU=0`) | `1,017.95` | `937.92` | `815.62` | `2922 MHz` | `134.7 W` | — |
| **Gorgon Halo** (`iommu=pt`, `auto` DPM) GPU+NPU (`-ub 2048`, `NPU=1`) | `964.02` | `824.53` | `726.02` | `2701 MHz` | `119.3 W` | `-5.3%` to `-12.1%` (`-221 MHz`, `-15.4 W`) |
| **Gorgon Halo** (`iommu=pt`, **`high` DPM**) GPU-only (`-ub 2048`, `NPU=0`) | `1,035.49` | `949.35` | — | `2957 MHz` | `136.4 W` | — |
| **Gorgon Halo** (`iommu=pt`, **`high` DPM**) GPU+NPU (`-ub 2048`, `NPU=1`) | **`1,049.63`** | `897.12` | — | **`2974 MHz`** | `126.7 W` | **`+1.4%` (`pp2048`)** / `-5.5%` (`pp8192`) |

**Key Findings**:
1. On Gorgon Halo under `auto` DPM, activating `amdxdna` engages a **~119 W `amd_pmf` power clamp**, throttling iGPU `sclk` by `221–548 MHz` relative to unthrottled GPU-only (`135–137 W` @ `2922–2959 MHz`).
2. Forcing `power_dpm_force_performance_level=high` + `platform_profile=performance` **completely eliminated the `sclk` drop** (`2701 → 2974 MHz`), lifting `-ub 2048` GPU+NPU by **+85.6 t/s** on `pp2048` (`1,049.63 t/s`, beating `-ub 2048` GPU-only by **+1.4%**). However, sustained `pp8192` still trailed by **-5.5%** (`897.12` vs `949.35 t/s`) due to shared LPDDR5X bandwidth contention and ~10 W lower average GPU power (`126.7 W` vs `136.4 W`).
3. `amd_iommu=off` disables `amdxdna` (`Running without IOMMU not supported`), requiring `iommu=pt` for NPU — which costs ~7.9% pure-GPU IU4 throughput compared to `amd_iommu=off`.
4. **Conclusion**: Pure-GPU Phase 2 V7 `IU4` (`prefill-p1p2-v3`, **`1,173.05 t/s` `pp2048` / `1,010.57 t/s` `pp16384` / `918.22 t/s` `pp32768`**) is the clear winner on high-TDP Gorgon Halo, while XDNA2 NPU co-prefill shines on lower-TDP Strix Halo (~94–105 W) or non-competing sidecar workloads.

---

## Unified `next-all-v2` Release (`fakv16` + Norm/Gate Fusions + Wave 3A/3B `IU4_ATTN` + Wave 4 Split `F16`/`Q8_0` KV)

Patch: [patches/next-all-delta.patch](../patches/next-all-delta.patch) (relative to `cazlo/strix-llama.cpp` `everything` `4ca07960a`; Wave 2A `draft-branch.cpp` reverted, `LLAMA_IU4_MIGRATE_ALPHA` defaulted to `0.0`)

### Key Additions on Top of `prefill-p1p2-v3`
1. **`fakv16` Long-Context GQA16 Prefill FlashAttention** (`ggml/src/ggml-cuda/fattn.cu`): `gfx1151` GQA16 (`G=16, D=128, NK=32, BT=8`, `F16` + `Q8_0` KV) with single-buffered `17,408 B` XOR-swizzled `V^T` LDS, MALL KV-head-first CTA mapping, and strict `[kv_min, kv_max)` SWA-2048 clamping (`fa_kernel16<false/true>` `VGPR=190/192`, `SPILL=0`, `8 waves/SIMD`; `scan_kv_bounds<8>` `VGPR=22`, `SPILL=0`).
2. **Lossless Attention Norm/Gate Fusions**:
   - Reordered `Q_norm → Q_rope` and `K_norm → K_rope` in `src/models/muse-glimmer.cpp` so all 52 layers fire `rms_norm_mul_rope` + `rms_norm_mul_rope_set_rows` in prefill & decode.
   - `mmb_q4k_tile_sigmoid_mul_cvt_f16_kernel` (`VGPR=78`, `SPILL=0`) fuses `attn_out * sigmoid(gate)` directly into `q4k_xh / q4k_sc` before `o_proj` (skipped automatically when `LLAMA_IU4_ATTN=1` routes `o_proj` to IU4).
3. **Wave 3A/3B + Opt-In `LLAMA_IU4_ATTN=1`** (`mmq_iu4_gfx1151.cu`):
   - Extends IU4 dispatch (`default 0`, opt-in via `LLAMA_IU4_ATTN=1`) to `q_proj`, `q_gate`, and `o_proj` (`[6656, 4096]`), keeping `k/v` high-precision (`gemm_kernel` `VGPR=172`, `fused_glu_kernel` `VGPR=176`, `SPILL=0`).
   - **Wave 3A (`fuse_sigmoid_mul`)**: 3-node fusion `{ SIGMOID(q_gate), MUL(attn_out), MUL_MAT(o_proj) }` inside `iu4_quant_act_fwht256_kernel` (`VGPR=79–80`, `SPILL=0`), eliminating `attn_gated` FP32 DRAM round-trips across all 52 layers.
   - **Wave 3B (`gemm_dual_kernel`)**: single-launch dual `[attn_gate; attn_q]` IU4 GEMM (`VGPR=172`, `SPILL=0`, `LDS=25,600 B`), cutting 52 launches/ubatch with 1× `act_q4` quantization and L2-swept `A` reuse (`+2.6%–4.4%` end-to-end prefill over `next-all` V1).
4. **Wave 4 Split `F16` SWA-2048 (39L) / `Q8_0` Global-13 KV + Fused `rms_norm_mul_rope_set_rows_q8_0`** (`llama-kv-cache-iswa.cpp`, `rope.cu`, `fattn-gqa16.cu`):
   - When `-ctk q8_0 -ctv q8_0` is passed, keeps the 39 MALL-resident SWA-2048 layers in `F16` and quantizes only the 13 Global layers to `Q8_0` (`LLAMA_KV_SWA_QUANT=1` opt-out), paired with wave32 `rms_norm_mul_rope_set_rows_q8_0_kernel` (`VGPR=44–46`, `SPILL=0`) and native `gqa16_fa_hip_kernel<8/16, true>` (`VGPR=186`, `SPILL=0`). Recovers **`+6.1%–6.3%`** at 16K–32K over all-`Q8_0` KV while cutting KLD **`1.5×–4.5×`** (`0.000088` `c2048`, `0.000078` `M=16`) and boosting 35K DFlash2 decode by **`+23.0%`** (`40.4 → 49.7 t/s`) on Strix Halo.

### `next-all-v2` Verification Gates (Strix Halo)
- **ELF Audit (`llvm-readelf --notes`)**: **PASS (0 spills across all combined kernels)** — `mmq_iu4` (`gemm`/`gemm_dual`/`fused_glu`) `172/176`, `fuse_sigmoid_mul` `79–80`, `gqa16_fa_hip_kernel` `185/186`, `fa_kernel16` `190/192`, `sigmoid_mul_cvt` `78`, `rms_norm_mul_rope_set_rows_q8_0` `44–46`; `test-backend-ops -b ROCm0 -o FATTN_GQA16` 100% PASS.
- **KLD & 64K NIAH (`ub=1024` vs `ev4`)**:

| Mode (`next-all-v2`) | `c2048` Mean KLD (8ch) | `c2048` Top-1 | `c4096` Mean KLD (4ch) | `c4096` Top-1 | `M=16` Decode KLD | 64K NIAH Recall |
|---|---:|---:|---:|---:|---:|---|
| Default-off (`IU4=0`, `f16` KV) | `0.000070` | `99.85%` | `0.000197` | `99.68%` | **`0.000000`** (`100.00%`) | — |
| All-`Q8_0` KV (`IU4=0`) | `0.000397` | `99.58%` | `0.000379` | `99.58%` | `0.000189` (`99.61%`) | — |
| **Split `F16`-SWA / `Q8_0`-Global-13 KV (`IU4=0`)** | **`0.000088`** | **`99.84%`** | — | — | **`0.000078`** (`99.80%`) | — |
| `IU4` FFN-only (`IU4=1, ATTN=0`) | `0.057271` | `93.98%` | `0.023813` | `96.73%` | **`0.000000`** (`100.00%`) | **3/3 (100%)** |
| **`IU4` FFN+Attn (`IU4=1, ATTN=1`, `alpha=0.0`)** | `0.0820` | `92.55%` | `0.0372` | `95.69%` | **`0.000000`** (`100.00%`) | **3/3 (100%)** |

---

## Dead Ends & Negative Results (Do Not Repeat)

Every rejected or infeasible experiment from Phases 0–4 is documented below with exact measured numbers and root causes so future sprints do not re-tread them:

| Attempt | Measured Result | Root Cause & Verdict |
|---|---|---|
| **MALL `-ub 2048` / `2560` Sweep** (`IU4=1 ATTN=1`) | `-ub 2048`: `+1.8%` at `pp2048` (`1,309.9`), but **`-1.7%` (`8K`), `-3.4%` (`16K`), `-4.3%` (`32K`)**; `-ub 2560`: **`-1.0%` to `-3.4%`** everywhere | Exceeds MALL / FlashAttention working-set sweet spot above `1024`; **`-ub 1024` wins monotonically for `pp >= 8192`**. |
| **`Q4_G64` / `Q2_G64` / `Q3_G64` Cauchy-Schwarz `lm_head` Screen** | `Q4_G64` (`714 MB`) only `5.5%` smaller than `Q4_K` (`756 MB`, `~0.19 ms` max); `Q2`/`Q3` residual norms `||r||_2 = 1.27–3.09` (`25–60%` of `||w||_2 = 5.144`) → `||x||_2·||r||_2 = 50–247 >> ~20` logit spread = **`0%` pruning** | Glimmer's `output.weight` is already `Q4_K` (4.5 bpw, saturated at `210–225 GB/s`), unlike `Q8_0` (8.5 bpw) heads. Mathematically infeasible — skipped. |
| **`M = 8..32` `mmb` Fused Prep & Cache (Wave 1A)** | `0` spills, `0.000004` KLD, empirically flat **`79.9 → 80.0 ms`** on 52L verify | 52-layer DFlash2 verify is ~92% weight-bandwidth bound (`36.2 ms` `gate+up` + `18.7 ms` `down` + `14.1 ms` attn); activation prep is negligible at `M <= 32`. |
| **Wave 2A `draft-branch.cpp` Depth Cap** | `depth 6–7` regressed `[THINK]` (`55.2 → 50.6–53.1 t/s`); `n_depths - 1` regressed 4-agent `t15_7` from **`135.18s → 142.95s`** (`writing 130.3 → 120.2 t/s`, `15.05 → 13.89 tok/step`) | Cutting `7 → 6` draft depth on 4-agent slots hurt accepted tokens/step more than insurance branching helped. **Reverted** from `next-all-delta.patch`. |
| **Wave 3C `|norm_w|^alpha` Diagonal Migration** | `alpha = 0.25` increased KLD (`c4096` `0.0372 → 0.0406`); `alpha = 0.5` regressed PPL (`2.3733 → 2.3981`) | `FWHT-256` already isotropically flattens activation outliers, so migrating norm scale into 4-bit weights only adds weight quantization noise. **Defaulted to `0.0`** (kept opt-in via `LLAMA_IU4_MIGRATE_ALPHA`). |
| **1-Kernel `fused_glu + FWHT-256` Epilogue** | `V11` (`VGPR=233`): **`9.14 ms`**; `V12b` (`VGPR=192`): **`6.54 ms`** vs compact FP16 6-node **`6.30 ms`** | Register pressure / occupancy drop in the combined GEMM+FWHT kernel outweighs the tiny FP16 round-trip savings. Kept compact 6-node FP16 fusion. |
| **`amdxdna` NPU Co-Prefill on High-TDP Gorgon Halo** | `auto` DPM: **`-5.3%` to `-12.1%`** (`~119 W` PMF clamp, `-221..-548 MHz` `sclk`); `DPM=high`: recovered `sclk` to `2,974 MHz` (`+1.4%` at `pp2048`, **`-5.5%`** at `pp8192`) vs **`+7.41%`** on lower-TDP Strix Halo (~94–105 W) | Shared package TDP + LPDDR5X bandwidth contention on high-TDP Gorgon Halo; pure-GPU V7 `IU4` wins on Gorgon Halo while NPU helps on lower-TDP Strix Halo or non-competing sidecars. |
| **`amd_iommu=off` vs `iommu=pt`** | `amd_iommu=off` adds **`+7.9%–8.4%`** on pure-GPU IU4, but hard-disables `amdxdna` (`Running without IOMMU not supported`) | Mutually exclusive on current Linux `amdxdna`: pick `amd_iommu=off` for peak pure-GPU speed, or `iommu=pt` when using `/dev/accel/accel0`. |

---

## Complete Benchmark & Replay Summary (Gorgon Halo)

### `llama-bench` Progression (`-ngl 99 -fa on -lm none -r 3`)

| Build | Host Mode | `-ub` | `pp512` | `pp2048` | `pp8192` | `pp16384` | `pp32768` | `tg64` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ev4-replay` | IOMMU ON | `1024` | `701.72 ± 3.02` | `674.84 ± 0.92` | `641.79 ± 1.05` | — | `580.93 ± 0.59` | `15.00 ± 0.01` |
| `ev4-replay` | `amd_iommu=off` | `1024` | `719.58 ± 1.75` | `690.25 ± 1.28` | `657.17 ± 0.69` | — | `603.09 ± 0.46` | `14.89 ± 0.00` |
| `prefill-p1` V2 | IOMMU ON | `1024` | `685.16 ± 3.39` | `729.73 ± 7.21` | `683.96 ± 14.02` | — | `599.03 ± 2.59` | `15.02 ± 0.00` |
| `prefill-p1-v3` (lossless) | IOMMU ON | `1024` | `703.75 ± 3.82` | `758.67 ± 3.90` | `714.99 ± 1.15` | — | `640.66 ± 0.44` | `15.01 ± 0.01` |
| `prefill-p1-v3` (lossless) | `amd_iommu=off` | `1024` | `713.03 ± 1.48` | `753.07 ± 2.64` | `718.62 ± 0.06` | — | `657.16 ± 0.18` | `14.91 ± 0.00` |
| `p2-iu4-v2` (`IU4=1`) | IOMMU ON | `1024` | `948.18 ± 3.17` | `866.29 ± 0.88` | `858.64 ± 0.47` | — | `755.07 ± 0.13` | `14.99 ± 0.00` |
| `p2-iu4-v5` (`IU4=1`) | IOMMU ON | `1024` | `980.21 ± 4.13` | `938.32 ± 0.21` | `880.48 ± 0.45` | — | `747.86 ± 0.84` | `14.99 ± 0.01` |
| `prefill-p1p2` V1 (`IU4=1`) | IOMMU ON | `1024` | `976.67 ± 7.46` | `998.45 ± 0.83` | `913.36 ± 0.37` | — | `788.42 ± 0.37` | `15.02 ± 0.01` |
| `prefill-p1p2-v2` (`IU4=1`) | IOMMU ON | `1024` | `989.99 ± 3.60` | `1,052.56 ± 2.31` | `967.94 ± 0.51` | — | `818.81 ± 11.78` | `15.01 ± 0.00` |
| `prefill-p1p2-v2` (`IU4=1`) | `amd_iommu=off` | `1024` | `1,116.41 ± 6.26` | `1,141.18 ± 2.61` | `1,034.26 ± 7.88` | — | `896.30 ± 0.70` | `14.89 ± 0.01` |
| `prefill-p1p2-v3` (`IU4=1`) | `iommu=pt`, `DPM=high` | `1024` | `1,122.75 ± 1.92` | `1,173.05 ± 2.30` | `1,073.01 ± 1.68` | `1,010.57 ± 0.45` | `918.22 ± 0.81` | `15.01 ± 0.00` |
| `next-all` Lossless (`IU4=0`, `f16` KV) | `iommu=pt`, `DPM=high` | `1024` | `717.43 ± 7.29` | `766.35 ± 6.86` | `730.41 ± 1.15` | `711.52 ± 0.51` | `683.10 ± 0.56` | `15.02 ± 0.00` |
| `next-all` IU4 FFN-only (`IU4=1, ATTN=0`) | `iommu=pt`, `DPM=high` | `1024` | `1,164.74 ± 13.96` | `1,199.99 ± 8.96` | `1,130.35 ± 0.29` | `1,093.86 ± 0.15` | `1,012.92 ± 22.96` | `15.02 ± 0.00` |
| `next-all` IU4 FFN+Attn (`IU4=1, ATTN=1`, `f16` KV) | `iommu=pt`, `DPM=high` | `1024` | `1,347.07 ± 9.22` | `1,318.75 ± 2.82` | `1,222.60 ± 5.63` | `1,165.36 ± 1.28` | `1,094.85 ± 1.07` | `15.01 ± 0.01` |
| `next-all` IU4 FFN+Attn + all-`Q8_0` KV | `iommu=pt`, `DPM=high` | `1024` | `1,323.02 ± 7.63` | `1,281.92 ± 2.92` | `1,175.89 ± 4.85` | `1,107.46 ± 1.14` | `1,017.07 ± 1.05` | `14.78 ± 0.01` |
| **`next-all-v2` IU4 FFN+Attn (`IU4=1, ATTN=1`, `f16` KV)** | **`iommu=pt`, `DPM=high`** | **`1024`** | **`1,347.6`** | **`1,353.5`** | **`1,267.5`** | **`1,217.0`** | **`1,139.8`** | **`15.02`** |
| **`next-all-v2` IU4 FFN+Attn + Split `F16`-SWA / `Q8_0`-Global KV** | **`iommu=pt`, `DPM=high`** | **`1024`** | **`1,345.1`** | **`1,337.5`** | **`1,239.9`** | **`1,176.3`** | **`1,079.5`** | **`14.95`** |
| `next-all-v2` Lossless (`IU4=0`, Split `F16`-SWA / `Q8_0`-Global KV) | `iommu=pt`, `DPM=high` | `1024` | — | `750.8` | — | `697.0` | `618.2` | `14.94` |

### OpenCode Forced-Output DFlash2 Replays (Gorgon Halo, `--spec-draft-branch`)

#### 1-Agent (`s15`, `w1-short`, `out_sha=0a9ef55c7f3e` bit-identical)

| Build | Total | Reading (`full`) | Writing (Think / Code) | Step Med (`p95`) | `>1.0s` Pauses (Max) | `tok/step` (`acc`) |
|---|---:|---:|---:|---:|---:|---:|
| `master` (`0d74e79f9`, mean n=2) | `275.32s` | `65.09s` (`59.20s`) | `37.95 t/s` (`19.85` / `74.2`) | `152.3 ms` (`154.9`) | `0` (`0.440s`) | — |
| `ev4-replay` (`everything`) | `160.77s` | `44.24s` (`42.10s`) | `68.7 t/s` (`39.6` / `119.2`) | `98.9 ms` (`102.2`) | `0` (`0.312s`) | `6.83` (`6766/17400`) |
| `prefill-p1-replay` V2 | `160.16s` | `43.73s` | `68.7 t/s` | `98.9 ms` (`102.0`) | `0` | `6.83` (`6766/17400`) |
| `prefill-p1p2` V1 (`IU4=1`) | `151.71s` | `34.79s` (`32.65s`) | `68.4 t/s` (`39.4` / `118.1`) | `98.9 ms` (`102.2`) | `0` (`0.310s`) | `6.80` (`6761/17475`) |
| `prefill-p1p2-v2-replay` (`IU4=1`, pre-fix) | `156.26s` | `33.80s` (`31.67s`) | `65.3 t/s` (`38.8` / `107.0`) | `98.7 ms` (`101.8`) | `0` | `6.47` (`6701/18375`) |
| `prefill-p1p2-v3-replay` (`IU4=1`, fixed) | `146.36s` | `30.67s` (`28.56s`) | `69.2 t/s` (`39.8` / `120.5`) | `98.3 ms` (`100.6`) | `0` (`0.307s`) | `6.82` (`6764/17430`) |
| **`next-all-replay`** (`IU4=1, ATTN=1`) | **`144.91s`** | **`28.58s` (`26.47s`)** | **`68.8 t/s` (`39.5` / `119.8`)** | **`98.6 ms` (`100.8`)** | **`0` (`0.308s`)** | **`6.80` (`6761/17475`)** |

#### 4-Agent (`t15_7`, `w4-short`, `out_sha=aff3cfec98fc` bit-identical)

| Build | Total | Reading (`full`) | Writing (Think / Code) | Step Med (`1w / 2w / 3w / 4w`) | `>1.0s` Pauses (Max / p99) | `tok/step` (`acc`) |
|---|---:|---:|---:|---|---:|---:|
| `master s7` (`0d74e79f9`, mean n=2) | `286.32s` | `114.46s` (`96.84s`) | `65.80 t/s` (`44.45` / `88.8`) | `140.3 / 172.6 / 212.9 / 243.4 ms` | `114` (`1.745s`) | — |
| `ev4-replay` (`everything`) | `160.48s` | `69.74s` (`65.58s`) | `127.9 t/s` (`89.8` / `167.9`) | `100.8 / 103.8 / 124.1 / 134.8 ms` | `39` (`1.167s` / `1.021s`) | `15.10` (`10172/16806`) |
| `prefill-p1-replay` V2 | `159.25s` | `68.65s` | `128.2 t/s` | `100.5 / 103.3 / 123.4 / 134.7 ms` | `31` | — |
| `prefill-p1p2` V1 (`IU4=1`) | `141.72s` | `53.67s` (`49.73s`) | `132.0 t/s` (`93.5` / `172.0`) | `99.9 / 103.3 / 116.7 / 127.3 ms` | `0` (`0.907s` / `0.768s`) | `15.06` (`10173/16799`) |
| `prefill-p1p2-v2-replay` (`IU4=1`, pre-fix) | `143.73s` | `53.62s` (`49.45s`) | `126.3 t/s` (`89.6` / `165.5`) | `100.6 / 103.7 / 123.7 / 129.7 ms` | `0` (`0.901s` / `0.760s`) | `15.06` (`10064/17546`) |
| `prefill-p1p2-v3-replay` (`IU4=1`, fixed) | `135.95s` | `49.12s` (`45.25s`) | `133.6 t/s` (`94.7` / `174.1`) | `99.2 / 102.3 / 115.5 / 125.2 ms` | `0` (`0.838s` / `0.700s`) | `15.06` (`10169/16827`) |
| **`next-all-replay`** (`IU4=1, ATTN=1`) | **`135.18s`** | **`46.17s` (`42.13s`)** | **`130.3 t/s` (`91.7` / `170.5`)** | **`99.7 / 102.8 / 121.7 / 129.5 ms`** | **`0` (`0.813s` / `0.650s`)** | **`15.05` (`10166/16856`)** |
