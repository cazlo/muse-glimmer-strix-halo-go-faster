# HIP 16-Row Uniform `Q4_K` FFN Kernel on `gfx1151`

Status: source study. Step 1 of section 7 was run on 2026-12-25: [stock HIP baseline](../../results/2026-12-25-hip-baseline/README.md). It answers open questions 1 and 2 of section 8; the text below is from before. The small patch of the stock kernel that section 4 suggests was tried on the same day, in a [quick sample](../../results/2026-12-25-hip-small-patch/README.md): 368 us for FFN gate and up and 345 us for FFN down at 16 rows, against 437 and 489 for stock. Wider loads alone brought nothing; loading ahead did. The kernel described here has to beat those figures. A kernel along these lines is now in the [series](../../patches/hip/README.md#the-uniform-kernel-0002-to-0005), with [quick samples](../../results/2026-12-25-hip-uniform-q4k/README.md): 311 and 316 us at 16 rows when timed alone, one failed correctness limit at 3 rows, and 15.3 GB more memory. What was built differs from the text below in places; the patch and its README say what it does. **Measured** means by this project, **reported** by the cited source, **projected** calculated here. 1 GB = 10^9 bytes, 1 MiB = 2^20 bytes.

## Summary

- **Design**: add an opt-out, private-layout 16-row uniform-`Q4_K` INT8-WMMA kernel to `ggml-hip` on pinned `llama.cpp b13489` [[56]](../references.md#r56), following the structure of Gufo's MIT `GemvQ45KInt8Kernel<kQ4_KUniform, 1>` (`hip/ggml_gemv.hip.cpp:636-851` [[57]](../references.md#r57)) with two changes:
  1. **Keep llama.cpp's exact per-32 `Q8_1` activation quantizer** (`ggml/src/ggml-cuda/quantize.cu:770-798` [[56]](../references.md#r56)), reading its separately rounded FP16 `a_j = FP16(d_j)` and `t_j = FP16(d_j * sum(u_j))` in `half2` ([design §7](muse-glimmer-1.5-gfx1151.md#design-notes-for-a-new-or-ported-kernel), [§8](muse-glimmer-1.5-gfx1151.md#8-numerics-and-correctness)).
  2. **Hoist uniform block `(S, B)` out of the 8-sub-block loop** ([design §7](muse-glimmer-1.5-gfx1151.md#design-notes-for-a-new-or-ported-kernel)), reducing epilogue VALU by **35%** (167 vs 256 ops per 256-column block; 10% of modelled wave cycles, 864 → 775) and weight-metadata LDS reads by 8× (64 → 8). Because the kernel is projected bandwidth-bound, the hoist pays in LDS reads and register pressure, not bandwidth time.
- **Stock `b13489` HIP**: `mul_mat_q_few_wmma` (`ggml/src/ggml-cuda/mmq-few.cu:1249-1305` [[11]](../references.md#r11)) already handles `Q4_K` at 3–16 columns on `gfx1151`, reading raw row-major 144 B blocks directly from global memory in 16-row blocks. Whether it is slow on `gfx1151` is unmeasured; Step 1 decides.
- **Projected FFN bounds (`19968×6656` and `6656×19968`, 16 rows, `gfx1151`)**: one matrix (136 B uniform blocks = 70.61 MB weights, 4.253 Gops) needs **0.261–0.329 ms** for memory (273.06 / 240 / 219 GB/s; 0.259–0.322 ms weights-only) vs **0.083–0.087 ms** at the reported 8060S INT8 matrix rate (49–51 TOP/s [[35]](../references.md#r35)) — 3.0×–3.9× bandwidth-bound. All 156 FFN products across 52 layers project to **45.9–51.2 ms** lower bound (240–219 GB/s).
- **Licences and non-kernel blockers**: all `hip/` files in Gufo [[57]](../references.md#r57) are repo-wide MIT (`LICENSE`, no per-file headers; see §2). Top operational risks are the open `gfx1151` compute queue stall [[44]](../references.md#r44) [[45]](../references.md#r45) and a reported async HIP batching bug [[28]](../references.md#r28).

### Pinned sources

| Tag | Source | Commit | Licence | Use here |
| --- | --- | --- | --- | --- |
| `G` | `franzmoca/muse-glimmer-gufo-extension` [[17]](../references.md#r17) [[18]](../references.md#r18) [[57]](../references.md#r57) | `ac5b641629477d4505e1bc6d734a4f735282b8fb` | MIT (`Copyright (c) 2026 Francesco Moca`; see §2) | Kernel structure, uniform check, repacking |
| `L` | `ggml-org/llama.cpp` tag `b13489` [[11]](../references.md#r11) [[56]](../references.md#r56) | `b4db4ebf88c515e9d525c4065748741e0912e829` | MIT (`Copyright (c) 2023-2026 The ggml authors`) | Target codebase (`ggml-cuda`, `ggml-hip`, tests) |
| `LP` | `loom-fun/Muse-Glimmer-1.5-30B-UD-Q4_K_XL-loom` [[25]](../references.md#r25) | `f9c2605dc4ebf74df66d73342575b9e2718769b8` | MIT (`README.md:3`) | Ideas compared only |
| `LR` | `ROCm/hrx-system` [[25]](../references.md#r25) | `ca2bea57ff07ab64cc8ec3b6ce21e08dd39e349b` | Apache-2.0 with LLVM exceptions | Ideas described only; no code taken |

---

## 1. Gufo's 16-Row Kernels (`G` @ `ac5b6416`)

Gufo ships two 16-row INT8-WMMA kernels with the same workgroup, swizzle, and pipelining pattern:
- **`GemvKernel`** (`G:hip/packed_gemv.hip.cpp:41-155`) for Meta INT4 safetensors (132 B/block; reported 66.7 ms at 1 row and 70.0 ms at 16 rows on Radeon 8060S, `G:docs/models/muse-glimmer-1.5-30b/EXPERIMENTS.md:714-720` [[18]](../references.md#r18)).
- **`GemvQ45KInt8Kernel<K, kTiles>`** (`G:hip/ggml_gemv.hip.cpp:636-851`) for GGUF `Q4_K`, `Q5_K`, and `kQ4_KUniform` (144 / 176 / 136 B/block; reported 70.4 ms at 1 row and 74.0 ms at 16 rows on `UD-Q4_K_XL` after E27, `EXPERIMENTS.md:714-720` [[18]](../references.md#r18)).

| Stage | Meta INT4 (`packed_gemv.hip.cpp`) | Uniform `Q4_K` (`ggml_gemv.hip.cpp`) |
| --- | --- | --- |
| **Weight layout & packing** | `GroupRows` (`:167-177`) via `Arena::Add` (`G:hip/arena.hpp:88-98`): reorders `[M][K/256]` into `kRowGroup = 128` row-groups (`G:hip/packed_gemv.hpp:13`), then `[K/256][tall][unit]`. Split `codes` (128 B = 8×`uint4`; low nibbles = even cols, high = odd), `scale` (FP16), `offset` (FP16). **132 B/block**. | `IsUniformQ4K` (`G:hip/arena.hpp:54-71`) + `UniformQ4K` (`:1948-1955`) checks every block on 16 host threads. `GroupUniformRows` (`:1957-1977`) splits `data` (128 B `qs` in `GroupRows` order) and `meta` (8 B FP32 `float2{d*sc, -dmin*mn}`). **136 B/block** (non-uniform `Q4_K`: 16 B header + 128 B payload = 144 B via `GroupSplitRows`, `:1902-1921`). |
| **Activation quantization** | `QuantizeKernel` (`:12-32`) or fused norm/SwiGLU (`G:hip/layers.hip.cpp:168-179,188-219`): one FP16 scale/token (`ActivationScale`, `G:hip/device.hip.hpp:80-82`); `StoreActivationGroup` (`:86-108`) de-interleaves even/odd cols and sums 256 cols. | `QuantizeQ8_1Kernel` (`:589-619`) or fused norm/SwiGLU (`G:hip/layers.hip.cpp:133-163,228-261`): 1 wave32 per 32 vals, `scale = top/127`, `q = clamp(rintf(v*inv),-127,127)`, stores INT8 codes + FP32 `scales` and `sums = scale*sum(q)`. |
| **Workgroup & fusion** | `kThreads = 256` (8 wave32s, `G:hip/device.hip.hpp:20`), 128×16/block (16×16/wave). `Parts` (`:112-122`) + `Collect` (`:153-174`) fuse ≤4 same-width matrices (`G:hip/executor.cpp:323,372`). | Same 256 threads, 128×16/block. `LaunchTiles` picks `kTiles=1` (1–16 rows) or `2` (17–32 rows, `:1774-1779`). `GgmlParts` (`:222-231`) + `FindGgmlGroup` (`:242-266`) fuse ≤4 matrices (`G:hip/executor.cpp:240,287`). |
| **LDS & swizzle** | Double-buffered `[2]`: `s_x[2][16][16]` `uint4` (8,192 B), `s_scale[2][128]` `float2` (2,048 B), `s_sum[2][16]` `float` (128 B) = **10,368 B (10.125 KiB)** (`:48-50`). Swizzle `chunk ^ (row % 8)` (`:61`). | Double-buffered `[2]`: `s_xq[2][16*kTiles][16]` `uint4` (8,192 B), `s_xs` + `s_xsum` `[2][16*kTiles][8]` `float` (2,048 B), per-wave `s_sm[8][16][kUniform?1:8]` `float2` (1,024 / 8,192 B) = **11,264 B (11.0 KiB)** uniform / **18,432 B (18.0 KiB)** general (`:646-651`; 28.7 KB = 28.0 KiB for `kTiles=2` general, `EXPERIMENTS.md:658`). Swizzle `chunk ^ (row & 7U)` (`:652-654`). |
| **K loop & pipelining** | Full K in 256-col steps (no split-K). Weights `next[8]` prefetched 1 group ahead in VGPRs, activations 2 ahead (`:94-117`). | Same full K, VGPR weight prefetch `blk_next[8]` + `sm_next` (`:715-780`), 4×64-col groups × 2 halves = 8×32 sub-blocks (`:785-835`). |
| **Matrix instruction** | `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a[h], true, b, sum, false)` (`:133-135`): wave32, **u8** A (0..15 nibbles), **i8** B (activations), INT32 `v8i` acc, `clamp=false`. Lanes `l` and `l+16` mirror A/B; output elem `i` of lane `l` is weight row `2*i + l/16`, token `l%16`. | Identical intrinsic (`:821-824`), 2 WMMAs per 32-col sub-block (16 per 256-col group). |
| **Accumulation & write** | Exact INT32 over 256 cols (max 487,680); FP32 `fmaf` once per 256 cols (`:138-143`); multiplies `x_scales[sub]` on store (`:145-153`). Bit-identical for `rows = 1..16`. | Exact INT32 per 32-col sub-block (max 60,960); FP32 `fmaf` per sub-block (`:828-832`) — does **not** hoist `sm` out of the 8-sub-block loop even for `kUniform`. Bit-identical for `rows = 1..32` (E25). |
| **Weight bytes / dispatch** | `19968×6656` (519,168 blks): 68.53 MB single, 137.06 MB fused gate+up; `6656×19968`: 68.53 MB. | Uniform (136 B): 70.61 MB single, 141.21 MB fused gate+up, 70.61 MB down. Non-uniform (144 B): 74.76 MB / 149.52 MB. |
| **Cache hints** | None (plain `__restrict__` loads; no `slc`/`dlc`, no `nontemporal`, no asm). | None. |
| **Spill discipline** | `__launch_bounds__(256)` (`:41`), `__builtin_amdgcn_sched_barrier(0)` (`:117`); keeps `uint4 next[8]`/`now[8]` in registers (`:91,105`); E10 (`EXPERIMENTS.md:247-253`) saw scratch spills in the separate prefill kernel (`packed_gemm`). | `__launch_bounds__(256)` + `amdgpu_num_vgpr(192)` cap (`:637-638`), `uint4 blk_next[8]`/`now[8]` (`:727,750`), plain variables instead of `StagedRow[2]` (E26 saw an array of two structs spill to scratch, `:622-627`, `EXPERIMENTS.md:655-660`), per-wave `s_sm`, `sched_barrier(0)` (`:778,835`). |

### Functions portable from Gufo (MIT, `G` @ `ac5b6416`)

| Function | Location | Role in `ggml-hip` |
| --- | --- | --- |
| `Q4KHeader::Uniform()` / `UniformQ4K` | `G:hip/ggml_gemv.hip.cpp:1926-1940,1948-1955` | 3-word branchless check (`Uniform()` at `:1931-1938`) that all 8 sub-block 6-bit scales and mins match. |
| `IsUniformQ4K` | `G:hip/arena.hpp:54-71` | Parallel check with early atomic abort on first non-uniform block (reference for GPU check kernel). |
| `GroupUniformRows` | `G:hip/ggml_gemv.hip.cpp:1957-1977` | Repacker from row-major `block_q4_K` to 128-row `GroupRows` split `qs` + FP32 `float2{S, B}`. |
| `GemvQ45KInt8Kernel<kQ4_KUniform, 1>` | `G:hip/ggml_gemv.hip.cpp:636-851` | 128×16 8-wave software-pipelined INT8-WMMA skeleton (see §6.3 for the adapted hoisted kernel). |
| `GemvKernel` | `G:hip/packed_gemv.hip.cpp:41-155` | Reference for 1-tile double-buffered LDS staging and bank XOR swizzle. |

---

## 2. Licence Audit (`G` @ `ac5b6416`)

Checked `G:LICENSE`, `G:LICENSES/*`, `G:README.md:167-174`, `G:CHANGELOG.md:45-46`, `G:extension.json:63-64`, `G:extension.cmake:167-170`, and source file headers.

| File(s) in `G` @ `ac5b6416` | Licence | Copyright / notice | Plainly MIT? | Action |
| --- | --- | --- | --- | --- |
| `hip/*` (`ggml_gemv.*`, `packed_gemv.*`, `device.hip.hpp`, `arena.hpp`, `layers.*`, `attention.*`, `executor.*`, etc.) | **MIT** (`G:LICENSE`) | `Copyright (c) 2026 Francesco Moca` (repo-wide MIT; **no per-file headers**) | **Yes** | Safe to adapt. Record repo, commit `ac5b641629477d4505e1bc6d734a4f735282b8fb`, paths, root `G:LICENSE` text, and lack of per-file headers. E27 (`EXPERIMENTS.md:707`) credits `mrsirg97-rgb/libosmos` [[22]](../references.md#r22) (MIT) for the uniform-`Q4_K` idea. |
| Other repo files (`weights.*`, `runner.*`, `engine.*`, `extension.*`, `vision/*`, `tests/*`, `tools/*`, `docs/*`) | **MIT** (`G:LICENSE`) | `Copyright (c) 2026 Francesco Moca` | **Yes** | Not needed (`tests/gguf_gpu_test.cpp` informs test design). |
| `pretokenizer.{hpp,cpp}`, `unicode.{hpp,cpp}` | **MIT** (`G:LICENSES/inkling2-gufo.txt`, `:1-2`) | `Copyright (c) 2026 headbouyJB` | **Yes (separate holder)** | Do not touch; if reused, keep `LICENSES/inkling2-gufo.txt`. |
| **`unicode_tables.cpp`** | **Unicode-3.0** (`G:LICENSES/unicode-3.0.txt`, `:1`) | `Copyright © 1991-2026 Unicode, Inc.` | **No** | Do not copy; unrelated to HIP kernels. |
| Model weights referenced in `README.md:173-174` | **Apache-2.0 + Meta Usage Policy** [[4]](../references.md#r4) | Meta | **No** | User-supplied, never redistributed in code/patches. |

**Origin and rewrite note**: no file under `G:hip/` carries an SPDX or copyright header; MIT status rests on root `G:LICENSE` and `G:README.md:167-174` (which names only the pre-tokenizer and Unicode tables as third-party). Keep Francesco Moca's MIT notice alongside repo, commit, exact source paths (`hip/ggml_gemv.hip.cpp`, `hip/arena.hpp`, `hip/packed_gemv.hip.cpp`), and `mrsirg97-rgb/libosmos` (MIT, `Copyright (c) 2026 mrsirg97-rgb`) for the uniform-`Q4_K` check. Gufo uses C++20 (`std::jthread`, templated lambdas) whereas `ggml-cuda` does not, so our `ggml-hip` code is a rewrite following MIT logic rather than a verbatim copy.

---

## 3. Loom Comparison (`LP` @ `f9c2605d`, `LR` @ `ca2bea57`)

Sources: Loom model package `LP` (MIT) and runtime `LR` (Apache-2.0 with LLVM exceptions — ideas described only, no code taken) [[25]](../references.md#r25).

1. **No repacking**: `LP:weights.loom:1-4` returns `0` bytes; kernels read row-major GGUF `Q4_K` (144 B/block) in place.
2. **Switch at 9 rows, FP16 WMMA at 9–16**: `LP:program/llm.loom:57888-57894` sets `%c5_mm = 9`. Rows 1–8 use per-32 INT8 (`g_quant_q8`, `:583-644`) + `v_dot4_i32_iu8`; rows 9–16 (`g_mid_q4_k_*_m16_*`, `:58240-58315`) convert activations to row-scaled FP16 and run **FP16 WMMA**, dequantizing `Q4_K` weights to FP16 in registers (`:40607-40614`).
3. **Half-warp load split + XOR-16 shuffle**: in `g_mid_q4_k_swiglu_m16_k6656_n19968` (`:40312-41186`) and `g_mid_q4_k_store_m16_k19968_n6656` (`:42163-43072`), lanes 0–15 load bytes `0..15` of each 32-B `qs` group, lanes 16–31 load `16..31`, then exchange via `kernel.subgroup.shuffle<xor> ..., 16, 32` (`:40566-40595`).
4. **Fused `gate+up+SwiGLU` and intra-WG split-K**: `g_mid_q4_k_swiglu_*` (`:40312-40363`, 128 threads = 2 N-tiles × 2 K-splits) fuses gate, up, and `silu(gate)*up` (`:41145-41185`); `g_mid_q4_k_store_*` (`:42163-42220`, 256 threads = 1 N-tile of 32 × 8 K-splits) reduces 7 slices in LDS (`:43004-43071`).
5. **Runtime (`LR`)**: direct KFD/DRM user queues via `libamdf` (`LR:README.md:7-11,54-59`, `LR:libamdf/README.md:95-100`), shape-specialized JIT, fixed pools, host completion spin (`LP:README.md:30`, `LP:REPORT.md:18`).
6. **Reported speed** (`LP:REPORT.md:40-59`, Strix Halo 85 W, `UD-Q4_K_XL`, DFlash depth 7): 44.0 tok/s decode (+44% vs `llamacpp-rocm/b1414`), 600–616 tok/s prefill, 87.1 tok/s 4-stream; no vision, 4,096-token output cap (`LP:README.md:50-57`).

| Loom idea | Use in `ggml-hip`? | Reason |
| --- | --- | --- |
| **Half-warp split load + `__shfl_xor(..., 16)`** | Maybe (diagnostic / row-major) | Halves global load instructions per wave when lanes 0–15 and 16–31 duplicate reads. Gufo E8 (`G:EXPERIMENTS.md:202-204`, reported) saw no change on `GroupRows`; mainly useful if patching stock row-major `mmq-few`. |
| **Fused `ffn_gate + ffn_up` (+ SwiGLU)** | Phase 2 | Halves activation traffic and launches; `L:ggml/src/ggml-cuda/fusion.cu:280-310` has fusion hooks (currently NVIDIA-only at `:274`). |
| **Split-K or `BM=64` for `ffn_down` (`6656×19968`)** | Optional post-Step-3 check | At 4–5 WGs/WGP (80–100 WGs in flight across 40 CUs), all 52 WGs of `ffn_down` fit simultaneously; Gufo E8 (`EXPERIMENTS.md:202-204`, reported) saw 64/32-row blocks give no gain / 8% slower. Measure only if `ffn_down` lags. |
| **FP16 WMMA with in-register `Q4_K` dequant** | No | Adds 16 `uitofp` + 16 `fma_f16` per tile and breaks llama.cpp's per-32 `Q8_1` integer dot contract ([design §7](muse-glimmer-1.5-gfx1151.md#design-notes-for-a-new-or-ported-kernel), [§8](muse-glimmer-1.5-gfx1151.md#8-numerics-and-correctness)). |
| **`libamdf` / JIT / spin wait** | No | Outside `ggml-hip` ([architecture](../architecture.md#boundary-to-llamacpp-and-ggml)). |

---

## 4. Stock HIP `b13489` for 3–16 Columns (`L` @ `b4db4ebf`)

### Dispatch chain

In `ggml_cuda_mul_mat` (`L:ggml/src/ggml-cuda/mm.cu:467-513`) for `Q4_K` on `gfx1151`:
1. `use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc)` (`:467`): `mmq_few_use_wmma(cc)` is `true` for RDNA3/3.5/4 (`L:ggml/src/ggml-cuda/mmq-few.cu:1455-1457`); `mmq_few_wmma_ncols_range(GGML_TYPE_Q4_K, cc)` returns **`(3, 16)`** on `gfx1151` (`:1446-1452`, *"tuned on the Radeon 8060S (gfx1151)"*). Requires `ne00 >= 8*QK_K` (`:1628`), `ne12*ne13 <= 65535` (`:1709`), `ne00 % 256 == 0` (`:1721`), 16-byte aligned `src0`/`src1` (`:1725-1726`), and no `ids` (`:1628`).
2. **1–2 cols**: `ggml_cuda_mul_mat_vec_q` (`mm.cu:500-503`, `mmvq.cu:418-425`).
3. **3–16 cols**: `ggml_cuda_mul_mat_q_few` → `ggml_cuda_mul_mat_q_few_wmma` (`mm.cu:505-507`, `mmq-few.cu:1459-1495,1521-1525`).
4. **17+ cols**: `ggml_cuda_mul_mat_q` (`mm.cu:509-511`, RDNA3.5 tiles in `mmq-config-rdna3-5.cuh:129-140`, LDS unpack in `mmq-load-tiles.cuh:753-810`).

### Algorithm of `mul_mat_q_few_wmma` (`mmq-few.cu:1249-1305`, design note `:968-974`)

1. **Activation quantization**: `quantize_mmq_few_wmma_q8_1_cuda` (`L:ggml/src/ggml-cuda/quantize.cu:770-850,1282-1288`; pads to 16 cols at `:1096`) produces 288 `int4`s (4,608 B) per 256-col unit (`quantize.cuh:87-88`): `qs[8][16][2]` (`[sb][col][h]`) and `ds[8][2][2]` (`half2(d, d*sum(q))` for cols `2*v + h`, `v = 0..7`, using `d_inv = 127/amax`, `roundf`, `d = 1/d_inv`, `quantize.cu:774-797`).
2. **Grid & block**: `dim3(ceil(ne01/16), ne12, ne13)` × `dim3(32, 4, 1)` = **128 threads (4 wave32s)** (`mmq-few.cu:1405-1412`). All 4 warps share the same 16 rows and split `K` in 256-col units (`:1275-1277`).
3. **Inner loop (`mmq_few_wmma_vec_dot_q45_K`, `:1097-1153`)**: transposed vs Gufo (`A = src1`, `B = src0`, `C = A @ B`, `:969-972`). Lane `l` holds row `l%16` of `src0` (mirrored in `l` and `l+16` under `AMD_WMMA_256B_AVAILABLE`) and gets 8 cols `2*v + l/16`. Calls `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, acc, false)` (`mma.cuh:1597-1601`). `half = true` (`ne11 <= 8`) skips upper cols and halves the `v` loop (`:1007-1047,1143`).
4. **Reduction**: 4 warps reduce `sum[8]` via 3,072 B LDS (`MMQ_FEW_WMMA_NBYTES_SHARED = 3*8*32*4`, `:981,1279-1297`).

### Possible bottlenecks at 16 columns (all unmeasured; Step 1 decides)

1. **Strided global weight loads**: each lane reads `xr = x + (row0 + lane%16) * stride_row_x` (`:1272`: 3,744 B stride for `K = 6656`, 11,232 B for `K = 19968`); each 4-byte `get_int_b4(bx->qs + 32*j, i)` (`:1123`) spans 16 separate row addresses per wave.
2. **Duplicate half-warp loads**: lanes `0..15` and `16..31` issue identical 4-byte `qs` and header loads (`threadIdx.x % 16`).
3. **No software pipelining**: loads `qs[0..7]` directly before WMMA (`:1120-1141`). Upstream's own staging note (`:973`): *"A ring as in `mul_mat_q_few`, filled through registers without `cp.async`, was slower."*
4. **No LDS activation sharing**: 16-row blocks with K-split warps re-read `src1_q` from global/L2 in every warp (`:1013-1047`; 1,248 blocks × 4 warps for `M = 19968` vs 156 blocks loading `src1` once into LDS).
5. **144 B blocks + per-sub-block 6-bit codes**: +5.9% weight bytes vs 136 B uniform; stock already hoists `dm.x`/`dm.y` (`d`, `dmin`) out of the sub-block loop (`:1151`), but still unpacks 6-bit `ls`/`m` and multiplies inside every sub-block (`:1135-1136,1144-1145`).
6. **Launch bounds**: `__launch_bounds__(128, 1)` (`:1249`); effect of the second argument under HIP was not checked (read from Step 1 compiler metrics).

**Spills**: the source records one spill limit (`:974`): *"A second group of 16 columns spills registers with ROCm 7.2."* `Q5_K` is capped at `(3, 8)` columns on `gfx1151` (`:1448`), attributed in comments to tuning against `MMQ` (`:1425-1426`), not spills. Real VGPR and `ScratchSize` counts on ROCm 10.2.0 are measured in Step 1.

**Dispatch point and smallest diagnostic patch**:
- Place an opt-out hook in `ggml_cuda_mul_mat` right after `const bool use_mmq_few = ...;` (`mm.cu:467`), before `mmvq` (`:500-503`) and `mmq_few` (`:505-507`). On acceptance it dispatches the new kernel and returns `false` (meaning weight scale was not folded); on refusal it leaves `use_mmq_few` and all stock branches untouched.
- Smallest non-repacking diagnostic patch to `mmq-few.cu` (~60 lines): replace 8 scalar `get_int_b4` loads (`:1123`) with two `int4` loads per 32-byte `qs` group, optionally test half-warp XOR-16 load splitting or per-block uniform header fast-pathing. Without `GroupRows` repacking, inter-lane strides remain 3.7–11.2 KB and activations are not shared across 8 waves; measure stock first (Step 1).

---

## 5. Format Differences and Arithmetic (Projected)

| Dimension | Gufo Meta INT4 (`packed_gemv`) | Target: Meta `Q4_K` GGUF + llama.cpp `Q8_1` | Cost / consequence |
| --- | --- | --- | --- |
| **Weight block (256 vals)** | 128 B nibbles (even/odd) + FP16 `scale` + FP16 `offset` = **132 B**. | `block_q4_K` (`L:ggml/src/ggml-common.h:360-370`): 144 B raw. Uniform packed: 128 B `qs` (4×32 B: low nibbles = even sub-block, high = odd) + 8 B FP32 `(S, B)` = **136 B** (FP16 holds only 91% of scales and 4% of mins exactly, reported `G:EXPERIMENTS.md:708-711` [[18]](../references.md#r18)). | +3.03% bytes vs INT4 safetensors; **-5.56%** vs raw 144 B `Q4_K`. `qs` matches contiguous 32-col sub-blocks directly (no even/odd activation de-interleaving). |
| **Activations** | 1 FP16 scale/token; 1 `x_sum` per 256 cols. | Per-32 `Q8_1` (`quantize.cu:770-798`): two separately rounded FP16 values in `half2`: **`a_j = FP16(d_j)`** and **`t_j = FP16(d_j * sum(u_j))`**. | Flush INT32 WMMA acc every 32 cols (8×/block) and read both `a_j` and `t_j` ([design §7](muse-glimmer-1.5-gfx1151.md#design-notes-for-a-new-or-ported-kernel)). Keeps llama.cpp's 1–3% better perplexity (reported [[20]](../references.md#r20)). |
| **Block formula** | `total[i] += S_i * dot_256 + B_i * x_sum_256` (then `* x_scale`). | **Hoisted uniform `Q4_K`**: `total[i] += S_i * sum_{j=0..7}(a_j * dot(q_j, u_j)) + B_i * sum_{j=0..7}(t_j)`. | Saves 89 epilogue VALU ops/block (**35%**, 167 vs 256 in Gufo unhoisted; 10% of modelled cycles, 864 → 775) and 56 LDS reads/block (8 vs 64 `s_sm` reads/wave), for 9 extra VGPRs (`acc_q[8]` + `t_sum`). |

**Hardware and rate inputs**: `gfx1151`, **40 CUs** [[32]](../references.md#r32), wave32 WMMA [[33]](../references.md#r33), 32 MiB MALL, 2 MiB L2, 128 KiB LDS/WGP (64 KiB/WG), 1,536 VGPRs/SIMD (granule 24, max 16 waves/SIMD) [[32]](../references.md#r32) [[36]](../references.md#r36). Bandwidth scenarios: **273.06 GB/s** (LPDDR5X-8533 spec [[34]](../references.md#r34)), **240 GB/s** (8060S sustained read, reported [[35]](../references.md#r35)), **219 GB/s** (Gorgon Halo stock Vulkan 1-row effective, measured [[1]](../references.md#r1)). Primary matrix rate: **49–51 TOP/s** INT8 on 8060S (reported [[35]](../references.md#r35), ~2.4–2.5 GHz sustained). Model-assumed rows below (`61.44 TOP/s` at 3.0 GHz peak [[34]](../references.md#r34) and `WMMA+VALU`) assume 2 SIMDs/CU (80 SIMDs: not in AMD's table [[32]](../references.md#r32), equal to the "40 × 512 FLOP/clk" reported for WMMA in [[35]](../references.md#r35) table 1), 1 cycle/VALU, and zero load/LDS/barrier stall.

#### Products, blocks, and bytes (`19968×6656` and `6656×19968`, 16 rows)

| Quantity | 1 block (1×256×16) | 1 wave (16×256×16) | 1 WG (128×256×16) | FFN `gate`/`up` (`19968×6656`) | FFN `down` (`6656×19968`) | All 52 layers FFN (156 matrices) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q4_K` blocks (`K/256`) | 1 | 16 | 128 | 519,168 (`26`/row) | 519,168 (`78`/row) | 80,990,208 |
| 128-row workgroups | — | — | 1 | **156** | **52** | 18,928 |
| MACs / Ops (`2×MAC`) | 4,096 / 8,192 | 65,536 / 131,072 | 524,288 / 1,048,576 | 2.1265 G / 4.2530 Gops | 2.1265 G / 4.2530 Gops | 331.74 G / 663.47 Gops |
| `16×16×16` WMMAs | 1 (amort.) | **16** (2/sub-blk) | **128** | **519,168** | **519,168** | 80,990,208 |
| Weights (136 B / 144 B) | 136 / 144 B | 2,176 / 2,304 B | 17,408 / 18,432 B | **70.607** / 74.760 MB | **70.607** / 74.760 MB | **11.015** / 11.663 GB |
| Activations `Q8_1` (16 cols) | — | — | 4,608 B | 0.120 MB (117 KiB) | 0.359 MB (351 KiB) | 31.15 MB |
| Output FP32 (16 cols) | — | — | 8,192 B | 1.278 MB (1,248 KiB) | 0.426 MB (416 KiB) | 155.06 MB |

#### Per-wave instruction counts per 256-column group (source ops; compiler output unmeasured)

| Instruction class | INT4 (`packed_gemv`) | Uniform `Q4_K` hoisted (proposed) | Uniform `Q4_K` unhoisted (`ggml_gemv`) |
| --- | ---: | ---: | ---: |
| Global loads (weights, per lane) | 8×`b128` + 2×`b16` (128 thr) | 8×`b128` (`qs`) + 1×`b64` (`half==0`) | Same |
| Global loads (acts, coop. 256 thr) | 1×`b128` + 1×`b32` (16 thr) | 1×`b128` (`q`) + 1×`b32` (`half2 ds`, 128 thr) | 1×`b128` + 2×`b32` (128 thr) |
| Nibble unpack VALU (`and`/`lshr+and`) | ~96 | ~96 | ~96 |
| LDS reads (`ds_read`, per lane) | 16 `b128` + 1 `b32` + 8 `b64` = **25** | 16 `b128` + 8 `b32` + 8 `b64` = **32** | 16 `b128` + 16 `b32` + 64 `b64` = **96** |
| **WMMA instructions** | **16** (512 SIMD cycles) | **16** (512 SIMD cycles) | **16** (512 SIMD cycles) |
| Epilogue VALU | 8 `cvt` + 16 `fma` = **24** | 16 `cvt_f16` + 7 `add` + 64 `cvt_i32` + 80 `fma` = **167** | 64 `cvt_i32` + 64 `mul` + 128 `fma` = **256** |
| **Modelled WMMA + VALU cycles** | **~632** | **~775** | **~864** |

#### LDS per workgroup (16 rows, double-buffered)

| Buffer | Shape & type | Bytes | Notes |
| --- | --- | ---: | --- |
| `s_xq` (activation INT8 codes) | `[2][16][16]` `uint4` | 8,192 B | XOR-swizzled `chunk ^ (row & 7)` |
| `s_ds` (activation `half2(a_j, t_j)`) | `[2][16][8]` `half2` | 1,024 B | Saves 1,024 B vs Gufo's two FP32 arrays |
| `s_sm` (weight uniform `float2(S, B)`) | `[8][16]` `float2` | 1,024 B | Per wave, single-buffered (`half==0` + `wave_barrier`) |
| **Total (proposed)** | | **10,240 B (10.0 KiB)** | Fits 12 WGs/WGP in 128 KiB LDS (no LDS limit; cf. Gufo 11.0 KiB uniform / 18.0 KiB general) |

#### Bandwidth vs matrix-rate time bounds (all projected, 136 B uniform `Q4_K`)

Arithmetic intensity at 16 rows: `4.2530 Gops / 70.607 MB = 60.24 ops/B` (far below `50 TOP/s / 240 GB/s = 208.3 ops/B`).

| Bound (projected, 136 B uniform `Q4_K`) | One `gate`/`up` (`19968×6656`) | One `down` (`6656×19968`) | All 52 layers FFN (156 matrices) |
| --- | ---: | ---: | ---: |
| **Bandwidth: 273.06 GB/s** (spec [[34]](../references.md#r34); W+A+O) | 0.264 ms (0.259 ms W-only) | 0.261 ms (0.259 ms W-only) | 41.0 ms (40.3 ms W-only) |
| **Bandwidth: 240 GB/s** (8060S read, reported [[35]](../references.md#r35); W+A+O) | **0.300 ms** (0.294 ms W-only) | **0.297 ms** (0.294 ms W-only) | **46.7 ms** (45.9 ms W-only) |
| **Bandwidth: 219 GB/s** (Vulkan 1-row, measured [[1]](../references.md#r1); W+A+O) | 0.329 ms (0.322 ms W-only) | 0.326 ms (0.322 ms W-only) | 51.2 ms (50.3 ms W-only) |
| *Bandwidth @ 240 GB/s, 144 B raw `Q4_K` (W-only)* | *0.312 ms* | *0.312 ms* | *48.6 ms* |
| **Matrix rate: 49–51 TOP/s** (8060S INT8, reported [[35]](../references.md#r35)) | **0.083–0.087 ms** | **0.083–0.087 ms** | **13.0–13.5 ms** |
| *Matrix rate: 61.44 TOP/s* (assumes 80 SIMDs @ 3.0 GHz [[34]](../references.md#r34)) | *0.069 ms* | *0.069 ms* | *10.8 ms* |
| *WMMA + hoisted VALU* (assumes 80 SIMDs, 775 cyc, 0 stall) | *0.105 ms @3.0 / 0.128 ms @2.45 GHz* | *same* | *16.3 / 20.0 ms* |

---

## 6. Proposed Kernel Specification

### 6.1 Private layout, side-table interface, invalidation, and HIP graph capture

For a `GGML_TYPE_Q4_K` weight tensor with `M = ne[1]` rows, `K = ne[0]` columns (`K % 256 == 0`), `G = K / 256` super-blocks/row, partitioned into `RG = ceil(M / 128)` row-groups (`tall = min(128, M - 128*rg)`), allocate one `hipMalloc` buffer with 256-byte plane alignment:
- **Plane 0 — `qs` payload** (`offset 0`, `align256(M * G * 128)` bytes):
  `payload_off(rg, g, r) = (128 * rg * G + g * tall + r) * 128` — exact 128-byte copy of `block_q4_K::qs` (16-byte aligned, 8×`uint4`).
- **Plane 1 — uniform `(S, B)`** (`offset meta_base = align256(M * G * 128)`, `align256(M * G * 8)` bytes):
  `meta_off(rg, g, r) = meta_base + (128 * rg * G + g * tall + r) * 8` — FP32 `float2{__half2float(d) * float(sc0), -__half2float(dmin) * float(mn0)}` (8-byte aligned).

One FFN matrix (`19968×6656` or `6656×19968`): Plane 0 = 66,453,504 B, Plane 1 = 4,153,344 B, total = **70,606,848 B (67.34 MiB)**. Original `tensor->data` is never modified ([architecture](../architecture.md#boundary-to-llamacpp-and-ggml)).

**Side-table interface (`L:ggml/src/ggml-cuda/ggml-cuda.cu`)**:
- `ggml_backend_cuda_buffer_context` is private inside `ggml-cuda.cu:1048`. Store the side-table (guarded by a mutex) inside it and free it in `ggml_backend_cuda_buffer_free_buffer` (`:1145-1148`). Declare three functions in `mmq-glimmer-q4k.cuh`, implemented in `ggml-cuda.cu`:
  - `lookup(const ggml_tensor * src0)` keyed by `(src0->data, M, K, nb01)`; first verifies `src0->buffer != nullptr && ggml_backend_buffer_is_cuda(src0->buffer)` (`:1150-1152`) before casting `buffer->context` (host buffers use another context, `:1923-1925`).
  - `insert(ggml_backend_buffer_t buf, entry)`.
  - `drop_range(ggml_backend_buffer_t buf, size_t offset, size_t size)` (and `drop_all(buf)` on `clear`/`free_buffer`), with `offset` counted from `ggml_backend_cuda_buffer_get_base` (`:1154`); hooks pass `(char *) tensor->data - base + offset` (for 2D writes `:1213-1229, 2363-2372`, span is `(n_copies - 1) * stride_tensor + size` when `n_copies > 0`, not `size`).
- **Safe deferred free on `drop_range`/`drop_all`**:
  1. Under the table mutex, unlink any overlapping entries and bump `device_packed_epoch[device]`. If nothing was evicted, return immediately without syncing (so unrelated async writes never stall the device).
  2. If entries were evicted, **release the mutex**, wait for `ggml_cuda_lock_counter == 0` (matching `~ggml_backend_cuda_context`, `:1019-1020`, so `hipDeviceSynchronize`/`hipFree` never runs mid-capture on another thread), call `ggml_cuda_set_device(device)` (needed because `~ggml_backend_cuda_buffer_context`/`:1132-1142` and async hooks/`:2345-2372` do not set the device), then `hipDeviceSynchronize()` and `hipFree()` each evicted pointer.

**Build point, invalidation hooks, and HIP graph capture**:
- `ggml_backend_cuda_graph_compute` runs directly on call 1, captures on call 2 when unchanged (`:2937-2946`, `cudaStreamBeginCapture` at `:2972`), and checks only `src->data`, `ne`, `nb` (`:2539-2545`). Never run check/readback/`hipMalloc`/pack during stream capture, and never let a replayed graph read a freed or stale copy:
  1. **Build outside capture and before replay decision**: either eagerly at upload (`set_tensor` on weights buffers, avoiding a first-step pause) or lazily in a pre-graph pass over `MUL_MAT` nodes at the top of `ggml_backend_cuda_graph_compute`, right after `ggml_cuda_set_device` (`:2918`, outside `#ifdef USE_CUDA_GRAPH` and **before `ggml_cuda_graph_update_required` at `:2935`**). Replay is decided at `:2935-2957`, so any insert or drop after `:2935` would be missed. On `hipMalloc` failure, record `REFUSED_OOM` and fall back to stock.
  2. **Per-device graph epoch**: maintain `std::atomic<uint64_t> device_packed_epoch[GGML_CUDA_MAX_DEVICES]` (buffer hooks have no backend context), bumped on every `insert`/`drop_range`/`drop_all`. Add `uint64_t packed_epoch = 0` to `ggml_cuda_graph` beside `uid` (`L:ggml/src/ggml-cuda/graph.cuh:55`). At the top of `ggml_cuda_graph_update_required` (`:2505-2552`), read `cur_epoch`, compute `const bool epoch_changed = (graph->packed_epoch != cur_epoch)`, write `graph->packed_epoch = cur_epoch`, gate the reused-graph early return (`:2511-2518`) on `!epoch_changed`, and if `epoch_changed` set `res = true` and fall through so `graph->uid` (`:2520`) and `graph->node_props` (`:2523-2549`) are still populated on a fresh graph (returning `true` early before `:2520-2549` would leave `node_props` empty on call 1 and waste an extra uncaptured step, or loop if `packed_epoch` were not updated). Storing the epoch only in `node_properties` (`graph.cuh:57-63`) fails for reused graphs because `:2511-2518` returns before comparing node properties. Returning `true` resets warm-up, runs directly once, and re-captures on the next unchanged call (`:2949-2957`). Until epoch invalidation lands, refuse the new path while `graph->is_enabled()` (`graph.cuh:66-69`; counted in `refused_graph`).
  3. **Invalidation hooks**: call `drop_range` **before** DMA writes and **before** staged/pinned early returns in `set_tensor` (`:1194-1198`), `set_tensor_2d` (`:1219-1223`), and `set_tensor_n` (`:1246-1249`), as well as `memset_tensor`, `cpy_tensor` (`:1291`), `cpy_tensor_n` (`:1316`, resolving `dst->view_src ? dst->view_src->buffer : dst->buffer` and checking `ggml_backend_buffer_is_cuda`), `clear`, `free_buffer` (`:1145-1385`), async `set_tensor*` (`:2345-2372`), and `ggml_backend_cuda_cpy_tensor_async` (`:2385`, destination side). `GGML_BACKEND_BUFFER_USAGE_WEIGHTS` is also used by `F32` attention rotation matrices (`L:src/llama-kv-cache.cpp:407-408,417`, written via hooked `ggml_backend_tensor_set`); as defence in depth, the pre-graph pass also drops any private entry overlapping any graph node's destination.

### 6.2 Tile, activation interface, and launch call

- **Tile & grid**: `BM = 128` rows, `BN = 16` cols, `BK = 256`; 256 threads (8 wave32s, 16×16/wave); grid `dim3(ceil(M / 128), 1, 1)` (single-channel/sample only: `ne02 == ne03 == 1 && ne12 == ne13 == 1`).
- **Activation quantizer**: reuse `quantize_mmq_few_wmma_q8_1_cuda` (`L:ggml/src/ggml-cuda/quantize.cu:1282-1288`; pads to 16 zeroed cols at `:1096`), passing `MMQ_Q8_1_DS_LAYOUT_DS4` directly (`mmq_few_ds_layout` is `static` in `mmq-few.cu:53`):
  ```cpp
  ggml_cuda_pool_alloc<int4> src1_q(ctx.pool(), int64_t(nunits) * MMQ_FEW_WMMA_Q8_1_INT4);
  quantize_mmq_few_wmma_q8_1_cuda(src1->data, src1->type, src1_q.get(), MMQ_Q8_1_DS_LAYOUT_DS4,
      ne10, nb11/nb10, nb12/nb10, nb13/nb10, ne11, 1, 1, stream); // cf. mmq-few.cu:1469-1471
  ```
- **Launch call** (cf. `mmq-few.cu:1405-1412`):
  ```cpp
  const ggml_cuda_kernel_launch_params params(dim3((ne01 + 127) / 128, 1, 1), dim3(256, 1, 1), 0, stream);
  ggml_cuda_kernel_launch(mul_mat_q4k_uniform_w32_128x16, params, ...);
  ```

### 6.3 Pseudocode with WMMA steps

Origin: the staging, swizzle, pipelining, and lane roles below are adapted from `GemvQ45KInt8Kernel` in `franzmoca/muse-glimmer-gufo-extension` @ `ac5b641629477d4505e1bc6d734a4f735282b8fb`, `hip/ggml_gemv.hip.cpp:636-851`, MIT, `Copyright (c) 2026 Francesco Moca` [[57]](../references.md#r57); the activation layout is llama.cpp's [[56]](../references.md#r56) (MIT). Code derived from it keeps that copyright and permission notice (§2).

```cpp
// Launch: grid(ceil(M/128), 1, 1), block(256), shared=0 (static 10,240 B)
// Compile guard: #if defined(AMD_WMMA_256B_AVAILABLE) ... #else NO_DEVICE_CODE; #endif
__global__ void __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(192)))
mul_mat_q4k_uniform_w32_128x16(
    const uint4*  __restrict__ w_qs,    // Plane 0: GroupRows 128 B payloads
    const float2* __restrict__ w_sm,    // Plane 1: GroupRows FP32 (S, B)
    const int4*   __restrict__ y_q8,    // quantize_mmq_few_wmma_q8_1_cuda output
    float*        __restrict__ dst,
    int M, int N, int nunits, int stride_col_dst) {

  using v4i = int __attribute__((ext_vector_type(4)));
  using v8i = int __attribute__((ext_vector_type(8)));

  __shared__ __align__(16) uint4  s_xq[2][16][16];  // 8,192 B: [stage][col][bank(col, sb*2+h)]
  __shared__ __align__(16) half2  s_ds[2][16][8];   // 1,024 B: [stage][col][sb] = (a_j, t_j)
  __shared__ __align__(16) float2 s_sm[8][16];      // 1,024 B: [wave][sub] = (S, B)

  const int tid  = threadIdx.x;
  const int wave = tid >> 5;            // 0..7
  const int lane = tid & 31;            // 0..31
  const int sub  = lane & 15;           // 0..15 (weight row within wave, and activation col)
  const int half = lane >> 4;           // 0..1  (even/odd output row pair)
  const int first_row = blockIdx.x * 128;
  const int tall = min(128, M - first_row);
  const int w_local = wave * 16 + sub;
  const bool live = w_local < tall;

  // Coalesced cooperative load of y_q8 unit (256 threads = 8 sb * 16 cols * 2 halves):
  const int x_sb  = tid >> 5;
  const int x_col = (tid >> 1) & 15;
  const int x_h   = tid & 1;
  auto bank = [](int col, int c) { return c ^ (col & 7); };

  uint4  blk_next[8];
  float2 sm_next = make_float2(0.f, 0.f);
  uint4  xq_next;
  half2  ds_next;

  auto fetch_y = [&](int g) {
    const int4* yg = y_q8 + int64_t(g) * MMQ_FEW_WMMA_Q8_1_INT4;
    xq_next = reinterpret_cast<const uint4*>(yg)[(x_sb * 16 + x_col) * 2 + x_h];
    if (x_h == 0) {
      // Matches quantize.cu:792: ds offset = (s*2 + col%2)*8 + col/2
      const half2* dsp = reinterpret_cast<const half2*>(yg + 8 * 16 * 2);
      ds_next = dsp[(x_sb * 2 + (x_col & 1)) * 8 + (x_col >> 1)];
    }
  };
  auto commit_y = [&](int g) {
    int st = g & 1;
    s_xq[st][x_col][bank(x_col, x_sb * 2 + x_h)] = xq_next;
    if (x_h == 0) s_ds[st][x_col][x_sb] = ds_next;
  };
  auto fetch_w = [&](int g) {
    size_t base = (size_t(first_row) * nunits + size_t(g) * tall + (live ? w_local : 0));
    const uint4* wp = w_qs + base * 8;
    #pragma unroll
    for (int v = 0; v < 8; ++v) blk_next[v] = live ? wp[v] : make_uint4(0,0,0,0);
    if (live && half == 0) sm_next = w_sm[base];
  };

  float total[8] = {0.f};
  fetch_y(0); fetch_w(0); commit_y(0);
  if (nunits > 1) fetch_y(1);

  for (int g = 0; g < nunits; ++g) {
    uint4 now[8];
    #pragma unroll
    for (int v = 0; v < 8; ++v) now[v] = blk_next[v];
    float2 sm_now = sm_next;
    if (g + 1 < nunits) fetch_w(g + 1);
    __syncthreads();
    if (g + 1 < nunits) commit_y(g + 1);
    if (g + 2 < nunits) fetch_y(g + 2);
    if (half == 0) s_sm[wave][sub] = sm_now;
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_sched_barrier(0);

    const int st = g & 1;
    float acc_q[8] = {0.f};
    float t_sum    = 0.f;

    #pragma unroll
    for (int grp64 = 0; grp64 < 4; ++grp64) {
      const uint4 qw0 = now[2 * grp64];
      const uint4 qw1 = now[2 * grp64 + 1];
      #pragma unroll
      for (int qh = 0; qh < 2; ++qh) {
        const int sb = 2 * grp64 + qh;
        const int sh = 4 * qh;
        const v4i w0{ int((qw0.x >> sh) & 0x0F0F0F0Fu), int((qw0.y >> sh) & 0x0F0F0F0Fu),
                      int((qw0.z >> sh) & 0x0F0F0F0Fu), int((qw0.w >> sh) & 0x0F0F0F0Fu) };
        const v4i w1{ int((qw1.x >> sh) & 0x0F0F0F0Fu), int((qw1.y >> sh) & 0x0F0F0F0Fu),
                      int((qw1.z >> sh) & 0x0F0F0F0Fu), int((qw1.w >> sh) & 0x0F0F0F0Fu) };
        const uint4 xb0 = s_xq[st][sub][bank(sub, 2 * sb)];
        const uint4 xb1 = s_xq[st][sub][bank(sub, 2 * sb + 1)];
        const v4i b0{ int(xb0.x), int(xb0.y), int(xb0.z), int(xb0.w) };
        const v4i b1{ int(xb1.x), int(xb1.y), int(xb1.z), int(xb1.w) };

        v8i dot{0, 0, 0, 0, 0, 0, 0, 0};
        // A = unsigned u8 weight nibbles (0..15), B = signed i8 activations (-127..127)
        dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, w0, true, b0, dot, false);
        dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, w1, true, b1, dot, false);

        const float2 ds = __half22float2(s_ds[st][sub][sb]);  // ds.x = a_j, ds.y = t_j
        t_sum += ds.y;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
          acc_q[i] = fmaf(float(dot[i]), ds.x, acc_q[i]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }

    // Apply uniform block (S, B) once per 256 columns (hoisted, design §7):
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 sm = s_sm[wave][2 * i + half];
      total[i] = fmaf(sm.x, acc_q[i], fmaf(sm.y, t_sum, total[i]));
    }
  }

  if (sub < N) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = first_row + wave * 16 + 2 * i + half;
      if (row < M) dst[int64_t(sub) * stride_col_dst + row] = total[i];
    }
  }
}
```

### 6.4 Register and occupancy estimate (projected)

| Live state | VGPRs | Notes |
| --- | ---: | --- |
| `total[8]` + `acc_q[8]` + `t_sum` | 17 | Persistent across `g` / sub-block loops |
| `blk_next[8]` + `now[8]` | 64 | Software-pipelined 128 B weight payload |
| `sm_next` + `sm_now` + `xq_next` + `ds_next` | 9 | Prefetch buffers |
| Active WMMA fragments (`w0,w1,b0,b1,dot`) | 24 | 16 if `w0`/`b0` consumed before `w1`/`b1` |
| Pointers, indices, temporaries | ~20 | |
| **Named-variable floor (projected)** | **~134+** | Omits epilogue `float2` scale loads (up to 16 VGPRs if hoisted), masks, and LDS addresses. Start at `__launch_bounds__(256)` + `amdgpu_num_vgpr(192)` (`G:hip/ggml_gemv.hip.cpp:637-638`: 8 waves/SIMD = 4 WGs/WGP). Measure real VGPRs and `ScratchSize` via `-Rpass-analysis=kernel-resource-usage`; try `144` (10 waves/SIMD = 5 WGs/WGP) only if `ScratchSize == 0` and timing holds (`168` gives 9 waves/SIMD, adding no whole 8-wave workgroup per WGP over `192`). |

Verify `ScratchSize: 0` (`-Rpass-analysis=kernel-resource-usage`) and `private_segment_fixed_size: 0` (`llvm-objdump`).

### 6.5 Uniform check, fallback guards, and switches

- **Uniform check**: inspect every `block_q4_K` of `src0` (`M * (K / 256)` blocks) with `Q4KHeader::Uniform()` (`G:hip/ggml_gemv.hip.cpp:1931-1938`):
  ```cpp
  // scales[0..11] viewed as uint32_t scales, mins, rest; s = scales & 63u; m = mins & 63u;
  // uniform iff scales == (s | ((s >> 4) << 6)) * 0x01010101u
  //          && mins   == (m | ((m >> 4) << 6)) * 0x01010101u
  //          && rest   == ((s & 15u) | ((m & 15u) << 4)) * 0x01010101u;
  ```
  Run GPU `uniform_check_q4k_kernel` (`atomicOr(&not_uniform, 1)` on any bad block; 4-byte D2H readback outside graph capture); if `0`, allocate and run GPU `pack_uniform_q4k_kernel`. Reading 14.91 GB and writing 14.08 GB across all uniform tensors is **~120 ms projected** at 240 GB/s.
- **Eligibility guards** (checked before submission; any refusal increments a counter and falls through untouched to stock):
  1. `GGML_HIP_GLIMMER_Q4K` unset or non-zero (`ggml_cuda_env_int(name, 1) != 0`, `L:ggml/src/ggml-cuda/ggml-cuda.cu:152-155`; note `ggml_cuda_env_flag` at `:147-150` reads unset as off).
  2. Device is `gfx1151` (`GGML_CUDA_CC_IS_RDNA3_5(cc)` or exact `gfx1151`).
  3. `src0->type == GGML_TYPE_Q4_K`, `src1->type == GGML_TYPE_F32 || BF16`, `dst->type == GGML_TYPE_F32`, `op == GGML_OP_MUL_MAT` (no `MUL_MAT_ID`, no `fusion`).
  4. Contiguous `src0` (`nb00 == sizeof(block_q4_K)`, `nb01 == (ne00/256)*144`), 16-byte aligned `src0->data` and `src1->data`, `ne00 >= 2048`, `ne00 % 256 == 0`, `ne01 > 0`, and `ne02 == ne03 == 1 && ne12 == ne13 == 1`.
  5. `GGML_BACKEND_BUFFER_USAGE_WEIGHTS`, not `GGML_TENSOR_FLAG_PARAM`, not a view (`src0->view_src == nullptr`).
  6. `min_cols <= ne11 <= 16` (`GGML_HIP_GLIMMER_Q4K_MIN_COLS`, default `3`, configurable to `1` to test against `mmvq`).
  7. 100% uniform blocks, `hipMalloc` succeeded, and graph-capture safety (§6.1) holds.
- **Switches & counters**: `GGML_HIP_GLIMMER_Q4K=0` disables kernel and packing; `GGML_HIP_GLIMMER_Q4K_STATS=1` prints atomic counters on context teardown (`dispatches`, `tensors_packed`, `refused_nonuniform`, `refused_shape_or_view`, `refused_oom`, `refused_graph`, `invalidations`).

### 6.6 Test plan (mapped to [design §8](muse-glimmer-1.5-gfx1151.md#8-numerics-and-correctness))

1. **Unpacking & lifecycle**: bit-exact decode of `(w_qs, w_sm)` vs `dequantize_row_q4_K`; tests with 1 bad block, odd `M` (`129, 255`), view (`view_src != nullptr`), `set_tensor`/`cpy_tensor_async` overwrite, **post-capture weight rewrite on a reused graph (same `cgraph->uid`)**, and forced `hipMalloc` failure.
2. **Dispatch counters**: with `GGML_HIP_GLIMMER_Q4K_STATS=1`, assert `dispatches > 0` on supported uniform shapes at 3–16 cols and `0` on every refused case (non-uniform `Q4_K`, `ne11 = 17`, multi-channel, views, `GGML_HIP_GLIMMER_Q4K=0`).
3. **Single matrix product**: stock `test-backend-ops` quantizes random floats (`L:tests/test-backend-ops/common.cpp:146`, non-uniform `Q4_K`) at small `K = 256` (`gemm.cpp:1090`), and `add_perf_cases_gemm` (`gemm.cpp:1949`) lacks `19968×6656` and `6656×19968`. Add dedicated uniform-`Q4_K` test cases (equal 6-bit scale/min codes across all 8 sub-blocks, random `d`, `dmin`, `qs`, weights-usage buffer) at `N = 1..17` across `19968×6656`, `6656×19968`, `4096×6656`, `6656×4096`, `256×6656`, `202048×6656`, FFN perf cases, a scalar FP32 CPU reference in `reference/`, and adversarial inputs (zeros, ±127/0/15, uneven sub-block scales, misaligned tensors). Verify quantizer outputs (`u_j`, `a_j`, `t_j`), exact INT32 dots, FP32 error within Step-1-fixed stock tolerances vs FP64 sum, zero NaN/Inf, and bit-identity across `N = 3..16` for any fixed row.
4. **Whole model**: fixed public texts at 2K and 32K vs FP32 CPU Hugging Face Transformers [[5]](../references.md#r5) with ggml-decoded weights; KL and max logit error within Step-1-fixed stock tolerances.
5. **Server & async/graph stress**: single vs ≥2 slots, cancellation, rejected first draft, prompt-cache reuse, vision, tool calls — run repeatedly with `HIP_LAUNCH_BLOCKING` unset, with **HIP graphs ON (`GGML_CUDA_DISABLE_GRAPHS` unset, confirmed via `GGML_CUDA_GRAPH_DEBUG=1` `"CUDA graph warmup complete"`, `ggml-cuda.cu:2942`) and OFF (`GGML_CUDA_DISABLE_GRAPHS=1`, `graph.cuh:67`)**, plus the 8-hour soak test ([architecture](../architecture.md#soak-test-and-injected-stall)).

### 6.7 Build requirements

- **Toolchain & kernel**: ROCm 10.2.0 (`gfx1151` apt packages [[40]](../references.md#r40), compatibility matrix [[42]](../references.md#r42); upstream minimum HIP ≥ 6.3 at `L:ggml/src/ggml-hip/CMakeLists.txt:54-56`), Linux ≥ 6.18.4 [[49]](../references.md#r49). Packaging, `RPATH`, glibc 2.34 builder, BLAS retention, and LGPL source handling follow [architecture §HIP build](../architecture.md#hip-build).
- **CMake flags** (`L:ggml/src/ggml-hip/CMakeLists.txt`, `L:ggml/CMakeLists.txt:216-222`):
  ```bash
  HIPCXX=/opt/rocm/lib/llvm/bin/clang++ cmake -B build \
    -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DCMAKE_BUILD_TYPE=Release \
    -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON -DGGML_HIP_EXPORT_METRICS=ON
  ```
  `-DGGML_HIP_EXPORT_METRICS=ON` enables `-Rpass-analysis=kernel-resource-usage --save-temps` (`ggml-hip/CMakeLists.txt:114-116`).
- **Build guards & per-file FP flags**: because `ggml-hip/CMakeLists.txt:63` globs `../ggml-cuda/*.cu` (compiled by both CUDA and HIP), wrap the kernel body in `#if defined(AMD_WMMA_256B_AVAILABLE)` (`L:ggml/src/ggml-cuda/common.cuh:203-205`) / `#else NO_DEVICE_CODE; #endif`. Apply strict FP flags matching Gufo (`G:extension.cmake:53-55`; never `-funsafe-math-optimizations` [[14]](../references.md#r14)) in `ggml/src/ggml-hip/CMakeLists.txt`:
  ```cmake
  set_source_files_properties(../ggml-cuda/mmq-glimmer-q4k.cu PROPERTIES
      COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off;-fhip-fp32-correctly-rounded-divide-sqrt")
  ```

### 6.8 Open risks

1. **Compute queue stall** [[44]](../references.md#r44) [[45]](../references.md#r45): open AMD bug on `gfx1151` (including ROCm 10.2.0) where compute queues hang at 100% busy under intermittent 4-bit WMMA bursts or 128K prefill; killing a wedged process can wedge the GPU. Addressed by external supervision ([architecture](../architecture.md#supervision)) and our own 8-hour soak test (not the AGPL reproducer).
2. **Async HIP batching bug** [[28]](../references.md#r28): `strix-llama.cpp` reports wrong batched HIP output on `gfx1151` unless `HIP_LAUNCH_BLOCKING=1`. Unknown on `b13489` + ROCm 10.2.0; Step 1 verifies before tuning.
3. **Spills and alignment regressions**: ROCm 7.2 spilled a second 16-col tile (`mmq-few.cu:974`); ROCm 10.0 lost shared-memory alignment on Windows [[58]](../references.md#r58). Mitigate with `__align__(16)` on all `__shared__` arrays, no arrays of structs for staged values (`G:hip/ggml_gemv.hip.cpp:622-623`), `ScratchSize == 0` checks for any array copied from memory, and starting at `amdgpu_num_vgpr(192)` (lowering only if `ScratchSize` stays 0).
4. **WMMA `-0.0` sign sensitivity** [[59]](../references.md#r59) (Gufo E4): affects FP16 WMMA (not INT8 WMMA); relevant to attention/FP16 paths.
5. **Memory footprint & first-use pause**: keeping original `Q4_K` (14.91 GB) plus packed copy (14.08 GB all uniform / ~11.0 GB FFN-only) adds 11–14 GB RAM (OOM fallback protects 32–64 GB hosts). Lazy packing adds ~120 ms projected on the first 3–16-col step unless packed eagerly at upload.
6. **HIP graph capture & recapture**: varying row counts (`N = 1..16`) trigger re-capture (`ggml-cuda.cu:2539-2551,2930-2960`); private-copy invalidation relies on `device_packed_epoch` checked before the reused-graph return (§6.1).
7. **Unmeasured target silicon**: all published `gfx1151` kernel numbers are on Radeon 8060S (LPDDR5X-8000); none exist yet on Gorgon Halo (Radeon 8065S, 3.0 GHz peak [[34]](../references.md#r34), LPDDR5X-8533).

---

## 7. First Three Coding Steps

Target: pinned `llama.cpp b13489` (`b4db4ebf88c515e9d525c4065748741e0912e829`) on ROCm 10.2.0 (`-DGPU_TARGETS=gfx1151`).

1. **Step 1 — Stock HIP baseline, [design §8](muse-glimmer-1.5-gfx1151.md#8-numerics-and-correctness) tolerances, and async/graph check**:
   - Build unpatched `b13489` with `-DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DGGML_HIP_EXPORT_METRICS=ON`, adding `19968×6656` and `6656×19968` `Q4_K` perf cases at `N = 1, 2, 3, 4, 8, 9, 12, 16, 17, 32` to `add_perf_cases_gemm` (`tests/test-backend-ops/gemm.cpp:1949`).
   - Record stock `test-backend-ops perf -o MUL_MAT` (ms, GB/s), `mul_mat_q_few_wmma` VGPR/`ScratchSize` metrics, stock HIP error vs FP64 sum on FFN shapes and whole-model KL/logit errors over row counts (fixing tolerances before tuning), and an `N = 16` batched check with `HIP_LAUNCH_BLOCKING` unset vs `=1` and HIP graphs ON (`GGML_CUDA_DISABLE_GRAPHS` unset, verified via `GGML_CUDA_GRAPH_DEBUG=1`) vs OFF (`=1`).
   - **Check**: baseline table (≤3% repeat variance) and fixed tolerances recorded; stock resource metrics logged; async/graph batched diff is 0 or reproduced as a hard gate before Step 3.

2. **Step 2 — Uniform detector, `GroupRows` repacker, buffer/graph lifecycle, and uniform test fixtures (no new matmul dispatch yet)**:
   - Add `ggml/src/ggml-cuda/mmq-glimmer-q4k.{cuh,cu}` (`Q4KHeader::Uniform()`, GPU check+pack kernels, `AMD_WMMA_256B_AVAILABLE` guard, strict FP flags in `ggml/src/ggml-hip/CMakeLists.txt`, env switch, stats counters).
   - Implement the §6.1 `lookup`/`insert`/`drop_range`/`drop_all` interface inside `ggml_backend_cuda_buffer_context` (`ggml-cuda.cu:1048,1145`), all invalidation hooks (including 2D spans, early-return placement, `cpy_tensor_async`, and pre-graph destination overlap), and pre-graph packing + `device_packed_epoch` invalidation (or interim `refused_graph` gate).
   - Add scalar FP32 CPU reference in `reference/` and uniform-`Q4_K` test fixtures (all six §6.6 shapes in weights-usage buffers, `N = 1..17`), and check whether every `Q4_K` tensor in Meta's GGUF is uniform.
   - **Check**: 100% bit-exact round-trip decode vs `dequantize_row_q4_K`; 1-bad-block, view, multi-channel, odd `M`, overwrite (`set_tensor`/`cpy_tensor_async`), post-capture reused-graph rewrite, and simulated OOM all refuse/invalidate cleanly with `refused_*`/`invalidations > 0` and zero leaks.

3. **Step 3 — Implement `mul_mat_q4k_uniform_w32_128x16` and dispatch from `mm.cu`**:
   - Implement §6.3 reading `quantize_mmq_few_wmma_q8_1_cuda` (`MMQ_Q8_1_DS_LAYOUT_DS4`), hoisted `(S, B)`, `__align__(16)` double-buffered 10.0 KiB LDS, `__launch_bounds__(256)` + `amdgpu_num_vgpr(192)`, and dispatch hook after `mm.cu:467` (returns `false`, leaves stock untouched on refusal).
   - **Check**:
     - Compiler report shows `ScratchSize == 0`; record VGPRs at `192` and try `144` only if `ScratchSize` stays 0 and timing holds.
     - Uniform-`Q4_K` tests pass at `N = 1..17` with `GGML_HIP_GLIMMER_Q4K` unset/1; `dispatches > 0` on supported uniform shapes and `0` on refused shapes (including stock non-uniform `test-backend-ops`); FP32 error within Step-1 tolerances; fixed-row outputs bit-identical across `N = 3..16`.
     - `test-backend-ops perf -o MUL_MAT` on uniform `19968×6656` and `6656×19968` at `N = 16` is **≥ 10% faster** than Step 1's stock `mul_mat_q_few_wmma` ([roadmap](../roadmap.md#how-speed-is-judged); projected bandwidth bound ~0.30–0.33 ms, not a pass mark — Gufo's reported whole forward on 8060S takes 74.0 ms at 16 rows [[18]](../references.md#r18), ~190 GB/s derived and approximate against our 14.08 GB pass since its file mixes types) with no regression (> -2%) at `N = 1..8` or `N ≥ 17`.

---

## 8. Open Questions

1. **How fast is stock `b13489` `mul_mat_q_few_wmma` on `gfx1151`?** Step 1 answers this; if stock is already close to the bandwidth bound at 16 cols, a small upstream patch to `mmq-few.cu` may suffice instead of repacking.
2. **Does `b13489` + ROCm 10.2.0 reproduce the async HIP batching bug [[28]](../references.md#r28)?** Step 1 checks before tuning.
3. **Are all `Q4_K` tensors in Meta's GGUF uniform, and does `ffn_down` (`M = 6656`) lag `ffn_gate/up`?** Step 2 checks Meta's GGUF; only test `BM = 64` or split-K after Step 3 if `ffn_down` lags (Gufo E8 [[18]](../references.md#r18) saw no gain / 8% slower).
4. **Eager upload packing vs lazy first-use packing, and all uniform tensors (~14 GB) vs FFN-only (~11 GB)?** Eager packing avoids a ~120 ms projected first-step pause.
5. **Does `BM = 128` beat `mmvq` at `N = 1..2`?** Test in Step 3 before fixing `GGML_HIP_GLIMMER_Q4K_MIN_COLS`.
