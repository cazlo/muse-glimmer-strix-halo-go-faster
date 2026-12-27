# HIP: pack uniform Q4_K weights in place (`GGML_HIP_GLIMMER_Q4K_INPLACE=1`), 2026-12-26

**Prototype, off by default (`GGML_HIP_GLIMMER_Q4K_INPLACE=1`), measured on one machine (Gorgon Halo, Radeon 8065S, 192 GB).** [Patches 0019 to 0021](../../patches/hip/README.md#packing-weights-in-place-0019-to-0021).

- **GPU memory saved (measured, 50 ms DRM GTT polling):** **13.6 GiB less** steady GPU memory (`33.39` to `19.77 GiB` with `--mmproj`, `13.62 GiB` saved; `31.58` to `18.22 GiB` without `--mmproj`, `13.37 GiB` saved). Peak GTT during first-request pack is `20.34` vs `33.39 GiB` (**13.05 GiB lower**, only `+0.57 GiB` transient above steady because the head is packed first); peak during wake from idle sleep is `20.39` vs `33.43 GiB` (**13.04 GiB lower**). Packed copy pool drops from `14.26 GiB` to `0.77 GiB` (the 57 doubled `O` tensors), plus at most `143 MiB` per-context rebuild scratch.
- Compared with the doubled copies of the packed kernels, not with stock: after the first request the server holds 0.9 GiB more than right after loading (`18.88` to `19.77 GiB`).
- **Output bit-for-bit equal in 22 of 22 whole-model FP32 logit checks:** `0` bit differences (exact SHA-256 match) between `GGML_HIP_GLIMMER_Q4K_INPLACE=1` and unset across 1 slot (`9/9`), a second context sharing the model (`4/4`), and 4 slots (`9/9`) at `1, 2, 3, 16, 17, 32, 33, 512` rows + warmups, with all GPU switches on. Plus `340/340` CPU byte-for-byte round-trip (`117,827,840` blocks) and `339/339` GPU pack + readback SHA-256 equal to the GGUF files (`282` in place, `57` doubled `O`).
- **Short replay speed (+0.5% limit missed):** **+0.7% to +1.9% total time** against the same binary with the switch off:
  - Four agents, mean of both pairs as run (`off`: `148.17, 150.80` -> `149.49 s`; `on`: `151.81, 152.86` -> `152.34 s`): **+1.9%** (first pair `+2.5%`, where `off-4a-1` ran cold before the APU warmed up).
  - Four agents, warm runs only (`on-4a-1` `151.81 s` and `on-4a-2` `152.86 s` vs warm `off-4a-2` `150.80 s`): **+0.67% to +1.37%**.
  - One agent (`153.95` to `155.30 s`, one run each): **+0.88%** (`+0.9%`).
  - Warm writing steps match off within noise (`code + thinking`: `82.62`–`82.90 s` on vs `82.87 s` warm off, `-0.30%` to `+0.04%`; 1-agent `94.25` vs `94.22 ms/step`, `+0.03%`). The overhead lies outside writing: `+0.42–0.44 s` one-time first-step verify+pack, `+0.56–0.82 s` from 24–33 one-row `head` (`756.5 MiB`) rebuilds at prompt ends (~23–28 ms each in the current uncoalesced rebuild kernel, ~30 GB/s), and `~0.16 ms/graph` in Hard Stop 1's scan.
  - **First answers are slower:** in the memory test the first prompt after a load or wake took 0.43 s longer to read, and writing the first 32 to 48 tokens took 0.07 to 0.46 s longer (`466 -> 629`, `843 -> 914`, `550 -> 1,013 ms`; one run each, the second part not traced).
- **Without a drafter: 2.36 tok/s** (`424.5 ms/tok`, rebuilding 256 tensors on every single-row decode step; **measured 6.1x slower than stock HIP** at `14.37 tok/s` and `6.1x` slower than packing off at `14.35 tok/s`, 2 alternating runs of 256 tokens at `T = 0, seed = 1` on Gorgon Halo). Patch `0020` logs a startup warning (`about 6x slower`) when `GGML_HIP_GLIMMER_Q4K_INPLACE=1` is set without a draft model. A packed kernel for 1 and 2 rows comes later.
- **Attention output `O` stays doubled:** the 57 `4,096 x 6,656` `O` tensors (52 target + 5 drafter, `0.77 GiB`) stay doubled by default (`GGML_HIP_GLIMMER_Q4K_INPLACE_O=1` exists for later evaluation).

`python3 tables.py` computes the tables from the CSV files in this folder.

## 25-run comparison per machine (50 runs, measured)

The 25 runs per machine (50 runs total across Strix Halo, Ryzen AI Max+ 395, Radeon 8060S, 128 GB and Gorgon Halo, Ryzen AI Max+ PRO 495, Radeon 8065S, 192 GB) used our own combined build, whose runtime files (`common/`, `src/`, `tools/`, `ggml/`) are the same as those of the public series byte for byte, apart from one warning text in `hip/0020` that was changed afterwards, with `GGML_HIP_GLIMMER_Q4K_INPLACE=1` and drawn draft trees active alongside unpatched stock Vulkan and stock HIP (`llama.cpp` b13489). Means of ten runs per setting (five seed sets on each machine):

| | Stock Vulkan, 4 agents | Stock HIP, 4 agents | This build, 4 agents | Stock Vulkan, 1 agent | This build, 1 agent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Draft length (tokens) | 6 | 6 | 15 for one writer, 7 each for two to four | 6 | 15 |
| Minutes for all four tasks | 24 | 18 | **10** | 25 | **15** |
| Writing code, tok/s | 79 | 119 | **254** | 63 | **132** |
| Thinking, tok/s | 38 | 57 | **127** | 30 | **49** |
| Reading, tok/s | 340 | 390 | **510** | 370 | **570** |
| Longest pause while another agent's prompt is read, s | 18 | 16 | **3.5** | - | - |
| Peak GPU memory, GiB | 28 | 26 | 27 | 28 | 27 |
| Tasks passed | 40 of 40 | 40 of 40 | 40 of 40 | 40 of 40 | 40 of 40 |

Minutes saved, 95% interval over the five seed sets: **13.7 (12.1 to 15.3)** against stock Vulkan and **8.1 (6.6 to 9.7)** against stock HIP with four agents; **10.5 (9.5 to 11.5)** against stock Vulkan with one agent.

**Conditions:**
- Muse Glimmer 1.5 30B, Q4_K, with its draft model; llama.cpp b13489 as stock; opencode, thinking `high`, temperature 1.0.
- Four small coding tasks. This build's draft settings were chosen on the same four tasks; other work may gain less.
- This build drafts a tree with sampled drafts, the stock builds a plain chain. 6 is the value in daily use here; for stock HIP with four agents only 3 and 6 were compared.
- Tok/s with four agents are totals over the four, measured while all four write and none reads. Divide by 4 for one agent.
- Reading is the time from request to first token for prompts above 64 new tokens; with four agents it includes waiting for the others.

**In-place packing across all 20 runs of this build (`C1` and `C4`):** `inplace_total=282`, `packed_bytes_peak=787.3 MiB`, `refused_oom=0`, `Hard Stop=0`, `0` GPU kernel log errors, and `0.000 GiB` idle-to-idle GTT growth on every run. Peak GPU memory (GTT + VRAM) is `0.8 GiB` above stock HIP (`1.1 GiB` in one 4-agent run on the 8060S that had an unexplained `+296 MiB` mid-run step freed at exit) and `0.8` to `1.0 GiB` below stock Vulkan (`0.5 GiB` in that run). All 200 of 200 tasks (2,000 of 2,000 hidden tests) passed; because every setting passed all tasks, these tasks cannot show a small quality difference. One agent on stock HIP was not run, so the one-agent gain is against stock Vulkan with 6 drafts, not against the best stock setting. The comparison measures all patches together, not this part alone.

## Public-series build and checks (measured)

The exact combined public series (45 patches on `b13489`, git tree `a70d6e2fb0b8`) was built on Gorgon Halo (Radeon 8065S) with 41 compiler warnings (0 new vs the tested combined build) and all 8 core llama.cpp libraries and `llama-server` byte-equal to the tested combined build. It passed all 7 CPU test suites, `166/166` identical `gfx1151` code objects, `test-glimmer-q4k --mode inplace` (default and `INPLACE_O=1`) and `--expect-disabled`, `22/22` exact FP32 logits (packing on vs off), a 4-writer `LLAMA_KV_BRANCH_AUDIT=1` server check (`inplace_total=282`, 789 accepted drawn-tree drafts, 0 Hard Stops, 4 sensible answers), and the alternating 256-token no-drafter timing above (`2.355` vs `14.365` stock HIP / `14.352 tok/s` packing off, `6.10x` / `6.09x` slower). After that timing, only the warning string in `0020` was updated from `"~3x slower"` to `"about 6x slower"`, moving the 45-patch git tree from `a70d6e2fb0b8` to `a5d6879b83de` with that single string diff only. It was not built again after that.

## Server lifecycle GPU memory (measured)

Gorgon Halo, Radeon 8065S, 192 GB; 50 ms DRM GTT/VRAM polling, 1 slot, ctx 32,768, `--mmproj`, `--sleep-idle-seconds 6`. [`memory.csv`](memory.csv).

| Phase | `INPLACE` off (GTT GiB) | `INPLACE=1` (GTT GiB) | Saved (GiB) | Notes |
| --- | ---: | ---: | ---: | --- |
| Baseline idle | 0.167 | 0.167 | 0.000 | VRAM steady ~0.556 GiB both arms |
| After load (with `--mmproj`) | 18.880 | 18.880 | 0.000 | Before first-request pack |
| Peak during first request (pack) | 33.392 | 20.340 | **13.052** | Head packed first (`+0.57 GiB` transient) |
| Steady after first request | 33.392 | 19.769 | **13.623** | Identical greedy answer |
| After image request (64x64 red square) | 33.432 | 19.950 | **13.482** | Identical answer (`752.5` vs `751.3 ms`) |
| Idle sleep (`--sleep-idle-seconds 6`) | 0.384 | 0.384 | 0.000 | Clean sleep |
| Peak during wake | 33.426 | 20.385 | **13.041** | Identical wake answer (`38/113` drafts) |
| Steady after wake | 33.426 | 19.803 | **13.623** | `inplace_total=564` (282 x 2 across sleep/wake) |
| After unload | 0.167 | 0.167 | 0.000 | Zero memory leak |
| Reload peak (no `--mmproj`) | 31.584 | 18.532 | **13.052** | Fresh reload |
| Reload steady (no `--mmproj`) | 31.584 | 18.218 | **13.366** | Identical answer (`26/49` drafts) |

## Alignment diagnostic (measured)

An initial 5-round place test at `+128 B` inside one 14 GiB buffer hit `+1.80%` (`gate/up`) and `+1.32%` (`down`) at 16 rows. An 8-round randomized diagnostic (`test-glimmer-q4k-wide place`, 8 matrices, bit-exact across all arms, clock-matched via cycles) confirmed `+128 B` is slower at 16 rows and `>= 4 KiB` removes the loss; `0019` aligns every packed view to **64 KiB** (minimum per-tensor slack is 208 KiB). [`place-alignment.csv`](place-alignment.csv).

| Shape / Rows | Own alloc (us, MHz) | `+128 B` (raw / eq-clk) | `+4 KiB` (raw / eq-clk) | `+64 KiB` (raw / eq-clk) | `+2 MiB` (raw / eq-clk) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gate/up`, 16 rows | 311.71 us (2,965 MHz) | **+2.07% / +1.96%** | -0.05% / -0.12% | **-0.08% / -0.13%** | -0.29% / -0.18% |
| `gate/up`, 512 rows | 3,672.61 us (2,739 MHz) | -0.20% / +0.11% | +0.23% / +0.44% | +0.12% / +0.56% | +0.12% / +0.18% |
| `down`, 16 rows | 316.50 us (2,957 MHz) | **+1.49% / +1.47%** | -0.26% / -0.24% | **-0.18% / -0.20%** | -0.09% / +0.04% |
| `down`, 512 rows | 3,947.67 us (2,801 MHz) | -0.05% / -0.08% | -0.10% / -0.14% | -0.22% / -0.38% | -0.60% / -0.38% |

## Short replay speed (measured)

Same test binary (`libggml-hip.so` byte-identical to that of the server binary), `--spec-draft-branch`, all GPU and server switches on, `--cache-ram 0`, Gorgon Halo Radeon 8065S. **Misses the +0.5% target.** [`replays.csv`](replays.csv).

| Run | Agents | In-place | Thermal | Total, s | `code + thinking`, s | Reading, s | Reading small, s | Writing `ms/step` (1w / 2w / 3w / 4w) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| `off-4a-1` | 4 | off | cold | 148.17 | 80.89 | 63.18 | 3.81 | 96.66 / 97.14 / 110.92 / 113.30 |
| `on-4a-1` | 4 | on | warm | 151.81 | 82.62 | 64.45 | 4.46 | 96.98 / 97.87 / 115.53 / 116.47 |
| `on-4a-2` | 4 | on | warm | 152.86 | 82.90 | 65.21 | 4.46 | 96.91 / 97.95 / 115.61 / 116.73 |
| `off-4a-2` | 4 | off | warm | 150.80 | 82.87 | 63.77 | 3.88 | 96.79 / 97.77 / 115.09 / 116.99 |
| `off-1a-1` * | 1 | off | warm | 153.95 | 108.45 | 42.57 | 1.83 | 94.22 |
| `on-1a-1` * | 1 | on | warm | 155.30 | 108.48 | 43.42 | 2.28 | 94.25 |

- **4 agents, both pairs as run:** `149.49 -> 152.34 s` (**+1.91%**, first pair `+2.46%` with cold `off-4a-1`).
- **4 agents, warm only:** `150.80 -> 151.81` (**+0.67%**) and `152.86 s` (**+1.37%**).
- **1 agent, warm (1 run each):** `153.95 -> 155.30 s` (**+0.88%**). (\* Both 1a runs carry the identical known `CKPT_SPACING=1024` +86-token cut-back flag on one request.)
- **Overhead breakdown (measured):** `+0.42–0.44 s` one-time first-step verify+pack (paid once per load/wake; steady 512-row median `876.0` vs `876.4 ms`, `+0.04%`); `+0.56–0.82 s` across 24–33 one-row `head` rebuilds at prompt ends (~23–28 ms per 756.5 MiB rebuild in the current 1-thread-per-block kernel at ~30 GB/s; zero rebuilds during writing steps); `~0.16 ms/graph` in Hard Stop 1's host scan.

## Verification checks (measured)

[`checks.csv`](checks.csv).

- **CPU round-trip:** 340/340 eligible Q4_K tensors across target and drafter GGUFs (`117,827,840` blocks), 0 failures, byte-for-byte identical.
- **GPU pack + readback SHA-256:** 339/339 GPU tensors (`282` in place, `57` doubled `O`), 339/339 SHA-256 match the GGUF files (`15,336,622,080` B restored, `remaining_inplace = 0`).
- **Whole-model FP32 logits (`INPLACE=1` vs unset, all GPU switches on):** **22/22 SHA-256 exact matches** (`1` slot `9/9`, second shared context `4/4`, `4` slots `9/9` across `1, 2, 3, 16, 17, 32, 33, 512` rows + warmups; `261` target tensors in place, `1,064` rebuilds, target `packed_bytes_peak` `13.03 -> 0.70 GiB`).
- **Unit, hard-stop, race, and 2D-gap tests (`test-glimmer-q4k --mode inplace`):** all pass under both `INPLACE=1` and `INPLACE_O=1`, including 1/2-row rebuild bit-equality, fused 1-row gate+up+SwiGLU rebuild, row-sliced head (`202,048 x 6,656` in 143 MiB scratch at 1, 2, and 33 rows), captured-graph epoch invalidation across pack and restore, captured small graph surviving scratch growth, concurrent host reader racing pack/restore, two contexts sharing one buffer, full-span sync and async 2D gap writes (`n_copies = 2`, `stride_tensor = (M - 1) * row_bytes`), and forked Hard Stop 1 and Hard Stop 2 abort checks.
- **Unset & code objects:** `test-glimmer-q4k --expect-disabled` passes (0 packs, 0 dispatches); `164/166` code objects in `libggml-hip.so` match the build without `0019` (all three fast Q4_K kernels untouched).
- **No-drafter decode (public series, 2 alternating runs of 256 tokens, `T = 0, seed = 1`):** `2.355 tok/s` (`2.355, 2.356`; `424.5 ms/tok`, `inplace_total=256`, the counter shows 1,536 rebuilds, 78.1 GB, because it leaves out steps replayed from a captured graph) against `14.365 tok/s` (`14.360, 14.370`) on stock HIP (**6.10x slower**) and `14.352 tok/s` (`14.380, 14.324`) with packing off (**6.09x slower**); startup warning logged by `0020` (warning text updated from `"~3x slower"` to `"about 6x slower"` after the timing).
- **Measured vs published patches:** the combined 45-patch public series (tree `a70d6e2fb0b8`) built cleanly and passed all checks above; `0020` then changed only the `"~3x slower"` string to `"about 6x slower"` (tree `a5d6879b83de`, 1-line string diff, not built again).

## Not covered

- **Building and running `patches/hip/` alone without the server patches** (the combined 45-patch public series was built and checked).
- **Attention output `O` in place (`GGML_HIP_GLIMMER_Q4K_INPLACE_O=1`)** timed on 2K and 20K prompts (kept doubled at 0.77 GiB for now).
- **Packed 1- and 2-row kernel** (future work to remove the 6.1x no-drafter penalty and prompt-end 1-row head rebuilds) and **coalesced rebuild/pack kernels** (future work to recover the short-replay overhead).
- **Two gaps in the unit tests:** captured-graph restore checked in a second context, and 512-row row-sliced head without the wide kernel (checked at 1, 2, and 33 rows).
