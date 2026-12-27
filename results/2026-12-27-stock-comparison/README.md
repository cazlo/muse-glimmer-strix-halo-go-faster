# Randomized comparison against stock Vulkan and stock HIP (50 runs), 2026-12-27

**Measured across two machines (25 runs on Strix Halo, Ryzen AI Max+ 395, Radeon 8060S, 128 GB; 25 runs on Gorgon Halo, Ryzen AI Max+ PRO 495, Radeon 8065S, 192 GB): 50 of 50 valid runs, 200 of 200 coding-agent tasks passed, 2,000 of 2,000 hidden unit tests passed, 0 GPU kernel log errors.**

Means of ten runs per setting: five seed sets (`+0, +100, +200, +300, +400`) on each of two machines (Ryzen AI Max+ 395 and PRO 495), run in a frozen randomized order per round. Our build used our own combined build of `llama.cpp` b13489 whose runtime files (`common/`, `src/`, `tools/`, `ggml/`) match the full public HIP and server patch series byte for byte, apart from one warning text in `hip/0020` changed afterwards, compared against unpatched stock Vulkan (`b13489`) and unpatched stock HIP (`b13489`, ROCm 10.2.0).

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

**Minutes saved, 95% interval over the five seed sets** (mean of the two machines per seed set): **13.7 (12.1 to 15.3)** against stock Vulkan (`-57.2%`, `2.34x`) and **8.1 (6.6 to 9.7)** against stock HIP (`-44.2%`, `1.79x`) with four agents; **10.5 (9.5 to 11.5)** against stock Vulkan (`-41.4%`, `1.71x`) with one agent.

**Conditions:**
- Muse Glimmer 1.5 30B, Q4_K, with its draft model; llama.cpp b13489 as stock; opencode, thinking `high`, temperature 1.0.
- Four small coding tasks. This build's draft settings were chosen on the same four tasks; other work may gain less.
- This build drafts a tree with sampled drafts, the stock builds a plain chain. 6 is the value in daily use here; for stock HIP with four agents only 3 and 6 were compared.
- Tok/s with four agents are totals over the four, measured while all four write and none reads. Divide by 4 for one agent.
- Reading is the time from request to first token for prompts above 64 new tokens; with four agents it includes waiting for the others.

`python3 tables.py` rebuilds the tables below from [`runs.csv`](runs.csv).

## Settings and machines

- **A1 / A4 (Stock Vulkan, `b13489`):** `--cache-ram 8192`, 6 drafts, plain chain. `A1` uses `--parallel 1` (`ctx_per_slot = 524,288`, matching daily single-slot use); `A4` uses `--parallel 4` (`131,072` per slot).
- **B4 (Stock HIP, `b13489`, ROCm 10.2.0, unpatched):** `--cache-ram 8192`, 6 drafts, plain chain, `--parallel 4` (`131,072` per slot).
- **C1 / C4 (This build, ROCm 10.2.0):** `--cache-ram 8192`, all recommended HIP and server switches including `GGML_HIP_GLIMMER_Q4K_INPLACE=1` (attention output `O` stays doubled), `--spec-draft-branch --spec-draft-sampling probabilistic`, `--spec-draft-n-by-slots 15,7,7,7 --spec-draft-rows-max 32`, `--no-cache-idle-slots`, `--parallel 4` (`131,072` per slot) for both `C4` and `C1`.

Both machines ran identical GGUF files, identical `opencode v2.6.4` containers, identical cooling rules (start GPU temp `<= 48 C`; observed `32`–`41 C`), identical five seed sets (`+0, +100, +200, +300, +400`), and the same frozen randomized order per round (`R1: B4, A4, C1, C4, A1`; `R2: A1, A4, C4, B4, C1`; `R3: A1, C1, B4, A4, C4`; `R4: C1, A1, C4, B4, A4`; `R5: C1, C4, A1, B4, A4`). Remaining hardware and OS differences:

| Dimension | Strix Halo (8060S) | Gorgon Halo (8065S) |
| --- | --- | --- |
| CPU / iGPU | Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 16C/32T) | Ryzen AI Max+ PRO 495 / Radeon 8065S (`gfx1151`, 16C/32T) |
| System RAM / GPU split | 125.1 GiB (`125.0 GiB` GTT + `512 MiB` VRAM) | 184.6 GiB (`92.3 GiB` GTT + `4.0 GiB` VRAM) |
| OS / Kernel / Mesa | KDE neon 24.04 / Linux 7.0.0 / Mesa 25.3.6 | Fedora 45 / Linux 7.3.10 / Mesa 26.3.2 |
| Power profile / Podman | `performance` / Podman 4.9.3 | `throughput-performance` / Podman 6.2.1 |

## Setting summaries by machine and pooled (measured)

Mean ± SD across `n = 5` runs per machine and `n = 10` pooled ([`runs.csv`](runs.csv)). With four agents, tok/s are totals over the agents (`all k`: any moment with 1 to 4 writing and none reading; `peak k`: all 4 writing, which is 44% of a run in A4, 38% in B4, and 27% in C4). Equal-text minutes use one pooled token reference across both machines (`15,276` thinking / `36,980` code tok for 1 agent; `16,411` / `36,468` for 4 agents). For `A1` and `C1`, longest wait is longest inter-token gap.

| Scope | Setting | n | Minutes | Eq-text min (pooled ref) | Think tok/s (all / peak k) | Code tok/s (all / peak k) | Read >64 tok/s | Longest wait (s) | Spec tok/step | Peak GPU mem (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Strix Halo (8060S) | A1 | 5 | 25.85 ± 0.63 | 25.91 ± 0.33 | 30.0 / 30.0 | 62.4 / 62.4 | 372.5 ± 1.7 | 0.42 ± 0.00 | 4.94 ± 0.06 | 27.92 |
| Strix Halo (8060S) | A4 | 5 | 23.84 ± 1.28 | 24.08 ± 0.29 | 35.9 / 37.5 | 74.9 / 78.9 | 341.1 ± 5.9 | 18.28 ± 0.39 | 4.91 ± 0.07 | 27.74 |
| Strix Halo (8060S) | B4 | 5 | 18.42 ± 0.91 | 18.31 ± 0.99 | 50.4 / 56.4 | 104.3 / 117.8 | 388.6 ± 5.2 | 15.56 ± 0.62 | 4.91 ± 0.12 | 26.14 |
| Strix Halo (8060S) | C1 | 5 | 15.04 ± 0.68 | 14.83 ± 0.14 | 47.8 / 47.8 | 128.6 / 128.6 | 570.3 ± 2.4 | 0.27 ± 0.04 | 8.37 ± 0.19 | 26.91 |
| Strix Halo (8060S) | C4 | 5 | **10.21 ± 0.52** | **10.17 ± 0.27** | **107.0 / 126.8** | **219.0 / 251.8** | **509.5 ± 6.0** | **3.47 ± 0.46** | **5.77 ± 0.14** | 26.98 |
| Gorgon Halo (8065S) | A1 | 5 | 24.88 ± 0.87 | 25.64 ± 0.18 | 30.7 / 30.7 | 64.2 / 64.2 | 371.1 ± 1.9 | 0.41 ± 0.00 | 5.01 ± 0.10 | 28.02 |
| Gorgon Halo (8065S) | A4 | 5 | 24.04 ± 1.53 | 23.98 ± 0.82 | 36.1 / 37.6 | 75.4 / 79.2 | 343.5 ± 3.9 | 17.72 ± 0.23 | 4.94 ± 0.12 | 27.84 |
| Gorgon Halo (8065S) | B4 | 5 | 18.36 ± 1.96 | 18.74 ± 0.82 | 49.5 / 58.3 | 100.3 / 119.8 | 388.4 ± 4.7 | 16.93 ± 2.45 | 5.00 ± 0.17 | 26.24 |
| Gorgon Halo (8065S) | C1 | 5 | 14.70 ± 0.60 | 14.42 ± 0.20 | 49.6 / 49.6 | 134.8 / 134.8 | 573.4 ± 2.8 | 0.24 ± 0.05 | 8.25 ± 0.14 | 27.02 |
| Gorgon Halo (8065S) | C4 | 5 | **10.29 ± 0.51** | **10.19 ± 0.15** | **106.4 / 128.0** | **218.0 / 255.5** | **508.4 ± 8.6** | **3.60 ± 0.50** | **5.71 ± 0.18** | 27.03 |
| Pooled | A1 | 10 | 25.36 ± 0.88 | 25.77 ± 0.29 | 30.3 / 30.3 | 63.3 / 63.3 | 371.8 ± 1.9 | 0.42 ± 0.01 | 4.97 ± 0.09 | 27.97 |
| Pooled | A4 | 10 | 23.94 ± 1.33 | 24.03 ± 0.58 | 36.0 / 37.6 | 75.2 / 79.0 | 342.3 ± 4.9 | 18.00 ± 0.42 | 4.92 ± 0.10 | 27.79 |
| Pooled | B4 | 10 | 18.39 ± 1.44 | 18.52 ± 0.88 | 49.9 / 57.4 | 102.3 / 118.8 | 388.5 ± 4.7 | 16.24 ± 1.83 | 4.96 ± 0.15 | 26.19 |
| Pooled | C1 | 10 | 14.87 ± 0.63 | 14.62 ± 0.27 | 48.7 / 48.7 | 131.7 / 131.7 | 571.8 ± 2.9 | 0.26 ± 0.05 | 8.31 ± 0.17 | 26.96 |
| Pooled | C4 | 10 | **10.25 ± 0.49** | **10.18 ± 0.21** | **106.7 / 127.4** | **218.5 / 253.7** | **509.0 ± 7.0** | **3.53 ± 0.46** | **5.74 ± 0.15** | 27.00 |

## Paired intervals for minutes (measured)

Only minutes for all four tasks decide. **The ten pooled pairs are not independent:** both machines ran the same five seed sets, and their `C4 vs A4` differences correlate at `0.79`. Quote the **5-pair machine-mean** intervals (whose exact two-sided sign-flip p floor is `2/32 = 0.0625`).

| Scope | Comparison | Pairs | Base mean | Cand mean | Diff (min) | 95% CI (paired t) | Speedup (% chg) | p (sign flip) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **5-pair machine mean (primary)** | **C4 vs A4** | 5 | 23.94 | 10.25 | **-13.69** | [-15.31, -12.07] | **2.34x (-57.2%)** | 0.0625 |
| **5-pair machine mean (primary)** | **C4 vs B4** | 5 | 18.39 | 10.25 | **-8.14** | [-9.66, -6.61] | **1.79x (-44.2%)** | 0.0625 |
| **5-pair machine mean (primary)** | **B4 vs A4** | 5 | 23.94 | 18.39 | **-5.56** | [-7.33, -3.78] | **1.30x (-23.2%)** | 0.0625 |
| **5-pair machine mean (primary)** | **C1 vs A1** | 5 | 25.36 | 14.87 | **-10.49** | [-11.49, -9.49] | **1.71x (-41.4%)** | 0.0625 |
| Strix Halo (8060S) | C4 vs A4 | 5 | 23.84 | 10.21 | -13.63 | [-15.42, -11.85] | 2.34x (-57.2%) | 0.0625 |
| Strix Halo (8060S) | C4 vs B4 | 5 | 18.42 | 10.21 | -8.21 | [-9.67, -6.75] | 1.80x (-44.6%) | 0.0625 |
| Strix Halo (8060S) | B4 vs A4 | 5 | 23.84 | 18.42 | -5.43 | [-6.46, -4.39] | 1.29x (-22.8%) | 0.0625 |
| Strix Halo (8060S) | C1 vs A1 | 5 | 25.85 | 15.04 | -10.81 | [-11.96, -9.65] | 1.72x (-41.8%) | 0.0625 |
| Gorgon Halo (8065S) | C4 vs A4 | 5 | 24.04 | 10.29 | -13.75 | [-15.38, -12.11] | 2.34x (-57.2%) | 0.0625 |
| Gorgon Halo (8065S) | C4 vs B4 | 5 | 18.36 | 10.29 | -8.06 | [-10.48, -5.64] | 1.78x (-43.9%) | 0.0625 |
| Gorgon Halo (8065S) | B4 vs A4 | 5 | 24.04 | 18.36 | -5.68 | [-8.63, -2.74] | 1.31x (-23.6%) | 0.0625 |
| Gorgon Halo (8065S) | C1 vs A1 | 5 | 24.88 | 14.70 | -10.18 | [-11.65, -8.71] | 1.69x (-40.9%) | 0.0625 |
| Pooled (10 pairs, correlated) | C4 vs A4 | 10 | 23.94 | 10.25 | -13.69 | [-14.62, -12.76] | 2.34x (-57.2%) | 0.0020 |
| Pooled (10 pairs, correlated) | C4 vs B4 | 10 | 18.39 | 10.25 | -8.14 | [-9.22, -7.05] | 1.79x (-44.2%) | 0.0020 |
| Pooled (10 pairs, correlated) | B4 vs A4 | 10 | 23.94 | 18.39 | -5.56 | [-6.76, -4.35] | 1.30x (-23.2%) | 0.0020 |
| Pooled (10 pairs, correlated) | C1 vs A1 | 10 | 25.36 | 14.87 | -10.49 | [-11.25, -9.74] | 1.71x (-41.4%) | 0.0020 |
| Pooled without `+0` (8 pairs) | C4 vs A4 | 8 | 23.47 | 10.19 | -13.28 | [-14.20, -12.36] | 2.30x (-56.6%) | 0.0078 |
| Pooled without `+0` (8 pairs) | C4 vs B4 | 8 | 17.96 | 10.19 | -7.76 | [-8.95, -6.58] | 1.76x (-43.2%) | 0.0078 |
| Pooled without `+0` (8 pairs) | B4 vs A4 | 8 | 23.47 | 17.96 | -5.51 | [-7.07, -3.96] | 1.31x (-23.5%) | 0.0078 |
| Pooled without `+0` (8 pairs) | C1 vs A1 | 8 | 25.29 | 14.86 | -10.43 | [-11.27, -9.60] | 1.70x (-41.2%) | 0.0078 |

- **Equal-text check (estimate):** correcting each run to the pooled mean token count gives nearly the same gains (`C4 vs A4` `-13.85 min`, `2.36x`; `C4 vs B4` `-8.34 min`, `1.82x`; `B4 vs A4` `-5.51 min`, `1.30x`; `C1 vs A1` `-11.15 min`, `1.76x`), so shorter answers do not explain the speedup.
- **Thinking-token variation:** thinking length varies widely from run to run (`C4 vs A4` `+3.7%` `[-12%, +20%]`, `C4 vs B4` `+5.2%` `[-13%, +23%]`, `C1 vs A1` `+10.1%` `[-2%, +23%]`). Thinking counts are not shown to be equal; more thinking under `C1` makes its gain in measured minutes smaller (`-10.5 min`), not larger (`-11.1 min` at equal text). Code tokens differ by at most `0.2%` and prompt tokens by at most `1.1%`.
- **Without seed set `+0`:** drops the seed set seen when tuning drafts; the gains stay nearly unchanged (`-13.28 min` `C4 vs A4`, `-7.76 min` `C4 vs B4`, `-10.43 min` `C1 vs A1`). This removes the tuning seeds, not the four tasks.

## Gorgon Halo against Strix Halo (not planned in advance)

**Not planned in advance; one machine of each kind.** Differences can come from the chip or from anything else that differs (memory clock, kernel, Mesa, cooling, power profile) and say little about other machines. Gorgon Halo (8065S) minus Strix Halo (8060S), paired by the five seed sets (`df = 4`, 95% t interval; 25 uncorrected intervals, so one or two may miss zero by chance). Bold intervals exclude zero.

| Setting | Code tok/s (peak k) | Thinking tok/s (peak k) | Read >64 tok/s | Minutes | Minutes at equal text |
| --- | ---: | ---: | ---: | ---: | ---: |
| **A1** | **64.2 / 62.4: +1.8 [+1.1, +2.4] (+2.8%)** | 30.7 / 30.0: +0.7 [-0.2, +1.6] (+2.3%) | 371.1 / 372.5: -1.4 [-5.5, +2.6] (-0.4%) | 24.88 / 25.85: -0.97 [-2.50, +0.56] (-3.8%) | 25.64 / 25.91: -0.27 [-0.70, +0.16] (-1.0%) |
| **C1** | **134.8 / 128.6: +6.3 [+5.0, +7.5] (+4.9%)** | 49.6 / 47.8: +1.8 [-1.1, +4.6] (+3.7%) | **573.4 / 570.3: +3.0 [+1.3, +4.8] (+0.5%)** | 14.70 / 15.04: -0.34 [-0.90, +0.22] (-2.3%) | **14.42 / 14.83: -0.42 [-0.71, -0.12] (-2.8%)** |
| **A4** | 79.2 / 78.9: +0.3 [-0.6, +1.2] (+0.4%) | 37.6 / 37.5: +0.2 [-1.5, +1.9] (+0.4%) | 343.5 / 341.1: +2.5 [-2.9, +7.8] (+0.7%) | 24.04 / 23.84: +0.20 [-1.17, +1.56] (+0.8%) | 23.98 / 24.08: -0.11 [-1.03, +0.82] (-0.4%) |
| **B4** | **119.8 / 117.8: +2.0 [+0.4, +3.6] (+1.7%)** | 58.3 / 56.4: +1.9 [-1.3, +5.1] (+3.4%) | 388.4 / 388.6: -0.2 [-3.9, +3.4] (-0.1%) | 18.36 / 18.42: -0.06 [-2.02, +1.90] (-0.3%) | 18.74 / 18.31: +0.43 [-0.78, +1.64] (+2.4%) |
| **C4** | 255.5 / 251.8: +3.7 [-3.3, +10.6] (+1.5%) | 128.0 / 126.8: +1.2 [-4.2, +6.6] (+0.9%) | 508.4 / 509.5: -1.1 [-6.9, +4.7] (-0.2%) | 10.29 / 10.21: +0.08 [-0.95, +1.12] (+0.8%) | 10.19 / 10.17: +0.02 [-0.33, +0.38] (+0.2%) |

With one agent, the Gorgon Halo machine writes code 2.8% (stock Vulkan) and 4.9% (this build) faster, needing 2.8% less time at equal text under `C1`. With four agents no difference in minutes was found, though up to about 10% either way in measured minutes is not excluded. Under load, memory clock was 1,066 vs 1,000 MHz, GPU clock 1.4% to 3.3% higher on the 8065S at similar power (105 to 123 W), and highest edge temperature 80–86 C vs 69–71 C.

## Validity, quality, and memory audit

- **Tasks and quality:** 200 of 200 tasks and 2,000 of 2,000 hidden tests passed across all 50 runs (`40/40` per setting). Because every setting passed every task, these four tasks cannot show a small quality difference. Failed tool edits were `17/4,829` (`0.35%`) overall (`A1` `6/968`, `A4` `2/965`, `B4` `4/962`, `C1` `4/973`, `C4` `1/961`), and even the lowest against the highest setting (`C4`, `A1`) is within chance (`p = 0.12`).
- **Stability:** 0 GPU/KFD/DRM kernel log errors, 0 proxy anomalies, 50/50 pre/post echo checks passed, 200/200 post-run greedy determinism probes matched, and `0.000 GiB` idle-to-idle GTT growth on every run. Across all 20 runs of this build (`C1` and `C4`), `inplace_total=282`, `packed_bytes_peak=787.3 MiB`, `refused_oom=0`, and `Hard Stop=0`.
- **Peak GPU memory (GTT + VRAM):** this build uses `0.8 GiB` more than stock HIP (`1.1 GiB` in one `C4` run on the 8060S that had an unexplained `+296 MiB` mid-run GTT step to `318 MiB` growth, freed at exit; none of the other 19 runs had it) and `0.8` to `1.0 GiB` less than stock Vulkan (`0.5 GiB` in that run). All 20 stock Vulkan runs grew in-process GTT by `778`–`857 MiB` after warmup (exceeding the `512 MiB` HIP growth check) and returned to `0.000 GiB` growth after server exit; all 20 were valid and counted normally.

## Not covered

- **One agent on stock HIP:** not run in this 50-run comparison. In the earlier [fixed-output replay](../2026-12-26-stock-hip-replay/README.md), one agent on stock HIP took 18% less time with 15 drafts than with 6, so `C1 vs A1` compares with the 6-draft daily Vulkan setting, not with the best stock setting.
- **Other workloads and temperatures:** draft settings (`15,7,7,7`, drawn tree) were chosen on these same four coding tasks at `T = 1.0`; other tasks or temperatures may gain less.
- **Other machines:** one machine of each chip kind says little about other systems.
