# Cheaper turns and safe SWA checkpoint restore, 2026-12-26

**Measured on one machine (Gorgon Halo, Radeon 8065S, 192 GB).** [Patches 0016 to 0018](../../patches/server/README.md#cheaper-turns-and-safe-restore-0016-to-0018). All switches are **off by default** (`LLAMA_SERVER_CKPT_SPACING=1024`, `LLAMA_SERVER_FULL_PIECES=1`, `LLAMA_SERVER_LAZY_SAMPLER_COPY=1`, `LLAMA_STATE_JOIN_READS=1`), except the SWA window-completeness restore rule in `0018`, which is **always on**.

- **Short replay (measured, `--cache-ram 0`, `15,7,7,7` drafts, 32 rows):** checkpoint spacing 1,024 saves **about 3% with four agents** (`181.24 s` reference to `175.10 s` spacing alone, and `173.94`, `176.22`, `175.83 s` with all four switches; runs of one setting differed by up to 1.3%) and **about 1.3% to 1.5% with one agent** (`190.20 s` to `187.35` and `187.78 s`). With one run per setting, the one-agent gain is no larger than that spread; it is the 2.4 s that small reads got shorter. The other three switches are harmless and each saves at most about 1%, inside run-to-run spread.
- **A cut-back reads more again:** with spacing 1,024, a cut into the middle of a long read goes back to the checkpoint before it. Tests beyond 508 tokens read 1,125 to 1,952 tokens again (projected 2 to 3.5 s), and one cut-back request in the one-agent short replay read 785 instead of 699 tokens (+86).
- **Restore score equivalence:** scores after a checkpoint restore equal an untouched slot's to the last bit **only in the same cell layout and with the same leftovers**, most likely because stock HIP lets the values in masked cells change the rounding ([shown for one attention call](../2026-12-25-draft-kv-unified/README.md#replay-of-the-attention-call), not traced here). On a sensitive prompt that can change the best token.
- **Images and idle sleep:** tested once each on a combined HIP+server build (not repeated).
- **CPU build of the whole public series (measured):** llama.cpp b13489 + all of `patches/server/`, `0001` to `0018` (git tree `87a75422da05944cb78d5b43a4a53e35b6f4b498` without `0007`; `GGML_HIP=OFF`, 0 compiler warnings) passed all five unit test programs of the patches, 0 failures ([details](#other-correctness-checks-single-tests-and-cpu-unit-tests)).

`python3 tables.py` computes the tables from the CSV files in this folder.

## Short replay results (measured)

Gorgon Halo, Radeon 8065S, 192 GB; Muse-Glimmer-1.5-30B-INT4-Q4_K + DFlash2, `--parallel 4`, `--no-kv-unified`, `--spec-draft-kv-unified`, `--cache-ram 0`, combined HIP+server build with `0016` to `0018` (`replays.csv`).

### `15,7,7,7` drafts, 32 rows max (one run per setting unless noted)

| Setting | 4 agents, s (vs ref) | Reading small, s | Checkpoints | Draft ckpt med / max, ms | 1 agent, s (vs ref) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference (before `0016` to `0018`) | 181.24 | 11.43 | | | 190.20 |
| `LLAMA_SERVER_CKPT_SPACING=1024` alone | 175.10 (-3.4%) | 4.37 | 11 | 28.6 / 54.3 | |
| `LLAMA_SERVER_FULL_PIECES=1` alone | 180.42 (-0.5%) | 10.74 | 61 | 29.6 / 59.7 | |
| `LLAMA_STATE_JOIN_READS=1` alone | 182.08 (+0.5%) | 11.02 | 65 | 17.4 / 23.5 | |
| All four, `0016` + `0017` (two 4-agent runs) | 173.94 (-4.0%), 176.22 (-2.8%) | 4.62, 4.62 | 11, 11 | 17.1 / 19.8, 18.1 / 22.8 | 187.35 (-1.5%) * |
| All four, with first version of `0018` | 175.83 (-3.0%) | 4.62 | 11 | 18.2 / 22.1 | 187.78 (-1.3%) * |

- **Run-to-run spread:** the two identical four-agent runs (`173.94` and `176.22 s`) differ by **1.3%**, so differences around 1 s are noise.
- **\* One-agent INVALID flag:** the replay tool marked both one-agent runs invalid because one cut-back request (cutting back 676 tokens) read `785` tokens instead of the recorded `699` (`+86`, above the tool's 64-token tolerance). Checkpoint spacing always causes this; the extra ~0.09 s is included in the total and `7,948` tokens are written in each run. The replay forces the recorded answers, so equal text proves nothing.
- **Measured vs published `0018`:** the timed runs with `0018` used its first version. Ordinary turns take the same path in the published version; it was not timed again.
- **Projected four-task total (projected, full replay not run):** 24 to 35 s saved out of 869 s with four agents, and about 17 s out of 1,170 s with one agent (calculated from 145 ms saved per short turn measured x 120 turns).

### `15,7,3,3` drafts, 16 rows max, 4 agents (one run each; reference mean `193.91 s` over 3 runs)

| Setting | Total, s | vs ref mean | Reading small, s | Checkpoints | Steps 1–8 prompt rows | Draft ckpt med / max, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All switches off (`0016` + `0017` compiled in) | 194.62 | +0.4% | 9.27 | 65 | 30 | 37.3 / 68.0 |
| `LLAMA_SERVER_CKPT_SPACING=1024` alone | 189.63 | -2.2% | 4.10 | 11 | 3 | 28.9 / 69.1 |
| `LLAMA_SERVER_FULL_PIECES=1` alone | 193.60 | -0.2% | 8.91 | 63 | 26 | 37.8 / 70.4 |
| `LLAMA_SERVER_LAZY_SAMPLER_COPY=1` alone | 194.16 | +0.1% | 9.25 | 65 | 30 | 37.4 / 70.3 |
| `LLAMA_STATE_JOIN_READS=1` alone | 192.51 | -0.7% | 8.62 | 65 | 30 | 17.2 / 22.3 |
| All four (`0016` + `0017`) | 188.75 | -2.7% | 4.65 | 11 | 2 | 15.7 / 20.7 |

Why checkpoints cost more with four agents: the target's copy takes about 26 to 31 ms in both cases, while the shared draft cache copy rises from 12–13 ms alone (with joined reads) to 29–38 ms (max 70 ms) with four slots because cells are interleaved into many short device reads. `LLAMA_STATE_JOIN_READS=1` (`0017`) cuts the draft copy to 16–18 ms (max 24 ms); with spacing on, checkpoints drop from 61–65 to 11 (and 1–8 prompt-row steps from 30 to 2), leaving only about 0.1 s per short run for joined reads.

## Safe restore and six-run cell-layout test (measured)

[`restore-layout.csv`](restore-layout.csv). A 5,535-token prompt after a long history (4,000 to 7,920 tokens) restores the wrapped checkpoint at 3,584 and reads the last 1,952 tokens in identical pieces, each run in an unused slot (`n_probs = 202,048`, cell map read from debug logs before the first prompt piece):

| Run | Window data from | Cells | Leftovers | Best token (logprob) | Compared to | Score diffs / 202,048 | Max diff (top 20) | KV block diffs (global / window) |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| A (`restored`) | checkpoint restore | wrapped `0–1022, 1024–2047` | long history | **328** (-1.009) | B | **0** | 0.0 | **0 / 0** (143,910 / 159,744) |
| B (`same_place`) | untouched slot, via slot file | as A | as A | **328** (-1.009) | B repeat (server 2) | **0** | 0.0 | **0 / 0** |
| C (`untouched`) | cold read, no restore | wrapped `0–1022, 1024–2559` | none | 38 (-1.064) | D | **0** | 0.0 | **0 / 0** |
| D (`back_in_place`) | checkpoint restore, via slot file | as C | as C | 38 (-1.064) | C | **0** | 0.0 | **0 / 0** |
| E (`other_order`) | as B | ascending `0–2046` | as A | 38 (-1.168) | B | 202,048 | 2.40 | 50,752 / 148,352 |
| F (`other_leftovers`) | as B | as A | none | 38 (-1.509) | B | 202,048 | 2.59 | 34,586 / 103,430 |

- **A equals B, C equals D, and B equals its repeat in a second server to the last bit** across all 202,048 log-probabilities and all 303,654 global + window K/V blocks. The restored checkpoint data are exact. The saved state files show the same: the window restored from the checkpoint and the one read cold hold identical bytes at every position.
- **Cell order alone (E) and leftovers in masked cells alone (F) each flip the winning token** (`328` to `38`, up to 2.59 log-probability difference among the top 20 tokens). The likely cause is the effect of masked cells that a [replay of one attention call](../2026-12-25-draft-kv-unified/README.md#replay-of-the-attention-call) showed with stock HIP; this test did not trace it. A restore changes which cells lie side by side and what is left in masked ones. With all switches off, restored and untouched slots differ too (up to 0.24 on one prompt, best token the same).
- **Limits of this test:** one sensitive prompt at checkpoint 3,584. **A second prompt (5,500 tokens, same checkpoint) also changed its best token after a restore** (`38` to `42`, up to 2.9 apart among the top 20) and was not taken apart; a slot without a restore, but with the long history's leftovers, gave `42` too. The other cut-back tests differed by 0.07 to 0.44 and kept the best token. Further: B and D are loaded via the slot-file reader (which shares the restore path), while C uses no restore; only log-probabilities, not raw logits, were compared.

## Other correctness checks, single tests, and CPU unit tests

[`checks.csv`](checks.csv).

- **Three non-wrapped prompts at checkpoint 2,048 (restored vs untouched, same layout and leftovers):** 0 of 202,048 log-probability differences and 0 K/V block differences in all three cases (5,535 tokens, 5,500 tokens, and 2,400 + 40 new tokens).
- **Incomplete SWA checkpoint guard (`0018`, always on):** after dropping a read at 5,120 tokens, saving/restoring the slot, and extending by 3,072 tokens, the checkpoint `[3072..5118]` is created and **rejected** when requesting the first 5,120 tokens again — all 5,120 tokens are read cold, matching a fresh slot (`max diff 0.0`), both with spacing on and with all switches off.
- **Cut-backs and short draft window with busy neighbours:** cuts of 300, 508 and 900 tokens read 249, 41 and 1,525 tokens and kept the same best token (`max diff` 0.135, 0.0708, 0.4377); ordinary follow-up turn read 30 new tokens. With the shared draft cache short and no near checkpoint, the slot logged once, read 40 tokens, and wrote 2,400 (neighbours idle: 221/1,170 accepted in first 300 tokens vs 200/1,465 with whole history) and 900 tokens (neighbours writing: 214/718 accepted) without error.
- **Joined reads byte check (`LLAMA_STATE_JOIN_READS=2`):** 0 byte differences against single `ggml_backend_tensor_get` reads.
- **Lazy sampler copy (`LLAMA_SERVER_LAZY_SAMPLER_COPY=1`):** identical 300 tokens at `T=0` and `T=1.0`.
- **Cancels (single test, 4 slots, combined HIP+server build):** 62 cancels (32 mid-prefill, 30 mid-draft), 0 errors, 0 bad log lines, all 4 slots idle afterwards; reuse matched 4/4 parallel layout and 1/1 cached prefix; in single-slot reuse, 1 of 4 slots wrote another token 45 (`VARCHAR(100)` vs `VARCHAR(50)`), so the test's own verdict was FAIL. A control without cancels gave the same change over the 200 characters saved, so cancels are not the cause; most likely it is what erased cells still hold.
- **Images (single test, `--mmproj`, combined HIP+server build, all switches on):** small image (203 tokens, `"Red and white"`), large image (1,191 tokens, `"Green and yellow"`), follow-up (`prompt_n=29, cache_n=1,192`), within-window cut-back (`prompt_n=15, cache_n=1,202`), SWA-wrapped cut-back after a 2,899-token text turn (`prompt_n=15, cache_n=1,197`), and small + large images beside 3 active writers (450 tokens each) — all clean, 0 errors. Tested once (after an earlier run hit the output token limit before producing visible text).
- **Idle sleep (single test, `--sleep-idle-seconds 5`, `LLAMA_SERVER_FULL_PIECES=1`, combined HIP+server build):** 5 consecutive sleep/wake cycles; `prompt batch = 512 of 576` preserved on every wake (`n_batch` did not grow again), GTT flat at 38.12 GiB awake / 0.40 GiB asleep across cycles 2–5, wake 4.5–4.6 s, exit GTT delta +0.00 MiB, 0 errors. Tested once.
- **CPU build and unit tests of the whole public series:** built on Gorgon Halo, Radeon 8065S (6 jobs) from llama.cpp b13489 + all of `patches/server/`, `0001` to `0018` (git tree `87a75422da05944cb78d5b43a4a53e35b6f4b498` without `0007`; `GGML_HIP=OFF`, 0 compiler warnings). `0013` needs the `sed` line from the [patch README](../../patches/server/README.md#sampled-drafts-0012-to-0015) after `0001`; the `tests/CMakeLists.txt` part of `0007` was added by hand, because it expects the HIP patches:
  - `test-server-component`: **84 tests, 538 assertions, 0 failures** (21 assertions from `0018`).
  - `test-spec-draft-rejection`: **252 cases, highest score 3.38, 0 tokens after the end, 0 failures** (wrong probabilities on purpose: 16.6 to 25.7).
  - `test-server-spec-draft` and `test-sampler-fast-topk`: all passed. `test-chat-tokenize-cache`: 40 checks, 0 failures.
  - The test of `0004` needs the model and was only built.
  - Without `0007` and `0012` to `0015` (tree `27b7bb50a5109cc51893f1ebe4d5de35499f5ecc`), the first (538 assertions), the second (126 cases, highest score 2.51) and the fast top-k test passed as well.

## Not covered

- Full four-task replay (only short replays were measured; full-task savings are projected).
- A second machine (for example Radeon 8060S), or repeats of the image, cancel, and idle-sleep tests (each tested once).
- Live GPU runs of the exact public server series alone without the HIP kernel patches.
- Raw logits (only log-probabilities and K/V blocks were compared in the wrapped-checkpoint test).
- Default `--cache-ram` prompt caching during the short replays above (all replays used `--cache-ram 0`; in separate testing, default idle-slot caching added RAM and main-loop save stalls, avoided with `--no-cache-idle-slots`).
