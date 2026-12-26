# Server patches (experiments)

**0001 to 0004 are three experiments for `--parallel` above 1, off by default, with few runs each. What the later patches do, and which of them act without a switch, is in the table.** With 0001 to 0003 replies can differ from stock's. With the first, isolation between requests has not been established. Use them only for trusted concurrent work.

| Patch | Purpose | Switch |
| --- | --- | --- |
| `0001-server-spec-draft-kv-unified.patch` | [One drafter pass for all slots](#one-drafter-pass-for-all-slots-0001): gives only the drafter one KV cache for all slots | `--spec-draft-kv-unified` or `LLAMA_ARG_SPEC_DRAFT_KV_UNIFIED` |
| `0002-server-spec-draft-n-by-slots.patch` | [Draft length by busy slots](#draft-length-by-busy-slots-0002) | `--spec-draft-n-by-slots 15,7,3,3` with `--spec-draft-rows-max 16` |
| `0003-kv-cache-stream-gaps.patch` | [No split at slot gaps](#no-split-at-slot-gaps-0003) | `LLAMA_KV_STREAM_GAPS=1` |
| `0004-tests-kv-stream-gaps.patch` | A test for 0003 | test only |
| `0005-unicode-cache-compiled-regex.patch` | [Compiled regex cache](#host-tokenization-0005-to-0007): caches compiled `std::regex` objects in `src/unicode.cpp` | **on by default** (`LLAMA_UNICODE_REGEX_CACHE=0` turns it off) |
| `0006-server-chat-token-cache.patch` | [Chat part token cache](#host-tokenization-0005-to-0007): per-model LRU cache for tokenized chat prompt parts | `LLAMA_SERVER_TOK_CACHE=1` |
| `0007-tests-chat-token-cache.patch` | Unit, `--mmproj` and reload tests for 0006 | test only |
| `0008-tests-spec-draft-rejection.patch` | [Sampling](#sampling-0008-to-0011): CPU distribution and EOG test for rejection-verified drafts | test only (needed by 0009) |
| `0009-sampling-stop-after-accepted-eog.patch` | [Sampling](#sampling-0008-to-0011): stops after an accepted EOG on the rejection path, and falls back to greedy drafts for non-plain samplers | **always on** |
| `0010-sampling-fast-topk.patch` | [Sampling](#sampling-0008-to-0011): fast top-k candidate selection (`k <= 128`) and `common_sampler_clone` `cur_p` fix | `LLAMA_SAMPLER_FAST_TOPK=1` (clone fix always on) |
| `0011-tests-sampler-fast-topk.patch` | Unit tests for 0010 (59 cases) | test only |
| `0012-speculative-keep-draft-rng-on-resume.patch` | [Sampled drafts](#sampled-drafts-0012-to-0015): keeps the draft random stream across a unified-KV preemption resume instead of reseeding | **always on** |
| `0013-speculative-draft-temp-table.patch` | [Sampled drafts](#sampled-drafts-0012-to-0015): temperature table for sampled DFlash2 drafts, unused-table warnings, and help/docs | `--spec-draft-temp-table` (off by default) |
| `0014-tests-spec-draft-rejection-long-drafts.patch` | [Sampled drafts](#sampled-drafts-0012-to-0015): extends `test-spec-draft-rejection` to 8 drafts covering rows from position 4 and 7 on | test only |
| `0015-tests-server-spec-draft.patch` | [Sampled drafts](#sampled-drafts-0012-to-0015): CPU server tests for resume RNG continuity, unified-KV preemption, and unused-table warnings | test only |

For llama.cpp b13489 (`b4db4ebf88c515e9d525c4065748741e0912e829`). 0001 to 0004 apply in this order; 0002 and 0003 were made on top of 0001. The sections of the later patches say what those need. We ran 0002 and 0003 with HIP only. `SHA256SUMS` lists the files.

# One drafter pass for all slots (0001)

**Experimental, off by default, tested with two passes per setting on one machine.** On our HIP system, another slot's prompt changed a slot's draft, although the shapes and the cell positions were the same. A dump of the stock flash attention also shows results that differ at identical visible inputs. One of three fixed prompts got different first drafts beside four neighbours, with the stock kernels and with ours. They first differed at the sixth draft.

The changes follow the signs of masked values that share a pair of cells with a visible one. In a [replay of one saved call](../../results/2026-12-25-draft-kv-unified/README.md#replay-of-the-attention-call) with flash attention the sign alone was enough. The instruction behind it is not identified. The target still checks every draft, but replies can differ.

We set an explicit slot count and used separate target streams. In this configuration stock DFlash runs once per drafting slot. The off-by-default switch `--spec-draft-kv-unified` (also `LLAMA_ARG_SPEC_DRAFT_KV_UNIFIED`) joins the drafter and leaves the target setting unchanged. Automatic slot selection already enables unified KV in b13489. **To keep separate streams, set `--parallel N` explicitly with `--no-kv-unified` and leave the draft switch and its environment variable unset. Isolation between requests has not been established.**

Use this experiment only for trusted concurrent work. Seven drafts is the best-supported starting point in two passes per setting on one machine. We claim no gain at fifteen drafts with long contexts. Speed builds of the patch included two disabled test patches. Sustained throughput remains untested, and runs with real agents do not compare this patch with separate passes. At 4 slots with short code prompts, 7 drafts gave 13.0% more tok/s. At 15 drafts with long contexts two passes gave -8.7% and +8.4%.

All figures are in the [results](../../results/2026-12-25-draft-kv-unified/README.md).

It changes `common/` and `tools/server/` only, so it does not depend on the backend. It applies alone, after [`patches/hip/`](../hip/README.md) 0001 to 0003, and after [`patches/vulkan/`](../vulkan/README.md). We built the first two, not the last.

## What it does

With `--parallel N` and without a unified KV cache, every slot has its own KV stream, for the target and for the drafter. A DFlash drafter reads its whole block at once, and such a batch is cut by stream. So N drafting slots cost N drafter passes per step, one after the other.

With the switch the drafter has one KV cache that all slots share, and drafts for all of them in one pass. The target's setting stays as it is.

- The attention mask lets a query see only cells of its own sequence. With the HIP effect above, that is not the same as bit-identical results.
- The features of all checked blocks go into the drafter's cache together, after the prompts. One by one, a later slot could take cells that an earlier slot still needs after its rejected drafts are removed.

## How to use it

```bash
packaging/hip/build.sh --out out/hip --jobs 20 \
  --patch patches/hip/0001-hip-few-row-q4k-load-ahead.patch \
  --patch patches/hip/0002-hip-uniform-q4k-weight-buffers.patch \
  --patch patches/hip/0003-hip-uniform-q4k-kernel.patch \
  --patch patches/server/0001-server-spec-draft-kv-unified.patch
GGML_HIP_GLIMMER_Q4K=1 GGML_HIP_FEW_WIDE=1 out/hip/llama-server \
  -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-kv-unified \
  --parallel 4 --ctx-size 65536 --jinja --host 127.0.0.1 --port 18080
```

`--ctx-size` is shared by the slots: 16,384 tokens each here. **Exactly this build is untested.** Ours also had two test-only patches, compiled in and switched off: a log of every batch, and a log of drafts with checksums and a failure on purpose. Read about the [hang](../../packaging/hip/README.md) before running HIP on this chip.

## Restrictions

- **One slot:** no effect. The server says so and builds the drafter's cache as before.
- **Refused at start, with a message:** any drafter type beside or other than one DFlash or DFlash2 model; `--context-shift`; `--cache-reuse`; and more rows than fit, which is slots times (drafts + 1) against the smaller of `-b` and the drafter's physical batch.
- **`n_cache_reuse` in a request** is ignored with a warning: copied prompts share drafter cells, and shifting them would move them for both slots.
- **Failures:** If feature injection fails, all running requests end with an error. A failed DFlash2 noise decode instead logs a warning and returns without proposals for that step.
- **Saved slots:** a slot file from the other kind of drafter cache loses its draft part, with a warning. The slot works, with worse drafts at first.
- **Reused prompts:** when a prompt is cut back and reused, the shared cache may already have dropped a part of the drafter's history that separate streams would still hold. That can cost accepted drafts. In our one short check the number of steps was about the same.

# Draft length by busy slots (0002)

**Off by default, tested for behaviour in one evening, one run per setting.** [Results](../../results/2026-12-25-server-slots/README.md).

A step with 16 rows is cheap on our [HIP kernels](../hip/README.md), more rows cost more. One fixed draft length therefore fits one number of busy slots only: 15 drafts for one, 7 for two, 3 for three or four. When slots finish, the others go on with drafts that are too short.

- **`--spec-draft-n-by-slots 15,7,3,3`** sets the length for 1, 2, 3 and 4 slots. It is decided for every step and is the same for all slots. The last value also holds for more slots. No value may be above `--spec-draft-n-max`.
- **`--spec-draft-rows-max 16`** (the default) shortens the drafts so that the slots of a step have at most that many rows together. If not even one draft per slot fits, the step has none.
- **A slot that reads a prompt counts too,** because it takes as many rows of the shared piece as each writer.
- The drafter's pass itself gets shorter, not only its result. Whether a shorter pass proposes as well was not measured.
- Near the end of a slot's context the drafts of all slots get shorter.
- **Refused at start, with a message:** a target with one KV cache for all slots (`--kv-unified`), so set `--no-kv-unified`; any drafter but DFlash and DFlash2; `--spec-draft-n-min` above 1; a row limit above the drafter's physical batch; a target that needs checkpoints for drafts.
- With 5 to 8 slots the table gives 15, 12, 14 and 16 rows. We did not run that, and our kernels have no whole-model check at 14 and 15.

# No split at slot gaps (0003)

**Off by default, for Muse Glimmer only, tested for behaviour in one evening.** A step with slots 0, 1 and 3 took 91 ms instead of 157. That is one run, with 27 and 36 steps. [Results](../../results/2026-12-25-server-slots/README.md).

With separate streams llama.cpp reads the KV cache through one view over neighbouring slots. If slot 2 is idle, slots 0, 1 and 3 need two passes of the target, one after the other. With `LLAMA_KV_STREAM_GAPS=1` they share one:

- The slots of a pass are sorted and may have one gap. Every layer runs one attention for each group of neighbouring slots and joins the results. Everything else sees one batch.
- One gap covers every choice of up to four slots. With more slots, the rest waits for the next pass.
- It has an effect only with three slots or more and separate target streams. Other models are not touched: they read the cache in more places.
- **It changes `src/`, the library, not only the server.** The split is made there.

**In the test, a slot beside a gap gave the results of stock's separate passes, and another text in a neighbour changed no bit.** That is about the target, in steps of the same shape. It does not make the joined drafter of 0001 independent. **Replies can still differ from stock's,** because a step has other row counts, and those use other kernels.

# How to use all three

```bash
packaging/hip/build.sh --out out/hip --jobs 20 \
  --patch patches/hip/0001-hip-few-row-q4k-load-ahead.patch \
  --patch patches/hip/0002-hip-uniform-q4k-weight-buffers.patch \
  --patch patches/hip/0003-hip-uniform-q4k-kernel.patch \
  --patch patches/server/0001-server-spec-draft-kv-unified.patch \
  --patch patches/server/0002-server-spec-draft-n-by-slots.patch \
  --patch patches/server/0003-kv-cache-stream-gaps.patch
GGML_HIP_GLIMMER_Q4K=1 GGML_HIP_FEW_WIDE=1 LLAMA_KV_STREAM_GAPS=1 out/hip/llama-server \
  -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --spec-type draft-dflash --spec-draft-n-max 15 \
  --spec-draft-n-by-slots 15,7,3,3 --spec-draft-rows-max 16 --spec-draft-kv-unified \
  --parallel 4 --no-kv-unified --ctx-size 65536 --jinja --host 127.0.0.1 --port 18080
```

**Exactly this build is untested.** Ours also held test-only patches.

# Host tokenization (0005 to 0007)

**CPU-only measurements, single run on one machine.** Across 145 recorded agent chat requests with `--mmproj`, pre-step tokenization drops from 22.52 s to 6.33 s with `0005` alone and to 0.14 s with `0005` + `0006` (total host time 24.41 s to 7.72 s and 1.46 s). [Results](../../results/2026-12-26-host-latency/README.md).

- **`0005-unicode-cache-compiled-regex.patch` (on by default):** caches up to 64 compiled `std::basic_regex` patterns per character type in `src/unicode.cpp` so pre-tokenization does not recompile the same regular expression on every chat part. Set `LLAMA_UNICODE_REGEX_CACHE=0` (or `off`) to run stock's uncached compilation. **Changes `src/`, the library.**
- **`0006-server-chat-token-cache.patch` (off by default):** enables a per-model LRU cache of tokenized chat parts (`LLAMA_SERVER_TOK_CACHE=1`, `on` or `true`; `verify` compares every result against the uncached path and throws `std::runtime_error` on any difference; `LLAMA_SERVER_TOK_CACHE_BYTES` overrides the default 32 MiB budget). Owned by `server_context_impl` (`std::unique_ptr`), destroyed on sleep, shutdown and model reload, and recreated after `vocab` and `mctx` load. Requests with non-empty media `files` or prompts containing the session media marker bypass the cache and take stock `mtmd_tokenize_from_parts`.
- **`0007-tests-chat-token-cache.patch` (test only):** adds `test-chat-tokenize-cache` covering disabled/enabled/verify switches, edits, tool changes, special tokens, template kwargs, byte caps, 4-thread concurrency, `--mmproj`, identical-tokens changed-merges reload at a reused vocab address, and negative verify failure. Matches model file name only when checking whether the GGUF is Glimmer.
- **Applies:** `0005` and `0006` apply cleanly alone on b13489 or after `0001` to `0004`. `0007` needs [`patches/hip/`](../hip/README.md) `0001` to `0008` for its `tests/CMakeLists.txt` context.
- **Published and tested:** the code is that of our tested build, which also held other patches. The exact published set has not been built.

# Sampling (0008 to 0011)

**Measured on one machine (Gorgon Halo, Radeon 8065S).** `0008` and `0009` fix EOG handling and add safety guards for rejection-verified drafts; `0010` and `0011` add opt-in fast top-k candidate selection. [Results](../../results/2026-12-26-sampling/README.md).

- **`0008-tests-spec-draft-rejection.patch` (test only; required by `0009`):** CPU chi-square test (`test-spec-draft-rejection`, no GPU or model file) verifying that rejection-sampled draft sequences match token-by-token sampling across filters, grammar, disjoint support and end tokens.
- **`0009-sampling-stop-after-accepted-eog.patch` (always on):** stops `common_sampler_sample_and_accept_n_rejection` after an accepted EOG token (matching `common_sampler_sample_and_accept_n`; before this fix, 47 of 126 random cases emitted tokens after EOG). Also restricts sampled drafts to plain exact-verification chains (temperature, top-k, top-p, min-p, grammar, logit biases, ignored EOG); Mirostat, adaptive-p, XTC, penalties, DRY, typical-p, top-n-sigma, dynamic temperature, infill, backend sampling, positive `--spec-draft-p-min` and checkpoint-dependent targets fall back to greedy drafts with one log line.
- **`0010-sampling-fast-topk.patch` (`LLAMA_SAMPLER_FAST_TOPK=1`, off by default):** selects the top `k` (`1 <= k <= 128`) candidates directly from logits when six exact-equivalence conditions hold (no backend sampling, no Mirostat, valid `k`, only `-INFINITY` logit biases, top-k first in chain, no non-finite kept values or boundary/internal ties, no grammar-first or reasoning-budget forcing); falls back to stock's full sort otherwise. Also fixes `common_sampler_clone` so `cur_p.data` points into the cloned buffer (always active). Saves **about 2.9 ms per full four-slot step** (117.4 to 114.5 ms, 2.5%; 2.3 to 3.4 ms depending on pairing) at 40,964 tokens/slot, with **about 1.0 ms of that saving unexplained**; one slot shows no measurable change, and **no throughput gain is claimed**.
- **`0011-tests-sampler-fast-topk.patch` (test only):** adds `test-sampler-fast-topk` (59 unit cases, 0 failures).
- **Applies:** `0008` to `0011` apply cleanly alone on b13489 or after `0001` to `0004` (`0009` needs `0008`, because it extends its test; `0010` and `0011` apply alone or after `0009`).
- **Published and measured:** the step times of `0010` come from a build before the review, which still counted fast and slow choices and lacked the clone fix. The selection code is the same. The check of 4,030 tokens and the unit tests ran on the published code, the former with a test patch on top. The exact published set has not been built.

# Sampled drafts (0012 to 0015)

**Measured on two machines (six real-agent runs and the expected gains on agent text on Strix Halo, Radeon 8060S; some chat prompts and the CPU build of the exact published series on Gorgon Halo, Radeon 8065S).** `0012` fixes an inherited stock bug where resuming a paused request under `--kv-unified` reseeded the draft random stream; `0013` adds `--spec-draft-temp-table` (off by default) for sampled DFlash2 drafts with startup warnings when unused; `0014` and `0015` test drafts beyond 3 tokens, resume RNG continuity, and startup warnings. [Results](../../results/2026-12-26-sampled-drafts/README.md).

- **`0012-speculative-keep-draft-rng-on-resume.patch` (always on):** adds `bool resume = false` to `common_speculative_begin` and passes `resume = true` from `pre_decode` when resuming a preempted slot so `draft-dflash2`, `draft-dspark`, `draft-simple` and `draft-mtp` continue their random stream instead of reseeding to draw 0 (which broke the target distribution for fixed-seed requests under `--kv-unified`). New requests still reset for repeatability.
- **`0013-speculative-draft-temp-table.patch` (`--spec-draft-temp-table {default,TABLE}`, off by default):** scales DFlash2 draft temperature by draft position and top-1/top-2 score gap, taking the argmax (`q = 1`) above the last gap cutoff while reporting exact `q` to the rejection verifier so the target distribution is unchanged. `default` was fitted for Glimmer 1.5 at temperature 1. Warns at server startup when a table is given but unused (greedy sampling, another drafter, or `--spec-draft-p-min > 0`).
- **`0014-tests-spec-draft-rejection-long-drafts.patch` (test only):** extends `test-spec-draft-rejection` to 1 to 8 drafts with per-position chi-square and an 8-draft `default`-table check (accepted 6.07, score 1.51; negative controls from position 4 score 25.7 and from position 7 score 16.6).
- **`0015-tests-server-spec-draft.patch` (test only):** adds standalone `test-server-spec-draft` testing `common_speculative_begin(..., true)`, real unified-KV preemption resume (atomic `post_tasks` on a synthetic fair-coin model with `p == q == 1/6`; fails without `0012` by repeating slice 0, passes with `0012`), unused-table warnings (including `--spec-draft-p-min > 0`), and help text.
- **Measured gains (both results):** +7.3% (6.4 to 8.2) expected tokens/step on agent thinking text (misses our 8% target; +11.1% on chat prompts); in six real-agent runs on Strix Halo, Radeon 8060S, thinking tok/s rose **+14%** (`+13.7%`, 8.5 to 19.8) with four agents and **+17%** (`+17.4%`, 6.4 to 29.4) with one, code was unchanged, and no shorter task time was shown with four agents. The table was fitted on a recorded log of the same four tasks.
- **Applies:** `0008, 0009, 0012` to `0015` apply cleanly in order on llama.cpp b13489, and also after `0010` and `0011`. After `0001`, `0013` no longer applies as it is, because both add `#include <numeric>` at the same place in `common/speculative.cpp`. Remove that part first: `sed -i '/^@@ -18,6 +18,7 @@$/,+7d' 0013-speculative-draft-temp-table.patch`. The series then applies after `0001` to `0004` with `git apply`. The exact series `0008, 0009, 0012` to `0015` was built on CPU (`GGML_HIP=OFF`, 0 warnings) and passed `test-server-spec-draft`, `test-spec-draft-rejection`, and `test-server-component`; the six real-agent GPU runs used the combined HIP+server build.

# Origin and licence

Written for these patches against b13489, from the code of `common/`, `src/` and `tools/server/`, MIT (Copyright (c) 2023-2026 The ggml authors). No code was taken from other repositories. Other models reviewed the code. The text at the top of 0001 was corrected after the measurements; its code is the code that was measured. 0002 and 0003 are the measured files, byte for byte.
