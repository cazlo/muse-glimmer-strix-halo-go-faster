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
| `0016-server-cheaper-turns.patch` | [Cheaper turns and safe restore](#cheaper-turns-and-safe-restore-0016-to-0018): checkpoint spacing, full prompt pieces beside writers, lazy sampler copy | `LLAMA_SERVER_CKPT_SPACING=N`, `LLAMA_SERVER_FULL_PIECES=1`, `LLAMA_SERVER_LAZY_SAMPLER_COPY=1` (all off by default) |
| `0017-llama-join-short-state-reads.patch` | [Cheaper turns and safe restore](#cheaper-turns-and-safe-restore-0016-to-0018): joins short device reads with small gaps when saving a shared KV cache | `LLAMA_STATE_JOIN_READS=1` (`2` checks bytes; off by default) |
| `0018-server-safe-checkpoint-restore.patch` | [Cheaper turns and safe restore](#cheaper-turns-and-safe-restore-0016-to-0018): restores an SWA checkpoint only if it holds the whole window, rechecks after restore, handles short draft windows, fixes `n_batch` after sleep, and adds unit tests | **SWA restore rule always on**; draft short-window check active only with `LLAMA_SERVER_CKPT_SPACING > 0` |
| `0019-kv-cache-branch-metadata.patch` | [Draft branch trees](#draft-branch-trees-0019-to-0025): per-token branch ID and ancestor mask through batches and split ubatches, attention mask intersection, and metadata-only `seq_prune_branch` | `--spec-draft-branch` (off by default); `LLAMA_KV_BRANCH_AUDIT=1` for audit |
| `0020-tests-kv-branch.patch` | [Draft branch trees](#draft-branch-trees-0019-to-0025): CPU tests for branch masks, split ubatches, stream gaps, wrapped SWA, eviction cap, and pruning (10 groups) | test only |
| `0021-common-draft-branch-builder.patch` | [Draft branch trees](#draft-branch-trees-0019-to-0025): best-first draft branch builder (`common/draft-branch.*`) with 5-float growth model and deferred draws | `--spec-draft-branch` (off by default) |
| `0022-sampling-branch-verifier.patch` | [Draft branch trees](#draft-branch-trees-0019-to-0025): factored single-node rejection check and `common_sampler_verify_branch` with EOG stop | `--spec-draft-branch` (off by default) |
| `0023-tests-branch-dist.patch` | [Draft branch trees](#draft-branch-trees-0019-to-0025): CPU exact-sum (240 cases), 16-guard fallback, and Monte Carlo chi-square (12 cases) tests with negative controls | test only |
| `0024-server-draft-branch.patch` | [Draft branch trees](#draft-branch-trees-0019-to-0025): wires `--spec-draft-branch` (`LLAMA_ARG_SPEC_DRAFT_BRANCH`) into DFlash2 and `llama-server`, with startup refusals and prune probe | `--spec-draft-branch` or `LLAMA_ARG_SPEC_DRAFT_BRANCH` (off by default) |
| `0025-tests-server-branch.patch` | [Draft branch trees](#draft-branch-trees-0019-to-0025): CPU server integration tests for `--spec-draft-branch` (startup refusals, 1- and 4-slot turns, EOG, save/restore, exception trim, mid-generation reader) | test only |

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

# Cheaper turns and safe restore (0016 to 0018)

**Measured on one machine (Gorgon Halo, Radeon 8065S, 192 GB).** `0016` and `0017` are off by default; `0018`'s SWA window-completeness restore rule is **always on** (and fixes two inherited stock bugs), while its draft short-window fallback only runs when `LLAMA_SERVER_CKPT_SPACING > 0`. Numbered `0016` to `0018` after `0012` to `0015` (`server/sampled-drafts`). [Results](../../results/2026-12-26-cheaper-turns/README.md).

- **`0016-server-cheaper-turns.patch` (all switches off by default):**
  - **`LLAMA_SERVER_CKPT_SPACING=N` (off by default; tested at `1024`):** creates at most one context checkpoint per request, at the start of its last batch, and skips creating one if the previous checkpoint is fewer than `N` tokens back; also skips stock's split of the last 4 tokens. In short replays (`15,7,7,7` drafts, 32 rows, `--cache-ram 0`), cuts total time by **about 3% with four agents** (`181.24 s` to `175.10 s` alone; `173.94`, `176.22` and `175.83 s` with all four switches, with up to 1.3% spread between runs) and **about 1.3% to 1.5% with one agent** (`190.20 s` to `187.35` and `187.78 s`; no larger than that spread). **A cut-back reads more again** (1,125 to 1,952 tokens in tests beyond 508; +86 tokens on one cut-back request in the one-agent replay). For images, no checkpoint is made during the image pass and spacing removes stock's second chance 4 tokens before the end, so a later cut can read more again (cost, not wrong output).
  - **`LLAMA_SERVER_FULL_PIECES=1` (off by default):** while other slots generate under `--no-kv-unified` and `--parallel > 1`, grows `n_batch` so a prompt's large piece stays a full 512 rows instead of shrinking to 480 to 488, while a lone reader keeps 512. Harmless; gain is at most about 1%, inside run-to-run spread.
  - **`LLAMA_SERVER_LAZY_SAMPLER_COPY=1` (off by default):** skips cloning the sampler before draft verification unless the target memory type may need rollback to a checkpoint. Harmless; no measurable gain on its own.
- **`0017-llama-join-short-state-reads.patch` (`LLAMA_STATE_JOIN_READS=1`, off by default):** in `src/llama-context.cpp` (`~llama_io_write_host`), coalesces neighbouring short device reads of a shared KV cache across gaps up to 64 KiB (spans up to 1 MiB) and extracts the requested ranges (`=2` verifies byte equality against single reads). Cuts four-agent shared draft cache checkpoint copy time from 29–38 ms (max 70 ms) to 16–18 ms (max 24 ms); with spacing on, only about 0.1 s per short run remains to gain. **Changes `src/`, the library.** Hunk 1 belongs in `~llama_io_write_host()`; it starts at `if (winfos.empty())` because the lines after that also stand in `~llama_io_read_host()`.
- **`0018-server-safe-checkpoint-restore.patch` (SWA restore rule always on):**
  - Enforces one rule (`server_swa_is_whole`) in `tools/server/server-slot-sched.cpp` and rechecks actual cells in `tools/server/server-context.cpp` after restore: an SWA state or checkpoint is used only if its first cell is at or before `max(0, pos_start - n_swa + 1)` (and `cur.pos_max <= pos_eval` for checkpoints), otherwise an older checkpoint or cold prompt read is used. No switch turns this off, and it can read more than stock did. Fixes two inherited stock faults (restoring a checkpoint missing its first SWA cell, and accepting a state whose `pos_max` exceeds `pos_eval`), and lets a live state starting at 0 count as whole on short contexts.
  - When `LLAMA_SERVER_CKPT_SPACING > 0`, checks if only the shared draft cache is short after a cut: uses a checkpoint with draft state if at most 2,048 tokens back, otherwise logs once and continues with the draft's current cells while the target still verifies every token.
  - Resets `params_base.n_batch` back to `n_batch_prompt` on wake from idle sleep so `LLAMA_SERVER_FULL_PIECES=1` does not grow `n_batch` again, and returns early in `n_batch_for_prompt` when full pieces are off.
  - Extends `tests/test-server-component.cpp` with 21 unit assertions covering SWA window completeness and short draft windows (84 tests, 538 assertions total).
- **Restore score equivalence caveat:** scores after a restore equal an untouched slot's to the last bit **only in the same cell layout and with the same leftovers**, most likely because stock HIP lets the values in masked cells change the rounding (on a sensitive prompt that can change the best token; see [PR #9](../../results/2026-12-25-draft-kv-unified/README.md#replay-of-the-attention-call) and the six-run test in the [results](../../results/2026-12-26-cheaper-turns/README.md)).
- **Images and idle sleep:** tested once each on a combined HIP+server build (not repeated).
- **Applies and tested:** `0016` needs `0006` (`chat_tok_cache.reset()` context in `tools/server/server-context.cpp`); `0018` needs `0016`; `0017` applies alone on llama.cpp b13489 or after `0016`. Together `0016` to `0018` apply cleanly after `0006`, after `0001` to `0006` + `0008` to `0011`, after `0005` + `0006` + `0008` to `0015`, and after `0001` to `0006` + `0008` to `0015` (with the `sed` line above for `0013`). The whole series `0001` to `0018` (git tree `87a75422da05944cb78d5b43a4a53e35b6f4b498` without `0007`; `GGML_HIP=OFF`, 0 compiler warnings) was built on CPU and passed `test-server-component` (84 tests, 538 assertions), `test-spec-draft-rejection` (252 cases, highest score 3.38), `test-server-spec-draft`, `test-sampler-fast-topk` and `test-chat-tokenize-cache`, 0 failures. GPU replays and single-run checks ran on a combined HIP+server build.

# Draft branch trees (0019 to 0025)

**Prototype, off by default (`--spec-draft-branch` or `LLAMA_ARG_SPEC_DRAFT_BRANCH`).** Measured on two machines (controlled 1-agent thinking starts and short replays on Gorgon Halo, Radeon 8065S, 192 GB; controlled 1-agent code, 4-agent thinking/code, and four single real-agent runs on Strix Halo, Radeon 8060S, 128 GB). With the switch unset, stock linear chains and existing paths run unchanged. [Results](../../results/2026-12-26-draft-tree/README.md).

**Provenance:** Designed after reading [glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo/tree/d5837e4df34aa265ec292a3c0cb5f7c82d5e4c98)'s patch (MIT, by NevermindNilas). These ideas are credited to it: a draft tree with a drawn first guess and fixed backups; making a draw only when its entry is reached; scoring backups by the chance of a refusal; and, in the cache, freeing the losing rows in place from a log of the decoded cells, with an optional check of the positions afterwards. No code was copied. The growth model was fitted on our own recording, and the handling of split batches and of several slots is ours.

- **`0019-kv-cache-branch-metadata.patch` (changes `src/`, the library):** adds per-token `branch_id` (0..63) and 64-bit `branch_mask` to batches and split ubatches without remapping indices, records per-sequence cell logs (`branch_cells`) only when a batch is really applied, not while places are searched, tightens causal + SWA attention masks across all ubatches of a decode, caps SWA eviction across split branch ubatches so ubatch 2 cannot evict cells needed by a shallow winner, and adds metadata-only `llama_memory_seq_prune_branch` (0 copies; rewinds `v_heads`; optional `LLAMA_KV_BRANCH_AUDIT=1` asserts contiguous positions after pruning).
- **`0020-tests-kv-branch.patch` (test only):** adds `test-kv-branch` (10 CPU groups on synthetic `LLM_ARCH_MUSE_GLIMMER` models: API/validation, 1-stream 8/16-node trees, 4 streams + stream gaps, `8,8,8,5` and `8,8,8,1` split ubatches, wrapped 2,560-cell SWA rings, concurrent prompt reader, wrapped-SWA unified drafter, 3 negative controls, SWA eviction-cap trigger, and unpruned-tree recovery after `seq_rm`). All 10 pass (`max NMSE = 1.037e-11`, limit `1e-9`, 0 argmax flips).
- **`0021-common-draft-branch-builder.patch` (`common/draft-branch.*`):** best-first expected-tokens-per-row builder using a 5-float logistic acceptance and residual-share model fitted on our own 8,265-block recording of the same four tasks (uncut proposal `q` at `T_q = T_req`, or scaled by `--spec-draft-temp-table` if set; deferred-draw heap decides whether a node gets a drawn child before inspecting the draw; canonical `(depth, parent, token_id)` order).
- **`0022-sampling-branch-verifier.patch`:** factors single-node rejection sampling into `common_sampler_check_draft_node` (shared with `common_sampler_sample_and_accept_n_rejection`) and adds `common_sampler_verify_branch` (calls `common_sampler_sample()` internally so `LLAMA_SAMPLER_FAST_TOPK=1` applies automatically, stops immediately on EOG even at leaves, asserts `popcount(keep_mask) == result.size()`).
- **`0023-tests-branch-dist.patch` (test only):** adds `test-branch-dist` running the real builder and single-node check: 240 exact-sum cases (`max |P_branch - P_serial| = 1.949e-07`, limit `1e-5`, 0 post-EOG), all 16 non-plain-sampler fallback guards, and 12 Monte Carlo chi-square cases (`100,000` trials each, `max z = 2.15 < 4.0`), plus negative controls (wrong `q` `z = 116.9`, draw dropped `z = 48.9`, walk ignoring backups abort).
- **`0024-server-draft-branch.patch`:** adds `--spec-draft-branch` (`LLAMA_ARG_SPEC_DRAFT_BRANCH`), forwards branch metadata through `server_batch` and DFlash2 `inject()`, verifies via `common_sampler_verify_branch`, prunes losing cells in target and drafter via `seq_prune_branch`, caches `LLAMA_KV_BRANCH_AUDIT` once in `llama_kv_cache`, and trims unpruned trees before `release()` on verification exceptions. Refuses startup with `--kv-unified`, non-DFlash2 drafters, `--spec-draft-p-min > 0`, `n_max >= 64`, or caches failing partial `seq_rm` / `common_context_can_prune_branch()`. Non-plain samplers and `T = 0` automatically build fixed-only branches (`rng == nullptr`).
- **`0025-tests-server-branch.patch` (test only):** adds `test-server-branch` (CPU integration tests on synthetic Glimmer + DFlash2 GGUFs: startup refusals, 1- and 4-slot turns with 48 accepted tree drafts, top-3 printed probability token parity, EOG stop on fixed and drawn trees, `SLOT_SAVE`/`SLOT_RESTORE` parity, grammar exception trim, and mid-generation reader). Re-anchored after `test-server-spec-draft` from `0015` in `tests/CMakeLists.txt`.
- **Measured gains and caveats:**
  - **Controlled 12-start benchmarks (card sampling `T = 1.0, top_p = 0.95, top_k = 64`):** drawn tree (`--spec-draft-branch --spec-draft-sampling probabilistic`) raises thinking tokens/step by **+29.5%** (~+30%, 95% CI +21.5% to +38.8%, `3.620 -> 4.688`) with one agent (16 rows) and **+12.1%** (~+12%, +7.7% to +17.2%, `3.378 -> 3.786`; fixed tree `+12.8%`) with four agents (8 rows/slot), with code **+1.1% to +2.4%** (`+2.4%` 1 agent, `+1.1%` 4 agents) and flat step times.
  - **Short fixed-tree replay (Gorgon Halo, Radeon 8065S, 2 alternating runs each, `15,7,7,7` drafts, 32 rows, `LLAMA_SERVER_CKPT_SPACING=1024`, `--cache-ram 0`):** **-10.7%** total time with one agent (`172.73 -> 154.17 s`, thinking `-20.9%`) and **-4.3%** with four agents (`155.72 -> 149.08 s`, thinking `-11.5%`) against our combined build from before the tree, with the same HIP code (`+0.3%` to `+0.5%` step ms). With one binary, switch on against off and no checkpoint spacing: **-10.7%** and **-3.3%**.
  - **Fit scope:** the 5-float growth model was fitted on an 8,265-block recording of one agent doing the same four planned tasks. The one-agent replay forces text of that very recording, so its gain is measured on the data of the fit. The four-agent replay uses another recording of the same tasks. The controlled starts and the real-agent runs share the tasks, and only their answers are new. Other tasks may gain less.
  - **No shorter whole-task time is shown with four agents:** one run with the drawn tree took 10.40 minutes, two with the plain chain 10.92 and 10.39.
  - **Greedy text can differ from the chain's:** on a 1,000-token greedy check, tree and chain first diverged at token 128 on a narrow logit gap (`0.052` / `0.014`); a 5-way stock-HIP check and all 7,948 forced-replay token probabilities (`0.0017` mean diff vs `0.0018`–`0.0025` across older chain builds) point to ordinary 16-row FP16/WMMA variance, with no drift.
  - **25-run comparison per machine (50 runs total across Radeon 8060S and 8065S):** ran on our own combined build whose runtime files match the public series byte for byte, apart from one warning text in `hip/0020` changed afterwards, with drawn draft trees and in-place packing enabled. Over the five seed sets (machine means), this build saved **13.7 min (12.1 to 15.3)** against stock Vulkan and **8.1 min (6.6 to 9.7)** against stock HIP with four agents (`254` vs `79` / `119` code tok/s, `127` vs `38` / `57` thinking tok/s), and **10.5 min (9.5 to 11.5)** against stock Vulkan with one agent (`132` vs `63` code, `49` vs `30` thinking; one agent on stock HIP not run); 200 of 200 tasks passed (tasks cannot show a small quality difference). This measures all patches together, not the tree alone; [conditions](../../results/2026-12-26-draft-tree/README.md).
- **Applies and built:** `0019` to `0025` apply cleanly in order after `patches/server/` `0001` to `0018` (without `0007`, using the `sed` line for `0013` above), and in the full combined HIP + server series (`hip/0001..0014` + `server/0001..0018` + `hip/0015..0018` + `server/0019..0025`). `0019` to `0023` also apply after `0008, 0009, 0012` to `0015`; `0024` needs `0001` to `0003`, `0006`, `0008`, `0009`, `0012`, `0013`, `0016` and `0019` to `0022`; `0025` needs `0015` and `0024`. The standalone server CPU series (`0001` to `0025` without `0007`, git tree `6121c88056db`, `GGML_HIP=OFF`, `0` compiler warnings) built and passed all 7 CPU test suites (`test-server-spec-draft`, `test-server-branch` 7/7, `test-server-component`, `test-spec-draft-rejection`, `test-sampler-fast-topk`, `test-kv-branch`, `test-branch-dist`). The combined 45-patch public series (git tree `a70d6e2fb0b8`; `a5d6879b83de` since the text of the warning in `hip/0020` was changed, not built again) also built with 0 new warnings, matched all 8 core llama.cpp libraries and `llama-server` of the tested combined build byte for byte, and passed all 7 CPU suites plus a 4-writer `LLAMA_KV_BRANCH_AUDIT=1` drawn-tree + in-place check (`inplace_total=282`, 789 accepted drafts, 0 Hard Stops). The controlled starts, the earlier single real-agent runs and the replay without checkpoint spacing ran on a combined build with these same tree patches, made before the last corrections to `0012` and `0013`; the replay with spacing, the 50-run comparison and the CPU and GPU checks ran on builds after them.

# Origin and licence

Written for these patches against b13489, from the code of `common/`, `src/` and `tools/server/`, MIT (Copyright (c) 2023-2026 The ggml authors). No code was taken from other repositories. Patches `0019` to `0025` were designed after reading [glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo/tree/d5837e4df34aa265ec292a3c0cb5f7c82d5e4c98)'s patch (MIT); the ideas credited to it are named [above](#draft-branch-trees-0019-to-0025), and no code was copied. Other models reviewed the code. The text at the top of 0001 was corrected after the measurements; its code is the code that was measured. 0002 and 0003 are the measured files, byte for byte.
