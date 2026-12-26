# Server patches for several slots (experiments)

**Three experiments for `--parallel` above 1, all off by default, with few runs each.** With any of them replies can differ from stock's. With the first, isolation between requests has not been established. Use them only for trusted concurrent work.

| Patch | Purpose | Switch |
| --- | --- | --- |
| `0001-server-spec-draft-kv-unified.patch` | [One drafter pass for all slots](#one-drafter-pass-for-all-slots-0001): gives only the drafter one KV cache for all slots | `--spec-draft-kv-unified` or `LLAMA_ARG_SPEC_DRAFT_KV_UNIFIED` |
| `0002-server-spec-draft-n-by-slots.patch` | [Draft length by busy slots](#draft-length-by-busy-slots-0002) | `--spec-draft-n-by-slots 15,7,3,3` with `--spec-draft-rows-max 16` |
| `0003-kv-cache-stream-gaps.patch` | [No split at slot gaps](#no-split-at-slot-gaps-0003) | `LLAMA_KV_STREAM_GAPS=1` |
| `0004-tests-kv-stream-gaps.patch` | A test for 0003 | test only |

For llama.cpp b13489 (`b4db4ebf88c515e9d525c4065748741e0912e829`). They apply in this order; 0002 and 0003 were made on top of 0001. We ran 0002 and 0003 with HIP only. `SHA256SUMS` lists the files.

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

# Origin and licence

Written for these patches against b13489, from the code of `common/`, `src/` and `tools/server/`, MIT (Copyright (c) 2023-2026 The ggml authors). No code was taken from other repositories. Other models reviewed the code. The text at the top of 0001 was corrected after the measurements; its code is the code that was measured. 0002 and 0003 are the measured files, byte for byte.
