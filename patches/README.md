# Patches, and how the HIP series work together

For llama.cpp b13489 (`b4db4ebf88c515e9d525c4065748741e0912e829`). **All are prototypes, and nearly all are off by default.** The [server patches](server/README.md) name those that act without a switch. Without them, and with no switch set, stock's code paths run.

| Folder | What it speeds up |
| --- | --- |
| [`vulkan/`](vulkan/README.md) | Vulkan: checking long drafts |
| [`hip/`](hip/README.md) 0001 to 0005 | HIP: steps of 3 to 16 rows, so checking drafts |
| [`hip/`](hip/README.md#the-wide-kernel-0006-to-0008) 0006 to 0014 | HIP: 17 to 512 rows, so reading prompts |
| [`server/`](server/README.md) | Several slots: one drafter pass, draft length by busy slots, no split at slot gaps |
| `tests/` | A timing case for `test-backend-ops` |

`hip/fuse-glu/` is another way to read faster, for use without 0006 to 0014.

## One server for one to four agents

This is the setting of the [runs with four planned tasks](../results/2026-12-26-planned-tasks/README.md).

```bash
packaging/hip/build.sh --out out/hip --jobs 20 \
  --patch patches/hip/0001-hip-few-row-q4k-load-ahead.patch \
  --patch patches/hip/0002-hip-uniform-q4k-weight-buffers.patch \
  --patch patches/hip/0003-hip-uniform-q4k-kernel.patch \
  --patch patches/hip/0006-hip-wide-q4k-kernel.patch \
  --patch patches/hip/0009-hip-wide-q4k-fuse-gate-up-glu.patch \
  --patch patches/hip/0011-hip-wide-q4k-fuse-round-for-down.patch \
  --patch patches/hip/0013-hip-graph-replay-use-counts.patch \
  --patch patches/server/0001-server-spec-draft-kv-unified.patch \
  --patch patches/server/0002-server-spec-draft-n-by-slots.patch \
  --patch patches/server/0003-kv-cache-stream-gaps.patch

GGML_HIP_GLIMMER_Q4K=1 GGML_HIP_FEW_WIDE=1 GGML_HIP_GLIMMER_Q4K_WIDE=1 \
GGML_HIP_GLIMMER_Q4K_WIDE_FUSE=1 GGML_HIP_GLIMMER_Q4K_WIDE_FUSE_ROUND=1 \
LLAMA_KV_STREAM_GAPS=1 \
out/hip/llama-server \
  -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --spec-type draft-dflash --spec-draft-n-max 15 \
  --spec-draft-n-by-slots 15,7,3,3 --spec-draft-rows-max 16 --spec-draft-kv-unified \
  --parallel 4 --no-kv-unified --ctx-size 524288 --batch-size 512 --ubatch-size 512 \
  --cache-ram 0 --jinja --host 127.0.0.1 --port 18080
```

- **What was run:** a build with all of this except 0013, a fix made afterwards, and with test patches and a batch log besides. **The build above was made with this command (12 jobs), but nothing has been run on it.** Its GPU code is that of the build that ran, [except for a test-only mode](../results/2026-12-26-hip-wide-fusion/README.md#published-and-tested-code). The patches apply in this order.
- **Trusted work only.** With the joined drafter (`--spec-draft-kv-unified`) isolation between requests has not been established. Leave the switch out if requests must not affect each other. The drafter then runs once per slot, which costs time.
- **Replies can differ** from stock's, and from run to run when several slots are busy.
- **Memory:** `--ctx-size` is shared, here 131,072 tokens for each of 4 slots. The runs took 40 GiB of GPU memory at the peak, 14 of them for the converted weights.
- **One to four agents with one command:** one busy slot drafts 15 tokens, two draft 7, three or four draft 3. That is 12 or 16 rows per step. `15,7,7,7` with `--spec-draft-rows-max 32` was faster with four agents in the [one run](../results/2026-12-26-planned-tasks/README.md#where-the-time-goes) we have.
- `--cache-ram 0` is a setting of the tests. Leave it out in daily use.
- **Read about the [hang](../packaging/hip/README.md) before running HIP on this chip.**

| Switch | Needs | Without it |
| --- | --- | --- |
| `GGML_HIP_GLIMMER_Q4K=1`, `GGML_HIP_FEW_WIDE=1` | | Stock's kernels |
| `GGML_HIP_GLIMMER_Q4K_WIDE=1` | `GGML_HIP_GLIMMER_Q4K=1` | Stock reads the prompts |
| `GGML_HIP_GLIMMER_Q4K_WIDE_FUSE=1` | `..._WIDE=1` | Gate, up and SwiGLU run one by one |
| `GGML_HIP_GLIMMER_Q4K_WIDE_FUSE_ROUND=1` | `..._WIDE_FUSE=1` | The result is stored and rounded again |
| `LLAMA_KV_STREAM_GAPS=1` | separate target streams, three slots or more | Two passes when an idle slot lies between busy ones |
| `--spec-draft-n-by-slots` | `--no-kv-unified` | Always `--spec-draft-n-max` drafts |
| `--spec-draft-kv-unified` | | One drafter pass per slot |
