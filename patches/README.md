# Patches, and how the HIP series work together

For `llama.cpp` b13489 (`b4db4ebf88c515e9d525c4065748741e0912e829`). **All are prototypes, and nearly all are off by default.** The [server patches](server/README.md) name the four behaviours that act without a switch (`0005` regex cache, `0009` EOG rejection stop fix, `0012` resume RNG fix, `0018` SWA window-completeness restore). Without them, and with no switch set, stock's code paths run.

| Folder | What it speeds up or fixes |
| --- | --- |
| [`vulkan/`](vulkan/README.md) | Vulkan: checking long drafts |
| [`hip/`](hip/README.md) 0001 to 0005 | HIP: steps of 3 to 16 rows, so checking drafts |
| [`hip/`](hip/README.md#the-wide-kernel-0006-to-0008) 0006 to 0014 | HIP: 17 to 512 rows, so reading prompts, plus FFN fusion |
| [`hip/`](hip/README.md#grouped-attention-0015-to-0016) 0015 to 0018 | HIP: 16-head grouped attention (`0015`–`0016`), 17-to-32-column groups and opt-in `O` (`0017`–`0018`) |
| [`hip/`](hip/README.md#packing-weights-in-place-0019-to-0021) 0019 to 0021 | HIP: pack uniform Q4_K weights in place (-13.6 GiB GTT vs doubled copies) and no-drafter warning |
| [`server/`](server/README.md) 0001 to 0004 | Several slots: one drafter pass, draft length by busy slots, no split at slot gaps |
| [`server/`](server/README.md#host-tokenization-0005-to-0007) 0005 to 0011 | Host tokenization (`0005`–`0007`), rejection EOG fix with guards (`0008`–`0009`), fast top-k (`0010`–`0011`) |
| [`server/`](server/README.md#sampled-drafts-0012-to-0015) 0012 to 0018 | Sampled draft RNG resume and temperature table (`0012`–`0015`), cheaper turns and safe SWA restore (`0016`–`0018`) |
| [`server/`](server/README.md#draft-branch-trees-0019-to-0025) 0019 to 0025 | DFlash2 draft branch trees: KV branch metadata, pruning, builder, verifier, server wiring and tests |
| `tests/` | A timing case for `test-backend-ops` |

`hip/fuse-glu/` is another way to read faster, for use without 0006 to 0014.

## Full combined build and start command

Applies all 45 public HIP and server patches in their exact order (`hip/0001..0014`, `server/0001..0018` without `0007` and with the `sed` line on `0013`, `hip/0015..0018`, `server/0019..0025`, `hip/0019..0021`; git tree `a5d6879b83de`) and starts one 4-slot server with the settings of the [50-run comparison](../results/2026-12-27-stock-comparison/README.md), which also loaded Meta's vision file (`--mmproj`):

```bash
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

- **Trusted work only:** with `--spec-draft-kv-unified`, isolation between requests on HIP is not established. Drop it if requests must not affect each other. The drafter then runs once per slot, which costs time.
- **Replies can differ** from stock's, and from run to run when several slots are busy.
- **Memory:** `--ctx-size` is shared (131,072 tokens per slot for 4 slots). With `GGML_HIP_GLIMMER_Q4K_INPLACE=1`, peak GPU memory is ~27 GiB (0.8 GiB above stock HIP). Without a drafter, unset `GGML_HIP_GLIMMER_Q4K_INPLACE` (in-place rebuilds weights every single-row step: 2.36 vs 14.37 tok/s, 6.1x slower than stock HIP).
- **AMD queue hang:** read the [open `gfx1151` hang note](../packaging/hip/README.md) before running HIP on this chip.

## Switches

| Switch | Needs | Without it |
| --- | --- | --- |
| `GGML_HIP_GLIMMER_Q4K=1`, `GGML_HIP_FEW_WIDE=1` | `hip/0001`–`0003` | Stock's kernels |
| `GGML_HIP_GLIMMER_Q4K_INPLACE=1` | `..._Q4K=1`, `hip/0019`, a drafter | Packed weights keep doubled copies (+13.6 GiB GTT) |
| `GGML_HIP_GLIMMER_Q4K_INPLACE_O=1` | `..._INPLACE=1` | 57 attention `O` tensors stay doubled (0.77 GiB; default) |
| `GGML_HIP_GLIMMER_Q4K_WIDE=1` | `..._Q4K=1`, `hip/0006` | Stock reads the prompts |
| `GGML_HIP_GLIMMER_Q4K_WIDE_FUSE=1` | `..._WIDE=1`, `hip/0009` | Gate, up and SwiGLU run one by one |
| `GGML_HIP_GLIMMER_Q4K_WIDE_FUSE_ROUND=1` | `..._WIDE_FUSE=1`, `hip/0011` | The result is stored and rounded again |
| `GGML_HIP_FATTN_GQA16=1` | `hip/0015`, `gfx11` | Stock attention reads K/V two to four times per slot |
| `GGML_HIP_GLIMMER_STEP_GROUPS=1` | `hip/0017`, `gfx1151` | Stock 17–32 column kernels for K, V and small drafter products |
| `GGML_HIP_GLIMMER_Q4K_WIDE_O=1` | `..._WIDE=1`, `hip/0017` | `O` stays on stock at 17–32 columns (opt-in accepted exception: 1.52 vs 1.5 single-matrix error) |
| `LLAMA_KV_STREAM_GAPS=1` | `server/0003`, separate target streams, three slots or more | Two passes when an idle slot lies between busy ones |
| `LLAMA_UNICODE_REGEX_CACHE=0` | `server/0005` (**on by default**) | Setting `0` turns off the compiled `std::regex` cache |
| `LLAMA_SERVER_TOK_CACHE=1` | `server/0006` | Re-tokenizes every chat part on every turn |
| `LLAMA_SAMPLER_FAST_TOPK=1` | `server/0010` | Full sort of all 202,048 logits on every token check |
| `LLAMA_SERVER_CKPT_SPACING=1024` | `server/0016`, `0018` | Stock checkpoint frequency and 4-token tail split |
| `LLAMA_SERVER_FULL_PIECES=1` | `server/0016`, `--parallel > 1`, `--no-kv-unified` | Prompt batches shrink slightly beside writing slots |
| `LLAMA_SERVER_LAZY_SAMPLER_COPY=1` | `server/0016` | Clones sampler before every draft check |
| `LLAMA_STATE_JOIN_READS=1` | `server/0017` | Individual short device reads on shared KV saves |
| `--spec-draft-n-by-slots` | `server/0002`, `--no-kv-unified` | Always `--spec-draft-n-max` drafts |
| `--spec-draft-kv-unified` | `server/0001` | One drafter pass per slot |
| `--spec-draft-temp-table default` | `server/0013` (plain chain only) | Unscaled draft temperature (omit with `--spec-draft-branch`) |
| `--spec-draft-branch` | `server/0019`–`0024`, `--no-kv-unified` | Plain draft chain instead of a draft branch tree |
| `--spec-draft-sampling probabilistic` | `--spec-draft-branch` or `--spec-draft-temp-table` | Greedy/fixed drafts instead of drawn first guesses |
