# muse-glimmer-strix-halo-go-faster

**Patches that make Meta's Muse Glimmer 1.5 30B faster in llama.cpp's `llama-server` on AMD Strix Halo (Radeon 8060S) and Gorgon Halo (Radeon 8065S), on Linux.** They add HIP kernels and better drafting to llama.cpp b13489. Meta's GGUF files are used unchanged.

- **Time saved:** four coding agents working at once finish four small tasks in **10 minutes**, instead of 24 with stock Vulkan or 18 with stock HIP. One agent needs **15 minutes** for them, instead of 25 with stock Vulkan.
- **Writing code:** **132 tok/s** with one agent, **254 tok/s** in total with four.
- **Status:** a prototype. There is no ready-made build yet, but you can [build it yourself](#build-it-yourself) with one script.

| | Stock Vulkan, 4 agents | Stock HIP, 4 agents | This build, 4 agents | Stock Vulkan, 1 agent | This build, 1 agent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Writing code, tok/s | 79 | 119 | **254** | 63 | **132** |
| Thinking, tok/s | 38 | 57 | **127** | 30 | **49** |
| Reading, tok/s | 340 | 390 | **510** | 370 | **570** |
| Minutes for all four tasks | 24 | 18 | **10** | 25 | **15** |
| Longest pause while another agent's prompt is read, s | 18 | 16 | **3.5** | - | - |
| Peak GPU memory, GiB | 28 | 26 | 27 | 28 | 27 |

- **Runs:** means of ten per setting, five seed sets on each of two machines (Ryzen AI Max+ 395 and PRO 495). `Q4_K` weights with Meta's draft model, opencode, thinking `high`, temperature 1.0. [All 50 runs](results/2026-12-27-stock-comparison/README.md).
- **Minutes saved, 95% interval:** 13.7 (12.1 to 15.3) against stock Vulkan and 8.1 (6.6 to 9.7) against stock HIP with four agents; 10.5 (9.5 to 11.5) against stock Vulkan with one.
- **With four agents, tok/s are totals,** taken while all four write and none reads. Divide by 4 for one agent. Reading runs from the request to the first token, for prompts above 64 new tokens; with four agents it includes waiting for the others.
- **Drafts per step:** stock guesses a plain chain of 6 tokens, the value we use daily. This build guesses a tree of up to 15 for one writer, or 7 each for two to four. For stock HIP with four agents we compared only 3 and 6. One agent on stock HIP was not run, so the one-agent gain is not against the best stock setting.
- **Your work may gain less:** these are four small coding tasks, and we chose this build's draft settings on the same four.

More tables, for both GPUs and for short and long prompts: [performance](docs/performance.md).

## Highlights

Each change was measured on its own, most on one machine with few runs. The gains do not add up.

| Change | What it does | Gain |
| --- | --- | --- |
| [Packed kernel](patches/hip/README.md#the-uniform-kernel-0002-to-0005) | Checks long drafts faster | 16-row step in 85.5 instead of 115.6 ms (two runs) |
| [Reading kernel](patches/hip/README.md#fusion-inside-the-wide-kernel-0009-to-0014) | Reads prompts in batches of up to 512 tokens | 616 instead of 461 tok/s at 2K tokens (6 reads) |
| [Draft trees](patches/server/README.md#draft-branch-trees-0019-to-0025) | Adds backup guesses beside the first one | Thinking: +30% tokens per step with one agent, +12% with four; code +1 to +2% |
| [Drafts by busy agents](patches/server/README.md#draft-length-by-busy-slots-0002) | Lets four writers draft 7 tokens each, not 3 | Code: 197 instead of 125 tok/s with four agents (few runs) |
| [Packing in place](patches/hip/README.md#packing-weights-in-place-0019-to-0021) | Keeps one copy of the weights, not two | 13.6 GiB less than our earlier builds |
| [Grouped attention](patches/hip/README.md#grouped-attention-0015-to-0016) and [column groups](patches/hip/README.md#column-groups-0017-to-0018) | Read the KV cache less often; split wide steps | Four-agent step at 40K tokens: 13% and 4% shorter |
| [Cheaper turns](patches/server/README.md#cheaper-turns-and-safe-restore-0016-to-0018) | Saves the state less often between requests | About 3% less total time with four agents |

## Build it yourself

You need:

- Linux 6.18.4 or newer, with access to `/dev/kfd` and `/dev/dri/renderD*`
- `git` and rootless `podman`; ROCm comes with the build container
- the target and draft files (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, `dflash-...`) from [Meta's repository](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF); put both into the cloned folder before you run the last command

An open AMD report describes GPU hangs on this chip. **Read the [note](packaging/hip/README.md) before you start the server.**

> **Official builds are pending, probably on GitHub's container registry (GHCR). Until then, build it yourself:**

```bash
git clone https://github.com/cazlo/muse-glimmer-strix-halo-go-faster && cd muse-glimmer-strix-halo-go-faster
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

The build took about 4 minutes with 12 jobs on Gorgon Halo; the first one also makes the container image. The kernels are on when the log shows these lines, the last one with the first prompt:

- `draft length with 1 to 4 slots in a step: 15, 7, 7, 7 (at most 32 rows)`
- `speculative draft branch trees enabled`
- `GGML_HIP_GLIMMER_Q4K_WIDE_FUSE: first fused gate/up/SwiGLU`

Good to know:

- **One command for one to four agents,** with 131,072 tokens of context each. Our runs used temperature 1.0, top-p 0.95 and top-k 64. At temperature 0 the tree uses fixed guesses only.
- **Images:** add `--mmproj` with Meta's vision file. Our runs had it loaded, and the 27 GiB include it.
- **Without a draft model,** leave out `GGML_HIP_GLIMMER_Q4K_INPLACE=1`. With it, writing is 6.1 times slower than stock HIP (2.36 against 14.37 tok/s).
- **For trusted users only:** with `--spec-draft-kv-unified`, one request can influence the drafts of another. Leave it out if that matters; it costs speed.

What each switch does: [patches and switches](patches/README.md).

## Known limits

- **Prototype** for llama.cpp b13489, tested on one machine of each kind. Not a release.
- **Quality:** every setting, stock included, passed all its tasks (200 of 200, with 2,000 hidden tests). So these tasks cannot show a small quality difference. Replies can differ from stock's.
- **Accuracy at 60K tokens:** grouped attention misses our limit there (mean KL 7.96e-4 at 8 rows, limit 4.2e-4). It passed at 130K. Two older, smaller misses are [on record](docs/performance.md#accuracy-and-recorded-misses).
- **Packing in place costs a little time:** 0.7 to 1.9% in short replays, above our limit of 0.5%. The first answer after loading is slower too.

## More

- **Results:** [performance and accuracy](docs/performance.md), [50 runs against stock](results/2026-12-27-stock-comparison/README.md), [all results](results/)
- **Without our patches:** [settings for stock llama.cpp](docs/stock-llamacpp.md), [other projects that run this model fast on this chip](docs/other-engines.md)
- **Background:** [history and Vulkan prototype](docs/history-and-vulkan.md), [design](docs/design/muse-glimmer-1.5-gfx1151.md), [architecture](docs/architecture.md), [roadmap](docs/roadmap.md), [references](docs/references.md), [corrections](docs/corrections.md)
- **For developers:** [patches](patches/README.md), [HIP build](packaging/hip/README.md), [benchmark scripts](bench/README.md), [correctness checks](reference/README.md), [rules for coding agents](AGENTS.md)

## Licence

[MIT](LICENSE). The patches contain code from llama.cpp, also [MIT](LICENSES/llama.cpp.txt). Model weights are not included; they are Apache-2.0 and come with Meta's usage policy [[4]](docs/references.md#r4). Not affiliated with AMD, Meta, Lemonade or llama.cpp. Written and checked with AI models ([credits](docs/references.md#credits)).
